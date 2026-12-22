#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};
constexpr Vec4 kSoil{.094f, .064f, .038f, .149f};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}

float bell(float x, float width) {
    return std::exp(-x * x / (width * width));
}

// The surface faces dP/du x dP/dv.
template <class F> Mesh grid(int nx, int ny, MaterialId id, PartId part, F point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &s, float tint = 0) const { geom_ops::append_mesh(m, s, xf, tint); }
    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        local(Mat4::translation(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12, float tint = 0, float taper = 1) const {
        Basis f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, r * taper, length(b - a), n, 1, id, part), tint);
    }
    // Local z follows the member, local y leans toward the hint.
    Frame along(Vec3 a, Vec3 b, Vec3 hint = Z) const {
        Vec3 dir = normalize(b - a), side = normalize(cross(hint, dir));
        return local(Mat4::from_basis(side, cross(dir, side), dir, (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, Vec2 size, MaterialId id, float bevel = 0, float tint = 0, Vec3 hint = Z) const {
        along(a, b, hint).box({}, {size.x, size.y, length(b - a)}, id, bevel, tint);
    }
};

struct Kit {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 37;

    PhysicalMaterial &tune(MaterialId id) {
        return const_cast<PhysicalMaterial &>(asset.custom_materials.get(id));
    }
    MaterialId finish(B source, const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(mat_id(source));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        // Capillary moisture dulls these finishes. The default film would glaze them.
        if (m.mat_class != MaterialClass::ThinGlass) m.coat_roughness = .75f;
        return asset.custom_materials.register_material(m);
    }
    // Coatings and plastics fade in soft hand-sized blotches.
    MaterialId coat(const char *name, Vec3 rgb, float nir, float rough) {
        auto id = finish(B::DarkInterior, name, rgb, nir, rough);
        auto &m = tune(id);
        m.micro_detail = D::StuccoTrowel;
        m.bump_scale = 2.6f;
        m.bump_strength = .012f;
        m.weathering_tint = {.17f, .135f, .095f};
        return id;
    }
    // Milled stock. The grain preset runs vertically and would cross flat boards.
    MaterialId timber(const char *name, Vec3 rgb, float nir, float rough) {
        auto id = finish(B::WeatheredTimber, name, rgb, nir, rough);
        auto &m = tune(id);
        m.micro_detail = D::StuccoTrowel;
        m.bump_scale = 9;
        m.bump_strength = .03f;
        return id;
    }
    // Dry site concrete. The cast preset would grow moss at grade.
    MaterialId concrete(const char *name, Vec3 rgb, float nir) {
        auto id = finish(B::LimeMortar, name, rgb, nir, .87f);
        auto &m = tune(id);
        m.bump_scale = 34;
        m.bump_strength = .11f;
        m.density_kg_m3 = 2380;
        m.weathering_tint = {.13f, .105f, .078f};
        return id;
    }
    Frame group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    void place(size_t group, Mat4 xf, float tone = 1) {
        InstanceState s;
        s.tint_scale = Vec3(tone);
        s.nir_scale = tone;
        asset.instances[group].add(xf, s);
    }

    // A thin graded blanket whose irregular rim feathers under the terrain pad.
    template <class F> void apron(PartId part, Vec3 center, Vec2 half, float res, F shade) {
        auto id = finish(B::SierraSoil, "compacted_earth", kSoil.xyz(), kSoil.w, .93f);
        tune(id).weathering_tint = kSoil.xyz() * 1.1f;
        std::vector<Vec4> color;
        auto g = grid(int(2 * half.x / res), int(2 * half.y / res), id, part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{center.x + (2 * u - 1) * half.x, center.y + (2 * v - 1) * half.y, 0};
            float round = .5f * std::min(half.x, half.y);
            Vec2 d{std::abs(p.x - center.x) - half.x + round, std::abs(p.y - center.y) - half.y + round};
            float rim = round - length(Vec2{std::max(d.x, 0.f), std::max(d.y, 0.f)}) - std::min(0.f, std::max(d.x, d.y));
            rim += 1.1f * fbm(phase + p * .5f, 5) + .1f * gradient_noise(phase + p * 6) - .5f;
            float keep = smoothstep(.1f, 1.1f, rim);
            Vec4 c = kSoil;
            float z = shade(p, a, c) + .012f * fbm(phase + p * 2.3f, 4) + .004f * gradient_noise(phase + p * 17);
            color.push_back(mix(kSoil, c, keep));
            a.color_jitter = clampf(a.color_jitter + .7f * gradient_noise(phase + p * 2.37f), -1, 1);
            p.z = lerpf(-.085f, z + .006f, smoothstep(-.25f, .8f, rim));
            return p;
        });
        g.name = "Trodden ground";
        g.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(g));
    }
    // Sparse ruderal grass. The sampler returns a base point and its vigor in w.
    template <class F> void tufts(PartId part, int count, F sample) {
        CurveSet live, dry;
        live.name = "Green ruderal grass";
        dry.name = "Cured ruderal grass";
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = part;
        float green = saturate(.12f + .6f * env.moisture + .4f * bell(env.season - .3f, .18f));
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("tuft", i));
            Vec4 root = sample(r);
            if (root.w <= 0) continue;
            float size = root.w * r.range(.05f, .2f) * (1 - .8f * env.burn_severity);
            int blades = r.range_int(9, 26);
            bool fresh = r.chance(green);
            for (int j = 0; j < blades; j++) {
                Vec2 d = r.disk();
                Vec3 dir{d.x, d.y, 0}, base = root.xyz() + dir * (.03f + .12f * size) - Z * .02f;
                float h = size * r.range(.45f, 1.2f), w = r.range(.0009f, .0024f);
                Vec3 lean = dir * (h * r.range(.3f, 1.f));
                float tint = r.range(-.8f, .8f);
                auto &set = r.chance(.85f) == fresh ? live : dry;
                set.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * (h * (1 - .3f * length(d)))},
                               {w, w * .8f, .0001f}, tint);
            }
        }
        if (!live.empty()) asset.curves.push_back(std::move(live));
        if (!dry.empty()) asset.curves.push_back(std::move(dry));
    }
    std::vector<uint32_t> rocks{};
    void quarry(PartId part, Vec3 rgb, float nir, int detail) {
        auto id = finish(B::GravelRoad, "crushed_stone", rgb, nir, .88f);
        for (int i = 0; i < 7; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = 14;
            o.fracture_strength = .42f;
            o.part = part;
            o.material = id;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("rock", i), Vec3(1), o));
            rocks.push_back(asset.add_prototype(std::move(p)));
        }
    }
    static Mat4 tumble(Rng &r, Vec3 p, float size) {
        float yaw = r.range(0, kTwoPi), sy = r.range(.6f, .95f), sz = r.range(.42f, .75f);
        return Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(Vec3{1, sy, sz} * size);
    }
    static InstanceState fleck(Rng &r) {
        InstanceState s;
        float k = r.range(.5f, 1.25f), warm = r.range(-.07f, .1f);
        s.tint_scale = {k * (1 + warm), k, k * (1 - warm)};
        s.nir_scale = k;
        return s;
    }
    // Metre tiles share their stones, so a dense spread stays cheap.
    std::vector<size_t> spread{};
    void gravel(int perTile, Vec2 size) {
        for (int t = 0; t < 4; t++) {
            Prototype p;
            p.name = "Gravel tile";
            p.sub_instances.resize(rocks.size());
            for (size_t k = 0; k < rocks.size(); k++) p.sub_instances[k].prototype_index = rocks[k];
            for (int i = 0; i < perTile; i++) {
                Rng r(seed.child("tile", t).child(i));
                float px = r.range(-.5f, .5f), py = r.range(-.5f, .5f), q = r.uniform();
                float s = lerpf(size.x, size.y, q * q * q), pz = s * r.range(-.1f, .3f);
                Mat4 xf = tumble(r, {px, py, pz}, s);
                int kind = r.range_int(0, int(rocks.size()) - 1);
                p.sub_instances[kind].add(xf, fleck(r));
            }
            spread.push_back(repeat(std::move(p)));
        }
    }
    void tile(Rng &r, Vec3 p, bool rim) {
        int kind = r.range_int(0, 3), turn = r.range_int(0, 3);
        float tone = r.range(.92f, 1.08f);
        place(spread[kind], Mat4::translation(p) * Mat4::rotation_z(turn * kHalfPi), tone);
        if (!rim) return;
        // Skewed repeats break up the straight tile edge.
        float dx = r.range(-.3f, .3f), dy = r.range(-.3f, .3f), yaw = r.range(0, kTwoPi), size = r.range(.75f, 1.05f);
        place(spread[(kind + 1) % 4], at(p.x + dx, p.y + dy, p.z - .004f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, 1}), tone);
    }
    std::vector<size_t> loose{};
    void stone(Rng &r, Vec3 p, float size) {
        if (loose.empty())
            for (auto id : rocks) {
                asset.instances.emplace_back().prototype_index = id;
                loose.push_back(asset.instances.size() - 1);
            }
        Mat4 xf = tumble(r, p, size);
        int kind = r.range_int(0, int(loose.size()) - 1);
        asset.instances[loose[kind]].add(xf, fleck(r));
    }
    // One ribbed metre of bar is tiled along every run.
    size_t steel = 0;
    void ribbed(PartId part, MaterialId id) {
        Prototype p;
        p.name = "Deformed bar";
        constexpr int ribs = 44;
        p.meshes.push_back(grid(10, ribs * 4, id, part, [&](float u, float v, SurfaceAttrs &a) {
            float t = -u * kTwoPi, lift = std::sin(v * ribs * kTwoPi + (std::cos(t) > 0 ? .9f : -.9f) * std::sin(t));
            float rad = 1 + .1f * smoothstep(.1f, .8f, lift) + .07f * smoothstep(.93f, 1, std::abs(std::cos(t)));
            a.color_jitter = .4f * gradient_noise(phase + Vec3{0, 0, v * 9});
            return Vec3{rad * std::cos(t), rad * std::sin(t), v};
        }));
        Frame{p.meshes.back(), part}.rod({0, 0, .996f}, {0, 0, 1.0002f}, .98f, id, 10);
        steel = repeat(std::move(p));
    }
    void run(Vec3 a, Vec3 b, float radius, Seed key) {
        Rng r(key);
        float len = length(b - a), k = r.range(.7f, 1.35f), warm = r.range(-.12f, .16f);
        int n = std::max(1, int(std::round(len)));
        Basis f = Basis::from_normal(b - a);
        InstanceState s;
        s.tint_scale = {k * (1 + warm), k, k * (1 - .5f * warm)};
        s.nir_scale = k;
        for (int i = 0; i < n; i++) {
            float roll = r.range(0, kTwoPi);
            asset.instances[steel].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, lerp(a, b, float(i) / n)) *
                                           Mat4::rotation_z(roll) * Mat4::scale({radius, radius, len / n}),
                                       s);
        }
    }
    size_t cap = 0;
    void mushroom(PartId part, MaterialId id) {
        Prototype p;
        p.name = "Impalement cap";
        Frame f{p.meshes.emplace_back(), part};
        f.rod({0, 0, -.062f}, {0, 0, .006f}, .0165f, id, 16, 0, 1.12f);
        for (int i = 0; i < 6; i++)
            f.local(Mat4::rotation_z(i * kPi / 3)).box({.02f, 0, -.02f}, {.022f, .003f, .048f}, id);
        f.add(grid(28, 9, id, part, [](float u, float v, SurfaceAttrs &) {
            float t = u * kTwoPi, ph = v * kHalfPi, rad = .041f * std::cos(ph);
            return Vec3{rad * std::cos(t), rad * std::sin(t), .004f + .024f * std::pow(std::sin(ph), .8f)};
        }));
        f.rod({0, 0, -.001f}, {0, 0, .005f}, .041f, id, 28);
        cap = repeat(std::move(p));
    }
    void crown(Rng &r, Vec3 tip) {
        float tx = r.range(-.09f, .09f), ty = r.range(-.09f, .09f), tone = r.range(.75f, 1.12f);
        place(cap, Mat4::translation(tip) * Mat4::rotation_x(tx) * Mat4::rotation_y(ty), tone);
    }
    void board(Frame f, Seed key, Vec3 a, Vec3 b, Vec2 size, MaterialId id, Vec3 hint = Z) {
        Rng r(key);
        float tint = r.range(-.8f, .7f), roll = r.range(-.006f, .006f);
        f.along(a, b, hint).local(Mat4::rotation_z(roll)).box({}, {size.x, size.y, length(b - a)}, id, .003f, tint);
    }

    // Weather acts through instance state, so the whole asset is one placed body.
    void complete(float mass) {
        AttrBakeOptions o;
        o.ao_samples = 28;
        o.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(asset, o);
        // Rain shadows stay dusty. Without this the shader reads shelter as damp soil.
        for (auto &m : asset.meshes)
            if (m.name == "Trodden ground")
                for (auto &t : m.attrs) t.sky_exposure = std::max(t.sky_exposure, .9f);
        auto expose = [&](InstanceState &s) {
            s.weathering = .28f * wear;
            s.moisture = smoothstep(.4f, 1.1f, env.moisture);
            s.snow = saturate(env.snow_load);
            s.scorch = env.burn_severity;
        };
        for (auto &g : asset.instances)
            for (auto &s : g.states) expose(s);
        Prototype body;
        body.name = asset.asset_name;
        body.meshes = std::exchange(asset.meshes, {});
        body.curves = std::exchange(asset.curves, {});
        for (auto &m : body.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        InstanceState s;
        expose(s);
        auto id = repeat(std::move(body));
        asset.instances[id].add(Mat4{}, s);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct Footing : Kit {
    static constexpr float kPanel = 1.22f, kTall = .76f, kLow = .085f, kHigh = .615f;
    float outX = .5f * clampf(params.get_float("length", 12), 8, 24), outY = .5f * clampf(params.get_float("width", 8), 6, 16);
    // Panel modules set the pour size. Braces fill the remaining margin.
    int nx = std::max(4, int((2 * outX - 1.7f) / kPanel)), ny = std::max(3, int((2 * outY - 1.7f) / kPanel));
    float fx = .5f * float(nx) * kPanel, fy = .5f * float(ny) * kPanel;

    PartId forms = asset.register_part("Steel-framed plywood forms", "construction.formwork");
    PartId braces = asset.register_part("Kickers and walers", "construction.formwork_brace");
    PartId ties = asset.register_part("Snap ties", "construction.form_tie");
    PartId mats = asset.register_part("Reinforcing mats", "construction.rebar");
    PartId caps = asset.register_part("Impalement caps", "construction.safety_cap");
    PartId spacers = asset.register_part("Concrete bar supports", "construction.spacer");
    PartId gear = asset.register_part("Layout and stock", "object.construction");
    PartId base = asset.register_part("Crushed stone subbase", "ground.gravel");
    PartId weeds = asset.register_part("Margin weeds", "vegetation.grass");

    MaterialId face = coat("phenolic_form_face", {.15f, .075f, .035f}, .27f, .5f);
    MaterialId rail = coat("form_frame_paint", {.045f, .085f, .135f}, .14f, .62f);
    MaterialId pine = timber("form_lumber", {.3f, .21f, .12f}, .44f, .82f);
    MaterialId aged = timber("reused_lumber", {.17f, .13f, .09f}, .31f, .88f);
    MaterialId rebar = finish(B::RustedSteel, "mill_rust_bar", {.082f, .041f, .025f}, .14f, .88f);
    MaterialId rust = finish(B::RustedSteel, "form_hardware", {.11f, .06f, .038f}, .17f, .8f);
    MaterialId zinc = finish(B::GalvanizedSteel, "tie_steel", {.28f, .275f, .26f}, .28f, .5f);
    MaterialId yellow = coat("brace_yellow", {.5f, .27f, .02f}, .5f, .55f);
    MaterialId orange = coat("cap_orange", {.62f, .1f, .012f}, .6f, .48f);
    MaterialId cement = concrete("spacer_concrete", {.27f, .26f, .235f}, .29f);
    MaterialId dark = mat_id(B::DarkInterior);

    size_t panel = 0, dobie = 0, knot = 0;
    void kitParts() {
        // The pour side is y = 0. The frame projects outward.
        Prototype p;
        p.name = "Steel-ply form panel";
        Frame f{p.meshes.emplace_back(), forms};
        constexpr float w = kPanel - .003f, h = kTall;
        f.add(grid(26, 16, face, forms, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 q{(u - .5f) * w, 0, v * h};
            a.color_jitter = .8f * fbm(phase + q * 3.4f, 4);
            return q;
        }));
        f.box({0, .007f, h / 2}, {w - .008f, .012f, h - .008f}, face, 0, -.2f);
        auto angle = [&](Vec3 c, Vec3 size, float t) { f.box(c, size, rail, .0015f, t); };
        for (float s : {-1.f, 1.f}) {
            angle({s * (w / 2 - .0035f), .032f, h / 2}, {.007f, .063f, h}, .2f);
            angle({s * (w / 2 - .02f), .061f, h / 2}, {.034f, .005f, h}, -.1f);
        }
        for (float z : {.0035f, h - .0035f}) angle({0, .032f, z}, {w, .063f, .007f}, .1f);
        for (float z : {.02f, h - .02f}) angle({0, .061f, z}, {w, .005f, .034f}, -.2f);
        for (int k = 1; k < 4; k++) {
            float x = (k / 4.f - .5f) * w;
            angle({x, .036f, h / 2}, {.006f, .05f, h - .02f}, .3f * float(k - 2));
            angle({x + .014f, .06f, h / 2}, {.032f, .005f, h - .02f}, -.1f);
        }
        // Slotted holes line the side rails for wedge bolts.
        for (float s : {-1.f, 1.f})
            for (float z : {.12f, .38f, .64f}) {
                f.rod({s * (w / 2 - .0075f), .036f, z}, {s * (w / 2 + .0005f), .036f, z}, .012f, dark, 10);
                f.box({s * (w / 2 - .012f), .05f, z}, {.04f, .012f, .05f}, rust, .002f);
            }
        panel = repeat(std::move(p));

        Prototype d;
        d.name = "Wired concrete block";
        Frame g{d.meshes.emplace_back(), spacers};
        g.add(geom_ops::make_cylinder(.044f, .038f, .076f, 4, 1, cement, spacers));
        dobie = repeat(std::move(d));

        Prototype t;
        t.name = "Twisted tie wire";
        CurveSet c;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rust;
        c.part = mats;
        std::vector<Vec3> loop;
        for (int k = 0; k <= 12; k++) {
            float a = k * kTwoPi / 12;
            loop.push_back({.017f * std::cos(a) * (1 + .2f * std::sin(2 * a)), .017f * std::sin(a), .004f + .013f * std::cos(2 * a)});
        }
        c.add_strand(loop, std::vector<float>(loop.size(), .0011f));
        std::vector<Vec3> tail;
        for (int k = 0; k < 9; k++) tail.push_back({.017f + .003f * k, .0025f * std::sin(k * 1.9f), .017f + .0045f * k});
        c.add_strand(tail, std::vector<float>(tail.size(), .0016f));
        t.curves.push_back(std::move(c));
        knot = repeat(std::move(t));
    }

    // Side frames run along the panels with +y facing away from the pour.
    Mat4 wall(int k) const {
        constexpr float yaw[] = {0, -kHalfPi, kPi, kHalfPi};
        return Mat4::rotation_z(yaw[k]) * at(0, k & 1 ? fx : fy, 0);
    }
    // The last front modules are still open for access.
    bool open(int k, int i) const { return k == 0 && i >= nx - 2; }

    void formwork() {
        auto br = group("Kickers and walers", braces), tie = group("Snap ties", ties), hw = group("Form corners", forms);
        for (int k = 0; k < 4; k++) {
            int n = k & 1 ? ny : nx;
            float half = .5f * float(n) * kPanel;
            int shut = k ? n : n - 2;
            Mat4 w = wall(k);
            for (int i = 0; i < shut; i++) {
                Rng r(seed.child("panel", k * 32 + i));
                float x = (i + .5f) * kPanel - half, tone = r.range(.62f, 1.3f), warm = r.range(-.08f, .16f), dy = r.range(-.004f, .004f), dz = r.range(-.004f, .006f), yaw = r.range(-.003f, .003f);
                InstanceState s;
                s.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
                s.nir_scale = tone;
                asset.instances[panel].add(w * at(x, dy, dz) * Mat4::rotation_z(yaw), s);
            }
            float a = -half, b = shut * kPanel - half;
            auto f = br.local(w);
            int id = k * 400;
            auto stock = [&](Vec3 p, Vec3 q, Vec2 size, MaterialId m, Vec3 hint = Z) { board(f, seed.child("brace board", id++), p, q, size, m, hint); };
            // Paired walers lap at staggered butt joints.
            for (float z : {.2f, .575f})
                for (float dz : {-.055f, .055f}) {
                    Rng r(seed.child("waler", id));
                    float cut = lerpf(a, b, r.range(.35f, .65f)), over = r.range(.05f, .3f);
                    stock({a - over * .4f, .083f, z + dz}, {cut - .002f, .083f, z + dz}, {.038f, .089f}, r.chance(.5f) ? pine : aged);
                    stock({cut + .002f, .083f, z + dz}, {b + over, .083f, z + dz}, {.038f, .089f}, r.chance(.5f) ? pine : aged);
                }
            for (int i = 0; i <= shut; i++) {
                Rng r(seed.child("kicker", k * 32 + i));
                float x = clampf(a + i * kPanel, a + .16f, b - .16f) + r.range(-.05f, .05f), out = .82f + r.range(-.07f, .06f);
                if (i % 3 == 1) {
                    // Adjustable pipe brace with a turnbuckle sleeve.
                    Vec3 p{x, .13f, .6f}, q{x + r.range(-.03f, .03f), out, .06f};
                    f.rod(p, q, .0165f, yellow, 14, r.range(-.4f, .3f));
                    f.rod(lerp(p, q, .52f), lerp(p, q, .82f), .024f, yellow, 14, -.3f);
                    f.rod(lerp(p, q, .8f), lerp(p, q, .97f), .011f, rust, 10);
                    f.box(p, {.07f, .05f, .1f}, rust, .003f);
                    f.box(q - Z * .035f, {.13f, .15f, .012f}, rust, .002f);
                    f.rod(q + Vec3{.035f, .03f, -.3f}, q + Vec3{.035f, .03f, .09f}, .011f, rust, 8);
                } else {
                    stock({x, .1f, .66f}, {x, out - .05f, .045f}, {.038f, .089f}, r.chance(.6f) ? pine : aged);
                    stock({x + .045f, .08f, .05f}, {x + .045f, out + .06f, .05f}, {.038f, .089f}, r.chance(.5f) ? pine : aged);
                    float lean = r.range(-.03f, .03f);
                    stock({x + .02f, out + .03f, -.35f}, {x + .02f + lean, out + .045f, r.range(.2f, .34f)}, {.045f, .045f}, aged, X);
                }
            }
            for (int i = 0; i <= shut; i++)
                for (float z : {.255f, .63f}) {
                    if (i == 0 || i == n) continue;
                    Rng r(seed.child("tie", k * 64 + i * 2 + (z > .5f)));
                    float x = a + i * kPanel, in = r.range(.42f, .55f);
                    auto g = tie.local(w);
                    g.rod({x, .19f, z}, {x, -in, z + r.range(-.02f, .01f)}, .0036f, zinc, 8);
                    g.box({x, .125f, z - .01f}, {.05f, .012f, .115f}, rust, .002f);
                    g.rod({x, .17f, z}, {x, .19f, z}, .0085f, zinc, 8);
                    g.rod({x, -.024f, z}, {x, -.001f, z}, .0085f, dark, 12, 0, 1.5f);
                }
            // Outside corners lock with a steel angle.
            for (float x : {a, b}) hw.local(w).box({x, .035f, kTall / 2}, {.012f, .075f, kTall + .01f}, rust, .002f);
        }
    }

    void lattice() {
        float ex = fx - .075f, ey = fy - .075f;
        constexpr float pitch = .2f;
        int cx = int(2 * ex / pitch), cy = int(2 * ey / pitch);
        // The upper mat is being placed from the left.
        float reach = .28f * fx;
        for (int layer = 0; layer < 2; layer++) {
            float z = layer ? kHigh : kLow, r0 = layer ? .0095f : .0111f;
            float end = layer ? reach : ex;
            for (int j = 0; j <= cy; j++) {
                Rng r(seed.child("long bar", layer * 512 + j));
                float y = -ey + (2 * ey) * j / cy + r.range(-.014f, .014f), skew = r.range(-.012f, .012f);
                float x1 = layer ? end + r.range(-.02f, .75f) + .35f * float(j % 2) : end + r.range(-.03f, .02f);
                float x0 = -ex + r.range(-.02f, .02f), lift = r.range(-.004f, .003f);
                run({x0, y - skew, z}, {x1, y + skew, z + lift}, r0, seed.child("long steel", layer * 512 + j));
            }
            for (int i = 0; i <= cx; i++) {
                Rng r(seed.child("cross bar", layer * 512 + i));
                float x = -ex + (2 * ex) * i / cx + r.range(-.014f, .014f), skew = r.range(-.012f, .012f);
                if (x > end + .02f) continue;
                float y0 = -ey + r.range(-.02f, .02f), y1 = ey + r.range(-.02f, .02f);
                run({x - skew, y0, z + 2 * r0}, {x + skew, y1, z + 2 * r0}, r0, seed.child("cross steel", layer * 512 + i));
                for (int j = i % 2; j <= cy; j += 2) {
                    float y = -ey + (2 * ey) * j / cy, yaw = r.range(0, kTwoPi);
                    if (r.chance(.12f)) continue;
                    place(knot, at(x, y, z + r0) * Mat4::rotation_z(yaw));
                }
            }
            // Bent standees and cast blocks carry each layer.
            if (layer)
                for (float x = -ex + .5f; x < end; x += 1.1f)
                    for (float y = -ey + .45f; y < ey; y += 1.15f) {
                        uint64_t id = uint64_t((x + 40) * 100) * 4096 + uint64_t((y + 40) * 100);
                        Seed s = seed.child("standee", id);
                        float low = kLow + .03f, high = kHigh - .022f;
                        run({x - .2f, y, high}, {x + .2f, y, high}, .0065f, s.child(0));
                        for (float t : {-.2f, .2f}) run({x + t, y, high}, {x + t * 1.25f, y, low}, .0065f, s.child(t > 0)), run({x + t * 1.25f, y - .15f, low}, {x + t * 1.25f, y + .15f, low}, .0065f, s.child(3 + (t > 0)));
                    }
            else
                for (float x = -ex + .3f; x < ex; x += .9f)
                    for (float y = -ey + .3f; y < ey; y += .9f) place(dobie, at(x, y, -.002f) * Mat4::rotation_z(kPi / 4 + .08f * std::sin(x * 31 + y * 17)));
        }
        // Loose bars rest across the finished mat, ready to thread in.
        for (int k = 0; k < 11; k++) {
            Rng r(seed.child("loose bar", k));
            float y = -.4f + .034f * k + r.range(-.03f, .03f), skew = r.range(-.12f, .12f), shift = r.range(-.3f, .3f);
            run({-ex + .7f + shift, y - skew, kHigh + .05f + .008f * float(k % 3)}, {reach - .1f + shift, y + skew, kHigh + .05f + .008f * float(k % 3)}, .0095f, seed.child("loose steel", k));
        }
    }

    void starters() {
        // Column cages tied into the lower mat.
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++) {
                Seed key = seed.child("cage", i * 2 + j);
                Rng r(key);
                float x = (i - 1) * .64f * fx, y = (j ? .47f : -.47f) * fy, lx = r.range(-.018f, .018f), ly = r.range(-.018f, .018f), h = r.range(2.25f, 2.42f);
                constexpr float half = .215f;
                auto lean = [&](Vec3 p) { return p + Vec3{lx * p.z, ly * p.z, 0}; };
                int n = 0;
                for (int a = -1; a <= 1; a++)
                    for (int b = -1; b <= 1; b++) {
                        if (!a && !b) continue;
                        // Alternate laps stagger between two lengths.
                        float top = h - .42f * float((a + b + 2) % 2) + r.range(-.03f, .03f);
                        Vec3 foot{x + a * half, y + b * half, kLow + .04f}, tip = lean({x + a * half, y + b * half, top});
                        run(foot, tip, .0125f, key.child("bar", n));
                        run(foot, foot + Vec3{a ? a * .32f : 0, a ? 0 : b * .32f, 0}, .0125f, key.child("foot", n));
                        crown(r, tip);
                        n++;
                    }
                int hoop = 0;
                for (float z = .2f; z < 1.78f; z += hoop < 4 ? .12f : .2f, hoop++) {
                    float o = half + .0165f, twist = r.range(-.006f, .006f);
                    Vec3 c[] = {lean({x - o, y - o, z + twist}), lean({x + o, y - o, z}), lean({x + o, y + o, z - twist}), lean({x - o, y + o, z})};
                    for (int e = 0; e < 4; e++) run(c[e], c[(e + 1) % 4], .0052f, key.child("hoop", hoop * 4 + e));
                    run(c[0], c[0] + Vec3{.09f, .09f, .004f}, .0052f, key.child("hook", hoop));
                }
            }
        // Wall starters follow the rear and left forms.
        float ey = fy - .2f, ex = fx - .2f;
        auto row = [&](Vec3 a, Vec3 b, Seed key) {
            int n = int(length(b - a) / .305f);
            float level = 1.36f;
            for (int k = 0; k <= n; k++) {
                Rng r(key.child("starter", k));
                Vec3 p = lerp(a, b, float(k) / n), in = Vec3{-p.x, -p.y, 0};
                in = std::abs(b.x - a.x) > std::abs(b.y - a.y) ? Vec3{0, in.y > 0 ? 1.f : -1.f, 0} : Vec3{in.x > 0 ? 1.f : -1.f, 0, 0};
                float lx = r.range(-.03f, .03f), ly = r.range(-.03f, .03f), top = level + r.range(-.05f, .05f);
                Vec3 tip{p.x + lx, p.y + ly, top};
                run({p.x, p.y, kLow + .04f}, tip, .0079f, key.child("steel", k));
                run({p.x, p.y, kLow + .04f}, Vec3{p.x, p.y, kLow + .04f} + in * .38f, .0079f, key.child("leg", k));
                crown(r, tip);
            }
            for (float z : {.78f, 1.08f}) run(a + Z * z, b + Z * (z + .012f), .0079f, key.child("tie", int(z * 10)));
        };
        row({-ex, -ey, 0}, {ex, -ey, 0}, seed.child("rear"));
        row({-ex, -ey + .3f, 0}, {-ex, ey, 0}, seed.child("left"));
    }

    void stock() {
        auto f = group("Layout and stock", gear);
        // Unset panels lie by the open module.
        float px = fx - kPanel, py = fy + .62f;
        for (float s : {-.42f, .42f}) f.box({px + s, py, .035f}, {.09f, .82f, .09f}, aged, .003f, s);
        for (int k = 0; k < 4; k++) {
            Rng r(seed.child("spare panel", k));
            float dx = r.range(-.05f, .05f), dy = r.range(-.03f, .03f), yaw = r.range(-.04f, .04f), tone = r.range(.65f, 1.25f);
            place(panel, at(px + dx, py + kTall / 2 + dy, .08f + .066f * k) * Mat4::rotation_z(yaw) * Mat4::rotation_x(kHalfPi), tone);
        }
        // Batter boards hold the building lines over two corners.
        CurveSet line;
        line.name = "Mason lines";
        line.type = CurveSet::CurveType::RoundBSpline;
        line.material = coat("mason_twine", {.62f, .2f, .3f}, .6f, .7f);
        line.part = gear;
        int id = 0;
        auto lumber = [&](Vec3 a, Vec3 b, Vec2 s, Vec3 hint = Z) { board(f, seed.child("batter", id++), a, b, s, pine, hint); };
        float bx = outX - .1f, by = outY - .05f;
        for (float sx : {-1.f, 1.f}) {
            float x = sx * bx;
            for (float y : {-by + .1f, -by + 1.05f}) lumber({x, y, -.35f}, {x, y, 1.02f}, {.045f, .045f}, X);
            lumber({x + sx * .035f, -by, .9f}, {x + sx * .035f, -by + 1.15f, .9f}, {.022f, .14f});
        }
        float ly = -fy;
        std::vector<Vec3> pts;
        for (int k = 0; k <= 10; k++) {
            float t = k / 10.f;
            pts.push_back({lerpf(-bx - .06f, bx + .06f, t), ly, .975f - .05f * t * (1 - t)});
        }
        line.add_strand(pts, std::vector<float>(pts.size(), .0016f));
        asset.curves.push_back(std::move(line));
        // Bar bundle, nail pail and spare caps along the right side.
        float rx = fx + .28f;
        for (int k = 0; k < 7; k++) {
            Rng r(seed.child("cut stock", k));
            float yaw = r.range(0, kPi), len = r.range(.2f, .85f), x = r.range(-fx, fx), y = (k % 2 ? 1 : -1) * (fy + r.range(.3f, 1.1f));
            Vec3 d{std::cos(yaw) * len / 2, std::sin(yaw) * len / 2, 0}, c{x, y, .03f};
            board(f, seed.child("offcut", k), c - d, c + d, {.089f, .038f}, k % 3 ? pine : aged);
        }
        Vec3 pail{px - 1.05f, py - .1f, .01f};
        f.offset(pail.x, pail.y, pail.z).add(geom_ops::make_hollow_cylinder(.135f, .142f, .35f, 28, 1, orange, gear));
        f.rod(pail, pail + Z * .24f, .136f, dark, 28);
        for (int k = 0; k < 17; k++) {
            Rng r(seed.child("spare cap", k));
            Vec2 d = r.disk();
            bool in = k < 9;
            Vec3 p = pail + Vec3{d.x * (in ? .1f : .42f), d.y * (in ? .1f : .32f), in ? .26f + .03f * r.uniform() : .05f};
            float a = r.range(0, kTwoPi), b = r.range(.3f, 1.9f);
            place(cap, Mat4::translation(p) * Mat4::rotation_z(a) * Mat4::rotation_x(b), r.range(.8f, 1.1f));
        }
        for (int k = 0; k < 16; k++) {
            Rng r(seed.child("bundle", k));
            float y = -.6f + r.range(-.3f, .3f), x = rx + .72f + .025f * float(k % 6), z = .1f + .02f * float(k / 6), skew = r.range(-.03f, .03f);
            run({x, y - 1.6f, z}, {x + skew, y + 1.6f, z}, .0095f, seed.child("bundle steel", k));
        }
        for (float y : {-1.7f, .4f}) f.box({rx + .78f, y, .03f}, {.45f, .09f, .09f}, aged, .003f);
    }

    void ground() {
        float gx = outX + 1.05f, gy = outY + 1.05f;
        Vec2 heap{-outX * .35f, -outY - .3f};
        apron(base, {0, 0, 0}, {gx, gy}, .055f, [&](Vec3 p, SurfaceAttrs &a, Vec4 &c) {
            float edge = std::max(std::abs(p.x) - outX, std::abs(p.y) - outY) + .5f * gradient_noise(phase + p * 1.7f);
            float stone = smoothstep(.45f, -.1f, edge), damp = smoothstep(.1f, .45f, fbm(phase + p * .5f, 4));
            Vec3 o{(p.x - heap.x) / 2.6f, (p.y - heap.y) / .42f, 0};
            float spoil = std::exp(-dot(o, o)) * (.8f + .55f * fbm(phase + p * 2.1f, 5));
            c = mix({.115f, .079f, .049f, .175f}, {.15f, .139f, .122f, .185f}, stone);
            c = mix(c, {.075f, .05f, .031f, .12f}, .5f * damp);
            c = mix(c, {.09f, .06f, .036f, .145f}, saturate(2.2f * spoil));
            a.moisture = env.moisture * .4f * damp;
            return -.012f * stone + .3f * spoil + .05f * spoil * gradient_noise(phase + p * 5);
        });
        int cols = int(2 * outX), rows = int(2 * outY);
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < cols; i++) {
                Rng r(seed.child("spread", j * 64 + i));
                tile(r, {i + .5f - .5f * cols, j + .5f - .5f * rows, -.006f}, !i || !j || i == cols - 1 || j == rows - 1);
            }
        for (int i = 0; i < 3600; i++) {
            Rng r(seed.child("ballast", i));
            float x = r.range(-gx, gx), y = r.range(-gy, gy), q = r.uniform(), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            float out = std::max(std::abs(x) - outX, std::abs(y) - outY), size = .01f + .04f * q * q * q;
            if (rim < .35f || out < -.1f || !r.chance(std::exp(-std::max(out, 0.f) / .55f))) continue;
            stone(r, {x, y, .004f}, size);
        }
        tufts(weeds, 220, [&](Rng &r) {
            float x = r.range(-gx, gx), y = r.range(-gy, gy), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            bool ok = r.chance(smoothstep(1.1f, .25f, rim));
            return Vec4{x, y, 0, ok ? r.range(.7f, 1.7f) : 0};
        });
    }

    void build() {
        asset.meshes.reserve(40);
        tune(zinc).metallic = .5f;
        tune(rail).weathering_tint = {.13f, .065f, .035f};
        quarry(base, {.185f, .175f, .157f}, .215f, 2);
        gravel(620, {.011f, .036f});
        ribbed(mats, rebar);
        mushroom(caps, orange);
        kitParts();
        formwork();
        lattice();
        starters();
        stock();
        ground();
        CutoutVolume cut;
        cut.half_extents = {outX + 1, outY + 1, 1};
        cut.target_z = -.06f;
        cut.blend_width = 2.5f;
        asset.cutouts.push_back(cut);
        auto &h = asset.terrain_hint;
        h.patch_radius = 34;
        h.accent_radius = 0;
        h.slope_deg = .7f;
        h.relief_amplitude = .26f;
        h.grass_density = .4f;
        h.preferred_camera_dist = 11;
        h.preferred_target_z = .75f;
        complete(14500);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "concrete_rebar_footing_cage";
    asset.category = "structure.construction";
    Footing{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_rebar_footing_cage", "structure.construction",
                    "Braced footing formwork over crushed stone with tied reinforcing mats, column cages and capped starter bars",
                    generate)
