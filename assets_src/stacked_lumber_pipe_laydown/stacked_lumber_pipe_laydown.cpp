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
    void board(Frame f, Seed key, Vec3 a, Vec3 b, Vec2 size, MaterialId id, Vec3 hint = Z) {
        Rng r(key);
        float tint = r.range(-.8f, .7f), roll = r.range(-.006f, .006f);
        f.along(a, b, hint).local(Mat4::rotation_z(roll)).box({}, {size.x, size.y, length(b - a)}, id, .003f, tint);
    }
    void cone(Frame f, Vec3 p, MaterialId orange, MaterialId band, MaterialId black) {
        auto g = f.offset(p.x, p.y, .012f).local(Mat4::rotation_z(p.z));
        g.box({0, 0, .015f}, {.36f, .36f, .03f}, black, .008f);
        auto shell = [&](float lo, float hi, float out, MaterialId id) {
            g.add(grid(36, 14, id, f.part, [&](float u, float v, SurfaceAttrs &a) {
                float t = u * kTwoPi, k = lerpf(lo, hi, v), R = lerpf(.135f, .024f, k) + out;
                a.color_jitter = -.5f * std::exp(-k * 6) + .3f * gradient_noise(phase + Vec3{p.x + t, k * 9, 0});
                return Vec3{R * std::cos(t), R * std::sin(t), .028f + .68f * k};
            }));
        };
        shell(0, 1, 0, orange);
        shell(.52f, .72f, .0014f, band);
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

struct Laydown : Kit {
    float hx = .5f * clampf(params.get_float("length", 10), 9, 20), hy = .5f * clampf(params.get_float("width", 8), 7, 16);

    PartId studs = asset.register_part("Framing lumber packs", "material.lumber");
    PartId sheets = asset.register_part("Structural panel bundles", "material.sheet_goods");
    PartId wraps = asset.register_part("Lumber wrap", "material.packaging");
    PartId bands = asset.register_part("Steel banding", "material.strapping");
    PartId dunnage = asset.register_part("Dunnage and chocks", "material.dunnage");
    PartId hdpe = asset.register_part("Corrugated HDPE pipe", "material.pipe_plastic");
    PartId rcp = asset.register_part("Reinforced concrete pipe", "material.pipe_concrete");
    PartId safety = asset.register_part("Cones and barrier tape", "object.safety");
    PartId yard = asset.register_part("Compacted gravel yard", "ground.gravel");
    PartId weeds = asset.register_part("Yard edge weeds", "vegetation.grass");

    MaterialId spruce = timber("kiln_dried_spruce", {.42f, .295f, .165f}, .54f, .78f);
    MaterialId strand = timber("strand_board", {.3f, .19f, .092f}, .44f, .74f);
    MaterialId flakes = timber("surface_flakes", {.36f, .235f, .115f}, .49f, .7f);
    MaterialId pale = timber("pale_flakes", {.47f, .33f, .18f}, .56f, .7f);
    MaterialId umber = timber("bark_flakes", {.17f, .092f, .044f}, .32f, .74f);
    MaterialId fir = timber("fir_plywood", {.41f, .275f, .15f}, .52f, .76f);
    MaterialId edgeGreen = coat("sealed_edge_green", {.035f, .16f, .085f}, .3f, .7f);
    MaterialId edgeRed = coat("sealed_edge_red", {.29f, .045f, .03f}, .36f, .7f);
    MaterialId block = timber("dunnage_timber", {.155f, .113f, .074f}, .29f, .88f);
    MaterialId strap = finish(B::GalvanizedSteel, "blued_strap", {.075f, .08f, .09f}, .1f, .42f);
    MaterialId ink = coat("stencil_ink", {.028f, .027f, .03f}, .05f, .8f);
    MaterialId film = coat("lumber_wrap_film", {.56f, .565f, .55f}, .55f, .38f);
    MaterialId poly = coat("carbon_black_hdpe", {.024f, .024f, .025f}, .032f, .42f);
    MaterialId liner = coat("pipe_liner", {.036f, .036f, .037f}, .044f, .36f);
    MaterialId cast = concrete("precast_pipe", {.265f, .252f, .222f}, .285f);
    MaterialId orange = coat("cone_orange", {.62f, .085f, .011f}, .6f, .48f);
    MaterialId white = coat("reflective_white", {.6f, .59f, .56f}, .6f, .45f);
    MaterialId black = coat("base_rubber", {.026f, .025f, .024f}, .035f, .85f);
    MaterialId yellow = coat("barrier_tape", {.66f, .43f, .02f}, .62f, .45f);

    // Profile points hold radius and axial distance. The section is turned about z.
    static Mesh turn(const std::vector<Vec2> &line, int n, MaterialId id, PartId part, Vec3 seed, float grit) {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (size_t k = 0; k + 1 < line.size(); k++) {
            Vec2 a = line[k], b = line[k + 1];
            geom_ops::append_mesh(m, grid(n, 1, id, part, [&](float u, float v, SurfaceAttrs &s) {
                float t = u * kTwoPi, r = lerpf(a.x, b.x, v), z = lerpf(a.y, b.y, v);
                Vec3 p{r * std::cos(t), r * std::sin(t), z};
                s.color_jitter = grit * fbm(seed + p * 2.6f, 4);
                return p;
            }));
        }
        return m;
    }

    // Bands bite into the corners and carry a crimped seal.
    void strapping(Frame f, Vec3 size, std::initializer_list<float> at_) {
        auto g = f.as(bands);
        float w = size.y / 2 + .002f;
        for (float x : at_) {
            for (float s : {-1.f, 1.f}) g.box({x, s * w, size.z / 2}, {.032f, .0022f, size.z + .004f}, strap);
            for (float z : {-.0015f, size.z + .0015f}) g.box({x, 0, z}, {.032f, size.y + .006f, .0022f}, strap);
            g.box({x, .18f * size.y, size.z + .0045f}, {.036f, .06f, .005f}, strap, .001f, .5f);
            for (float s : {-1.f, 1.f}) {
                g.box({x, s * (w + .0015f), size.z - .03f}, {.075f, .002f, .06f}, black);
                g.box({x, s * (w - .028f), size.z + .0032f}, {.075f, .06f, .002f}, black);
            }
        }
    }

    void bearers(Frame f, Seed key, float half, float deep, float x0, float height) {
        for (float s : {-1.f, 0.f, 1.f}) {
            Rng r(key.child("bearer", int(s) + 1));
            float yaw = r.range(-.04f, .04f), over = r.range(-.04f, .08f), tint = r.range(-.7f, .6f);
            f.as(dunnage).offset(x0 + s * half, over * .5f, -height / 2 - .001f).local(Mat4::rotation_z(yaw)).box({}, {.095f, deep + .12f + over, height}, block, .004f, tint);
        }
    }

    size_t stick = 0;
    void lumber() {
        stick = asset.instances.size();
        for (int k = 0; k < 4; k++) {
            Prototype p;
            p.name = "Dimension lumber";
            Rng r(seed.child("stick", k));
            float bow = r.range(-.003f, .003f);
            Mesh m;
            m.default_material = spruce;
            m.default_part = studs;
            Frame f{m, studs};
            for (int j = 0; j < 4; j++) {
                float a = j / 4.f - .5f, b = a + .25f;
                f.bar({a, bow * (1 - 4 * a * a), 0}, {b, bow * (1 - 4 * b * b), 0}, {.0888f, .038f}, spruce, .0035f, r.range(-.12f, .12f));
            }
            for (size_t i = 0; i < m.positions.size(); i++) m.attrs[i].color_jitter = clampf(m.attrs[i].color_jitter + .5f * gradient_noise(phase + Vec3{m.positions[i].x * 3, k * 5.f, m.positions[i].z * 40}), -1, 1);
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
    }
    // Returns the pack size so banding and wrap can follow it.
    Vec3 pack(Frame f, Seed key, float length, int wide, int high) {
        constexpr float w = .0902f, t = .0394f;
        for (int j = 0; j < high; j++)
            for (int i = 0; i < wide; i++) {
                // Only the ends of buried boards can be seen.
                bool buried = i > 1 && i < wide - 2 && j > 1 && j < high - 2;
                Rng r(key.child(j * 64 + i));
                float dx = r.range(-.012f, .012f), dy = r.range(-.0016f, .0016f), tone = r.range(.62f, 1.22f), warm = r.range(-.08f, .1f);
                int kind = r.range_int(0, 3);
                InstanceState s;
                s.tint_scale = {tone * (1 + .5f * warm), tone, tone * (1 - warm)};
                s.nir_scale = lerpf(1, tone, .5f);
                Mat4 xf = f.xf * at(dx, (i - .5f * (wide - 1)) * w + dy, (j + .5f) * t);
                if (!buried)
                    asset.instances[stick + kind].add(xf * Mat4::scale({length, 1, 1}), s);
                else
                    for (float e : {-1.f, 1.f}) asset.instances[stick + kind].add(xf * at(e * (length / 2 - .1f), 0, 0) * Mat4::scale({.2f, 1, 1}), s);
            }
        // Dark filler closes the core behind the outer courses.
        f.box({0, 0, high * t / 2}, {length - .3f, (wide - 3) * w, (high - 3) * t}, ink);
        return {length, wide * w, high * t};
    }

    void cover(Frame f, Vec3 size, Seed key) {
        // Wrap hangs to a ragged hem on both sides and is folded over the ends.
        Vec3 n = Rng(key).unit_sphere() * 29;
        std::vector<Vec4> color;
        float hang = size.z * .86f, over = size.y / 2 + hang;
        auto skin = grid(190, 110, film, wraps, [&](float u, float v, SurfaceAttrs &a) {
            float x = (u - .5f) * (size.x + .03f), q = (.5f - v) * 2 * over, side = q < 0 ? -1.f : 1.f;
            float reach = std::abs(q), drop = std::max(0.f, reach - size.y / 2);
            float ragged = 1 + .06f * fbm(n + Vec3{x * 1.4f, side, 0}, 3);
            float crease = .008f * ridged_fbm(n + Vec3{x * 2.1f, q * 3.3f, 0}, 4) + .006f * gradient_noise(n + Vec3{x * 9, q * 5, 2});
            Vec3 p = drop > 0 ? Vec3{x, side * (size.y / 2 + .006f + crease + .03f * drop * (.5f + gradient_noise(n + Vec3{x * 1.8f, side * 4, 1}))), size.z - drop * ragged}
                              : Vec3{x, q, size.z + .005f + crease};
            float round = .02f;
            if (drop > 0 && drop < round) p.z = size.z + .003f - drop * drop / round;
            // Printed colour bars repeat along the roll, without lettering.
            float bar = float(std::abs(std::remainder(x + .25f, 1.22f)) < .13f), stripe = float(std::abs(reach - size.y * .32f) < .035f) + float(std::abs(drop - size.z * .62f) < .05f);
            Vec4 c{.55f, .555f, .54f, .55f};
            c = mix(c, {.03f, .085f, .24f, .17f}, .92f * std::min(1.f, stripe));
            c = mix(c, {.03f, .085f, .24f, .17f}, .92f * bar * float(reach < size.y * .24f));
            float dust = saturate(wear * (.45f + 1.1f * fbm(n + p * 2.3f, 4)));
            color.push_back(mix(c, {.25f, .2f, .145f, .3f}, .45f * dust));
            a.color_jitter = .25f * gradient_noise(n + p * 6);
            return p;
        });
        skin.vertex_albedo = std::move(color);
        skin.double_sided = true;
        Mesh placed;
        placed.name = "Lumber wrap";
        geom_ops::append_mesh(placed, skin, f.xf);
        placed.name = "Lumber wrap";
        asset.meshes.push_back(std::move(placed));
    }

    void packs() {
        auto f = group("Lumber dunnage and bands", dunnage);
        constexpr float lift = .1f;
        struct Lot { float x, y, yaw, length; int wide, high; bool wrapped; };
        const Lot lots[] = {{-2.35f, 2.72f, .012f, 4.88f, 13, 17, false}, {-2.4f, 1.18f, -.016f, 4.88f, 13, 13, true}};
        for (int k = 0; k < 2; k++) {
            auto &l = lots[k];
            Seed key = seed.child("pack", k);
            auto g = f.local(at(l.x, l.y, lift + .012f) * Mat4::rotation_z(l.yaw));
            bearers(g, key, 1.8f, 1.16f, 0, lift);
            Vec3 size = pack(g, key, l.length, l.wide, l.high);
            strapping(g, size, {-1.75f, 0, 1.75f});
            if (l.wrapped) {
                cover(g, size, key.child("wrap"));
                continue;
            }
            // A shorter opened pack rides on stickers above the first.
            auto top = g.local(at(-.42f, .02f, size.z + lift + .003f) * Mat4::rotation_z(.022f));
            bearers(top, key.child("upper"), 1.5f, 1.14f, 0, lift);
            Vec3 second = pack(top, key.child("upper"), 3.66f, 13, 9);
            strapping(top, second, {-1.3f, 1.3f});
            // Grade stamps on the outward narrow faces.
            for (int i = 0; i < 26; i++) {
                Rng r(key.child("stamp", i));
                float x = r.range(-2.3f, 2.3f), z = (r.range_int(1, l.high - 2) + .5f) * .0394f;
                for (float dx : {-.03f, .0f, .028f}) g.box({x + dx, size.y / 2 + .0006f, z}, {.018f, .0016f, .016f}, ink);
            }
        }
        // Pulled boards lean against the pack and lie in the gravel.
        for (int k = 0; k < 6; k++) {
            Rng r(seed.child("pulled", k));
            float y = 3.72f + .1f * k + r.range(-.03f, .03f), x = -3 + r.range(-.5f, .5f), half = r.range(.7f, 1.7f), skew = r.range(-.09f, .09f);
            board(f, seed.child("pulled board", k), {x - half, y - skew * half, .036f}, {x + half, y + skew * half, .036f}, {.089f, .038f}, spruce);
        }
    }

    void panels() {
        auto f = group("Panel dunnage and marks", dunnage);
        auto sheet = [&](const char *name, MaterialId core, MaterialId edge) {
            Prototype p;
            p.name = name;
            Frame g{p.meshes.emplace_back(), sheets};
            g.box({0, 0, 0}, {2.438f, 1.219f, .0106f}, edge, .0012f);
            for (float s : {-1.f, 1.f}) g.add(grid(12, 6, core, sheets, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 q{(u - .5f) * 2.43f, (v - .5f) * 1.211f * s, s * .0056f};
                a.color_jitter = .6f * gradient_noise(phase + q * 3);
                return q;
            }));
            return repeat(std::move(p));
        };
        size_t osb = sheet("Oriented strand board", strand, edgeGreen), plywood = sheet("Sheathing plywood", fir, edgeRed), raw = sheet("Unsealed plywood", fir, fir);
        auto stack = [&](Frame g, size_t kind, int count, Seed key) {
            for (int k = 0; k < count; k++) {
                Rng r(key.child(k));
                float dx = r.range(-.005f, .005f), dy = r.range(-.005f, .005f), yaw = r.range(-.0018f, .0018f), tone = r.range(.8f, 1.15f);
                if (k == count - 1) yaw = .012f, dx += .02f;
                place(kind, g.xf * at(dx, dy, (k + .5f) * .0118f) * Mat4::rotation_z(yaw), tone);
            }
            return count * .0118f;
        };
        auto marks = [&](Frame g, float h, Seed key) {
            // Unlettered mill stencils and a sprayed count slash cross the edges.
            for (float s : {-1.f, 1.f}) {
                auto e = g.local(Mat4::rotation_z(s > 0 ? 0 : kPi)).offset(0, .6125f, 0);
                e.local(at(-.62f, 0, h / 2) * Mat4::rotation_y(.62f)).box({}, {.03f, .014f, h * .95f}, white);
                for (int row = 0; row < 3; row++)
                    for (int k = 0; k < 9; k++) {
                        Rng r(key.child("glyph", row * 16 + k + (s > 0 ? 64 : 0)));
                        float w = r.range(.018f, .04f);
                        if (r.chance(.15f)) continue;
                        e.box({.12f + k * .056f, 0, h * (.72f - .2f * row)}, {w, .0135f, h * (row ? .06f : .12f)}, ink);
                    }
            }
        };
        // Strand board rides two units high with timber between.
        auto a = f.local(at(2.0f, 2.62f, .112f) * Mat4::rotation_z(-.02f));
        bearers(a, seed.child("osb bearer"), .95f, 1.2f, 0, .1f);
        float h0 = stack(a, osb, 44, seed.child("osb", 0));
        strapping(a, {2.44f, 1.224f, h0}, {-.72f, .72f});
        marks(a, h0, seed.child("osb marks", 0));
        auto b = a.local(at(.03f, -.025f, h0 + .094f) * Mat4::rotation_z(.03f));
        bearers(b, seed.child("osb bearer", 1), .95f, 1.18f, 0, .09f);
        float h1 = stack(b, osb, 31, seed.child("osb", 1));
        marks(b, h1, seed.child("osb marks", 1));
        strapping(b, {2.44f, 1.224f, h1}, {-.72f, .72f});
        chips(b.local(at(.02f, 0, h1 - .0003f) * Mat4::rotation_z(.012f)));
        auto c = f.local(at(4.12f, 2.42f, .112f) * Mat4::rotation_z(kHalfPi + .025f));
        bearers(c, seed.child("ply bearer"), .95f, 1.2f, 0, .1f);
        float h2 = stack(c, plywood, 36, seed.child("ply", 0));
        strapping(c, {2.44f, 1.224f, h2}, {-.72f, .72f});
        marks(c, h2, seed.child("ply marks"));
        // A few loose sheets sit skewed on the open bundle.
        for (int k = 0; k < 3; k++) {
            Rng r(seed.child("loose sheet", k));
            float dx = r.range(-.05f, .05f), dy = r.range(-.04f, .04f), yaw = r.range(-.05f, .05f), tone = r.range(.85f, 1.2f);
            place(raw, c.xf * at(dx, dy, h2 + .012f + .0125f * k) * Mat4::rotation_z(yaw), tone);
        }
    }

    // Pressed strands show as overlapping slivers on the exposed sheet.
    void chips(Frame f) {
        Mesh m;
        m.default_material = flakes;
        m.default_part = sheets;
        const MaterialId tones[] = {flakes, strand, pale, umber};
        for (int k = 0; k < 4200; k++) {
            Rng r(seed.child("flake", k));
            float len = r.range(.05f, .13f), wide = r.range(.008f, .03f), yaw = r.normal(0, .5f), z = .0002f + .0009f * r.uniform();
            float x = r.range(-1.215f + len / 2, 1.215f - len / 2), y = r.range(-.59f, .59f), taper = r.range(.5f, 1.f), tint = r.range(-1, 1);
            Vec3 d{std::cos(yaw) * len / 2, std::sin(yaw) * len / 2, 0}, s{-std::sin(yaw) * wide / 2, std::cos(yaw) * wide / 2, 0}, c{x, y, z};
            uint32_t base = m.positions.size();
            for (Vec3 p : {c - d - s, c + d - s * taper, c + d + s, c - d + s * taper}) {
                m.positions.push_back({p.x, clampf(p.y, -.606f, .606f), p.z});
                m.uvs.push_back({p.x, p.y});
                SurfaceAttrs a;
                a.color_jitter = tint;
                m.attrs.push_back(a);
            }
            m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            auto tone = tones[r.range_int(0, 3)];
            m.face_materials.insert(m.face_materials.end(), {tone, tone});
        }
        geom_ops::compute_tangents(m);
        f.add(m);
        // Nail-spacing grid printed on the strength axis.
        for (int k = -5; k <= 5; k++) f.box({k * .2032f, 0, .0014f}, {.004f, 1.2f, .0004f}, ink);
        for (float y : {-.203f, .203f}) f.box({0, y, .0014f}, {2.42f, .004f, .0004f}, ink);
        for (float x : {-.62f, .5f}) {
            f.box({x, .06f, .0014f}, {.3f, .012f, .0004f}, ink);
            f.box({x, -.06f, .0014f}, {.3f, .012f, .0004f}, ink);
            for (int k = 0; k < 6; k++) f.box({x - .12f + .048f * k, 0, .0014f}, {.022f + .006f * float(k % 3), .05f, .0004f}, ink);
        }
    }

    void wedge(Frame f, Vec3 p, float yaw, float tint) {
        // The tall edge bears against the pipe on local +x.
        Mesh m;
        constexpr float l = .2f, h = .115f, w = .055f;
        auto tri = [&](std::initializer_list<Vec3> q) {
            Mesh t;
            t.default_material = block;
            t.default_part = dunnage;
            t.positions.assign(q);
            for (Vec3 v : t.positions) t.uvs.push_back({v.x, v.z});
            t.indices = {0, 1, 2};
            if (t.positions.size() == 4) t.indices.insert(t.indices.end(), {0, 2, 3});
            geom_ops::compute_tangents(t);
            geom_ops::append_mesh(m, t);
        };
        Vec3 a{-l, -w, 0}, b{0, -w, 0}, c{0, -w, h}, d{-l, w, 0}, e{0, w, 0}, g{0, w, h};
        tri({a, b, c});
        tri({d, g, e});
        tri({a, c, g, d});
        tri({b, e, g, c});
        tri({a, d, e, b});
        f.offset(p.x, p.y, p.z).local(Mat4::rotation_z(yaw)).add(m, tint);
    }

    void plastic() {
        // Annular corrugations over a smooth waterway.
        constexpr float crest = .356f, valley = .318f, bore = .3f, pitch = .083f, len = 6.05f;
        std::vector<Vec2> line{{bore, 0}, {valley, 0}, {valley, .03f}};
        int ribs = int((len - .32f) / pitch);
        for (int k = 0; k < ribs; k++) {
            float z = .03f + k * pitch;
            line.insert(line.end(), {{valley, z + .018f}, {crest - .009f, z + .027f}, {crest, z + .034f}, {crest, z + .06f}, {crest - .009f, z + .067f}, {valley, z + .076f}});
        }
        float bell = .03f + ribs * pitch;
        line.insert(line.end(), {{valley, bell}, {crest + .006f, bell + .02f}, {crest + .012f, len - .02f}, {crest + .012f, len}, {crest - .004f, len}, {crest - .004f, len - .16f}, {bore, len - .162f}});
        Prototype p;
        p.name = "Dual-wall drainage pipe";
        auto &m = p.meshes.emplace_back();
        geom_ops::append_mesh(m, turn(line, 48, poly, hdpe, phase, .45f));
        geom_ops::append_mesh(m, turn({{bore, len - .162f}, {bore, 4}, {bore, 2}, {bore, 0}}, 48, liner, hdpe, phase, .3f));
        // Print line and coloured trace stripe follow the crown.
        Frame g{m, hdpe};
        for (int k = 0; k < ribs; k += 1)
            g.local(Mat4::rotation_z(.7f)).box({crest + .0004f, 0, .03f + k * pitch + .047f}, {.0016f, .03f, .024f}, edgeGreen);
        size_t pipe = repeat(std::move(p));
        auto f = group("HDPE dunnage", dunnage);
        constexpr float R = crest + .0125f, gap = .752f, lift = .115f;
        float rise = std::sqrt(4 * R * R - gap * gap / 4), x0 = -4.62f, y0 = -2.35f;
        int id = 0;
        for (int row = 0; row < 3; row++)
            for (int k = 0; k < 3 - row; k++) {
                Rng r(seed.child("hdpe", id++));
                bool flip = (k + row) % 2;
                float shift = r.range(-.07f, .07f), roll = r.range(0, kTwoPi), tone = r.range(.8f, 1.3f);
                float y = y0 + (k - .5f * (2 - row)) * gap, z = lift + R + row * rise;
                Mat4 lay = at(flip ? x0 + len + shift : x0 + shift, y, z) * Mat4::rotation_y(flip ? -kHalfPi : kHalfPi) * Mat4::rotation_z(roll);
                place(pipe, lay, tone);
            }
        for (float x : {x0 + .9f, x0 + 3, x0 + 5.1f}) {
            Rng r(seed.child("pipe bearer", int(x * 10 + 99)));
            f.box({x, y0, lift / 2 - .01f}, {.14f, 2.7f, lift}, block, .005f, r.range(-.6f, .5f));
            for (float s : {-1.f, 1.f}) wedge(f, {x + .02f, y0 + s * (gap + .235f), lift - .01f}, s * -kHalfPi, r.range(-.4f, .6f));
        }
        // Two web slings bind the pyramid.
        for (float x : {x0 + 1.55f, x0 + 4.6f}) {
            std::vector<Vec3> loop;
            auto arc = [&](float cy, float cz, float a, float b) {
                for (int k = 0; k <= 8; k++) {
                    float t = lerpf(a, b, k / 8.f);
                    loop.push_back({x, cy + (R + .006f) * std::cos(t), cz + (R + .006f) * std::sin(t)});
                }
            };
            // Free spans touch the outer pipes along the pyramid flank.
            float lean = kHalfPi - std::atan2(rise, gap / 2);
            arc(y0 + gap, lift + R, -kHalfPi, lean);
            arc(y0, lift + R + 2 * rise, lean, kPi - lean);
            arc(y0 - gap, lift + R, kPi - lean, 1.5f * kPi);
            auto g = f.as(bands);
            for (size_t k = 0; k + 1 < loop.size(); k++)
                if (length(loop[k + 1] - loop[k]) > .004f) g.bar(loop[k], loop[k + 1], {.05f, .004f}, yellow, 0, -.2f, X);
        }
    }

    void concretePipe() {
        constexpr float bore = .305f, wall = .076f, len = 2.44f, R = bore + wall, bell = R + .062f;
        size_t first = asset.instances.size();
        for (int k = 0; k < 3; k++) {
            Prototype p;
            p.name = "Bell and spigot pipe";
            auto &m = p.meshes.emplace_back();
            Vec3 n = phase + Vec3{11.f * k, 0, 0};
            // Spigot shoulder, barrel, flared bell and open socket.
            std::vector<Vec2> line{{bore, 0}, {bore + .035f, 0}, {bore + .042f, .008f}, {bore + .044f, .085f}, {R - .004f, .09f}, {R, .1f}};
            for (int j = 1; j <= 14; j++) line.push_back({R, .1f + j * .13f});
            line.insert(line.end(), {{R + .01f, 2.05f}, {bell - .012f, 2.2f}, {bell, 2.23f}, {bell, len - .012f}, {bell - .012f, len}, {bore + .068f, len}, {bore + .054f, len - .1f}, {bore, len - .104f}});
            geom_ops::append_mesh(m, turn(line, 56, cast, rcp, n, .9f));
            std::vector<Vec2> inner;
            for (int j = 0; j <= 10; j++) inner.push_back({bore, lerpf(len - .104f, 0, j / 10.f)});
            geom_ops::append_mesh(m, turn(inner, 56, cast, rcp, n + Vec3(3), .7f), Mat4{}, -.15f);
            Frame g{m, rcp};
            // Painted strength class and a grouted lifting hole.
            g.local(Mat4::rotation_z(1.1f)).rod({R - .02f, 0, 1.3f}, {R + .0012f, 0, 1.3f}, .03f, black, 16);
            for (int j = 0; j < 5; j++) g.local(Mat4::rotation_z(.5f + .055f * j)).box({R + .0006f, 0, .8f}, {.0016f, .013f, .09f - .02f * float(j % 2)}, ink);
            repeat(std::move(p));
        }
        auto f = group("RCP dunnage", dunnage);
        constexpr float gap = .905f, lift = .115f;
        float rise = std::sqrt(4 * R * R - gap * gap / 4), x0 = 3.1f, y0 = -1.95f;
        int id = 0;
        for (int row = 0; row < 2; row++)
            for (int k = 0; k < 3 - row; k++) {
                Rng r(seed.child("rcp", id));
                bool flip = (k + row) % 2;
                float shift = r.range(-.04f, .04f), roll = r.range(0, kTwoPi), tone = r.range(.82f, 1.14f);
                float x = x0 + (k - .5f * (2 - row)) * gap, z = lift + R + row * rise;
                Mat4 lay = at(x, y0 + (flip ? -len / 2 : len / 2) + shift, z) * Mat4::rotation_x(flip ? -kHalfPi : kHalfPi) * Mat4::rotation_z(roll);
                place(first + id++ % 3, lay, tone);
            }
        for (float y : {y0 - .6f, y0 + .6f}) {
            Rng r(seed.child("rcp bearer", y > y0));
            f.box({x0, y, lift / 2 - .01f}, {3.05f, .14f, lift}, block, .005f, r.range(-.6f, .5f));
            for (int k = -1; k <= 1; k++)
                for (float s : {-1.f, 1.f}) wedge(f, {x0 + k * gap + s * .235f, y, lift - .01f}, s > 0 ? kPi : 0, r.range(-.4f, .6f));
        }
    }

    void barriers() {
        auto f = group("Traffic cones", safety);
        const Vec3 cones[] = {{-4.72f, 3.62f, .3f}, {.12f, 3.7f, -.4f}, {4.7f, 3.72f, .7f}, {4.75f, -.35f, .1f}, {4.72f, -3.65f, .5f}, {-4.75f, -3.72f, -.2f}, {1.05f, .35f, .9f}};
        for (auto c : cones) cone(f, c, orange, white, black);
        // Barrier tape sags and twists between the front cones.
        for (int k = 0; k < 2; k++) {
            Vec3 a{cones[k].x, cones[k].y, .69f}, b{cones[k + 1].x, cones[k + 1].y, .69f};
            Vec3 n = phase + Vec3{0, 0, 7.f * k};
            f.add(grid(90, 2, yellow, safety, [&](float u, float v, SurfaceAttrs &s) {
                Vec3 p = lerp(a, b, u) - Z * (.62f * u * (1 - u) * 2.1f);
                float t = 1.3f * gradient_noise(n + X * (u * 5)) + kPi * smoothstep(.55f, .66f, u);
                s.color_jitter = .3f * gradient_noise(n + X * (u * 30));
                return p + Vec3{0, std::sin(t), std::cos(t)} * ((v - .5f) * .075f);
            }));
            for (int j = 0; j < 16; j++) {
                float u = (j + .5f) / 16;
                // The print shows on both faces of the film.
                for (float side : {-1.f, 1.f})
                    f.add(grid(3, 2, ink, safety, [&](float s, float v, SurfaceAttrs &) {
                        float q = u + side * (s - .5f) * .022f + (v - .5f) * .012f;
                        Vec3 p = lerp(a, b, q) - Z * (.62f * q * (1 - q) * 2.1f);
                        float t = 1.3f * gradient_noise(n + X * (q * 5)) + kPi * smoothstep(.55f, .66f, q);
                        return p + Vec3{0, std::sin(t), std::cos(t)} * ((v - .5f) * .075f) + Vec3{0, std::cos(t), -std::sin(t)} * (side * .0012f);
                    }));
            }
        }
        // Spare bearers wait in the forklift aisle.
        for (int k = 0; k < 7; k++) {
            Rng r(seed.child("spare", k));
            float x = 1.15f + .125f * float(k % 4), z = .048f + .1f * float(k / 4), skew = r.range(-.03f, .03f);
            board(f.as(dunnage), seed.child("spare bearer", k), {x, -.62f, z}, {x + skew, .1f, z}, {.095f, .095f}, block);
        }
    }

    void ground() {
        float gx = hx + 1, gy = hy + 1;
        apron(yard, {0, 0, 0}, {gx, gy}, .05f, [&](Vec3 p, SurfaceAttrs &a, Vec4 &c) {
            float edge = std::max(std::abs(p.x) - hx, std::abs(p.y) - hy) + .5f * gradient_noise(phase + p * 1.5f);
            float stone = smoothstep(.5f, -.2f, edge), damp = smoothstep(.1f, .45f, fbm(phase + p * .45f, 4)), rut = 0;
            // Forklift passes run through the central aisle.
            for (float lane : {-.52f, .42f}) rut += bell(p.y - lane - .1f * std::sin(p.x * .7f), .14f);
            for (float lane : {.5f, 1.45f}) rut += .8f * bell(p.x - lane - .15f * std::sin(p.y * .8f), .14f) * smoothstep(.6f, -.2f, p.y);
            c = mix({.12f, .083f, .052f, .18f}, {.165f, .148f, .122f, .2f}, stone);
            c = mix(c, {.078f, .056f, .037f, .125f}, saturate(.45f * damp + .7f * std::min(rut, 1.f)));
            a.moisture = env.moisture * .35f * damp;
            return .016f - .03f * std::min(rut, 1.f);
        });
        int nx = int(2 * hx), ny = int(2 * hy);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("spread", j * 64 + i));
                tile(r, {i + .5f - .5f * nx, j + .5f - .5f * ny, .019f}, !i || !j || i == nx - 1 || j == ny - 1);
            }
        for (int i = 0; i < 4200; i++) {
            Rng r(seed.child("ballast", i));
            float x = r.range(-gx, gx), y = r.range(-gy, gy), q = r.uniform(), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            float out = std::max(std::abs(x) - hx, std::abs(y) - hy), size = .008f + .034f * q * q * q;
            if (rim < .3f || out < -.1f || !r.chance(std::exp(-std::max(out, 0.f) / .4f))) continue;
            stone(r, {x, y, .004f}, size);
        }
        tufts(weeds, 260, [&](Rng &r) {
            float x = r.range(-gx, gx), y = r.range(-gy, gy), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            bool ok = r.chance(smoothstep(1.2f, .25f, rim));
            return Vec4{x, y, 0, ok ? r.range(.7f, 1.8f) : 0};
        });
    }

    void build() {
        asset.meshes.reserve(40);
        tune(strap).metallic = .5f;
        for (auto id : {poly, liner, black}) tune(id).weathering_tint = {.05f, .044f, .036f};
        for (auto id : {spruce, fir, strand, flakes}) tune(id).weathering_tint = {.2f, .165f, .12f};
        quarry(yard, {.22f, .2f, .17f}, .255f, 2);
        gravel(520, {.007f, .026f});
        lumber();
        packs();
        panels();
        plastic();
        concretePipe();
        barriers();
        ground();
        CutoutVolume cut;
        cut.half_extents = {hx + .95f, hy + .95f, 1};
        cut.target_z = -.05f;
        cut.blend_width = 2.5f;
        asset.cutouts.push_back(cut);
        auto &h = asset.terrain_hint;
        h.patch_radius = 32;
        h.accent_radius = 0;
        h.slope_deg = .6f;
        h.relief_amplitude = .25f;
        h.grass_density = .5f;
        h.preferred_camera_dist = 9;
        h.preferred_target_z = 1.05f;
        complete(16800);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "stacked_lumber_pipe_laydown";
    asset.category = "structure.construction";
    Laydown{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_lumber_pipe_laydown", "structure.construction",
                    "Gravel laydown yard with banded lumber packs, sheathing bundles and chocked HDPE and concrete drainage pipe",
                    generate)
