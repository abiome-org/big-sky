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
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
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
    size_t bolt = 0;
    void fasteners(PartId part, MaterialId id) {
        Prototype p;
        p.name = "Structural bolt";
        Frame f{p.meshes.emplace_back(), part};
        f.rod({}, {0, 0, .004f}, .021f, id, 12);
        f.rod({0, 0, .003f}, {0, 0, .018f}, .0175f, id, 6);
        f.rod({0, 0, .017f}, {0, 0, .03f}, .0098f, id, 8);
        bolt = repeat(std::move(p));
    }
    void bolts(Mat4 plate, int nu, int nv, float du, float dv, float scale = 1) {
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nv; j++)
                place(bolt, plate * at((i - .5f * (nu - 1)) * du, (j - .5f * (nv - 1)) * dv, 0) * Mat4::rotation_z(1.3f * i + 2.1f * j) *
                                Mat4::scale(scale));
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

struct SteelFrame : Kit {
    static constexpr float kTop = .15f, kSeat = .064f, kRib = .038f, kPour = .1f, kSheet = .875f;
    float xs[4]{}, ys[3]{}, level[3]{};
    // Core shaft footprint in plan, behind the middle column line.
    float cx0 = -1.75f, cx1 = 1.75f, cy0 = 0, cy1 = 0, coreTop = 0;

    PartId slab = asset.register_part("Foundation slab", "building.foundation");
    PartId columns = asset.register_part("Wide-flange columns", "building.steel_column");
    PartId girders = asset.register_part("Girders and tie beams", "building.steel_beam");
    PartId braces = asset.register_part("Braces and plumbing cables", "building.steel_brace");
    PartId plates = asset.register_part("Splice and gusset plates", "building.steel_connection");
    PartId joists = asset.register_part("Open-web bar joists", "building.steel_joist");
    PartId decking = asset.register_part("Corrugated floor deck", "building.floor_deck");
    PartId topping = asset.register_part("Placed floor topping", "building.floor");
    PartId core = asset.register_part("Elevator core shaft", "building.core");
    PartId bars = asset.register_part("Starter reinforcement", "building.rebar");
    PartId rails = asset.register_part("Perimeter safety cables", "building.guardrail");
    PartId gear = asset.register_part("Erection materials", "object.construction");
    PartId dirt = asset.register_part("Graded jobsite dirt", "ground.construction");

    MaterialId red = coat("red_oxide_primer", {.098f, .024f, .015f}, .23f, .66f);
    MaterialId grey = coat("grey_shop_primer", {.2f, .212f, .212f}, .25f, .62f);
    MaterialId bare = finish(B::GalvanizedSteel, "blast_cleaned_plate", {.3f, .295f, .28f}, .31f, .5f);
    MaterialId zinc = finish(B::GalvanizedSteel, "galvanized_deck", {.42f, .43f, .43f}, .4f, .46f);
    MaterialId cement = concrete("core_concrete", {.29f, .28f, .25f}, .31f);
    MaterialId young = concrete("slab_concrete", {.31f, .298f, .262f}, .33f);
    MaterialId rebar = finish(B::RustedSteel, "mill_rust_bar", {.085f, .043f, .027f}, .145f, .87f);
    MaterialId wire = finish(B::GalvanizedSteel, "wire_rope", {.26f, .26f, .25f}, .27f, .48f);
    MaterialId yellow = coat("safety_yellow", {.6f, .34f, .02f}, .58f, .5f);
    MaterialId orange = coat("cap_orange", {.62f, .1f, .012f}, .6f, .5f);
    MaterialId white = coat("reflective_white", {.6f, .59f, .56f}, .6f, .45f);
    MaterialId black = coat("base_rubber", {.028f, .027f, .026f}, .036f, .85f);
    MaterialId blue = coat("job_box_blue", {.03f, .085f, .2f}, .17f, .5f);
    MaterialId pine = timber("construction_pine", {.29f, .2f, .115f}, .43f, .8f);
    MaterialId dark = mat_id(B::DarkInterior);

    // Work advances from the left bays to the right. Each entry is the decked share.
    static constexpr float kDecked[3][3][2] = {{{1, 1}, {1, 1}, {1, 0}}, {{1, 1}, {1, .62f}, {0, 0}}, {{1, .5f}, {0, 0}, {0, 0}}};
    static constexpr bool kJoisted[3][3][2] = {{{1, 1}, {1, 1}, {1, 1}}, {{1, 1}, {1, 1}, {1, 0}}, {{1, 1}, {1, 1}, {0, 0}}};
    static bool framed(int l, int i, int j) { return !(l == 2 && i == 2 && j == 1); }

    void section(Frame f, Vec3 a, Vec3 b, float d, float w, float tf, float tw, MaterialId id, float tint, Vec3 hint = Z) {
        auto g = f.along(a, b, hint);
        float len = length(b - a);
        for (float s : {-1.f, 1.f}) g.box({0, s * (d - tf) / 2, 0}, {w, tf, len}, id, .0025f, tint);
        g.box({}, {tw, d - 2 * tf, len}, id, 0, tint - .1f);
    }

    void framework() {
        auto col = group("Columns", columns), beam = group("Floor framing", girders), con = group("Connections", plates);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 3; j++) {
                Rng r(seed.child("column", i * 3 + j));
                float x = xs[i], y = ys[j], tint = r.range(-.45f, .4f), splice = level[0] + 1.15f;
                bool stub = i == 3 && j == 2;
                float top = stub ? level[1] + .85f : level[2] + .02f + (i == 2 && j == 2 ? .75f : 0);
                section(col, {x, y, kTop + .07f}, {x, y, splice - .003f}, .315f, .305f, .02f, .013f, red, tint, Y);
                section(col, {x, y, splice + .003f}, {x, y, top}, .31f, .303f, .017f, .011f, red, tint + r.range(-.3f, .3f), Y);
                // Leveling plate, grout bed and anchor rods.
                con.box({x, y, kTop + .018f}, {.56f, .56f, .05f}, cement, .012f, -.5f);
                con.box({x, y, kTop + .055f}, {.5f, .5f, .032f}, bare, .003f, -.3f);
                for (float s : {-1.f, 1.f})
                    for (float t : {-1.f, 1.f}) {
                        con.rod({x + s * .2f, y + t * .2f, kTop}, {x + s * .2f, y + t * .2f, kTop + .17f}, .0125f, rebar, 10);
                        place(bolt, at(x + s * .2f, y + t * .2f, kTop + .071f) * Mat4::scale(1.5f));
                    }
                for (float s : {-1.f, 1.f}) {
                    con.box({x, y + s * .166f, splice}, {.27f, .016f, .56f}, red, .002f, -.35f);
                    bolts(at(x, y + s * .174f, splice) * Mat4::rotation_x(-s * kHalfPi), 2, 6, .16f, .088f);
                    con.box({x + s * .013f, y, splice}, {.012f, .17f, .34f}, bare, .002f);
                    bolts(at(x + s * .019f, y, splice) * Mat4::rotation_y(s * kHalfPi), 3, 2, .1f, .08f);
                    // Lifting holes stay visible above an unfinished splice.
                    if (top > level[2] + .3f || stub) {
                        con.box({x, y + s * .163f, top - .12f}, {.27f, .014f, .3f}, red, .002f, -.2f);
                        bolts(at(x, y + s * .17f, top - .18f) * Mat4::rotation_x(-s * kHalfPi), 2, 2, .16f, .088f);
                    }
                }
                if (!stub && top < level[2] + .3f) con.box({x, y, top + .008f}, {.36f, .36f, .02f}, red, .002f);
            }
        for (int l = 0; l < 3; l++) {
            float z = level[l];
            auto wanted = [&](int i, int j) { return i >= 0 && i < 3 && j >= 0 && j < 2 && framed(l, i, j); };
            for (int j = 0; j < 3; j++)
                for (int i = 0; i < 3; i++) {
                    if (!wanted(i, j - 1) && !wanted(i, j)) continue;
                    Rng r(seed.child("girder", l * 16 + j * 4 + i));
                    float tint = r.range(-.6f, .5f), a = xs[i] + .17f, b = xs[i + 1] - .17f, y = ys[j];
                    bool primed = r.chance(.24f);
                    section(beam, {a, y, z - .23f}, {b, y, z - .23f}, .46f, .195f, .017f, .01f, primed ? grey : red, tint);
                    for (float s : {-1.f, 1.f}) {
                        float px = s < 0 ? a : b;
                        con.box({px - s * .06f, y + .011f, z - .23f}, {.13f, .011f, .33f}, bare, .002f, -.2f);
                        bolts(at(px - s * .07f, y + .017f, z - .23f) * Mat4::rotation_x(-kHalfPi), 1, 4, 0, .078f);
                        bolts(at(px - s * .07f, y - .005f, z - .23f) * Mat4::rotation_x(kHalfPi), 1, 4, 0, .078f, .9f);
                        // Moment plates over and under the flanges.
                        con.box({px - s * .16f, y, z + .007f}, {.36f, .15f, .014f}, red, .002f, -.4f);
                        bolts(at(px - s * .2f, y, z + .014f), 3, 2, .08f, .09f);
                        con.box({px - s * .16f, y, z - .467f}, {.36f, .15f, .014f}, red, .002f, -.4f);
                    }
                    // Mid-span stiffeners under the joist loads.
                    for (int k = 1; k < 3; k++)
                        beam.box({lerpf(a, b, k / 3.f), y, z - .23f}, {.01f, .18f, .425f}, primed ? grey : red, 0, tint - .1f);
                }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 2; j++) {
                    if (!wanted(i - 1, j) && !wanted(i, j)) continue;
                    Rng r(seed.child("tie", l * 16 + i * 2 + j));
                    float tint = r.range(-.6f, .5f), h = z + kSeat, x = xs[i];
                    section(beam, {x, ys[j] + .17f, h - .18f}, {x, ys[j + 1] - .17f, h - .18f}, .36f, .172f, .014f, .009f, r.chance(.24f) ? grey : red, tint);
                    for (float s : {-1.f, 1.f}) {
                        float py = s < 0 ? ys[j] + .17f : ys[j + 1] - .17f;
                        con.box({x + .01f, py - s * .055f, h - .18f}, {.011f, .12f, .25f}, bare, .002f, -.2f);
                        bolts(at(x + .016f, py - s * .065f, h - .18f) * Mat4::rotation_y(kHalfPi), 3, 1, .078f, 0);
                        bolts(at(x - .005f, py - s * .065f, h - .18f) * Mat4::rotation_y(-kHalfPi), 3, 1, .078f, 0, .9f);
                    }
                }
        }
    }

    size_t joist(float span) {
        Prototype p;
        p.name = "Open-web bar joist";
        Frame f{p.meshes.emplace_back(), joists};
        constexpr float deep = .44f;
        for (float s : {-1.f, 1.f}) {
            for (float z : {-.0025f, -deep + .0025f}) {
                bool top = z > -.1f;
                float half = top ? span / 2 : span / 2 - .42f;
                f.box({s * .03f, 0, z}, {.05f, 2 * half, .005f}, grey);
                f.box({s * .0075f, 0, z + (top ? -.024f : .024f)}, {.005f, 2 * half, .045f}, grey, 0, -.2f);
            }
            for (float e : {-1.f, 1.f}) f.box({s * .03f, e * (span / 2 - .06f), -kSeat / 2 - .003f}, {.05f, .12f, kSeat - .008f}, grey, .002f);
        }
        int n = 2 * std::max(2, int(std::round((span - .84f) / 1.16f)));
        float a = -span / 2 + .42f, step = (span - .84f) / n;
        f.rod({0, -span / 2 + .1f, -.03f}, {0, a, -deep + .03f}, .011f, grey, 8);
        f.rod({0, span / 2 - .1f, -.03f}, {0, -a, -deep + .03f}, .011f, grey, 8);
        for (int i = 0; i < n; i++) {
            float u = a + i * step;
            f.rod({0, u, i % 2 ? -.02f : -deep + .02f}, {0, u + step, i % 2 ? -deep + .02f : -.02f}, .0105f, grey, 8);
        }
        return repeat(std::move(p));
    }

    size_t whole = 0;
    void floorJoists() {
        float full = ys[1] - ys[0] - .03f, behind = cy0 - ys[0] + .02f;
        whole = joist(full);
        size_t cut = joist(behind);
        auto bridge = group("Joist bridging", joists);
        for (int l = 0; l < 3; l++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 2; j++) {
                    if (!kJoisted[l][i][j]) continue;
                    constexpr int n = 6;
                    float z = level[l] + kSeat;
                    int laid = l == 2 && i == 1 && j == 1 ? 3 : n - 1;
                    for (int k = 1; k <= laid; k++) {
                        Rng r(seed.child("joist", l * 64 + i * 16 + j * 8 + k));
                        float x = lerpf(xs[i], xs[i + 1], float(k) / n) + r.range(-.012f, .012f), tone = r.range(.75f, 1.2f);
                        bool hit = j == 0 && x > cx0 - .1f && x < cx1 + .1f;
                        if (hit)
                            place(cut, at(x, ys[0] + behind / 2, z), tone);
                        else
                            place(whole, at(x, (ys[j] + ys[j + 1]) / 2, z), tone);
                    }
                    if (j == 0 && i == 1) continue;
                    float end = lerpf(xs[i], xs[i + 1], float(laid + (laid == n - 1)) / n) - .1f;
                    for (float t : {.33f, .67f})
                        for (float dz : {-.05f, -.41f}) {
                            float y = lerpf(ys[j], ys[j + 1], t);
                            bridge.rod({xs[i] + .1f, y, z + dz}, {end, y, z + dz}, .009f, grey, 8);
                        }
                }
    }

    // Narrow-rib deck. Sheets span the joists, so ribs run with the building length.
    size_t sheet = 0;
    void deckSheet() {
        Prototype p;
        p.name = "Ribbed deck sheet";
        std::vector<Vec2> fold{{0, kRib}};
        constexpr float pitch = kSheet / 6;
        for (int i = 0; i < 6; i++) {
            float o = i * pitch;
            fold.insert(fold.end(), {{o + .046f, kRib}, {o + .056f, 0}, {o + .09f, 0}, {o + .1f, kRib}, {o + pitch, kRib}});
        }
        fold.push_back({kSheet + .012f, kRib + .001f});
        Mesh m;
        m.default_material = zinc;
        m.default_part = decking;
        m.double_sided = true;
        for (size_t i = 0; i + 1 < fold.size(); i++) {
            Vec2 a = fold[i], b = fold[i + 1];
            if (length(b - a) < 1e-4f) continue;
            geom_ops::append_mesh(m, grid(1, 1, zinc, decking, [&](float u, float v, SurfaceAttrs &) {
                Vec2 q = a + (b - a) * v;
                return Vec3{u - .5f, q.x, q.y};
            }));
        }
        m.double_sided = true;
        p.meshes.push_back(std::move(m));
        sheet = repeat(std::move(p));
    }
    void lay(Rng &r, float x0, float x1, float y, float z) {
        float tone = r.range(.76f, 1.14f), warm = r.range(-.03f, .03f);
        InstanceState s;
        s.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
        s.nir_scale = tone;
        float shift = r.range(-.02f, .02f);
        asset.instances[sheet].add(at((x0 + x1) / 2 + shift, y, z) * Mat4::scale({x1 - x0 + .07f, 1, 1}), s);
    }

    void floors() {
        deckSheet();
        auto edge = group("Deck pour stops", decking);
        size_t stud;
        {
            Prototype p;
            p.name = "Headed shear stud";
            Frame f{p.meshes.emplace_back(), decking};
            f.rod({}, {0, 0, .1f}, .0095f, bare, 8);
            f.rod({0, 0, .1f}, {0, 0, .11f}, .016f, bare, 10);
            f.rod({}, {0, 0, .006f}, .0155f, rebar, 8);
            stud = repeat(std::move(p));
        }
        for (int l = 0; l < 3; l++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 2; j++) {
                    float share = kDecked[l][i][j], z = level[l] + kSeat;
                    if (share == 0) continue;
                    int rows = int(std::round((ys[j + 1] - ys[j]) / kSheet)), laid = int(std::round(rows * share));
                    float pitch = (ys[j + 1] - ys[j]) / rows;
                    for (int k = 0; k < laid; k++) {
                        Rng r(seed.child("sheet", l * 256 + i * 64 + j * 32 + k));
                        float y = ys[j] + k * pitch, lift = z + .001f * float((k + i) % 2);
                        bool hit = i == 1 && j == 0 && y + pitch > cy0 - .02f && y < cy1 + .02f;
                        if (hit) {
                            lay(r, xs[i], cx0 - .035f, y, lift);
                            lay(r, cx1 + .035f, xs[i + 1], y, lift);
                        } else
                            lay(r, xs[i], xs[i + 1], y, lift);
                    }
                    bool poured = l == 0 && i == 0;
                    // Studs follow the girders through each uncovered deck.
                    if (l < 2 && !poured)
                        for (int e = 0; e < 2; e++)
                            for (int k = 0; k < 17; k++) {
                                float y = ys[j + e] + (e ? -.05f : .05f);
                                if (e && laid < rows) continue;
                                place(stud, at(lerpf(xs[i] + .2f, xs[i + 1] - .2f, k / 16.f), y, z + .004f));
                            }
                    float stop = l < 2 ? kPour + kRib : .05f;
                    float yEnd = ys[j] + laid * pitch;
                    if (j == 0) edge.box({(xs[i] + xs[i + 1]) / 2, ys[0] - .02f, z + stop / 2}, {xs[i + 1] - xs[i] - .01f, .004f, stop}, zinc, 0, -.2f);
                    if (j == 1 && laid == rows) edge.box({(xs[i] + xs[i + 1]) / 2, ys[2] + .02f, z + stop / 2}, {xs[i + 1] - xs[i] - .01f, .004f, stop}, zinc, 0, -.2f);
                    if (i == 0) edge.box({xs[0] - .06f, (ys[j] + yEnd) / 2, z + stop / 2}, {.004f, yEnd - ys[j], stop}, zinc, 0, -.2f);
                    if (i == 2) edge.box({xs[3] + .06f, (ys[j] + yEnd) / 2, z + stop / 2}, {.004f, yEnd - ys[j], stop}, zinc, 0, -.2f);
                }
        // The first pour covers the left bays and stops at a keyed bulkhead.
        float x0 = xs[0] - .055f, x1 = xs[1] - .35f, y0 = ys[0] - .015f, y1 = ys[2] + .015f, z = level[0] + kSeat + kRib;
        auto f = group("Second floor topping", topping);
        f.box({(x0 + x1) / 2, (y0 + y1) / 2, z + kPour / 2 - .012f}, {x1 - x0, y1 - y0, kPour}, young, .004f);
        pour("Second floor finish", topping, {x0, y0, 0}, {x1, y1, 0}, z + kPour, .14f, .5f);
        f.as(gear).box({x1 + .021f, (y0 + y1) / 2, z + .045f}, {.038f, y1 - y0, .09f}, pine, .002f);
    }

    // Troweled surface with curing stains, tracked dirt and control joints.
    void pour(const char *name, PartId part, Vec3 lo, Vec3 hi, float z, float res, float dust) {
        std::vector<Vec4> color;
        auto g = grid(int((hi.x - lo.x) / res), int((hi.y - lo.y) / res), young, part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v), z};
            float cure = fbm(phase + p * .42f, 5), ring = std::exp(-std::abs(fbm(phase + p * .31f + X * 9, 4) - .07f) * 34);
            float mud = saturate(dust * (1.3f * fbm(phase + p * .7f + Y * 17, 5) + .28f + .5f * gradient_noise(p * Vec3{.4f, 7, 1})));
            Vec4 c{.31f, .298f, .262f, .33f};
            c = c * (1 + .42f * cure - .2f * ring);
            c = mix(c, {.19f, .142f, .095f, .24f}, .8f * mud);
            color.push_back(c);
            a.color_jitter = .3f * gradient_noise(phase + p * 1.9f);
            return p;
        });
        g.name = name;
        g.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(g));
    }

    void foundation() {
        auto f = group("Slab on grade", slab);
        float hx = xs[3] + .6f, hy = ys[2] + .6f;
        f.box({0, 0, (kTop - .62f) / 2 - .004f}, {2 * hx, 2 * hy, kTop + .62f}, young, .012f);
        pour("Slab finish", slab, {-hx + .012f, -hy + .012f, 0}, {hx - .012f, hy - .012f, 0}, kTop, .11f, .75f);
        for (int i = 0; i < 4; i++) f.box({xs[i], 0, kTop + .0005f}, {.007f, 2 * hy - .03f, .003f}, dark);
        for (int j = 0; j < 3; j++) f.box({0, ys[j], kTop + .0005f}, {2 * hx - .03f, .007f, .003f}, dark);
        for (int i = 0; i < 3; i++) f.box({(xs[i] + xs[i + 1]) / 2, 0, kTop + .0005f}, {.005f, 2 * hy - .03f, .003f}, dark);
        // Starter bars wait at the right edge for the next pour.
        for (int k = 0; k < 34; k++) {
            Rng r(seed.child("dowel", k));
            float y = lerpf(-hy + .3f, hy - .3f, k / 33.f) + r.range(-.02f, .02f), out = r.range(.55f, .72f), sag = r.range(-.05f, .02f);
            run({hx - .05f, y, .04f}, {hx + out, y, .04f + sag}, .008f, seed.child("dowel steel", k));
        }
        // Outlying pedestals carry anchor bolts and column cages.
        for (float y : {ys[0], ys[1], ys[2]}) {
            float x = hx + 2.15f;
            Rng r(seed.child("pedestal", int(y)));
            f.box({x, y, -.24f}, {1.5f, 1.5f, .56f}, young, .015f, r.range(-.5f, .2f));
            f.box({x, y, .2f}, {.62f, .62f, .5f}, young, .014f, r.range(-.3f, .4f));
            if (y != ys[1])
                for (float s : {-1.f, 1.f}) {
                    f.as(plates).box({x + s * .17f, y, .56f}, {.05f, .44f, .02f}, pine, .002f);
                    for (float t : {-1.f, 1.f}) {
                        f.as(plates).rod({x + s * .17f, y + t * .17f, .4f}, {x + s * .17f, y + t * .17f, .7f}, .0125f, rebar, 10);
                        place(bolt, at(x + s * .17f, y + t * .17f, .57f) * Mat4::scale(1.5f));
                    }
                }
            else
                for (int k = 0; k < 8; k++) {
                    float t = k * kTwoPi / 8 + .39f, rad = .23f;
                    Vec3 tip{x + rad * std::cos(t), y + rad * std::sin(t), r.range(1.32f, 1.42f)};
                    run({tip.x, tip.y, .35f}, tip, .0125f, seed.child("cage", k));
                    crown(r, tip);
                }
        }
    }

    // Board-formed faces with lift joints, panel seams and tie holes.
    void shaft() {
        constexpr float wall = .26f, wide = 1.12f, tall = 2.25f;
        float w = cx1 - cx0, d = cy1 - cy0, midx = (cx0 + cx1) / 2, midy = (cy0 + cy1) / 2;
        auto f = group("Core walls", core);
        auto sills = std::vector<float>{kTop, level[0] + kSeat + kRib + kPour, level[1] + kSeat + kRib + kPour};
        float low = -.3f;
        f.box({midx, cy0 + wall / 2, (low + coreTop) / 2}, {w - .01f, wall - .01f, coreTop - low}, cement, .01f);
        for (float s : {-1.f, 1.f}) f.box({midx + s * (w - wall) / 2, midy, (low + coreTop) / 2}, {wall - .01f, d - .01f, coreTop - low - .002f}, cement, .01f);
        float jamb = (w - wide) / 2;
        for (float s : {-1.f, 1.f}) f.box({midx + s * (w - jamb) / 2, cy1 - wall / 2, (low + coreTop) / 2}, {jamb - .01f, wall - .01f, coreTop - low - .004f}, cement, .01f);
        for (size_t k = 0; k < 3; k++) {
            float a = sills[k] + tall, b = k < 2 ? sills[k + 1] : coreTop - .004f;
            f.box({midx, cy1 - wall / 2, (a + b) / 2}, {wide + .02f, wall - .012f, b - a}, cement, .008f);
            // Openings stay barricaded until the lift doors arrive.
            for (float z : {.55f, 1.08f}) f.as(rails).bar({midx - wide / 2 - .1f, cy1 + .03f, sills[k] + z}, {midx + wide / 2 + .1f, cy1 + .03f, sills[k] + z}, {.038f, .089f}, pine, .003f, -.2f + z * .3f);
        }
        std::vector<Vec4> color;
        Mesh skin;
        auto face = [&](Frame g, float half, float key, bool door) {
            int nx = int(2 * half / .085f), nz = int((coreTop - low) / .085f);
            auto patch = grid(nx, nz, cement, core, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 p{lerpf(half, -half, u), 0, lerpf(low, coreTop - .01f, v)};
                Vec3 q = phase + Vec3{p.x, key, p.z};
                float lift = std::fmod(p.z + 3.6f, 1.83f) / 1.83f, streak = fbm(q * Vec3{5, 1, .35f}, 4);
                float seam = std::max(bell(std::remainder(p.z, 1.83f), .045f), .7f * bell(std::remainder(p.x + .3f, 1.22f), .04f));
                float panel = value_noise(Vec3{std::floor((p.x + .3f) / 1.22f + .5f), key, std::floor(p.z / 1.83f + .5f)} * 3.7f) - .5f;
                Vec4 c{.29f, .28f, .25f, .31f};
                c = c * (1 + .34f * panel + .3f * streak + .22f * fbm(q * 1.1f, 4) - .33f * seam - .12f * (1 - lift));
                float rust = saturate(.9f * streak + .3f * smoothstep(coreTop - 1.6f, coreTop, p.z) - .25f);
                color.push_back(mix(c, {.17f, .095f, .05f, .22f}, .6f * rust));
                a.color_jitter = .2f * gradient_noise(q * 3);
                return p;
            });
            if (door) {
                // Clear the lattice cells that cover the lift openings.
                std::vector<uint32_t> keep;
                for (size_t t = 0; t < patch.indices.size(); t += 3) {
                    Vec3 c = (patch.positions[patch.indices[t]] + patch.positions[patch.indices[t + 1]] + patch.positions[patch.indices[t + 2]]) / 3;
                    bool open = false;
                    for (float s : sills) open |= std::abs(c.x) < wide / 2 + .045f && c.z > s - .1f && c.z < s + tall + .045f;
                    if (!open) keep.insert(keep.end(), patch.indices.begin() + t, patch.indices.begin() + t + 3);
                }
                patch.indices = std::move(keep);
            }
            geom_ops::append_mesh(skin, patch, g.xf);
            for (float z = .62f; z < coreTop; z += .915f)
                for (float x = -half + .32f; x < half; x += .61f) {
                    bool open = false;
                    for (float s : sills) open |= door && std::abs(x) < wide / 2 + .1f && z > s - .1f && z < s + tall + .1f;
                    if (!open) place(hole, g.xf * at(x, 0, z) * Mat4::rotation_x(-kHalfPi));
                }
        };
        face(f.offset(midx, cy1 + .003f, 0), w / 2 - .012f, 1.3f, true);
        face(f.offset(midx, cy0 - .003f, 0).local(Mat4::rotation_z(kPi)), w / 2 - .012f, 5.1f, false);
        face(f.offset(cx1 + .003f, midy, 0).local(Mat4::rotation_z(-kHalfPi)), d / 2 - .012f, 9.7f, false);
        face(f.offset(cx0 - .003f, midy, 0).local(Mat4::rotation_z(kHalfPi)), d / 2 - .012f, 13.9f, false);
        skin.name = "Formed core faces";
        skin.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(skin));
        // Vertical bars run past the last lift.
        auto ring = [&](int n, Vec3 a, Vec3 b) {
            for (int k = 0; k < n; k++) {
                Rng r(seed.child("core bar", int(a.x * 91 + a.y * 733) * 64 + k));
                Vec3 p = lerp(a, b, float(k) / (n - 1));
                float h = r.range(.72f, .84f), lx = r.range(-.02f, .02f), ly = r.range(-.02f, .02f);
                Vec3 tip{p.x + lx, p.y + ly, coreTop + h};
                run({p.x, p.y, coreTop - .05f}, tip, .008f, seed.child("core steel", int(p.x * 97 + p.y * 1009)));
                if (k % 2 == 0) crown(r, tip);
            }
        };
        float in = .055f;
        for (float o : {in, wall - in}) {
            ring(12, {cx0 + in, cy0 + o, 0}, {cx1 - in, cy0 + o, 0});
            ring(12, {cx0 + in, cy1 - o, 0}, {cx1 - in, cy1 - o, 0});
            ring(8, {cx0 + o, cy0 + .4f, 0}, {cx0 + o, cy1 - .4f, 0});
            ring(8, {cx1 - o, cy0 + .4f, 0}, {cx1 - o, cy1 - .4f, 0});
        }
        for (float o : {in, wall - in}) {
            float z = coreTop + .36f;
            Vec3 c[] = {{cx0 + o, cy0 + o, z}, {cx1 - o, cy0 + o, z}, {cx1 - o, cy1 - o, z}, {cx0 + o, cy1 - o, z}};
            for (int k = 0; k < 4; k++) run(c[k], c[(k + 1) % 4], .0065f, seed.child("core tie", k));
        }
    }

    size_t hole = 0;
    void tieHole() {
        Prototype p;
        p.name = "Form tie hole";
        Frame f{p.meshes.emplace_back(), core};
        f.rod({0, 0, -.02f}, {0, 0, .0045f}, .015f, dark, 14);
        f.add(geom_ops::make_hollow_cylinder(.015f, .023f, .006f, 14, 1, cement, core), -.6f);
        hole = repeat(std::move(p));
    }

    // Two sagging wire ropes between clamped posts, flagged at intervals.
    void lifeline(Vec3 a, Vec3 b, Seed key) {
        float len = length(b - a);
        int n = std::max(1, int(std::round(len / 2.2f)));
        auto &f = *posts;
        CurveSet &c = *ropes;
        for (int i = 0; i <= n; i++) {
            Vec3 p = lerp(a, b, float(i) / n);
            Rng r(key.child("post", i));
            float lx = r.range(-.02f, .02f), ly = r.range(-.02f, .02f), tint = r.range(-.4f, .3f);
            f.bar(p, p + Vec3{lx, ly, 1.14f}, {.045f, .045f}, yellow, .003f, tint, Y);
            f.box(p + Vec3{0, 0, .01f}, {.13f, .13f, .014f}, bare, .002f);
        }
        for (float h : {.53f, 1.07f})
            for (int i = 0; i < n; i++) {
                Rng r(key.child("span", i * 2 + int(h)));
                Vec3 p = lerp(a, b, float(i) / n) + Z * h, q = lerp(a, b, float(i + 1) / n) + Z * h;
                float sag = r.range(.015f, .05f);
                std::vector<Vec3> pts;
                for (int k = 0; k <= 8; k++) {
                    float t = k / 8.f;
                    pts.push_back(lerp(p, q, t) - Z * (4 * sag * t * (1 - t)));
                }
                c.add_strand(pts, std::vector<float>(pts.size(), .0055f));
                if (h < 1) continue;
                for (float t : {.3f, .75f}) {
                    Vec3 o = lerp(p, q, t) - Z * (4 * sag * t * (1 - t)), dir = normalize(q - p);
                    float blow = r.range(-.05f, .05f);
                    f.add(grid(3, 5, orange, rails, [&](float u, float v, SurfaceAttrs &) {
                        return o + dir * ((u - .5f) * .07f) - Z * (.2f * v) + cross(dir, Z) * (blow * v * v + .014f * std::sin(u * 5 + v * 7));
                    }));
                }
            }
    }
    Frame *posts = nullptr;
    CurveSet *ropes = nullptr;

    void guards() {
        auto f = group("Guard posts and flags", rails);
        CurveSet c;
        c.name = "Safety wire ropes";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = wire;
        c.part = rails;
        posts = &f;
        ropes = &c;
        float e = .02f;
        auto edge = [&](int l, float x0, float y0, float x1, float y1) {
            float z = level[l] + kSeat;
            lifeline({x0, y0, z}, {x1, y1, z}, seed.child("line", l * 4096 + int(x0 * 31 + y0 * 7 + x1 * 3 + 900)));
        };
        for (int l = 0; l < 2; l++) {
            float right = l ? xs[2] : xs[3];
            edge(l, xs[0], ys[0] + e, right, ys[0] + e);
            edge(l, xs[0], ys[0], xs[0], ys[2]);
            edge(l, xs[0], ys[2] - e, l ? xs[1] : xs[2], ys[2] - e);
        }
        edge(0, xs[3], ys[0], xs[3], ys[1]);
        edge(0, xs[2], ys[1], xs[3], ys[1]);
        edge(0, xs[2], ys[1], xs[2], ys[2]);
        edge(1, xs[2], ys[0], xs[2], ys[1]);
        edge(1, xs[2] - .2f, ys[1] + 4.2f, xs[1], ys[1] + 4.2f);
        edge(2, xs[0], ys[0], xs[0], ys[1] + 3.4f);
        edge(2, xs[0], ys[0] + e, xs[1], ys[0] + e);
        edge(2, xs[1], ys[0], xs[1], ys[1]);
        // Plumbing cables hold the raised frame true until it is welded.
        auto g = group("Turnbuckles and braces", braces);
        auto guy = [&](Vec3 a, Vec3 b) {
            c.add_strand({a, lerp(a, b, .33f) - Z * .012f, lerp(a, b, .67f) - Z * .012f, b}, {.006f, .006f, .006f, .006f});
            Vec3 d = normalize(b - a);
            g.rod(a + d * .75f, a + d * 1.2f, .021f, bare, 10);
            g.rod(a + d * .45f, a + d * .75f, .009f, rebar, 8);
            g.rod(a, a + d * .12f, .02f, bare, 8);
            g.rod(b - d * .12f, b, .02f, bare, 8);
        };
        for (int s : {0, 1}) {
            guy({xs[s] + .2f, ys[2] + .2f, kTop + .12f}, {xs[s + 1] - .2f, ys[2] + .13f, level[0] - .5f});
            guy({xs[s + 1] - .2f, ys[2] + .2f, kTop + .12f}, {xs[s] + .2f, ys[2] + .13f, level[0] - .5f});
        }
        guy({xs[1] + .2f, ys[2] + .13f, level[1] + .3f}, {xs[2] - .2f, ys[2] + .13f, level[2] - .5f});
        guy({xs[2] - .2f, ys[2] + .13f, level[1] + .3f}, {xs[1] + .2f, ys[2] + .13f, level[2] - .5f});
        asset.curves.push_back(std::move(c));
        // Permanent chevrons stiffen the right end wall.
        for (int l = 0; l < 2; l++) {
            float x = xs[3], z0 = l ? level[0] + kSeat : kTop + .1f, z1 = level[l] - .33f, mid = (ys[0] + ys[1]) / 2;
            g.as(plates).box({x, mid, z1 + .12f}, {.014f, .74f, .34f}, red, .002f, -.3f);
            for (float s : {-1.f, 1.f}) {
                Vec3 a{x, mid + s * 3.18f, z0 + .22f}, b{x, mid + s * .2f, z1 + .03f};
                g.bar(a, b, {.128f, .128f}, red, .008f, s * .25f, X);
                g.as(plates).box({x, mid + s * 3.2f, z0 + .19f}, {.014f, .5f, .46f}, red, .002f, -.3f);
                bolts(at(x + .008f, mid + s * 3.2f, z0 + .3f) * Mat4::rotation_y(kHalfPi), 3, 2, .08f, .1f);
            }
        }
    }

    void materials() {
        auto f = group("Erection materials", gear);
        // Sheet bundle landed on the second level, still banded.
        auto bundle = [&](Vec3 c, int count, float len, float yaw) {
            Mat4 base = Mat4::translation(c) * Mat4::rotation_z(yaw);
            for (float s : {-.36f, 0.f, .36f}) f.local(base * at(s * len, 0, .045f)).box({}, {.09f, 1, .09f}, pine, .003f, s);
            for (int k = 0; k < count; k++) {
                Rng r(seed.child("bundle", int(c.x * 10) * 32 + k));
                float tone = r.range(.8f, 1.1f), dx = r.range(-.02f, .02f), dy = r.range(-.008f, .008f);
                place(sheet, base * at(dx, dy - kSheet / 2, .09f + k * .013f) * Mat4::scale({len, 1, 1}), tone);
            }
            for (float s : {-.3f, .3f}) f.local(base * at(s * len, 0, .09f + (count * .013f + kRib) / 2)).box({}, {.03f, kSheet + .04f, count * .013f + kRib + .004f}, black);
        };
        bundle({6.2f, -3.4f, level[0] + kSeat + kRib}, 18, 4.9f, .06f);
        bundle({-.3f, 2.2f, level[1] + kSeat + kRib}, 12, 5.4f, -.03f);
        // Members shaken out beside the frame in lifting order.
        float y0 = ys[2] + 2.35f;
        for (float x : {-8.6f, -6.2f, -3.6f}) f.box({x, y0 + .55f, .05f}, {.14f, 2.7f, .15f}, pine, .005f, x * .05f);
        for (int k = 0; k < 6; k++) {
            Rng r(seed.child("shakeout", k));
            float y = y0 - .6f + .44f * k, shift = r.range(-.3f, .3f), skew = r.range(-.04f, .04f), tint = r.range(-.5f, .5f);
            float d = k % 2 ? .36f : .46f, half = r.range(2.9f, 3.3f);
            section(f, {-6.1f - half + shift, y - skew, .125f + d / 2}, {-6.1f + half + shift, y + skew, .125f + d / 2}, d, .18f, .016f, .01f, k == 3 ? grey : red, tint);
        }
        // Gang box, bolt kegs and a landing ladder.
        auto b = f.local(at(4.6f, ys[2] + 2.3f, .01f) * Mat4::rotation_z(.14f));
        for (float s : {-.55f, .55f}) b.box({s, 0, .045f}, {.1f, .72f, .09f}, black, .004f);
        b.box({0, 0, .45f}, {1.52f, .76f, .72f}, blue, .012f);
        b.box({0, .01f, .835f}, {1.55f, .8f, .06f}, blue, .012f, .3f);
        b.box({0, .39f, .74f}, {1.4f, .015f, .03f}, black, .003f);
        for (float s : {-.45f, .45f}) b.box({s, .393f, .7f}, {.11f, .03f, .14f}, bare, .006f);
        for (int k = 0; k < 5; k++) {
            Rng r(seed.child("keg", k));
            float x = 2.75f + .37f * (k % 3) + r.range(-.03f, .03f), y = ys[2] + 2 + .37f * float(k / 3) + r.range(-.03f, .03f), h = .4f;
            f.rod({x, y, .01f}, {x, y, h}, .155f, k % 2 ? blue : grey, 28, r.range(-.4f, .4f));
            for (float z : {.03f, .2f, h - .01f}) f.rod({x, y, z}, {x, y, z + .014f}, .162f, black, 28);
        }
        Vec3 foot{xs[2] + 1.5f, ys[1] + 1.95f, kTop}, head{xs[2] + 1.5f, ys[1] + .12f, level[0] + 1.25f};
        for (float s : {-.21f, .21f}) f.bar(foot + X * s, head + X * s, {.028f, .085f}, yellow, .004f, -.2f);
        for (int k = 1; k < 17; k++) {
            Vec3 p = lerp(foot, head, k / 17.f);
            f.rod(p - X * .21f, p + X * .21f, .014f, bare, 8);
        }
        for (Vec3 p : {Vec3{xs[3] + 1.3f, 8.8f, .3f}, Vec3{xs[3] + 3.8f, 8.4f, -.5f}, Vec3{1.4f, ys[2] + 3.4f, .9f}, Vec3{xs[3] + 4, -8.1f, 0}, Vec3{-10.6f, ys[2] + 3, .4f}})
            cone(f, p, orange, white, black);
        // Bundled bars and unopened joists wait behind the building.
        for (float x : {-6.5f, -4.f, -1.5f}) f.box({x, ys[0] - 1.75f, .045f}, {.14f, 1.1f, .13f}, pine, .005f, x * .1f);
        for (int k = 0; k < 34; k++) {
            Rng r(seed.child("bundle bar", k));
            float shift = r.range(-.25f, .25f), y = ys[0] - 2.1f + .7f * r.uniform(), z = .122f + .017f * float(k % 4), skew = r.range(-.05f, .05f);
            run({-7.2f + shift, y, z}, {-.8f + shift, y + skew, z}, .0085f, seed.child("bundled", k));
        }
        for (int k = 0; k < 7; k++) {
            Rng r(seed.child("spare joist", k));
            float tone = r.range(.75f, 1.15f), x = 5.4f + r.range(-.1f, .1f);
            place(whole, at(x, ys[0] - 1.2f - .17f * k, .56f) * Mat4::rotation_z(kHalfPi), tone);
        }
        for (float x : {3.1f, 7.6f}) f.box({x, ys[0] - 1.72f, .05f}, {.14f, 1.6f, .12f}, pine, .005f, x * .1f);
        for (int k = 0; k < 14; k++) {
            Rng r(seed.child("offcut", k));
            float x = r.range(-9, 9), y = (k % 2 ? 1 : -1) * r.range(8.1f, 9.6f), yaw = r.range(0, kPi), len = r.range(.3f, 1.4f);
            Vec3 d{std::cos(yaw) * len / 2, std::sin(yaw) * len / 2, 0}, c{x, y, .035f};
            board(f, seed.child("offcut board", k), c - d, c + d, {.089f, .038f}, pine);
        }
    }

    void ground() {
        float hx = 15.2f, hy = 12.6f, cx = 1.2f, cy = 1.2f;
        apron(dirt, {cx, cy, 0}, {hx, hy}, .1f, [&](Vec3 p, SurfaceAttrs &a, Vec4 &c) {
            float rut = 0, tread = 0;
            // Crane and telehandler lanes wrap the front and right side.
            for (float lane : {9.75f, 11.55f}) {
                float o = p.y - lane - .35f * std::sin(p.x * .21f + 1);
                rut += bell(o, .3f);
                tread += bell(o, .27f) * std::max(0.f, std::sin(kTwoPi * (p.x + 1.3f * std::abs(o)) / .24f));
            }
            for (float lane : {-10.05f, -8.3f}) {
                float o = p.y - lane - .3f * std::sin(p.x * .17f + 4);
                rut += .7f * bell(o, .24f);
            }
            // A turning track swings in from the open right corner.
            for (float radius : {4.1f, 6.1f}) {
                float o = length(Vec2{p.x - 16.2f, p.y - 13.4f}) - radius - .2f * std::sin(p.x);
                rut += bell(o, .28f);
                tread += bell(o, .25f) * std::max(0.f, std::sin(26 * std::atan2(p.y - 13.4f, p.x - 16.2f) + 14 * std::abs(o)));
            }
            float damp = smoothstep(.1f, .5f, fbm(phase + p * .33f, 5)), gravel = smoothstep(.02f, .3f, fbm(phase + p * .27f + X * 40, 5));
            float dust = std::exp(-std::max(0.f, std::max(std::abs(p.x) - xs[3] - .6f, std::abs(p.y) - ys[2] - .6f)) / .5f);
            c = mix({.13f, .09f, .056f, .19f}, {.19f, .165f, .132f, .225f}, .8f * gravel);
            c = mix(c, {.24f, .215f, .178f, .28f}, .55f * dust);
            c = mix(c, {.055f, .037f, .023f, .1f}, saturate(.62f * damp * (1 - .6f * dust) + .95f * std::min(rut, 1.f)));
            c = c * (1 - .34f * tread);
            a.moisture = env.moisture * .4f * damp;
            return .02f - .075f * rut + .03f * tread + .05f * fbm(phase + p * .5f, 4) - .03f;
        });
        for (int i = 0; i < 4200; i++) {
            Rng r(seed.child("ballast", i));
            float x = r.range(-hx, hx) + cx, y = r.range(-hy, hy) + cy, q = r.uniform();
            float size = .012f + .05f * q * q * q, rim = std::min(hx - std::abs(x - cx), hy - std::abs(y - cy));
            bool inside = std::abs(x) < xs[3] + .62f && std::abs(y) < ys[2] + .62f;
            if (inside || rim < .8f) continue;
            stone(r, {x, y, .004f}, size);
        }
    }

    void build() {
        float hx = .5f * clampf(params.get_float("length", 20), 14, 30), hy = .5f * clampf(params.get_float("width", 14), 11, 20);
        float storey = clampf(params.get_float("height", 11) / 3, 3.2f, 4.6f);
        for (int i = 0; i < 4; i++) xs[i] = lerpf(-hx, hx, i / 3.f);
        for (int j = 0; j < 3; j++) ys[j] = (j - 1) * hy;
        for (int l = 0; l < 3; l++) level[l] = kTop + storey * (l + 1) - .15f;
        cy1 = ys[1] - .55f;
        cy0 = cy1 - 3.1f;
        coreTop = level[2] + 1.35f;
        asset.meshes.reserve(40);
        tune(bare).metallic = tune(wire).metallic = .6f;
        tune(zinc).metallic = .42f;
        tune(zinc).anisotropy = 0;
        tune(zinc).weathering_tint = tune(bare).weathering_tint = tune(wire).weathering_tint = {.17f, .145f, .11f};
        tune(red).weathering_tint = {.12f, .07f, .045f};
        quarry(dirt, {.2f, .18f, .15f}, .24f, 2);
        fasteners(plates, bare);
        ribbed(bars, rebar);
        mushroom(bars, orange);
        tieHole();
        foundation();
        framework();
        floorJoists();
        floors();
        shaft();
        guards();
        materials();
        ground();
        CutoutVolume cut;
        cut.center = {1.2f, 1.2f, 0};
        cut.half_extents = {14.8f, 12.2f, 1};
        cut.target_z = -.06f;
        cut.blend_width = 4;
        asset.cutouts.push_back(cut);
        auto &h = asset.terrain_hint;
        h.patch_radius = 55;
        h.accent_radius = 0;
        h.slope_deg = .7f;
        h.relief_amplitude = .3f;
        h.scatter_grass = false;
        h.preferred_camera_dist = 20;
        h.preferred_target_z = 4.6f;
        complete(318000);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "steel_building_frame_wip";
    asset.category = "structure.construction";
    SteelFrame{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("steel_building_frame_wip", "structure.construction",
                    "Three-storey bolted steel frame under erection with bar joists, partial floor deck and a concrete lift core",
                    generate)
