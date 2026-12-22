#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
// A drafting frame. Everything drawn through it lands in one mesh and part.
struct Pen {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Pen in(const Mat4& m) const { return {mesh, part, frame * m}; }
    Pen as(PartId p) const { return {mesh, p, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const { append_mesh(mesh, m, frame * xf, tint); }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(c), tint);
    }
    void drum(Vec3 base, float r0, float r1, float h, MaterialId mat, int n = 24) const {
        add(geom_ops::make_cylinder(r0, r1, h, n, 1, mat, part), at(base));
    }
    void cone(Vec3 a, Vec3 b, float r0, float r1, MaterialId mat, int n = 16) const {
        auto f = Basis::from_normal(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a)).drum({}, r0, r1, length(b - a), mat, n);
    }
    void torus(Vec3 c, float major, float minor, MaterialId mat, int n = 96, int k = 6) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= k; j++) {
                float a = i == n ? 0 : kTwoPi * i / n, b = j == k ? 0 : kTwoPi * j / k;
                Vec3 d = radial(a) * std::cos(b) + Z * std::sin(b);
                m.positions.push_back(c + radial(a) * major + d * minor);
                m.normals.push_back(d);
                m.uvs.push_back({float(i) / n, float(j) / k});
                if (i == n || j == k) continue;
                uint32_t p = i * (k + 1) + j, q = p + k + 1;
                m.indices.insert(m.indices.end(), {p, q, q + 1, p, q + 1, p + 1});
            }
        add(m);
    }
};

struct Yard {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering * .7f + env.age * .3f);

    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, float metal,
                      MicroDetailType detail, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        if (metal < .5f) m.anisotropy = 0;
        return out.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = finish(name, B::DarkPaintedWood, rgb, nir, rough, 0, MicroDetailType::StuccoTrowel, .01f, 44);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.105f, .082f, .058f};
        m.density_kg_m3 = 7850;
        m.combustibility = 0;
        return out.custom_materials.set_material(m);
    }

    Pen group(const char* name, PartId part, const Mat4& frame = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, frame};
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        return g;
    }
    void commit(InstanceGroup g) {
        if (g.count()) out.instances.push_back(std::move(g));
    }

    // Parametric skin whose reflectance is painted per vertex in linear RGB plus 850 nm.
    // Indices below zero depth are dropped where keep() rejects the whole cell.
    using Shape = std::function<Vec3(float, float)>;
    using Paint = std::function<Vec4(Vec3, float, float, SurfaceAttrs&)>;
    Mesh& skin(const char* name, PartId part, MaterialId mat, int nx, int ny, const Shape& shape,
               const Paint& color, bool closed = false, float cull = -1e9f) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float u = float(i) / nx, v = float(j) / ny;
                Vec3 p = shape(closed && i == nx ? 0 : u, v);
                SurfaceAttrs t;
                m.positions.push_back(p);
                m.uvs.push_back({p.x + p.y * .001f, p.z + p.y});
                m.vertex_albedo.push_back(color(p, u, v, t));
                m.attrs.push_back(t);
            }
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (std::max({m.positions[a].z, m.positions[b].z, m.positions[c].z, m.positions[d].z}) < cull)
                    continue;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        if (closed)
            for (int j = 0; j <= ny; j++) {
                auto &a = m.normals[j * (nx + 1)], &b = m.normals[j * (nx + 1) + nx];
                a = b = normalize(a + b);
            }
        geom_ops::compute_tangents(m);
        return m;
    }

    Prototype tuft(Seed key, PartId part, float tall) {
        Prototype p;
        p.name = "Grass tuft";
        p.curves.resize(2);
        float live = saturate(smoothstep(.02f, .3f, env.season) * (1.12f - smoothstep(.55f, .95f, env.season)));
        live = live * (.42f + .5f * env.moisture + .2f) * (1 - env.burn_severity);
        for (int i = 0; i < 2; i++) {
            p.curves[i].part = part;
            p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
        }
        for (int i = 0; i < 64; i++) {
            Rng r(key.child("blade", i));
            Vec2 q = r.disk();
            Vec3 d{q.x, q.y, 0};
            float h = tall * r.range(.38f, 1.f), w = r.range(.0016f, .0038f);
            Vec3 root = d * .075f - Z * .03f;
            Vec3 tip = root + d * (h * .55f) + X * (.12f * h) + Z * (h * (1 - .42f * length_sq(d)));
            float tone = r.range(-.8f, .7f);
            p.curves[r.chance(live)].add_strand(
                {root, lerp(root, tip, .4f) + Z * (h * .13f), lerp(root, tip, .75f) + Z * (h * .1f), tip},
                {w, w * .9f, w * .5f, .0002f}, tone);
        }
        return p;
    }

    // Traffic surface laid over a graded pad. depth(x, y) is metres inside the
    // spread, and the rim dips below grade so sod and stone interlock.
    struct Surface {
        Vec2 lo, hi;
        std::function<float(float, float)> depth;
        std::function<float(float, float)> bare;   // > 0 where nothing may be scattered
        std::function<float(float, float)> rut;    // 0 .. 1 wheel compaction
        std::function<float(float, float)> weeds;  // 0 .. 1 extra growth
        Vec3 stone{.178f, .158f, .131f};
        Vec3 fines{.112f, .089f, .062f};
        float cell = .14f;
        int pebbles = 9000, tufts = 3200;
    };
    void surface(const Surface& s, PartId gravel, PartId grass) {
        Vec2 size = s.hi - s.lo;
        auto edge = [&](Vec3 p) { return s.depth(p.x, p.y) + .95f * fbm(p * .62f + Vec3(3.7f), 4) + 1.1f * gradient_noise(p * .21f + Vec3(1.9f)); };
        auto level = [&](Vec3 p) {
            float d = edge(p), rut = s.rut(p.x, p.y);
            return lerpf(-.075f, .022f, smoothstep(-.42f, .3f, d)) - .009f * rut + .008f * fbm(p * 2.3f, 3);
        };
        skin("Graded yard surface", gravel, mat_id(B::GravelRoad), int(size.x / s.cell), int(size.y / s.cell),
             [&](float u, float v) {
                 Vec3 p{s.lo.x + size.x * u, s.lo.y + size.y * v, 0};
                 p.z = level(p);
                 return p;
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) {
                 p.z = 0;
                 float patch = fbm(p * .43f + Vec3(8), 4), grit = gradient_noise(p * 5.1f);
                 float rut = s.rut(p.x, p.y);
                 float dirt = saturate(.42f + 1.1f * patch - .5f * rut + .55f * smoothstep(.9f, -.2f, edge(p)));
                 Vec3 c = lerp(s.stone, s.fines, dirt) * (1 + .22f * grit + .17f * rut);
                 t.moisture = env.moisture * (.16f + .4f * smoothstep(.05f, .5f, -patch));
                 t.color_jitter = .5f * grit;
                 return Vec4(c, luminance(c) * lerpf(1.18f, 1.5f, dirt));
             },
             false, -.05f);
        std::array<InstanceGroup, 5> stones, tufts;
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.part = gravel;
            o.subdivisions = 1;
            o.material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad);
            Prototype p;
            p.name = "Crushed limestone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = repeated(std::move(p));
            tufts[i] = repeated(tuft(seed.child("tuft", i), grass, i < 4 ? .19f + .04f * i : .48f));
        }
        auto spot = [&](Rng& r) {
            float x = r.range(s.lo.x, s.hi.x);
            float y = r.range(s.lo.y, s.hi.y);
            return Vec3{x, y, 0};
        };
        for (int i = 0; i < s.pebbles; i++) {
            Rng r(seed.child("scatter", i));
            Vec3 p = spot(r);
            float d = edge(p);
            if (d < -.35f || s.bare(p.x, p.y) > 0 || !r.chance(.9f - .75f * s.rut(p.x, p.y))) continue;
            float g = .007f + .034f * std::pow(r.uniform(), 3.f);
            float yaw = r.range(0, kTwoPi), flat = r.range(.45f, .8f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.12f));
            st.nir_scale = st.tint_scale.x;
            p.z = std::max(0.f, level(p)) + g * .15f;
            stones[r.range_int(0, 4)].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({g, g * .8f, g * flat}), st);
        }
        for (int i = 0; i < s.tufts * 3; i++) {
            Rng r(seed.child("sod", i));
            Vec3 p = spot(r);
            if (s.bare(p.x, p.y) > 0) continue;
            // Growth is rank along the stone's margin and thins into the mown field.
            float d = edge(p), rim = std::min({p.x - s.lo.x, s.hi.x - p.x, p.y - s.lo.y, s.hi.y - p.y});
            float growth = smoothstep(.25f, -.35f, d) * lerpf(.16f, 1, smoothstep(-1.9f, -.45f, d));
            growth = std::max(growth, s.weeds(p.x, p.y)) * smoothstep(-.1f, 1.5f, rim + .6f * gradient_noise(p * .8f));
            float patch = .55f + 1.1f * gradient_noise(p * 1.3f);
            if (!r.chance(growth * patch * .5f)) continue;
            float g = r.range(.55f, 1.25f), yaw = r.range(0, kTwoPi);
            int kind = r.chance(.07f) ? 4 : r.range_int(0, 3);
            InstanceState st;
            st.tint_scale = Vec3(r.range(1.f, 1.5f));
            tufts[kind].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({g, g, g * (1 - .6f * env.snow_load)}), st);
        }
        for (auto& g : stones) commit(std::move(g));
        for (auto& g : tufts) commit(std::move(g));

        CutoutVolume pad;
        pad.center = {(s.lo.x + s.hi.x) * .5f, (s.lo.y + s.hi.y) * .5f, 0};
        pad.half_extents = {size.x * .5f, size.y * .5f, 1};
        pad.blend_width = 4.5f;
        out.cutouts.push_back(pad);
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.patch_radius = std::max(size.x, size.y) * .5f + 24;
        h.accent_radius = 22;
        h.relief_amplitude = .42f;
        h.slope_deg = .5f;
        h.grass_density = 1.6f;
    }

    void seal() {
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = 2;
        geom_ops::populate_surface_attrs(out, bake);
        // Prototype space knows nothing about grade. Placements carry their own staining.
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& t : m.attrs) t.height_above_ground = 2;
        for (auto& m : out.meshes) {
            for (auto& t : m.attrs) {
                float splash = smoothstep(.7f, 0, t.height_above_ground);
                t.wear = saturate(t.wear + wear * (.08f + .22f * splash));
            }
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

struct Stack : Yard {
    static constexpr float L = 2.42f, W = 1.22f, Hb = 1.27f, dunnage = .11f, girth = .775f, reel = 1.24f;
    float cover = clampf(params.get_float("tarp", 1), 0, 1);
    int rounds = std::lround(clampf(params.get_float("round_bales", 3), 0, 3));
    struct Block {
        Vec3 c;
        float yaw;
        int tier;
    };
    std::vector<Block> blocks = [this] {
        // 5 x 4 at grade, then 4 x 3 and 2 x 2. Each tier breaks the joints below it.
        std::vector<Block> b;
        constexpr std::array<std::array<int, 2>, 3> tiers{{{5, 4}, {4, 3}, {2, 2}}};
        for (int t = 0; t < 3; t++)
            for (int j = 0; j < tiers[t][1]; j++)
                for (int i = 0; i < tiers[t][0]; i++) {
                    Rng r(seed.child("stow", t * 100 + j * 10 + i));
                    float dx = r.range(-.03f, .03f), dy = r.range(-.035f, .035f), yaw = r.range(-.014f, .014f);
                    b.push_back({{(i - (tiers[t][0] - 1) * .5f) * (L + .015f) + dx, (j - (tiers[t][1] - 1) * .5f) * (W + .02f) + dy,
                                  dunnage + (t + .5f) * (Hb - .012f)}, yaw, t});
                }
        return b;
    }();

    PartId bale = out.register_part("Large square straw bales", "crop.bale");
    PartId twine = out.register_part("Baling twine", "crop.twine");
    PartId stalks = out.register_part("Loose straw", "crop.straw");
    PartId roll = out.register_part("Net-wrapped round bales", "crop.bale");
    PartId tarp = out.register_part("Weathered poly tarpaulin", "structure.cover");
    PartId rope = out.register_part("Tie-down ropes", "structure.rope");
    PartId tires = out.register_part("Tire weights", "object.tire");
    PartId logs = out.register_part("Dunnage poles", "structure.timber");
    PartId gravel = out.register_part("Stackyard surface", "ground.gravel");
    PartId grass = out.register_part("Field-edge grasses", "vegetation.grass");

    using D = MicroDetailType;
    MaterialId packed = [&] {
        auto id = finish("packed_straw", B::PineDuffLitter, {.34f, .245f, .112f}, .44f, .9f, 0, D::ForestDuff, .34f, 46);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.17f, .145f, .105f};
        m.density_kg_m3 = 170;
        return out.custom_materials.set_material(m);
    }();
    MaterialId straw(const char* name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::DryGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .42f, nir * .5f);
        return out.custom_materials.register_material(m);
    }
    float bleach = saturate(.25f + .6f * env.age);
    MaterialId gold = straw("straw_stalk_gold", lerp(Vec3{.39f, .245f, .078f}, {.35f, .25f, .115f}, bleach), .48f);
    MaterialId grey = straw("straw_stalk_weathered", {.205f, .152f, .085f}, .34f);
    MaterialId poly = [&] {
        auto id = finish("woven_poly_tarp", B::DarkPaintedWood, {.08f, .2f, .42f}, .47f, .47f, 0, D::MembraneRoof, .05f, 90);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.19f, .2f, .2f};
        m.coat_weight = .1f;
        m.coat_roughness = .34f;
        m.density_kg_m3 = 920;
        return out.custom_materials.set_material(m);
    }();
    MaterialId silver = finish("tarp_silver_reverse", B::GalvanizedSteel, {.34f, .352f, .355f}, .38f, .5f, .35f, D::MembraneRoof, .05f, 90);
    MaterialId orange = paint("sisal_orange_twine", {.42f, .15f, .035f}, .5f, .7f);
    MaterialId hemp = paint("poly_rope", {.36f, .33f, .25f}, .45f, .8f);
    MaterialId rubber = [&] {
        auto id = finish("aged_tire", B::AsphaltWeathered, {.026f, .0255f, .025f}, .036f, .9f, 0, D::LimeMortar, .08f, 60);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.068f, .06f, .049f};
        return out.custom_materials.set_material(m);
    }();
    MaterialId net = finish("net_wrap_straw", B::PineDuffLitter, {.37f, .285f, .155f}, .45f, .86f, 0, D::ForestDuff, .28f, 50);

    static Vec3 rounded(Vec3 p, Vec3 half, float r, Vec3& n) {
        Vec3 core = half - Vec3(r);
        Vec3 q{clampf(p.x, -core.x, core.x), clampf(p.y, -core.y, core.y), clampf(p.z, -core.z, core.z)};
        n = normalize(p - q);
        return q + n * r;
    }
    static constexpr float cord(int k) { return (k - 2.5f) * .196f; }

    // Plunger flakes about 9 cm thick, six twines pulled into the crop, stalk ends cut on the sides.
    Vec3 press(Vec3 p, Vec3 half, float key, Vec3& n, float& groove) {
        p = rounded(p, half, .075f, n);
        float flake = p.x / .092f + .35f * fbm(Vec3{p.x * 2 + key, p.y * 2.2f, p.z * 2.2f}, 2);
        float seam = smoothstep(.36f, .5f, std::abs(flake - std::floor(flake) - .5f)) * (1 - std::abs(n.x));
        float puff = value_noise({std::floor(flake), key, 2}) - .5f;
        float tight = 0;
        for (int k = 0; k < 6; k++) tight = std::max(tight, std::exp(-std::pow((p.y - cord(k)) / .03f, 2.f)));
        tight *= 1 - std::abs(n.y);
        groove = saturate(seam + tight);
        float bulge = .02f * (1 - std::pow(std::abs(p.z / half.z), 4.f)) * std::abs(n.y);
        return p + n * (bulge + .026f * puff * (1 - std::abs(n.x)) - .017f * seam - .024f * tight + .02f * fbm(p * 5 + Vec3(key), 4));
    }

    // Scatter combed stalks over a skin. Most lie flat, some spring away from it.
    void fuzz(CurveSet& c, Rng& r, Vec3 p, Vec3 n, Vec3 grain, float spring, float len) {
        auto f = Basis::from_normal(n);
        float yaw = r.range(0, kTwoPi);
        Vec3 d = normalize(f.tangent * std::cos(yaw) + f.bitangent * std::sin(yaw) + grain);
        float s = len * r.range(.4f, 1.3f), rise = spring * std::pow(r.uniform(), 2.f), w = r.range(.0011f, .0027f);
        float sway = r.range(-.25f, .25f), tone = r.range(-1.f, .7f);
        Vec3 side = cross(n, d) * (sway * s);
        c.add_strand({p - n * .012f, p + d * (.5f * s) + n * (rise * s * .7f + .004f) + side * .3f, p + d * s + n * (rise * s) + side},
                     {w, w, w * .7f}, tone);
    }

    Prototype square(int id) {
        Prototype proto;
        proto.name = "Large square bale";
        Vec3 half{L * .5f, W * .5f, Hb * .5f};
        float key = 17.f + 5.3f * id;
        Mesh& m = proto.meshes.emplace_back();
        m.default_part = bale;
        m.default_material = packed;
        for (int ax = 0; ax < 3; ax++)
            for (float s : {-1.f, 1.f}) {
                int b = (ax + 1) % 3, c = (ax + 2) % 3;
                int nb = b == 0 ? 78 : 34, nc = c == 0 ? 78 : 34;
                uint32_t base = m.positions.size();
                for (int j = 0; j <= nc; j++)
                    for (int i = 0; i <= nb; i++) {
                        Vec3 p;
                        p[ax] = s * half[ax];
                        p[b] = (2.f * i / nb - 1) * half[b];
                        p[c] = (2.f * j / nc - 1) * half[c] * s;
                        Vec3 n;
                        float groove;
                        p = press(p, half, key, n, groove);
                        m.positions.push_back(p);
                        m.normals.push_back(n);
                        m.uvs.push_back({float(i) * .03f, float(j) * .03f});
                        // Side faces show open straw ends: a peppering of dark hollows.
                        Vec2 cell = worley_noise(p * 46 + Vec3(key));
                        float hollow = std::abs(n.y) * smoothstep(.34f, .12f, cell.x);
                        float lay = fbm(p * Vec3{5, 26, 26} + Vec3(key), 3);
                        Vec3 rgb = Vec3{.33f, .222f, .087f} * (1 + .55f * lay) * (1 - .5f * groove) * (1 - .42f * hollow);
                        m.vertex_albedo.emplace_back(rgb, lerpf(.24f, .47f, saturate(rgb.x * 2.6f)));
                        SurfaceAttrs t;
                        t.curvature = -.5f * groove;
                        m.attrs.push_back(t);
                        if (i == nb || j == nc) continue;
                        uint32_t k = base + j * (nb + 1) + i, q = k + nb + 1;
                        m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
                    }
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        proto.curves.resize(3);
        auto &hay = proto.curves[0], &pale = proto.curves[1], &cords = proto.curves[2];
        hay.material = gold;
        pale.material = grey;
        hay.part = pale.part = stalks;
        cords.type = CurveSet::CurveType::RoundBSpline;
        cords.material = orange;
        cords.part = twine;
        for (int k = 0; k < 6; k++) {
            std::vector<Vec3> path;
            for (int i = 0; i <= 44; i++) {
                float t = kTwoPi * i / 44, cx = std::cos(t), cz = std::sin(t), q = std::max(std::abs(cx), std::abs(cz));
                Vec3 n;
                float groove;
                Vec3 p = press({cx / q * half.x, cord(k), cz / q * half.z}, half, key, n, groove);
                path.push_back(p + n * .004f);
            }
            cords.add_strand(path, std::vector<float>(path.size(), .0042f), .2f);
        }
        float total = half.x * half.y + half.x * half.z + half.y * half.z;
        for (int i = 0; i < 11500; i++) {
            Rng r(seed.child("stalk", id * 20000 + i));
            float pick = r.uniform() * total, s = r.chance(.5f) ? 1.f : -1.f;
            int ax = pick < half.x * half.y ? 2 : pick < half.x * (half.y + half.z) ? 1 : 0;
            Vec3 p, n;
            for (int k = 0; k < 3; k++) p[k] = r.range(-half[k], half[k]);
            p[ax] = s * half[ax];
            float groove;
            p = press(p, half, key, n, groove);
            Vec3 grain = ax == 0 ? Vec3{} : Vec3{0, 0, ax == 1 ? .9f : 0} + Y * (ax == 2 ? 1.1f : 0);
            auto& set = r.chance(.3f) ? pale : hay;
            float spring = r.chance(.12f) ? 1.1f : .22f;
            fuzz(set, r, p, n, grain, spring, ax == 1 ? .055f : .1f);
        }
        return proto;
    }

    Prototype round() {
        Prototype proto;
        proto.name = "Round bale";
        Mesh& m = proto.meshes.emplace_back();
        m.default_part = roll;
        m.default_material = net;
        constexpr int n = 112, ny = 26, nr = 30;
        auto hull = [&](float a, float y) {
            Vec3 d{std::cos(a), 0, std::sin(a)};
            float shoulder = .05f * std::pow(std::abs(y) / (reel * .5f), 10.f);
            float sag = d.z < -.86f ? .11f * (-.86f - d.z) / .14f : 0;
            return d * (girth - shoulder - sag * girth + .014f * fbm(Vec3{d.x * 3, y * 5, d.z * 3}, 3));
        };
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * (i % n) / n, y = (float(j) / ny - .5f) * reel;
                Vec3 p = hull(a, y) + Y * y;
                m.positions.push_back(p);
                m.uvs.push_back({a, y});
                float band = std::sin(y * 90), wash = fbm(Vec3{p.x * 4, y * 14, p.z * 4}, 3);
                // The weather side greys while the shaded underside keeps its colour.
                Vec3 c = lerp(Vec3{.34f, .235f, .1f}, {.2f, .168f, .122f}, bleach * smoothstep(-.1f, .8f, std::sin(a) + .5f * wash));
                c = c * (1 + .3f * wash + .06f * band);
                m.vertex_albedo.emplace_back(c, luminance(c) * 1.35f + .06f);
                m.attrs.push_back({});
                if (i == n || j == ny) continue;
                uint32_t k = j * (n + 1) + i, q = k + n + 1;
                m.indices.insert(m.indices.end(), {k, q + 1, k + 1, k, q, q + 1});
            }
        for (float s : {-1.f, 1.f}) {
            uint32_t base = m.positions.size();
            for (int j = 0; j <= nr; j++)
                for (int i = 0; i <= n; i++) {
                    float a = kTwoPi * (i % n) / n, f = float(j) / nr;
                    Vec3 q = hull(a, reel * .5f) * f;
                    // Rolled swath leaves a spiral of ridges on each end.
                    float turn = f * 13 + a / kTwoPi + .3f * gradient_noise(q * 5), ridge = std::sin(kTwoPi * turn);
                    float out2 = .016f * ridge + .03f * fbm(q * 7 + Vec3(s), 3) - .03f * smoothstep(.9f, 1, f);
                    m.positions.push_back(q + Y * (s * (reel * .5f + (j == nr ? 0 : out2))));
                    m.uvs.push_back({q.x, q.z});
                    Vec3 c = Vec3{.3f, .205f, .083f} * (1 + .3f * ridge + .5f * gradient_noise(q * 21));
                    m.vertex_albedo.emplace_back(c, luminance(c) * 1.4f + .05f);
                    m.attrs.push_back({});
                    if (i == n || j == nr) continue;
                    uint32_t k = base + j * (n + 1) + i, b = k + n + 1;
                    if (s > 0) m.indices.insert(m.indices.end(), {k, k + 1, b + 1, k, b + 1, b});
                    else m.indices.insert(m.indices.end(), {k, b + 1, k + 1, k, b, b + 1});
                }
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        proto.curves.resize(2);
        proto.curves[0].material = gold;
        proto.curves[1].material = grey;
        for (auto& c : proto.curves) c.part = stalks;
        for (int i = 0; i < 9500; i++) {
            Rng r(seed.child("coil", i));
            float a = r.range(0, kTwoPi), t = r.uniform();
            Vec3 d{std::cos(a), 0, std::sin(a)}, around{-d.z, 0, d.x};
            auto& set = proto.curves[r.chance(.4f)];
            if (i % 6 == 0) {
                float y = (t - .5f) * reel * .98f;
                fuzz(set, r, hull(a, y) + Y * y, d, around * 5.f, .02f, .07f);
            } else {
                float s = i % 2 ? 1.f : -1.f;
                fuzz(set, r, hull(a, .6f) * std::sqrt(t) + Y * (s * (reel * .5f + .008f)), Y * s, around * 1.5f, .5f, .085f);
            }
        }
        return proto;
    }

    Prototype tire() {
        Prototype proto;
        proto.name = "Worn passenger tire";
        Mesh& m = proto.meshes.emplace_back();
        m.default_part = tires;
        m.default_material = rubber;
        // Closed carcass section around the bead, sidewall, shoulder and crown.
        constexpr std::array<Vec2, 15> sec{{{.205f, .062f}, {.225f, .085f}, {.262f, .1f}, {.298f, .094f}, {.321f, .075f}, {.33f, .045f},
                                            {.332f, 0}, {.33f, -.045f}, {.321f, -.075f}, {.298f, -.094f}, {.262f, -.1f}, {.225f, -.085f},
                                            {.205f, -.062f}, {.24f, -.055f}, {.24f, .055f}}};
        constexpr int n = 60, k = int(sec.size());
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= k; j++) {
                Vec2 p = sec[j % k];
                bool tread = p.x > .315f;
                float lug = tread ? ((i + (p.y > 0 ? 0 : 1)) % 3 == 0 ? -.009f : 0) : 0;
                m.positions.push_back(radial(i == n ? 0 : kTwoPi * i / n) * (p.x + lug) + Z * p.y);
                m.uvs.push_back({float(i) / n, float(j) / k});
                SurfaceAttrs t;
                t.wear = .3f * wear;
                t.color_jitter = tread ? .3f : -.1f;
                m.attrs.push_back(t);
                if (i == n || j == k) continue;
                uint32_t a = i * (k + 1) + j, b = a + k + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        return proto;
    }

    // Drop a woven sheet on the stack with position-based dynamics. The step
    // edges, tension folds and hanging corners all come out of the solve.
    struct Cloth {
        static constexpr int nx = 101, ny = 77;
        static constexpr float h = .108f;
        std::vector<Vec3> p, q;
        Vec3& at(int i, int j) { return p[j * nx + i]; }
    };
    Cloth drape() {
        Cloth c;
        Rng r(seed.child("throw"));
        float skew = r.range(-.045f, .045f);
        Mat4 lay = Mat4::translation({-1.25f, -.62f, 0}) * Mat4::rotation_z(skew);
        for (int j = 0; j < c.ny; j++)
            for (int i = 0; i < c.nx; i++) {
                Vec3 s = lay.transform_point({(i - (c.nx - 1) * .5f) * c.h, (j - (c.ny - 1) * .5f) * c.h * (.86f + .14f * cover), 0});
                s.z = 4.04f + .05f * gradient_noise(s * .9f);
                c.p.push_back(s);
            }
        c.q = c.p;
        struct Link {
            uint32_t a, b;
            float rest, k;
        };
        std::vector<Link> links;
        auto join = [&](int i, int j, int di, int dj, float k) {
            if (i + di >= c.nx || j + dj >= c.ny || i + di < 0) return;
            links.push_back({uint32_t(j * c.nx + i), uint32_t((j + dj) * c.nx + i + di), c.h * std::hypot(float(di), float(dj)), k});
        };
        for (int j = 0; j < c.ny; j++)
            for (int i = 0; i < c.nx; i++) {
                join(i, j, 1, 0, .5f);
                join(i, j, 0, 1, .5f);
                join(i, j, 1, 1, .16f);
                join(i, j, -1, 1, .16f);
                join(i, j, 3, 0, .035f);
                join(i, j, 0, 3, .035f);
            }
        constexpr float skin = .035f;
        for (int step = 0; step < 210; step++) {
            for (size_t k = 0; k < c.p.size(); k++) {
                int i = int(k) % c.nx, j = int(k) / c.nx;
                bool hem = (j < 2 || j > c.ny - 3) && i % 22 > 17;
                Vec3 v = (c.p[k] - c.q[k]) * .965f;
                c.q[k] = c.p[k];
                c.p[k] += v - Z * (hem ? .0062f : .0024f);
            }
            for (int it = 0; it < 9; it++)
                for (auto& l : links) {
                    Vec3 d = c.p[l.b] - c.p[l.a];
                    float len = length(d);
                    // Weave resists stretch, never compression along the thread.
                    float k = l.rest < 2 * c.h || len > l.rest ? l.k : l.k * .4f;
                    d *= k * (len - l.rest) / std::max(len, 1e-5f);
                    c.p[l.a] += d;
                    c.p[l.b] -= d;
                }
            for (size_t k = 0; k < c.p.size(); k++) {
                Vec3& p = c.p[k];
                bool hit = false;
                for (auto& b : blocks) {
                    Vec3 d = p - b.c, e{L * .5f + skin, W * .5f + skin, Hb * .5f + skin};
                    Vec3 in{e.x - std::abs(d.x), e.y - std::abs(d.y), e.z - std::abs(d.z)};
                    if (in.x <= 0 || in.y <= 0 || in.z <= 0) continue;
                    if (d.z > 0 && in.z < .3f && in.z <= std::min(in.x, in.y) + .12f) p.z = b.c.z + e.z;
                    else if (in.y < in.x) p.y = b.c.y + std::copysign(e.y, d.y);
                    else p.x = b.c.x + std::copysign(e.x, d.x);
                    hit = true;
                }
                if (p.z < .05f) {
                    p.z = .05f;
                    hit = true;
                }
                if (hit) c.q[k] = lerp(c.q[k], p, .62f);
            }
        }
        return c;
    }

    void covering() {
        if (cover <= .05f) return;
        Cloth c = drape();
        auto sample = [&](float u, float v) {
            auto w = [](float t) {
                return std::array<float, 4>{((2 - t) * t - 1) * t * .5f, ((3 * t - 5) * t * t + 2) * .5f, ((4 - 3 * t) * t + 1) * t * .5f, (t - 1) * t * t * .5f};
            };
            float x = u * (c.nx - 1), y = v * (c.ny - 1);
            int i = std::min(int(x), c.nx - 2), j = std::min(int(y), c.ny - 2);
            auto a = w(x - i), b = w(y - j);
            Vec3 s;
            for (int m = 0; m < 4; m++)
                for (int n = 0; n < 4; n++) s += c.at(std::clamp(i + n - 1, 0, c.nx - 1), std::clamp(j + m - 1, 0, c.ny - 1)) * (a[n] * b[m]);
            return s;
        };
        auto normal = [&](float u, float v) {
            float e = .006f;
            Vec3 a = sample(saturate(u + e), v) - sample(saturate(u - e), v), b = sample(u, saturate(v + e)) - sample(u, saturate(v - e));
            return normalize(cross(a, b));
        };
        float wide = (c.nx - 1) * c.h, deep = (c.ny - 1) * c.h;
        auto crease = [=](float u, float v) {
            // Square fold marks from the package, softened by use, over fine crumpling.
            float x = u * wide / .92f, y = v * deep / .92f;
            float dx = std::abs(x - std::round(x)) * .92f, dy = std::abs(y - std::round(y)) * .92f;
            Vec3 p{u * wide, v * deep, 2};
            return .013f * std::exp(-dx * dx / .0011f) + .013f * std::exp(-dy * dy / .0011f) + .013f * ridged_fbm(p * 1.3f, 3) +
                   .0045f * gradient_noise(p * 9);
        };
        auto top = [&, crease](float u, float v) { return sample(u, v) + normal(u, v) * (.006f + crease(u, v)); };
        auto& m = skin("Tarpaulin face", tarp, poly, (c.nx - 1) * 2, (c.ny - 1) * 2, top,
             [&](Vec3 p, float u, float v, SurfaceAttrs& t) {
                 Vec3 n = normal(u, v), q{u * wide, v * deep, 0};
                 float edge = std::min({u * wide, (1 - u) * wide, v * deep, (1 - v) * deep});
                 float sun = saturate(.25f + .75f * n.z) * (.35f + .65f * wear);
                 float blotch = fbm(q * .7f, 4), scuff = ridged_fbm(q * 2.1f + Vec3(5), 3);
                 Vec3 blue = lerp(Vec3{.022f, .085f, .25f}, {.17f, .268f, .372f}, saturate(sun + .95f * blotch + 9 * (crease(u, v) - .004f)));
                 // Laminate wears off first along ridges, leaving the grey-silver scrim.
                 float bare = wear * smoothstep(.5f, .74f, scuff + .8f * blotch + 9 * crease(u, v) - .1f) * smoothstep(.1f, .8f, n.z + .2f);
                 blue = lerp(blue, {.355f, .372f, .372f}, .8f * bare);
                 float silt = saturate(.62f * wear * smoothstep(-.02f, .3f, fbm(q * 1.6f + Vec3(9), 4)) * (.25f + .75f * n.z) + .5f * smoothstep(.7f, .05f, p.z));
                 blue = lerp(blue, {.17f, .142f, .1f}, silt);
                 blue = blue * (1 - .28f * smoothstep(.075f, .06f, edge) + .05f * gradient_noise(q * 6));
                 t.moisture = env.moisture * .3f * n.z;
                 return Vec4(blue, lerpf(lerpf(.44f, .33f, bare), .24f, silt));
             });
        for (int i = 0; i < int(m.indices.size()); i += 6) {
            // Wind tears open along the exposed end.
            float u = float((i / 6) % (2 * (c.nx - 1))) / (2 * (c.nx - 1)), v = float((i / 6) / (2 * (c.nx - 1))) / (2 * (c.ny - 1));
            float rip = fbm({u * 9, v * 5, 31}, 3) + .5f * u;
            if (env.wind_damage > .01f && rip > 1.08f - .75f * env.wind_damage)
                for (int k = 1; k < 6; k++) m.indices[i + k] = m.indices[i];
        }
        skin("Tarpaulin reverse", tarp, silver, c.nx - 1, c.ny - 1,
             [&](float u, float v) { return sample(1 - u, v) - normal(1 - u, v) * .008f; },
             [](Vec3, float, float, SurfaceAttrs&) { return Vec4(.33f, .342f, .345f, .37f); });

        auto weights = repeated(tire());
        auto ties = group("Grommets", tarp);
        CurveSet lines;
        lines.name = "Tie-down ropes";
        lines.type = CurveSet::CurveType::RoundBSpline;
        lines.material = hemp;
        lines.part = rope;
        auto rest = [&](Vec3 p, Vec3 n, float yaw, float tone) {
            auto f = Basis::from_normal(n);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            weights.add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p + n * .1f) * Mat4::rotation_z(yaw), st);
        };
        for (int k = 0; k < 5; k++) {
            Rng r(seed.child("rope", k));
            float u = .075f + k * .213f + r.range(-.012f, .012f);
            std::vector<Vec3> path;
            for (int j = 0; j <= 90; j++) {
                float v = j / 90.f;
                Vec3 p = top(clampf(u + .004f * std::sin(v * 21 + k), 0, 1), v) + normal(u, v) * .013f;
                path.push_back(p);
            }
            for (int end = 0; end < 2; end++) {
                Vec3 hem = end ? path.back() : path.front();
                float sgn = end ? 1.f : -1.f;
                float yaw = r.range(0, kTwoPi), tone = r.range(.8f, 1.35f), out2 = r.range(.16f, .34f);
                Vec3 foot{hem.x + .1f, sgn * std::max(std::abs(hem.y) + out2, W * 2 + .42f), .02f};
                // Weights hang against the stack on the front and lie on the ground behind it.
                if (hem.z > .8f && k % 2 == 0) {
                    Vec3 hang{hem.x, hem.y + sgn * .16f, hem.z - .62f};
                    for (auto& b : blocks)
                        if (b.tier == 0 && hang.z < 1.3f) hang.y = sgn * std::max(std::abs(hang.y), 2 * W + .2f);
                    rest(hang - Y * (sgn * .1f), Y * sgn, yaw, tone);
                    foot = hang + Z * .25f;
                } else
                    rest(foot, normalize(Vec3{.05f, sgn * .04f, 1}), yaw, tone);
                Vec3 grip = foot + Z * .13f, mid = lerp(hem, grip, .5f) - Z * .05f;
                std::vector<Vec3> tail{hem, mid, grip};
                if (end) path.insert(path.end(), tail.begin() + 1, tail.end());
                else path.insert(path.begin(), {grip, mid});
            }
            lines.add_strand(path, std::vector<float>(path.size(), .0085f), r.range(-.5f, .4f));
        }
        // Loose tires sit wherever the sheet is close to level.
        int placed = 0;
        std::vector<Vec3> taken;
        for (int k = 0; k < 900 && placed < 13; k++) {
            Rng r(seed.child("weight", k));
            float u = r.range(.04f, .96f), v = r.range(.08f, .95f), yaw = r.range(0, kTwoPi), tone = r.range(.8f, 1.5f);
            Vec3 p = top(u, v), n = normal(u, v);
            if (n.z < .965f || p.z < 1) continue;
            float slack = 0;
            for (float a = 0; a < 6; a += 1.05f) {
                Vec3 q = top(saturate(u + .3f * std::cos(a) / wide), saturate(v + .3f * std::sin(a) / deep));
                slack = std::max(slack, std::abs(dot(q - p, n)));
            }
            if (slack > .1f || std::any_of(taken.begin(), taken.end(), [&](Vec3 q) { return length(q - p) < .95f; })) continue;
            taken.push_back(p);
            rest(p + n * (slack * .35f), n, yaw, tone);
            placed++;
        }
        for (int k = 0; k < 13; k++)
            for (float v : {.006f, .994f}) {
                float u = .02f + k * .08f;
                Vec3 n = normal(u, v);
                auto f = Basis::from_normal(n);
                ties.in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, top(u, v) + n * .004f)).torus({}, .013f, .004f, silver, 12, 5);
            }
        out.curves.push_back(std::move(lines));
        commit(std::move(weights));
    }

    void stow() {
        std::array<InstanceGroup, 4> kinds;
        for (int i = 0; i < 4; i++) kinds[i] = repeated(square(i));
        for (size_t i = 0; i < blocks.size(); i++) {
            Rng r(seed.child("bale", i));
            auto& b = blocks[i];
            float tone = r.range(.72f, 1.14f), age = wear * r.range(.2f, 1.f), flip = r.chance(.5f) ? kPi : 0;
            InstanceState st;
            st.tint_scale = lerp(Vec3{tone, tone * .985f, tone * .95f}, Vec3{.62f, .66f, .78f} * tone, .7f * age);
            st.nir_scale = tone;
            st.weathering = .25f * age;
            st.moisture = b.tier == 0 ? .22f * env.moisture : 0;
            st.scorch = env.burn_severity;
            kinds[r.range_int(0, 3)].add(at(b.c) * Mat4::rotation_z(b.yaw + flip), st);
        }
        for (auto& g : kinds) commit(std::move(g));
        auto a = group("Dunnage", logs);
        for (int i = 0; i < 11; i++) {
            Rng r(seed.child("pole", i));
            float x = (i - 5) * 1.17f, tilt = r.range(-.05f, .05f), end = 2 * W + r.range(.05f, .3f), end2 = 2 * W + r.range(.02f, .3f);
            a.cone({x - tilt, -end2, .045f}, {x + tilt, end, .045f}, .07f, .06f, mat_id(B::WeatheredTimber), 14);
        }
        if (!rounds) return;
        auto rolls = repeated(round());
        constexpr std::array<Vec4, 3> spots{{{7.15f, -1.12f, .1f, 1.02f}, {7.32f, 1.0f, -.13f, .97f}, {5.35f, 4.05f, .92f, 1}}};
        for (int i = 0; i < rounds; i++) {
            Rng r(seed.child("round", i));
            auto s = spots[i];
            float tone = r.range(.88f, 1.08f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.scorch = env.burn_severity;
            rolls.add(at({s.x, s.y, girth * s.w * .885f}) * Mat4::rotation_z(s.z) * Mat4::scale(s.w), st);
        }
        commit(std::move(rolls));
    }

    void grounds() {
        Surface s;
        s.lo = {-8.6f, -5.f};
        s.hi = {10.4f, 7.f};
        auto off = [](float x, float y) {
            float dx = std::max(std::abs(x) - 2.5f * L, 0.f), dy = std::max(std::abs(y) - 2 * W, 0.f);
            return std::hypot(dx, dy) + std::min(0.f, std::max(std::abs(x) - 2.5f * L, std::abs(y) - 2 * W));
        };
        s.depth = [=](float x, float y) {
            return std::min(3.f, std::max(1.3f - off(x, y), std::min({5.4f - y, y + 3.2f, x + 7.1f, 8.9f - x})));
        };
        s.bare = [=](float x, float y) { return -off(x, y) - .1f; };
        s.rut = [](float x, float y) {
            float t = std::abs(std::abs(y - 4.2f - .3f * std::sin(x * .35f)) - .85f);
            return x < 4.2f || x > 6.4f ? smoothstep(.34f, .06f, t) : 0.f;
        };
        s.weeds = [=](float x, float y) { return .35f * smoothstep(.5f, .05f, off(x, y)); };
        s.stone = {.168f, .142f, .107f};
        s.fines = {.108f, .077f, .046f};
        s.cell = .1f;
        s.pebbles = 7000;
        s.tufts = 4200;
        surface(s, gravel, grass);
        // Broken straw drifts at the working face and trails off along the wheel path.
        std::array<CurveSet, 2> litter;
        for (int i = 0; i < 2; i++) {
            litter[i].name = "Shattered straw";
            litter[i].material = i ? grey : gold;
            litter[i].part = stalks;
        }
        for (int i = 0; i < 36000; i++) {
            Rng r(seed.child("litter", i));
            float x = r.range(-7.4f, 9.6f), y = r.range(-4.6f, 7.4f), yaw = r.range(0, kTwoPi), len = r.range(.035f, .19f);
            float d = off(x, y), lift = r.range(.004f, .022f), tone = r.range(-.9f, .6f), w = r.range(.0013f, .003f);
            if (d < -.08f) continue;
            float thick = std::exp(-d * (y > 0 ? .75f : 1.9f)) + .16f * smoothstep(-.1f, .5f, gradient_noise({x * .9f, y * .9f, 4}));
            thick += .8f * std::exp(-2.2f * std::hypot(x - 5.35f, y - 4.05f) * .55f);
            if (!r.chance(saturate(thick * (.75f + gradient_noise({x * 1.7f, y * 1.7f, 1}))))) continue;
            Vec3 p{x, y, .024f + lift}, q = radial(yaw) * len;
            litter[r.chance(.45f)].add_strand({p, p + q * .5f + Z * (.004f + lift * .5f), p + q}, {w, w, w * .8f}, tone);
        }
        for (auto& c : litter) out.curves.push_back(std::move(c));
        // Flakes that slid off a cut bale.
        Prototype flake;
        flake.name = "Loose flake";
        flake.curves.resize(2);
        flake.curves[0].material = gold;
        flake.curves[1].material = grey;
        for (auto& c : flake.curves) c.part = stalks;
        Vec3 half{.52f, .4f, .055f};
        flake.meshes.push_back(geom_ops::make_beveled_box(half * .93f, .03f, packed, bale));
        for (int i = 0; i < 3400; i++) {
            Rng r(seed.child("flake", i));
            float x = r.range(-half.x, half.x), y = r.range(-half.y, half.y), s = r.chance(.7f) ? 1.f : -1.f;
            float sag = .03f * gradient_noise({x * 5, y * 5, 2});
            fuzz(flake.curves[r.chance(.25f)], r, {x, y, s * half.z + sag}, Z * s, {}, .5f, .13f);
        }
        auto fallen = repeated(std::move(flake));
        constexpr std::array<Vec4, 5> lie{{{-3.7f, 3.35f, .3f, .08f}, {-3.15f, 3.7f, 1.1f, .16f}, {-4.5f, 3.1f, 2.f, .07f}, {1.9f, 3.2f, .7f, .07f}, {6.f, 2.55f, 1.9f, .07f}}};
        for (auto q : lie) fallen.add(at({q.x, q.y, q.w}) * Mat4::rotation_z(q.z) * Mat4::rotation_x(q.w - .07f));
        commit(std::move(fallen));
        out.terrain_hint.preferred_target_z = 1.75f;
        out.terrain_hint.preferred_camera_dist = 23;
    }

    void build() {
        stow();
        covering();
        grounds();
        seal();
        out.estimated_mass_kg = 36 * 560 + rounds * 380;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "hay_bale_stack_covered";
    out.category = "structure.agricultural";
    Stack{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("hay_bale_stack_covered", "structure.agricultural",
                    "Stepped stack of 36 large square straw bales under a draped, tire-weighted poly tarpaulin with round bales",
                    generate)
