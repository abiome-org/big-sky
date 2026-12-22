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
    // Rectangular section, w across and h in the vertical plane of the run.
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        Vec3 u = normalize(b - a), v = cross(Z, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Surface of revolution through (radius, z) pairs, listed so the outside is on the right.
    void lathe(const std::vector<Vec2>& prof, MaterialId mat, int n = 48) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (size_t j = 0; j + 1 < prof.size(); j++) {
            uint32_t base = m.positions.size();
            for (int k = 0; k < 2; k++)
                for (int i = 0; i <= n; i++) {
                    m.positions.push_back(radial(i == n ? 0 : kTwoPi * i / n) * prof[j + k].x + Z * prof[j + k].y);
                    Vec2 d = prof[j + 1] - prof[j];
                    m.normals.push_back(normalize(radial(i == n ? 0 : kTwoPi * i / n) * d.y - Z * d.x));
                    m.uvs.push_back({float(i) / n, prof[j + k].y});
                }
            for (uint32_t i = 0; i < uint32_t(n); i++) {
                uint32_t a = base + i, b = a + 1, d = a + n + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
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

struct Bunker : Yard {
    float half = clampf(params.get_float("width", 9) * .5f, 3, 9);
    float len = clampf(params.get_float("length", 16), 10, 40) * .5f;
    float wall = clampf(params.get_float("wall_height", 3), 1.8f, 4.5f);
    float feed = clampf(params.get_float("fill", .68f), .35f, .85f) * 2 * len - len;
    static constexpr float floorZ = .06f, lean = .105f, thick = .17f, module = 2.f;
    float crown = wall + 1.05f;
    float rear = -len - lean * wall; // inner lip of the battered back wall

    PartId floor = out.register_part("Bunker floor and apron", "ground.pavement");
    PartId panels = out.register_part("Tilt-up precast wall panels", "structure.retaining_wall");
    PartId legs = out.register_part("Panel buttresses and heel footing", "building.foundation");
    PartId plates = out.register_part("Weld plates and lifting pockets", "structure.connector");
    PartId feedface = out.register_part("Shaved silage feed face", "crop.silage");
    PartId chop = out.register_part("Loose chopped silage", "crop.silage");
    PartId film = out.register_part("White cover film", "structure.cover");
    PartId under = out.register_part("Black film reverse", "structure.cover");
    PartId tires = out.register_part("Split tire weights", "object.tire");
    PartId drain = out.register_part("Leachate trench drain", "infrastructure.drainage");
    PartId gravel = out.register_part("Feedyard surface", "ground.gravel");
    PartId grass = out.register_part("Yard-edge grasses", "vegetation.grass");

    using D = MicroDetailType;
    MaterialId cast = finish("precast_panel", B::CastConcrete, {.28f, .265f, .225f}, .3f, .83f, 0, D::LimeMortar, .11f, 38);
    MaterialId slab = finish("acid_etched_slab", B::WeatheredConcrete, {.2f, .185f, .155f}, .23f, .86f, 0, D::LimeMortar, .17f, 30);
    MaterialId silage = finish("corn_silage", B::PineDuffLitter, {.052f, .038f, .018f}, .24f, .94f, 0, D::ForestDuff, .5f, 62);
    MaterialId white = film_("bunker_film_white", {.6f, .605f, .59f}, .64f, .36f);
    MaterialId black = film_("bunker_film_black", {.018f, .018f, .019f}, .03f, .3f);
    MaterialId rubber = [&] {
        auto id = finish("aged_tire", B::AsphaltWeathered, {.024f, .0235f, .023f}, .034f, .92f, 0, D::LimeMortar, .08f, 60);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.068f, .06f, .049f};
        return out.custom_materials.set_material(m);
    }();
    MaterialId yellow = paint("faded_bollard_yellow", {.42f, .25f, .03f}, .42f, .66f);
    MaterialId steel = finish("weld_plate", B::RustedSteel, {.085f, .055f, .04f}, .13f, .84f, 0, D::LimeMortar, .15f, 60);
    MaterialId chaff(const char* name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::DryGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .3f, nir * .35f);
        m.roughness = .88f;
        m.coat_weight = 0;
        return out.custom_materials.register_material(m);
    }
    MaterialId leaf = chaff("chopped_leaf", {.043f, .032f, .013f}, .22f), stalk = chaff("chopped_stalk", {.095f, .062f, .025f}, .3f);
    MaterialId film_(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = finish(name, B::DarkPaintedWood, rgb, nir, rough, 0, D::MembraneRoof, .03f, 60);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.2f, .175f, .13f};
        m.coat_weight = .16f;
        m.coat_roughness = .27f;
        m.density_kg_m3 = 930;
        return out.custom_materials.set_material(m);
    }

    float inner(float z) const { return half - .22f + lean * std::max(0.f, z); }
    // Wing panels step down with the ramp of the driven-on pile.
    float crest(float y) const { return lerpf(wall, wall * .42f, smoothstep(len - 2 * module, len, y)); }

    Vec4 wallTone(Vec3 p, float run, float top, float key, bool inside, SurfaceAttrs& t) {
        float finger = fbm({run * 2.4f, p.z * .13f, key}, 3), fine = gradient_noise(p * 7);
        float board = gradient_noise({run * .8f, p.z * 9, key});
        float reach = std::exp(-(top - p.z) * 1.1f);
        float water = saturate(wear * (reach * (.55f + 1.9f * finger) + .6f * smoothstep(.1f, .5f, finger)));
        Vec3 c = Vec3{.315f, .297f, .252f} * (1 + .14f * (value_noise({key, 3, 1}) - .5f) * 2 + .1f * fine + .05f * board + .16f * fbm(p * .8f, 3));
        c = lerp(c, {.1f, .093f, .078f}, .68f * water);
        float splash = smoothstep(.75f, 0, p.z + .3f * gradient_noise({run * 2, 0, key}));
        c = lerp(c, {.112f, .087f, .056f}, .6f * splash);
        if (inside) {
            // Organic acids etch the paste and leave a brown tide line at fill height.
            float acid = saturate(.62f + .8f * finger + .5f * fine) * smoothstep(top + .1f, top - .5f, p.z);
            c = lerp(c, {.105f, .074f, .036f}, .7f * acid * (.4f + .6f * wear));
        }
        t.drip_factor = .4f * water;
        t.moisture = env.moisture * (.12f + .45f * splash);
        return {c, luminance(c) * 1.15f + .012f};
    }

    // One cast panel. X runs along the wall, Y is outward, both battered faces painted.
    void panel(const Mat4& xf, float w, float h0, float h1, int id) {
        Seed key = seed.child("panel", id);
        Rng r(key);
        float tilt = r.range(-.006f, .006f), shift = r.range(-.012f, .012f), hue = float(id) * 3.7f;
        Mat4 place = xf * at({0, shift, 0}) * Mat4::rotation_x(tilt);
        w -= .022f;
        auto top = [=](float u) { return lerpf(h0, h1, u); };
        auto face = [&](bool inside) {
            skin(inside ? "Panel inner face" : "Panel outer face", panels, cast, 15, 22,
                 [=, this](float u, float v) {
                     float s = inside ? 1 - u : u, z = -.35f + v * (top(s) - .025f + .35f);
                     float y = inside ? lean * std::max(0.f, z) : lean * std::max(0.f, z) + thick + .06f * (1 - saturate(z / wall));
                     return place.transform_point({(.5f - s) * w, y, z});
                 },
                 [=, this](Vec3 p, float u, float, SurfaceAttrs& t) {
                     return wallTone(p, (inside ? 1 - u : u) * w + id * 5.1f, top(inside ? 1 - u : u), hue, inside, t);
                 });
        };
        face(true);
        face(false);
        auto a = group("Panel edges", panels, place);
        for (int k = 0; k < 2; k++) {
            // Return edges and a chamfered cap close the slab.
            float x = (k ? -.5f : .5f) * w, h = k ? h1 : h0, s = k ? -1.f : 1.f;
            Mesh e;
            e.default_material = cast;
            e.default_part = panels;
            float y1 = lean * h, y2 = y1 + thick;
            e.positions = {{x, 0, -.35f}, {x, thick + .06f, -.35f}, {x, y2, h - .025f}, {x, y1, h - .025f}};
            e.indices = s > 0 ? std::vector<uint32_t>{0, 1, 2, 0, 2, 3} : std::vector<uint32_t>{0, 2, 1, 0, 3, 2};
            a.add(e);
        }
        Mesh cap;
        cap.default_material = cast;
        cap.default_part = panels;
        for (int i = 0; i <= 10; i++) {
            float u = i * .1f, h = top(u), x = (.5f - u) * w, y = lean * h;
            float chip = i % 10 ? .012f * std::max(0.f, gradient_noise({u * 9, hue, 2})) * wear * 2 : 0;
            for (Vec2 q : {Vec2{0, -.025f}, {.02f, 0}, {thick - .02f, 0}, {thick, -.025f}}) cap.positions.push_back({x, y + q.x, h + q.y - chip});
            if (!i) continue;
            uint32_t b = 4 * i;
            for (uint32_t k = 0; k < 3; k++) cap.indices.insert(cap.indices.end(), {b - 4 + k, b + k + 1, b + k, b - 4 + k, b - 3 + k, b + k + 1});
        }
        a.add(cap);
        auto rib = group("Buttress legs", legs, place);
        for (float x : {-w * .27f, w * .27f}) {
            float h = std::min(h0, h1) - .22f, d = .62f + .22f * h;
            constexpr float t = .085f;
            Mesh m;
            m.default_material = cast;
            m.default_part = legs;
            float y0 = thick * .5f;
            std::array<Vec2, 5> sec{{{y0, -.3f}, {d, -.3f}, {d, .16f}, {lean * h + thick + .07f, h}, {y0 + lean * h, h}}};
            for (float s : {-1.f, 1.f}) {
                uint32_t b = m.positions.size();
                for (auto q : sec) m.positions.push_back({x + s * t, q.x, q.y});
                for (uint32_t k = 1; k < 4; k++) {
                    if (s > 0) m.indices.insert(m.indices.end(), {b, b + k, b + k + 1});
                    else m.indices.insert(m.indices.end(), {b, b + k + 1, b + k});
                }
            }
            for (int k = 1; k < 4; k++) {
                uint32_t b = m.positions.size();
                Vec2 p = sec[k], q = sec[k + 1];
                m.positions.insert(m.positions.end(), {{x - t, p.x, p.y}, {x + t, p.x, p.y}, {x + t, q.x, q.y}, {x - t, q.x, q.y}});
                m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
            rib.add(m, {}, r.range(-.4f, .4f));
        }
        auto fit = group("Panel hardware", plates, place);
        for (float z : {.55f, std::min(h0, h1) - .45f})
            fit.box({-w * .5f - .011f, lean * z + thick + .035f, z}, {.2f, .014f, .13f}, steel, .003f);
        for (float x : {-w * .32f, w * .32f}) {
            float z = std::min(h0, h1) * .72f;
            fit.in(at({x, lean * z + thick + .012f, z}) * Mat4::rotation_x(-kHalfPi)).drum({}, .036f, .036f, .008f, mat_id(B::DarkInterior), 14);
        }
    }

    void walls() {
        int n = int(std::lround(2 * len / module));
        float w = 2 * len / n;
        for (int s : {-1, 1})
            for (int i = 0; i < n; i++) {
                float y = -len + (i + .5f) * w, a = y - w * .5f, b = y + w * .5f;
                Mat4 xf = at({s * (half - .22f), y, 0}) * Mat4::rotation_z(s > 0 ? -kHalfPi : kHalfPi);
                // Local +X runs toward -Y on the right-hand wall and +Y on the left.
                panel(xf, w, s > 0 ? crest(a) : crest(b), s > 0 ? crest(b) : crest(a), i + (s > 0 ? n : 0));
            }
        int m = int(std::lround(2 * half / 2.25f));
        float bw = 2 * (half - .2f) / m;
        for (int i = 0; i < m; i++)
            panel(at({(i + .5f - m * .5f) * bw, -len, 0}) * Mat4::rotation_z(kPi), bw, wall, wall, 2 * n + i);
        // Battered walls part at the back corners, so a leaning pier closes the wedge.
        auto pier = group("Corner closure piers", panels);
        for (float s : {-1.f, 1.f})
            pier.bar({s * (half - .06f), -len - .12f, -.35f}, {s * (half - .1f + lean * (wall - .3f)), rear - .07f, wall - .3f}, .34f, .34f, cast, .03f);
        auto a = group("Heel footing", legs);
        for (float s : {-1.f, 1.f}) a.box({s * (half + .48f), 0, -.19f}, {1.55f, 2 * len + 1.2f, .42f}, slab, .03f);
        a.box({0, -len - .55f, -.19f}, {2 * half + 1.6f, 1.6f, .42f}, slab, .03f);
    }

    float settle(float x, float y) const {
        Vec3 p{x, y, 0};
        return .13f * fbm(p * .55f + Vec3(4), 3) + .035f * fbm(p * 2.1f, 3);
    }
    // Packed profile: heaped above the walls, rolled down at the back and edges.
    float pile(float x, float y) const {
        float side = std::abs(x) / inner(wall), back = smoothstep(rear, -len + 4.3f, y);
        float shoulder = 1 - std::pow(saturate(side), 2.6f);
        float h = wall - .1f + (crown - wall) * shoulder * (.03f + .97f * back) - .42f * smoothstep(feed - 5, feed + .4f, y) * shoulder;
        return h + settle(x, y) * (.3f + .7f * shoulder);
    }
    float cut(float x) const { return feed + .3f * fbm({x * .5f, 2, 8}, 3) - .02f * x * x; }

    void silagePile() {
        // Defacer teeth rake the face vertically; packing layers read as near-level bands.
        auto rake = [](float x, float z) {
            return .035f * std::abs(std::sin(x * 5.2f + .4f * fbm({x, z * .6f, 1}, 2))) + .13f * fbm({x * .9f, z * 1.1f, 3}, 4) + .035f * fbm({x * 7, z * 7, 5}, 3);
        };
        auto body = [&](float x, float z, float y, SurfaceAttrs& t) {
            float warp = z + .22f * fbm({x * .35f, z * .4f, 7}, 3) + .035f * x;
            float band = value_noise({warp * 5.5f, 1, 2}) - .5f, thin = gradient_noise({x * .4f, y * .4f, warp * 24});
            float grain = gradient_noise({x * 31, y * 31, z * 31}), clod = fbm({x * 3.1f, y * 3.1f, z * 3.1f}, 3);
            float air = smoothstep(crown - .75f, crown - .1f, z + .2f * clod);
            Vec3 c = lerp(Vec3{.082f, .057f, .023f}, {.026f, .02f, .011f}, saturate(.5f + 1.5f * band + .8f * thin));
            c = lerp(c, {.108f, .074f, .032f}, saturate(.8f * clod));
            c = lerp(c, {.04f, .031f, .019f}, .55f * air) * (1 + .5f * grain);
            t.moisture = .12f + .3f * env.moisture;
            t.curvature = .3f * grain;
            return Vec4(c, lerpf(.17f, .37f, saturate(c.x * 5)));
        };
        float base = floorZ - .02f;
        skin("Feed face", feedface, silage, 190, 88,
             [&](float u, float v) {
                 float s = 1 - 2 * u, top = pile(s * (inner(wall) - .05f), feed - .4f) + .02f, z = base + v * (top - base);
                 float x = s * (inner(z) + .03f);
                 return Vec3{x, cut(x) + (1 - v) * .62f + rake(x, z) - .34f * smoothstep(.9f, 1, v), z};
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) { return body(p.x, p.z, p.y, t); });
        skin("Uncovered shoulder", feedface, silage, 110, 34,
             [&](float u, float v) {
                 float x = (2 * u - 1) * (inner(wall) - .02f), y = feed - 1.9f + v * (cut(x) - .3f - feed + 1.9f);
                 return Vec3{x, y, pile(x, y) + .045f * fbm({x * 5, y * 5, 2}, 3) - .005f};
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) { return body(p.x, p.z, p.y, t) * .8f; });
        auto toe = [this](float x, float y) {
            float d = y - cut(x) - .35f, skirt = .95f + .5f * fbm({x * .55f, 6, 1}, 3) + .3f * smoothstep(1.4f, .2f, std::abs(x + 1.3f));
            float h = .56f * std::pow(saturate(1 - d / (skirt + .35f)), 1.6f) * (.75f + .5f * smoothstep(1.8f, .1f, std::abs(x + 1.3f)));
            return base_() + h + .09f * saturate(h * 5) * fbm({x * 4, y * 4, 3}, 4);
        };
        skin("Sloughed toe", chop, silage, 150, 42,
             [&](float u, float v) {
                 float x = (2 * u - 1) * (inner(.1f) - .02f), y = cut(x) + .2f + v * 2.3f;
                 return Vec3{x, y, toe(x, y)};
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) {
                 auto c = body(p.x, .8f + p.z, p.y, t);
                 return c * 1.18f;
             });

        // Particle clumps give the cut its ragged silhouette.
        std::array<InstanceGroup, 5> clumps;
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Chopped silage clump";
            p.curves.resize(2);
            for (int i = 0; i < 2; i++) {
                p.curves[i].material = i ? stalk : leaf;
                p.curves[i].part = chop;
            }
            for (int i = 0; i < 330; i++) {
                Rng r(seed.child("chop", k * 1000 + i));
                Vec2 q = r.disk();
                float yaw = r.range(0, kTwoPi), run = r.range(.008f, .034f), up = r.range(-.004f, .016f), pitch = r.range(-.55f, .55f), w = r.range(.0012f, .0036f);
                Vec3 a{q.x * .2f, q.y * .2f, up}, d = radial(yaw) * run + Z * (run * pitch);
                float tone = r.range(-1.f, .8f);
                p.curves[r.chance(.27f)].add_strand({a, a + d * .5f + Z * .0015f, a + d}, {w, w, w * .7f}, tone);
            }
            clumps[k] = repeated(std::move(p));
        }
        auto dust = [&](Vec3 p, Vec3 n, Rng& r, float size) {
            // Clumps inherit the packing band they were torn from.
            SurfaceAttrs local;
            float band = clampf(body(p.x, std::max(p.z, .8f), p.y, local).x / .054f, .45f, 1.7f);
            float yaw = r.range(0, kTwoPi), tone = band * r.range(.75f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            auto f = Basis::from_normal(n);
            clumps[r.range_int(0, 4)].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        };
        for (int i = 0; i < 1900; i++) {
            Rng r(seed.child("face", i));
            float s = r.range(-.97f, .97f), v = r.range(.02f, .98f);
            float top = pile(s * inner(wall), feed - .4f), z = base + v * (top - base), x = s * inner(z);
            dust({x, cut(x) + (1 - v) * .62f + rake(x, z) - .34f * smoothstep(.9f, 1, v), z}, Y + Z * .16f, r, 1);
        }
        for (int i = 0; i < 1500; i++) {
            Rng r(seed.child("toe", i));
            float x = r.range(-.97f, .97f) * inner(0), y = cut(x) + .25f + 1.8f * std::pow(r.uniform(), 1.4f);
            float gx = (toe(x + .04f, y) - toe(x - .04f, y)) / .08f, gy = (toe(x, y + .04f) - toe(x, y - .04f)) / .08f;
            dust({x, y, std::max(floorZ, toe(x, y)) + .003f}, normalize(Vec3{-gx, -gy, 1}), r, 1.1f);
        }
        for (int i = 0; i < 330; i++) {
            Rng r(seed.child("dribble", i));
            float y = cut(0) + 1.6f + (len + 3.2f - cut(0)) * std::pow(r.uniform(), 1.7f), lane = r.chance(.5f) ? 1.f : -1.f;
            float x = r.chance(.6f) ? lane * .95f + r.normal(0, .22f) : r.range(-.95f, .95f) * inner(0);
            float size = r.range(.4f, 1.f);
            dust({x, y, floorZ + .004f}, Z, r, size);
        }
        for (int i = 0; i < 420; i++) {
            Rng r(seed.child("shoulder", i));
            float x = r.range(-.97f, .97f) * inner(wall), y = feed - r.range(.2f, 1.1f);
            dust({x, y, pile(x, y) + .01f}, Z, r, 1);
        }
        for (auto& g : clumps) commit(std::move(g));
        // Compressed slabs that broke off the face.
        std::array<InstanceGroup, 3> clods;
        for (int k = 0; k < 3; k++) {
            RockOptions o;
            o.subdivisions = 3;
            o.material = silage;
            o.part = chop;
            o.micro_roughness = .16f;
            Prototype p;
            p.name = "Silage clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", k), Vec3(1), o));
            clods[k] = repeated(std::move(p));
        }
        for (int i = 0; i < 130; i++) {
            Rng r(seed.child("fall", i));
            float x = r.range(-.92f, .92f) * inner(0), y = cut(x) + .5f + 1.9f * std::pow(r.uniform(), 1.3f), g = .03f + .13f * std::pow(r.uniform(), 2.5f);
            float yaw = r.range(0, kTwoPi), tone = r.range(.7f, 1.2f), flat = r.range(.45f, .75f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            clods[i % 3].add(at({x, y, std::max(floorZ, toe(x, y)) + g * .3f}) * Mat4::rotation_z(yaw) * Mat4::scale({g, g * .75f, g * flat}), st);
        }
        for (auto& g : clods) commit(std::move(g));
    }
    static constexpr float base_() { return floorZ - .03f; }

    // Film spans the heap, laps both walls and is turned back above the feed face.
    float hem(float x) const { return feed - .92f + .24f * fbm({x * .8f, 5, 5}, 3); }
    float sheet(float x, float y) const {
        float edge = inner(wall) + thick, a = std::abs(x);
        Vec3 p{x, y, 0};
        float tuck = ridged_fbm(Vec3{x * 1.1f, y * .42f, 2}, 3), fine = ridged_fbm(Vec3{x * 2.3f, y * 3.4f, 7}, 3);
        float fold = .055f * tuck + .022f * fine + .006f * gradient_noise(p * 11);
        float over = a > edge ? wall + .035f - 3.2f * (a - edge) : 1e9f;
        float lap = std::max(pile(clampf(x, -inner(wall) + .03f, inner(wall) - .03f), y), a > inner(wall) - .1f || y < rear + .1f ? wall + .02f : 0);
        return std::min(over, lap + .035f) + fold * (a > edge ? .6f : 1);
    }
    void covering() {
        float edge = inner(wall) + thick + .17f, y0 = rear - thick - .19f;
        auto point = [&](float u, float v) {
            float x = (2 * u - 1) * edge, y = lerpf(y0, hem(x), v);
            float drop = std::max(0.f, rear - thick - .02f - y);
            return Vec3{x + .02f * gradient_noise({x * 3, y * 3, 1}), y, sheet(x, y) - 2.6f * drop};
        };
        skin("White-side film", film, white, 230, 330, point,
             [&](Vec3 p, float u, float, SurfaceAttrs& t) {
                 Vec3 q{p.x, p.y, 0};
                 float trough = smoothstep(.34f, -.1f, ridged_fbm(Vec3{p.x * 1.1f, p.y * .42f, 2}, 3) - .32f);
                 float silt = saturate(wear * (.16f + .62f * smoothstep(-.05f, .5f, fbm(q * .8f + Vec3(3), 4)) + .5f * trough * smoothstep(-.1f, .4f, fbm(q * 2.7f, 3))));
                 Vec3 c = lerp(Vec3{.63f, .635f, .615f}, {.215f, .188f, .14f}, silt);
                 // Sheets are lapped and taped every four metres. Black shows where the lap curls.
                 float s = (p.y + len) / 3.9f + .05f * fbm({p.x * .9f, 1, 4}, 2), at0 = (s - std::floor(s)) * 3.9f;
                 float curl = smoothstep(-.1f, .4f, gradient_noise({p.x * 1.1f, std::floor(s), 6}));
                 float lapped = smoothstep(.02f, .05f, at0) * smoothstep(.1f + .13f * curl, .07f + .12f * curl, at0);
                 c = lerp(c, {.022f, .022f, .023f}, .92f * lapped);
                 float slit = smoothstep(.72f, .74f, value_noise(q * 1.7f)) * smoothstep(.055f, .03f, std::abs(gradient_noise(q * 2.2f)));
                 c = lerp(c, {.03f, .029f, .027f}, .8f * slit * wear);
                 t.moisture = env.moisture * .5f * trough;
                 t.drip_factor = .2f * silt;
                 return Vec4(c, lerpf(lerpf(.66f, .25f, silt), .035f, .92f * lapped));
             });
        // Turned-back margin: black reverse uppermost, rolled at the fold, slack along its free edge.
        skin("Turned-back black margin", under, black, 210, 26,
             [&](float u, float v) {
                 float x = (2 * u - 1) * (edge - .06f), w = 1.3f + .5f * fbm({x * .7f, 9, 2}, 3) + .12f * gradient_noise({x * 3.1f, 4, 4});
                 float t = kPi * saturate(v / .3f), s = saturate((v - .3f) / .7f);
                 float y = hem(x) + .055f * std::sin(t) - w * s, z = sheet(x, y);
                 float puff = .05f * std::abs(gradient_noise({x * 2.6f, y * 1.4f, 8})) + .03f * ridged_fbm({x * 2.2f, y * 1.9f, 3}, 3);
                 return Vec3{x, y, z + (1 - std::cos(t)) * .032f + s * .012f + puff * smoothstep(.25f, .5f, v) + .05f * smoothstep(.93f, 1, v) * std::abs(gradient_noise({x * 1.7f, 2, 2}))};
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) {
                 float silt = wear * .34f * smoothstep(.08f, .5f, fbm(p * 2.4f, 4));
                 t.moisture = .2f * env.moisture;
                 Vec3 c = lerp(Vec3{.02f, .02f, .021f}, {.13f, .112f, .082f}, silt);
                 return Vec4(c, lerpf(.03f, .17f, silt));
             });
        out.meshes.back().double_sided = true;
    }

    Prototype split(int id) {
        Prototype proto;
        proto.name = id == 2 ? "Whole tire" : "Split half tire";
        Mesh& m = proto.meshes.emplace_back();
        m.default_part = tires;
        m.default_material = rubber;
        float r = id == 1 ? .37f : .33f;
        std::vector<Vec2> sec;
        if (id == 2)
            sec = {{.205f, .055f}, {.23f, .085f}, {.265f, .1f}, {.3f, .092f}, {.324f, .068f}, {.332f, 0}, {.324f, -.068f}, {.3f, -.092f}, {.265f, -.1f}, {.23f, -.085f}, {.205f, -.055f}, {.24f, 0}};
        else
            // Cut round the crown: an open bowl of sidewall with a thin sawn rim.
            sec = {{r * .6f, .085f}, {r * .68f, .108f}, {r * .8f, .115f}, {r * .92f, .098f}, {r * .98f, .066f}, {r, 0}, {r - .016f, 0}, {r * .93f, .06f}, {r * .87f, .083f}, {r * .78f, .096f}, {r * .69f, .09f}, {r * .615f, .072f}};
        int n = 80, k = int(sec.size());
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= k; j++) {
                Vec2 p = sec[j % k];
                bool tread = j >= 4 && j <= 5;
                float lug = tread && (i + 2 * j) % 4 == 0 ? -.017f : 0;
                Vec3 d = radial(i == n ? 0 : kTwoPi * i / n);
                m.positions.push_back(d * (p.x + lug) + Z * (p.y + .006f * gradient_noise(d * 2 + Vec3(float(id)))));
                m.uvs.push_back({float(i) / n, float(j) / k});
                SurfaceAttrs t;
                t.wear = wear * (.05f + .3f * smoothstep(-.1f, .5f, gradient_noise(d * 4 + Z * p.y)));
                m.attrs.push_back(t);
                if (i == n || j == k) continue;
                uint32_t a = i * (k + 1) + j, b = a + k + 1;
                m.indices.insert(m.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= k; j++) m.normals[j] = m.normals[n * (k + 1) + j] = normalize(m.normals[j] + m.normals[n * (k + 1) + j]);
        geom_ops::compute_tangents(m);
        return proto;
    }

    void weights() {
        std::array<InstanceGroup, 3> kinds{repeated(split(0)), repeated(split(1)), repeated(split(2))};
        auto lay = [&](float x, float y, Rng& r, int kind, float lift) {
            constexpr float e = .3f;
            float zx0 = sheet(x - e, y), zx1 = sheet(x + e, y), zy0 = sheet(x, y - e), zy1 = sheet(x, y + e);
            Vec3 n = normalize(Vec3{(zx0 - zx1) / (2 * e), (zy0 - zy1) / (2 * e), 1});
            float z = std::max(sheet(x, y), .25f * (zx0 + zx1 + zy0 + zy1) + .012f) + lift;
            float yaw = r.range(0, kTwoPi), tone = r.range(.7f, 1.35f);
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .985f, tone * .95f};
            st.weathering = .3f * wear;
            auto f = Basis::from_normal(n);
            kinds[kind].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, {x, y, z}) * Mat4::rotation_z(yaw), st);
        };
        float span = inner(wall) - .3f;
        int cols = int(std::lround(2 * span / .92f)), rows = int(std::lround((feed - 1.f - rear) / .94f));
        for (int j = 0; j < rows; j++)
            for (int i = 0; i <= cols; i++) {
                Rng r(seed.child("row", j * 64 + i));
                float x = lerpf(-span, span, float(i) / cols) + r.normal(0, .045f), y = rear + .4f + j * .94f + r.normal(0, .05f);
                int kind = r.chance(.3f) ? 1 : 0;
                if (r.chance(.025f + .3f * env.wind_damage)) continue;
                if (y > hem(x) - .35f) continue;
                lay(x, y, r, kind, y > hem(x) - 1.3f ? .06f : 0);
            }
        // Closer spacing holds the vulnerable leading edge and wall seams.
        for (int i = 0; i <= cols * 3 / 2; i++) {
            Rng r(seed.child("edge", i));
            float x = lerpf(-span, span, float(i) / (cols * 3 / 2)) + r.normal(0, .03f), dy = r.normal(0, .04f);
            int kind = r.chance(.5f) ? 2 : 0;
            lay(x, hem(x) - .3f + dy, r, kind, kind ? .1f : .07f);
        }
        kinds[2].transforms.reserve(kinds[2].count());
        for (auto& g : kinds) commit(std::move(g));
    }

    void paving() {
        float y1 = len + 3.1f;
        auto a = group("Floor slab edges", floor);
        a.box({0, (y1 - len) * .5f, -.2f}, {2 * half + .1f, y1 + len, .48f}, slab, .03f);
        skin("Stained floor", floor, slab, int(2 * half / .09f), int((y1 - feed) / .09f),
             [&](float u, float v) { return Vec3{(2 * u - 1) * (half + .03f), feed + v * (y1 - feed), floorZ + .001f}; },
             [&](Vec3 p, float, float, SurfaceAttrs& t) {
                 Vec3 q{p.x, p.y, 0};
                 float mottle = fbm(q * .9f, 4), grit = gradient_noise(q * 9);
                 float jx = std::abs(p.x / 3 - .5f - std::round(p.x / 3 - .5f)) * 3, jy = std::abs(p.y / 3.6f - std::round(p.y / 3.6f)) * 3.6f;
                 float seam = smoothstep(.06f, .02f, std::min(jx, jy));
                 // Leachate fans out of the pile and follows the fall to the trench drain.
                 float reach = saturate(1 - (p.y - feed - .8f) / 6.5f), finger = fbm({p.x * 1.5f, p.y * .22f, 6}, 4);
                 float juice = saturate((1.35f * reach + 2.8f * finger - .1f) * (.65f + .6f * wear)) * (p.y < len + .8f ? 1.f : .35f);
                 float lane = std::abs(std::abs(p.x + .1f * std::sin(p.y * .8f)) - .98f);
                 float track = smoothstep(.3f, .1f, lane + .08f * mottle) * (.6f + .5f * gradient_noise({p.x * 6, p.y * 1.4f, 2}));
                 float scrape = .5f + .5f * std::sin(p.x * 23 + 2 * mottle);
                 Vec3 c = Vec3{.232f, .212f, .175f} * (1 + .26f * mottle + .12f * grit + .035f * scrape);
                 c = lerp(c, {.055f, .042f, .024f}, .82f * juice);
                 c = lerp(c, {.082f, .066f, .043f}, .55f * saturate(track));
                 c = c * (1 - .5f * seam);
                 t.moisture = saturate(.42f * smoothstep(.35f, .9f, juice) + env.moisture * .25f);
                 t.curvature = -.4f * seam;
                 return Vec4(c, luminance(c) * 1.2f + .01f);
             });
        auto d = group("Trench drain", drain, at({0, len + 1.05f, floorZ}));
        d.box({0, 0, -.004f}, {2 * half - .5f, .34f, .014f}, mat_id(B::DarkInterior));
        for (float s : {-1.f, 1.f}) d.box({0, s * .165f, .006f}, {2 * half - .5f, .035f, .016f}, steel);
        int bars = int((2 * half - .6f) / .06f);
        for (int i = 0; i <= bars; i++) d.box({-half + .3f + i * .06f, 0, .005f}, {.018f, .31f, .014f}, steel);
        // Dressed kerb posts guard the leading wall ends.
        for (float s : {-1.f, 1.f})
            d.as(plates).in(at({s * (half + .12f), -.55f, 0})).lathe({{.1f, -.6f}, {.1f, 1.02f}, {.07f, 1.09f}, {0, 1.11f}}, yellow, 20);
    }

    void grounds() {
        Surface s;
        s.lo = {-half - 3.9f, -len - 3.7f};
        s.hi = {half + 3.9f, len + 6.6f};
        auto pad = [this](float x, float y, float m) {
            return std::min({half + m - std::abs(x), y + len + m, len + 3.1f - y});
        };
        s.depth = [=, this](float x, float y) {
            float around = pad(x, y, 2.3f), yard = std::min({half + 2.1f - std::abs(x), len + 5.4f - y, y - len + 1});
            return std::min(3.f, std::max(around, yard));
        };
        s.bare = [=, this](float x, float y) { return y < len + .6f ? std::min(pad(x, y, 1.18f), len + .5f - y) : pad(x, y, .02f); };
        s.rut = [this](float x, float y) {
            float t = std::abs(std::abs(x - .22f * std::sin(y * .5f)) - .98f);
            return y > len + 2.9f ? smoothstep(.36f, .08f, t) : 0;
        };
        s.weeds = [bare = s.bare, this](float x, float y) { return y < len ? .8f * smoothstep(-.42f, -.03f, bare(x, y)) : 0; };
        s.stone = {.162f, .142f, .113f};
        s.fines = {.1f, .076f, .049f};
        s.cell = .11f;
        s.pebbles = 9000;
        s.tufts = 4600;
        surface(s, gravel, grass);
        out.terrain_hint.preferred_target_z = 1.7f;
        out.terrain_hint.preferred_camera_dist = 28;
    }

    void build() {
        walls();
        silagePile();
        covering();
        weights();
        paving();
        grounds();
        seal();
        out.estimated_mass_kg = 720.0 * 2 * half * wall * (feed + len) + 2400.0 * thick * wall * (4 * len + 2 * half);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "silage_bunker_trench";
    out.category = "structure.agricultural";
    Bunker{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("silage_bunker_trench", "structure.agricultural",
                    "Three-sided precast bunker silo with corn silage under black-and-white film and rows of split tires",
                    generate)
