#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
Vec4 tone(Vec4 c, float gain) { return c * std::max(gain, .05f); }
float gauss(float x, float width) { return std::exp(-x * x / (width * width)); }

// Regular surface. shade() returns linear RGB + 850 nm reflectance per vertex, so
// stains run across construction joints instead of stopping at mesh boundaries.
template <class Point, class Shade>
Mesh patch(int nx, int ny, M id, PartId part, Point point, Shade shade, bool flip = false) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    nx = std::max(nx, 1);
    ny = std::max(ny, 1);
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    m.uvs.resize(m.positions.size());
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    m.vertex_albedo.resize(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++)
        m.vertex_albedo[i] = shade(m.positions[i], m.normals[i], m.attrs[i]);
    return m;
}

// Box with rounded arrises and enough vertices to carry shaded weathering.
template <class Shade>
Mesh block(Vec3 size, float bevel, float step, M id, PartId part, Shade shade) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    Vec3 h = size * .5f;
    bevel = std::min(bevel, .45f * std::min({h.x, h.y, h.z}));
    Vec3 core = h - Vec3(bevel);
    auto stops = [&](int k) {
        std::vector<float> s{-h[k]};
        int n = std::max(1, int(std::ceil(2 * core[k] / step)));
        for (int i = 0; i <= n; i++) s.push_back(lerpf(-core[k], core[k], float(i) / n));
        s.push_back(h[k]);
        return s;
    };
    for (int k = 0; k < 3; k++)
        for (float side : {-1.f, 1.f}) {
            int iu = (k + 1) % 3, iv = (k + 2) % 3;
            auto us = stops(iu), vs = stops(iv);
            uint32_t base = m.positions.size(), row = us.size();
            for (size_t j = 0; j < vs.size(); j++)
                for (size_t i = 0; i < us.size(); i++) {
                    Vec3 p;
                    p[k] = side * h[k];
                    p[iu] = us[i];
                    p[iv] = vs[j];
                    Vec3 in{clampf(p.x, -core.x, core.x), clampf(p.y, -core.y, core.y), clampf(p.z, -core.z, core.z)};
                    Vec3 n = normalize(p - in);
                    m.positions.push_back(in + n * bevel);
                    m.normals.push_back(n);
                    if (i + 1 == us.size() || j + 1 == vs.size()) continue;
                    uint32_t a = base + j * row + i, b = a + 1, d = a + row, c = d + 1;
                    if (side < 0) std::swap(b, d);
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                }
        }
    m.uvs.resize(m.positions.size());
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    m.vertex_albedo.resize(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++)
        m.vertex_albedo[i] = shade(m.positions[i], m.normals[i], m.attrs[i]);
    return m;
}

// Local drawing frame for fabricated parts.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4 &t) const { return {m, part, xf * t}; }
    void add(const Mesh &mesh, const Mat4 &t = {}, float tint = 0) const {
        geom_ops::append_mesh(m, mesh, xf * t, tint);
    }
    void box(Vec3 p, Vec3 size, M id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M id, int n = 10, float tint = 0) const {
        Basis f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    // Rectangular member from a to b, w across and h deep.
    void bar(Vec3 a, Vec3 b, float w, float h, M id, float bevel = 0, float tint = 0) const {
        Vec3 dir = normalize(b - a);
        Vec3 side = normalize(cross(std::abs(dir.z) > .99f ? Y : Z, dir));
        add(geom_ops::make_beveled_box(Vec3{length(b - a), w, h} * .5f, bevel, id, part),
            Mat4::from_basis(dir, side, cross(dir, side), (a + b) * .5f), tint);
    }
};

// Octagonal block capitals on a 5 x 7 lattice. Each pair is an (x, y) node.
std::string_view glyph(char c) {
    switch (c) {
    case 'A': return "00 05 16 36 45 40|03 43";
    case 'B': return "00 06 36 45 44 33 03|33 42 41 30 00";
    case 'C': return "45 36 16 05 01 10 30 41";
    case 'D': return "00 06 36 45 41 30 00";
    case 'E': return "46 06 00 40|03 33";
    case 'F': return "46 06 00|03 33";
    case 'G': return "45 36 16 05 01 10 30 41 43 23";
    case 'H': return "00 06|40 46|03 43";
    case 'I': return "20 26";
    case 'K': return "00 06|46 03 40";
    case 'L': return "06 00 40";
    case 'M': return "00 06 23 46 40";
    case 'N': return "00 06 40 46";
    case 'O':
    case '0': return "01 05 16 36 45 41 30 10 01";
    case 'P': return "00 06 36 45 44 33 03";
    case 'R': return "00 06 36 45 44 33 03|23 40";
    case 'S': return "45 36 16 05 04 13 33 42 41 30 10 01";
    case 'T': return "06 46|26 20";
    case 'U': return "06 01 10 30 41 46";
    case 'V': return "06 20 46";
    case 'W': return "06 00 23 40 46";
    case 'X': return "00 46|06 40";
    case 'Y': return "06 23 46|23 20";
    case '1': return "15 26 20|10 30";
    case '2': return "05 16 36 45 44 00 40";
    case '3': return "05 16 36 45 44 33 42 41 30 10 01|13 33";
    case '4': return "30 36 02 42";
    case '5': return "46 06 03 33 42 41 30 10 01";
    case '6': return "45 36 16 05 01 10 30 41 42 33 03";
    case '7': return "06 46 20";
    case '8': return "13 04 05 16 36 45 44 33 13 02 01 10 30 41 42 33";
    case '9': return "01 10 30 41 45 36 16 05 04 13 43";
    case '-': return "13 33";
    }
    return "";
}

// Centred lettering in the XY plane, facing +Z. wear(p) in 0..1 drops flecks of paint.
template <class Wear>
Mesh lettering(std::string_view text, float height, float weight, M id, PartId part, Vec4 colour, Wear wear) {
    Mesh out;
    out.default_material = id;
    out.default_part = part;
    float cell = height / 6, advance = cell * 6;
    float pen = -.5f * (text.size() * advance - 2 * cell);
    for (char c : text) {
        auto g = glyph(c);
        Vec3 last;
        bool down = false;
        for (size_t i = 0; i + 1 < g.size(); i++) {
            if (g[i] == '|') down = false;
            if (g[i] < '0' || g[i] > '9') continue;
            Vec3 p{pen + (g[i] - '0') * cell, (g[i + 1] - '0') * cell - height / 2, 0};
            i++;
            if (down) {
                Vec3 dir = normalize(p - last), side = cross(Z, dir) * (.5f * weight);
                Vec3 a = last - dir * (.33f * weight), b = p + dir * (.33f * weight);
                int n = std::clamp(int(length(b - a) / (.3f * weight)), 2, 40);
                geom_ops::append_mesh(out, patch(n, 3, id, part,
                    [&](float u, float v) { return lerp(a, b, u) + side * (2 * v - 1); },
                    [&](Vec3 q, Vec3, SurfaceAttrs &) { return tone(colour, 1 - .35f * wear(q)); }));
            }
            last = p;
            down = true;
        }
        pen += advance;
    }
    // Lift worn cells off entirely so the substrate shows through.
    std::vector<uint32_t> kept;
    for (size_t i = 0; i < out.indices.size(); i += 3) {
        Vec3 p = (out.positions[out.indices[i]] + out.positions[out.indices[i + 1]] + out.positions[out.indices[i + 2]]) / 3;
        if (wear(p) < .78f) kept.insert(kept.end(), out.indices.begin() + i, out.indices.begin() + i + 3);
    }
    out.indices = std::move(kept);
    out.face_materials.clear();
    out.face_parts.clear();
    return out;
}

struct Studio {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.35f * env.age + .65f * env.weathering);
    float straw = saturate(.12f + 1.5f * std::abs(env.season - .42f) - .35f * env.moisture + .8f * env.burn_severity);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 31;

    Studio(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p, const char *name, const char *category)
        : out(o), seed(s), env(e), params(p) {
        out = {};
        out.asset_name = name;
        out.category = category;
        out.meshes.reserve(160); // Frames keep references into this vector.
    }

    M paint(const char *name, B base, Vec3 rgb, float nir, float rough, D detail, float bump = .05f, float scale = 24) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = lerp(rgb * .6f, {.11f, .09f, .067f}, .5f);
        return out.custom_materials.register_material(m);
    }
    // Enamel or zinc over steel. The film hides the conductor underneath.
    M coated(const char *name, Vec3 rgb, float nir, float rough = .5f, float metallic = 0) {
        M id = paint(name, B::DarkPaintedWood, rgb, nir, rough, D::CorrugatedMetal, .012f, 19);
        auto m = out.custom_materials.get(id);
        m.metallic = metallic;
        m.density_kg_m3 = 7850;
        m.specific_heat_j_kgk = 480;
        m.combustibility = 0;
        m.coat_weight = .12f;
        m.coat_roughness = .35f;
        return out.custom_materials.set_material(m);
    }
    PartId label(const char *name, const char *semantic) { return out.register_part(name, semantic); }
    Frame group(const char *name, PartId part, const Mat4 &xf = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part, xf};
    }
    void keep(const char *name, Mesh m) {
        m.name = name;
        out.meshes.push_back(std::move(m));
    }
    size_t repeat(Prototype p) {
        auto &g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }
    InstanceState vary(Rng &r, float spread) const {
        InstanceState s;
        float v = 1 + r.range(-spread, spread), warm = 1 + r.range(-spread, spread) * .25f;
        s.tint_scale = {v * warm, v, v / warm};
        s.nir_scale = v;
        return s;
    }

    // Weathered cast concrete. Runoff streaks follow gravity, splashback darkens the toe.
    Vec4 concrete(Vec3 p, Vec3 n, Vec4 base, float grime = 1) const {
        float broad = fbm(phase + p * .55f, 4), fine = fbm(phase + p * 4.3f, 3);
        float wall = 1 - std::abs(n.z);
        float streak = smoothstep(.02f, .5f, fbm(phase + p * Vec3{3.1f, 3.1f, .22f}, 4)) * wall;
        float splash = std::exp(-3.2f * std::max(p.z, 0.f)) * wall;
        Vec4 c = tone(base, 1 + .30f * broad + .16f * fine);
        c = mix(c, {.085f, .078f, .062f, .13f}, saturate(grime * wear * (.62f * streak + .3f * splash)));
        return tone(c, 1 - .22f * env.moisture * (.4f + splash));
    }
    Vec4 sod(Vec3 p) const {
        float clump = saturate(.5f + .95f * fbm(phase + p * .8f, 4)), broad = saturate(.5f + fbm(phase + p * .17f, 3));
        float dry = saturate(straw * .75f + .7f * (broad - .5f) + .35f * (clump - .5f));
        return tone(mix({.06f, .075f, .025f, .42f}, {.165f, .132f, .06f, .35f}, dry), .72f + .5f * clump);
    }

    // Unmown blades point every way, so the sward has no common waxy glint.
    M blades(B source, const char *name) {
        auto m = out.custom_materials.get(mat_id(source));
        m.name = name;
        m.coat_weight = .03f;
        m.roughness = .78f;
        m.ior = 1.3f;
        return out.custom_materials.set_material(m);
    }
    Vec4 builtin(B id) const {
        auto &r = out.custom_materials.get(mat_id(id)).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }
    // Tussocks scattered over r. place() may move the root or scale it, and returns the survival chance.
    template <class Place>
    void turf(PartId part, Vec2 lo, Vec2 hi, float density, float height, Place place) {
        size_t first = out.instances.size();
        for (int k = 0; k < 6; k++) {
            Prototype p;
            p.name = "Rough grass tussock";
            p.curves.resize(2);
            p.curves[0].material = blades(B::LiveGrass, "matte_live_sward");
            p.curves[1].material = blades(B::DryGrass, "matte_cured_sward");
            for (auto &c : p.curves) c.part = part;
            for (int j = 0; j < 90; j++) {
                Rng q(seed.child("tussock", k).child(j));
                Vec2 d = q.disk(), bend = q.disk();
                float h = height * q.range(.4f, 1.25f), w = q.range(.0014f, .0032f);
                Vec3 root{d.x * .17f, d.y * .17f, -.03f}, tip{bend.x * .7f * h, bend.y * .7f * h, h};
                float dry = saturate(straw + .5f * (k / 5.f - .5f));
                bool dead = q.chance(dry);
                float tint = q.range(-.9f, .7f);
                p.curves[dead].add_strand({root, root + tip * .5f + Z * (.14f * h), root + tip}, {w, .8f * w, .0002f}, tint);
            }
            std::erase_if(p.curves, [](const CurveSet &c) { return c.empty(); });
            repeat(std::move(p));
        }
        int n = int((hi.x - lo.x) * (hi.y - lo.y) * density);
        for (int i = 0; i < n; i++) {
            Rng q(seed.child("sward", i));
            Vec3 p;
            p.x = q.range(lo.x, hi.x);
            p.y = q.range(lo.y, hi.y);
            float size = q.range(.6f, 1.35f), yaw = q.range(0, kTwoPi);
            int kind = q.range_int(0, 5);
            float chance = place(p, size);
            if (!q.chance(chance)) continue;
            InstanceState s = vary(q, .2f);
            s.tint_scale = s.tint_scale * Vec3{1.12f, 1.02f, .95f};
            out.instances[first + kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) *
                                                Mat4::scale({size, size, size * (1 - .75f * env.burn_severity)}), s);
        }
    }
    // Loose aggregate. place() seats the stone and returns its survival chance.
    template <class Place>
    void stones(PartId part, M id, Vec2 lo, Vec2 hi, int count, float largest, Place place) {
        size_t first = out.instances.size();
        for (int k = 0; k < 6; k++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 9;
            o.material = id;
            o.part = part;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", k), {1, .8f, .62f}, o));
            repeat(std::move(p));
        }
        for (int i = 0; i < count; i++) {
            Rng q(seed.child("scree", i));
            Vec3 p;
            p.x = q.range(lo.x, hi.x);
            p.y = q.range(lo.y, hi.y);
            float t = q.uniform(), size = largest * (.18f + .82f * t * t * t), yaw = q.range(0, kTwoPi), roll = q.range(-.5f, .5f);
            int kind = q.range_int(0, 5);
            float chance = place(p, size);
            if (!q.chance(chance)) continue;
            out.instances[first + kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) *
                                                Mat4::scale(size), vary(q, .3f));
        }
    }

    void grade(Vec2 lo, Vec2 hi, float z, float blend, M id = 0) {
        CutoutVolume c;
        c.center = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, 0};
        c.half_extents = {(hi.x - lo.x) / 2, (hi.y - lo.y) / 2, 1};
        c.target_z = z;
        c.blend_width = blend;
        c.surface_material = id;
        out.cutouts.push_back(c);
    }
    void finish(float ao_radius) {
        std::erase_if(out.meshes, [](const Mesh &m) { return m.empty(); });
        std::erase_if(out.curves, [](const CurveSet &c) { return c.empty(); });
        std::erase_if(out.instances, [](const InstanceGroup &g) { return g.transforms.empty(); });
        AttrBakeOptions bake;
        bake.ao_radius = ao_radius;
        geom_ops::populate_surface_attrs(out, bake);
        auto trim = [](std::vector<Mesh> &meshes) {
            for (auto &m : meshes) {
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
        };
        trim(out.meshes);
        for (auto &p : out.prototypes) trim(p.meshes);
        for (auto &g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }
};

// Third-generation arch shelter. The taxiway approaches from +Y, exhaust leaves toward -Y.
struct Shelter : Studio {
    float size = clampf(params.get_float("scale", 1), .7f, 1.5f);
    float ajar = clampf(params.get_float("door_open", .5f), 0, 1);
    int number = int(clampf(params.get_float("shelter_number", 14), 1, 99));
    static constexpr float front = 14, rear = -14, bulkhead = 11.7f, half = 9.3f, crown = 9, shell = .75f;
    static constexpr float opening = 6.1f, lintel = 5.45f, toe = 14.4f, leaf = 6.35f, pocket = 6.25f;

    Vec4 cast{.235f, .222f, .188f, .275f};
    M crete = paint("shelter_cast_concrete", B::CastConcrete, {.235f, .222f, .188f}, .275f, .95f, D::LimeMortar, .16f, 17);
    M paving = paint("airfield_pcc_pavement", B::CastConcrete, {.27f, .255f, .218f}, .31f, .84f, D::LimeMortar, .12f, 26);
    M turfbed = paint("berm_sod/ground", B::SierraSoil, {.06f, .08f, .03f}, .38f, .95f, D::FoliageNeedle, .1f, 21);
    M crust = paint("weathered_arch_concrete", B::CastConcrete, {.235f, .222f, .188f}, .275f, .95f, D::LimeMortar, .5f, 13);
    M olive = coated("blast_door_olive", {.07f, .078f, .047f}, .16f, .58f);
    M frame = coated("door_frame_grey", {.12f, .125f, .118f}, .16f, .55f);
    M liner = paint("corrugated_steel_liner", B::DarkPaintedWood, {.19f, .195f, .19f}, .22f, .52f, D::CorrugatedMetal, .02f, 14);
    M zinc = coated("dulled_zinc", {.27f, .28f, .285f}, .28f, .5f, .35f);
    M black = coated("stencil_black", {.022f, .022f, .021f}, .035f, .7f);
    M yellow = paint("airfield_yellow_paint", B::LimeMortar, {.52f, .30f, .025f}, .56f, .72f, D::LimeMortar, .05f, 60);
    M white = paint("traffic_white_paint", B::LimeMortar, {.56f, .55f, .51f}, .58f, .74f, D::LimeMortar, .05f, 60);
    M lamp = coated("frosted_lamp_lens", {.6f, .6f, .57f}, .6f, .2f);
    M red = coated("extinguisher_red", {.34f, .024f, .016f}, .42f, .4f);
    M rubber = paint("chock_rubber", B::DarkInterior, {.024f, .023f, .022f}, .035f, .85f, D::LimeMortar, .1f, 60);

    PartId arch = label("Reinforced concrete arch", "structure.shell");
    PartId wall = label("Portal bulkhead", "structure.wall");
    PartId wing = label("Door pockets and wingwalls", "structure.wingwall");
    PartId berm = label("Earth cover", "terrain.berm");
    PartId door = label("Sliding blast doors", "structure.blast_door");
    PartId track = label("Door rails and portal steel", "structure.steel");
    PartId lining = label("Corrugated arch liner", "structure.interior");
    PartId slab = label("Shelter floor", "structure.floor");
    PartId baffle = label("Exhaust blast deflector", "structure.blast_deflector");
    PartId apron = label("Taxiway apron", "ground.concrete");
    PartId marks = label("Pavement markings", "ground.marking");
    PartId text = label("Stencilled numbers", "structure.marking");
    PartId fittings = label("Lights vents and conduit", "structure.fixture");
    PartId support = label("Ground support equipment", "object.equipment");
    PartId verge = label("Airfield verge", "ground.soil");
    PartId grass = label("Rough grass", "vegetation.grass");

    Shelter(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "hardened_aircraft_shelter", "structure.defense") {}

    // Flattened arch, springing vertically from a buried strip footing.
    static Vec3 rib(float u, float a, float b, float y) {
        constexpr float leg = .035f;
        if (u < leg) return {a, y, -.9f * (1 - u / leg)};
        if (u > 1 - leg) return {-a, y, -.9f * (1 - (1 - u) / leg)};
        float t = kPi * (u - leg) / (1 - 2 * leg), c = std::cos(t), s = std::max(std::sin(t), 0.f);
        return {a * std::copysign(std::pow(std::abs(c), .88f), c), y, b * std::pow(s, .88f)};
    }
    static float over(float x, float a = half, float b = crown) {
        float r = std::abs(x) / a;
        return r >= 1 ? 0 : b * std::pow(1 - std::pow(r, 1 / .44f), .44f);
    }

    float cover(float y) const { return smoothstep(-9.7f, -8.9f, y) * (1 - smoothstep(5.6f, 6.6f, y)); }
    // Fill placed against the arch, thinning to a sod cap across the crown.
    float earth(float x, float y) const {
        Vec3 p{x, y, 0};
        float ragged = .9f * fbm(phase + p * .5f, 4);
        float run = std::abs(x) + .25f * ragged;
        float t = saturate((toe - run) / (toe - 7.6f));
        float side = 4.75f * std::pow(t, 1.12f) * (.93f + .07f * std::sin(t * kPi)) - .12f;
        side *= smoothstep(-15.7f, -10.4f, y + .6f * ragged);
        side += .16f * fbm(phase + p * .8f, 4) * t;
        float hidden = lerpf(-.5f, .2f, cover(y + ragged * smoothstep(9, 3, std::abs(x)) * .8f));
        float cap = (y < rear + .25f ? -1 : over(x)) + hidden + .07f * fbm(phase + p * 1.3f, 3);
        float k = .7f, h = saturate(.5f + .5f * (cap - side) / k);
        return lerpf(side, cap, h) + k * h * (1 - h) * .6f;
    }

    // Lifts were cast in transverse bays. Rain drains down the haunches and leaves algae below.
    Vec4 weathered(Vec3 p, Vec3 n) const {
        float joint = std::abs(std::remainder(p.y - .5f, 2.4f));
        float girth = std::atan2(p.z, p.x);
        float trail = smoothstep(.0f, .42f, fbm(phase + Vec3{girth * 1.1f, p.y * 3.3f, 0}, 4)) * smoothstep(1, .35f, n.z);
        float bay = value_noise({std::floor((p.y - .5f) / 2.4f), 3, 7}) - .5f;
        Vec4 c = tone(concrete(p, n, cast, .8f), 1 + .16f * bay);
        c = mix(c, {.07f, .07f, .052f, .15f}, wear * .72f * trail);
        float moss = saturate(1.4f * fbm(phase + p * 1.7f, 4)) * smoothstep(.55f, .95f, n.z) + .6f * std::exp(-2.5f * std::abs(p.z - earth(p.x, p.y)));
        c = mix(c, {.058f, .073f, .03f, .28f}, saturate(wear * moss * .8f));
        return mix(c, {.055f, .052f, .044f, .08f}, .65f * gauss(joint, .035f));
    }

    void barrel() {
        float ai = half - shell, bi = crown - shell;
        auto rainy = [&](Vec3 p, Vec3 n, SurfaceAttrs &) { return weathered(p, n); };
        keep("Arch extrados", patch(150, 206, crust, arch, [&](float u, float v) {
            float y = lerpf(rear + .04f, front - .04f, v), joint = gauss(std::remainder(y - .5f, 2.4f), .03f);
            return rib(u, half - .025f * joint, crown - .025f * joint, y);
        }, rainy, true));
        // Collar faces with a chamfered outer arris.
        for (float s : {1.f, -1.f}) {
            float y = s > 0 ? front : rear;
            keep("Arch collar", patch(170, 8, crete, arch, [&](float u, float v) {
                float t = v > .9f ? 1 : v / .88f, k = lerpf(shell, 0, std::min(t, 1.f));
                return rib(u, half - k - (v > .9f ? 0 : .04f * t), crown - k - (v > .9f ? 0 : .04f * t), y - (v > .9f ? s * .04f : 0));
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                Vec4 c = concrete(p, n, tone(cast, 1.05f));
                float drip = smoothstep(.05f, .5f, fbm(phase + p * Vec3{4, 4, .3f}, 3));
                return mix(c, {.07f, .066f, .05f, .12f}, .5f * wear * drip);
            }, s < 0));
        }
        keep("Portal soffit", patch(120, 10, crete, arch, [&](float u, float v) {
            return rib(u, ai, bi, lerpf(bulkhead, front, v));
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) { return concrete(p, n, tone(cast, .9f), .5f); }));
        // Deep circumferential corrugation, 0.38 m pitch, bolted in 2.3 m rings.
        keep("Steel liner", patch(76, 430, liner, lining, [&](float u, float v) {
            float y = lerpf(rear + .7f, bulkhead - .3f, v), wave = .07f * std::cos(y * kTwoPi / .38f);
            return rib(u, ai - .05f + wave, bi - .05f + wave, y);
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float sheet = value_noise({std::floor(p.y / 2.28f), std::floor(std::atan2(p.z, p.x) * 3.2f), 5});
            float rust = smoothstep(.12f, .5f, fbm(phase + p * Vec3{1.4f, 5, .7f}, 4) + .3f * std::exp(-p.z));
            Vec4 c = tone({.56f, .56f, .52f, .56f}, .8f + .35f * sheet);
            c = mix(c, {.13f, .062f, .03f, .2f}, .5f * wear * rust);
            return mix(c, {.03f, .029f, .028f, .04f}, .8f * smoothstep(-3, -13, p.y));
        }));
        keep("Shelter floor", patch(60, 100, paving, slab, [&](float u, float v) {
            return Vec3{lerpf(-ai, ai, u), lerpf(rear + .6f, front - .1f, v), .02f};
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            Vec4 c = tone(concrete(p, n, {.2f, .19f, .165f, .235f}, 0), .92f);
            float oil = smoothstep(.2f, .45f, fbm(phase + p * .9f, 4)) * gauss(p.x, 3);
            return mix(c, {.035f, .032f, .028f, .05f}, .6f * oil);
        }));
    }

    void bulkheads() {
        float ai = half - shell + .03f, bi = crown - shell + .03f;
        auto face = [&](float y, float w, float h, bool forward) {
            return patch(200, 22, crete, wall, [&](float u, float v) {
                Vec3 outer = rib(u, ai, bi, y), c{0, y, 1.2f}, d = outer - c;
                float up = d.z > 0 ? (h - c.z) / std::max(d.z, 1e-4f) : 2.2f / std::max(-d.z, 1e-4f);
                float k = std::min(w / std::max(std::abs(d.x), 1e-4f), up);
                return lerp(c + d * std::min(k, 1.f), outer, v);
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                Vec4 c = concrete(p, n, tone(cast, .95f), .9f);
                float lift = gauss(std::remainder(p.z - .2f, 1.22f), .016f) + gauss(std::remainder(p.x, 2.44f), .016f);
                float tie = gauss(std::hypot(std::remainder(p.x - .61f, 1.22f), std::remainder(p.z - .8f, 1.22f)), .035f);
                c = mix(c, {.09f, .083f, .068f, .12f}, saturate(.45f * lift + .8f * tie));
                float soot = forward ? 0 : gauss(p.x, 4.2f) * smoothstep(1, 4.5f, p.z) * smoothstep(9, 4, p.z);
                return mix(c, {.032f, .03f, .028f, .04f}, .7f * soot);
            }, !forward);
        };
        keep("Portal bulkhead", face(bulkhead, opening, lintel, true));
        keep("Rear bulkhead", face(rear + .3f, 2.6f, 3.5f, false));
        // Cast returns give each opening its real wall depth.
        auto f = group("Opening reveals", wall);
        for (float s : {-1.f, 1.f}) {
            f.box({s * (opening + .06f), bulkhead - .45f, 2.3f}, {.14f, .92f, 6.4f}, frame, .01f);
            f.box({s * 2.66f, rear + .72f, 1.3f}, {.14f, .9f, 4.5f}, frame, .01f);
        }
        f.box({0, bulkhead - .45f, lintel + .06f}, {2 * opening + .26f, .92f, .14f}, frame, .01f);
        f.box({0, rear + .72f, 3.55f}, {5.4f, .9f, .14f}, frame, .01f);
        // Heavy louvre bank across the exhaust port.
        for (int i = 0; i < 9; i++)
            f.as(track).local(at(0, rear + .75f, .25f + .4f * i) * Mat4::rotation_x(.7f)).box({}, {5.2f, .46f, .035f}, frame, .006f, -.4f);
        for (float x : {-1.3f, 0.f, 1.3f}) f.as(track).box({x, rear + .75f, 1.75f}, {.12f, .3f, 3.5f}, frame, .01f, -.2f);
    }

    // The leaves run outboard into reinforced pockets that also retain the fill.
    void wingwalls() {
        constexpr float y0 = 11.45f, y1 = 13.35f, tip = 12.9f;
        auto stain = [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            Vec4 c = concrete(p, n, cast, 1);
            float lift = gauss(std::remainder(p.z - .2f, 1.22f), .018f), pour = gauss(std::remainder(std::abs(p.x) - 1.1f, 2.44f), .018f);
            float down = smoothstep(.0f, .4f, fbm(phase + p * Vec3{4.5f, 4.5f, .2f}, 4)) * std::exp(-.35f * std::max(0.f, pocket - p.z)) * (1 - std::abs(n.z));
            c = mix(c, {.066f, .063f, .05f, .12f}, .75f * wear * down);
            return mix(c, {.1f, .094f, .078f, .13f}, .45f * saturate(lift + pour));
        };
        for (float s : {-1.f, 1.f}) {
            auto inner = [&](float z) { return z >= crown ? 0 : half * std::pow(1 - std::pow(std::max(z, 0.f) / crown, 1 / .44f), .44f) - .25f; };
            for (float y : {y0, y1})
                keep("Door pocket face", patch(56, 60, crete, wing, [&](float u, float v) {
                    float z = lerpf(-.9f, pocket, v);
                    return Vec3{s * lerpf(inner(z), tip, u), y, z};
                }, stain, (s > 0) == (y > y0)));
            keep("Door pocket top", patch(40, 14, crete, wing, [&](float u, float v) {
                return Vec3{s * lerpf(inner(pocket) - .2f, tip + .06f, u), lerpf(y0 - .06f, y1 + .06f, v), pocket + .16f - .05f * u};
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) { return tone(stain(p, n, a), 1.1f); }, s < 0));
            for (int k = 0; k < 2; k++) // Coping drip edge, front and back
                keep("Pocket coping", patch(56, 2, crete, wing, [&](float u, float v) {
                    float x = lerpf(inner(pocket) - .2f, tip + .06f, u);
                    return Vec3{s * x, k ? y1 + .06f : y0 - .06f, lerpf(pocket - .06f, pocket + .16f - .05f * u, v)};
                }, stain, (s > 0) == bool(k)));
            keep("Pocket end", patch(16, 60, crete, wing, [&](float u, float v) {
                return Vec3{s * tip, lerpf(y0, y1, u), lerpf(-.9f, pocket + .1f, v)};
            }, stain, s < 0));
            // Splayed return, top edge falling with the slope behind it.
            Vec3 a{s * (tip - .1f), y1 - .45f, 0}, d{s * 3.9f, 2.5f, 0}, n = normalize(cross(d, Z)) * s;
            auto top = [](float u) { return lerpf(4.9f, 1.15f, u); };
            for (float k : {0.f, 1.f})
                keep("Splayed wingwall", patch(40, 36, crete, wing, [&](float u, float v) {
                    return a + d * u - n * (.42f * k) + Z * lerpf(-.9f, top(u), v);
                }, stain, (s > 0) != (k > 0)));
            keep("Wingwall coping", patch(40, 3, crete, wing, [&](float u, float v) {
                return a + d * u + n * (.05f - .52f * v) + Z * (top(u) + .01f);
            }, stain, s > 0));
            keep("Wingwall end", patch(4, 14, crete, wing, [&](float u, float v) {
                return a + d - n * (.42f * u) + Z * lerpf(-.9f, top(1), v);
            }, stain, s < 0));
        }
    }

    void doors() {
        float shift = .22f + ajar * 5.4f;
        for (float s : {-1.f, 1.f}) {
            float cx = s * (shift + leaf / 2), cy = 12.32f, cz = .13f + 2.92f;
            Mat4 xf = at(cx, cy, cz);
            Mesh skin = block({leaf, .62f, 5.84f}, .03f, .11f, olive, door, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
                Vec3 w = p + Vec3{cx, cy, 0};
                float edge = leaf / 2 + s * p.x; // From the meeting edge
                float chalk = fbm(phase + w * .9f, 4), run = smoothstep(.02f, .45f, fbm(phase + w * Vec3{5, 5, .28f}, 4));
                Vec4 c = tone({.074f, .083f, .05f, .165f}, 1 + .35f * chalk);
                c = mix(c, {.125f, .13f, .1f, .2f}, .45f * wear * saturate(.5f + chalk));
                float low = std::exp(-1.7f * (p.z + 2.92f));
                c = mix(c, {.145f, .062f, .028f, .2f}, wear * saturate(.55f * run * (.25f + low) + .5f * low * saturate(.4f + chalk)));
                if (std::abs(n.z) < .6f && edge < .42f) {
                    bool hazard = std::remainder(p.z + (n.y != 0 ? s * p.x : 0), .56f) > 0;
                    c = tone(hazard ? Vec4{.42f, .25f, .026f, .47f} : Vec4{.026f, .026f, .025f, .04f}, .9f + .35f * chalk);
                }
                a.wear = .2f * wear * low;
                return c;
            });
            keep("Blast door leaf", [&] {
                Mesh m;
                geom_ops::append_mesh(m, skin, xf);
                return m;
            }());
            auto f = group("Door stiffeners", door, xf);
            for (float z : {-2.72f, -1.36f, 0.f, 1.36f, 2.72f}) {
                f.box({0, .4f, z}, {leaf - .95f, .2f, .035f}, olive, .004f);
                f.box({0, .5f, z}, {leaf - .95f, .03f, .2f}, olive, .004f, .15f);
            }
            for (int i = 0; i < 6; i++) {
                float x = s * (-leaf / 2 + .55f + i * 1.09f);
                f.box({x, .36f, 0}, {.03f, .12f, 5.44f}, olive, .004f);
                f.box({x, .425f, 0}, {.17f, .025f, 5.44f}, olive, .004f, .1f);
            }
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 5; j++)
                    for (float e : {-.055f, .055f}) {
                        float x = s * (-leaf / 2 + .55f + i * 1.09f) + e, z = -2.72f + 1.36f * j + .13f * (j < 4 ? 1 : -1);
                        f.rod({x, .43f, z}, {x, .455f, z}, .021f, zinc, 6, -.3f);
                    }
            // Drawbar, latch dogs and bogies.
            f.box({s * -(leaf / 2 - .7f), .55f, -1.75f}, {.34f, .16f, .3f}, black, .02f);
            f.rod({s * -(leaf / 2 - .7f), .6f, -1.75f}, {s * -(leaf / 2 - .7f), .8f, -1.75f}, .045f, zinc, 14);
            for (float x : {-2.3f, 0.f, 2.3f}) {
                f.as(track).box({x, .1f, -2.95f}, {.85f, .5f, .22f}, black, .02f);
                for (float e : {-.25f, .25f}) f.as(track).rod({x + e, -.02f, -2.93f}, {x + e, .22f, -2.93f}, .14f, zinc, 20, -.5f);
            }
            f.box({s * .02f, .455f, .68f}, {2.35f, .03f, 1.62f}, black, .008f, .3f);
            Mesh digits = lettering(std::to_string(number), 1.2f, .22f, white, text, {.5f, .49f, .45f, .52f},
                                    [&](Vec3 p) { return saturate(.45f + wear * 1.1f * fbm(phase + p * 6 + Vec3(s), 4)); });
            Frame{out.meshes.emplace_back(), text}.add(digits, xf * at(s * .02f, .474f, .68f) * Mat4::from_basis(-X, Z, Y, {}));
        }
        auto f = group("Rails and guide beam", track);
        for (float y : {12.2f, 12.46f}) {
            f.box({0, y, .035f}, {25.2f, .07f, .1f}, zinc, .008f, -.5f);
            f.box({0, y, .02f}, {25.2f, .2f, .035f}, frame, .004f, -.4f);
        }
        f.box({0, 12.32f, 6.15f}, {14.2f, .9f, .16f}, frame, .015f);
        for (float y : {11.95f, 12.73f}) f.box({0, y, 6.01f}, {14.2f, .1f, .34f}, frame, .01f);
        for (int i = -4; i <= 4; i++) f.bar({i * 1.55f, 12.3f, 6.2f}, {i * 1.5f, 11.72f, 6.75f}, .12f, .14f, frame, .01f);
    }

    void exhaust() {
        // Radiused ramp turns the jet upward between two cheek walls.
        auto scorch = [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            Vec4 c = concrete(p, n, cast, 1);
            float plume = gauss(p.x, 2.3f) * smoothstep(-14, -17.5f, p.y) * (.75f + .7f * fbm(phase + p * 1.9f, 4));
            return mix(c, {.03f, .028f, .026f, .04f}, saturate(.85f * plume));
        };
        keep("Deflector ramp", patch(48, 48, crete, baffle, [&](float u, float v) {
            float t = v * 1.12f;
            return Vec3{lerpf(-3.15f, 3.15f, u), -15.2f - 4.6f * std::sin(std::min(t, 1.12f)), .03f + 4.6f * (1 - std::cos(t)) * 1.3f};
        }, scorch, true));
        float topz = .03f + 4.6f * (1 - std::cos(1.12f)) * 1.3f, backy = -15.2f - 4.6f * std::sin(1.12f);
        keep("Deflector back", patch(48, 28, crete, baffle, [&](float u, float v) {
            return Vec3{lerpf(-3.7f, 3.7f, u), backy - .5f - .9f * (1 - v), lerpf(-.8f, topz + .06f, v)};
        }, scorch));
        keep("Deflector crest", patch(48, 3, crete, baffle, [&](float u, float v) {
            return Vec3{lerpf(-3.7f, 3.7f, u), lerpf(backy - .5f, backy + .03f, v), topz + .06f};
        }, scorch));
        keep("Exhaust slab", patch(30, 12, paving, baffle, [&](float u, float v) {
            return Vec3{lerpf(-3.15f, 3.15f, u), lerpf(-15.3f, rear + .8f, v), .025f};
        }, scorch));
        for (float s : {-1.f, 1.f}) {
            auto top = [&](float y) { return lerpf(3.9f, topz + .06f, smoothstep(-14.5f, backy, y)); };
            for (float k : {0.f, 1.f})
                keep("Cheek wall", patch(42, 30, crete, baffle, [&](float u, float v) {
                    float y = lerpf(backy - .5f, rear + .35f, u);
                    return Vec3{s * (3.15f + .55f * k), y, lerpf(-.8f, top(y), v)};
                }, scorch, (s > 0) != (k > 0)));
            keep("Cheek coping", patch(42, 3, crete, baffle, [&](float u, float v) {
                float y = lerpf(backy - .5f, rear + .35f, u);
                return Vec3{s * (3.15f + .55f * v), y, top(y)};
            }, scorch, s > 0));
        }
        auto f = group("Deflector handrail and ladder", fittings);
        for (int i = 0; i <= 4; i++) f.rod({-3.4f + 1.7f * i, backy - .3f, topz}, {-3.4f + 1.7f * i, backy - .3f, topz + 1.05f}, .022f, yellow, 8);
        for (float z : {.55f, 1.05f}) f.rod({-3.4f, backy - .3f, topz + z}, {3.4f, backy - .3f, topz + z}, .02f, yellow, 8);
        for (float x : {-.23f, .23f}) f.rod({4.1f + x, rear - .2f, .05f}, {4.1f + x, rear - .2f, 7.4f}, .022f, zinc, 8);
        for (int i = 0; i < 24; i++) f.rod({3.87f, rear - .2f, .35f + .3f * i}, {4.33f, rear - .2f, .35f + .3f * i}, .013f, zinc, 6);
        for (float z : {.6f, 2.8f, 5.f, 6.9f})
            for (float x : {-.23f, .23f}) f.rod({4.1f + x, rear - .2f, z}, {4.1f + x, rear + .1f, z}, .014f, zinc, 6);
    }

    void earthworks() {
        Vec4 soil{.125f, .088f, .053f, .19f};
        keep("Earth cover and sod", patch(196, 150, turfbed, berm, [&](float u, float v) {
            float x = lerpf(-15.2f, 15.2f, u), y = lerpf(-16.5f, 11.5f, v);
            return Vec3{x, y, earth(x, y)};
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            float steep = smoothstep(.9f, .6f, n.z), slip = smoothstep(.15f, .5f, fbm(phase + p * .55f, 4));
            Vec4 c = mix(sod(p), soil, saturate(.75f * slip * steep + .3f * slip * env.wind_damage));
            float exposed = p.z - over(p.x);
            float hem = std::abs(p.x) < 8.4f ? 1 - smoothstep(.02f, .2f, exposed) : 0;
            c = mix(c, tone(soil, .8f), .7f * hem);
            // Haze the toe toward the flatter, dewier verge it runs into.
            return mix(c, tone(c, 1.35f) + Vec4{.012f, .014f, .014f, 0}, smoothstep(1.1f, .0f, p.z));
        }));
        const Vec4 far = builtin(B::MossLichen);
        auto fade = [&](Vec3 p) {
            float r = std::hypot(p.x / 31, (p.y - 3) / 36);
            return 1 - smoothstep(.62f, .98f, r + .22f * fbm(phase + p * .11f, 4));
        };
        keep("Airfield verge", patch(160, 170, mat_id(B::MossLichen), verge, [&](float u, float v) {
            float x = lerpf(-31, 31, u), y = lerpf(-33, 39, v);
            float in = std::min({31 - std::abs(x), y + 33, 39 - y});
            bool covered = (std::abs(x) < 12 && y > -13 && y < 11) || (std::abs(x) < 8 && y > 10 && y < 35) || (std::abs(x) < 3 && y < -13 && y > -19.8f);
            return Vec3{x, y, covered ? -.6f : -.05f + (.055f + .05f * fbm(phase + Vec3{x, y, 0} * .7f, 4)) * smoothstep(0, 6, in)};
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float pave = paved(p);
            float worn = smoothstep(1.5f, .1f, pave + .9f * fbm(phase + p * .8f, 4));
            Vec4 c = mix(tone(sod(p), .72f), tone({.15f, .12f, .083f, .21f}, 1 + .4f * fbm(phase + p * 2.4f, 3)), .85f * worn);
            return mix(far, tone(c, 1.15f), fade(p));
        }));
        turf(grass, {-30, -32}, {30, 38}, 14, .16f, [&](Vec3 &p, float &s) {
            bool mound = std::abs(p.x) < 14.6f && p.y > -15.8f && p.y < 11.35f;
            if (mound) {
                p.z = earth(p.x, p.y) - .01f;
                if (p.z < over(p.x) + .06f && std::abs(p.x) < half) return 0.f;
                s *= 1.35f;
                return saturate(.85f + 1.2f * fbm(phase + p * .5f, 3));
            }
            if (std::abs(p.x) < 4.1f && p.y < -13 && p.y > -20.6f) return 0.f;
            if (p.y > 11 && p.y < 16.4f && std::abs(p.x) < 17) return 0.f;
            float d = paved(p);
            if (d < .12f) return 0.f;
            p.z = .03f;
            return saturate(.62f + 1.1f * fbm(phase + p * .4f, 3)) * fade(p) * smoothstep(0, 1.8f, d);
        });
        stones(verge, mat_id(B::SierraGranite), {-15, 11}, {15, 36}, 900, .055f, [&](Vec3 &p, float &) {
            float d = paved(p);
            p.z = .025f;
            return d > .02f && d < 1.3f ? .8f * (1 - d / 1.4f) : 0.f;
        });
    }

    // Distance outside the concrete taxiway, negative on the pavement.
    static float reach(float y) { return lerpf(8.6f, 6.4f, smoothstep(17, 25, y)); }
    static float paved(Vec3 p) {
        float side = std::abs(p.x) - reach(p.y), along = std::max(13.2f - p.y, p.y - 36);
        return std::max(side, along);
    }

    void taxiway() {
        keep("Taxiway slabs", patch(170, 205, paving, apron, [&](float u, float v) {
            float y = lerpf(13.35f, 36, v);
            Vec3 p{(2 * u - 1) * reach(y), y, .03f};
            float edge = std::min(reach(y) - std::abs(p.x), 36 - y);
            p.z -= .2f * (1 - smoothstep(0, .06f, edge));
            return p;
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            constexpr float bay = 4.3f;
            float jx = std::remainder(p.x - bay / 2, bay), jy = std::remainder(p.y - 14, bay);
            float panel = value_noise({std::floor((p.x - bay / 2) / bay), std::floor((p.y - 14) / bay), 2}) - .5f;
            Vec4 c = tone(concrete(p, n, {.262f, .247f, .21f, .3f}, 0), 1 + .28f * panel);
            float seal = std::max(gauss(jx, .055f), gauss(jy, .055f));
            c = mix(c, {.034f, .033f, .031f, .045f}, .85f * seal);
            float drift = .25f * std::sin(p.y * .21f);
            float wheel = gauss(std::abs(p.x - drift) - 1.65f, .24f) + .7f * gauss(p.x - drift, .17f);
            float rubber_film = wheel * (.5f + .7f * fbm(phase + p * Vec3{2.2f, .3f, 1}, 4));
            float oil = smoothstep(.27f, .46f, fbm(phase + p * .75f, 4)) * gauss(p.x, 3.4f);
            c = mix(c, {.045f, .042f, .038f, .06f}, saturate(.5f * rubber_film + .6f * oil));
            float silt = smoothstep(1.4f, .1f, reach(p.y) - std::abs(p.x) + .8f * fbm(phase + p, 3));
            c = mix(c, {.165f, .135f, .095f, .22f}, .5f * wear * silt);
            a.moisture = env.moisture * .4f * saturate(oil + seal);
            return c;
        }));
        auto worn = [&](Vec3 p) { return saturate(.42f + wear * 1.15f * fbm(phase + p * 2.7f, 4) + .1f * gradient_noise(p * 21)); };
        auto line = [&](float x0, float y0, float x1, float y1, M id, Vec4 c, float z) {
            keep("Taxi marking", patch(std::max(2, int((x1 - x0) / .06f)), std::max(2, int((y1 - y0) / .06f)), id, marks,
                [&](float u, float v) { return Vec3{lerpf(x0, x1, u), lerpf(y0, y1, v), z}; },
                [&](Vec3 p, Vec3, SurfaceAttrs &) {
                    return mix(c, {.13f, .12f, .098f, .15f}, saturate(1.35f * (worn(p) - .36f)));
                }));
        };
        line(-.24f, 13.6f, .24f, 35.8f, black, {.034f, .033f, .031f, .045f}, .035f);
        line(-.115f, 13.6f, .115f, 35.8f, yellow, {.5f, .29f, .024f, .55f}, .04f);
        line(-5.6f, 16.5f, -.9f, 16.72f, yellow, {.5f, .29f, .024f, .55f}, .036f);
        line(.9f, 16.5f, 5.6f, 16.72f, yellow, {.5f, .29f, .024f, .55f}, .036f);
        line(-.06f, rear + 2, .06f, 13.6f, yellow, {.36f, .21f, .02f, .42f}, .026f);
        // Number block is read by a pilot taxiing in, so its top points at the shelter.
        Mesh panel = lettering(std::to_string(number), 2.3f, .36f, yellow, marks, {.5f, .29f, .024f, .55f}, worn);
        Frame{out.meshes.emplace_back(), marks}.add(panel, at(4.1f, 21.5f, .037f) * Mat4::rotation_z(kPi));
        // Random restraint cracks, sealed on older slabs.
        CurveSet cracks;
        cracks.name = "Sealed slab cracks";
        cracks.material = black;
        cracks.part = apron;
        for (int i = 0; i < int(4 + 12 * wear); i++) {
            Rng r(seed.child("crack", i));
            float x = r.range(-6, 6), y = r.range(17, 34), heading = r.range(0, kTwoPi), course = heading;
            int steps = r.range_int(12, 32);
            std::vector<Vec3> pts;
            std::vector<float> w;
            for (int k = 0; k < steps; k++) {
                pts.push_back({x, y, .032f});
                w.push_back(.012f * (1 - float(k) / steps) + .002f);
                heading = .8f * heading + .2f * course + r.range(-.4f, .4f);
                x = clampf(x + .12f * std::cos(heading), -6.2f, 6.2f);
                y = clampf(y + .12f * std::sin(heading), 14, 35.5f);
            }
            cracks.add_strand(pts, w);
        }
        out.curves.push_back(std::move(cracks));
    }

    void equipment() {
        auto f = group("Portal fittings", fittings);
        for (float s : {-1.f, 1.f}) {
            // Floodlights on the collar wash the door line.
            for (float x : {2.2f, 5.6f}) {
                float z = over(x, half - shell, crown - shell) + .32f;
                f.box({s * x, front + .06f, z}, {.2f, .12f, .2f}, zinc, .01f);
                auto h = f.local(at(s * x, front + .28f, z + .04f) * Mat4::rotation_x(-.7f));
                h.box({}, {.46f, .34f, .13f}, frame, .02f);
                h.box({0, 0, -.068f}, {.4f, .28f, .012f}, lamp, .004f);
            }
            f.box({s * 9.6f, 13.45f, 1.45f}, {.55f, .2f, .75f}, zinc, .015f);
            f.box({s * 9.6f, 13.56f, 1.45f}, {.47f, .02f, .67f}, frame, .008f);
            f.rod({s * 9.6f, 13.42f, 1.8f}, {s * 9.6f, 13.42f, 5.9f}, .03f, zinc, 10);
            f.rod({s * 9.45f, 13.42f, 0}, {s * 9.45f, 13.42f, 1.1f}, .03f, zinc, 10);
            // Guard posts keep tugs off the pocket noses.
            for (float x : {8.75f, 10.3f}) {
                f.rod({s * x, 14.5f, -.5f}, {s * x, 14.5f, 1.05f}, .085f, yellow, 20);
                f.rod({s * x, 14.5f, 1.05f}, {s * x, 14.5f, 1.09f}, .07f, yellow, 20);
                for (float z : {.42f, .82f}) f.rod({s * x, 14.5f, z}, {s * x, 14.5f, z + .15f}, .087f, black, 20);
            }
        }
        // Hooded blast valves project through the sod along the crown.
        for (float y : {-7.f, -2.2f, 2.6f}) {
            float z = over(0) - .1f;
            f.add(geom_ops::make_cylinder(.72f, .62f, .62f, 40, 1, crete, fittings), at(0, y, z));
            f.rod({0, y, z + .6f}, {0, y, z + 1.02f}, .33f, zinc, 28, -.2f);
            f.add(geom_ops::make_cylinder(.62f, .5f, .13f, 36, 1, frame, fittings), at(0, y, z + 1));
            f.add(geom_ops::make_cylinder(.5f, .06f, .13f, 36, 1, frame, fittings), at(0, y, z + 1.13f));
        }
        // Air terminals and their down conductors.
        CurveSet cable;
        cable.name = "Lightning conductor";
        cable.type = CurveSet::CurveType::RoundBSpline;
        cable.material = zinc;
        cable.part = fittings;
        for (float y : {front - .7f, rear + .8f}) {
            f.rod({0, y, crown - .02f}, {0, y, crown + 1.15f}, .014f, zinc, 8);
            f.box({0, y, crown + .03f}, {.16f, .16f, .06f}, zinc, .01f);
            std::vector<Vec3> path;
            for (int i = 0; i <= 40; i++) path.push_back(rib(lerpf(.5f, .13f, i / 40.f), half + .02f, crown + .02f, y));
            cable.add_strand(path, std::vector<float>(path.size(), .011f));
        }
        out.curves.push_back(std::move(cable));

        auto g = group("Interior services", support);
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 6; i++) {
                float z = over(3.4f, half - shell, crown - shell) - .35f;
                g.box({s * 3.4f, -10.5f + 4 * i, z}, {.22f, 1.5f, .1f}, zinc, .01f);
                g.box({s * 3.4f, -10.5f + 4 * i, z - .056f}, {.17f, 1.42f, .02f}, lamp, .004f);
            }
        // Ground power cart, chocks, extinguisher and tool chest just inside the threshold.
        auto cart = g.local(at(-4.3f, 7.3f, .02f) * Mat4::rotation_z(.16f));
        cart.box({0, 0, .72f}, {1.25f, 2.1f, .95f}, olive, .04f, .5f);
        cart.box({0, 1.06f, .8f}, {.95f, .02f, .5f}, black, .005f);
        cart.box({.2f, .3f, 1.24f}, {.4f, .5f, .1f}, black, .02f);
        for (float x : {-.58f, .58f})
            for (float y : {-.7f, .7f}) cart.rod({x - .08f, y, .25f}, {x + .08f, y, .25f}, .25f, rubber, 24);
        cart.bar({0, 1.05f, .3f}, {0, 2.1f, .12f}, .06f, .06f, yellow, .01f);
        auto chest = g.local(at(4.9f, 6.2f, .02f));
        for (int i = 0; i < 6; i++) chest.box({0, 0, .2f + .17f * i}, {.62f, 1.3f, .155f}, red, .012f, .1f * (i % 2));
        for (float y : {5.f, 8.6f}) {
            g.rod({4.4f, y - .9f, .42f}, {4.4f, y - .9f, 1.32f}, .15f, red, 24);
            g.rod({4.4f, y - .9f, 1.32f}, {4.4f, y - .9f, 1.44f}, .05f, black, 14);
        }
        for (float s : {-1.f, 1.f}) g.local(at(s * 1.65f, 4, .1f) * Mat4::rotation_z(.1f * s)).box({}, {.55f, .16f, .16f}, yellow, .03f);
    }

    void build() {
        grade({-32, -34}, {32, 40}, -.035f, 14);
        barrel();
        bulkheads();
        wingwalls();
        doors();
        exhaust();
        equipment();
        // Frame the shelter itself. The verge and distant taxiway remain context.
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.max.y = 19;
        earthworks();
        taxiway();
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.slope_deg = .2f;
        h.relief_amplitude = .22f;
        h.patch_radius = 60;
        h.accent_radius = 0;
        h.grass_density = 0;
        h.scatter_grass = false;
        h.preferred_target_z = 3.6f;
        h.preferred_camera_dist = 40;
        out.estimated_mass_kg = 5.9e6 * size * size * size;
        finish(1.2f);
        if (size != 1) resize();
    }
    // Uniform nominal-size change for smaller fighter or larger attack-aircraft variants.
    void resize() {
        Mat4 k = Mat4::scale(size);
        for (auto &m : out.meshes) {
            for (auto &p : m.positions) p *= size;
            for (auto &a : m.attrs) a.height_above_ground *= size;
        }
        for (auto &c : out.curves)
            for (auto &v : c.vertices) v = v * size;
        for (auto &g : out.instances)
            for (auto &t : g.transforms) t = k * t;
        for (auto &c : out.cutouts) {
            c.center *= size;
            c.half_extents *= size;
            c.target_z *= size;
            c.blend_width *= size;
        }
        out.bounds.min *= size;
        out.bounds.max *= size;
        out.terrain_hint.patch_radius *= size;
        out.terrain_hint.preferred_camera_dist *= size;
        out.terrain_hint.preferred_target_z *= size;
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Shelter(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("hardened_aircraft_shelter", "structure.defense",
                    "Earth-bermed reinforced concrete arch aircraft shelter with sliding blast doors and exhaust deflector",
                    generate_asset)
