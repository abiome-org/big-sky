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

// Entry control point. Traffic arrives from +Y on two inbound lanes, the guardhouse stands at -X.
struct Checkpoint : Studio {
    float raised = clampf(params.get_float("barrier_open", 0), 0, 1);
    float wedge_up = clampf(params.get_float("wedge_raised", 1), 0, 1);
    static constexpr float x0 = -1.15f, x1 = 6.25f, mid = .5f * (x0 + x1);   // kerb to kerb
    static constexpr float deck = 4.75f, gx = -4.35f, gy = -.35f, gw = 3.5f, gd = 4.5f, gh = 3.05f, pad_top = .16f;
    static constexpr float north = 17, south = -13, stop_y = 5.1f, arm_y = 3.75f, wedge_y = -4.4f;

    M crete = paint("armoured_cast_concrete", B::CastConcrete, {.27f, .25f, .205f}, .31f, .92f, D::LimeMortar, .15f, 19);
    M kerb = paint("kerb_concrete", B::CastConcrete, {.28f, .265f, .23f}, .32f, .9f, D::LimeMortar, .14f, 28);
    M road_mat = mat_id(B::AsphaltWeathered);
    M white = paint("lane_white_paint", B::LimeMortar, {.52f, .51f, .47f}, .55f, .76f, D::LimeMortar, .07f, 60);
    M amber = paint("safety_yellow_paint", B::LimeMortar, {.5f, .285f, .022f}, .55f, .72f, D::LimeMortar, .06f, 60);
    M frame = coated("structural_steel_grey", {.17f, .178f, .175f}, .2f, .5f);
    M sheet = coated("canopy_roof_sheet", {.36f, .365f, .35f}, .38f, .48f);
    M fascia = coated("canopy_fascia_green", {.045f, .06f, .036f}, .14f, .46f);
    M soffit = coated("soffit_white", {.5f, .5f, .47f}, .52f, .6f);
    M armour = coated("armour_plate_tan", {.215f, .18f, .118f}, .29f, .56f);
    M zinc = coated("dulled_zinc", {.29f, .3f, .3f}, .31f, .48f, .35f);
    M black = coated("matt_black", {.022f, .022f, .021f}, .035f, .6f);
    M red = coated("signal_red", {.36f, .022f, .016f}, .44f, .4f);
    M gloss_white = coated("signal_white", {.56f, .56f, .53f}, .58f, .4f);
    M gloss_yellow = coated("hazard_yellow", {.54f, .32f, .022f}, .58f, .45f);
    M lens = coated("frosted_lamp_lens", {.62f, .62f, .59f}, .62f, .2f);
    M cool = coated("condenser_enamel", {.42f, .42f, .38f}, .45f, .5f);
    M cone_red = coated("cone_orange_pvc", {.5f, .085f, .014f}, .6f, .55f);
    M rubber = paint("cast_rubber", B::DarkInterior, {.026f, .025f, .024f}, .04f, .85f, D::LimeMortar, .1f, 50);
    M grit = mat_id(B::GravelRoad), dirt = mat_id(B::SierraSoil);
    M bullet = ballistic();

    PartId wall = label("Armoured guardhouse walls", "building.wall");
    PartId roof = label("Guardhouse roof", "building.roof");
    PartId window = label("Ballistic glazing", "building.window");
    PartId door = label("Armoured door", "building.door");
    PartId spare = label("Site services", "structure.fixture");
    PartId canopy = label("Inspection canopy", "structure.canopy");
    PartId column = label("Canopy columns", "structure.column");
    PartId gate = label("Drop-arm barrier", "structure.gate");
    PartId wedge = label("Pop-up wedge barrier", "structure.vehicle_barrier");
    PartId jersey = label("Jersey barriers", "barrier.concrete");
    PartId road = label("Entry road", "road.asphalt");
    PartId paint_part = label("Road markings", "road.marking");
    PartId island = label("Kerbs and guard island", "ground.concrete");
    PartId sign = label("Signs", "structure.sign");
    PartId plant = label("Air conditioning", "building.hvac");
    PartId bollards = label("Bollards and cones", "structure.bollard");
    PartId yard = label("Compacted shoulder", "ground.gravel");
    PartId stone = label("Shoulder stone", "terrain.gravel");
    PartId weeds = label("Verge weeds", "vegetation.grass");

    Checkpoint(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "military_checkpoint_gatehouse", "structure.security") {}

    // Thick laminate backs onto a dim room and reads as a dark green-black mirror.
    M ballistic() {
        auto m = out.custom_materials.get(mat_id(B::DarkInterior));
        m.name = "ballistic_laminate";
        m.reflectance = Spectrum12::from_rgb_and_nir({.012f, .017f, .016f}, .02f);
        m.roughness = .05f;
        m.roughness_variation = .02f;
        m.ior = 1.55f;
        m.coat_weight = .6f;
        m.coat_roughness = .03f;
        m.thermal_emissivity = .84f;
        m.density_kg_m3 = 2450;
        return out.custom_materials.register_material(m);
    }
    void words(std::string_view s, float h, float weight, M id, PartId part, Vec4 c, const Mat4 &xf, float scuff = .5f) {
        Mesh m;
        m.name = "Lettering";
        geom_ops::append_mesh(m, lettering(s, h, weight, id, part, c, [&](Vec3 p) {
            return saturate(.2f + scuff * wear * (.6f + 1.2f * fbm(phase + p * (1.1f / weight) * .4f, 3)));
        }), xf);
        out.meshes.push_back(std::move(m));
    }
    static Mat4 facing(Vec3 origin, Vec3 n) { return Mat4::from_basis(cross(Z, n), Z, n, origin); }

    struct Slit { float u, z, w, h; };
    // Wall panel in its own frame: u to the right, z up, y outward, with recessed openings.
    void armoured_wall(const Mat4 &xf, float w, const std::vector<Slit> &slits, uint64_t id) {
        constexpr float step = .05f;
        std::vector<float> us, zs;
        auto fill = [](std::vector<float> &v, float a, float b, float s, const std::vector<float> &cuts) {
            int n = int(std::ceil((b - a) / s));
            for (int i = 0; i <= n; i++) v.push_back(lerpf(a, b, float(i) / n));
            for (float c : cuts) v.push_back(c);
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end(), [](float p, float q) { return std::abs(p - q) < .004f; }), v.end());
        };
        std::vector<float> uc, zc;
        for (auto &s : slits) {
            uc.insert(uc.end(), {s.u - s.w / 2, s.u + s.w / 2});
            zc.insert(zc.end(), {s.z - s.h / 2, s.z + s.h / 2});
        }
        fill(us, -w / 2, w / 2, step, uc);
        fill(zs, -.55f, gh, step, zc);
        int nx = us.size() - 1, nz = zs.size() - 1;
        Mesh m = patch(nx, nz, crete, wall, [&](float u, float v) {
            float a = us[std::lround(u * nx)], z = zs[std::lround(v * nz)];
            float form = std::max(gauss(std::remainder(a, 1.2f), .012f), gauss(z - 1.24f, .012f));
            float edge = w / 2 - std::abs(a), y = -.006f * form - .018f * (1 - smoothstep(0, .03f, edge));
            return Vec3{a, y + .002f * fbm(phase + Vec3{a * 3, float(id), z * 3}, 3), z};
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            Vec3 q = xf.transform_point(p);
            Vec4 c = concrete(q, xf.transform_vector(n), {.262f, .24f, .194f, .3f}, .7f);
            float form = std::max(gauss(std::remainder(p.x, 1.2f), .012f), gauss(p.z - 1.24f, .012f));
            float tie = gauss(std::hypot(std::remainder(p.x - .3f, .6f), std::remainder(p.z - .62f, .8f)), .02f);
            c = tone(c, 1 - .35f * form - .5f * tie);
            for (auto &s : slits) { // Rust and dust wash from the sill corners
                float under = s.z - s.h / 2 - p.z;
                if (under > 0 && std::abs(p.x - s.u) < s.w / 2 + .12f)
                    c = mix(c, {.12f, .092f, .062f, .17f}, .5f * wear * std::exp(-1.6f * under) * smoothstep(.0f, .4f, fbm(phase + q * Vec3{9, 9, .4f}, 3) + .1f));
            }
            // Painted base band, scuffed by boots and splashback.
            float band = smoothstep(.02f, -.01f, p.z - .42f);
            return mix(c, tone({.05f, .056f, .034f, .12f}, 1 + .5f * fbm(phase + q * 5, 3)), .85f * band * (1 - .6f * wear * smoothstep(.2f, .5f, fbm(phase + q * 6, 3))));
        }, true);
        // Drop the cells behind each opening.
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 c = (m.positions[m.indices[i]] + m.positions[m.indices[i + 1]] + m.positions[m.indices[i + 2]]) / 3;
            bool open = false;
            for (auto &s : slits) open |= std::abs(c.x - s.u) < s.w / 2 && std::abs(c.z - s.z) < s.h / 2;
            if (!open) kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
        }
        m.indices = std::move(kept);
        Mesh placed;
        geom_ops::append_mesh(placed, m, xf);
        keep("Armoured wall", std::move(placed));
    }
    void glazing(const Frame &f, const Slit &s) {
        auto g = f.local(at(s.u, 0, s.z));
        constexpr float deep = .2f;
        for (float e : {-1.f, 1.f}) {
            g.box({e * (s.w / 2 - .02f), -deep / 2, 0}, {.05f, deep + .03f, s.h}, armour, .004f);
            g.box({0, -deep / 2, e * (s.h / 2 - .02f)}, {s.w, deep + .03f, .05f}, armour, .004f);
            // Bolted clamp frame stands proud of the concrete.
            g.box({e * (s.w / 2 + .035f), .012f, 0}, {.09f, .03f, s.h + .16f}, armour, .005f, .1f);
            g.box({0, .012f, e * (s.h / 2 + .035f)}, {s.w - .02f, .03f, .09f}, armour, .005f, .1f);
        }
        g.as(window).box({0, -deep + .03f, 0}, {s.w - .05f, .05f, s.h - .05f}, bullet, .004f);
        int n = std::max(2, int(s.w / .19f));
        for (int i = 0; i <= n; i++)
            for (float e : {-1.f, 1.f}) {
                float u = lerpf(-s.w / 2 - .035f, s.w / 2 + .035f, float(i) / n), z = e * (s.h / 2 + .035f);
                g.rod({u, .02f, z}, {u, .036f, z}, .011f, zinc, 6, -.3f);
            }
        g.local(at(0, .06f, s.h / 2 + .1f) * Mat4::rotation_x(-.32f)).box({}, {s.w + .22f, .16f, .012f}, armour, .002f);
    }

    void guardhouse() {
        const Vec3 c{gx, gy, pad_top};
        // Each frame looks outward along local +Y, right-handed with Z up.
        auto axis = [&](Vec3 n, float reach) { return Mat4::from_basis(cross(n, Z), n, Z, c + n * reach); };
        std::vector<Slit> front{{-.78f, 1.72f, 1.05f, .36f}, {.78f, 1.72f, 1.05f, .36f}};
        std::vector<Slit> side{{-1.35f, 1.72f, 1.05f, .36f}, {.05f, 1.6f, 1.2f, .6f}, {1.45f, 1.72f, .85f, .36f}};
        std::vector<Slit> outer{{-1.1f, 1.72f, 1.05f, .36f}, {1.1f, 1.72f, 1.05f, .36f}}, rear{{.95f, 1.72f, .9f, .36f}};
        struct Side { Vec3 n; float reach, w; std::vector<Slit> *s; } sides[] = {
            {Y, gd / 2, gw, &front}, {X, gw / 2, gd, &side}, {-X, gw / 2, gd, &outer}, {-Y, gd / 2, gw, &rear}};
        uint64_t id = 0;
        for (auto &s : sides) {
            Mat4 xf = axis(s.n, s.reach);
            armoured_wall(xf, s.w, *s.s, id++);
            auto f = group("Ballistic windows", wall, xf);
            for (auto &w : *s.s) {
                glazing(f, w);
                // Firing port under each sight line.
                f.rod({w.u, -.01f, w.z - w.h / 2 - .24f}, {w.u, .03f, w.z - w.h / 2 - .24f}, .075f, armour, 24);
                f.rod({w.u, .028f, w.z - w.h / 2 - .24f}, {w.u, .042f, w.z - w.h / 2 - .24f}, .045f, black, 20);
            }
        }
        auto in = group("Guardhouse interior", wall, at(gx, gy, pad_top));
        in.box({0, 0, 1.4f}, {gw - .56f, gd - .56f, 2.8f}, mat_id(B::DarkInterior));
        // Transfer tray and intercom beside the service window.
        auto r = group("Service window fittings", wall, axis(X, gw / 2));
        r.box({.05f, .12f, 1.2f}, {.7f, .3f, .05f}, zinc, .01f);
        r.box({.82f, .03f, 1.38f}, {.13f, .06f, .22f}, zinc, .008f);
        for (int i = 0; i < 5; i++) r.box({.82f, .062f, 1.34f + .022f * i}, {.08f, .004f, .008f}, black);

        // Overhanging roof slab with a drip and gravel-dusted membrane.
        keep("Roof slab", [&] {
            Mesh m;
            Vec3 o = c + Z * (gh + .13f);
            geom_ops::append_mesh(m, block({gw + .56f, gd + .56f, .3f}, .02f, .08f, crete, roof, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                Vec4 k = concrete(p + o, n, {.255f, .238f, .198f, .3f}, 1);
                float pond = smoothstep(.12f, .4f, fbm(phase + (p + o) * .9f, 4)) * smoothstep(.8f, 1, n.z);
                k = mix(k, {.12f, .108f, .083f, .16f}, .6f * wear * pond);
                float drip = smoothstep(.05f, .4f, fbm(phase + (p + o) * Vec3{7, 7, .5f}, 3)) * (1 - std::abs(n.z));
                return mix(k, {.075f, .068f, .052f, .12f}, .55f * wear * drip);
            }), Mat4::translation(o));
            return m;
        }());
        auto t = group("Roof kit", spare, at(gx, gy, pad_top + gh + .28f));
        for (float s : {-1.f, 1.f}) {
            t.box({s * (gw / 2 + .2f), 0, .05f}, {.07f, gd + .44f, .1f}, armour, .01f);
            t.box({0, s * (gd / 2 + .2f), .05f}, {gw + .44f, .07f, .1f}, armour, .01f);
        }
        condenser(t.as(plant).local(at(-.55f, .75f, .02f)));
        t.rod({1.3f, -1.7f, 0}, {1.3f, -1.7f, 2.9f}, .02f, zinc, 12);
        for (float z : {1.9f, 2.4f, 2.8f}) t.rod({1.12f, -1.7f, z}, {1.48f, -1.7f, z}, .007f, zinc, 8);
        t.rod({-1.4f, -1.8f, 0}, {-1.4f, -1.8f, 2.3f}, .006f, black, 8);
        t.box({.6f, -1.2f, .12f}, {.45f, .32f, .24f}, zinc, .012f);
        for (Vec3 p : {Vec3{1.75f, 2.1f, .08f}, Vec3{-1.75f, 2.1f, .08f}, Vec3{-1.75f, -2.1f, .08f}}) camera(t, p);
        // Split unit on the outer wall with its line-set cover and drip stain.
        auto o = group("Wall condenser", plant, axis(Y, gd / 2));
        auto unit = o.local(at(-1.05f, .26f, .72f) * Mat4::scale({.82f, .8f, .8f}));
        condenser(unit);
        for (float u : {-1.38f, -.72f}) o.bar({u, 0, .68f}, {u, .5f, .68f}, .035f, .035f, zinc, .003f);
        o.box({-1.62f, .03f, 1.7f}, {.07f, .06f, 2.f}, cool, .008f);

        // Rear door is a hollow armoured leaf on three knuckled hinges.
        auto d = group("Armoured door", door, axis(-Y, gd / 2));
        d.box({-.72f, .0f, 1.06f}, {1.16f, .1f, 2.2f}, frame, .01f);
        d.box({-.72f, .06f, 1.04f}, {.98f, .06f, 2.06f}, armour, .012f, .15f);
        d.as(window).box({-.72f, .092f, 1.62f}, {.34f, .012f, .17f}, bullet, .003f);
        for (float z : {.35f, 1.04f, 1.75f}) d.rod({-1.23f, .09f, z - .08f}, {-1.23f, .09f, z + .08f}, .026f, zinc, 14);
        d.rod({-.32f, .09f, 1.02f}, {-.32f, .16f, 1.02f}, .016f, zinc, 10);
        d.rod({-.32f, .15f, 1.02f}, {-.46f, .15f, 1.02f}, .012f, zinc, 10);

        const Vec4 pale{.54f, .54f, .5f, .56f};
        auto board = group("Post number board", sign, axis(Y, gd / 2));
        board.box({0, .02f, 2.55f}, {2.3f, .03f, .5f}, fascia, .006f);
        words("ECP 3", .3f, .055f, gloss_white, sign, pale, axis(Y, gd / 2) * at(0, .0375f, 2.55f) * Mat4::from_basis(-X, Z, Y, {}), .2f);
        auto post = group("ID board", sign, axis(X, gw / 2));
        post.box({-1.35f, .02f, 2.45f}, {1.25f, .02f, .5f}, gloss_white, .004f);
        const Vec4 ink{.024f, .024f, .023f, .035f};
        Mat4 idxf = axis(X, gw / 2) * at(-1.35f, .032f, 2.45f) * Mat4::from_basis(-X, Z, Y, {});
        words("SHOW ID", .17f, .032f, black, sign, ink, idxf * at(0, .08f, 0), .2f);
        words("HEADLIGHTS OFF", .07f, .014f, black, sign, ink, idxf * at(0, -.13f, 0), .2f);
    }

    void condenser(const Frame &f) {
        f.box({0, 0, .42f}, {.95f, .85f, .74f}, cool, .025f);
        for (float x : {-.38f, .38f})
            for (float y : {-.33f, .33f}) f.box({x, y, .03f}, {.09f, .09f, .08f}, rubber, .008f);
        for (int i = 0; i < 15; i++)
            for (float s : {-1.f, 1.f}) {
                f.box({0, s * .428f, .14f + .04f * i}, {.82f, .008f, .014f}, zinc, 0, -.5f);
                f.box({s * .478f, 0, .14f + .04f * i}, {.008f, .72f, .014f}, zinc, 0, -.5f);
            }
        f.rod({0, 0, .785f}, {0, 0, .797f}, .34f, black, 40);
        for (int k = 0; k < 5; k++) f.local(at(0, 0, .803f) * Mat4::rotation_z(k * kTwoPi / 5)).box({.18f, 0, 0}, {.26f, .11f, .008f}, zinc, .002f, -.5f);
        for (float r : {.09f, .15f, .21f, .27f, .33f})
            f.add(geom_ops::make_hollow_cylinder(r - .004f, r + .003f, .006f, 40, 1, zinc, f.part), at(0, 0, .822f));
        for (int k = 0; k < 4; k++) f.local(at(0, 0, .82f) * Mat4::rotation_z(k * kPi / 4)).box({}, {.7f, .007f, .006f}, zinc);
    }
    void camera(const Frame &f, Vec3 p) {
        auto c = f.local(Mat4::translation(p));
        c.rod({}, {0, 0, .42f}, .02f, zinc, 10);
        c.local(at(0, .08f, .45f) * Mat4::rotation_x(-.25f)).box({}, {.1f, .3f, .1f}, gloss_white, .015f);
        c.local(at(0, .08f, .51f) * Mat4::rotation_x(-.25f)).box({0, .03f, 0}, {.13f, .36f, .012f}, gloss_white, .003f);
        c.rod({0, .22f, .415f}, {0, .235f, .41f}, .035f, black, 18);
    }

    void shelter_roof() {
        // Two box columns behind the kerb carry tapered cantilever girders over both lanes.
        auto f = group("Canopy steelwork", canopy);
        constexpr float cx = -1.72f, tip = 6.55f, tail = -2.45f, ya = -2.5f, yb = 2.95f;
        for (float y : {-1.65f, 2.1f}) {
            auto c = f.as(column);
            c.box({cx, y, .5f * (deck + pad_top) - .1f}, {.36f, .36f, deck - pad_top + .2f}, frame, .02f);
            c.box({cx, y, pad_top + .02f}, {.64f, .64f, .045f}, frame, .006f, -.2f);
            for (float a : {-.24f, .24f})
                for (float b : {-.24f, .24f}) {
                    c.rod({cx + a, y + b, pad_top + .02f}, {cx + a, y + b, pad_top + .12f}, .016f, zinc, 8);
                    c.rod({cx + a, y + b, pad_top + .042f}, {cx + a, y + b, pad_top + .068f}, .03f, zinc, 6);
                }
            for (float s : {-1.f, 1.f}) c.box({cx, y + s * .25f, pad_top + .17f}, {.018f, .16f, .28f}, frame, .003f);
            // Collision paint on the vulnerable first metre and a half.
            for (int i = 0; i < 7; i++) c.box({cx, y, pad_top + .36f + .2f * i}, {.372f, .372f, .2f}, i % 2 ? black : gloss_yellow, .02f);
            // I-girder: flanges, web and stiffeners, 480 mm at the root and 200 mm at the tip.
            auto girder = [&](float t) { return lerpf(.5f, .2f, saturate((t - cx) / (tip - cx))); };
            for (int i = 0; i < 12; i++) {
                float a = lerpf(tail, tip, i / 12.f), b = lerpf(tail, tip, (i + 1) / 12.f), h = girder(.5f * (a + b));
                f.box({.5f * (a + b), y, deck - h / 2}, {b - a + .004f, .014f, h}, frame);
                f.bar({a, y, deck - girder(a)}, {b + .003f, y, deck - girder(b)}, .2f, .018f, frame, .003f);
                for (float s : {-1.f, 1.f}) f.box({a + .03f, y + s * .05f, deck - h / 2}, {.012f, .09f, h - .02f}, frame);
            }
            f.box({.5f * (tail + tip), y, deck}, {tip - tail, .2f, .018f}, frame, .003f);
            f.bar({cx + .1f, y, deck - 1.35f}, {cx + 1.45f, y, deck - .42f}, .14f, .14f, frame, .01f);
        }
        for (int i = 0; i < 9; i++) f.box({lerpf(tail + .15f, tip - .15f, i / 8.f), .5f * (ya + yb), deck + .07f}, {.07f, yb - ya - .1f, .13f}, zinc, .004f, -.25f);
        // Trapezoidal decking drains toward the columns.
        auto decking = [&](float lift, M id, bool down) {
            int ribs = int((yb - ya) / .2f);
            return patch(26, ribs * 8, id, canopy, [&](float u, float v) {
                float phase_ = v * ribs - std::floor(v * ribs), crest = smoothstep(.1f, .25f, phase_) * (1 - smoothstep(.65f, .8f, phase_));
                return Vec3{lerpf(tail, tip, u), lerpf(ya, yb, v), deck + .14f + lift + .1f * u + .038f * crest};
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                if (down) return tone({.42f, .42f, .39f, .44f}, 1 + .15f * fbm(phase + p, 3));
                float lap = gauss(std::remainder(p.x - .4f, 2.9f), .02f), broad = fbm(phase + p * .6f, 4);
                Vec4 c = tone({.35f, .355f, .335f, .37f}, 1 + .2f * broad - .3f * lap);
                float dirt_run = smoothstep(0, .45f, fbm(phase + p * Vec3{.45f, 5, 1}, 4)) * (.5f + .5f * smoothstep(5, -2, p.x));
                c = mix(c, {.15f, .125f, .09f, .19f}, .75f * wear * dirt_run);
                float rust = std::max(lap, gauss(p.x - tail, .3f)) * smoothstep(.1f, .45f, fbm(phase + p * 4, 3));
                return mix(c, {.16f, .07f, .034f, .21f}, .6f * wear * rust);
            }, down);
        };
        keep("Canopy decking", decking(0, sheet, false));
        keep("Canopy soffit", decking(-.012f, soffit, true));
        // Folded fascia with a pale capping.
        for (float y : {ya, yb}) {
            f.box({.5f * (tail + tip), y, deck + .1f}, {tip - tail + .08f, .05f, .52f}, fascia, .008f);
            f.box({.5f * (tail + tip), y, deck + .375f}, {tip - tail + .12f, .09f, .03f}, gloss_white, .006f);
        }
        for (float x : {tail, tip}) {
            f.box({x, .5f * (ya + yb), deck + .1f}, {.05f, yb - ya, .52f}, fascia, .008f);
            f.box({x, .5f * (ya + yb), deck + .375f}, {.09f, yb - ya + .04f, .03f}, gloss_white, .006f);
        }
        const Vec4 pale{.54f, .54f, .5f, .56f};
        words("ENTRY CONTROL POINT", .26f, .047f, gloss_white, sign, pale, facing({mid - .35f, yb + .0285f, deck + .1f}, Y) , .15f);
        // Clearance bar, soffit luminaires and rainwater pipe.
        f.box({mid, yb + .02f, deck - .42f}, {7.1f, .06f, .14f}, gloss_yellow, .01f);
        for (int i = 0; i < 9; i++) f.local(at(mid - 3.2f + .8f * i, yb + .053f, deck - .42f) * Mat4::rotation_y(.7f)).box({}, {.12f, .008f, .19f}, black);
        for (float x = -.9f; x < 6.5f; x += 1.9f) f.rod({x, yb + .02f, deck - .36f}, {x, yb + .02f, deck - .12f}, .01f, zinc, 8);
        for (float x : {.7f, 4.4f})
            for (float y : {-1.2f, 1.f}) {
                f.as(spare).box({x, y, deck + .02f}, {1.25f, .3f, .1f}, zinc, .01f);
                f.as(spare).box({x, y, deck - .034f}, {1.17f, .24f, .014f}, lens, .004f);
            }
        f.as(spare).rod({cx - .24f, -1.65f, pad_top}, {cx - .24f, -1.65f, deck + .1f}, .045f, zinc, 16);
        // Floodlights look out over the approach.
        for (float x : {-1.9f, 2.2f, 6.1f}) {
            f.as(spare).box({x, yb - .1f, deck + .5f}, {.05f, .05f, .25f}, zinc, .004f);
            auto h = f.as(spare).local(at(x, yb + .06f, deck + .66f) * Mat4::rotation_x(-.6f));
            h.box({}, {.42f, .3f, .1f}, black, .015f);
            h.box({0, 0, -.053f}, {.36f, .24f, .01f}, lens, .003f);
        }
    }

    void drop_arm() {
        auto f = group("Drop arm and operator", gate);
        constexpr float px = -1.62f, z = 1.02f, span = 7.75f;
        f.box({px, arm_y, pad_top + .5f}, {.42f, .5f, .98f}, gloss_yellow, .025f);
        f.box({px, arm_y, pad_top + 1.02f}, {.46f, .54f, .05f}, black, .012f);
        f.box({px, arm_y + .253f, pad_top + .5f}, {.3f, .01f, .6f}, gloss_yellow, .006f, -.25f);
        f.box({px, arm_y, pad_top + .02f}, {.62f, .7f, .05f}, frame, .008f);
        auto a = f.local(at(px, arm_y + .36f, z) * Mat4::rotation_y(-raised * 1.35f));
        a.rod({0, -.12f, 0}, {0, .1f, 0}, .085f, zinc, 24);
        // Alternating retroreflective sleeves over a tapered aluminium tube.
        int n = 13;
        for (int i = 0; i < n; i++) {
            float u0 = span * i / n, u1 = span * (i + 1) / n, h = lerpf(.15f, .095f, float(i) / n);
            a.box({.1f + .5f * (u0 + u1), 0, 0}, {u1 - u0 + .001f, .075f, h}, i % 2 ? gloss_white : red, .008f);
        }
        a.box({-.45f, 0, 0}, {.72f, .1f, .14f}, frame, .01f);
        a.box({-.72f, 0, -.02f}, {.24f, .3f, .34f}, black, .02f);
        for (int i = 1; i < 26; i++) { // Hanging skirt pickets
            float u = .55f + (span - .8f) * i / 26;
            a.rod({u, 0, -.05f}, {u, 0, -.62f}, .008f, gloss_white, 8);
        }
        a.rod({.8f, 0, -.62f}, {span - .25f, 0, -.62f}, .01f, gloss_white, 8);
        auto disc = a.local(at(.52f * span, .045f, 0) * Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(kPi / 8));
        disc.add(geom_ops::make_cylinder(.3f, .3f, .006f, 8, 1, gloss_white, sign), at(0, 0, 0));
        disc.add(geom_ops::make_cylinder(.275f, .275f, .003f, 8, 1, red, sign), at(0, 0, .006f));
        words("STOP", .13f, .027f, gloss_white, sign, {.54f, .54f, .5f, .56f}, a.xf * facing({.52f * span, .0555f, 0}, Y), .1f);
        // Yoke receives the tip beyond the far kerb.
        float rx = px + span - .1f;
        f.box({rx, arm_y + .36f, .42f}, {.12f, .12f, 1.05f}, frame, .008f);
        for (float s : {-1.f, 1.f}) f.box({rx, arm_y + .36f + s * .075f, 1.02f}, {.12f, .02f, .24f}, gloss_yellow, .004f);
    }

    // Hydraulic plates hinge at the protected edge and rise toward arriving traffic.
    void wedges() {
        for (int k = 0; k < 2; k++) {
            float cx = lerpf(x0, x1, k ? .75f : .25f), w = 3.35f, up = (k ? 1.f : .0f) * wedge_up, angle = .03f + .72f * up, d = 1.5f;
            auto f = group("Wedge barrier frame", wedge, at(cx, wedge_y, 0));
            for (float s : {-1.f, 1.f}) {
                f.box({s * (w / 2 + .1f), .5f, -.03f}, {.2f, 1.95f, .12f}, frame, .008f, -.3f);
                f.box({0, .5f + s * .94f, -.03f}, {w + .4f, .16f, .12f}, frame, .008f, -.3f);
            }
            f.box({0, .5f, -.16f}, {w, 1.72f, .05f}, black);
            Mat4 hinge = at(cx, wedge_y - .32f, .035f) * Mat4::rotation_x(angle);
            Mesh m;
            geom_ops::append_mesh(m, block({w - .03f, d, .05f}, .008f, .045f, gloss_yellow, wedge, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                bool dark = std::remainder(p.x + p.y * (p.x > 0 ? 1.f : -1.f), .62f) > 0;
                Vec4 c = dark ? Vec4{.026f, .026f, .025f, .04f} : Vec4{.5f, .29f, .022f, .55f};
                float tyre = gauss(std::abs(p.x) - .8f, .2f), scrape = smoothstep(.05f, .42f, fbm(phase + p * Vec3{9, 1.6f, 1} + Vec3(cx), 4) + .25f * tyre);
                c = mix(c, {.12f, .105f, .085f, .14f}, .75f * wear * scrape * (.35f + .65f * tyre));
                float tread = gauss(std::remainder(p.x + p.y, .09f), .009f) + gauss(std::remainder(p.x - p.y, .09f), .009f);
                return tone(c, 1 + .16f * tread);
            }), hinge * at(0, d / 2, .025f));
            keep("Wedge plate", std::move(m));
            auto g = f.local(at(0, -.32f, .035f) * Mat4::rotation_x(angle));
            for (int i = -3; i <= 3; i++) f.rod({i * .5f - .16f, -.32f, .03f}, {i * .5f + .16f, -.32f, .03f}, .04f, zinc, 14, -.4f);
            if (up > .05f) {
                float edge_y = -.32f + d * std::cos(angle), edge_z = .035f + d * std::sin(angle);
                // Folded front skirt closes the gap under the raised lip.
                Mesh skirt;
                geom_ops::append_mesh(skirt, block({w - .06f, .035f, edge_z + .1f}, .005f, .06f, red, wedge, [&](Vec3 p, Vec3, SurfaceAttrs &) {
                    bool band = std::remainder(p.x + p.z, .7f) > 0;
                    Vec4 c = band ? Vec4{.33f, .022f, .016f, .42f} : Vec4{.5f, .5f, .47f, .52f};
                    return mix(c, {.13f, .1f, .07f, .16f}, wear * saturate(.35f + .9f * fbm(phase + p * 3, 4)) * smoothstep(.3f, -.5f, p.z));
                }), at(cx, wedge_y + edge_y - .03f, .5f * edge_z - .05f));
                keep("Wedge skirt", std::move(skirt));
                for (float x : {-1.1f, 1.1f}) {
                    f.rod({x, .3f, -.12f}, {x, edge_y - .28f, edge_z - .26f}, .045f, black, 16);
                    f.rod({x, .5f, .1f}, {x, edge_y - .22f, edge_z - .2f}, .028f, zinc, 16);
                }
            }
            for (float x : {-1.2f, 0.f, 1.2f}) g.rod({x, d - .08f, .05f}, {x, d - .08f, .062f}, .05f, red, 18);
        }
        auto h = group("Hydraulic power unit", wedge, at(-2.0f, wedge_y + .35f, pad_top));
        h.box({0, 0, .5f}, {.62f, 1.05f, 1.f}, armour, .025f);
        h.box({0, 0, 1.03f}, {.7f, 1.13f, .05f}, armour, .012f, .2f);
        for (int i = 0; i < 7; i++) h.box({.313f, .2f, .3f + .06f * i}, {.008f, .4f, .02f}, black);
        // Signal heads warn drivers before a plate rises.
        for (float x : {x0 - .5f, x1 + .5f}) {
            auto s = group("Traffic signal", spare, at(x, wedge_y + 1.9f, 0));
            s.rod({0, 0, -.4f}, {0, 0, 2.3f}, .045f, gloss_yellow, 18);
            s.box({0, .04f, 2.45f}, {.27f, .2f, .56f}, black, .02f);
            s.rod({0, .14f, 2.57f}, {0, .15f, 2.57f}, .09f, red, 22);
            s.rod({0, .14f, 2.33f}, {0, .15f, 2.33f}, .09f, fascia, 22);
        }
    }

    // New Jersey profile, 0.81 m tall and 3.05 m long.
    void barriers() {
        constexpr float L = 3.02f;
        auto girth = [](float z) {
            if (z < .075f) return .305f;
            if (z < .33f) return lerpf(.305f, .127f + .003f, (z - .075f) / .255f);
            return lerpf(.13f, .078f, (z - .33f) / .48f);
        };
        size_t first = out.instances.size();
        for (int k = 0; k < 3; k++) {
            Seed key = seed.child("jersey", k);
            Vec3 shift = Rng(key).unit_sphere() * 9;
            Prototype p;
            p.name = "Jersey barrier";
            Mesh &m = p.meshes.emplace_back();
            auto shade = [&](Vec3 q, Vec3 n, SurfaceAttrs &) {
                Vec4 c = concrete(q + shift, n, {.3f, .28f, .236f, .335f}, .9f);
                c = mix(c, {.14f, .115f, .08f, .19f}, .5f * std::exp(-6 * q.z));
                // Tyres climb the lower flare and leave black arcs.
                float arc = gauss(q.z - .22f - .1f * fbm(shift + q * 1.3f, 3), .035f) * smoothstep(.05f, .4f, fbm(shift + q * Vec3{.9f, 0, 0}, 3));
                c = mix(c, {.035f, .033f, .03f, .045f}, .7f * wear * arc);
                bool band = q.z > .56f && std::abs(std::remainder(q.x + q.z * (q.y > 0 ? .6f : -.6f), .6f)) < .15f;
                if (k == 0 && band) c = mix(c, {.48f, .275f, .023f, .53f}, 1 - .8f * wear * smoothstep(.0f, .45f, fbm(shift + q * 5, 4)));
                return c;
            };
            for (float s : {-1.f, 1.f}) {
                geom_ops::append_mesh(m, patch(60, 30, crete, jersey, [&](float u, float v) {
                    float x = lerpf(-L / 2, L / 2, u), z = .83f * v - .02f, end = std::min(L / 2 - std::abs(x), .81f - z);
                    float chip = .03f * wear * smoothstep(.2f, .5f, fbm(shift + Vec3{x, s, z} * 5, 3)) * std::exp(-14 * std::max(end, 0.f));
                    return Vec3{x, s * (girth(z) - .012f * (1 - smoothstep(0, .03f, end)) - chip), z};
                }, shade, s > 0));
                geom_ops::append_mesh(m, patch(6, 24, crete, jersey, [&](float u, float v) {
                    float z = .83f * v - .02f;
                    return Vec3{s * (L / 2 - .008f * std::abs(2 * u - 1)), (2 * u - 1) * (girth(z) - .012f), z};
                }, shade, s < 0));
            }
            geom_ops::append_mesh(m, patch(60, 4, crete, jersey, [&](float u, float v) { return Vec3{lerpf(-L / 2, L / 2, u), (2 * v - 1) * .066f, .81f}; }, shade));
            // Pin-and-loop connectors, drainage slots, lifting hoops.
            Mesh extra;
            Frame e{extra, jersey};
            for (float s : {-1.f, 1.f})
                for (float z : {.3f, .6f}) {
                    e.rod({s * (L / 2 - .02f), -.04f, z}, {s * (L / 2 + .06f), 0, z}, .009f, mat_id(B::RustedSteel), 8);
                    e.rod({s * (L / 2 - .02f), .04f, z}, {s * (L / 2 + .06f), 0, z}, .009f, mat_id(B::RustedSteel), 8);
                }
            for (float x : {-.75f, .75f})
                for (float s : {-1.f, 1.f}) e.box({x, s * .3f, .04f}, {.42f, .02f, .09f}, mat_id(B::DarkInterior));
            p.meshes.push_back(std::move(extra));
            repeat(std::move(p));
        }
        int n = 0;
        auto place = [&](float x, float y, float yaw, int kind) {
            Rng q(seed.child("placed jersey", n++));
            float dx = q.range(-.05f, .05f), dy = q.range(-.05f, .05f), turn = q.range(-.03f, .03f);
            out.instances[first + kind].add(at(x + dx, y + dy, road_z(x) - .008f) * Mat4::rotation_z(yaw + turn), vary(q, .11f));
        };
        // Serpentine: alternate rows close opposite lanes.
        place(x1 - 1.62f, 8.1f, 0, 0);
        place(x0 + 1.62f, 11.7f, 0, 0);
        place(x1 - 1.62f, 15.1f, 0, 0);
        // Edge lines funnel vehicles into the chicane.
        for (int i = 0; i < 3; i++) {
            place(x1 + .62f, 7.4f + 3.12f * i, kHalfPi, 1 + i % 2);
            place(x0 - .62f, 7.4f + 3.12f * i, kHalfPi, 2 - i % 2);
        }
        for (int i = 0; i < 2; i++) place(x1 + .75f, -2.2f + 3.12f * i, kHalfPi, 1 + i % 2);
    }

    void signs() {
        const Vec4 pale{.54f, .54f, .5f, .56f};
        auto octagon = [&](Vec3 p, float turn) {
            Mat4 xf = Mat4::translation(p) * Mat4::rotation_z(turn);
            auto f = group("Stop sign", sign, xf);
            f.box({0, 0, 1.2f}, {.055f, .035f, 3.f}, zinc, .004f);
            auto d = f.local(at(0, .024f, 2.25f) * Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(kPi / 8));
            d.add(geom_ops::make_cylinder(.412f, .412f, .004f, 8, 1, gloss_white, sign));
            d.add(geom_ops::make_cylinder(.385f, .385f, .002f, 8, 1, red, sign), at(0, 0, .004f));
            for (float z : {2.05f, 2.45f}) f.rod({0, .026f, z}, {0, .034f, z}, .012f, zinc, 8);
            words("STOP", .185f, .037f, gloss_white, sign, pale, xf * facing({0, .0315f, 2.25f}, Y), .12f);
        };
        octagon({x0 - .55f, stop_y + .1f, 0}, -.05f);
        octagon({x1 + .55f, stop_y + .1f, 0}, .06f);
        auto s = group("Speed plate", sign, at(x1 + .75f, 1.95f, 0));
        s.box({0, 0, 1.f}, {.05f, .035f, 2.6f}, zinc, .004f);
        s.box({0, .022f, 1.95f}, {.5f, .006f, .62f}, gloss_white, .003f);
        const Vec4 ink{.024f, .024f, .023f, .035f};
        Mat4 xf = at(x1 + .75f, 1.95f + .0265f, 0);
        words("SPEED", .085f, .016f, black, sign, ink, xf * facing({0, 0, 2.14f}, Y), .1f);
        words("5", .27f, .05f, black, sign, ink, xf * facing({0, 0, 1.87f}, Y), .1f);

        auto b = group("Bollards", bollards);
        auto bollard = [&](float x, float y) {
            b.rod({x, y, -.6f}, {x, y, pad_top + .98f}, .09f, gloss_yellow, 26);
            b.add(geom_ops::make_cylinder(.09f, .045f, .045f, 26, 1, gloss_yellow, bollards), at(x, y, pad_top + .98f));
            for (float z : {.55f, .85f}) b.rod({x, y, pad_top + z}, {x, y, pad_top + z + .1f}, .092f, black, 26);
        };
        for (float y : {-2.95f, -.35f, .9f}) bollard(-1.72f, y);
        for (float x : {-5.6f, -4.35f, -3.1f}) bollard(x, 2.95f);
        // Traffic cones close the exposed corner of the raised plate.
        Prototype cone;
        cone.name = "Traffic cone";
        Frame c{cone.meshes.emplace_back(), bollards};
        c.box({0, 0, .02f}, {.36f, .36f, .035f}, rubber, .01f);
        c.add(geom_ops::make_cylinder(.135f, .025f, .68f, 28, 1, cone_red, bollards), at(0, 0, .035f));
        c.add(geom_ops::make_cylinder(.103f, .078f, .15f, 28, 1, gloss_white, bollards), at(0, 0, .25f));
        c.add(geom_ops::make_cylinder(.065f, .048f, .1f, 28, 1, gloss_white, bollards), at(0, 0, .48f));
        size_t id = repeat(std::move(cone));
        int n = 0;
        for (Vec2 p : {Vec2{5.75f, 6.6f}, Vec2{-.6f, 6.75f}, Vec2{mid + .1f, 6.5f}, Vec2{mid, -2.2f}}) {
            Rng q(seed.child("cone", n++));
            float turn = q.range(0, kPi);
            out.instances[id].add(at(p.x, p.y, road_z(p.x)) * Mat4::rotation_z(turn), vary(q, .1f));
        }
    }

    static float road_z(float x) { return .012f + .045f * (1 - std::pow(std::abs(x - mid) / (.5f * (x1 - x0)), 2.f)); }
    static bool on_island(float x, float y) { return x < x0 - .0f && x > -6.75f && y > -4.9f && y < 4.4f; }

    void pavement() {
        float half = .5f * (x1 - x0);
        Mesh asphalt = patch(110, 380, road_mat, road, [&](float u, float v) {
            float x = lerpf(x0, x1, u), y = lerpf(south, north, v);
            Vec3 p{x, y, road_z(x) + .003f * fbm(phase + Vec3{x, y, 0} * 1.5f, 3)};
            bool pit = std::abs(y - wedge_y - .5f) < .93f && std::abs(std::abs(x - mid) - half / 2) < 1.72f;
            if (pit) p.z = -.25f;
            // Ragged ends dip under the unpaved track.
            float end = std::min(y - south, north - y);
            p.z -= .16f * (1 - smoothstep(.1f, 1.5f, end + .7f * fbm(phase + p * 1.3f, 4)));
            return p;
        }, [&](Vec3 p, Vec3, SurfaceAttrs &a) {
            float lane = std::abs(std::abs(p.x - mid) - half / 2), broad = fbm(phase + p * .4f, 4), fine = fbm(phase + p * 3, 3);
            Vec4 c = tone({.058f, .056f, .053f, .078f}, 1 + .32f * broad + .16f * fine);
            c = mix(c, {.085f, .08f, .072f, .105f}, .55f * gauss(lane - .8f, .3f));
            c = mix(c, {.022f, .021f, .02f, .032f}, .65f * gauss(lane, .28f) * smoothstep(-.25f, .4f, broad + .35f * gauss(p.y - 6.2f, 2.5f)));
            // Braking rubber builds up ahead of the stop bar.
            float skid = gauss(lane - .8f, .13f) * smoothstep(12, 6, p.y) * smoothstep(4.9f, 5.6f, p.y);
            c = mix(c, {.02f, .02f, .019f, .028f}, .6f * skid * saturate(.6f + fine));
            float patch_ = std::max(std::abs(p.x - 4.3f) - .75f, std::abs(p.y - 10.4f) - 1.2f);
            c = mix(c, {.034f, .033f, .032f, .05f}, .75f * smoothstep(.03f, -.02f, patch_ + .02f * fine));
            float silt = smoothstep(.75f, .0f, half - std::abs(p.x - mid) + .5f * fbm(phase + p * .8f, 3));
            c = mix(c, {.16f, .128f, .086f, .21f}, .6f * wear * silt);
            float end = std::min(p.y - south, north - p.y) + .9f * fbm(phase + p * 1.1f, 4);
            c = mix(c, {.15f, .12f, .082f, .2f}, .85f * (1 - smoothstep(.5f, 2.2f, end)));
            a.moisture = .3f * env.moisture * silt;
            return c;
        });
        for (size_t i = 0; i < asphalt.positions.size(); i++) asphalt.uvs[i] = {std::abs(asphalt.positions[i].x - mid) / half, 0};
        keep("Asphalt entry road", std::move(asphalt));

        auto worn = [&](Vec3 p) {
            float lane = std::abs(std::abs(p.x - mid) - half / 2);
            return saturate(.32f + wear * (.35f * gauss(lane - .8f, .32f) + 1.05f * fbm(phase + p * 3.1f, 4)) + .12f * gradient_noise(p * 23));
        };
        auto stripe = [&](float a, float b, float y0, float y1, M id, Vec4 c) {
            keep("Road stripe", patch(std::max(2, int((b - a) / .05f)), std::max(2, int((y1 - y0) / .06f)), id, paint_part,
                [&](float u, float v) {
                    float x = lerpf(a, b, u), y = lerpf(y0, y1, v);
                    return Vec3{x, y, road_z(x) + .003f * fbm(phase + Vec3{x, y, 0} * 1.5f, 3) + .005f};
                }, [&](Vec3 p, Vec3, SurfaceAttrs &) { return mix(c, {.06f, .057f, .052f, .08f}, saturate(1.7f * (worn(p) - .36f))); }));
        };
        const Vec4 w{.5f, .49f, .45f, .53f}, y{.48f, .27f, .022f, .53f};
        stripe(x0 + .25f, x1 - .25f, stop_y - .3f, stop_y + .3f, white, w);
        for (float s = south + 2.1f; s < north - 3; s += 3)
            if (s > 5.6f || (s < 3 && std::abs(s + .75f - wedge_y - .5f) > 1.9f)) stripe(mid - .06f, mid + .06f, s, s + 1.5f, white, w);
        for (float x : {x0 + .17f, x1 - .27f}) {
            stripe(x, x + .1f, south + 1.8f, wedge_y - .6f, amber, y);
            stripe(x, x + .1f, wedge_y + 1.6f, stop_y - .4f, amber, y);
            stripe(x, x + .1f, stop_y + .4f, north - 1.8f, amber, y);
        }
        for (float s : {-1.f, 1.f}) {
            float x = mid + s * half / 2;
            Mesh t;
            t.name = "Pavement legend";
            geom_ops::append_mesh(t, lettering("STOP", .62f, .13f, white, paint_part, w, [&](Vec3 p) { return worn(p + Vec3{x, 6.6f, 0}); }),
                                  at(x, 6.55f, road_z(x) + .012f) * Mat4::rotation_z(kPi) * Mat4::scale({.95f, 1.75f, 1}));
            out.meshes.push_back(std::move(t));
        }
        CurveSet cracks;
        cracks.name = "Sealed asphalt cracks";
        cracks.material = rubber;
        cracks.part = road;
        for (int i = 0; i < int(5 + 14 * wear); i++) {
            Rng r(seed.child("crack", i));
            float x = r.range(x0 + .4f, x1 - .4f), yy = r.range(south + 1, north - 1), heading = r.range(0, kTwoPi), course = heading;
            if (std::abs(yy - wedge_y) < 3) continue;
            std::vector<Vec3> pts;
            std::vector<float> rad;
            int steps = r.range_int(10, 26);
            for (int k = 0; k < steps; k++) {
                pts.push_back({x, yy, road_z(x) + .004f});
                rad.push_back(.013f * (1 - float(k) / steps) + .002f);
                heading = .8f * heading + .2f * course + r.range(-.45f, .45f);
                x = clampf(x + .13f * std::cos(heading), x0 + .1f, x1 - .1f);
                yy += .13f * std::sin(heading);
            }
            cracks.add_strand(pts, rad);
        }
        out.curves.push_back(std::move(cracks));

        // Kerbs, painted red where stopping is prohibited beside the post.
        Mesh kerbs;
        kerbs.name = "Kerbs";
        auto shade = [&](Vec3 o, bool painted) {
            return [this, o, painted](Vec3 p, Vec3 n, SurfaceAttrs &) {
                Vec4 c = concrete(p + o, n, {.27f, .254f, .22f, .31f}, 1);
                if (painted) c = mix(c, {.3f, .026f, .018f, .39f}, 1 - wear * smoothstep(-.1f, .4f, fbm(phase + (p + o) * 5, 4)));
                return mix(c, {.09f, .077f, .058f, .13f}, .5f * smoothstep(.0f, -.12f, p.z));
            };
        };
        for (float s : {-1.f, 1.f})
            for (int i = 1; i < 11; i++) {
                float yy = south + 1.25f + 2.5f * i, bury = (i == 1 || i == 10) ? -.05f : 0;
                Vec3 o{s < 0 ? x0 - .08f : x1 + .08f, yy, .02f + bury};
                geom_ops::append_mesh(kerbs, block({.17f, 2.485f, .32f}, .022f, .09f, kerb, island, shade(o, std::abs(yy) < 5.5f)), Mat4::translation(o));
            }
        out.meshes.push_back(std::move(kerbs));
        keep("Guard island", patch(76, 132, kerb, island, [&](float u, float v) {
            float x = lerpf(-6.75f, x0 - .15f, u), yy = lerpf(-4.9f, 4.4f, v), in = std::min({x + 6.75f, yy + 4.9f, 4.4f - yy});
            return Vec3{x, yy, pad_top - .3f * (1 - smoothstep(0, .05f, in))};
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
            float bay = value_noise({std::floor(p.x / 1.8f), std::floor(p.y / 1.86f), 3}) - .5f;
            Vec4 c = tone(concrete(p, n, {.262f, .247f, .212f, .3f}, 0), 1 + .22f * bay);
            float cut = std::max(gauss(std::remainder(p.x, 1.8f), .014f), gauss(std::remainder(p.y, 1.86f), .014f));
            c = mix(c, {.06f, .055f, .045f, .09f}, .75f * cut);
            float wall_d = std::max(std::abs(p.x - gx) - gw / 2, std::abs(p.y - gy) - gd / 2);
            c = mix(c, {.09f, .08f, .062f, .13f}, .5f * wear * std::exp(-5 * std::max(0.f, wall_d)));
            float spill = smoothstep(.22f, .45f, fbm(phase + p * 1.4f, 4));
            return mix(c, {.13f, .112f, .083f, .17f}, .45f * wear * spill);
        }));
    }

    void surrounds() {
        const Vec4 far = builtin(B::SierraSoil);
        float ex = 17, ya = -17, yb = 21;
        auto off_road = [&](Vec3 p) { return std::max(std::abs(p.x - mid) - .5f * (x1 - x0) - .17f, -1.f); };
        auto free = [&](Vec3 p) { return off_road(p) > .02f && !(p.x < x0 && p.x > -6.8f && p.y > -4.95f && p.y < 4.45f); };
        auto fade = [&](Vec3 p) { return 1 - smoothstep(.6f, .95f, std::hypot((p.x - 1) / ex, (p.y - 2) / 19) + .22f * fbm(phase + p * .25f, 3)); };
        auto height = [&](float x, float y) {
            Vec3 p{x, y, 0};
            return .035f + .035f * fbm(phase + p * .5f, 4) + .012f * fbm(phase + p * 3.6f, 3);
        };
        keep("Gravel shoulders", patch(240, 260, dirt, yard, [&](float u, float v) {
            float x = lerpf(-ex, ex + 2, u), y = lerpf(ya, yb, v), in = std::min({x + ex, ex + 2 - x, y - ya, yb - y});
            bool under = off_road({x, y, 0}) < -.1f && y > south + 1.6f && y < north - 1.6f;
            bool beneath = off_road({x, y, 0}) < .05f;
            return Vec3{x, y, under ? -.4f : lerpf(-.12f, height(x, y) - (beneath ? .045f : 0), smoothstep(0, 4, in))};
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float broad = fbm(phase + p * .5f, 4), fine = fbm(phase + p * 6, 3), chip = smoothstep(.18f, .42f, gradient_noise(phase + p * 19));
            Vec4 c = tone({.148f, .118f, .081f, .195f}, 1 + .3f * broad + .3f * fine);
            c = mix(c, {.24f, .222f, .19f, .275f}, .4f * chip * smoothstep(5, 1, off_road(p)));
            if (p.y > north - 1 || p.y < south + 1) { // Track continues unpaved past the reserve
                float lane = std::abs(std::abs(p.x - mid) - 1.85f);
                c = mix(c, {.19f, .15f, .1f, .245f}, .6f * gauss(lane - .8f, .4f));
            }
            return mix(far, c, fade(p));
        }));
        stones(stone, mat_id(B::SierraGranite), {-13, -14}, {14, 18}, 10500, .045f, [&](Vec3 &p, float &s) {
            if (!free(p)) return 0.f;
            p.z = height(p.x, p.y) + .1f * s;
            return saturate(.25f + .65f * std::exp(-.7f * off_road(p)) + .4f * gradient_noise(phase + p * .7f)) * fade(p);
        });
        turf(weeds, {-14, -15}, {15, 19}, 5, .16f, [&](Vec3 &p, float &s) {
            if (!free(p)) return 0.f;
            p.z = height(p.x, p.y);
            float edge = off_road(p), house = std::min({std::abs(p.x + 6.85f), std::abs(p.y - 4.5f), std::abs(p.y + 5)});
            s *= .85f;
            return saturate(.32f * gauss(edge - .2f, .2f) + .3f * gauss(house, .25f) * float(p.x < x0) + .5f * (fbm(phase + p * .4f, 3) - .1f)) * (.6f + env.moisture) * fade(p);
        });
    }

    void build() {
        grade({-17, -18}, {19, 22}, -.09f, 9);
        guardhouse();
        shelter_roof();
        drop_arm();
        wedges();
        barriers();
        signs();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.max.y = 10;
        pavement();
        surrounds();
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = dirt;
        h.slope_deg = .2f;
        h.relief_amplitude = .14f;
        h.patch_radius = 42;
        h.accent_radius = 0;
        h.scatter_grass = false;
        h.grass_density = 0;
        h.preferred_target_z = 2.1f;
        h.preferred_camera_dist = 21;
        out.estimated_mass_kg = 74000;
        finish(.8f);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Checkpoint(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("military_checkpoint_gatehouse", "structure.security",
                    "Base entry control point with armoured guardhouse, inspection canopy, drop arm, wedge and Jersey chicane",
                    generate_asset)
