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

// Perimeter run along X with one corner return at +X. The threat side is +Y.
struct Fence : Studio {
    float len = clampf(params.get_float("length", 16), 6, 40);
    float back = clampf(params.get_float("return", 3.05f), 0, 12);
    bool coil = params.get_float("razor_wire", 1) > .5f;
    static constexpr float fabric = 2.32f, sill = .07f, arm = .52f, cell = .0405f;
    static constexpr float rail_top = sill + fabric - .02f, strip_top = .035f;
    float hx = len / 2;

    M galv = coated("galvanized_fence_pipe", {.33f, .345f, .35f}, .37f, .46f, .3f);
    M wire = coated("chain_link_zinc", {.27f, .275f, .27f}, .3f, .52f, .3f);
    M barbed = coated("weathered_barbed_wire", {.22f, .215f, .2f}, .25f, .6f, .25f);
    M tape = coated("razor_tape_zinc", {.33f, .338f, .335f}, .36f, .46f, .4f);
    M tie = coated("aluminium_tie_wire", {.42f, .42f, .41f}, .44f, .42f, .4f);
    M crete = paint("mow_strip_concrete", B::CastConcrete, {.25f, .235f, .2f}, .29f, .93f, D::LimeMortar, .16f, 24);
    M white = coated("sign_white", {.54f, .54f, .51f}, .56f, .45f);
    M red = coated("sign_red", {.33f, .024f, .018f}, .42f, .45f);
    M ink = coated("sign_black", {.024f, .024f, .023f}, .035f, .55f);
    M gravel = mat_id(B::GravelRoad), turfbed = mat_id(B::MossLichen);

    PartId posts = label("Tubular posts", "fence.post");
    PartId rails = label("Rails and truss rods", "fence.rail");
    PartId mesh = label("Chain-link fabric", "fence.wire_mesh");
    PartId fittings = label("Bands ties and caps", "fence.hardware");
    PartId arms = label("Outrigger arms", "fence.outrigger");
    PartId strands = label("Barbed wire strands", "fence.barbed_wire");
    PartId razor = label("Razor concertina", "fence.razor_wire");
    PartId strip = label("Concrete mow strip", "ground.concrete");
    PartId sign = label("Warning signs", "structure.sign");
    PartId soil = label("Verge soil", "ground.soil");
    PartId grass = label("Rough grass", "vegetation.grass");
    PartId stone = label("Patrol track stone", "terrain.gravel");

    Fence(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "chain_link_razor_fence_section", "structure.security") {}

    struct Run { Vec3 a, dir, normal; float length; int bays; bool corner_start, corner_end; };
    size_t panel = 0, barbs = 0, points = 0;
    float bay = 0;

    void prototypes(float panel_w) {
        // Neighbouring wires zigzag in opposite phase and hook at every knuckle.
        Prototype p;
        p.name = "Chain-link fabric";
        auto &c = p.curves.emplace_back();
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = wire;
        c.part = mesh;
        int n = int(std::round(panel_w / cell)), turns = int(std::round(fabric / cell));
        for (int i = 0; i < n; i++) {
            Rng q(seed.child("picket", i));
            std::vector<Vec3> path;
            // The spline rounds each bend to 78% of its control amplitude.
            float amp = .5f * panel_w / n * (i % 2 ? 1.28f : -1.28f);
            for (int j = 0; j <= 3 * turns; j++) {
                float t = float(j) / 3, frac = t - std::floor(t), zig = (int(t + .001f) % 2 ? -1.f : 1.f) * (1 - 2 * frac);
                path.push_back({panel_w * (i + .5f) / n + amp * zig, .0035f * zig, fabric * t / turns});
            }
            // Twisted selvage leaves short tails above the top knuckle.
            path.push_back(path.back() + Vec3{.004f, 0, .03f});
            c.add_strand(path, std::vector<float>(path.size(), .0027f), q.range(-.35f, .35f));
        }
        panel = repeat(std::move(p));

        Prototype b;
        b.name = "Razor barb";
        Mesh &m = b.meshes.emplace_back();
        m.default_material = tape;
        m.default_part = razor;
        m.double_sided = true;
        for (float s : {-1.f, 1.f}) {
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {{-.011f, 0, 0}, {.011f, 0, 0}, {.032f, s * .017f, .001f}, {0, s * .008f, .002f}, {-.032f, s * .017f, .001f}});
            for (auto t : {Vec3{0, 1, 3}, Vec3{1, 2, 3}, Vec3{0, 3, 4}})
                m.indices.insert(m.indices.end(), {k + uint32_t(t.x), k + uint32_t(t.y), k + uint32_t(t.z)});
        }
        m.uvs.resize(m.positions.size());
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        barbs = repeat(std::move(b));

        Prototype four;
        four.name = "Four-point barb";
        auto &k = four.curves.emplace_back();
        k.type = CurveSet::CurveType::RoundBSpline;
        k.material = barbed;
        k.part = strands;
        for (float s : {-1.f, 1.f})
            for (float a : {.5f, 2.2f}) {
                Vec3 d{0, std::cos(a), std::sin(a) * s};
                k.add_strand({X * (.004f * s) - d * .017f, X * (.004f * s), X * (.004f * s) + d * .017f}, {.0004f, .0014f, .0004f});
            }
        for (int i = 0; i < 2; i++) {
            std::vector<Vec3> wrap;
            for (int j = 0; j <= 12; j++) wrap.push_back({-.007f + .014f * j / 12, .0042f * std::cos(j * 1.05f + i * kPi), .0042f * std::sin(j * 1.05f + i * kPi)});
            k.add_strand(wrap, std::vector<float>(wrap.size(), .0012f));
        }
        points = repeat(std::move(four));
    }

    // Outrigger tips in the plane across the fence, side +1 leans to the threat.
    Vec3 tip(const Run &r, float side, float t) const { return r.normal * (side * (.03f + arm * .707f * t)) + Z * (rail_top + .07f + arm * .707f * t); }

    void upright(const Frame &f, const Run &r, Vec3 at_, bool terminal, Rng &q) {
        float radius = terminal ? .0445f : .0302f;
        Vec3 lean{q.range(-.006f, .006f), 0, 0};
        lean.y = q.range(-.006f, .006f);
        Vec3 top = at_ + Z * (rail_top + .05f) + lean * (1 + 2 * env.wind_damage);
        f.rod(at_ - Z * .9f, top, radius, galv, 24, q.range(-.15f, .15f));
        // Foundation collar shows as a rust-stained disc in the strip.
        f.as(strip).rod(at_ - Z * .8f, at_ + Z * (strip_top + .014f), radius + .075f, crete, 28, -.35f);
        auto g = f.as(arms);
        g.rod(top - Z * .055f, top + Z * .022f, radius + .006f, galv, 24);
        g.rod(top + Z * .022f, top + Z * .036f, radius * .7f, galv, 20);
        for (float s : {-1.f, 1.f}) {
            Vec3 a = at_ + tip(r, s, -.08f), b = at_ + tip(r, s, 1.04f);
            g.bar(a, b, .032f, .024f, galv, .004f, q.range(-.12f, .12f));
            for (float t : {.3f, .64f, .98f}) {
                Vec3 k = at_ + tip(r, s, t);
                g.rod(k - r.dir * .02f, k + r.dir * .02f, .0085f, galv, 8, -.4f);
            }
        }
        if (!terminal) {
            for (int i = 0; i < 6; i++) { // Hand-twisted ties hold the fabric to line posts
                float z = .3f + i * .37f + q.range(-.03f, .03f);
                f.as(fittings).rod(at_ + Z * z, at_ + Z * (z + .0045f), radius + .0055f, tie, 16);
                f.as(fittings).bar(at_ + r.normal * (radius + .006f) + Z * z, at_ + r.normal * (radius + .012f) + r.dir * .035f + Z * (z + .012f), .004f, .004f, tie);
            }
        }
    }
    // Terminal hardware: stretcher bar, tension bands, brace band, truss rod and turnbuckle.
    void terminal(const Frame &f, const Run &r, Vec3 p, float sense) {
        auto g = f.as(fittings);
        Vec3 along = r.dir * sense;
        for (int i = 0; i < 7; i++) {
            float z = .22f + .33f * i;
            g.rod(p + Z * (z - .011f), p + Z * (z + .011f), .049f, galv, 24, -.15f);
            g.box(p + along * .066f + Z * z, abs_v(along) * .05f + abs_v(r.normal) * .014f + Z * .022f, galv, .002f);
            g.rod(p + along * .072f - r.normal * .014f + Z * z, p + along * .072f + r.normal * .016f + Z * z, .006f, galv, 6, -.4f);
        }
        g.bar(p + along * .085f + r.normal * .008f + Z * (sill + .02f), p + along * .085f + r.normal * .008f + Z * (rail_top), .016f, .005f, galv, .001f);
        auto h = f.as(rails);
        Vec3 hi = p + along * .06f + Z * (sill + 1.2f), lo = p + along * (bay - .05f) + Z * (sill + .12f);
        h.rod(hi, lo, .0055f, galv, 8);
        Vec3 mid = lerp(hi, lo, .78f), d = normalize(lo - hi);
        h.rod(mid - d * .09f, mid + d * .09f, .012f, galv, 10);
    }

    void run(const Run &r, uint64_t id) {
        auto f = group("Fence framework", posts);
        bay = r.length / r.bays;
        for (int i = 0; i <= r.bays; i++) {
            Rng q(seed.child("post", id * 100 + i));
            bool first = i == 0, last = i == r.bays;
            if (first && id) continue; // The corner post belongs to the first run
            upright(f, r, r.a + r.dir * (bay * i), first || last, q);
        }
        terminal(f, r, r.a, 1);
        terminal(f, r, r.a + r.dir * r.length, -1);
        auto h = f.as(rails);
        for (int i = 0; i < r.bays; i++) {
            Rng q(seed.child("rail", id * 100 + i));
            Vec3 a = r.a + r.dir * (bay * i), b = a + r.dir * bay;
            for (float z : {sill + .035f, sill + 1.2f, rail_top}) {
                h.rod(a + Z * z, b + Z * z, .0208f, galv, 18, q.range(-.15f, .15f));
                for (Vec3 e : {a + r.dir * .055f, b - r.dir * .055f}) h.rod(e + Z * z - r.dir * .018f, e + Z * z + r.dir * .018f, .027f, galv, 16, -.2f);
                for (int k = 1; k < 7; k++) {
                    float u = k / 7.f * bay + q.range(-.04f, .04f);
                    f.as(fittings).rod(a + r.dir * u + Z * z, a + r.dir * (u + .0045f) + Z * z, .0262f, tie, 12);
                }
            }
            Mat4 frame = Mat4::from_basis(r.dir, cross(Z, r.dir), Z, a + r.normal * .034f + Z * sill);
            for (int k = 0; k < 2; k++) {
                // Panels belly slightly between ties.
                float bow = q.range(-.004f, .007f);
                out.instances[panel].add(frame * at(k * bay / 2, bow, 0) * Mat4::scale({bay / 2 / panel_w, 1, 1}), vary(q, .1f));
            }
        }
        barbed_wire(r, id);
        if (coil) concertina(r.a + r.dir * .12f + Z * (rail_top + .42f), r.a + r.dir * (r.length - .1f) + Z * (rail_top + .42f), .33f, .27f, id);
    }

    void barbed_wire(const Run &r, uint64_t id) {
        CurveSet c;
        c.name = "Barbed strands";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = barbed;
        c.part = strands;
        for (float s : {-1.f, 1.f})
            for (int k = 0; k < 3; k++) {
                Rng q(seed.child("strand", id * 10 + k + (s > 0 ? 3 : 0)));
                float slack = q.range(.008f, .03f) * (1 + env.age), t = .3f + .34f * k;
                Vec3 base = r.a + tip(r, s, t);
                auto line = [&](float u) {
                    float w = u / bay - std::floor(u / bay);
                    return base + r.dir * u - Z * (4 * slack * w * (1 - w));
                };
                int steps = int(r.length / .034f);
                for (int ply = 0; ply < 2; ply++) {
                    std::vector<Vec3> path;
                    for (int i = 0; i <= steps; i++) {
                        float a = i * 1.35f + ply * kPi;
                        path.push_back(line(r.length * i / steps) + r.normal * (.0024f * std::cos(a)) + Z * (.0024f * std::sin(a)));
                    }
                    c.add_strand(path, std::vector<float>(path.size(), .0015f), q.range(-.4f, .3f));
                }
                for (float u = q.range(.02f, .1f); u < r.length; u += .125f) {
                    float spin = q.range(0, kTwoPi);
                    out.instances[points].add(Mat4::from_basis(r.dir, r.normal, cross(r.dir, r.normal), line(u)) * Mat4::rotation_x(spin));
                }
            }
        out.curves.push_back(std::move(c));
    }

    // The coil is cradled by the V arms and clipped where successive turns cross.
    void concertina(Vec3 a, Vec3 b, float radius, float pitch, uint64_t id) {
        Rng q(seed.child("concertina", id));
        float span = length(b - a), start = q.range(0, kTwoPi);
        Vec3 dir = normalize(b - a), side = normalize(cross(Z, dir));
        int loops = int(span / pitch), steps = 18;
        std::vector<Vec3> path;
        for (int i = 0; i <= loops * steps; i++) {
            float t = float(i) / (loops * steps), th = start + float(i) * kTwoPi / steps;
            float slump = .035f * fbm(phase + Vec3{t * span * .5f, float(id), 1}, 3);
            float r = radius * (1 + .1f * fbm(phase + Vec3{t * span * 1.1f, 4, float(id)}, 2));
            float weave = .42f * pitch * std::sin(th * .5f) + .13f * std::sin(th + .7f);
            path.push_back(a + dir * (t * span + weave) + side * (r * std::cos(th) + slump) + Z * (r * .95f * std::sin(th) + slump));
        }
        CurveSet c;
        c.name = "Concertina core wire";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = tape;
        c.part = razor;
        c.add_strand(path, std::vector<float>(path.size(), .0042f));
        out.curves.push_back(std::move(c));
        float carry = 0;
        for (size_t i = 0; i + 1 < path.size(); i++) {
            Vec3 d = path[i + 1] - path[i];
            float step = length(d);
            Vec3 t = d / step, r = normalize(path[i] - (a + dir * dot(path[i] - a, dir))), across = normalize(cross(t, r));
            for (; carry < step; carry += .1f) {
                Rng barb(seed.child("barb", id * 100000 + i));
                float spin = barb.range(-.5f, .5f);
                Vec3 u = across * std::cos(spin) + r * std::sin(spin);
                out.instances[barbs].add(Mat4::from_basis(t, u, cross(t, u), path[i] + t * carry), vary(barb, .15f));
            }
            carry -= step;
        }
    }

    // Enamelled plates wired to the fabric at reading height.
    void placards() {
        auto put = [&](float x, float tilt) {
            Mat4 xf = at(x, .052f, 1.52f) * Mat4::rotation_y(tilt);
            auto f = group("Warning placard", sign, xf);
            f.box({}, {.76f, .005f, .56f}, white, .002f);
            f.box({0, .0035f, .185f}, {.73f, .002f, .155f}, red);
            for (float u : {-.35f, .35f})
                for (float v : {-.25f, .25f}) f.rod({u, -.02f, v}, {u, .006f, v}, .006f, tie, 8, -.3f);
            auto scuff = [&](Vec3 p) { return saturate(.2f + .8f * wear * fbm(phase + p * 9 + Vec3(x), 3)); };
            auto text = [&](std::string_view s, float h, float z, M id, Vec4 c) {
                Mesh out_mesh;
                out_mesh.name = "Placard lettering";
                geom_ops::append_mesh(out_mesh, lettering(s, h, h * .17f, id, sign, c, scuff), xf * at(0, .0056f, z) * Mat4::from_basis(-X, Z, Y, {}));
                out.meshes.push_back(std::move(out_mesh));
            };
            const Vec4 k{.024f, .024f, .023f, .035f};
            text("WARNING", .092f, .185f, white, {.54f, .54f, .51f, .56f});
            text("RESTRICTED", .066f, .055f, ink, k);
            text("AREA", .066f, -.045f, ink, k);
            text("NO ENTRY", .05f, -.165f, ink, k);
        };
        for (int i = 0; i < std::max(1, int(len / 7)); i++) {
            Rng q(seed.child("placard", i));
            float tilt = q.range(-.018f, .018f);
            put(-hx + (1.5f + 2 * i) * bay + q.range(-.15f, .15f), tilt);
        }
    }

    float strip_gap(Vec3 p) const {
        float a = std::max(std::abs(p.y), std::abs(p.x) - hx), b = std::max(std::abs(p.x - hx), std::max(p.y, -back - p.y));
        return std::min(a, b) - .24f;
    }
    float track(Vec3 p) const { return std::abs(p.y + back + 2.3f + .12f * std::sin(p.x * .35f)); }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float base = .012f + .04f * fbm(phase + p * .55f, 4) + .012f * fbm(phase + p * 3.5f, 3);
        float t = track(p);
        base -= .04f * smoothstep(1.7f, 1.2f, t) + .035f * gauss(t - .78f, .19f);
        float sg = strip_gap(p);
        return sg < 0 ? -.12f : lerpf(.018f, base, smoothstep(0, .9f, sg));
    }
    void strip_slabs() {
        auto shade = [&](Vec3 origin, float tint) {
            return [this, origin, tint](Vec3 p, Vec3 n, SurfaceAttrs &) {
                Vec3 w = p + origin;
                Vec4 c = tone(concrete(w, n, {.25f, .235f, .2f, .29f}, .5f), tint);
                float rim = .23f - std::min(std::abs(w.y), std::abs(w.x - hx));
                float soil_film = smoothstep(.09f, 0, rim + .06f * fbm(phase + w * 4, 3));
                c = mix(c, {.105f, .083f, .055f, .17f}, .7f * soil_film);
                // Zinc runoff and rust weep from each post foot.
                float foot = std::hypot(std::remainder(w.x + hx, bay), w.y);
                c = mix(c, {.15f, .088f, .048f, .2f}, .55f * wear * std::exp(-foot * 9));
                float crack = gauss(gradient_noise(phase + w * 1.7f), .012f) * smoothstep(.1f, .4f, value_noise(phase + w * .8f));
                return mix(c, {.05f, .046f, .038f, .08f}, .6f * wear * crack);
            };
        };
        Mesh all;
        all.name = "Mow strip";
        auto lay = [&](Vec3 centre, Vec3 size, uint64_t id) {
            Rng q(seed.child("strip", id));
            float tint = q.range(.88f, 1.12f), lift = q.range(-.006f, .006f);
            Vec3 c = centre + Z * lift;
            geom_ops::append_mesh(all, block(size, .012f, .06f, crete, strip, shade(c, tint)), Mat4::translation(c));
        };
        int n = std::max(1, int(std::round((len + .46f) / 2.35f)));
        float w = (len + .46f) / n;
        for (int i = 0; i < n; i++) lay({-hx - .23f + (i + .5f) * w, 0, strip_top - .13f}, {w - .012f, .46f, .26f}, i);
        if (back > .5f) {
            int k = std::max(1, int(std::round(back / 2.35f)));
            float v = (back + .02f) / k;
            for (int i = 0; i < k; i++) lay({hx, -.235f - (i + .5f) * v, strip_top - .13f}, {.46f, v - .012f, .26f}, 100 + i);
        }
        out.meshes.push_back(std::move(all));
    }
    void site() {
        const Vec4 far = builtin(B::MossLichen);
        float ex = hx + 9, y0 = -back - 11, y1 = 12;
        auto fade = [&](Vec3 p) { return 1 - smoothstep(.58f, .96f, std::hypot(p.x / ex, (p.y - .5f * (y0 + y1)) / (.5f * (y1 - y0))) + .24f * fbm(phase + p * .25f, 3)); };
        keep("Verge and patrol track", patch(int(2 * ex / .13f), int((y1 - y0) / .13f), turfbed, soil, [&](float u, float v) {
            float x = lerpf(-ex, ex, u), y = lerpf(y0, y1, v), in = std::min({ex - std::abs(x), y - y0, y1 - y});
            return Vec3{x, y, lerpf(-.12f, ground(x, y), smoothstep(0, 4, in))};
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            Vec4 c = tone(sod(p), .8f);
            float grit = fbm(phase + p * 6, 3), t = track(p);
            Vec4 rubble = tone({.17f, .148f, .115f, .21f}, 1 + .4f * grit + .3f * fbm(phase + p * .7f, 4));
            float lane = smoothstep(1.75f, 1.15f, t + .55f * fbm(phase + p * 1.1f, 4));
            float crown = gauss(t, .3f) * saturate(.4f + 1.5f * fbm(phase + p * .9f, 3));
            c = mix(c, rubble, lane * (1 - .8f * crown));
            // Herbicide band and mower scalping either side of the strip.
            float bare = smoothstep(.75f, .1f, strip_gap(p) + .5f * fbm(phase + p * 1.6f, 4));
            c = mix(c, tone({.135f, .104f, .068f, .2f}, 1 + .35f * grit), .8f * bare);
            return mix(far, c, fade(p));
        }));
        stones(stone, mat_id(B::SierraGranite), {-ex, y0}, {ex, 1.5f}, 9000, .036f, [&](Vec3 &p, float &s) {
            float t = track(p), sg = strip_gap(p);
            if (sg < .03f) return 0.f;
            p.z = ground(p.x, p.y) + .12f * s;
            return (.85f * smoothstep(1.7f, 1.1f, t) + .3f * gauss(sg, .25f)) * fade(p);
        });
        turf(grass, {-ex, y0}, {ex, y1}, 32, .13f, [&](Vec3 &p, float &s) {
            float sg = strip_gap(p), t = track(p);
            if (sg < .05f) return 0.f;
            p.z = ground(p.x, p.y);
            // Mowers miss the foot of the fence, so a taller fringe survives there.
            float fringe = gauss(sg - .22f, .16f);
            s *= .8f + 1.1f * fringe * saturate(.5f + fbm(phase + p * 1.3f, 3));
            float crown = gauss(t, .3f) * .6f;
            return saturate((.95f + .8f * fbm(phase + p * .5f, 3)) * (smoothstep(.15f, .6f, sg) + .55f * fringe) * std::max(smoothstep(1.2f, 1.9f, t), crown)) * fade(p);
        });
    }

    float panel_w = 0;
    void build() {
        grade({-hx - 10, -back - 12}, {hx + 10, 13}, -.1f, 10);
        int bays = std::max(2, int(std::round(len / 3.05f)));
        panel_w = .5f * len / bays;
        prototypes(panel_w);
        Run front{{-hx, 0, 0}, X, Y, len, bays, false, true};
        run(front, 0);
        placards();
        if (back > .5f) run({{hx, 0, 0}, -Y, X, back, std::max(1, int(std::round(back / 3.05f))), true, false}, 1);
        bay = len / bays;
        strip_slabs();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = -.1f;
        site();
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = turfbed;
        h.slope_deg = .2f;
        h.relief_amplitude = .14f;
        h.patch_radius = 40;
        h.accent_radius = 0;
        h.scatter_grass = false;
        h.grass_density = 0;
        h.preferred_target_z = 1.45f;
        h.preferred_camera_dist = 16;
        out.estimated_mass_kg = (len + back) * 31 + (len + back) * .46f * .26f * 2300;
        finish(.4f);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Fence(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("chain_link_razor_fence_section", "structure.security",
                    "High-security chain-link perimeter fence with V outriggers, barbed wire and razor concertina",
                    generate_asset)
