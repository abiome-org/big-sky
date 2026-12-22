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

// Row of precast cantilever blast walls along X, exposed face toward +Y.
struct BlastWall : Studio {
    int count = int(clampf(params.get_float("panels", 5), 1, 12));
    float tall = clampf(params.get_float("height", 3.6f), 2, 6.1f);
    static constexpr float pitch = 3.2f, gap = .028f, toe = 1.04f, top_t = .2f, base_t = .34f, bed = -.1f;
    float run = count * pitch;

    M crete = paint("precast_barrier_concrete", B::CastConcrete, {.3f, .28f, .235f}, .335f, .93f, D::LimeMortar, .13f, 19);
    M spray = paint("stencil_paint_black", B::LimeMortar, {.03f, .029f, .027f}, .045f, .86f, D::LimeMortar, .09f, 40);
    M cream = paint("faded_cream_paint", B::LimeMortar, {.5f, .47f, .39f}, .54f, .84f, D::LimeMortar, .09f, 40);
    M maroon = paint("faded_unit_red", B::LimeMortar, {.27f, .05f, .032f}, .34f, .82f, D::LimeMortar, .09f, 40);
    M bar = mat_id(B::RustedSteel);
    M bore = mat_id(B::DarkInterior);
    M hard = mat_id(B::SierraSoil);
    M grout = paint("levelling_grout", B::LimeMortar, {.2f, .185f, .155f}, .25f, .92f, D::LimeMortar, .2f, 40);

    PartId stem = label("Precast wall stems", "barrier.concrete");
    PartId steel = label("Lifting eyes and rebar", "barrier.hardware");
    PartId stencil = label("Stencilled markings", "barrier.marking");
    PartId joint = label("Interlock joints", "barrier.joint");
    PartId yard = label("Compacted gravel", "ground.gravel");
    PartId loose = label("Loose aggregate", "terrain.gravel");
    PartId weeds = label("Dry weeds", "vegetation.grass");

    BlastWall(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "concrete_t_wall_blast_barrier", "structure.defense") {}

    // Half thickness of the inverted T, from the buried sole to the chamfered crest.
    float girth(float z) const {
        constexpr float nib = .2f, haunch = .5f;
        if (z < .035f) return toe - .035f + z;
        if (z < nib) return toe;
        if (z < haunch) {
            float t = (z - nib) / (haunch - nib);
            return lerpf(toe, .5f * base_t + .14f, t);
        }
        if (z < haunch + .16f) {
            float t = (z - haunch) / .16f;
            return .5f * base_t + .14f * (1 - t) * (1 - t);
        }
        float half = .5f * lerpf(base_t, top_t, (z - haunch) / (tall - haunch));
        return half - std::max(0.f, z - (tall - .045f));
    }
    std::vector<float> levels() const {
        std::vector<float> z{0, .035f, .19f, .2f, .205f};
        for (float h = .23f; h < .5f; h += .03f) z.push_back(h);
        for (float h = .5f; h < .67f; h += .02f) z.push_back(h);
        for (float h = .7f; h < tall - .07f; h += .033f) z.push_back(h);
        z.insert(z.end(), {tall - .055f, tall - .045f, tall - .02f, tall});
        return z;
    }

    struct Slot { float x, z, w, h; };
    // Lifting recesses: rounded pockets with an exposed hoop.
    static constexpr float slot_x = .86f, slot_w = .17f, slot_h = .105f;

    Vec4 stain(Vec3 p, Vec3 w, Vec3 n, Seed key, float shade) const {
        float wall = 1 - std::abs(n.z), offset = 7 * hash_float(uint32_t(key.value));
        Vec3 q = phase + w + Vec3{offset, 0, 0};
        float cloud = fbm(q * .75f, 4), grain = fbm(q * 5.5f, 3);
        Vec4 c = tone({.305f, .283f, .236f, .335f}, shade * (1 + .22f * cloud + .13f * grain));
        // Dust settles on the flare, then rain drags it down in narrow tracks.
        float from_top = std::exp(-.75f * std::max(0.f, tall - p.z));
        float track = smoothstep(.02f, .4f, fbm(q * Vec3{6.5f, 6.5f, .17f}, 4)) * wall;
        c = mix(c, {.115f, .1f, .077f, .16f}, wear * track * (.25f + .72f * from_top));
        float leach = smoothstep(.28f, .52f, fbm(q * Vec3{4.1f, 4.1f, .22f} + Vec3(9), 3)) * wall;
        c = mix(c, {.44f, .415f, .355f, .46f}, .4f * wear * leach);
        // Vertical board marks and lift lines are faint, wider ones mark the form panels.
        float board = gauss(std::remainder(p.x, .4f), .008f), form = gauss(std::remainder(p.x - .533f, 1.066f), .011f);
        c = tone(c, 1 - .16f * board * wall - .32f * form * wall);
        float lift = gauss(p.z - .5f, .02f) + .55f * gauss(p.z - 2.05f + .02f * cloud, .012f);
        c = tone(c, 1 - .25f * lift * wall);
        float dust = std::exp(-1.5f * p.z) * (.75f + .5f * cloud) + .7f * smoothstep(.3f, .8f, n.z) * float(p.z < 1);
        c = mix(c, {.27f, .212f, .142f, .33f}, saturate(.75f * dust));
        float wet = std::exp(-14 * std::max(0.f, p.z + bed));
        return mix(c, {.12f, .095f, .064f, .19f}, .5f * wet);
    }

    void barrier(int i) {
        Seed key = seed.child("panel", i);
        Rng q(key);
        float x0 = (i - .5f * (count - 1)) * pitch, half = .5f * (pitch - gap);
        float yaw = q.range(-.007f, .007f), tilt = q.range(-.009f, .009f) * (1 + env.wind_damage), step = q.range(-.02f, .02f), sink = q.range(-.022f, .012f);
        float shade = q.range(.86f, 1.12f);
        Mat4 xf = at(x0, step, bed + sink) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt);
        auto zs = levels();
        int rows = zs.size() - 1, cols = 104;
        auto level = [&](float v) { return zs[std::min(int(std::lround(v * rows)), rows)]; };
        // Interlock: a rounded tongue on +X seats in the neighbour's groove.
        auto key_profile = [&](float t, float z) { return z > .56f ? .055f * std::exp(-t * t * 9) : 0.f; };
        auto chips = [&](Vec3 p) {
            float n = fbm(phase + p * 7 + Vec3(float(i) * 3), 3);
            return wear * smoothstep(.16f, .5f, n);
        };
        auto shaded = [&](Vec3 p, Vec3 n, SurfaceAttrs &) { return stain(p, xf.transform_point(p), n, key, shade); };
        Mesh body;
        for (float s : {-1.f, 1.f}) {
            Mesh face = patch(cols, rows, crete, stem, [&](float u, float v) {
                float z = level(v), edge = .02f, x;
                // Two extra columns resolve the arris chamfer.
                int k = int(std::lround(u * cols));
                float inset = 0;
                if (k == 0 || k == cols) { x = std::copysign(half, u - .5f); inset = edge; }
                else x = lerpf(-half + edge, half - edge, float(k - 1) / (cols - 2));
                float y = girth(z) - inset;
                float near = std::min(half - std::abs(x), tall - z);
                y -= .035f * chips({x, s * y, z}) * std::exp(-near * 24) * (z > .1f);
                float form = gauss(std::remainder(x - .533f, 1.066f), .012f), pit = smoothstep(.36f, .55f, gradient_noise(phase + Vec3{x, s, z} * 19));
                y -= .0035f * form + .004f * pit;
                float cy = std::abs(std::abs(x) - slot_x), cz = std::abs(z - (tall - .42f));
                float hole = smoothstep(1.08f, .92f, std::pow(std::pow(cy / (.5f * slot_w), 4.f) + std::pow(cz / (.5f * slot_h), 4.f), .25f));
                y -= .075f * hole;
                return Vec3{x, s * y, z};
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
                Vec4 c = shaded(p, n, a);
                float down = tall - .47f - p.z, off = std::abs(std::abs(p.x) - slot_x);
                float rust = smoothstep(0, .05f, down) * std::exp(-1.15f * std::max(0.f, down)) * gauss(off, .055f + .02f * fbm(phase + p * 6, 2));
                c = mix(c, {.17f, .083f, .04f, .23f}, saturate(1.1f * wear * rust));
                float broken = chips(p) * std::exp(-std::min(half - std::abs(p.x), tall - p.z) * 24);
                return mix(c, {.36f, .335f, .285f, .37f}, saturate(1.5f * broken));
            }, s > 0);
            geom_ops::append_mesh(body, face);
            // Ends are drawn from the groove line outward.
            float bulge = s;
            geom_ops::append_mesh(body, patch(12, rows, crete, stem, [&](float u, float v) {
                float z = level(v), t = 2 * u - 1, w = girth(z) - .02f;
                return Vec3{bulge * half + key_profile(t, z), t * w, z};
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) { return tone(shaded(p, n, a), .82f); }, s < 0));
        }
        geom_ops::append_mesh(body, patch(cols, 4, crete, stem, [&](float u, float v) {
            float w = girth(tall);
            Vec3 p{lerpf(-half + .01f, half - .01f, u), lerpf(-w, w, v), tall};
            p.z -= .012f * chips(p) + .003f * fbm(phase + p * 4, 3);
            return p;
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            Vec4 c = shaded(p, n, a);
            return mix(c, {.2f, .165f, .12f, .25f}, .55f * wear * saturate(.5f + fbm(phase + p * 3, 3)));
        }));
        Mesh placed;
        placed.name = "Precast T wall";
        geom_ops::append_mesh(placed, body, xf);
        out.meshes.push_back(std::move(placed));

        auto f = group("Lifting eyes", steel, xf);
        for (float s : {-1.f, 1.f}) {
            // Crest hoops for the crane, plus the pin across each face recess.
            Vec3 c{s * slot_x, 0, tall - .005f};
            Vec3 last = c + Vec3{-.075f, 0, -.05f};
            for (int k = 0; k <= 12; k++) {
                float a = kPi * k / 12;
                Vec3 p = c + Vec3{-.075f * std::cos(a), 0, .025f + .075f * std::sin(a)};
                f.rod(last, p, .0125f, bar, 9);
                last = p;
            }
            f.rod(last, last - Z * .08f, .0125f, bar, 9);
            for (float side : {-1.f, 1.f}) {
                float y = side * (girth(tall - .42f) - .035f);
                f.rod({s * slot_x - .1f, y, tall - .42f}, {s * slot_x + .1f, y, tall - .42f}, .0115f, bar, 9);
                f.box({s * slot_x, side * (girth(tall - .42f) - .071f), tall - .42f}, {.145f, .006f, .08f}, bore);
            }
        }
        // Forklift ports cast through the flare.
        for (float x : {-.72f, .72f})
            for (float side : {-1.f, 1.f}) f.box({x, side * (toe - .001f), .135f}, {.3f, .012f, .1f}, bore, .002f);
        if (wear > .3f && q.chance(.65f)) {
            // Spalled corner exposes a bar end.
            float s = q.chance(.5f) ? 1.f : -1.f, z = q.range(.9f, tall - .4f);
            f.rod({s * (half - .06f), girth(z) - .012f, z - .16f}, {s * (half - .05f), girth(z) - .008f, z + .14f}, .007f, bar, 8);
        }
        markings(i, xf, key);
    }

    void markings(int i, const Mat4 &xf, Seed key) {
        // Lettering drapes on the battered +Y face.
        float slope = std::atan2(.5f * (base_t - top_t), tall - .5f);
        auto worn = [&](Vec3 p) { return saturate(.4f + wear * (.35f + .95f * fbm(phase + p * 4 + Vec3(float(key.value % 17)), 4))); };
        auto put = [&](std::string_view s, float size, float weight, float x, float z, M id, Vec4 c) {
            Mesh m = lettering(s, size, weight, id, stencil, c, worn);
            Mat4 drape = at(x, girth(z) + .0035f, z) * Mat4::rotation_x(slope) * Mat4::from_basis(-X, Z, Y, {});
            Mesh placed;
            placed.name = "Stencil";
            geom_ops::append_mesh(placed, m, xf * drape);
            out.meshes.push_back(std::move(placed));
        };
        auto band = [&](float x, float z, float w, float h, M id, Vec4 c) {
            Mesh m = patch(int(w / .03f), int(h / .03f), id, stencil, [&](float u, float v) {
                float zz = z + (v - .5f) * h;
                return Vec3{x - (u - .5f) * w, girth(zz) + .0025f, zz};
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                return mix(c, stain(p, xf.transform_point(p), n, key, 1), saturate(1.6f * (worn(p) - .32f)));
            });
            Mesh placed;
            placed.name = "Painted panel";
            geom_ops::append_mesh(placed, m, xf);
            out.meshes.push_back(std::move(placed));
        };
        const Vec4 ink{.03f, .029f, .027f, .045f}, pale{.48f, .45f, .375f, .52f}, brick{.24f, .048f, .032f, .31f};
        int bay = int(params.get_float("first_bay", 41)) + i;
        put("T-" + std::to_string(bay), .24f, .042f, -.95f, 2.72f, spray, ink);
        switch (i % 5) {
        case 0:
            put("SECTOR", .3f, .052f, .1f, 2.2f, spray, ink);
            put("4B", .72f, .12f, .1f, 1.52f, spray, ink);
            break;
        case 1:
            band(0, 1.72f, 1.7f, 1.2f, maroon, brick);
            put("7", .82f, .15f, 0, 1.78f, cream, pale);
            put("ENGR BN", .17f, .032f, 0, 1.24f, cream, pale);
            break;
        case 2:
            put("NO", .34f, .06f, 0, 2.18f, spray, ink);
            put("PARKING", .34f, .06f, 0, 1.68f, spray, ink);
            break;
        case 3:
            band(.0f, 2.05f, 1.9f, .5f, cream, pale);
            put("BUNKER", .3f, .055f, 0, 2.05f, spray, ink);
            put("20 M", .24f, .044f, 0, 1.58f, spray, ink);
            break;
        default:
            put("SPEED", .25f, .045f, 0, 2.2f, spray, ink);
            put("15", .7f, .12f, 0, 1.58f, spray, ink);
        }
    }

    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float ax = std::max(0.f, std::abs(x) - .5f * run), ay = std::max(0.f, std::abs(y) - toe);
        float drift = .075f * std::exp(-std::hypot(ax, ay) / .22f) * saturate(.6f + 1.3f * fbm(phase + p * .8f, 3));
        float rut = gauss(y - 3.7f - .1f * std::sin(x * .3f), .2f) + gauss(y - 5.4f - .1f * std::sin(x * .3f), .2f);
        return .004f + .024f * fbm(phase + p * .5f, 4) + .01f * fbm(phase + p * 3.7f, 3) + drift - .03f * rut;
    }
    void site() {
        const Vec4 far = builtin(B::SierraSoil);
        float hx = .5f * run + 11, hy = 14;
        auto fade = [&](Vec3 p) { return 1 - smoothstep(.6f, .97f, std::hypot(p.x / hx, p.y / hy) + .25f * fbm(phase + p * .3f, 3)); };
        keep("Compacted yard", patch(int(2 * hx / .15f), int(2 * hy / .15f), hard, yard, [&](float u, float v) {
            float x = lerpf(-hx, hx, u), y = lerpf(-hy, hy, v), in = std::min(hx - std::abs(x), hy - std::abs(y));
            return Vec3{x, y, lerpf(-.1f, ground(x, y), smoothstep(0, 5, in))};
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float broad = fbm(phase + p * .45f, 4), grit = fbm(phase + p * 7, 3), chip = smoothstep(.2f, .42f, gradient_noise(phase + p * 21));
            Vec4 c = tone({.152f, .12f, .083f, .2f}, 1 + .3f * broad + .3f * grit);
            c = mix(c, {.27f, .25f, .215f, .3f}, .35f * chip);
            float rut = gauss(p.y - 3.7f - .1f * std::sin(p.x * .3f), .26f) + gauss(p.y - 5.4f - .1f * std::sin(p.x * .3f), .26f);
            c = mix(c, {.2f, .156f, .104f, .25f}, saturate(.6f * rut * (.8f + broad)));
            float oil = smoothstep(.3f, .46f, fbm(phase + p * .9f + Vec3(5), 4)) * gauss(p.y - 4.5f, 1.8f);
            c = mix(c, {.055f, .045f, .034f, .08f}, .55f * oil);
            float toe_d = std::max(std::abs(p.x) - .5f * run, std::abs(p.y) - toe);
            c = mix(c, {.225f, .172f, .11f, .29f}, .55f * std::exp(-std::max(0.f, toe_d) * 3.5f));
            return mix(far, tone(c, 1 - .3f * env.moisture), fade(p));
        }));
        stones(loose, mat_id(B::SierraGranite), {-hx, -hy}, {hx, hy}, 17000, .04f, [&](Vec3 &p, float &s) {
            float d = std::max(std::abs(p.x) - .5f * run, std::abs(p.y) - toe);
            if (d < .01f) return 0.f;
            p.z = ground(p.x, p.y) + .1f * s;
            return saturate(.3f + .6f * std::exp(-d * 3) + .55f * gradient_noise(phase + p * .7f)) * fade(p);
        });
        turf(weeds, {-hx, -hy}, {hx, hy}, 4.5f, .14f, [&](Vec3 &p, float &s) {
            float d = std::max(std::abs(p.x) - .5f * run, std::abs(p.y) - toe);
            if (d < .05f) return 0.f;
            p.z = ground(p.x, p.y);
            s *= .75f;
            return saturate(gauss(d - .1f, .22f) * (p.y < 0 ? .5f : .25f) + .25f * (fbm(phase + p * .6f, 3) - .16f)) * (.5f + env.moisture);
        });
    }

    void build() {
        grade({-.5f * run - 12, -15}, {.5f * run + 12, 15}, -.075f, 10);
        for (int i = 0; i < count; i++) barrier(i);
        // Grouted levelling strip and mastic between stems.
        auto f = group("Joint packing", joint);
        for (int i = 1; i < count; i++) {
            float x = (i - .5f * count) * pitch;
            f.box({x, 0, .5f * tall + .1f}, {.05f, .12f, tall - .5f}, grout, .004f, -.6f);
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        site();
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.slope_deg = .2f;
        h.relief_amplitude = .12f;
        h.patch_radius = 36;
        h.accent_radius = 5;
        h.scatter_grass = false;
        h.grass_density = 0;
        h.preferred_target_z = 1.6f;
        h.preferred_camera_dist = 17;
        out.estimated_mass_kg = count * pitch * (2 * toe * .35f + .27f * (tall - .35f)) * 2400;
        finish(.6f);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    BlastWall(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_t_wall_blast_barrier", "structure.defense",
                    "Interlocked row of tall precast reinforced concrete T-wall blast barriers on compacted gravel",
                    generate_asset)
