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

// Two-tier run of welded-mesh gabion cells along X. The defended side is -Y.
struct Bastion : Studio {
    int cells = int(std::round(clampf(params.get_float("length", 14), 5, 32) / cell_w));
    bool wire = params.get_float("razor_wire", 1) > .5f;
    float olive = saturate(params.get_float("olive", .42f));
    static constexpr float cell_w = 1.07f, low_h = 1.37f, up_h = 1.12f, low_d = 1.5f, up_d = 1.07f, seat = -.07f;
    float run = cells * cell_w;

    M cloth = paint("nonwoven_geotextile", B::LimeMortar, {.27f, .215f, .135f}, .39f, .96f, D::StuccoTrowel, .11f, 95);
    M dirt = mat_id(B::SierraSoil);
    M fill = paint("sandy_gravel_fill", B::GravelRoad, {.21f, .165f, .112f}, .28f, .95f, D::SoilGravel, .26f, 24);
    M weld = coated("galvanized_weldmesh", {.16f, .16f, .15f}, .2f, .6f, .25f);
    M tape = coated("razor_tape_zinc", {.22f, .225f, .22f}, .25f, .5f, .4f);
    M tint_rust = coated("rusted_tie_wire", {.15f, .07f, .034f}, .2f, .82f);
    M steel = coated("picket_green", {.05f, .058f, .034f}, .12f, .62f);
    M sand = paint("sandbag_hessian", B::LimeMortar, {.25f, .195f, .118f}, .37f, .95f, D::StuccoTrowel, .13f, 120);

    PartId fabric = label("Geotextile liner", "barrier.geotextile");
    PartId core = label("Gravel and sand fill", "barrier.fill");
    PartId mesh = label("Welded wire panels", "barrier.wire_mesh");
    PartId hinge = label("Coil hinges and pins", "barrier.hardware");
    PartId razor = label("Concertina razor coils", "barrier.razor_wire");
    PartId picket = label("Steel pickets", "barrier.post");
    PartId bags = label("Sandbags", "barrier.sandbag");
    PartId spill = label("Spilled aggregate", "terrain.gravel");
    PartId yard = label("Graded gravel yard", "ground.gravel");
    PartId weeds = label("Dry weeds", "vegetation.grass");

    Bastion(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "hesco_bastion_barrier_wall", "structure.defense") {}

    struct Cell {
        Vec3 origin;      // centre of the base
        float w, d, h;
        Seed key;
        float sag, lean, fade;
        float bulge(float u, float z) const { return std::sin(kPi * saturate(u)) * std::pow(std::max(std::sin(kPi * std::pow(saturate(z), .72f)), 0.f), .8f); }
    };
    static constexpr float grid_pitch = .0765f;

    // Fill pushes the liner through each 76 mm aperture until the wire arrests it.
    float swell(const Cell &c, int face, float a, float z) const {
        float half = face % 2 ? c.d / 2 : c.w / 2;
        float u = a / (2 * half) + .5f, v = z / c.h;
        Vec3 q = phase + c.origin * 1.7f + Vec3{a, float(face) * 3.1f, z};
        float slump = .085f * c.bulge(u, v) * c.sag * (1 + .8f * fbm(q * 1.4f, 3));
        return slump;
    }
    static Vec3 out_dir(int face) { return face == 0 ? Y : face == 1 ? X : face == 2 ? -Y : -X; }
    static Vec3 along(int face) { return cross(Z, out_dir(face)); }

    Vec3 wall_point(const Cell &c, int face, float a, float z, float lift) const {
        float reach = face % 2 ? c.w / 2 : c.d / 2;
        Vec3 n = out_dir(face), t = along(face);
        float s = swell(c, face, a, z);
        return c.origin + t * a + n * (reach + s + lift) + Z * z + Y * (c.lean * z);
    }

    void basket(const Cell &c, bool open_left, bool open_right, bool raised) {
        CurveSet &strands = out.curves[0];
        for (int face = 0; face < 4; face++) {
            if ((face == 1 && !open_right) || (face == 3 && !open_left)) continue;
            float half = face % 2 ? c.d / 2 : c.w / 2;
            float skirt = raised ? 0 : -.16f, rim = c.h + .035f;
            int nx = int(2 * half / .0255f), nz = int((rim - skirt) / .0255f);
            Mesh m = patch(nx, nz, cloth, fabric, [&](float u, float v) {
                float a = lerpf(-half, half, u), z = lerpf(skirt, rim, v);
                float pu = std::abs(std::sin(kPi * (a + half) / grid_pitch)), pv = std::abs(std::sin(kPi * z / grid_pitch));
                float pillow = .021f * std::sqrt(pu * pv) * (.65f + .7f * value_noise(phase + Vec3{a, float(face), z} * 9));
                float crease = .006f * fbm(phase + c.origin + Vec3{a * 7, float(face), z * 3}, 3);
                float flop = v > .96f ? .012f * gradient_noise(phase + c.origin + Vec3{a * 6, 2, 1}) : 0;
                return wall_point(c, face, a, z, -.017f + pillow + crease + flop);
            }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                float hue = saturate(olive + 1.1f * (c.fade - .5f));
                Vec4 base = mix({.235f, .168f, .09f, .37f}, {.088f, .086f, .043f, .28f}, hue);
                float z = p.z - c.origin.z, broad = fbm(phase + p * 1.6f, 4);
                float bleach = smoothstep(.15f, 1, z / c.h) * (face == 0 || face == 3 ? 1.f : .5f);
                Vec4 col = tone(base, 1 + .28f * broad + .16f * fbm(phase + p * 9, 2));
                col = mix(col, {.34f, .275f, .18f, .43f}, .3f * env.age * bleach);
                // Fines wash out through the cloth and dry as vertical fans.
                float fan = smoothstep(.05f, .5f, fbm(phase + p * Vec3{6, 6, .5f}, 4));
                col = mix(col, {.27f, .205f, .125f, .35f}, .6f * wear * fan);
                float a = face % 2 ? p.y : p.x - c.origin.x + half;
                float trough = 1 - std::sqrt(std::abs(std::sin(kPi * z / grid_pitch) * std::sin(kPi * a / grid_pitch)));
                col = tone(col, 1 - .4f * trough);
                float damp = std::exp(-6.5f * std::max(0.f, p.z + .03f * broad));
                col = mix(col, {.105f, .078f, .047f, .2f}, .62f * damp);
                float seam = gauss(z - c.h * .52f, .008f);
                return tone(col, (1 - .25f * seam) * (.82f + .18f * smoothstep(-.4f, .5f, n.z + .4f)));
            });
            m.double_sided = true;
            geom_ops::append_mesh(out.meshes[0], m);

            // Welded grid follows the bulged liner. Every wire crosses the pockets it restrains.
            int columns = int(std::round(2 * half / grid_pitch)), rows = int(std::round(c.h / grid_pitch));
            for (int i = 0; i <= columns; i++) {
                Rng q(c.key.child("vertical", face * 100 + i));
                float a = lerpf(-half, half, float(i) / columns), kink = q.range(-.004f, .004f);
                std::vector<Vec3> path;
                for (int k = 0; k <= 9; k++) path.push_back(wall_point(c, face, a + kink * std::sin(k * .9f), lerpf(raised ? 0 : -.05f, c.h, k / 9.f), .003f));
                strands.add_strand(path, std::vector<float>(path.size(), .0025f), q.range(-.5f, .35f));
            }
            for (int j = 0; j <= rows; j++) {
                Rng q(c.key.child("horizontal", face * 100 + j));
                float z = c.h * float(j) / rows;
                std::vector<Vec3> path;
                for (int k = 0; k <= 9; k++) path.push_back(wall_point(c, face, lerpf(-half, half, k / 9.f), z, .0065f));
                strands.add_strand(path, std::vector<float>(path.size(), j == rows ? .0034f : .0025f), q.range(-.5f, .35f));
            }
        }
        // Helical coil hinges with a drop pin join neighbouring panels.
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                std::vector<Vec3> coil;
                int turns = int(c.h / .062f);
                for (int k = 0; k <= turns * 6; k++) {
                    float t = k * kTwoPi / 6, z = c.h * float(k) / (turns * 6);
                    coil.push_back(c.origin + Vec3{sx * c.w / 2 + .017f * std::cos(t), sy * (c.d / 2 + .004f) + .017f * std::sin(t) + c.lean * z, z});
                }
                out.curves[1].add_strand(coil, std::vector<float>(coil.size(), .0021f));
                Vec3 foot = c.origin + Vec3{sx * c.w / 2, sy * (c.d / 2 + .004f), 0};
                out.curves[1].add_strand({foot, foot + Vec3{0, c.lean * c.h * .5f, c.h * .5f}, foot + Vec3{0, c.lean * c.h, c.h + .05f}}, {.0035f, .0035f, .0035f});
            }
    }

    // Loader buckets leave each cell crowned, lower at the wire.
    float mound(const Cell &c, float x, float y) const {
        float u = 2 * x / c.w, v = 2 * y / c.d;
        float dome = std::max(0.f, 1 - u * u * .85f) * std::max(0.f, 1 - v * v);
        Vec3 q = phase + c.origin + Vec3{x, y, 0};
        return c.h - .085f + .15f * std::pow(dome, .7f) * (1 + .6f * fbm(q * 1.3f, 3)) + .045f * fbm(q * 5, 4);
    }
    void soil(const Cell &c) {
        geom_ops::append_mesh(out.meshes[1], patch(38, 48, fill, core, [&](float u, float v) {
            float x = (u - .5f) * (c.w + .01f), y = (v - .5f) * (c.d + .01f);
            return c.origin + Vec3{x, y + c.lean * c.h, mound(c, x, y)};
        }, [&](Vec3 p, Vec3 n, SurfaceAttrs &) { return aggregate(p, tone({.175f, .132f, .083f, .24f}, .85f + .3f * c.fade)); }));
    }
    Vec4 aggregate(Vec3 p, Vec4 base) const {
        float broad = fbm(phase + p * .7f, 4), grit = fbm(phase + p * 8, 3), chip = smoothstep(.18f, .42f, gradient_noise(phase + p * 23));
        Vec4 c = tone(base, 1 + .3f * broad + .3f * grit);
        c = mix(c, {.29f, .265f, .225f, .32f}, .4f * chip);
        return tone(c, 1 - .35f * env.moisture);
    }

    std::vector<Cell> lower, upper;
    void lay_out() {
        for (int tier : {0, 1}) {
            int n = tier ? cells - 2 : cells; // Upper tier steps back at the unfinished end
            for (int i = 0; i < n; i++) {
                Seed key = seed.child(tier ? "upper" : "lower", i);
                Rng q(key);
                Cell c;
                float settle = q.range(-.018f, .018f), shift = q.range(-.014f, .014f);
                c.origin = {(i - .5f * (cells - 1) + .5f * tier) * cell_w + (tier ? cell_w : 0.f), tier ? shift : shift * 1.4f, tier ? low_h + seat + settle : seat + settle};
                c.w = cell_w - .012f;
                c.d = tier ? up_d : low_d;
                c.h = tier ? up_h : low_h;
                c.key = key;
                c.sag = q.range(.45f, 1.25f) * (.8f + .4f * env.age);
                c.lean = q.range(-.018f, .018f);
                c.fade = q.uniform();
                (tier ? upper : lower).push_back(c);
            }
        }
    }

    // Spiral flat tape with paired barbs, pulled out along the crest and clipped at each crossing.
    void concertina(Vec3 a, Vec3 b, float radius, float pitch, uint64_t id) {
        Rng q(seed.child("concertina", id));
        float span = length(b - a), start = q.range(0, kTwoPi);
        Vec3 dir = normalize(b - a), side = normalize(cross(Z, dir));
        int loops = int(span / pitch), steps = 18;
        std::vector<Vec3> path;
        for (int i = 0; i <= loops * steps; i++) {
            float t = float(i) / (loops * steps), th = start + float(i) * kTwoPi / steps;
            float slump = .05f * fbm(phase + Vec3{t * span * .5f, float(id), 1}, 3);
            float r = radius * (1 + .1f * fbm(phase + Vec3{t * span * 1.1f, 4, float(id)}, 2));
            // Alternate loops hang either way from their clips, so the coil reads as crossing rings.
            float weave = .42f * pitch * std::sin(th * .5f) + .13f * std::sin(th + .7f);
            path.push_back(a + dir * (t * span + weave) + side * (r * std::cos(th) + slump) + Z * (r * .94f * std::sin(th) + slump));
        }
        CurveSet &core_wire = out.curves[2];
        core_wire.add_strand(path, std::vector<float>(path.size(), .0052f));
        // Barb clusters every 100 mm of developed length.
        float carry = 0;
        for (size_t i = 0; i + 1 < path.size(); i++) {
            Vec3 d = path[i + 1] - path[i];
            float len = length(d);
            Vec3 t = d / len, r = normalize(path[i] - (a + dir * dot(path[i] - a, dir)));
            Vec3 across = normalize(cross(t, r));
            for (; carry < len; carry += .1f) {
                Rng barb(seed.child("barb", id * 100000 + i));
                float spin = barb.range(-.5f, .5f);
                Vec3 u = across * std::cos(spin) + r * std::sin(spin);
                out.instances[barbs].add(Mat4::from_basis(t, u, cross(t, u), path[i] + t * carry), vary(barb, .15f));
            }
            carry -= len;
        }
    }
    size_t barbs = 0;
    void barb_prototype() {
        Prototype p;
        p.name = "Razor barb";
        Mesh &m = p.meshes.emplace_back();
        m.default_material = tape;
        m.default_part = razor;
        m.double_sided = true;
        for (float s : {-1.f, 1.f}) {
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {{-.011f, 0, 0}, {.011f, 0, 0}, {.031f, s * .017f, .001f}, {0, s * .008f, .002f}, {-.031f, s * .017f, .001f}});
            for (auto t : {Vec3{0, 1, 3}, Vec3{1, 2, 3}, Vec3{0, 3, 4}})
                m.indices.insert(m.indices.end(), {k + uint32_t(t.x), k + uint32_t(t.y), k + uint32_t(t.z)});
        }
        m.uvs.resize(m.positions.size());
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        barbs = repeat(std::move(p));
    }
    void obstacle() {
        if (!wire) return;
        barb_prototype();
        float half = .5f * (cells - 2) * cell_w - .1f, z = low_h + up_h + seat;
        const float mid = .5f * cell_w;
        concertina({mid - half, .24f, z + .4f}, {mid + half, .22f, z + .42f}, .39f, .3f, 0);
        concertina({mid - half + .1f, -.27f, z + .38f}, {mid + half - .1f, -.24f, z + .4f}, .37f, .32f, 1);
        if (env.wind_damage < .7f) concertina({mid - half + .5f, .0f, z + .93f}, {mid + half - .6f, .02f, z + .95f}, .35f, .34f, 2);
        // U-pickets driven into the fill carry two horizontal stay wires.
        auto f = group("U pickets", picket);
        int posts = std::max(3, int(std::round(run / 3.4f)) + 1);
        CurveSet stay;
        stay.name = "Stay wires";
        stay.type = CurveSet::CurveType::RoundBSpline;
        stay.material = tint_rust;
        stay.part = razor;
        std::vector<std::vector<Vec3>> lines(3);
        for (int i = 0; i < posts; i++) {
            Rng q(seed.child("picket", i));
            float x = mid + lerpf(-half + .08f, half - .08f, float(i) / (posts - 1));
            float pitch = q.range(-.05f, .05f), roll = q.range(-.05f, .05f);
            Mat4 lean = Mat4::rotation_x(pitch) * Mat4::rotation_y(roll);
            auto g = f.local(at(x, -.01f, z - .3f) * lean);
            g.box({0, 0, .78f}, {.045f, .006f, 1.62f}, steel, .001f);
            for (float s : {-1.f, 1.f}) {
                g.box({s * .024f, .013f, .78f}, {.006f, .028f, 1.62f}, steel, .001f);
                g.box({s * .034f, .026f, .78f}, {.018f, .005f, 1.62f}, steel, .001f);
            }
            for (int k = 0; k < 3; k++) {
                Vec3 p = g.xf.transform_point({0, .02f, .72f + .33f * k});
                if (i) {
                    Vec3 sag = lerp(lines[k].back(), p, .5f);
                    lines[k].push_back(sag - Z * .035f);
                }
                lines[k].push_back(p);
            }
        }
        for (auto &l : lines) stay.add_strand(l, std::vector<float>(l.size(), .0024f));
        out.curves.push_back(std::move(stay));
    }

    // A two-high sandbag sill chocks one end, where the wall was left for later extension.
    void sandbags() {
        Prototype p;
        p.name = "Filled sandbag";
        p.meshes.push_back(patch(28, 16, sand, bags, [](float u, float v) {
            float a = u * kTwoPi, t = (v - .5f) * kPi;
            auto sq = [](float x, float e) { return std::copysign(std::pow(std::abs(x), e), x); };
            float cz = std::pow(std::max(std::cos(t), 0.f), .55f);
            Vec3 q{.29f * sq(std::cos(a), .62f) * cz, .175f * sq(std::sin(a), .7f) * cz, .075f * sq(std::sin(t), .85f)};
            float pinch = smoothstep(.2f, .29f, std::abs(q.x));
            q.z *= 1 - .45f * pinch;
            q.z += .012f * gradient_noise(q * 11) + .004f * std::sin(q.x * 60) * pinch;
            q.y += .01f * gradient_noise(q * 9 + Vec3(4));
            return q;
        }, [](Vec3 q, Vec3, SurfaceAttrs &) {
            float weave = .5f + .5f * std::sin(q.x * 330) * std::sin(q.y * 330);
            return tone({.25f, .195f, .118f, .37f}, .9f + .22f * gradient_noise(q * 14) + .08f * weave);
        }, true));
        size_t id = repeat(std::move(p));
        float x0 = .5f * run + .3f;
        for (int row = 0; row < 3; row++)
            for (int i = 0; i < 5 - row; i++) {
                Rng q(seed.child("bag", row * 10 + i));
                float yaw = kHalfPi + q.range(-.12f, .12f), jog = q.range(-.03f, .03f), roll = q.range(-.06f, .06f);
                out.instances[id].add(at(x0 + jog, (i - .5f * (4 - row)) * .56f, .045f + .128f * row) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll), vary(q, .16f));
            }
    }

    float spoil(float x, float y) const {
        float ax = std::max(0.f, std::abs(x) - .5f * run), ay = std::max(0.f, std::abs(y) - .5f * low_d);
        float d = std::hypot(ax, ay), n = fbm(phase + Vec3{x, y, 0} * .9f, 4);
        return .115f * std::exp(-d / (.24f + .16f * n)) * (.65f + 1.1f * saturate(.5f + n));
    }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float rut = 0;
        for (float w : {3.35f, 5.05f}) rut += gauss(y - w - .14f * std::sin(x * .3f), .2f);
        return .004f + .028f * fbm(phase + p * .6f, 4) + .012f * fbm(phase + p * 4, 3) + spoil(x, y) - .035f * rut;
    }
    void site() {
        const Vec4 far = builtin(B::SierraSoil);
        float hx = .5f * run + 11, hy = 14;
        auto fade = [&](Vec3 p) { return 1 - smoothstep(.6f, .97f, std::hypot(p.x / hx, p.y / hy) + .25f * fbm(phase + p * .3f, 3)); };
        keep("Graded gravel", patch(int(2 * hx / .15f), int(2 * hy / .15f), dirt, yard, [&](float u, float v) {
            float x = lerpf(-hx, hx, u), y = lerpf(-hy, hy, v), in = std::min(hx - std::abs(x), hy - std::abs(y));
            return Vec3{x, y, lerpf(-.1f, ground(x, y), smoothstep(0, 5, in))};
        }, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float rut = gauss(p.y - 3.35f - .14f * std::sin(p.x * .3f), .24f) + gauss(p.y - 5.05f - .14f * std::sin(p.x * .3f), .24f);
            Vec4 c = aggregate(p, {.155f, .122f, .084f, .2f});
            c = mix(c, {.2f, .155f, .102f, .25f}, saturate(.6f * rut * (.7f + fbm(phase + p * 2, 3))));
            c = mix(c, {.225f, .172f, .112f, .29f}, saturate(9 * spoil(p.x, p.y)));
            return mix(far, c, fade(p));
        }));
        stones(spill, mat_id(B::SierraGranite), {-hx, -hy}, {hx, hy}, 15000, .043f, [&](Vec3 &p, float &s) {
            float toe = spoil(p.x, p.y);
            if (std::abs(p.x) < .5f * run + .02f && std::abs(p.y) < .5f * low_d + .02f) return 0.f;
            p.z = ground(p.x, p.y) + .1f * s;
            return saturate(.25f + 7 * toe + .5f * gradient_noise(phase + p * .8f)) * fade(p);
        });
        // Coarse stones showing on the crowned fill.
        size_t first = out.instances.size() - 6;
        for (int tier : {0, 1})
            for (auto &c : tier ? upper : lower)
                for (int i = 0; i < 90; i++) {
                    Rng q(c.key.child("chip", i));
                    float x = q.range(-.5f, .5f) * c.w * .95f, y = q.range(-.5f, .5f) * c.d * .95f, t = q.uniform();
                    float s = .008f + .032f * t * t * t, yaw = q.range(0, kTwoPi);
                    int kind = q.range_int(0, 5);
                    if (!tier && std::abs(y) < .5f * up_d + .03f) continue;
                    out.instances[first + kind].add(Mat4::translation(c.origin + Vec3{x, y + c.lean * c.h, mound(c, x, y) + .2f * s}) * Mat4::rotation_z(yaw) * Mat4::scale(s), vary(q, .3f));
                }
        turf(weeds, {-hx, -hy}, {hx, hy}, 5, .15f, [&](Vec3 &p, float &s) {
            float toe = std::max(std::abs(p.x) - .5f * run, std::abs(p.y) - .5f * low_d);
            p.z = ground(p.x, p.y);
            if (toe < .06f) return 0.f;
            s *= .8f;
            float lee = gauss(toe - .2f, .3f) * (p.y < 0 ? .5f : .22f);
            return saturate(lee + .3f * (fbm(phase + p * .55f, 3) - .12f)) * (.55f + env.moisture);
        });
    }

    void build() {
        out.meshes.emplace_back().name = "Geotextile liners";
        out.meshes.emplace_back().name = "Crowned cell fill";
        const char *names[] = {"Weldmesh panels", "Coil hinges and pins", "Concertina core wire"};
        for (int i = 0; i < 3; i++) {
            auto &c = out.curves.emplace_back();
            c.name = names[i];
            c.type = CurveSet::CurveType::RoundBSpline;
            c.material = i == 2 ? tape : weld;
            c.part = i == 0 ? mesh : i == 1 ? hinge : razor;
        }
        out.curves.reserve(16);
        grade({-.5f * run - 12, -15}, {.5f * run + 12, 15}, -.075f, 10);
        lay_out();
        for (int i = 0; i < int(lower.size()); i++) {
            basket(lower[i], i == 0, i + 1 == int(lower.size()), false);
            soil(lower[i]);
        }
        for (int i = 0; i < int(upper.size()); i++) {
            basket(upper[i], i == 0, i + 1 == int(upper.size()), true);
            soil(upper[i]);
        }
        obstacle();
        sandbags();
        out.bounds = geom_ops::compute_asset_bounds(out);
        site();
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.slope_deg = .2f;
        h.relief_amplitude = .12f;
        h.patch_radius = 34;
        h.accent_radius = 5;
        h.scatter_grass = false;
        h.grass_density = 0;
        h.preferred_target_z = 1.35f;
        h.preferred_camera_dist = 15;
        out.estimated_mass_kg = run * (low_d * low_h + up_d * up_h) * 1750;
        finish(.5f);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Bastion(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("hesco_bastion_barrier_wall", "structure.defense",
                    "Two-tier earth-filled welded mesh and geotextile bastion wall crowned with concertina razor wire",
                    generate_asset)
