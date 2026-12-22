#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;

template <class T> T mix(T a, T b, float t) {
    return a * (1 - t) + b * t;
}

// Accumulates one named mesh. Every primitive is authored in the current frame.
struct Kit {
    Mesh mesh;
    PartId part;
    Mat4 frame{};

    Kit(const char* name, PartId id) : part(id) {
        mesh.name = name;
        mesh.default_part = id;
    }
    void add(Mesh m, const Mat4& xf = {}, float jitter = 0) {
        m.default_part = part;
        geom_ops::append_mesh(mesh, m, frame * xf, jitter);
    }
    void box(Vec3 center, Vec3 size, Mat mat, float bevel = .003f, const Mat4& rot = {}, float jitter = 0) {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(center) * rot, jitter);
    }
    static Mat4 along(Vec3 p, Vec3 q) {
        Basis b = Basis::from_normal(q - p);
        return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
    }
    // Box beam between two points with its section's second axis nearest `side`.
    void beam(Vec3 p, Vec3 q, float w, float h, Mat mat, Vec3 side = {0, 0, 1}, float bevel = .002f) {
        Vec3 x = normalize(q - p), y = normalize(cross(side, x)), z = cross(x, y);
        add(geom_ops::make_beveled_box({length(q - p) * .5f, w * .5f, h * .5f}, bevel, mat, part),
            Mat4::from_basis(x, y, z, (p + q) * .5f));
    }
    void rod(Vec3 p, Vec3 q, float r0, float r1, Mat mat, int n = 12) {
        add(geom_ops::make_cylinder(r0, r1, length(q - p), n, 1, mat, part), along(p, q));
    }
    void tube(const std::vector<Vec3>& path, float r, Mat mat, int n = 10, int steps = 4) {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) {
            float a = kTwoPi * i / n;
            ring.push_back({r * std::cos(a), r * std::sin(a)});
        }
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2(1)});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
    // Revolve (radius, z) points about +Z. Corners sharper than ~35 degrees keep a hard edge.
    void lathe(const std::vector<Vec2>& prof, int n, Mat mat, const Mat4& xf = {}) {
        Mesh m;
        m.default_material = mat;
        auto dir = [&](size_t i) {
            Vec2 d = prof[i + 1] - prof[i];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        for (size_t s = 0; s + 1 < prof.size(); ++s) {
            Vec2 own = dir(s);
            for (int end = 0; end < 2; ++end) {
                Vec2 nrm = own;
                if (end ? s + 2 < prof.size() : s > 0) {
                    Vec2 other = dir(end ? s + 1 : s - 1);
                    if (dot(own, other) > .82f) nrm = own + other;
                }
                Vec2 p = prof[s + end];
                for (int i = 0; i <= n; ++i) {
                    float a = i == n ? 0 : kTwoPi * i / n;
                    m.positions.push_back({p.x * std::cos(a), p.x * std::sin(a), p.y});
                    m.normals.push_back(normalize(Vec3{nrm.x * std::cos(a), nrm.x * std::sin(a), nrm.y}));
                    m.uvs.push_back({float(i) / n, float(s + end)});
                }
            }
            uint32_t base = m.positions.size() - 2 * (n + 1);
            for (int i = 0; i < n; ++i) {
                uint32_t a = base + i, d = a + n + 1;
                if (prof[s].x > 0) m.indices.insert(m.indices.end(), {a, a + 1, d + 1});
                if (prof[s + 1].x > 0) m.indices.insert(m.indices.end(), {a, d + 1, d});
            }
        }
        add(std::move(m), xf);
    }
    template <class F> void sheet(int nu, int nv, Mat mat, F point, bool flip = false) {
        Mesh m;
        m.default_material = mat;
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + nu + 1, c = d + 1;
                Vec2 uv{float(i) / nu, float(j) / nv};
                m.positions.push_back(point(uv.x, uv.y));
                m.uvs.push_back(uv);
                if (i == nu || j == nv) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        add(std::move(m));
    }
    void polygon(const std::vector<Vec3>& p, Mat mat) {
        if (p.size() < 3) return;
        Mesh m;
        m.default_material = mat;
        m.positions = p;
        for (uint32_t i = 2; i < p.size(); ++i) m.indices.insert(m.indices.end(), {0, i - 1, i});
        add(std::move(m));
    }

    // Stroke lettering on a 4 x 6 cell. `gap` opens long strokes at one end, as the bridges of a cut stencil do.
    static std::vector<std::vector<Vec2>> glyph(char c) {
        switch (c) {
        case 'A': return {{{0, 0}, {0, 4}, {2, 6}, {4, 4}, {4, 0}}, {{0, 2.4f}, {4, 2.4f}}};
        case 'B': return {{{0, 0}, {0, 6}, {3, 6}, {4, 5}, {4, 4}, {3, 3}, {0, 3}}, {{3, 3}, {4, 2}, {4, 1}, {3, 0}, {0, 0}}};
        case 'C': return {{{4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 1}, {1, 0}, {3, 0}, {4, 1}}};
        case 'D': return {{{0, 0}, {0, 6}, {2.6f, 6}, {4, 4.6f}, {4, 1.4f}, {2.6f, 0}, {0, 0}}};
        case 'E': return {{{4, 0}, {0, 0}, {0, 6}, {4, 6}}, {{0, 3}, {3.2f, 3}}};
        case 'G': return {{{4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 2.8f}, {2.2f, 2.8f}}};
        case 'H': return {{{0, 0}, {0, 6}}, {{4, 0}, {4, 6}}, {{0, 3}, {4, 3}}};
        case 'I': return {{{2, 0}, {2, 6}}};
        case 'K': return {{{0, 0}, {0, 6}}, {{4, 6}, {.3f, 2.6f}}, {{1.4f, 3.6f}, {4, 0}}};
        case 'L': return {{{0, 6}, {0, 0}, {4, 0}}};
        case 'M': return {{{0, 0}, {0, 6}, {2, 3}, {4, 6}, {4, 0}}};
        case 'N': return {{{0, 0}, {0, 6}, {4, 0}, {4, 6}}};
        case 'O': case '0': return {{{1, 0}, {3, 0}, {4, 1}, {4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 1}, {1, 0}}};
        case 'P': return {{{0, 0}, {0, 6}, {3, 6}, {4, 5}, {4, 3.6f}, {3, 2.6f}, {0, 2.6f}}};
        case 'R': return {{{0, 0}, {0, 6}, {3, 6}, {4, 5}, {4, 4}, {3, 3}, {0, 3}}, {{2, 3}, {4, 0}}};
        case 'S': case '5': return {{{4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 4}, {1, 3}, {3, 3}, {4, 2}, {4, 1}, {3, 0}, {1, 0}, {0, 1}}};
        case 'T': return {{{2, 0}, {2, 6}}, {{0, 6}, {4, 6}}};
        case 'U': return {{{0, 6}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 6}}};
        case 'V': return {{{0, 6}, {2, 0}, {4, 6}}};
        case 'W': return {{{0, 6}, {.9f, 0}, {2, 4}, {3.1f, 0}, {4, 6}}};
        case 'X': return {{{0, 0}, {4, 6}}, {{0, 6}, {4, 0}}};
        case 'Y': return {{{0, 6}, {2, 3}, {4, 6}}, {{2, 3}, {2, 0}}};
        case '1': return {{{1, 5}, {2, 6}, {2, 0}}};
        case '2': return {{{0, 5}, {1, 6}, {3, 6}, {4, 5}, {4, 4}, {0, 0}, {4, 0}}};
        case '3': return {{{0, 5}, {1, 6}, {3, 6}, {4, 5}, {4, 4}, {3, 3}, {1.4f, 3}}, {{3, 3}, {4, 2}, {4, 1}, {3, 0}, {1, 0}, {0, 1}}};
        case '4': return {{{3, 0}, {3, 6}, {0, 2}, {4, 2}}};
        case '6': return {{{4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 2.3f}, {3, 3.3f}, {0, 3.3f}}};
        case '7': return {{{0, 6}, {4, 6}, {1.4f, 0}}};
        case '8': return {{{1, 3}, {0, 4}, {0, 5}, {1, 6}, {3, 6}, {4, 5}, {4, 4}, {3, 3}, {1, 3}, {0, 2}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 2}, {3, 3}}};
        case '9': return {{{0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 3.7f}, {1, 2.7f}, {4, 2.7f}}};
        case '%': return {{{0, 0}, {4, 6}}, {{0, 6}, {1.3f, 6}, {1.3f, 4.6f}, {0, 4.6f}, {0, 6}}, {{2.7f, 0}, {4, 0}, {4, 1.4f}, {2.7f, 1.4f}, {2.7f, 0}}};
        case '-': return {{{.6f, 3}, {3.4f, 3}}};
        default: return {};
        }
    }
    static float text_width(std::string_view s, float height) { return (s.size() * 5.4f - 1.4f) * height / 6; }
    // `place(x, y)` maps lettering metres, centred on the origin, onto the printed surface.
    template <class F> void text(std::string_view s, float height, float weight, Mat mat, F place, float gap = 0) {
        float unit = height / 6, left = -.5f * text_width(s, height);
        for (size_t k = 0; k < s.size(); ++k)
            for (const auto& line : glyph(s[k]))
                for (size_t i = 1; i < line.size(); ++i) {
                    Vec2 a = line[i - 1] * unit, b = line[i] * unit;
                    Vec2 d = (b - a) / length(b - a), side = Vec2{-d.y, d.x} * (weight * .5f);
                    float ext = weight * .42f, start = gap > 0 && length(b - a) > 3.5f * unit ? -gap : ext;
                    a = a - d * start + Vec2{left + 5.4f * unit * k, -.5f * height};
                    b = b + d * ext + Vec2{left + 5.4f * unit * k, -.5f * height};
                    int n = std::max(1, int(length(b - a) / std::max(.012f, height * .2f)));
                    sheet(n, 1, mat, [&](float u, float v) {
                        Vec2 p = a + (b - a) * u + side * (2 * v - 1);
                        return place(p.x, p.y);
                    });
                }
    }

    // Filled woven sack resting on z = 0, long axis X, with a gathered and tied neck.
    void sandbag(Seed key, Mat mat, Mat cord) {
        Vec3 off = Rng(key).unit_sphere() * 19;
        const float L = .29f, W = .165f, H = .125f;
        sheet(56, 40, mat, [&](float u, float v) {
            float a = kTwoPi * (u == 1 ? 0 : u), s = 2 * v - 1;
            float width = W * std::pow(std::max(0.f, 1 - std::pow(std::abs(s), 4.2f)), .42f);
            float height = H * std::pow(std::max(0.f, 1 - std::pow(std::abs(s), 3.f)), .5f);
            float c = std::cos(a), q = std::sin(a);
            Vec3 p{L * s, width * std::copysign(std::pow(std::abs(c), .72f), c), 0};
            p.z = height * (.42f + (q > 0 ? .58f * std::pow(q, .8f) : -.42f * std::pow(-q, .35f)));
            p.z *= 1 + .22f * gradient_noise(p * 7 + off);
            float pucker = smoothstep(.55f, 1, std::abs(s));
            p.y *= 1 + .1f * pucker * std::sin(9 * a);
            p.z = std::max(-.004f, p.z + .012f * fbm(p * 15 + off, 3) * (q > -.2f) + .006f * pucker * std::sin(13 * a));
            return p;
        });
        rod({L - .012f, 0, .055f}, {L + .012f, 0, .058f}, .017f, .017f, cord, 14);
        sheet(30, 5, mat, [&](float u, float v) {
            float a = kTwoPi * (u == 1 ? 0 : u), r = .014f + v * (.03f + .012f * std::sin(5 * a));
            return Vec3{L + .005f + .07f * v, r * std::cos(a), std::max(.002f, .056f + .55f * r * std::sin(a) - .04f * v)};
        });
    }

    // Bake per-vertex colour (linear RGB + 850 nm) from each face's own base material.
    template <class F> void paint(const MaterialLibrary& library, F colour) {
        mesh.albedo_blend = 1;
        mesh.vertex_albedo.assign(mesh.positions.size(), {});
        for (size_t f = 0; f < mesh.triangle_count(); ++f) {
            Mat id = mesh.face_materials[f];
            const auto& base = library.get(id).reflectance;
            Vec4 c{base.to_linear_srgb(), base.nir_850nm()};
            for (int j = 0; j < 3; ++j) {
                uint32_t v = mesh.indices[3 * f + j];
                mesh.vertex_albedo[v] = colour(mesh.positions[v], id, c);
            }
        }
    }
};

struct WorkZone {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float span; // Closure width across the lanes
    float grime = saturate(.3f * env.age + .7f * env.weathering);
    Vec3 offset = Rng(seed.child("relief")).unit_sphere() * 37;

    PartId cone = out.register_part("Traffic cone", "traffic.cone");
    PartId barrier = out.register_part("Type III barricade", "traffic.barricade");
    PartId beacon = out.register_part("Amber warning beacon", "traffic.beacon");
    PartId ballast = out.register_part("Sandbag ballast", "traffic.ballast");
    PartId sign = out.register_part("Roll-up warning sign", "traffic.sign");
    PartId trailer = out.register_part("Arrow board trailer", "traffic.arrow_board");
    PartId solar = out.register_part("Solar charging panel", "traffic.solar_panel");
    PartId tire = out.register_part("Trailer wheel", "vehicle.tire");
    PartId road = out.register_part("Patched asphalt", "road.asphalt");
    PartId paint = out.register_part("Lane marking", "road.marking");

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = mix(rgb, Vec3{.13f, .11f, .085f}, .6f);
        m.roughness = rough;
        m.roughness_variation = .06f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.moisture_darkening = .12f;
        if (metal > .5f) m.mat_class = MaterialClass::Conductor;
        return out.custom_materials.register_material(m);
    }
    Mat orange = finish("fluorescent_orange_pvc", {.72f, .098f, .012f}, .66f, .48f, 0, .08f);
    Mat collar = finish("prismatic_silver_sheeting", {.55f, .56f, .56f}, .6f, .34f, .12f, .35f);
    Mat rubber = finish("recycled_rubber", {.021f, .02f, .019f}, .03f, .86f);
    Mat sheet_orange = finish("retroreflective_orange", {.7f, .105f, .01f}, .64f, .36f, 0, .3f);
    Mat sheet_white = finish("retroreflective_white", {.6f, .6f, .58f}, .62f, .36f, 0, .3f);
    Mat plank = finish("hollow_plastic_rail", {.56f, .56f, .53f}, .6f, .55f);
    Mat steel = finish("galvanized_tube", {.3f, .31f, .315f}, .34f, .5f, .7f);
    Mat hole = finish("punched_hole", {.012f, .012f, .012f}, .015f, .95f);
    Mat amber = finish("amber_lens", {.8f, .3f, .01f}, .62f, .16f, 0, .8f);
    Mat lit = finish("lit_amber_lamp", {.95f, .62f, .12f}, .75f, .3f, 0, .4f);
    Mat unlit = finish("smoked_lamp", {.1f, .055f, .015f}, .12f, .18f, 0, .6f);
    Mat black = finish("black_polymer", {.02f, .02f, .021f}, .035f, .6f);
    Mat board = finish("matte_black_board", {.014f, .014f, .015f}, .02f, .82f);
    Mat ink = finish("sign_black", {.016f, .016f, .017f}, .03f, .55f);
    Mat vinyl = finish("rollup_mesh_orange", {.74f, .115f, .012f}, .68f, .56f, 0, .1f);
    Mat enamel = finish("trailer_orange_enamel", {.62f, .115f, .012f}, .6f, .38f, 0, .45f);
    Mat cell = finish("solar_cells", {.011f, .016f, .036f}, .05f, .16f, 0, .75f);
    Mat finger = finish("cell_busbar", {.3f, .31f, .33f}, .36f, .4f, .6f);
    Mat frame = finish("anodized_frame", {.42f, .43f, .44f}, .48f, .4f, .8f);
    Mat rust = finish("edge_rust", {.15f, .058f, .023f}, .19f, .9f);
    Mat red = finish("tail_lamp", {.4f, .01f, .008f}, .4f, .2f, 0, .7f);
    Mat sack = [&] {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = "woven_sandbag";
        m.reflectance = Spectrum12::from_rgb_and_nir({.3f, .255f, .18f}, .4f);
        m.weathering_tint = {.15f, .12f, .08f};
        m.bump_scale = 150;
        m.roughness = .93f;
        return out.custom_materials.register_material(m);
    }();
    Mat asphalt = [&] {
        auto m = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = "patched_asphalt";
        return out.custom_materials.register_material(m);
    }();
    Mat fresh = [&] {
        auto m = out.custom_materials.get(asphalt);
        m.name = "new_patch_mix";
        m.reflectance = Spectrum12::from_rgb_and_nir({.017f, .0168f, .0165f}, .024f);
        m.roughness = .97f;
        m.ior = 1.3f; // Open-graded surface: sky reflection is trapped between the coated stones
        return out.custom_materials.register_material(m);
    }();
    Mat sealant = [&] {
        auto m = out.custom_materials.get(finish("crack_filler_base", {.01f, .0099f, .0097f}, .015f, .7f));
        m.name = "bituminous_sealant";
        m.ior = 1.32f;
        return out.custom_materials.register_material(m);
    }();
    Mat thermoplastic = [&] {
        auto m = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = "worn_lane_paint";
        m.bump_strength = .12f;
        m.roughness = .7f;
        return out.custom_materials.register_material(m);
    }();

    uint32_t prototype(std::vector<Kit> kits) {
        Prototype p;
        p.name = kits.front().mesh.name;
        for (auto& k : kits) p.meshes.push_back(std::move(k.mesh));
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }
    void place(uint32_t id, const Mat4& xf, InstanceState st = {}) { out.instances[id].add(xf, st); }

    // Alternating diagonal sheeting clipped to a rail centred on the current origin (X wide, Z tall, +Y face).
    void stripes(Kit& k, float w, float h, float y, float dir, float face) {
        const float pitch = .152f * 1.41421356f;
        const float eps = face * .0009f;
        for (int i = -40; i < 40; ++i) {
            float s = i * pitch;
            std::vector<Vec2> poly{{s, -.5f * h}, {s + pitch, -.5f * h}, {s + pitch + dir * h, .5f * h}, {s + dir * h, .5f * h}};
            for (float side : {-1.f, 1.f}) {
                std::vector<Vec2> kept;
                for (size_t j = 0; j < poly.size(); ++j) {
                    Vec2 a = poly[j], b = poly[(j + 1) % poly.size()];
                    float da = .5f * w - side * a.x, db = .5f * w - side * b.x;
                    if (da >= 0) kept.push_back(a);
                    if ((da < 0) != (db < 0)) kept.push_back(a + (b - a) * (da / (da - db)));
                }
                poly = kept;
            }
            if (poly.size() < 3) continue;
            std::vector<Vec3> p;
            for (Vec2 q : poly) p.push_back({q.x, y + eps, q.y});
            if (face > 0) std::reverse(p.begin(), p.end());
            k.polygon(p, i % 2 ? sheet_white : sheet_orange);
        }
    }

    void cones() {
        std::vector<uint32_t> kinds;
        for (int v = 0; v < 3; ++v) {
            Rng r(seed.child("cone", v));
            Kit k("Traffic cone", cone);
            // Moulded rubber base: chamfered square with clipped corners and a stepped collar.
            k.box({0, 0, .019f}, {.37f, .37f, .038f}, rubber, .012f);
            k.box({0, 0, .044f}, {.31f, .31f, .016f}, rubber, .007f);
            for (int i = 0; i < 4; ++i) {
                float a = i * kHalfPi;
                k.box({.165f * std::cos(a), .165f * std::sin(a), .012f}, {.06f, .06f, .024f}, rubber, .008f, Mat4::rotation_z(a));
            }
            const float top = .915f;
            auto radius = [&](float z) { return lerpf(.136f, .0295f, (z - .05f) / (top - .05f)); };
            auto band = [&](float z0, float z1, float lift) {
                std::vector<Vec2> prof;
                int n = std::max(2, int((z1 - z0) / .02f));
                if (lift > 0) prof.push_back({radius(z0), z0});
                for (int i = 0; i <= n; ++i) prof.push_back({radius(lerpf(z0, z1, float(i) / n)) + lift, lerpf(z0, z1, float(i) / n)});
                if (lift > 0) prof.push_back({radius(z1), z1});
                k.lathe(prof, 56, lift > 0 ? collar : orange);
            };
            k.lathe({{.152f, .05f}, {.15f, .058f}, {.138f, .066f}}, 56, orange);
            band(.06f, top - .012f, 0);
            band(.47f, .622f, .0011f);
            band(.67f, .772f, .0011f);
            k.lathe({{radius(top - .012f), top - .012f}, {.031f, top - .006f}, {.0305f, top}, {.026f, top + .001f}, {.0245f, top - .008f}, {.029f, top - .12f}}, 40, orange);
            // PVC takes a set: long soft bends and a dent rather than a perfect frustum.
            float bend = r.range(-.02f, .02f), dent = r.uniform() * kTwoPi, deep = r.range(.004f, .013f);
            for (Vec3& p : k.mesh.positions) {
                if (p.z < .07f) continue;
                float t = (p.z - .07f) / top, a = std::atan2(p.y, p.x) - dent;
                float in = deep * std::exp(-std::pow((p.z - .33f) / .13f, 2.f)) * std::max(0.f, std::cos(a));
                p = p - Vec3{std::cos(dent), std::sin(dent), 0} * in + Vec3{bend * t * t, 0, 0};
            }
            // Traffic film: road splash at the skirt, tyre scuffs and hand grime at the grip.
            k.paint(out.custom_materials, [&](Vec3 p, Mat id, Vec4 c) {
                Vec3 q = p * Vec3{9, 9, 3.2f} + offset + Vec3(float(v) * 5);
                float splash = .75f * (1 - smoothstep(.05f, .36f, p.z + .13f * gradient_noise(q)));
                float scuff = smoothstep(.2f, .5f, fbm(q * 1.4f, 4)) * .65f;
                float grip = .35f * smoothstep(.8f, .91f, p.z);
                float dirt = saturate(grime * (splash + scuff + grip) * (id == rubber ? .5f : 1));
                return mix(c, id == rubber ? Vec4{.13f, .12f, .1f, .16f} : Vec4{.085f, .07f, .055f, .11f}, dirt * .72f);
            });
            kinds.push_back(prototype({std::move(k)}));
        }
        // A tapering run shifts traffic toward the open side, then turns along the closed lane.
        for (int i = 0; i < 10; ++i) {
            Rng r(seed.child("station", i));
            float t = i / 9.f;
            float x = lerpf(-.5f * span + .3f, .5f * span - .3f, t), y = .22f + 1.5f * smoothstep(.05f, .95f, t);
            x += r.normal(0, .07f);
            y += r.normal(0, .06f);
            float yaw = r.range(-.5f, .5f), tone = r.range(.84f, 1.06f);
            InstanceState st;
            st.tint_scale = {tone, tone, tone};
            st.weathering = r.range(0, .3f);
            Mat4 xf = Mat4::translation({x, y, crown(x, y) - .001f}) * Mat4::rotation_z(yaw);
            if (r.uniform() < env.wind_damage * .8f)
                xf = Mat4::translation({x, y, crown(x, y) + .035f}) * Mat4::rotation_z(yaw * 5) * Mat4::rotation_x(1.443f) * Mat4::translation({0, .15f, 0});
            place(kinds[r.range_int(0, 2)], xf, st);
        }
    }

    uint32_t bag[2]{};
    void barricades() {
        Kit k("Type III barricade", barrier);
        const float w = 1.83f;
        for (int i = 0; i < 3; ++i) {
            Mat4 rail = Mat4::translation({0, 0, .5f + i * .46f});
            Mat4 old = k.frame;
            k.frame = rail;
            k.box({0, .045f, 0}, {w, .024f, .204f}, plank, .006f);
            for (float s : {-1.f, 1.f}) {
                // Sheeting stops just short of the extruded edge; end caps close the hollow core.
                stripes(k, w - .012f, .19f, .045f + s * .012f, 1, s);
                k.box({s * .5f * w, .045f, 0}, {.008f, .026f, .206f}, black, .002f);
            }
            k.frame = old;
        }
        for (float s : {-1.f, 1.f}) {
            float x = s * .66f;
            // Perforated square tube upright in a welded foot socket, A-braced in side view
            k.box({x, .011f, .79f}, {.044f, .044f, 1.5f}, steel, .004f);
            for (int j = 0; j < 28; ++j)
                for (float f : {-1.f, 1.f}) {
                    k.lathe({{.0058f, 0}, {0, 0}}, 8, hole, Mat4::translation({x, .011f + f * .0223f, .16f + j * .0508f}) * Mat4::rotation_x(f * -kHalfPi));
                    k.lathe({{.0058f, 0}, {0, 0}}, 8, hole, Mat4::translation({x + f * .0223f, .011f, .16f + j * .0508f}) * Mat4::rotation_y(f * kHalfPi));
                }
            k.box({x, 0, .026f}, {.05f, 1.42f, .044f}, steel, .005f);
            for (float f : {-1.f, 1.f}) {
                k.box({x, f * .71f, .026f}, {.047f, .006f, .04f}, black, .002f);
                k.beam({x, f * .36f + .011f, .05f}, {x, .011f + f * .02f, .42f}, .034f, .005f, steel, {1, 0, 0}, .001f);
            }
            k.box({x, .011f, .1f}, {.056f, .056f, .13f}, steel, .003f);
            for (int i = 0; i < 3; ++i)
                for (float z : {-.05f, .05f}) {
                    k.rod({x, .035f, .5f + i * .46f + z}, {x, .064f, .5f + i * .46f + z}, .0095f, .0095f, steel, 6);
                    k.rod({x, -.02f, .5f + i * .46f + z}, {x, -.011f, .5f + i * .46f + z}, .0095f, .0095f, steel, 6);
                }
            k.box({x, .011f, 1.543f}, {.046f, .046f, .008f}, black, .003f);
        }
        uint32_t stand = prototype({std::move(k)});

        Kit b("Amber warning beacon", beacon);
        // Bidirectional battery light: 180 mm fresnel lens on a weatherproof case.
        b.box({0, 0, .055f}, {.17f, .085f, .11f}, black, .012f);
        b.box({0, 0, .113f}, {.15f, .07f, .008f}, black, .003f);
        b.rod({-.09f, 0, .03f}, {.1f, 0, .03f}, .007f, .007f, steel, 8);
        for (float f : {-1.f, 1.f}) {
            std::vector<Vec2> lens{{.099f, 0}, {.099f, .013f}, {.09f, .021f}};
            for (int i = 7; i >= 0; --i) {
                lens.push_back({.0115f * i + .004f, .021f + .017f * (1 - i / 8.f)});
                if (i) lens.push_back({.0115f * i, .0185f + .017f * (1 - i / 8.f)});
            }
            lens.push_back({0, .039f});
            b.lathe(lens, 40, amber, Mat4::translation({0, 0, .21f}) * Mat4::rotation_x(-f * kHalfPi));
            b.lathe({{.092f, 0}, {.105f, 0}, {.105f, .016f}, {.099f, .018f}, {.099f, 0}}, 40, black, Mat4::translation({0, 0, .21f}) * Mat4::rotation_x(-f * kHalfPi));
        }
        uint32_t lamp = prototype({std::move(b)});
        for (int v = 0; v < 2; ++v) {
            Kit s("Sandbag", ballast);
            s.sandbag(seed.child("sack", v), sack, black);
            bag[v] = prototype({std::move(s)});
        }

        const Vec3 at[3]{{-2.25f, -1.12f, .1f}, {.35f, -.98f, -.07f}, {2.95f, -1.13f, .05f}};
        for (int i = 0; i < 3; ++i) {
            Rng r(seed.child("barricade", i));
            float x = at[i].x * span / 12, y = at[i].y;
            float yaw = at[i].z + r.range(-.05f, .05f), tone = r.range(.9f, 1.05f);
            Mat4 xf = Mat4::translation({x, y, crown(x, y)}) * Mat4::rotation_z(yaw);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.weathering = r.range(0, .25f);
            place(stand, xf, st);
            for (float s : {-1.f, 1.f}) {
                place(lamp, xf * Mat4::translation({s * .66f, .011f, 1.545f}));
                for (float f : {-1.f, 1.f}) {
                    if (f > 0 && r.chance(.3f)) continue;
                    // Sacks slump across the skid, pinched up where the tube supports them.
                    float twist = r.range(-.25f, .25f), slide = r.range(.44f, .54f);
                    InstanceState sag;
                    sag.tint_scale = Vec3(r.range(.75f, 1.08f));
                    place(bag[r.range_int(0, 1)], xf * Mat4::translation({s * .66f, f * slide, .028f}) * Mat4::rotation_z(twist) * Mat4::scale({1, 1, 1.05f}), sag);
                }
            }
        }
    }

    void warning() {
        Vec3 spot{.5f * span - 1.15f, .85f, 0};
        spot.z = crown(spot.x, spot.y);
        Rng r(seed.child("sign"));
        Kit k("Roll-up diamond sign", sign);
        k.frame = Mat4::translation(spot) * Mat4::rotation_z(-.12f + r.range(-.05f, .05f));
        // Folding stand: four spring-loaded legs, mast and torsion spring.
        for (int i = 0; i < 4; ++i) {
            float a = kPi / 4 + i * kHalfPi + r.range(-.03f, .03f);
            Vec3 d{std::cos(a) * 1.15f, std::sin(a) * .85f, 0};
            k.beam(d * .07f + Vec3{0, 0, .27f}, d * .46f + Vec3{0, 0, .1f}, .03f, .03f, steel, {0, 0, 1}, .003f);
            k.beam(d * .42f + Vec3{0, 0, .118f}, d * .72f + Vec3{0, 0, .006f}, .024f, .024f, steel, {0, 0, 1}, .003f);
            k.box(d * .72f + Vec3{0, 0, .008f}, {.05f, .05f, .02f}, rubber, .005f);
        }
        k.box({0, 0, .28f}, {.12f, .1f, .09f}, steel, .008f);
        k.rod({0, 0, .3f}, {0, 0, .47f}, .013f, .013f, steel);
        for (float x : {-.03f, .03f}) {
            std::vector<Vec3> coil;
            for (int i = 0; i <= 72; ++i) {
                float a = i * kTwoPi / 9;
                coil.push_back({x + .018f * std::cos(a), .018f * std::sin(a), .32f + .13f * i / 72});
            }
            k.tube(coil, .0035f, steel, 6, 1);
        }
        k.box({0, 0, .5f}, {.1f, .05f, .07f}, black, .006f);
        const float half = .863f; // Half diagonal of a 48 inch sheet
        const Vec3 c{0, .028f, .5f + half};
        auto face = [&](float x, float z) {
            float d = (std::abs(x) + std::abs(z)) / half;
            float belly = .03f * (1 - d) * std::cos(2.4f * x) + .007f * gradient_noise(Vec3{x * 4, z * 4, 1} + offset);
            return c + Vec3{x, belly, z};
        };
        k.sheet(56, 56, vinyl, [&](float u, float v) {
            // Rounded corners keep the silhouette from ending in needle points.
            float a = 2 * u - 1, b = 2 * v - 1;
            float round = 1 - .035f * std::pow(std::abs(a * b), 9.f);
            return face(.5f * half * (a - b) * round, .5f * half * (a + b) * round);
        });
        auto on = [&](float lift) { return [&, lift](float x, float z) { return face(-x, z) + Vec3{0, lift, 0}; }; };
        auto print = on(.0016f);
        for (int i = 0; i < 4; ++i) {
            const Vec2 corner[4]{{0, 1}, {1, 0}, {0, -1}, {-1, 0}};
            Vec2 a = corner[i] * (half * .93f), b = corner[(i + 1) % 4] * (half * .93f);
            Vec2 ai = corner[i] * (half * .9f), bi = corner[(i + 1) % 4] * (half * .9f);
            k.sheet(24, 1, ink, [&](float u, float v) {
                Vec2 p = mix(mix(a, b, u), mix(ai, bi, u), v);
                return print(p.x, p.y);
            });
        }
        const char* words[3]{"ROAD", "WORK", "AHEAD"};
        for (int i = 0; i < 3; ++i)
            k.text(words[i], .2f, .036f, ink, [&](float x, float y) { return print(x, y + .27f * (1 - i)); });
        // Fiberglass cross ribs hold the sheet in tension from behind.
        for (int i = 0; i < 2; ++i) {
            std::vector<Vec3> rib;
            for (int j = 0; j <= 8; ++j) {
                float s = half * .985f * (j / 4.f - 1);
                rib.push_back(face(i ? s : 0, i ? 0 : s) - Vec3{0, .008f + .004f * i, 0});
            }
            k.tube(rib, .006f, black, 8, 2);
        }
        for (Vec2 e : {Vec2{0, 1}, Vec2{1, 0}, Vec2{0, -1}, Vec2{-1, 0}}) k.box(face(e.x * half * .955f, e.y * half * .955f), {.06f, .008f, .06f}, black, .002f, Mat4::rotation_y(kPi / 4));
        // Wind flags clipped to the upper edge
        for (float s : {-1.f, 1.f}) {
            Vec3 root = c + Vec3{s * .05f, 0, half - .01f}, tip = root + Vec3{s * .36f, -.02f, .5f};
            k.rod(root, tip, .006f, .005f, frame, 8);
            Vec3 along = normalize(tip - root);
            k.sheet(20, 16, vinyl, [&](float u, float v) {
                Vec3 p = tip - along * (.36f * (1 - v) + .01f);
                float wave = std::sin(6.5f * u + 2.4f * v + s) * .045f * u;
                return p + Vec3{.31f * u, wave, -.17f * u * u - .06f * u};
            });
        }
        out.meshes.push_back(std::move(k.mesh));
        for (int i = 0; i < 2; ++i) {
            float tone = r.range(.8f, 1);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            place(bag[i], Mat4::translation(spot + Vec3{i ? .46f : -.4f, i ? -.38f : -.36f, .035f}) * Mat4::rotation_z(i ? .8f : 2.4f), st);
        }
    }

    // Vertical-mast flashing arrow board: 1.83 x 0.91 m panel, 15 lamps in the sequential-chevron layout.
    void arrow() {
        Vec3 spot{-.5f * span + 1.65f, -1.18f, 0};
        spot.z = crown(spot.x, spot.y);
        Mat4 base = Mat4::translation(spot) * Mat4::rotation_z(.1f);
        Kit k("Arrow board trailer", trailer);
        k.frame = base;
        // Channel frame with crossmembers and an A-tongue toward -X.
        const float deck = .46f;
        for (float s : {-1.f, 1.f}) {
            k.beam({-.62f, s * .42f, deck}, {.72f, s * .42f, deck}, .05f, .09f, enamel, {0, 0, 1}, .005f);
            k.beam({-.6f, s * .42f, deck}, {-1.4f, s * .035f, deck}, .05f, .08f, enamel, {0, 0, 1}, .005f);
        }
        for (float x : {-.6f, -.1f, .35f, .72f}) k.beam({x, -.43f, deck}, {x, .43f, deck}, .05f, .08f, enamel, {0, 0, 1}, .005f);
        k.box({-1.47f, 0, deck}, {.2f, .07f, .06f}, steel, .006f);
        k.lathe({{0, .05f}, {.034f, .045f}, {.047f, .02f}, {.047f, -.012f}, {.036f, -.02f}, {.03f, -.02f}}, 20, steel, Mat4::translation({-1.57f, 0, deck + .012f}));
        // Tongue jack and four drop-leg stabilizers with cranks and pads
        auto jack = [&](Vec3 p, float top) {
            k.rod({p.x, p.y, .1f}, {p.x, p.y, top}, .03f, .03f, steel, 16);
            k.rod({p.x, p.y, .015f}, {p.x, p.y, .12f}, .022f, .022f, frame, 14);
            k.lathe({{0, -.002f}, {.085f, -.002f}, {.085f, .008f}, {.03f, .02f}, {0, .02f}}, 20, steel, Mat4::translation({p.x, p.y, 0}));
            k.rod({p.x, p.y, top}, {p.x, p.y, top + .03f}, .02f, .02f, black, 12);
            k.rod({p.x, p.y, top + .02f}, {p.x + .13f, p.y, top + .02f}, .006f, .006f, steel, 8);
            k.rod({p.x + .13f, p.y, top + .02f}, {p.x + .13f, p.y, top + .1f}, .011f, .011f, black, 10);
        };
        jack({-1.2f, .0f, 0}, .78f);
        for (float s : {-1.f, 1.f}) {
            k.beam({.66f, s * .4f, deck - .02f}, {.66f, s * .7f, deck - .02f}, .045f, .045f, steel, {0, 0, 1}, .004f);
            jack({.66f, s * .7f, 0}, .68f);
            k.beam({-.5f, s * .4f, deck - .02f}, {-.5f, s * .7f, deck - .02f}, .045f, .045f, steel, {0, 0, 1}, .004f);
            jack({-.5f, s * .7f, 0}, .68f);
        }
        k.rod({.1f, -.6f, .315f}, {.1f, .6f, .315f}, .028f, .028f, black, 14);
        for (float s : {-1.f, 1.f}) {
            for (int j = 0; j < 4; ++j) k.beam({-.24f + .03f * j, s * .47f, .4f - .014f * j}, {.44f - .03f * j, s * .47f, .4f - .014f * j}, .05f, .008f, black, {0, 0, 1}, .001f);
            // Rolled steel fender with its return lip
            k.sheet(28, 6, enamel, [&](float u, float v) {
                float a = kPi * (1.03f - 1.06f * u);
                float r = .372f + (v < .1f ? -.03f : 0);
                return Vec3{.1f + r * std::cos(a), s * (.74f - .24f * v), .33f + r * std::sin(a) * .98f};
            });
            k.box({.76f, s * .36f, deck}, {.016f, .15f, .06f}, red, .004f);
        }
        // Battery and controller cabinet
        k.box({.32f, 0, .7f}, {.66f, .62f, .4f}, enamel, .012f);
        k.box({.32f, 0, .908f}, {.69f, .65f, .02f}, enamel, .006f);
        for (float s : {-1.f, 1.f}) {
            k.box({.32f, s * .313f, .7f}, {.58f, .006f, .33f}, enamel, .003f);
            k.box({.32f, s * .322f, .76f}, {.05f, .018f, .08f}, black, .004f);
            for (int j = 0; j < 6; ++j) k.box({.52f, s * .318f, .58f + j * .018f}, {.12f, .005f, .006f}, black, .001f);
        }
        // Telescoping mast with winch
        k.box({-.24f, 0, 1.0f}, {.09f, .09f, 1.06f}, enamel, .006f);
        k.box({-.24f, 0, 1.62f}, {.07f, .07f, .74f}, frame, .005f);
        k.rod({-.31f, -.03f, 1.0f}, {-.31f, .03f, 1.0f}, .045f, .045f, steel, 18);
        k.rod({-.31f, .03f, 1.0f}, {-.31f, .1f, 1.0f}, .008f, .008f, steel, 8);
        k.rod({-.31f, 0, 1.03f}, {-.29f, 0, 1.94f}, .0025f, .0025f, steel, 6);
        for (float s : {-1.f, 1.f}) k.beam({-.24f, s * .04f, .92f}, {-.24f + .02f, s * .4f, .5f}, .035f, .035f, enamel, {1, 0, 0}, .003f);

        const float w = 1.83f, h = .915f, z = 1.86f, y = .075f;
        k.box({-.24f, y, z}, {w, .04f, h}, board, .006f);
        k.box({-.24f, y - .035f, z}, {w - .3f, .03f, .06f}, frame, .003f);
        for (float x : {-.7f, 0.f, .7f}) k.box({-.24f + x, y - .03f, z}, {.05f, .03f, h - .06f}, frame, .003f);
        for (float s : {-1.f, 1.f}) {
            k.box({-.24f, y + .003f, z + s * .5f * h}, {w + .02f, .05f, .016f}, frame, .003f);
            k.box({-.24f + s * .5f * w, y + .003f, z}, {.016f, .05f, h + .01f}, frame, .003f);
        }
        // Shaft row plus two nested arrow heads. The flashing-arrow phase points to the open side.
        std::vector<std::pair<Vec2, bool>> lamps;
        for (int i = 0; i < 7; ++i) lamps.push_back({{-.78f + .26f * i, 0}, true});
        for (float s : {-1.f, 1.f})
            for (int side : {-1, 1})
                for (int i = 1; i <= 2; ++i) lamps.push_back({{side * (.78f - .19f * i), s * .19f * i}, side < 0});
        for (auto [p, on] : lamps) {
            Mat4 xf = Mat4::translation({-.24f + p.x, y + .02f, z + p.y}) * Mat4::rotation_x(-kHalfPi);
            k.lathe({{.062f, 0}, {.062f, .012f}, {.054f, .014f}}, 28, black, xf);
            k.lathe({{.054f, .008f}, {.048f, .02f}, {.03f, .029f}, {0, .032f}}, 28, on ? lit : unlit, xf);
            // Upper half visor
            k.sheet(20, 3, black, [&](float u, float v) {
                float a = kPi * (u * 1.16f - .08f), r = .064f;
                float reach = .02f + v * (.035f + .055f * std::sin(clampf(a, 0, kPi)));
                return Vec3{-.24f + p.x + r * std::cos(a), y + .02f + reach, z + p.y + r * std::sin(a)};
            });
        }
        out.meshes.push_back(std::move(k.mesh));

        Kit s("Solar charging panel", solar);
        Mat4 tilt = Mat4::translation({-.24f, -.05f, z + .5f * h + .2f}) * Mat4::rotation_z(0) * Mat4::rotation_x(-.16f);
        s.frame = base;
        s.rod({-.24f, 0, z + .3f}, {-.24f, -.04f, z + .5f * h + .19f}, .025f, .025f, frame, 14);
        s.frame = base * tilt;
        const float pw = 1.5f, pd = .68f;
        s.box({0, 0, 0}, {pw, pd, .035f}, frame, .004f);
        s.box({0, 0, .0165f}, {pw - .05f, pd - .05f, .006f}, board, .001f);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 4; ++j) {
                Vec3 c{(i - 4) * .1585f, (j - 1.5f) * .155f, .0203f};
                s.box(c, {.153f, .15f, .0012f}, cell, .0003f, {}, .5f * gradient_noise(c * 31 + offset));
                for (float b : {-.045f, 0.f, .045f}) s.box(c + Vec3{0, b, .0009f}, {.153f, .0014f, .0004f}, finger, .0001f);
            }
        for (float x : {-.4f, .4f}) s.box({x, 0, -.03f}, {.04f, pd * .8f, .03f}, frame, .003f);
        out.meshes.push_back(std::move(s.mesh));

        Kit t("Trailer wheel", tire);
        // 13 inch bias trailer tyre with circumferential grooves
        std::vector<Vec2> prof{{.165f, -.062f}, {.178f, -.078f}, {.22f, -.088f}, {.262f, -.084f}, {.29f, -.07f}, {.3f, -.054f}};
        for (float g : {-.034f, 0.f, .034f}) prof.insert(prof.end(), {{.3025f, g - .006f}, {.295f, g - .004f}, {.295f, g + .004f}, {.3025f, g + .006f}});
        prof.insert(prof.end(), {{.3f, .054f}, {.29f, .07f}, {.262f, .084f}, {.22f, .088f}, {.178f, .078f}, {.165f, .062f}});
        t.lathe(prof, 72, rubber);
        t.lathe({{.13f, -.05f}, {.165f, -.066f}, {.173f, -.066f}, {.173f, .066f}, {.165f, .066f}, {.15f, .05f}, {.14f, .012f}, {.115f, .004f}, {.1f, .022f}, {.06f, .03f}, {.05f, .02f}, {.035f, .02f}, {.035f, .05f}, {.028f, .056f}, {0, .057f}}, 48, sheet_white);
        for (int i = 0; i < 5; ++i) {
            float a = i * kTwoPi / 5;
            t.rod({.075f * std::cos(a), .075f * std::sin(a), .02f}, {.075f * std::cos(a), .075f * std::sin(a), .042f}, .0105f, .0105f, steel, 6);
        }
        uint32_t wheel = prototype({std::move(t)});
        for (float side : {-1.f, 1.f})
            place(wheel, base * Mat4::translation({.1f, side * .62f, .2965f}) * Mat4::rotation_x(-side * kHalfPi) * Mat4::rotation_z(.4f + side));
    }

    float crown(float x, float y) const { return .004f + .0035f * gradient_noise(Vec3{x * .4f, y * .4f, 1} + offset); }
    // Signed distance to the saw-cut utility patch, positive inside.
    float inlay(float x, float y) const {
        auto rect = [](float px, float py, float hx, float hy) { return std::min(hx - std::abs(px), hy - std::abs(py)); };
        float a = rect(x - 2.7f, y + .25f, 1.75f, .95f), b = rect(x + 2.1f, y - .75f, 1.0f, .62f);
        return std::max(a, b);
    }
    float rim(float x, float y) const {
        float d = std::max(std::abs(x) - .5f * span, std::abs(y - .35f) - 2.45f) - .32f;
        return d + .7f * fbm(Vec3{x, y, 2} * .8f + offset, 4);
    }
    void pavement() {
        Kit k("Patched pavement", road);
        const float X = .5f * span + 1.3f, Y = 3.3f;
        std::vector<float> xs, ys;
        for (int i = 0; i <= 420; ++i) xs.push_back(lerpf(-X, X, i / 420.f));
        for (int i = 0; i <= 200; ++i) ys.push_back(lerpf(-Y, Y + .7f, i / 200.f));
        // Rows straddle each saw cut so its joint is drawn, not smeared over a grid cell.
        for (float e : {.95f, 4.45f, -3.1f, -1.1f})
            for (float d : {-.004f, .004f}) xs.push_back(e + d);
        for (float e : {-1.2f, .7f, .13f, 1.37f})
            for (float d : {-.004f, .004f}) ys.push_back(e + d);
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());
        Mesh m;
        m.default_material = asphalt;
        m.albedo_blend = 1;
        const auto& native = out.custom_materials.get(asphalt).reflectance;
        Vec4 base{native.to_linear_srgb(), native.nir_850nm()};
        for (size_t j = 0; j < ys.size(); ++j)
            for (size_t i = 0; i < xs.size(); ++i) {
                float x = xs[i], y = ys[j], cut = inlay(x, y), edge = rim(x, y);
                Vec3 p{x, y, crown(x, y) - .03f * smoothstep(0, .6f, edge)};
                if (cut > 0) p.z += .004f + .002f * gradient_noise(Vec3{x * 3, y * 3, 7} + offset);
                Vec4 c = mix(base, Vec4{.082f, .08f, .075f, .105f}, .8f * (1 - smoothstep(-.9f, .1f, edge)));
                float inside = 1 - smoothstep(-.5f, .1f, edge);
                // Braking marks left by drivers who met the closure late
                for (float track : {-3.9f, -2.35f, 2.05f, 3.55f}) {
                    float wobble = .05f * std::sin(y * 1.1f + track);
                    float tyre = 1 - smoothstep(.055f, .105f, std::abs(x - track - wobble));
                    float grab = smoothstep(-2.9f, -.4f, y) * (.55f + .6f * gradient_noise(Vec3{x * 22, y * 1.6f, track} + offset));
                    c = mix(c, base * .3f, saturate(tyre * grab * inside * .8f));
                }
                float dust = saturate(.5f * fbm(p * 1.1f + offset, 4) + .1f) * inside * grime;
                c = mix(c, Vec4{.2f, .165f, .125f, .24f}, .6f * dust);
                float drip = smoothstep(.3f, .62f, gradient_noise(Vec3{x * 1.7f, y * 1.3f, 9} + offset)) * inside;
                c = mix(c, base * .5f, .55f * drip);
                m.positions.push_back(p);
                m.vertex_albedo.push_back(c);
                if (i && j) {
                    uint32_t b = m.positions.size() - 1, a = b - xs.size();
                    m.indices.insert(m.indices.end(), {a - 1, a, b, a - 1, b, b - 1});
                }
            }
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            Vec3 q = (m.positions[m.indices[f]] + m.positions[m.indices[f + 1]] + m.positions[m.indices[f + 2]]) / 3;
            bool cut = inlay(q.x, q.y) > 0;
            m.face_materials.push_back(cut ? fresh : asphalt);
            if (!cut) continue;
            for (int j = 0; j < 3; ++j) {
                Vec3 p = m.positions[m.indices[f + j]];
                m.vertex_albedo[m.indices[f + j]] = Vec4{.017f, .0168f, .0165f, .024f} * (1 + .5f * fbm(p * 3 + offset, 3));
            }
        }
        k.add(std::move(m));
        out.meshes.push_back(std::move(k.mesh));

        // Hot-poured crack filler: overband along the patch joints and two wandering cracks.
        Kit s("Crack sealant", road);
        auto run = [&](std::vector<Vec2> path, float w, uint64_t id) {
            Vec3 o = offset + Vec3(float(id) * 3);
            for (size_t i = 1; i < path.size(); ++i) {
                Vec2 a = path[i - 1], b = path[i], d = (b - a) / length(b - a), n{-d.y, d.x};
                s.sheet(std::max(2, int(length(b - a) / .035f)), 2, sealant, [&](float u, float v) {
                    Vec2 p = a + (b - a) * u;
                    float q = w * (1 + .45f * gradient_noise(Vec3{p.x * 9, p.y * 9, v * 2} + o));
                    p = p + n * (q * (v - .5f));
                    return Vec3{p.x, p.y, crown(p.x, p.y) + (inlay(p.x, p.y) > 0 ? .0045f : .0015f) + (v == .5f ? .0035f : 0)};
                });
            }
        };
        auto box = [&](float cx, float cy, float hx, float hy, int id) {
            run({{cx - hx, cy - hy}, {cx + hx, cy - hy}, {cx + hx, cy + hy}, {cx - hx, cy + hy}, {cx - hx, cy - hy}}, .05f, id);
        };
        box(2.7f, -.25f, 1.75f, .95f, 0);
        box(-2.1f, .75f, 1, .62f, 1);
        for (int c = 0; c < 3; ++c) {
            Rng r(seed.child("crack", c));
            Vec2 p{(c - 1) * 4.1f - 1.2f, -2.1f};
            std::vector<Vec2> path{p};
            for (int i = 0; i < 26; ++i) {
                float dx = r.normal(0, .075f), dy = r.range(.12f, .2f);
                p = p + Vec2{dx, dy};
                path.push_back(p);
            }
            run(path, .038f, 2 + c);
        }
        out.meshes.push_back(std::move(s.mesh));

        // Broken lane lines (4 inch) run with traffic up to a 24 inch stop line facing the closure.
        Kit l("Lane line", paint);
        auto stripe = [&](Vec2 lo, Vec2 hi, int nx, int ny, float wear) {
            Mesh m;
            m.default_material = thermoplastic;
            m.albedo_blend = 1;
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    float x = lerpf(lo.x, hi.x, float(i) / nx), y = lerpf(lo.y, hi.y, float(j) / ny);
                    Vec3 p{x, y, crown(x, y) + .0022f};
                    if (inlay(x, y) > -.03f) p.z -= .012f;
                    float track = 0;
                    for (float w : {-3.9f, -2.35f, 2.05f, 3.55f}) track = std::max(track, std::exp(-std::pow((x - w) / .16f, 2.f)));
                    float worn = smoothstep(.02f, .34f, gradient_noise(p * 38 + offset) * .6f + fbm(p * 6 + offset, 3) + .3f * grime + .22f * track - wear);
                    m.positions.push_back(p);
                    m.vertex_albedo.push_back(mix(Vec4{.72f, .71f, .67f, .74f}, base, .92f * worn));
                    if (i && j) {
                        uint32_t b = m.positions.size() - 1, a = b - nx - 1;
                        m.indices.insert(m.indices.end(), {a - 1, a, b, a - 1, b, b - 1});
                    }
                }
            l.add(std::move(m));
        };
        for (float lane : {-1.8f, 1.8f}) stripe({lane - .0525f, -2.15f}, {lane + .0525f, 1.75f}, 14, 270, .14f);
        stripe({-.5f * span + .25f, 2.13f}, {.5f * span - .25f, 2.74f}, 520, 40, .3f);
        out.meshes.push_back(std::move(l.mesh));

        RockOptions o;
        o.subdivisions = 1;
        o.material = mat_id(B::GravelRoad);
        o.part = road;
        Prototype g;
        g.name = "Loose chip";
        g.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip"), Vec3(1), o));
        uint32_t chip = out.add_prototype(std::move(g));
        out.instances.push_back({chip, {}, {}});
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("grit", i));
            float x = r.range(-X + .6f, X - .6f), y = r.range(-Y + .6f, Y - .6f);
            // Ravelled chips collect along joints and out of the wheel paths.
            float near = std::exp(-std::abs(inlay(x, y)) * 7);
            if (!r.chance(.16f + .7f * near)) continue;
            float size = .0025f + .009f * std::pow(r.uniform(), 2.5f), yaw = r.uniform() * kTwoPi, tone = r.range(.4f, 1);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            place(chip, Mat4::translation({x, y, crown(x, y) + size * .4f + (inlay(x, y) > 0 ? .004f : 0)}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * .6f}), st);
        }
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "roadwork_barricade_cone_zone";
    out.category = "prop.road";
    WorkZone z{out, seed, env, clampf(params.get_float("length", 12), 9, 18)};
    z.cones();
    z.barricades();
    z.warning();
    z.arrow();
    z.pavement();

    CutoutVolume pad;
    pad.center = {0, .3f, 0};
    pad.half_extents = {.5f * z.span - .3f, 2.05f, 1};
    pad.target_z = -.035f;
    pad.blend_width = .5f;
    pad.surface_material = mat_id(B::AsphaltWeathered);
    out.cutouts.push_back(pad);

    auto& h = out.terrain_hint;
    h.patch_radius = 22;
    h.slope_deg = 0;
    h.relief_amplitude = .012f;
    h.ground_material = h.accent_material = mat_id(B::AsphaltWeathered);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 15;
    h.preferred_target_z = .9f;

    geom_ops::populate_surface_attrs(out);
    for (auto& m : out.meshes)
        if (m.default_part == z.road || m.default_part == z.paint)
            for (auto& a : m.attrs) a.curvature = a.drip_factor = 0;
    // Authoring leaves geometric growth slack in every buffer.
    auto trim = [](Mesh& m) {
        m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit(), m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.vertex_albedo.shrink_to_fit();
        m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
    };
    for (auto& m : out.meshes) trim(m);
    for (auto& p : out.prototypes)
        for (auto& m : p.meshes) trim(m);
    out.bounds = geom_ops::compute_asset_bounds(out);
    out.estimated_mass_kg = 1180;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("roadwork_barricade_cone_zone", "prop.road",
                    "Lane closure with ten reflective cones, three Type III barricades, roll-up sign and solar arrow board on patched asphalt",
                    generate_asset)
