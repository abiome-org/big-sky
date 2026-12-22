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

struct Wreck {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float reach_m; // Length of the fallen section
    float soot = saturate(env.burn_severity);
    Vec3 offset = Rng(seed.child("relief")).unit_sphere() * 41;

    PartId pole = out.register_part("Snapped creosote pole", "utility.pole");
    PartId stub = out.register_part("Embedded butt stump", "utility.pole_stump");
    PartId wood = out.register_part("Splintered heartwood", "utility.pole_fracture");
    PartId arm = out.register_part("Timber crossarm", "utility.crossarm");
    PartId iron = out.register_part("Braces and pole hardware", "utility.hardware");
    PartId ceramic = out.register_part("Pin insulators", "utility.insulator");
    PartId wire = out.register_part("Fallen conductors", "utility.conductor");
    PartId guy = out.register_part("Guy strand and guard", "utility.guy_wire");
    PartId tank = out.register_part("Pole-mount transformer", "utility.transformer");
    PartId earth = out.register_part("Gravel shoulder", "ground.gravel");
    PartId plants = out.register_part("Verge grass", "vegetation.grass");

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = mix(rgb, Vec3{.12f, .09f, .06f}, .55f);
        m.roughness = rough;
        m.roughness_variation = .06f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.moisture_darkening = .2f;
        if (metal > .5f) m.mat_class = MaterialClass::Conductor;
        return out.custom_materials.register_material(m);
    }
    Mat timber(const char* name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(finish(name, rgb, nir, .88f));
        m.name = std::string(name) + "_stock";
        m.moisture_darkening = .4f;
        m.combustibility = .72f;
        m.density_kg_m3 = 480;
        return out.custom_materials.register_material(m);
    }
    Mat creosote = timber("creosote_cedar", {.036f, .024f, .0165f}, .1f);
    Mat fresh = timber("fresh_heartwood", {.4f, .235f, .115f}, .5f);
    Mat pale = timber("pale_sapwood", {.52f, .37f, .21f}, .58f);
    Mat grey = timber("weathered_crossarm", {.105f, .087f, .068f}, .2f);
    Mat steel = finish("galvanized_hardware", {.27f, .275f, .27f}, .31f, .55f, .65f);
    Mat rust = finish("rusted_hardware", {.145f, .06f, .026f}, .19f, .88f, .1f);
    Mat glaze = finish("brown_glazed_porcelain", {.085f, .028f, .012f}, .12f, .16f, 0, .85f);
    Mat greyglaze = finish("grey_glazed_porcelain", {.36f, .37f, .37f}, .4f, .17f, 0, .8f);
    Mat bisque = finish("broken_porcelain_body", {.62f, .59f, .53f}, .66f, .8f);
    Mat aluminum = finish("oxidized_aluminum_strand", {.23f, .232f, .23f}, .29f, .62f, .55f);
    Mat strand = finish("steel_guy_strand", {.2f, .2f, .195f}, .24f, .58f, .6f);
    Mat guard = finish("yellow_guy_guard", {.62f, .4f, .02f}, .6f, .52f, 0, .1f);
    Mat enamel = finish("transformer_grey_enamel", {.33f, .355f, .35f}, .36f, .42f, 0, .35f);
    Mat ink = finish("stencil_ink", {.02f, .02f, .022f}, .03f, .7f);
    Mat gasket = finish("nitrile_gasket", {.018f, .018f, .018f}, .03f, .8f);
    Mat copper = finish("tarnished_copper", {.24f, .105f, .05f}, .42f, .5f, .7f);
    Mat gravel = [&] {
        auto m = out.custom_materials.get(mat_id(B::GravelRoad));
        m.name = "shoulder_gravel";
        return out.custom_materials.register_material(m);
    }();

    // Butt stump at the uphill end; the top section came down across the shoulder.
    const Vec3 stump{-.46f * reach_m, 1.5f, 0};
    const float snap = .92f;
    const Vec3 butt{stump.x + .62f, stump.y - .12f, .215f};
    const Vec3 dir = normalize(Vec3{.948f, -.316f, .036f});
    const Vec3 side = normalize(cross(Z(), dir)), top = cross(dir, side);
    static constexpr Vec3 Z() { return {0, 0, 1}; }
    const Vec3 tankAt{.35f, 1.42f, 0};
    float girth(float s) const { return lerpf(.158f, .108f, s / reach_m); }
    Vec3 spine(float s) const { return butt + dir * s - Z() * (.035f * std::sin(kPi * clampf(s / reach_m, 0, 1))); }

    float oil(float x, float y) const {
        // Spill leaves the ruptured lid, ponds, then follows the slight fall toward the wheel rut.
        Vec2 p{x - tankAt.x, y - tankAt.y};
        float pool = 1 - length(Vec2{(p.x + .42f) / .95f, (p.y + .02f) / .66f});
        float run = 1 - length(Vec2{(p.x + .95f + .3f * (p.y + 1)) / .42f, (p.y + .62f) / 1.1f});
        float d = std::max(pool, run) + .42f * fbm(Vec3{x, y, 4} * 2.6f + offset, 4);
        return smoothstep(.02f, .2f, d);
    }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float z = .032f + .022f * fbm(p * .9f + offset, 4) + .006f * gradient_noise(p * 9 + offset);
        for (float rut : {-1.2f, -2.45f}) {
            float d = y - rut - .16f * std::sin(x * .35f);
            z -= .028f * std::exp(-d * d / .035f);
        }
        z += .055f * smoothstep(1.7f, 3.1f, y + .3f * gradient_noise(p * .8f + offset));
        // Ground heaved and cracked open as the butt levered over.
        float r = std::hypot(x - stump.x, y - stump.y);
        z += .1f * std::exp(-std::pow((r - .3f) / .17f, 2.f)) * (.7f + .8f * gradient_noise(p * 5 + offset)) * smoothstep(.12f, .2f, r);
        return z;
    }

    // Growth-ring streaks follow the member's own axis. The upper face silvers, checks stay near black.
    Vec4 grain(Vec4 base, Vec2 section, float along, float sky, float check, uint64_t id) const {
        Vec3 q{section.x * 62, section.y * 62, along * 1.3f};
        Vec3 o = offset + Vec3(float(id) * 7);
        float fibre = gradient_noise(q + o) + .6f * gradient_noise(q * Vec3{2.6f, 2.6f, 3} + o);
        float blotch = fbm(Vec3{section.x * 7, section.y * 7, along * .8f} + o, 3);
        float silver = saturate((.35f + .9f * blotch) * smoothstep(-.1f, .8f, sky)) * (.35f + .5f * env.age);
        Vec4 c = mix(base, Vec4{.13f, .113f, .093f, .2f}, .8f * silver);
        c = c * clampf(1 + .85f * fibre + .5f * blotch, .22f, 2.2f);
        c = mix(c, Vec4{.009f, .007f, .006f, .02f}, .9f * check);
        float char_ = soot * smoothstep(-.3f, .3f, blotch + soot - .4f);
        return mix(c, Vec4{.014f, .013f, .012f, .02f}, char_);
    }

    // Shaft along +Z of `xf`, radius r(s), with deep seasoning checks and scattered gouges.
    Mesh shaft(const Mat4& xf, float length_m, float r0, float r1, int rows, uint64_t id, float wild) {
        Mesh m;
        m.default_material = creosote;
        m.albedo_blend = 1;
        const int n = 128;
        Vec3 o = offset + Vec3(float(id) * 11);
        const auto& native = out.custom_materials.get(creosote).reflectance;
        Vec4 base{native.to_linear_srgb(), native.nir_850nm()};
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i <= n; ++i) {
                float a = i == n ? 0 : kTwoPi * i / n, s = length_m * j / rows;
                Vec2 c{std::cos(a), std::sin(a)};
                float r = lerpf(r0, r1, float(j) / rows);
                float check = 0;
                for (int k = 0; k < 9; ++k) {
                    float centre = k * .71f + 1.7f * hash_float(k + 31 * id) + .16f * fbm(Vec3{s * .9f, k * 3.f, 1} + o, 3);
                    float d = std::abs(std::remainder(a - centre, kTwoPi)) * r;
                    float open = smoothstep(-.12f, .25f, gradient_noise(Vec3{s * .55f, k * 5.f, 2} + o));
                    check = std::max(check, open * (1 - smoothstep(.002f, .0075f + .003f * open, d)));
                }
                float gouge = smoothstep(.34f, .52f, gradient_noise(Vec3{c.x * 2.2f, c.y * 2.2f, s * 1.1f} + o)) * wild;
                float rough = .0045f * fbm(Vec3{c.x * 5, c.y * 5, s * .7f} + o, 3) + .0016f * gradient_noise(Vec3{c.x * 26, c.y * 26, s * 2} + o);
                r += rough - .017f * check - .009f * gouge;
                Vec3 p = xf.transform_point({c.x * r, c.y * r, s});
                float sky = xf.transform_vector({c.x, c.y, 0}).z;
                Vec4 col = grain(base, c * r0, s, sky, check, id);
                col = mix(col, Vec4{.33f, .2f, .1f, .42f}, .8f * gouge);
                // Road dust thrown up where the shaft struck
                col = mix(col, Vec4{.18f, .15f, .115f, .22f}, .5f * smoothstep(.09f, -.03f, p.z - ground(p.x, p.y)));
                m.positions.push_back(p);
                m.vertex_albedo.push_back(col);
                if (i && j) {
                    uint32_t b = m.positions.size() - 1, e = b - n - 1;
                    m.indices.insert(m.indices.end(), {e - 1, e, b, e - 1, b, b - 1});
                }
            }
        geom_ops::compute_normals(m);
        return m;
    }

    // One torn sliver of wood: an irregular, slightly bent spear.
    void sliver(Kit& k, Vec3 root, Vec3 axis, float len, float w, Mat mat, Rng& r) {
        Basis b = Basis::from_normal(axis);
        float spin = r.uniform() * kTwoPi, flat = r.range(.3f, .75f), bend = r.range(-.09f, .09f), blunt = r.range(.04f, .6f);
        float shade = r.range(-.9f, .7f);
        Vec3 u = b.tangent * std::cos(spin) + b.bitangent * std::sin(spin), v = cross(b.normal, u);
        Mesh m;
        m.default_material = mat;
        const int rows = 5;
        for (int side_ = 0; side_ < 4; ++side_) {
            uint32_t base = m.positions.size();
            for (int j = 0; j <= rows; ++j) {
                float t = float(j) / rows, taper = lerpf(1, blunt, std::pow(t, 1.5f)) * (1 + .22f * gradient_noise(root * 90 + Vec3(t * 6 + side_)));
                Vec3 c = root + b.normal * (len * t) + u * (bend * len * t * t);
                for (int e = 0; e < 2; ++e) {
                    float a = kHalfPi * (side_ + e) + kPi / 4;
                    m.positions.push_back(c + u * (w * taper * std::cos(a)) + v * (w * flat * taper * std::sin(a)));
                }
                if (j) {
                    uint32_t q = base + 2 * j;
                    m.indices.insert(m.indices.end(), {q - 2, q - 1, q + 1, q - 2, q + 1, q});
                }
            }
        }
        uint32_t tip = m.positions.size();
        for (int i = 0; i < 4; ++i) m.positions.push_back(m.positions[i * 2 * (rows + 1) + 2 * rows]);
        m.indices.insert(m.indices.end(), {tip, tip + 1, tip + 2, tip, tip + 2, tip + 3});
        k.add(std::move(m), {}, shade);
    }
    // Bending failure: long tension splinters on one side grade into a crushed compression edge.
    void fracture(Kit& k, const Mat4& xf, float radius, float tallest, Vec2 tension, Seed key) {
        Mesh m;
        m.default_material = fresh;
        Vec3 o = Rng(key).unit_sphere() * 17;
        auto height = [&](float x, float y) {
            float lean = .5f + .5f * (x * tension.x + y * tension.y) / radius;
            float torn = ridged_fbm(Vec3{x * 24, y * 24, 0} + o, 3);
            return tallest * (.03f + .42f * lean * std::pow(saturate(torn), 1.6f) + .05f * lean);
        };
        const int n = 120, rings = 26;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= n; ++i) {
                float a = i == n ? 0 : kTwoPi * i / n, r = radius * .985f * j / rings;
                float x = r * std::cos(a), y = r * std::sin(a);
                m.positions.push_back(xf.transform_point({x, y, j == rings ? -.03f : height(x, y)}));
                if (i && j) {
                    uint32_t b = m.positions.size() - 1, e = b - n - 1;
                    m.indices.insert(m.indices.end(), {e - 1, b - 1, b, e - 1, b, e});
                }
            }
        k.add(std::move(m));
        auto seeds = geom_ops::poisson_disk(key.child("fibres"), Vec2(-radius), Vec2(radius), radius * .105f);
        for (size_t i = 0; i < seeds.size(); ++i) {
            Vec2 p = seeds[i];
            float rr = length(p) / radius;
            if (rr > .97f) continue;
            Rng r(key.child("sliver", i));
            float lean = .5f + .5f * dot(p, tension) / radius;
            float len = tallest * (.1f + .9f * std::pow(r.uniform(), 1.7f) * (.18f + .82f * lean * lean));
            float w = .005f + .019f * std::pow(r.uniform(), 1.6f);
            Vec3 splay{p.x * r.range(-.2f, .7f), p.y * r.range(-.2f, .7f), 1};
            Mat mat = rr > .87f && r.chance(.7f) ? creosote : r.chance(.4f) ? pale : fresh;
            Vec3 root = xf.transform_point({p.x, p.y, -.02f});
            sliver(k, root, normalize(xf.transform_vector(splay)), len, w, mat, r);
        }
    }

    void timbers() {
        Mat4 up = Mat4::translation(stump) * Mat4::rotation_y(-.085f) * Mat4::rotation_x(.05f);
        Mesh s = shaft(up * Mat4::translation({0, 0, -.7f}), .7f + snap, .176f, .163f, 90, 1, .5f);
        s.name = "Embedded butt stump";
        s.default_part = stub;
        out.meshes.push_back(std::move(s));
        const int rows = 420;
        Mesh p = shaft(Mat4::from_basis(side, top, dir, butt), reach_m, girth(0), girth(reach_m), rows, 2, 1);
        const size_t ring = p.positions.size() / (rows + 1);
        for (size_t i = 0; i < p.positions.size(); ++i) {
            float s_ = reach_m * float(i / ring) / rows;
            p.positions[i] += spine(s_) - (butt + dir * s_); // Settle onto the sagging axis
        }
        p.name = "Fallen pole";
        p.default_part = pole;
        geom_ops::compute_normals(p);
        for (size_t i = 0; i < p.positions.size(); ++i) {
            Vec3 q = p.positions[i];
            float lift = q.z - ground(q.x, q.y);
            p.vertex_albedo[i] = mix(p.vertex_albedo[i], Vec4{.17f, .14f, .105f, .21f}, .55f * smoothstep(.1f, .0f, lift));
        }
        out.meshes.push_back(std::move(p));

        Kit k("Splintered wood", wood);
        fracture(k, up * Mat4::translation({0, 0, snap}), .16f, .62f, {-.8f, .6f}, seed.child("stump"));
        fracture(k, Mat4::from_basis(side, -top, -dir, butt), .154f, .78f, {.3f, .95f}, seed.child("butt"));
        // End grain at the roof-cut pole top
        k.lathe({{girth(reach_m) * .99f, 0}, {0, .035f}}, 40, grey, Mat4::from_basis(side, top, dir, spine(reach_m)));
        for (int i = 0; i < 95; ++i) {
            Rng r(seed.child("litter", i));
            float a = r.uniform() * kTwoPi, d = .22f + .42f * std::abs(r.normal());
            Vec3 c = mix(stump, butt, r.uniform()) + Vec3{d * std::cos(a), d * std::sin(a), 0};
            c.z = ground(c.x, c.y) + .004f;
            float yaw = r.uniform() * kTwoPi, lift = r.range(-.03f, .16f), len = .03f + .3f * std::pow(r.uniform(), 3.f), w = r.range(.0025f, .009f);
            sliver(k, c, normalize(Vec3{std::cos(yaw), std::sin(yaw), lift}), len, w, r.chance(.3f) ? creosote : r.chance(.4f) ? pale : fresh, r);
        }
        out.meshes.push_back(std::move(k.mesh));
    }

    // Crossarm frame: X along the arm, Y along the pole, Z away from the pole face.
    Mat4 armFrame() const {
        // The arm came to rest with its lower end bearing on the shoulder, propping the pole top.
        const float skew = .17f;
        Vec3 hub = spine(reach_m - .52f);
        float drop = hub.z + girth(reach_m) + .052f - ground(hub.x, hub.y) - .05f;
        const float roll = std::asin(clampf(drop / 1.2f, .1f, .8f));
        Vec3 x = normalize(side * std::cos(roll) + top * std::sin(roll) + dir * skew);
        Vec3 z = normalize(cross(dir, x)), y = cross(z, x);
        Vec3 c = hub + z * (girth(reach_m) + .052f);
        return Mat4::from_basis(x, y, z, c);
    }
    float twist(float x) const { return .13f * x / 1.22f; }
    Vec3 onArm(const Mat4& f, Vec3 p) const {
        float a = twist(p.x), sag = -.03f * p.x * p.x;
        return f.transform_point({p.x, p.y * std::cos(a) - p.z * std::sin(a), p.y * std::sin(a) + p.z * std::cos(a) + sag});
    }

    // Eased rectangle sampled evenly around its perimeter, so each sawn face carries grain detail.
    static Vec2 sawn(float t) {
        float q = 4 * t, e = q - std::floor(q);
        Vec2 p = q < 1 ? Vec2{1, 2 * e - 1} : q < 2 ? Vec2{1 - 2 * e, 1} : q < 3 ? Vec2{-1, 1 - 2 * e} : Vec2{2 * e - 1, -1};
        return p * std::pow(std::pow(std::abs(p.x), 9.f) + std::pow(std::abs(p.y), 9.f), -1.f / 9);
    }
    void crossarm() {
        const Mat4 f = armFrame();
        const float half = 1.22f, hy = .058f, hz = .046f;
        Mesh m;
        m.name = "Crossarm";
        m.default_material = grey;
        m.default_part = arm;
        m.albedo_blend = 1;
        const auto& native = out.custom_materials.get(grey).reflectance;
        Vec4 base{native.to_linear_srgb(), native.nir_850nm()};
        // Rounded rectangular section, swept in fine stations so the split end and twist read in relief
        const int n = 64, rows = 150;
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i <= n; ++i) {
                float a = -kPi / 4 + kTwoPi * i / n, x = half * (2.f * j / rows - 1);
                Vec2 e = sawn(float(i % n) / n);
                Vec3 p{x, hy * e.x, hz * e.y};
                float check = 0;
                for (int k = 0; k < 5; ++k) {
                    float d = std::abs(std::remainder(a - k * 1.27f - .2f * fbm(Vec3{x * 1.4f, k * 4.f, 3} + offset, 3), kTwoPi)) * .06f;
                    float open = smoothstep(-.05f, .3f, gradient_noise(Vec3{x * 1.1f, k * 3.f, 8} + offset) + .3f * smoothstep(.7f, 1.2f, std::abs(x)));
                    check = std::max(check, open * (1 - smoothstep(.0012f, .005f, d)));
                }
                p.y *= 1 - .16f * check;
                p.z *= 1 - .16f * check;
                Vec3 q = onArm(f, p);
                float sky = f.transform_vector({0, std::cos(a), std::sin(a)}).z;
                m.positions.push_back(q);
                m.vertex_albedo.push_back(grain(base, {p.y, p.z}, x, sky, check, 5));
                if (i && j) {
                    uint32_t b = m.positions.size() - 1, e = b - n - 1;
                    m.indices.insert(m.indices.end(), {e - 1, e, b, e - 1, b, b - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        Kit w("Crossarm ends", wood);
        // Sawn end, and a torn end where the arm took the first impact
        for (float s : {-1.f, 1.f}) {
            std::vector<Vec3> ring;
            for (int i = 0; i < 64; ++i) {
                Vec2 e = sawn(float(s > 0 ? i : 63 - i) / 64);
                ring.push_back(onArm(f, {s * half, hy * e.x, hz * e.y}));
            }
            w.polygon(ring, grey);
        }
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("armtear", i));
            float y = r.range(-.05f, .05f), z = r.range(-.04f, .04f), len = r.range(.03f, .2f), tw = r.range(.005f, .011f);
            Vec3 axis = normalize(f.transform_vector({-1, r.range(-.12f, .12f), r.range(-.12f, .12f)}));
            sliver(w, onArm(f, {-half + .01f, y, z}), axis, len, tw, r.chance(.5f) ? pale : fresh, r);
        }
        out.meshes.push_back(std::move(w.mesh));

        Kit k("Crossarm hardware", iron);
        auto strap = [&](std::vector<Vec3> path, float width, Vec3 flat, Mat mat) {
            for (size_t i = 1; i < path.size(); ++i) k.beam(path[i - 1], path[i], width, .006f, mat, flat, .0015f);
        };
        Vec3 zf = f.transform_vector(Z());
        Vec3 knee = spine(reach_m - 1.2f) + zf * (girth(reach_m) + .006f);
        // One brace still ties arm to pole; the other tore its lag screw and folded outward.
        strap({onArm(f, {.62f, 0, -hz - .004f}), onArm(f, {.6f, -.02f, -hz - .02f}), mix(onArm(f, {.6f, 0, -hz}), knee, .55f) + zf * .03f, knee}, .034f, zf, steel);
        Vec3 loose = onArm(f, {-.62f, 0, -hz - .004f});
        strap({loose, loose - dir * .16f - zf * .01f, loose - dir * .34f + side * .09f + zf * .07f, loose - dir * .52f + side * .24f + zf * .17f, loose - dir * .6f + side * .39f + zf * .12f}, .034f, zf, rust);
        for (Vec3 p : {onArm(f, {.62f, 0, hz}), onArm(f, {-.62f, 0, hz}), onArm(f, {0, .015f, hz}), onArm(f, {0, -.03f, hz})}) {
            k.lathe({{.026f, 0}, {.026f, .004f}, {.011f, .004f}, {.011f, .016f}, {0, .017f}}, 6, steel, Kit::along(p, p + zf));
        }
        k.rod(onArm(f, {0, .015f, hz + .03f}), onArm(f, {0, .015f, hz + .03f}) - zf * .36f, .008f, .008f, steel, 10);
        // Bands, through bolts and the vacated transformer hangers farther down the shaft
        for (float s : {.36f, .5f, .555f}) {
            float at = s * reach_m;
            Mat4 b = Mat4::from_basis(side, top, dir, spine(at));
            float r = girth(at) + .003f;
            k.lathe({{r, -.02f}, {r + .004f, -.02f}, {r + .004f, .02f}, {r, .02f}}, 48, s > .4f ? steel : rust, b);
            Vec3 n = side * .45f + top * .89f, h = spine(at) + n * r;
            k.rod(h, h + n * .06f, .008f, .008f, steel, 10);
            k.lathe({{0, .022f}, {.015f, .022f}, {.015f, .034f}, {0, .034f}}, 6, steel, Kit::along(h, h + n));
            k.beam(h + n * .045f - dir * .05f, h + n * .05f + dir * .07f, .05f, .008f, steel, n, .002f);
        }
        // Downlead moulding with staples along the shaft
        for (int i = 0; i < 9; ++i) {
            float a0 = .62f + i * .72f;
            if (a0 + .7f > reach_m - 1.3f || i == 4) continue;
            Vec3 n = normalize(top * .72f - side * .69f);
            k.beam(spine(a0) + n * (girth(a0) + .003f), spine(a0 + .7f) + n * (girth(a0 + .7f) + .003f), .036f, .014f, grey, n, .003f);
        }
        k.box(spine(1.9f) + top * (girth(1.9f) + .001f), {.09f, .14f, .002f}, steel, .0005f, Mat4::from_basis(dir, side, top, {}));
        out.meshes.push_back(std::move(k.mesh));
        insulators(f, hz);
    }

    static std::vector<Vec2> bell() {
        return {{.018f, .0f}, {.03f, .0f}, {.034f, .012f}, {.05f, .004f}, {.056f, .012f}, {.05f, .034f}, {.041f, .046f}, {.05f, .05f}, {.052f, .06f},
                {.043f, .075f}, {.034f, .088f}, {.031f, .097f}, {.036f, .106f}, {.037f, .118f}, {.03f, .128f}, {0, .131f}};
    }
    // Broken porcelain: the revolved shell survives over part of its circumference, exposing chalky body.
    void broken(Kit& k, const Mat4& xf, Mat skin, float cover, float crown_, uint64_t id) {
        auto prof = bell();
        const int n = 40;
        for (int layer = 0; layer < 2; ++layer)
            for (size_t s = 0; s + 1 < prof.size(); ++s)
                k.sheet(n, 1, layer ? bisque : skin, [&](float u, float v) {
                    Vec2 p = prof[s] + (prof[s + 1] - prof[s]) * v;
                    float jag = .5f * gradient_noise(Vec3{p.y * 60, float(id), u > .5f ? 4.f : 9.f} + offset);
                    float a = kTwoPi * (cover + .12f * jag) * (u - .5f);
                    p.y = std::min(p.y, crown_ + .018f * gradient_noise(Vec3{a * 2.5f, float(id), 2} + offset));
                    float r = std::max(.0f, p.x - (layer ? .008f : 0));
                    return xf.transform_point({r * std::cos(a), r * std::sin(a), p.y});
                });
    }
    void insulators(const Mat4& f, float hz) {
        Kit k("Pin insulators", ceramic);
        const float at[4]{-1.08f, -.44f, .5f, 1.08f};
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("pin", i));
            Vec3 foot = onArm(f, {at[i], .012f, hz}), tip = onArm(f, {at[i], .012f, hz + .15f});
            float lean = i == 1 ? .75f : r.range(-.09f, .09f);
            Vec3 axis = normalize(tip - foot + dir * (lean * .15f));
            Mat4 pin = Kit::along(foot, foot + axis);
            k.lathe({{.024f, 0}, {.024f, .006f}, {.012f, .01f}, {.0095f, .05f}, {.0095f, .16f}, {.014f, .165f}, {.0135f, .205f}, {0, .206f}}, 18, i == 1 ? rust : steel, pin);
            Mat4 seat = pin * Mat4::translation({0, 0, .1f}) * Mat4::rotation_z(r.uniform() * kTwoPi);
            if (i == 0) broken(k, seat, glaze, .56f, .2f, 3);
            else if (i == 1) broken(k, seat, glaze, .8f, .062f, 7);
            else if (i == 3) k.lathe(bell(), 40, glaze, seat);
            else k.lathe(bell(), 40, greyglaze, seat);
        }
        // Two shells were thrown clear.
        for (int i = 0; i < 2; ++i) {
            Vec3 c = spine(reach_m - .9f - .7f * i) + side * (i ? -.85f : .72f);
            c.z = ground(c.x, c.y) + .042f;
            Mat4 lie = Mat4::translation(c) * Mat4::rotation_z(1.1f + 2.3f * i) * Mat4::rotation_x(1.42f);
            broken(k, lie, i ? greyglaze : glaze, i ? .7f : .62f, .2f, 11 + i);
        }
        out.meshes.push_back(std::move(k.mesh));

        for (int v = 0; v < 3; ++v) {
            Kit s("Porcelain shard", ceramic);
            Rng r(seed.child("shard", v));
            float a0 = r.range(.5f, 1), bend = r.range(8.f, 14.f);
            for (int layer = 0; layer < 2; ++layer)
                s.sheet(7, 5, layer ? bisque : v == 1 ? greyglaze : glaze, [&](float u, float w) {
                    float x = u - .5f, y = (w - .5f) * a0;
                    float cut = 1 - .55f * std::abs(gradient_noise(Vec3{std::atan2(y, x) * 1.7f, float(v), 1} + offset));
                    x *= cut * .055f;
                    y *= cut * .055f * (1 - .7f * u);
                    return Vec3{x, y, .009f - bend * x * x - (layer ? .006f : 0)};
                }, layer);
            Prototype p;
            p.name = "Porcelain shard";
            p.meshes.push_back(std::move(s.mesh));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
            auto& group = out.instances.back();
            for (int i = 0; i < 26; ++i) {
                Rng q(seed.child("scatter", v * 100 + i));
                float along = reach_m - .5f + q.normal(0, .45f), across = q.normal(0, .62f);
                Vec3 c = spine(along) + side * across;
                c.z = ground(c.x, c.y) + .003f;
                float yaw = q.uniform() * kTwoPi, tip = q.range(-.5f, .5f), flip = q.chance(.4f) ? kPi : 0, size = q.range(.35f, 1.3f);
                group.add(Mat4::translation(c + Vec3{0, 0, flip > 0 ? .008f : 0}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip + flip) * Mat4::scale(size));
            }
        }
    }

    void transformer() {
        Rng r(seed.child("tank"));
        const float R = .232f, H = .66f;
        // Lying on its side with the lid sprung toward -X. Local Z is the tank axis.
        Vec3 axis = normalize(Vec3{-.91f, -.4f, .045f});
        Vec3 x = normalize(cross(Vec3{0, 0, 1}, axis)), y = cross(axis, x);
        Vec3 seat = tankAt;
        seat.z = ground(seat.x, seat.y) + R - .028f;
        const Mat4 f = Mat4::from_basis(x, y, axis, seat - axis * (.5f * H)) * Mat4::rotation_z(.35f);
        Kit k("Transformer tank", tank);
        std::vector<Vec2> body{{0, .012f}, {R * .8f, .012f}, {R * .84f, 0}, {R * .97f, 0}, {R, .018f}};
        for (int i = 1; i < 34; ++i) body.push_back({R, .018f + (H - .05f) * i / 34});
        body.insert(body.end(), {{R, H - .03f}, {R + .012f, H - .024f}, {R + .012f, H - .006f}, {R - .006f, H}});
        k.lathe(body, 120, enamel);
        for (float z : {.16f, .47f}) k.lathe({{R, z - .012f}, {R + .006f, z - .008f}, {R + .006f, z + .008f}, {R, z + .012f}}, 96, enamel);
        // Hanger brackets that sheared from the pole
        for (float z : {.14f, .5f}) {
            k.box({-R - .028f, 0, z}, {.06f, .12f, .012f}, enamel, .003f);
            k.box({-R - .06f, 0, z}, {.01f, .15f, .08f}, enamel, .003f);
            k.box({-R - .067f, 0, z}, {.006f, .024f, .05f}, rust, .001f);
        }
        // Secondary terminals and one torn from its boss
        for (int i = 0; i < 3; ++i) {
            float a = .55f + i * .5f;
            Mat4 b = Mat4::rotation_z(a) * Mat4::translation({R - .004f, 0, .53f}) * Mat4::rotation_y(kHalfPi);
            k.lathe({{.036f, 0}, {.036f, .01f}, {.028f, .013f}}, 24, enamel, b);
            if (i == 1) {
                k.lathe({{.028f, .011f}, {0, .011f}}, 20, gasket, b);
                continue;
            }
            k.lathe({{.026f, .01f}, {.03f, .022f}, {.022f, .03f}, {.028f, .042f}, {.02f, .052f}, {.0f, .054f}}, 24, greyglaze, b);
            k.box((b * Mat4::translation({0, 0, .075f})).transform_point({}), {.05f, .012f, .028f}, copper, .003f, Mat4::rotation_z(a));
        }
        k.box({R * std::cos(2.2f), R * std::sin(2.2f), .56f}, {.004f, .1f, .06f}, steel, .001f, Mat4::rotation_z(2.2f));
        k.box({R * std::cos(-.4f), R * std::sin(-.4f), .11f}, {.02f, .035f, .035f}, steel, .004f, Mat4::rotation_z(-.4f));
        // Capacity stencil sits on the exposed upper flank.
        k.text("25", .13f, .022f, ink, [&](float u, float v) {
            float a = 2.3f - v / R;
            return Vec3{(R + .0014f) * std::cos(a), (R + .0014f) * std::sin(a), .31f + u};
        });
        // Two impact dents: a broad one from the shaft and a sharp crease near the base
        auto dent = [&](Vec3 p) {
            float a = std::atan2(p.y, p.x), rr = std::hypot(p.x, p.y);
            if (rr < R * .7f || p.z > H - .035f) return p;
            auto push = [&](float ac, float zc, float wa, float wz, float depth) {
                float da = std::remainder(a - ac, kTwoPi) / wa, dz = (p.z - zc) / wz;
                return depth * std::exp(-da * da - dz * dz);
            };
            float in = push(1.75f, .37f, .5f, .13f, .058f) + push(.42f, .1f, .3f, .05f, .036f) + .003f * gradient_noise(p * 14 + offset);
            // Displaced sheet bulges along the rim of the crater.
            in -= .35f * (push(1.75f, .37f, .75f, .2f, .03f));
            float s = (rr - in) / rr;
            return Vec3{p.x * s, p.y * s, p.z};
        };
        for (Vec3& p : k.mesh.positions) p = dent(p);
        geom_ops::compute_normals(k.mesh);
        k.paint(out.custom_materials, [&](Vec3 p, Mat id, Vec4 c) {
            if (id != enamel) return c;
            float a = std::atan2(p.y, p.x);
            Vec3 q{std::cos(a) * 2.2f, std::sin(a) * 2.2f, p.z * 4};
            float patch = fbm(q * 1.9f + offset, 4), seam = std::exp(-std::min(std::abs(p.z), std::abs(p.z - H + .02f)) / .035f);
            float rusty = smoothstep(.22f, .42f, patch + .33f * seam * (.4f + env.weathering));
            float scrape = smoothstep(.28f, .4f, gradient_noise(Vec3{q.x * 1.3f, q.y * 1.3f, p.z * 46} + offset)) * std::exp(-std::pow(std::remainder(a - 1.5f, kTwoPi) / .8f, 2.f));
            c = mix(c, c * .72f, saturate(.5f + patch));
            c = mix(c, Vec4{.3f, .3f, .29f, .33f}, .7f * scrape);
            c = mix(c, Vec4{.15f, .057f, .022f, .2f}, .92f * rusty);
            // Mineral oil weeps from the lid gasket and wets everything below it.
            Vec3 w = f.transform_point(p);
            float low = smoothstep(.1f, -.16f, w.z - seat.z + .16f * gradient_noise(Vec3{p.z * 9, a * 3, 5} + offset));
            float weep = saturate(smoothstep(H - .32f, H, p.z + .1f * patch) * (.35f + low) + .3f * low);
            return mix(c, Vec4{.022f, .017f, .011f, .03f}, .86f * weep);
        });
        Kit placed("Transformer tank", tank);
        placed.add(std::move(k.mesh), f);
        out.meshes.push_back(std::move(placed.mesh));

        Kit l("Transformer lid and bushings", tank);
        const Mat4 lid = f * Mat4::translation({-.015f, .01f, H + .012f}) * Mat4::rotation_y(.17f) * Mat4::rotation_x(-.09f);
        l.frame = lid;
        l.lathe({{R + .014f, -.008f}, {R + .017f, 0}, {R + .014f, .008f}, {R * .9f, .016f}, {R * .5f, .036f}, {0, .043f}}, 72, enamel);
        l.lathe({{0, -.004f}, {R + .008f, -.004f}, {R + .008f, -.012f}, {0, -.012f}}, 48, gasket);
        for (int i = 0; i < 4; ++i) {
            float a = .4f + i * kHalfPi;
            l.beam(Vec3{(R - .02f) * std::cos(a), (R - .02f) * std::sin(a), .018f}, Vec3{(R + .034f) * std::cos(a), (R + .034f) * std::sin(a), -.01f}, .03f, .008f, i == 2 ? rust : steel);
        }
        // Primary bushing: skirted porcelain with its mate snapped at the second shed
        std::vector<Vec2> post{{.044f, 0}, {.044f, .02f}, {.034f, .026f}};
        for (int i = 0; i < 6; ++i) {
            float z = .04f + i * .034f, w = .055f - .003f * i;
            post.insert(post.end(), {{.031f, z}, {w, z + .006f}, {w, z + .011f}, {.03f, z + .024f}});
        }
        auto whole = post;
        whole.insert(whole.end(), {{.026f, .25f}, {.026f, .262f}, {0, .263f}});
        Mat4 left = Mat4::translation({-.095f, .03f, .024f}) * Mat4::rotation_y(-.22f), right = Mat4::translation({.1f, -.02f, .024f}) * Mat4::rotation_y(.24f);
        l.lathe(whole, 40, glaze, left);
        l.rod(left.transform_point({0, 0, .255f}), left.transform_point({0, 0, .3f}), .009f, .009f, copper, 10);
        std::vector<Vec2> snapped(post.begin(), post.begin() + 12);
        l.lathe(snapped, 40, glaze, right);
        l.sheet(32, 6, bisque, [&](float u, float v) {
            float a = kTwoPi * (u == 1 ? 0 : u), rr = .033f * (1 - v);
            float z = .097f + .035f * v * (1 + std::cos(a - 1)) * .5f + .02f * gradient_noise(Vec3{rr * 90 * std::cos(a), rr * 90 * std::sin(a), 2} + offset) * (v > 0);
            return right.transform_point({rr * std::cos(a), rr * std::sin(a), z});
        });
        l.rod(right.transform_point({0, 0, .09f}), right.transform_point({.02f, .01f, .2f}), .007f, .006f, copper, 10);
        l.frame = Mat4{};
        // The detached half of the bushing rests in the oil.
        Vec3 c = lid.transform_point({.16f, 0, .36f});
        c = {c.x - .1f, c.y + .16f, ground(c.x - .1f, c.y + .16f) + .045f};
        std::vector<Vec2> cap(whole.begin() + 12, whole.end());
        l.lathe(cap, 40, glaze, Mat4::translation(c) * Mat4::rotation_z(.7f) * Mat4::rotation_x(1.5f) * Mat4::translation({0, 0, -.18f}));
        out.meshes.push_back(std::move(l.mesh));
    }

    // Rope of control points draped on the ground; `h` lifts individual points off it.
    struct Point {
        float x, y, h;
    };
    void lay(CurveSet& set, const std::vector<Point>& pts, float r, float tint, bool grounded = true) const {
        std::vector<Vec3> p;
        for (const Point& q : pts) p.push_back({q.x, q.y, (grounded ? ground(q.x, q.y) + r : 0) + q.h});
        set.add_strand(p, std::vector<float>(p.size(), r), tint);
    }
    // Aluminum springs back into its reel curvature when tension is lost.
    void coil(std::vector<Point>& path, Vec2 from, Vec2 to, int turns, float radius, Seed key) const {
        Rng r(key);
        float phase = r.uniform() * kTwoPi, spinning = r.chance(.5f) ? 1 : -1;
        int n = turns * 16;
        for (int i = 0; i <= n; ++i) {
            float t = float(i) / n, a = phase + spinning * kTwoPi * turns * t;
            float env_ = std::sin(kPi * t);
            float R = radius * env_ * (1 + .3f * std::sin(a * .37f + phase));
            Vec2 c = mix(from, to, t);
            float hop = (.03f + .16f * radius) * env_ * (1 + std::sin(a + 1.3f * std::sin(a * .31f)));
            path.push_back({c.x + R * std::cos(a), c.y + R * std::sin(a) * .82f, hop});
        }
    }
    void frayed(CurveSet& set, Vec3 at, Vec3 heading, float r, Seed key) const {
        for (int i = 0; i < 9; ++i) {
            Rng q(key.child("strand", i));
            Vec3 s = q.unit_sphere();
            Vec3 d = normalize(heading + s * .6f);
            float len = q.range(.05f, .15f);
            Vec3 a = at, b = at + heading * (len * .35f), c = at + d * (len * .75f), e = at + d * len + s * (.4f * len);
            for (Vec3* p : {&b, &c, &e}) p->z = std::max(p->z, ground(p->x, p->y) + .002f);
            set.add_strand({a, b, c, e}, {r * .36f, r * .33f, r * .33f, r * .3f}, .3f);
        }
    }
    void lines() {
        CurveSet al;
        al.name = "Aluminum conductors";
        al.type = CurveSet::CurveType::RoundBSpline;
        al.material = aluminum;
        al.part = wire;
        const Mat4 f = armFrame();
        const float r = .0074f;
        auto phase = [&](float armx, std::vector<Vec2> stops, std::vector<int> turns, std::vector<float> radii, uint64_t id) {
            Vec3 tie = onArm(f, {armx, .012f, .046f + .2f});
            std::vector<Point> path;
            Vec2 a = stops.front();
            // Free fall from the insulator groove to first contact
            for (int i = 0; i < 5; ++i) {
                float t = i / 5.f;
                Vec3 p = lerp(tie, {a.x, a.y, ground(a.x, a.y)}, t);
                float h = tie.z - ground(tie.x, tie.y);
                path.push_back({p.x, p.y, h * (1 - t) * (1 - t) + .02f});
            }
            for (size_t i = 0; i + 1 < stops.size(); ++i) {
                if (turns[i]) coil(path, stops[i], stops[i + 1], turns[i], radii[i], seed.child("coil", id * 10 + i));
                else
                    for (int j = 0; j < 9; ++j) {
                        float t = j / 9.f;
                        Vec2 p = mix(stops[i], stops[i + 1], t);
                        float sway = .11f * std::sin(t * 6 + id) * std::sin(kPi * t);
                        path.push_back({p.x + sway, p.y + sway, .012f * (1 + std::sin(j * 1.9f))});
                    }
            }
            lay(al, path, r, .2f * float(id) - .3f);
            Point e = path.back(), b = path[path.size() - 3];
            Vec3 end{e.x, e.y, ground(e.x, e.y) + e.h + r};
            frayed(al, end, normalize(Vec3{e.x - b.x, e.y - b.y, .02f}), r, seed.child("fray", id));
        };
        const float L = reach_m, k = L / 9.6f;
        phase(1.08f, {{4.1f * k, -.35f}, {2.6f * k, .45f}, {1.5f * k, .75f}, {-.9f * k, 2.55f}, {-2.1f * k, 2.75f}}, {3, 0, 2, 0}, {.42f, 0, .3f, 0}, 1);
        phase(.5f, {{4.55f * k, -.55f}, {4.8f * k, .85f}, {3.2f * k, 1.75f}, {1.8f * k, 2.5f}}, {0, 4, 0}, {0, .5f, 0}, 2);
        phase(-1.08f, {{4.4f * k, -3.05f}, {2.2f * k, -2.55f}, {.4f * k, -1.7f}, {-1.9f * k, -2.1f}, {-3.4f * k, -1.2f}}, {2, 0, 3, 0}, {.3f, 0, .46f, 0}, 3);
        // Service drop wrapped over the shaft
        std::vector<Vec3> wrap;
        for (int i = 0; i <= 40; ++i) {
            float s = 3.1f * k + .045f * i, a = i * .52f;
            wrap.push_back(spine(s) + (side * std::cos(a) + top * std::sin(a)) * (girth(s) + .014f + .02f * std::abs(std::sin(i * .7f))));
        }
        for (Vec3& p : wrap) p.z = std::max(p.z, ground(p.x, p.y) + r);
        al.add_strand(wrap, std::vector<float>(wrap.size(), .0065f), -.5f);
        out.curves.push_back(std::move(al));

        CurveSet st;
        st.name = "Guy strand";
        st.type = CurveSet::CurveType::RoundBSpline;
        st.material = strand;
        st.part = guy;
        Vec2 anchor{stump.x - .55f, stump.y - 2.1f};
        std::vector<Point> path;
        Vec3 from = spine(.8f * reach_m) + top * (girth(.8f * reach_m) + .01f);
        path.push_back({from.x, from.y, from.z - ground(from.x, from.y)});
        path.push_back({from.x - .1f, from.y - .22f, .2f});
        path.push_back({from.x - .4f, from.y - .5f, .03f});
        coil(path, {from.x - .5f, from.y - .6f}, {from.x - 1.7f, from.y - .35f}, 2, .34f, seed.child("guycoil"));
        for (int i = 1; i < 14; ++i) {
            float t = i / 14.f;
            path.push_back({lerpf(from.x - 1.7f, anchor.x, t), lerpf(from.y - .35f, anchor.y, t) + .22f * std::sin(t * 7) * std::sin(kPi * t), .01f + .02f * std::abs(std::sin(i * 2.1f))});
        }
        path.push_back({anchor.x, anchor.y, .13f});
        lay(st, path, .0056f, 0);
        out.curves.push_back(std::move(st));

        Kit g("Guy anchor and guard", guy);
        Vec3 a{anchor.x, anchor.y, ground(anchor.x, anchor.y)};
        g.rod(a + Vec3{-.12f, .02f, -.3f}, a + Vec3{0, 0, .1f}, .012f, .012f, rust, 14);
        std::vector<Vec3> eye;
        for (int i = 0; i <= 12; ++i) {
            float t = kTwoPi * i / 12.5f;
            eye.push_back(a + Vec3{.028f * std::cos(t), 0, .125f + .03f * std::sin(t)});
        }
        g.tube(eye, .0085f, rust, 10, 2);
        // Split plastic guard slid off and creased when the guy went slack
        Vec3 p = a + Vec3{.38f, .42f, 0}, q = p + Vec3{1.9f, -.42f, 0};
        g.sheet(26, 60, guard, [&](float u, float v) {
            float t = -2.75f + 5.5f * u, rr = .031f;
            Vec3 c = lerp(p, q, v);
            float bend = .09f * smoothstep(.5f, .8f, v);
            c.y += bend;
            c.z = ground(c.x, c.y) + rr;
            float pinch = 1 - .55f * std::exp(-std::pow((v - .58f) / .025f, 2.f));
            return c + Vec3{0, rr * std::sin(t), rr * std::cos(t + .7f) * pinch - rr * (1 - pinch)};
        });
        out.meshes.push_back(std::move(g.mesh));
    }

    static constexpr float Y = 5.2f;
    float margin(float x, float y) const {
        const float round = 2.4f;
        Vec2 q{std::abs(x) - .5f * reach_m - .4f + round, std::abs(y + .15f) - 3.05f + round};
        float d = length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)}) + std::min(std::max(q.x, q.y), 0.f) - round;
        return d + .1f + 1.25f * fbm(Vec3{x, y, 3} * .55f + offset, 5);
    }
    void bed() {
        Kit k("Gravel shoulder", earth);
        const float ex = .5f * reach_m + 2.2f;
        k.sheet(360, 250, gravel, [&](float u, float v) {
            Vec3 p{lerpf(-ex, ex, u), lerpf(-Y, Y, v), 0};
            float border = std::min(ex - std::abs(p.x), Y - std::abs(p.y));
            p.z = ground(p.x, p.y) - .08f * smoothstep(.1f, 1.3f, margin(p.x, p.y)) - .045f * (1 - smoothstep(0, 1.7f, border));
            return p;
        });
        Mesh& m = k.mesh;
        m.albedo_blend = 1;
        const auto& lib = out.custom_materials;
        const auto &g = lib.get(gravel).reflectance, &s = lib.get(mat_id(B::SierraSoil)).reflectance;
        Vec4 stone{g.to_linear_srgb(), g.nir_850nm()}, dirt{s.to_linear_srgb(), s.nir_850nm()};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            float n = fbm(p * 1.1f + offset, 4);
            // Gravel thins out as scattered stone and tongues of fines, never along a clean line.
            float ragged = 1.1f * fbm(p * 3.1f + offset, 4) + .3f * gradient_noise(p * 13 + offset);
            float edge = 1 - smoothstep(-2.3f, -.1f, margin(p.x, p.y) + ragged);
            float verge = smoothstep(1.2f, 2.3f, p.y + 1.6f * n) * edge;
            Vec4 c = mix(dirt, stone * 1.12f, edge * (1 - .95f * verge));
            // Traffic throws clean, pale stone into windrows beside the ruts.
            for (float row : {-.45f, -1.83f, -3.05f}) {
                float d = p.y - row - .16f * std::sin(p.x * .35f) - .1f * n;
                c = mix(c, Vec4{.5f, .47f, .42f, .54f}, .8f * std::exp(-d * d / .03f) * edge * edge * saturate(.5f + 1.6f * n + .5f * ragged));
            }
            // Fines pumped up in the ruts are darker and tighter; the furrow behind the sliding butt is raw damp soil.
            for (float rut : {-1.2f, -2.45f}) {
                float d = p.y - rut - .16f * std::sin(p.x * .35f);
                c = mix(c, dirt * .8f, .8f * std::exp(-d * d / .06f) * edge * saturate(.8f + ragged));
            }
            float r = std::hypot(p.x - stump.x, p.y - stump.y);
            c = mix(c, Vec4{.05f, .034f, .021f, .085f}, .85f * std::exp(-std::pow(r / .5f, 4.f)) * (.75f + .5f * n));
            c = mix(c, Vec4{.013f, .011f, .0085f, .018f}, .95f * oil(p.x, p.y));
            c = mix(c, Vec4{.02f, .019f, .018f, .026f}, soot * smoothstep(-.35f, .25f, n + .5f * soot));
            m.vertex_albedo.push_back(c);
            m.attrs[i].color_jitter = clampf(gradient_noise(p * 2.37f + offset), -1, 1);
        }
        out.meshes.push_back(std::move(m));

        std::vector<uint32_t> stones;
        for (int i = 0; i < 5; ++i) {
            RockOptions o;
            o.subdivisions = 1;
            o.material = i % 2 ? mat_id(B::SierraGranite) : mat_id(B::GravelRoad);
            o.part = earth;
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones.push_back(out.add_prototype(std::move(p)));
            out.instances.push_back({stones.back(), {}, {}});
        }
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("chip", i));
            float x = r.range(-ex, ex), y = r.range(-Y, Y);
            float n = fbm(Vec3{x, y, 0} * 1.1f + offset, 4);
            float lane = 1 - smoothstep(.9f, 2.4f, y + 1.3f * n);
            float m = margin(x, y);
            if (m > .9f || !r.chance((.12f + .8f * lane) * (1 - .8f * smoothstep(-1, .6f, m)))) continue;
            float size = .005f + .024f * std::pow(r.uniform(), 2.4f), yaw = r.uniform() * kTwoPi;
            float sy = r.range(.55f, .95f), sz = r.range(.4f, .75f), tone = r.range(.5f, 1.15f), warm = r.range(.86f, 1);
            float wet = oil(x, y);
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * lerpf(1, warm, .5f), tone * warm} * lerpf(1, .11f, wet);
            st.nir_scale = lerpf(tone, .1f, wet);
            st.moisture = .6f * wet;
            out.instances[stones[r.range_int(0, 4)]].add(
                Mat4::translation({x, y, ground(x, y) + size * .15f}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sy, size * sz}), st);
        }

        CurveSet dry, live;
        dry.name = live.name = "Verge grass";
        dry.material = mat_id(B::DryGrass);
        live.material = mat_id(B::LiveGrass);
        dry.part = live.part = plants;
        float greenness = smoothstep(.1f, .3f, env.season) * (1 - smoothstep(.55f, .8f, env.season)) * (.35f + env.moisture);
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("tuft", i));
            float x = r.range(-ex + .3f, ex - .3f), y = r.range(-Y + .3f, Y - .3f);
            float n = gradient_noise(Vec3{x, y, 0} * .9f + offset);
            float bias = smoothstep(.9f, 2.4f, y + 1.1f * n) + .035f;
            if (margin(x, y) > .3f || !r.chance(bias) || oil(x, y) > .1f) continue;
            float size = r.range(.05f, .24f) * (.6f + .4f * bias) * (1 - .7f * soot);
            int blades = r.range_int(12, 30);
            bool green = r.chance(greenness);
            for (int j = 0; j < blades; ++j) {
                Vec2 d = r.disk();
                Vec3 b{x + d.x * .04f, y + d.y * .04f, 0}, lean{d.x + .15f, d.y, 0};
                b.z = ground(b.x, b.y) - .02f;
                float h = size * r.range(.5f, 1.2f), w = r.range(.0009f, .002f), tint = r.range(-.8f, .6f);
                auto& set = r.chance(.85f) == green ? live : dry;
                set.add_strand({b, b + lean * (.25f * h) + Vec3{0, 0, .62f * h}, b + lean * (.8f * h) + Vec3{0, 0, h}}, {w, w * .8f, .0001f}, tint);
            }
        }
        for (auto* set : {&dry, &live})
            if (!set->empty()) out.curves.push_back(std::move(*set));
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "downed_powerline_pole_wreck";
    out.category = "prop.hazard";
    Wreck w{out, seed, env, clampf(params.get_float("length", 9.6f), 7, 12)};
    w.timbers();
    w.crossarm();
    if (params.get_float("transformer", 1) > 0) w.transformer();
    w.lines();
    w.bed();

    CutoutVolume pad;
    pad.center = {0, -.15f, 0};
    pad.half_extents = {.5f * w.reach_m + .9f, 3.6f, 1};
    pad.target_z = -.022f;
    pad.blend_width = 1.8f;
    pad.surface_material = mat_id(B::SierraSoil);
    out.cutouts.push_back(pad);

    auto& h = out.terrain_hint;
    h.patch_radius = 20;
    h.slope_deg = 0;
    h.relief_amplitude = .012f;
    h.ground_material = h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 0;
    h.scatter_grass = true;
    h.grass_density = .6f;
    h.preferred_camera_dist = 13;
    h.preferred_target_z = .5f;

    geom_ops::populate_surface_attrs(out);
    for (auto& m : out.meshes)
        if (m.default_part == w.earth)
            for (size_t i = 0; i < m.attrs.size(); ++i) {
                auto& a = m.attrs[i];
                a.curvature = a.drip_factor = 0;
                a.moisture = .85f * w.oil(m.positions[i].x, m.positions[i].y);
            }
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
    out.estimated_mass_kg = 545;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("downed_powerline_pole_wreck", "prop.hazard",
                    "Snapped creosote utility pole across a gravel shoulder with crossarm, broken insulators, tangled conductors and leaking transformer",
                    generate_asset)
