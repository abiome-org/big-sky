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
};

constexpr float kStation = .15f; // Opening over the monument

struct Target {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float half;
    std::string label;
    float grime = saturate(.35f * env.age + .65f * env.weathering);
    Vec3 offset = Rng(seed.child("relief")).unit_sphere() * 23;
    Mesh sheet_{};

    PartId panel = out.register_part("Checkerboard panel", "geospatial.gcp_target");
    PartId hardware = out.register_part("Grommets and stakes", "geospatial.hardware");
    PartId mark = out.register_part("Survey monument disk", "geospatial.monument");
    PartId collar = out.register_part("Concrete collar", "geospatial.monument_collar");
    PartId tripod = out.register_part("Fiberglass tripod", "geospatial.tripod");
    PartId antenna = out.register_part("Prism and GNSS antenna", "geospatial.instrument");
    PartId earth = out.register_part("Raked gravel", "ground.gravel");
    PartId plants = out.register_part("Roadside grass", "vegetation.grass");

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = mix(rgb, Vec3{.17f, .14f, .1f}, .55f);
        m.roughness = rough;
        m.roughness_variation = .05f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.moisture_darkening = .12f;
        if (metal > .5f) m.mat_class = MaterialClass::Conductor;
        return out.custom_materials.register_material(m);
    }

    // Matte print stock: pigment is constant so the checkerboard corner stays sub-pixel sharp.
    Mat vinyl = [&] {
        auto m = out.custom_materials.get(finish("matte_target_print", {.6f, .6f, .59f}, .62f, .94f));
        // The "/ground" suffix selects the evaluator's porous-substrate path, which carries no wet film.
        m.name = "matte_target_vinyl/ground";
        m.ior = 1.28f; // Micro-etched print face, specified to kill sun glint
        return out.custom_materials.register_material(m);
    }();
    Mat ink = finish("stencil_ink", {.03f, .03f, .032f}, .04f, .8f);
    Mat brass = finish("weathered_brass", {.42f, .27f, .085f}, .55f, .42f, .85f);
    Mat stamped = finish("oxidized_stamping", {.05f, .034f, .016f}, .08f, .8f);
    Mat steel = finish("bright_steel", {.38f, .38f, .37f}, .4f, .38f, .85f);
    Mat aluminum = finish("anodized_aluminum", {.46f, .47f, .48f}, .52f, .4f, .8f);
    Mat yellow = finish("yellow_fiberglass", {.62f, .37f, .018f}, .6f, .46f, 0, .2f);
    Mat black = finish("black_polymer", {.018f, .018f, .02f}, .035f, .55f);
    Mat red = finish("survey_red", {.47f, .022f, .014f}, .5f, .42f, 0, .25f);
    Mat white = finish("survey_white", {.66f, .66f, .64f}, .68f, .42f, 0, .25f);
    Mat radome = finish("radome_polymer", {.58f, .59f, .57f}, .6f, .5f, 0, .1f);
    Mat glass = finish("silvered_prism", {.1f, .13f, .16f}, .2f, .08f, .5f, .9f);
    Mat pink = finish("flagging_tape", {.74f, .07f, .16f}, .62f, .5f);
    Mat lath = finish("pine_lath", {.36f, .25f, .13f}, .45f, .8f);
    Mat concrete = [&] {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = "monument_concrete";
        m.reflectance = Spectrum12::from_rgb_and_nir({.24f, .225f, .195f}, .27f);
        m.bump_scale = 95;
        return out.custom_materials.register_material(m);
    }();
    Mat gravel = [&] {
        auto m = out.custom_materials.get(mat_id(B::GravelRoad));
        m.name = "raked_gravel";
        return out.custom_materials.register_material(m);
    }();

    // The bed is raked flat beneath the panel and rejoins grade outside it.
    float reach() const { return half + .95f; }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float under = 1 - smoothstep(half - .02f, half + .1f, std::max(std::abs(x), std::abs(y)));
        float rough = .011f * fbm(p * 2.1f + offset, 3) + .005f * gradient_noise(p * 13 + offset);
        float well = 1 - smoothstep(kStation, kStation + .09f, std::hypot(x, y));
        return .008f + rough * (1 - .75f * under) - .016f * under - .05f * well;
    }
    // Residual fold lines from the storage bag, traction toward the stakes and a little lift between them.
    float drape(float x, float y) const {
        float sx = std::max(std::abs(x), std::abs(y));
        auto fold = [&](float t) {
            float d = std::abs(t - half / 1.5f * std::round(t / (half / 1.5f)));
            return .0042f * std::exp(-d / .035f);
        };
        float wave = .0026f * gradient_noise(Vec3{x * 3.1f, y * 1.7f, 2} + offset) +
                     .0014f * gradient_noise(Vec3{x * 9, y * 7, 5} + offset);
        float hem = sx > half - .04f ? .0016f : 0;
        float free = smoothstep(half * .55f, half, sx) * std::abs(std::sin(kPi * std::min(std::abs(x), std::abs(y)) / half * 2));
        float loose = (.006f + .05f * env.wind_damage) * free * (.6f + gradient_noise(Vec3{x * 2.3f, y * 2.3f, 8} + offset));
        return .0055f + fold(x) + fold(y) + wave + hem + loose;
    }

    void print() {
        Kit k("Checkerboard vinyl", panel);
        const int around = 96;
        std::vector<float> rings;
        for (int i = 0; i <= 78; ++i) rings.push_back(float(i) / 78);
        const float seam = half - .04f;
        for (int q = 0; q < 4; ++q) {
            Mesh m;
            m.default_material = vinyl;
            m.albedo_blend = 1;
            bool dark = q % 2 == 1;
            // Rings follow the square's max-norm, so the hem and the cut edge are exact grid lines.
            std::vector<float> stops;
            for (float t : rings) stops.push_back(t * (seam - .001f));
            stops.insert(stops.end(), {seam + .001f, half - .02f, half - .002f, half});
            int rows = stops.size();
            for (int j = 0; j < rows; ++j)
                for (int i = 0; i <= around; ++i) {
                    float a = kHalfPi * (q + float(i) / around);
                    Vec2 d{std::cos(a), std::sin(a)};
                    if (i == 0 || i == around) d = {std::round(d.x), std::round(d.y)};
                    float norm = std::max(std::abs(d.x), std::abs(d.y));
                    float s0 = kStation * norm;
                    float s = j < int(rings.size()) ? s0 + (seam - .001f - s0) * rings[j] : stops[j];
                    Vec3 p{d.x * s / norm, d.y * s / norm, 0};
                    p.z = j == rows - 1 ? -.012f : drape(p.x, p.y);
                    m.positions.push_back(p);
                    m.vertex_albedo.push_back(pigment(p, dark));
                    if (j && i) {
                        uint32_t c = m.positions.size() - 1, b = c - around - 1;
                        m.indices.insert(m.indices.end(), {b - 1, c, b, b - 1, c - 1, c});
                    }
                }
            k.add(std::move(m));
        }
        sheet_ = std::move(k.mesh);

        Kit t("Target identification", panel);
        auto on = [&](float cx, float cy) {
            return [this, cx, cy](float x, float y) {
                return Vec3{cx + x, cy + y, drape(cx + x, cy + y) + .0011f};
            };
        };
        float u = half / 1.2f;
        t.text(label, .2f * u, .04f * u, ink, on(-.6f * u, -.84f * u), .012f * u);
        t.text("SURVEY CONTROL", .058f * u, .011f * u, ink, on(.62f * u, 1.02f * u));
        t.text("DO NOT DISTURB", .058f * u, .011f * u, ink, on(.62f * u, .92f * u));

        CurveSet thread;
        thread.name = "Hem stitching";
        thread.material = vinyl;
        thread.part = panel;
        for (int side = 0; side < 4; ++side)
            for (float at = -half + .02f; at < half - .02f; at += .011f) {
                auto place = [&](float s) {
                    float e = half - .034f;
                    Vec3 p = side == 0 ? Vec3{s, e, 0} : side == 1 ? Vec3{s, -e, 0} : side == 2 ? Vec3{e, s, 0} : Vec3{-e, s, 0};
                    p.z = drape(p.x, p.y) + .0007f;
                    return p;
                };
                thread.add_strand({place(at), place(at + .007f)}, {.0007f, .0007f}, -.4f);
            }
        Prototype p;
        p.name = "Target panel";
        p.meshes.push_back(std::move(sheet_));
        p.meshes.push_back(std::move(t.mesh));
        p.curves.push_back(std::move(thread));
        out.instances.push_back({out.add_prototype(std::move(p)), {Mat4{}}, {{}}});
    }
    // Wind-blown fines settle along folds and near the hem. The centre is kept wiped for the photo.
    Vec4 pigment(Vec3 p, bool dark) const {
        Vec4 base = dark ? Vec4{.02f, .02f, .0215f, .026f} : Vec4{.63f, .628f, .612f, .65f};
        float edge = smoothstep(.45f, 1, std::max(std::abs(p.x), std::abs(p.y)) / half);
        float cloud = fbm(p * 2.7f + offset, 4);
        float fleck = smoothstep(.3f, .6f, gradient_noise(p * 31 + offset) + .3f * cloud);
        float dust = saturate((.05f + .26f * edge + .4f * cloud) * grime + .16f * fleck * grime);
        return mix(base, Vec4{.23f, .19f, .145f, .27f}, dust * (dark ? .17f : .42f));
    }

    uint32_t prototype(const char* name, Kit kit) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(kit.mesh));
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void fasteners() {
        Kit g("Brass grommet", hardware);
        g.lathe({{.0085f, -.002f}, {.0085f, .0022f}, {.0105f, .0034f}, {.0155f, .0032f}, {.0185f, .001f}, {.0185f, -.001f}}, 28, brass);
        uint32_t grommet = prototype("Brass grommet", std::move(g));
        Kit s("Steel ground stake", hardware);
        s.lathe({{.0055f, -.24f}, {.0055f, .012f}, {.019f, .012f}, {.02f, .014f}, {.02f, .0165f}, {.016f, .0185f}, {0, .0195f}}, 20, steel);
        uint32_t stake = prototype("Steel ground stake", std::move(s));
        Kit w("Spike washer", hardware);
        w.lathe({{.006f, .0036f}, {.027f, .0036f}, {.027f, .0062f}, {.006f, .0062f}}, 24, steel);
        uint32_t washer = prototype("Spike washer", std::move(w));
        int n = 0;
        for (int i = -2; i <= 2; ++i)
            for (int j = -2; j <= 2; ++j) {
                if (std::max(std::abs(i), std::abs(j)) != 2) continue;
                Rng r(seed.child("grommet", n++));
                Vec3 p{i * (half - .02f) / 2, j * (half - .02f) / 2, 0};
                p.z = drape(p.x, p.y);
                float yaw = r.uniform() * kTwoPi, lean = r.range(.02f, .13f);
                out.instances[grommet].add(Mat4::translation(p) * Mat4::rotation_z(yaw));
                if ((i + j) % 2) continue;
                InstanceState st;
                st.weathering = r.range(0, .4f);
                out.instances[washer].add(Mat4::translation(p) * Mat4::rotation_z(yaw), st);
                out.instances[stake].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean), st);
            }
    }

    void monument() {
        Kit c("Concrete collar", collar);
        c.lathe({{.19f, -.45f}, {.19f, -.034f}, {.176f, -.024f}, {.052f, -.021f}, {.05f, -.026f}, {.045f, -.03f}, {0, -.03f}}, 64,
                concrete);
        for (auto& p : c.mesh.positions)
            if (p.z > -.1f) p.z += .0022f * gradient_noise(p * 42 + offset);
        geom_ops::compute_normals(c.mesh);
        out.meshes.push_back(std::move(c.mesh));

        Kit d("Survey disk", mark);
        const float top = -.0125f, dome = .0035f, R = .045f;
        auto crown = [=](float r) { return top - dome * (r / R) * (r / R); };
        std::vector<Vec2> prof{{R - .002f, -.05f}, {R, -.024f}, {R, crown(R) - .0012f}};
        for (int i = 10; i >= 0; --i) prof.push_back({R * .975f * i / 10, crown(R * .975f * i / 10)});
        d.lathe(prof, 72, brass);
        auto face = [&](float x, float y) { return Vec3{x, y, crown(std::hypot(x, y)) + .00025f}; };
        auto ring = [&](float r, float w) {
            d.sheet(96, 1, stamped, [&](float u, float v) {
                return face((r + w * (v - .5f)) * std::cos(u * kTwoPi), (r + w * (v - .5f)) * std::sin(u * kTwoPi));
            });
        };
        ring(.0425f, .0008f);
        ring(.0285f, .0007f);
        ring(.0012f, .0024f);
        // Triangulation station symbol with the punched reference point at its centre.
        for (int i = 0; i < 3; ++i) {
            float a = kHalfPi + i * kTwoPi / 3, b = a + kTwoPi / 3;
            Vec2 p{.0115f * std::cos(a), .0115f * std::sin(a)}, q{.0115f * std::cos(b), .0115f * std::sin(b)};
            Vec2 n = Vec2{p.y - q.y, q.x - p.x} * (.0005f / length(q - p));
            d.sheet(8, 1, stamped, [&](float u, float v) {
                Vec2 x = p + (q - p) * u + n * (2 * v - 1);
                return face(x.x, x.y);
            });
        }
        auto arc = [&](std::string_view s, float r, bool low) {
            d.text(s, .0062f, .001f, stamped, [&](float x, float y) {
                float a = low ? -kHalfPi + x / r : kHalfPi - x / r, q = low ? r - y : r + y;
                return face(q * std::cos(a), q * std::sin(a));
            });
        };
        arc("GEODETIC CONTROL", .0355f, false);
        arc(label, .0355f, true);
        d.text("MARK", .0042f, .0007f, stamped, [&](float x, float y) { return face(x, y - .0165f); });
        out.meshes.push_back(std::move(d.mesh));
    }

    // Three-section legs: twin fiberglass rails above, sliding shank and steel shoe below.
    void instrument() {
        Vec3 base{half + .62f, -.42f * half, 0};
        const float head = 1.28f;
        Kit k("Survey tripod", tripod);
        Rng rng(seed.child("tripod"));
        float yaw = rng.range(.2f, .5f);
        k.frame = Mat4::translation(base);
        k.lathe({{.045f, head - .02f}, {.082f, head - .018f}, {.086f, head - .004f}, {.082f, head}, {.02f, head}}, 48, aluminum);
        k.rod({0, 0, head - .1f}, {0, 0, head}, .013f, .013f, steel);
        k.lathe({{.008f, head - .13f}, {.026f, head - .125f}, {.026f, head - .1f}, {.008f, head - .095f}}, 20, black);
        for (int i = 0; i < 3; ++i) {
            float a = yaw + i * kTwoPi / 3 + rng.range(-.05f, .05f), spread = rng.range(.52f, .6f);
            Vec3 out_dir{std::cos(a), std::sin(a), 0}, side{-out_dir.y, out_dir.x, 0};
            Vec3 hinge = out_dir * .078f + Vec3{0, 0, head - .028f};
            Vec3 foot = out_dir * spread;
            foot.z = ground(base.x + foot.x, base.y + foot.y) - .012f;
            auto at = [&](float t) { return hinge + (foot - hinge) * t; };
            Vec3 dir = normalize(foot - hinge), face = cross(side, dir);
            k.beam(hinge - side * .036f, hinge + side * .036f, .03f, .03f, aluminum);
            k.rod(hinge - side * .043f, hinge + side * .043f, .006f, .006f, steel, 10);
            for (float s : {-1.f, 1.f}) k.beam(at(0) + side * (s * .026f), at(.6f) + side * (s * .019f), .017f, .024f, yellow, face, .004f);
            k.beam(at(.05f) - side * .032f, at(.05f) + side * .032f, .034f, .03f, black, face);
            // Cam clamp and thumbscrew
            k.beam(at(.565f) , at(.625f), .068f, .036f, black, face, .005f);
            k.rod(at(.595f) + face * .015f, at(.595f) + face * .05f, .008f, .008f, steel, 10);
            k.beam(at(.595f) + face * .05f - dir * .022f, at(.595f) + face * .05f + dir * .022f, .008f, .012f, black, face);
            k.beam(at(.44f), at(.93f), .024f, .02f, yellow, face, .004f);
            k.rod(at(.9f), at(.955f), .017f, .016f, aluminum);
            k.rod(at(.955f), at(1) + dir * .05f, .014f, .003f, steel);
            k.beam(at(.935f), at(.935f) + out_dir * .055f, .026f, .008f, steel);
        }
        out.meshes.push_back(std::move(k.mesh));

        Kit s("Prism pole and GNSS antenna", antenna);
        s.frame = Mat4::translation(base);
        // Tribrach: base plate, three footscrews, upper plate, circular level.
        s.lathe({{0, head}, {.06f, head}, {.062f, head + .008f}, {.03f, head + .009f}}, 36, black);
        s.lathe({{.03f, head + .036f}, {.06f, head + .036f}, {.06f, head + .052f}, {.02f, head + .054f}}, 36, black);
        for (int i = 0; i < 3; ++i) {
            float a = yaw + .6f + i * kTwoPi / 3;
            Vec3 p{.045f * std::cos(a), .045f * std::sin(a), head + .007f};
            s.rod(p, p + Vec3{0, 0, .03f}, .012f, .012f, aluminum, 18);
        }
        float z = head + .054f;
        for (int i = 0; i < 6; ++i) {
            s.rod({0, 0, z}, {0, 0, z + .1f}, .0145f, .0145f, i % 2 ? white : red, 24);
            z += .1f;
        }
        s.lathe({{.0145f, z - .35f}, {.021f, z - .348f}, {.021f, z - .32f}, {.0145f, z - .318f}}, 24, black);
        // Reflector faces the hero side of the station.
        Mat4 tilt = Mat4::translation({0, 0, z - .235f}) * Mat4::rotation_z(.35f) * Mat4::rotation_x(-kHalfPi);
        s.box({0, .012f, z - .235f}, {.03f, .03f, .11f}, black);
        s.lathe({{.0f, .02f}, {.03f, .034f}, {.034f, .062f}, {.038f, .062f}, {.04f, .03f}, {.03f, .012f}}, 36, black, tilt);
        s.lathe({{.0315f, .058f}, {0, .058f}}, 6, glass, tilt);
        for (int i = 0; i < 4; ++i) {
            Mat4 old = s.frame;
            s.frame = old * tilt * Mat4::rotation_z(i * kHalfPi) * Mat4::translation({0, 0, .03f});
            s.sheet(6, 4, i % 2 ? white : red, [](float u, float v) {
                float a = u * kHalfPi, r0 = .041f, r1 = .088f;
                float sq = 1 / std::max(std::cos(a), std::sin(a));
                float r = r0 + (r1 * std::min(sq, 1.22f) - r0) * v;
                return Vec3{r * std::cos(a), r * std::sin(a), 0};
            });
            s.frame = old;
        }
        // Antenna: threaded adapter, ground plane skirt, status band and radome.
        s.lathe({{.0145f, z}, {.02f, z}, {.02f, z + .025f}, {.05f, z + .028f}, {.088f, z + .04f}, {.093f, z + .052f}, {.093f, z + .062f}}, 56, black);
        s.lathe({{.093f, z + .062f}, {.094f, z + .064f}, {.0935f, z + .076f}, {.086f, z + .094f}, {.07f, z + .107f}, {.045f, z + .116f}, {.02f, z + .1195f}, {0, z + .12f}}, 56, radome);
        s.lathe({{.0942f, z + .064f}, {.0946f, z + .066f}, {.0946f, z + .071f}, {.094f, z + .073f}}, 56, red);
        out.meshes.push_back(std::move(s.mesh));
    }

    void witness() {
        Rng r(seed.child("witness"));
        Vec3 p{half * .1f, -half - .33f, 0};
        Vec3 lean{r.range(-.03f, .03f), r.range(.0f, .05f), 1};
        Kit k("Witness lath", hardware);
        k.beam(p - lean * .22f, p + lean * .72f, .038f, .009f, lath, {.35f, 1, 0}, .001f);
        Vec3 knot = p + lean * .63f;
        k.lathe({{.0215f, -.009f}, {.023f, 0}, {.0215f, .009f}}, 14, pink, Mat4::translation(knot));
        for (int i = 0; i < 2; ++i) {
            float a = r.range(-.5f, .9f), len = r.range(.2f, .3f);
            Vec3 d{std::cos(a), std::sin(a), 0}, s{-d.y, d.x, 0};
            k.sheet(16, 2, pink, [&](float u, float v) {
                float swing = .06f * std::sin(u * 5 + i) * u;
                return knot + d * (.022f + len * .55f * u) + s * swing + Vec3{0, 0, .024f * (v - .5f) - len * .85f * u * u};
            });
        }
        out.meshes.push_back(std::move(k.mesh));
    }

    void bed() {
        Kit k("Raked gravel", earth);
        const float R = reach();
        const int n = 220;
        k.sheet(n, n, gravel, [&](float u, float v) {
            Vec3 p{(2 * u - 1) * (R + .9f), (2 * v - 1) * (R + .9f), 0};
            p.x += .3f;
            return Vec3{p.x, p.y, ground(p.x, p.y) - .09f * smoothstep(0, .9f, margin(p.x, p.y))};
        });
        // The collar sits in a clean opening rather than poking through a buried sheet.
        auto& idx = k.mesh.indices;
        std::vector<uint32_t> keep;
        for (size_t i = 0; i < idx.size(); i += 3) {
            Vec3 c = (k.mesh.positions[idx[i]] + k.mesh.positions[idx[i + 1]] + k.mesh.positions[idx[i + 2]]) / 3;
            if (std::hypot(c.x, c.y) < .15f) continue;
            keep.insert(keep.end(), {idx[i], idx[i + 1], idx[i + 2]});
        }
        idx = std::move(keep);
        k.mesh.face_materials.resize(idx.size() / 3);
        k.mesh.face_parts.resize(idx.size() / 3);
        for (size_t i = 0; i < k.mesh.positions.size(); ++i)
            k.mesh.attrs[i].color_jitter = clampf(gradient_noise(k.mesh.positions[i] * 2.37f + offset), -1, 1);
        out.meshes.push_back(std::move(k.mesh));

        std::vector<uint32_t> stones;
        for (int i = 0; i < 5; ++i) {
            RockOptions o;
            o.subdivisions = 1;
            o.material = i % 2 ? mat_id(B::GravelRoad) : mat_id(B::SierraGranite);
            o.part = earth;
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones.push_back(out.add_prototype(std::move(p)));
            out.instances.push_back({stones.back(), {}, {}});
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("chip", i));
            float x = r.range(-R - .3f, R + .8f), y = r.range(-R - .3f, R + .3f);
            float square = std::max(std::abs(x), std::abs(y));
            bool strewn = square < half + .02f;
            // A few chips are kicked onto the panel; none lie near the measured corner.
            if (strewn && (square < half * .5f || !r.chance(.02f))) continue;
            if (margin(x, y) > .2f) continue;
            float size = .004f + .022f * std::pow(r.uniform(), 2.6f);
            if (strewn) size = std::min(size, .008f);
            float yaw = r.uniform() * kTwoPi, sy = r.range(.55f, .95f), sz = r.range(.4f, .75f);
            float z = strewn ? drape(x, y) + size * .3f : ground(x, y) + size * .12f;
            InstanceState st;
            float tone = r.range(.55f, 1.15f);
            st.tint_scale = Vec3{tone, tone * r.range(.94f, 1.0f), tone * r.range(.85f, .98f)};
            out.instances[stones[r.range_int(0, 4)]].add(
                Mat4::translation({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sy, size * sz}), st);
        }
    }
    float margin(float x, float y) const {
        float d = std::max(std::abs(x - .3f) - .3f, std::abs(y)) - reach();
        return d + .1f + .55f * fbm(Vec3{x, y, 3} * 1.6f + offset, 3);
    }

    void grass() {
        CurveSet dry, live;
        dry.material = mat_id(B::DryGrass);
        live.material = mat_id(B::LiveGrass);
        dry.name = live.name = "Roadside grass";
        dry.part = live.part = plants;
        float greenness = smoothstep(.1f, .3f, env.season) * (1 - smoothstep(.5f, .8f, env.season)) * (.3f + env.moisture);
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("tuft", i));
            float x = r.range(-reach() - .4f, reach() + .9f), y = r.range(-reach() - .4f, reach() + .4f);
            if (std::max(std::abs(x), std::abs(y)) < half + .2f) continue;
            float size = r.range(.04f, .13f);
            int blades = r.range_int(14, 34);
            for (int j = 0; j < blades; ++j) {
                Vec2 d = r.disk();
                Vec3 lean{d.x, d.y, 0};
                float h = size * r.range(.5f, 1.2f), w = r.range(.0007f, .0016f);
                Vec3 b{x + d.x * .03f, y + d.y * .03f, 0};
                b.z = ground(b.x, b.y) - .02f;
                float tint = r.range(-.7f, .6f);
                auto& set = r.chance(greenness) ? live : dry;
                set.add_strand({b, b + lean * (.2f * h) + Vec3{0, 0, .62f * h}, b + lean * (.75f * h) + Vec3{0, 0, h}}, {w, w * .8f, .0001f}, tint);
            }
        }
        for (auto* set : {&dry, &live})
            if (!set->empty()) out.curves.push_back(std::move(*set));
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "aerial_photogrammetry_gcp_target";
    out.category = "prop.geospatial";
    float size = clampf(params.get_float("size", 2.4f), 1.2f, 4.f);
    std::string label = params.get_string("label", "GCP-07");
    Target t{out, seed, env, size * .5f, label};
    t.print();
    t.fasteners();
    t.monument();
    if (params.get_float("tripod", 1) > 0) t.instrument();
    t.witness();
    t.bed();
    t.grass();

    // Excavate the working surface slightly so the raked bed, not the terrain, shows through the opening.
    CutoutVolume pad;
    pad.center = {.3f, 0, 0};
    pad.half_extents = {t.half + .45f, t.half + .15f, 1};
    pad.target_z = -.07f;
    pad.blend_width = .35f;
    pad.surface_material = mat_id(B::GravelRoad);
    out.cutouts.push_back(pad);

    auto& h = out.terrain_hint;
    h.patch_radius = 12;
    h.slope_deg = 0;
    h.relief_amplitude = .025f;
    h.ground_material = mat_id(B::GravelRoad);
    h.accent_material = mat_id(B::GravelRoad);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 6.5f;
    h.preferred_target_z = .6f;

    geom_ops::populate_surface_attrs(out);
    for (auto& m : out.meshes)
        if (m.default_part == t.earth)
            for (auto& a : m.attrs) a.curvature = a.drip_factor = 0;
    // Soiling is already in the panel's pigment, and light humidity beads on vinyl instead of soaking
    // in. Cancel the ambient response so the two tones keep their printed contrast.
    for (auto& p : out.prototypes)
        for (auto& m : p.meshes)
            if (m.default_part == t.panel)
                for (auto& a : m.attrs) {
                    a.wear = -1;
                    a.moisture = -.3f;
                    a.drip_factor = 0;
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
    out.estimated_mass_kg = 88;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aerial_photogrammetry_gcp_target", "prop.geospatial",
                    "Matte checkerboard photogrammetry control target over a brass survey disk, with tripod, prism and GNSS antenna",
                    generate_asset)
