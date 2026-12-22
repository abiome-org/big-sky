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
};


constexpr const char* kLabel[4]{"4%", "12%", "32%", "64%"};

struct Array {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float length_m, depth_m;
    float gap = .26f;
    float width = (length_m - 3 * gap) / 4;
    float hem = .055f;
    Vec3 offset = Rng(seed.child("relief")).unit_sphere() * 29;

    PartId cloth[4]{out.register_part("Reference tarp 4 percent", "geospatial.radiometric_target_04"),
                    out.register_part("Reference tarp 12 percent", "geospatial.radiometric_target_12"),
                    out.register_part("Reference tarp 32 percent", "geospatial.radiometric_target_32"),
                    out.register_part("Reference tarp 64 percent", "geospatial.radiometric_target_64")};
    PartId rigging = out.register_part("Grommets, cords and pegs", "geospatial.hardware");
    PartId ballast = out.register_part("Sandbags", "geospatial.ballast");
    PartId meter = out.register_part("Field spectroradiometer", "geospatial.instrument");
    PartId kitcase = out.register_part("Transit case", "geospatial.case");
    PartId earth = out.register_part("Compacted soil", "ground.soil");
    PartId plants = out.register_part("Sparse dry grass", "vegetation.grass");

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = mix(rgb, Vec3{.2f, .15f, .1f}, .5f);
        m.roughness = rough;
        m.roughness_variation = .05f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.moisture_darkening = .15f;
        if (metal > .5f) m.mat_class = MaterialClass::Conductor;
        return out.custom_materials.register_material(m);
    }
    // Spectrally flat from 400 to 950 nm. The low index suppresses the interface term,
    // which would otherwise add about 0.01 to every step and lift the 4% panel by a quarter.
    Mat lambertian(const char* name, float r) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        // The "/ground" suffix selects the evaluator's porous-substrate path, which carries no
        // specular rain film. Ambient humidity would otherwise coat the panels.
        m.name = std::string(name) + "/ground";
        m.reflectance = Spectrum12(r);
        m.weathering_tint = Vec3(r);
        m.roughness = .97f;
        m.roughness_variation = 0;
        m.ior = 1.05f;
        m.metallic = m.coat_weight = m.bump_strength = 0;
        m.moisture_darkening = .3f;
        m.density_kg_m3 = 620;
        return out.custom_materials.register_material(m);
    }
    Mat panel[4]{lambertian("reference_tarp_04", .04f), lambertian("reference_tarp_12", .12f),
                 lambertian("reference_tarp_32", .32f), lambertian("reference_tarp_64", .64f)};
    Mat spectralon = lambertian("white_reference_plaque", .95f);
    Mat brass = finish("brass_grommet", {.45f, .29f, .09f}, .55f, .4f, .85f);
    Mat steel = finish("zinc_steel", {.36f, .37f, .38f}, .4f, .42f, .85f);
    Mat rope = finish("braided_cord", {.42f, .4f, .34f}, .5f, .9f);
    Mat label = finish("sewn_label", {.62f, .61f, .57f}, .66f, .85f);
    Mat ink = finish("label_ink", {.02f, .02f, .024f}, .03f, .8f);
    Mat black = finish("black_anodized", {.02f, .02f, .022f}, .03f, .45f);
    Mat rubber = finish("black_rubber", {.022f, .021f, .02f}, .03f, .85f);
    Mat shell = finish("case_polymer", {.028f, .029f, .03f}, .045f, .52f);
    Mat foam = finish("case_foam", {.035f, .035f, .037f}, .05f, .98f);
    Mat body = finish("instrument_enamel", {.36f, .37f, .36f}, .4f, .45f, 0, .15f);
    Mat screen = finish("instrument_display", {.05f, .08f, .09f}, .05f, .12f, 0, .8f);
    Mat sack = [&] {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = "woven_sandbag";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .27f, .175f}, .42f);
        m.weathering_tint = {.2f, .15f, .09f};
        m.bump_scale = 150;
        m.bump_strength = .2f;
        m.roughness = .93f;
        return out.custom_materials.register_material(m);
    }();
    Mat soil = [&] {
        auto m = out.custom_materials.get(mat_id(B::SierraSoil));
        m.name = "compacted_playa_soil";
        return out.custom_materials.register_material(m);
    }();

    float centre(int i) const { return (i - 1.5f) * (width + gap); }
    // Distance outside the graded footprint.
    float outside(float x, float y) const {
        float dx = std::abs(x) - .5f * length_m, dy = std::max(y - .5f * depth_m - 1.5f, -y - .5f * depth_m);
        return std::max(dx, dy);
    }
    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float worked = smoothstep(.1f, 1.2f, outside(x, y));
        return .008f * worked + (.002f + .014f * worked) * fbm(p * 1.9f + offset, 4) + .0022f * gradient_noise(p * 17 + offset);
    }
    // Cloth under tension: millimetre ripple only, so facets stay within half a degree of level.
    float lie(float x, float y) const {
        return .011f + .0011f * gradient_noise(Vec3{x * .9f, y * .6f, 3} + offset) + .0005f * gradient_noise(Vec3{x * 5, y * 4, 6} + offset);
    }

    void tarps() {
        for (int i = 0; i < 4; ++i) {
            const float w = .5f * width, d = .5f * depth_m;
            auto stops = [&](float half, int n) {
                std::vector<float> s{-half, -half + .001f, -half + hem, -half + hem + .001f};
                for (int k = 1; k < n; ++k) s.push_back(lerpf(-half + hem, half - hem, float(k) / n));
                s.insert(s.end(), {half - hem - .001f, half - hem, half - .001f, half});
                return s;
            };
            auto xs = stops(w, 40), ys = stops(d, 84);
            Mesh m;
            m.name = "Reference tarp";
            m.default_material = panel[i];
            m.default_part = cloth[i];
            for (size_t b = 0; b < ys.size(); ++b)
                for (size_t a = 0; a < xs.size(); ++a) {
                    float x = xs[a], y = ys[b], edge = std::min(w - std::abs(x), d - std::abs(y));
                    float z = lie(centre(i) + x, y) + (edge < hem + .0004f ? .0018f : 0);
                    m.positions.push_back({centre(i) + x, y, edge < .0005f ? -.002f : z});
                    if (a && b) {
                        uint32_t c = m.positions.size() - 1, e = c - xs.size();
                        m.indices.insert(m.indices.end(), {e - 1, e, c, e - 1, c, c - 1});
                    }
                }
            CurveSet seam;
            seam.name = "Lockstitched hem";
            seam.material = panel[i];
            seam.part = cloth[i];
            for (int side = 0; side < 4; ++side) {
                float run = side < 2 ? w : d, across = (side < 2 ? d : w) - hem + .007f, sign = side % 2 ? 1.f : -1.f;
                for (float t = -run + .03f; t < run - .03f; t += .016f) {
                    auto at = [&](float s) {
                        Vec3 p = side < 2 ? Vec3{s, sign * across, 0} : Vec3{sign * across, s, 0};
                        p.x += centre(i);
                        p.z = lie(p.x, p.y) + .0024f;
                        return p;
                    };
                    seam.add_strand({at(t), at(t + .011f)}, {.0008f, .0008f}, 0);
                }
            }
            Prototype p;
            p.name = "Reference tarp";
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(seam));
            out.instances.push_back({out.add_prototype(std::move(p)), {Mat4{}}, {{}}});

            Kit tag("Reflectance label", cloth[i]);
            Vec3 at{centre(i) - w + .2f, d - .5f * hem, 0};
            auto place = [&](float lift) {
                return [this, at, lift](float x, float y) {
                    // Lettering reads from the operator's side of the array.
                    Vec3 q{at.x - x, at.y - y, 0};
                    q.z = lie(q.x, q.y) + .0018f + lift;
                    return q;
                };
            };
            auto on = place(.0008f);
            tag.sheet(6, 1, label, [&](float u, float v) { return on(.15f * (u - .5f), .044f * (v - .5f)); });
            tag.text(kLabel[i], .03f, .005f, ink, place(.0014f));
            out.meshes.push_back(std::move(tag.mesh));
        }
    }

    uint32_t prototype(Kit kit) {
        Prototype p;
        p.name = kit.mesh.name;
        p.meshes.push_back(std::move(kit.mesh));
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void lashings() {
        Kit g("Brass grommet", rigging);
        g.lathe({{.008f, -.001f}, {.008f, .0024f}, {.01f, .0034f}, {.0145f, .0032f}, {.017f, .001f}}, 24, brass);
        uint32_t grommet = prototype(std::move(g));
        Kit s("Angle peg", rigging);
        s.beam({0, 0, -.22f}, {0, 0, .055f}, .022f, .003f, steel, {0, 1, 0}, .001f);
        s.beam({0, .0095f, -.22f}, {0, .0095f, .055f}, .003f, .019f, steel, {0, 1, 0}, .001f);
        s.box({0, .006f, .055f}, {.026f, .026f, .005f}, steel, .001f);
        uint32_t peg = prototype(std::move(s));

        CurveSet cord;
        cord.name = "Tension cords";
        cord.type = CurveSet::CurveType::RoundBSpline;
        cord.material = rope;
        cord.part = rigging;
        const float w = .5f * width, d = .5f * depth_m, in = .5f * hem;
        int n = 0;
        auto eye = [&](float x, float y) {
            Vec3 p{x, y, lie(x, y) + .0018f};
            Rng r(seed.child("grommet", n++));
            float yaw = r.uniform() * kTwoPi;
            out.instances[grommet].add(Mat4::translation(p) * Mat4::rotation_z(yaw));
            return p + Vec3{0, 0, .004f};
        };
        auto lash = [&](Vec3 from, Vec3 dir) {
            Rng r(seed.child("lash", n));
            float reach = r.range(.27f, .36f), skew = r.range(-.05f, .05f);
            Vec3 foot = from + dir * reach + Vec3{-dir.y, dir.x, 0} * skew;
            foot.z = ground(foot.x, foot.y) - .012f;
            float lean = r.range(.22f, .42f), yaw = std::atan2(dir.y, dir.x);
            InstanceState st;
            st.weathering = r.range(0, .5f);
            out.instances[peg].add(Mat4::translation(foot) * Mat4::rotation_z(yaw) * Mat4::rotation_y(lean), st);
            Vec3 tie = foot + dir * .012f + Vec3{0, 0, .04f};
            Vec3 side = Vec3{-dir.y, dir.x, 0} * .004f;
            cord.add_strand({from - dir * .008f - Vec3{0, 0, .008f}, from, from + (tie - from) * .3f + side, from + (tie - from) * .7f + side, tie, tie + dir * .014f},
                            {.0026f, .0026f, .0026f, .0026f, .0026f, .0026f}, r.range(-.4f, .4f));
            cord.add_strand({from + side * 2, from + (tie - from) * .35f - side, from + (tie - from) * .72f - side, tie}, {.0026f, .0026f, .0026f, .0026f}, 0);
            // Slack tail from the hitch
            float a = r.range(-1.2f, 1.2f);
            Vec3 t = Vec3{dir.x * std::cos(a) - dir.y * std::sin(a), dir.x * std::sin(a) + dir.y * std::cos(a), 0};
            cord.add_strand({tie, tie + t * .03f - Vec3{0, 0, .02f}, tie + t * .07f - Vec3{0, 0, .035f}, tie + t * .13f + side * 6 - Vec3{0, 0, .036f}},
                            {.0025f, .0025f, .0025f, .0022f}, .2f);
        };
        const int across = 5, along = 11;
        std::vector<Vec3> left, right;
        for (int i = 0; i < 4; ++i) {
            float cx = centre(i);
            for (float side : {-1.f, 1.f}) {
                for (int k = 0; k <= across; ++k) {
                    Vec3 e = eye(cx + lerpf(-w + in, w - in, float(k) / across), side * (d - in));
                    lash(e, {0, side, 0});
                }
            }
            left.clear();
            for (int k = 1; k < along; ++k) {
                float y = lerpf(-d + in, d - in, float(k) / along);
                left.push_back(eye(cx - w + in, y));
                if (i == 0) lash(left.back(), {-1, 0, 0});
            }
            // Adjacent hems are laced to one another so neither tarp can creep.
            if (i) {
                std::vector<Vec3> path;
                std::vector<float> radii;
                for (size_t k = 0; k < left.size(); ++k) {
                    Vec3 a = right[k], b = left[k];
                    for (Vec3 p : {a - Vec3{.014f, 0, .009f}, a, a + (b - a) * .5f, b, b + Vec3{.014f, 0, -.009f}}) {
                        path.push_back(p);
                        radii.push_back(.0027f);
                    }
                    if (k + 1 < left.size()) {
                        path.push_back(lerp(b, right[k + 1], .5f) - Vec3{0, 0, .004f});
                        radii.push_back(.0027f);
                    }
                }
                cord.add_strand(path, radii, 0);
            }
            right.clear();
            for (int k = 1; k < along; ++k) {
                float y = lerpf(-d + in, d - in, float(k) / along);
                right.push_back(eye(cx + w - in, y));
                if (i == 3) lash(right.back(), {1, 0, 0});
            }
        }
        out.curves.push_back(std::move(cord));

        for (int v = 0; v < 2; ++v) {
            Kit bag("Sandbag", ballast);
            bag.sandbag(seed.child("sack", v), sack, rope);
            bags[v] = prototype(std::move(bag));
        }
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f})
                for (int k = 0; k < 2; ++k) {
                    Rng r(seed.child("ballast", n++));
                    // Bags bear on the hem corner and leave the measured face clear.
                    float x = sx * (.5f * length_m + (k ? -.2f : .14f)), y = sy * (d + (k ? .17f : -.12f));
                    float yaw = (k ? 0 : kHalfPi) + r.range(-.2f, .2f), tone = r.range(.82f, 1.1f);
                    InstanceState st;
                    st.tint_scale = Vec3(tone);
                    out.instances[bags[(k + (sx > 0)) % 2]].add(Mat4::translation({x, y, ground(x, y) + .002f}) * Mat4::rotation_z(yaw), st);
                }
    }
    uint32_t bags[2]{};

    // Contact spectroradiometer: fibre pistol on a boom over the white plaque, electronics in a transit case.
    void station() {
        Rng rng(seed.child("station"));
        Vec3 base{-.28f * length_m, .5f * depth_m + 1.55f, 0};
        Kit k("Instrument tripod", meter);
        k.frame = Mat4::translation(base) * Mat4::rotation_z(rng.range(-.15f, .15f));
        const float top = 1.16f;
        for (int i = 0; i < 3; ++i) {
            float a = .5f + i * kTwoPi / 3, spread = .47f;
            Vec3 d{std::cos(a), std::sin(a), 0};
            Vec3 hinge = d * .035f + Vec3{0, 0, top - .05f}, foot = d * spread;
            auto leg = [&](float t) { return lerp(hinge, foot, t); };
            k.rod(leg(0), leg(.42f), .0145f, .0145f, black, 16);
            k.rod(leg(.38f), leg(.45f), .0175f, .0175f, rubber, 16);
            k.rod(leg(.42f), leg(.72f), .0115f, .0115f, steel, 14);
            k.rod(leg(.69f), leg(.745f), .0145f, .0145f, rubber, 16);
            k.rod(leg(.72f), leg(.975f), .009f, .009f, steel, 12);
            k.rod(leg(.96f), leg(1) - Vec3{0, 0, .004f}, .012f, .016f, rubber, 14);
            k.rod(leg(.5f), {0, 0, .62f}, .006f, .006f, black, 8);
            k.box(hinge, {.045f, .045f, .04f}, black, .006f, Mat4::rotation_z(a));
        }
        k.rod({0, 0, .58f}, {0, 0, top + .1f}, .012f, .012f, steel, 16);
        k.rod({0, 0, top - .08f}, {0, 0, top - .02f}, .036f, .036f, black, 24);
        k.rod({0, 0, top + .05f}, {0, 0, top + .12f}, .022f, .022f, black, 20);
        k.rod({0, 0, top + .085f}, {.07f, -.07f, top + .06f}, .006f, .005f, black, 10);
        const Vec3 pivot{0, 0, top + .1f}, tip{-.72f, .1f, top + .13f};
        k.rod(pivot + (pivot - tip) * .32f, tip, .0105f, .0105f, steel, 14);
        k.rod(pivot + (pivot - tip) * .33f, pivot + (pivot - tip) * .23f, .03f, .03f, rubber, 20);
        // Pistol grip with the bare fore-optic looking straight down
        k.box(tip + Vec3{0, 0, -.012f}, {.036f, .036f, .05f}, black, .006f);
        k.lathe({{0, .03f}, {.015f, .03f}, {.0165f, -.02f}, {.013f, -.07f}, {.009f, -.11f}, {.007f, -.112f}, {0, -.108f}}, 24, black, Mat4::translation(tip + Vec3{0, 0, -.03f}));
        k.beam(tip + Vec3{0, .01f, -.03f}, tip + Vec3{.02f, .11f, -.06f}, .024f, .03f, rubber, {0, 0, 1}, .008f);
        // White reference plaque levelled on its own stand
        Vec3 stand{tip.x, tip.y, 0};
        const float deck = .46f;
        for (int i = 0; i < 3; ++i) {
            float a = 1.1f + i * kTwoPi / 3;
            k.rod(stand + Vec3{0, 0, .3f}, stand + Vec3{.2f * std::cos(a), .2f * std::sin(a), -.006f}, .007f, .006f, black, 10);
        }
        k.rod(stand + Vec3{0, 0, .27f}, stand + Vec3{0, 0, deck}, .012f, .012f, black, 14);
        k.box(stand + Vec3{0, 0, deck + .008f}, {.29f, .29f, .016f}, black, .003f);
        k.box(stand + Vec3{0, 0, deck + .0185f}, {.254f, .254f, .008f}, spectralon, .001f);
        Vec3 lead = k.frame.transform_point(tip + Vec3{.02f, .02f, 0}), joint = k.frame.transform_point(pivot);
        out.meshes.push_back(std::move(k.mesh));

        Kit c("Transit case", kitcase);
        Vec3 spot = base + Vec3{.86f, .06f, 0};
        c.frame = Mat4::translation(spot) * Mat4::rotation_z(.3f + rng.range(-.1f, .1f));
        const float W = .56f, D = .43f, H = .2f, t = .014f;
        c.box({0, 0, .012f}, {W, D, .024f}, shell, .008f);
        for (float s : {-1.f, 1.f}) {
            c.box({s * .5f * (W - t), 0, .5f * H}, {t, D, H}, shell, .005f);
            c.box({0, s * .5f * (D - t), .5f * H}, {W, t, H}, shell, .005f);
            c.box({s * .5f * (W + .004f), 0, H - .012f}, {.02f, D + .03f, .022f}, shell, .004f);
            c.box({0, s * .5f * (D + .004f), H - .012f}, {W + .03f, .02f, .022f}, shell, .004f);
            for (int i = 0; i < 5; ++i) c.box({(i - 2) * .115f, s * .5f * (D + .007f), .085f}, {.03f, .012f, .145f}, shell, .004f);
            // Latches and stainless padlock tabs
            c.box({s * .17f, .5f * D + .022f, H - .035f}, {.052f, .018f, .06f}, shell, .005f);
            c.box({s * .245f, .5f * D + .013f, H - .012f}, {.026f, .022f, .01f}, steel, .002f);
        }
        c.box({0, 0, .1f}, {W - 2 * t, D - 2 * t, .15f}, foam, .004f);
        c.box({-.07f, .01f, .165f}, {.3f, .24f, .062f}, body, .012f);
        c.box({-.1f, .03f, .1975f}, {.13f, .095f, .004f}, screen, .001f);
        for (int i = 0; i < 4; ++i) c.box({.012f, .065f - .03f * i, .1985f}, {.026f, .015f, .006f}, i ? rubber : steel, .002f);
        c.lathe({{.017f, 0}, {.017f, .018f}, {.013f, .02f}, {.013f, .03f}, {0, .03f}}, 20, steel, Mat4::translation({.03f, -.07f, .194f}));
        c.box({.185f, .02f, .172f}, {.12f, .2f, .02f}, rubber, .008f);
        c.tube({{-.07f, .5f * D + .012f, .14f}, {-.055f, .5f * D + .045f, .132f}, {.055f, .5f * D + .045f, .132f}, {.07f, .5f * D + .012f, .14f}}, .009f, rubber);
        // Lid falls back past vertical on its hinge
        Mat4 body_frame = c.frame;
        c.frame = body_frame * Mat4::translation({0, -.5f * D - .008f, H}) * Mat4::rotation_x(1.86f);
        c.box({0, .5f * D, .068f}, {W, D, .014f}, shell, .006f);
        for (float s : {-1.f, 1.f}) {
            c.box({s * .5f * (W - t), .5f * D, .035f}, {t, D, .07f}, shell, .004f);
            c.box({0, .5f * D + s * .5f * (D - t), .035f}, {W, t, .07f}, shell, .004f);
        }
        c.box({0, .5f * D, .05f}, {W - .03f, D - .03f, .03f}, foam, .004f);
        for (int i = 0; i < 7; ++i) c.box({(i - 3) * .068f, .5f * D, .028f}, {.03f, D - .06f, .02f}, foam, .008f);
        for (int i = 0; i < 4; ++i) c.box({(i - 1.5f) * .12f, .5f * D, .077f}, {.05f, D - .08f, .008f}, shell, .003f);
        c.frame = body_frame;
        Vec3 port = c.frame.transform_point({.03f, -.07f, .225f});
        out.meshes.push_back(std::move(c.mesh));

        CurveSet fibre;
        fibre.name = "Fibre optic lead";
        fibre.type = CurveSet::CurveType::RoundBSpline;
        fibre.material = rubber;
        fibre.part = meter;
        Vec3 sag = lerp(joint, port, .5f);
        std::vector<Vec3> path{lead, lerp(lead, joint, .3f) - Vec3{0, 0, .07f}, lerp(lead, joint, .75f) - Vec3{0, 0, .06f}, joint - Vec3{0, .02f, .03f},
                               lerp(joint, sag, .5f) - Vec3{0, -.03f, .32f}, Vec3{sag.x, sag.y + .07f, .3f}, lerp(sag, port, .65f) + Vec3{0, .04f, -.38f}, port + Vec3{0, 0, .1f}, port + Vec3{0, 0, .03f}, port};
        fibre.add_strand(path, std::vector<float>(path.size(), .0045f));
        out.curves.push_back(std::move(fibre));
    }

    float margin(float x, float y) const { return outside(x, y) - .95f + .75f * fbm(Vec3{x, y, 3} * .9f + offset, 3); }
    void bed() {
        Kit k("Compacted soil", earth);
        const float X = .5f * length_m + 2, Y0 = -.5f * depth_m - 2, Y1 = .5f * depth_m + 3.5f;
        k.sheet(400, 300, soil, [&](float u, float v) {
            Vec3 p{lerpf(-X, X, u), lerpf(Y0, Y1, v), 0};
            p.z = ground(p.x, p.y) - .09f * smoothstep(0, 1.1f, margin(p.x, p.y));
            return p;
        });
        Mesh& m = k.mesh;
        m.albedo_blend = 1;
        const auto& native = out.custom_materials.get(soil).reflectance;
        Vec4 base{native.to_linear_srgb(), native.nir_850nm()};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            // Foot traffic around the array buffs a pale crust that fades into the undisturbed surface.
            float d = outside(p.x, p.y);
            float tread = (1 - smoothstep(-.1f, .95f, d + .5f * fbm(p * 1.3f + offset, 3))) * (.55f + .5f * fbm(p * 2.6f + offset, 3));
            m.vertex_albedo.push_back(mix(base, Vec4{.19f, .143f, .094f, .27f}, saturate(tread)));
            m.attrs[i].color_jitter = clampf(gradient_noise(p * 2.37f + offset), -1, 1);
        }
        out.meshes.push_back(std::move(m));

        std::vector<uint32_t> stones;
        for (int i = 0; i < 4; ++i) {
            RockOptions o;
            o.subdivisions = 1;
            o.material = i % 2 ? mat_id(B::GravelRoad) : mat_id(B::SierraGranite);
            o.part = earth;
            Prototype p;
            p.name = "Pebble";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones.push_back(out.add_prototype(std::move(p)));
            out.instances.push_back({stones.back(), {}, {}});
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("pebble", i));
            float x = r.range(-X, X), y = r.range(Y0, Y1);
            float raked = outside(x, y);
            if (raked < .03f && y < .5f * depth_m + .05f) continue;
            if (margin(x, y) > .3f || !r.chance(.35f + .6f * smoothstep(.2f, 1, raked))) continue;
            float size = .004f + .024f * std::pow(r.uniform(), 3.4f);
            float yaw = r.uniform() * kTwoPi, sy = r.range(.55f, .95f), sz = r.range(.35f, .7f), tone = r.range(.45f, 1);
            InstanceState st;
            st.tint_scale = {tone, tone * .92f, tone * .82f};
            out.instances[stones[r.range_int(0, 3)]].add(Mat4::translation({x, y, ground(x, y) + .1f * size}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sy, size * sz}), st);
        }

        CurveSet dry;
        dry.name = "Sparse dry grass";
        dry.material = mat_id(B::DryGrass);
        dry.part = plants;
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("tuft", i));
            float x = r.range(-X, X), y = r.range(Y0, Y1);
            if (outside(x, y) < .55f || margin(x, y) > .3f) continue;
            float size = r.range(.04f, .12f);
            int blades = r.range_int(10, 28);
            for (int j = 0; j < blades; ++j) {
                Vec2 d = r.disk();
                Vec3 b{x + d.x * .03f, y + d.y * .03f, 0}, lean{d.x, d.y, 0};
                b.z = ground(b.x, b.y) - .02f;
                float h = size * r.range(.5f, 1.2f), w = r.range(.0007f, .0016f), tint = r.range(-.8f, .3f);
                dry.add_strand({b, b + lean * (.25f * h) + Vec3{0, 0, .6f * h}, b + lean * (.8f * h) + Vec3{0, 0, h}}, {w, w * .8f, .0001f}, tint);
            }
        }
        if (!dry.empty()) out.curves.push_back(std::move(dry));
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "radiometric_tarp_calibration_pad";
    out.category = "prop.geospatial";
    float length = clampf(params.get_float("length", 12), 6, 40), width = clampf(params.get_float("width", 6), 3, 20);
    Array a{out, seed, env, length, width};
    a.tarps();
    a.lashings();
    if (params.get_float("instrument", 1) > 0) a.station();
    a.bed();

    CutoutVolume pad;
    pad.center = {0, .6f, 0};
    pad.half_extents = {.5f * length + .25f, .5f * width + .85f, 1};
    pad.target_z = -.06f;
    pad.blend_width = .4f;
    out.cutouts.push_back(pad);

    auto& h = out.terrain_hint;
    h.patch_radius = 24;
    h.slope_deg = 0;
    h.relief_amplitude = .03f;
    h.ground_material = h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 18;
    h.preferred_target_z = .3f;

    geom_ops::populate_surface_attrs(out);
    for (auto& m : out.meshes)
        if (m.default_part == a.earth)
            for (auto& s : m.attrs) s.curvature = s.drip_factor = 0;
    // Panels are brushed and dried before an overpass, so the active faces cancel the ambient grime
    // and humidity terms and return the certified value. Only actual rain (moisture > 0.3) wets them.
    SurfaceAttrs certified;
    certified.wear = -1;
    certified.moisture = -.3f;
    for (auto& p : out.prototypes)
        for (auto& m : p.meshes)
            if (m.name == "Reference tarp") std::fill(m.attrs.begin(), m.attrs.end(), certified);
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
    out.estimated_mass_kg = 235;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("radiometric_tarp_calibration_pad", "prop.geospatial",
                    "Four spectrally flat 4/12/32/64 percent reference tarps with lashings, sandbags and a field spectroradiometer",
                    generate_asset)
