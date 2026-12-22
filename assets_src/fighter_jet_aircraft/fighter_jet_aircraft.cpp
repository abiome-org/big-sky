#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float bell(float x) {
    return std::exp(-x * x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}

float spow(float x, float e) {
    return std::copysign(std::pow(std::abs(x), e), x);
}

struct Skin {
    Vec3 p, n;
};

// Central differences give neighbouring panels the same normal along a shared edge,
// so a hull divided into many paint and panel zones still shades as one surface.
template <class F> Skin probe(F f, float u, float v, float du, float dv) {
    return {f(u, v), normalize(cross(f(u + du, v) - f(u - du, v), f(u, v + dv) - f(u, v - dv)))};
}

// Monotone cubic through tabulated stations. No overshoot between lofting frames.
struct Curve {
    std::vector<float> x, y, m;
    void fit() {
        size_t n = x.size();
        std::vector<float> d(n, 0.f);
        for (size_t i = 0; i + 1 < n; i++) d[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        m.assign(n, 0.f);
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for (size_t i = 1; i + 1 < n; i++)
            if (d[i - 1] * d[i] > 0) {
                float a = x[i] - x[i - 1], b = x[i + 1] - x[i];
                m[i] = 3 * (a + b) / ((2 * b + a) / d[i - 1] + (b + 2 * a) / d[i]);
            }
    }
    float operator()(float t) const {
        t = clampf(t, x.front(), x.back());
        size_t i = std::upper_bound(x.begin(), x.end() - 1, t) - x.begin();
        i = std::max<size_t>(i, 1) - 1;
        float h = x[i + 1] - x[i], s = (t - x[i]) / h, r = 1 - s;
        return r * r * ((1 + 2 * s) * y[i] + s * h * m[i]) + s * s * ((3 - 2 * s) * y[i + 1] - r * h * m[i + 1]);
    }
};

// Fuselage loft. x runs aft from the radome, y to starboard, theta from the crown.
struct Frame {
    float x, top, bottom, half;
};
struct Body {
    Curve top, bottom, half;
    float length, axis;
    Body(std::vector<Frame> frames, float height) : length(frames.back().x), axis(height) {
        // Stations are keyed on sqrt(x), which makes the nose cap round.
        for (auto& f : frames)
            for (auto [c, v] : {std::pair{&top, f.top}, {&bottom, f.bottom}, {&half, f.half}}) {
                c->x.push_back(std::sqrt(f.x));
                c->y.push_back(v);
            }
        for (auto c : {&top, &bottom, &half}) c->fit();
    }
    Vec3 point(float x, float theta) const {
        x = clampf(x, 0, length);
        float k = std::sqrt(x), hi = top(k), lo = bottom(k);
        return {x, half(k) * std::sin(theta), axis + .5f * (hi + lo) + .5f * (hi - lo) * std::cos(theta)};
    }
    Skin skin(float x, float theta) const {
        if (x < .0004f) return {point(0, 0), -X};
        float dx = std::min(.012f, x * .3f);
        return probe([&](float a, float b) { return point(a, b); }, std::min(x, length - dx), theta, dx, .01f);
    }
    // Heights are relative to the fuselage reference axis.
    float theta(float x, float z) const {
        float k = std::sqrt(clampf(x, 0, length)), hi = top(k), lo = bottom(k);
        return std::acos(clampf((2 * z - hi - lo) / std::max(hi - lo, 1e-4f), -1, 1));
    }
    Skin side(float x, float z) const { return skin(x, theta(x, z)); }
};

// tau = -1..1 runs from the lower trailing edge round the nose to the upper one.
// Chord fraction is tau squared, which parameterizes the leading-edge radius smoothly.
float thickness(float tau) {
    float t = std::abs(tau), c = t * t;
    return std::copysign(5 * (.2969f * t + c * (-.126f + c * (-.3516f + c * (.2843f - .1036f * c)))) +
                             .0016f * c, tau);
}
struct Section {
    Vec3 le;
    float chord, thick, twist = 0, cant = 0;
};
struct Wing {
    std::vector<Section> s;
    float camber = 0;
    float last() const { return float(s.size() - 1); }
    Section section(float k) const {
        int i = std::clamp(int(k), 0, int(s.size()) - 2);
        float t = k - i;
        auto &a = s[i], &b = s[i + 1];
        return {lerp(a.le, b.le, t), lerpf(a.chord, b.chord, t), lerpf(a.thick, b.thick, t),
                lerpf(a.twist, b.twist, t), lerpf(a.cant, b.cant, t)};
    }
    Vec3 point(float k, float tau) const {
        Section q = section(k);
        float c = tau * tau, z = q.thick * thickness(tau) + camber * 4 * c * (1 - c) * (.55f + .9f * c);
        float x = q.chord * c, h = q.chord * z, ct = std::cos(q.twist), st = std::sin(q.twist);
        return q.le + Vec3{x * ct + h * st, 0, 0} +
               Vec3{0, -std::sin(q.cant), std::cos(q.cant)} * (h * ct - x * st);
    }
    Skin skin(float k, float tau) const {
        k = clampf(k, .002f, last() - .002f);
        return probe([&](float t, float r) { return point(r, t); }, clampf(tau, -.996f, .996f), k, .004f, .002f);
    }
    Skin surface(float k, float tau) const { return {point(k, tau), skin(k, tau).n}; }
    float at(float y) const { // Station index at a spanwise distance
        for (size_t i = 1; i < s.size(); i++)
            if (s[i].le.y >= y) return i - 1 + (y - s[i - 1].le.y) / (s[i].le.y - s[i - 1].le.y);
        return last();
    }
};

// Uniform Catmull-Rom profile revolved about x. Radii and stations share one scale.
struct Lathe {
    std::vector<Vec2> pts;
    float scale = 1;
    Vec2 profile(float t) const {
        int n = int(pts.size()), i = std::clamp(int(t), 0, n - 2);
        float s = t - i;
        Vec2 a = pts[std::max(0, i - 1)], b = pts[i], c = pts[i + 1], d = pts[std::min(n - 1, i + 2)];
        Vec2 q = b * 2 + (c - a) * s + (a * 2 - b * 5 + c * 4 - d) * (s * s) +
                 (b * 3 - a - c * 3 + d) * (s * s * s);
        return {.5f * scale * q.x, std::max(.0005f, .5f * scale * q.y)};
    }
    Vec3 point(float t, float phi) const {
        Vec2 q = profile(t);
        return {q.x, q.y * std::sin(phi), q.y * std::cos(phi)};
    }
    Skin skin(float t, float phi) const {
        float end = float(pts.size() - 1);
        Skin k = probe([&](float a, float b) { return point(a, b); }, clampf(t, .012f, end - .012f), phi, .01f, .01f);
        return {point(t, phi), k.n};
    }
};

struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Mesh* film = nullptr; // Receives paint films and hairline gaps
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf, film}; }
    Assembly as(PartId id) const { return {mesh, id, frame, film}; }
    Assembly coating() const { return {film ? *film : mesh, part, frame, film}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 12) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    // F returns a Skin with an outward normal. Winding follows it face by face.
    template <class F, class Keep>
    void skin(int cols, int rows, Mat mat, F f, float jitter, Keep keep) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                Skin s = f(float(i) / cols, float(j) / rows);
                m.positions.push_back(s.p);
                m.normals.push_back(s.n);
            }
        auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
            Vec3 n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
            if (length_sq(n) < 1e-16f) return;
            if (dot(n, m.normals[a] + m.normals[b] + m.normals[c]) < 0) std::swap(b, c);
            m.indices.insert(m.indices.end(), {a, b, c});
        };
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < cols; i++) {
                if (!keep((i + .5f) / cols, (j + .5f) / rows)) continue;
                uint32_t a = j * (cols + 1) + i, b = a + 1, d = a + cols + 1, c = d + 1;
                tri(a, b, c);
                tri(a, c, d);
            }
        geom_ops::append_mesh(mesh, m, frame, jitter);
    }
    template <class F> void skin(int cols, int rows, Mat mat, F f, float jitter = 0) const {
        skin(cols, rows, mat, f, jitter, [](float, float) { return true; });
    }
    template <class F> void patch(int cols, int rows, Mat mat, F f, float jitter = 0) const {
        skin(cols, rows, mat, [&](float u, float v) { return probe(f, u, v, .002f, .002f); }, jitter);
    }
    // Conformal strip centred on a surface path: panel gaps, sealant and painted lines.
    template <class F> void ribbon(int n, float width, Mat mat, F path, float lift = .0012f) const {
        coating().skin(n, 1, mat, [&](float u, float v) {
            Skin s = path(u);
            Vec3 along = path(std::min(1.f, u + .003f)).p - path(std::max(0.f, u - .003f)).p;
            return Skin{s.p + s.n * lift + normalize(cross(s.n, along)) * (width * (v - .5f)), s.n};
        });
    }
    template <class F> void tube(int n, float r, Mat mat, F path, int count = 8) const {
        Vec3 axis{};
        skin(count, n, mat, [&](float u, float v) {
            Vec3 dir = normalize(path(std::min(1.f, v + .002f)) - path(std::max(0.f, v - .002f)));
            if (u == 0) axis = v == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            Vec3 out = axis * std::cos(u * kTwoPi) + cross(dir, axis) * std::sin(u * kTwoPi);
            return Skin{path(v) + out * r, out};
        });
    }
    void lathe(const Lathe& l, float t0, float t1, int nt, int nphi, Mat mat, float jitter = 0) const {
        skin(nt, nphi, mat, [&](float u, float v) { return l.skin(lerpf(t0, t1, u), v * kTwoPi); }, jitter);
    }
    // Blunt-nosed, fine-tailed streamlined body between two points along x.
    void canoe(Vec3 p, Vec3 q, float w, float h, Mat mat, int nu = 22, int nv = 16) const {
        patch(nu, nv, mat, [&](float u, float v) {
            float t = saturate(u), r = std::pow(std::max(1e-5f, std::sin(kPi * std::pow(t, .72f))), .72f), a = v * kTwoPi;
            return lerp(p, q, t * t * (1.6f - .6f * t)) + Vec3{0, w * r * std::sin(a), h * r * std::cos(a)};
        });
    }
};

// Square perimeter walk with exact corners, eased towards a disc by `round`.
Vec2 square(float a) {
    float k = 4 * (a - std::floor(a)), t = 2 * (k - std::floor(k)) - 1;
    switch (int(k)) {
    case 0: return {t, -1};
    case 1: return {1, t};
    case 2: return {-t, 1};
    default: return {-1, -t};
    }
}
Vec2 outline(float a, float round) {
    Vec2 q = square(a), d{q.x * std::sqrt(1 - .5f * q.y * q.y), q.y * std::sqrt(1 - .5f * q.x * q.x)};
    return q * (1 - round) + d * round;
}

struct Airframe {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Airframe(AssetGeometry& out, Seed s, const EnvState& e, const AssetParams& p)
        : asset(out), seed(s), env(e), params(p) {}
    float wear = saturate(env.weathering), wet = saturate(env.moisture);
    float middle = 0; // Fuselage station placed at the asset origin
    Mesh films;       // Joins the asset after the occlusion bake: a 1 mm film must not shade the skin beneath it

    PartId hull = asset.register_part("Pressurized fuselage skin", "aircraft.fuselage");
    PartId glazing = asset.register_part("Flight deck and cabin glazing", "aircraft.window");
    PartId airfoil = asset.register_part("Wing and movable surfaces", "aircraft.wing");
    PartId tail = asset.register_part("Empennage", "aircraft.empennage");
    PartId power = asset.register_part("Powerplant and pylon", "aircraft.engine");
    PartId gear = asset.register_part("Landing gear", "aircraft.landing_gear");
    PartId rubber = asset.register_part("Aircraft tires", "aircraft.tire");
    PartId fitting = asset.register_part("Antennas, probes and lights", "aircraft.fitting");
    PartId apron = asset.register_part("Flight line pavement", "ground.concrete");
    PartId marking = asset.register_part("Stand markings", "ground.marking");
    PartId handling = asset.register_part("Chocks and cones", "ground.equipment");

    Mat finish(const std::string& name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = asset.asset_name + "_" + name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = lerp(rgb * .5f, {.075f, .066f, .055f}, .45f);
        m.roughness = rough;
        m.roughness_variation = .06f;
        m.moisture_darkening = .06f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .09f + .10f * wear;
        m.density_kg_m3 = metal > 0 ? 4500 : 1600;
        m.thermal_emissivity = metal > 0 ? .28f : .9f;
        return asset.custom_materials.register_material(m);
    }
    // Camouflage polyurethane: flat, slightly polished where crews walk and wipe it down.
    Mat matte(const std::string& name, Vec3 rgb, float nir, float rough = .55f, float coat = .08f) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough + .10f * wear, 0, coat));
        m.weathering_tint = rgb * .72f + Vec3{.004f, .0036f, .003f};
        m.ior = 1.27f; // Extender pigments leave a rough, resin-starved film with little surface gloss
        return asset.custom_materials.set_material(m);
    }
    Mat metal = finish("bare_aluminium", {.60f, .61f, .62f}, .68f, .24f + .08f * wear, .93f);
    Mat titanium = finish("heat_tinted_titanium", {.30f, .265f, .235f}, .36f, .37f, .86f);
    Mat liner = finish("acoustic_liner", {.20f, .205f, .21f}, .24f, .55f);
    Mat cavity = finish("unlit_cavity", {.010f, .010f, .011f}, .014f, .9f);
    Mat gap = finish("panel_gap", {.011f, .0115f, .012f}, .018f, .7f);
    Mat gasket = finish("window_seal", {.030f, .031f, .034f}, .04f, .5f);
    Mat glass = finish("coated_acrylic", {.012f, .015f, .019f}, .03f, .075f, 0, 1);
    Mat strut = finish("gear_enamel", {.50f, .51f, .51f}, .55f, .42f, 0, .3f);
    Mat chrome = finish("chromed_piston", {.62f, .63f, .64f}, .66f, .12f, .97f);
    Mat steel = finish("brake_and_axle_steel", {.13f, .13f, .13f}, .17f, .45f, .75f);
    Mat hose = finish("hydraulic_hose", {.017f, .017f, .018f}, .025f, .6f);
    Mat tyre = finish("tire_rubber", {.027f, .026f, .025f}, .036f, .86f);
    Mat yellow = finish("safety_yellow", {.56f, .335f, .022f}, .60f, .6f);
    Mat red = finish("red_lens", {.42f, .008f, .008f}, .4f, .15f, 0, .9f);
    Mat green = finish("green_lens", {.010f, .22f, .065f}, .2f, .15f, 0, .9f);

    Assembly group(const char* name, PartId part) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        // Nose points along +Y; station x runs aft.
        return {m, part, Mat4::rotation_z(-kHalfPi) * at({-middle, 0, 0}), &films};
    }
    static Assembly mirrored(Assembly a, float s) { return a.local(Mat4::scale({1, s, 1})); }
    float tint(const char* tag, int i, float amount) const {
        return amount * (2 * Rng(seed.child(tag, i)).uniform() - 1);
    }

    // Hull skin between two theta boundaries, divided at real frame stations so
    // each sheet carries its own slight tone and the butt joints read as seams.
    template <class Lo, class Hi>
    void sheets(Assembly a, const Body& b, float x0, float x1, Lo lo, Hi hi, Mat mat, int rows, float pitch = 2.6f) {
        for (int bay = int(std::floor(x0 / pitch)); bay * pitch < x1 - 1e-4f; bay++) {
            float p = std::max(x0, bay * pitch), q = std::min(x1, (bay + 1) * pitch);
            if (q - p < 1e-4f) continue;
            a.skin(p < 6 ? 26 : 8, rows, mat, [&](float u, float v) {
                float x = p < 3 ? sq(lerpf(std::sqrt(p), std::sqrt(q), u)) : lerpf(p, q, u);
                return b.skin(x, lerpf(lo(x), hi(x), v));
            }, tint("sheet", bay * 7 + rows + int(mat), .05f));
            if (p > x0 || bay * pitch == x0)
                a.ribbon(rows * 2, .010f, gap, [&](float u) { return b.skin(p, lerpf(lo(p), hi(p), u)); }, .0007f);
        }
    }
    static float sq(float x) { return x * x; }

    // Flight-deck pane bounded by four (station, theta) corners.
    struct Pane {
        std::array<Vec2, 4> c; // Lower front, lower aft, upper aft, upper front
        Vec2 map(Vec2 q) const {
            float u = .5f + .5f * q.x, v = .5f + .5f * q.y;
            return (c[0] * (1 - u) + c[1] * u) * (1 - v) + (c[3] * (1 - u) + c[2] * u) * v;
        }
        std::array<Vec2, 64> rim{};
        void cut(Vec2 margin) {
            for (int i = 0; i < 64; i++) rim[i] = map(outline(i / 64.f, .16f) * (Vec2{1, 1} + margin));
        }
        bool holds(Vec2 p) const {
            bool in = false;
            for (int i = 0, j = 63; i < 64; j = i++) {
                Vec2 a = rim[i], b = rim[j];
                if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
            }
            return in;
        }
    };
    template <class Paint>
    void flightDeck(Assembly a, const Body& b, float x0, float x1, float theta, std::vector<Pane> panes,
                    Paint mat, float frame = .075f) {
        float wide = b.half(std::sqrt(x1)), step = std::max(.026f, .0115f * wide);
        int nx = int((x1 - x0) / step), nt = int(theta * wide / step);
        auto where = [&](float u, float v) { return Vec2{lerpf(x0, x1, u), theta * v}; };
        std::vector<Vec2> rims;
        for (auto& p : panes) {
            Vec3 mid = b.skin(p.map({}).x, p.map({}).y).p;
            rims.push_back({frame / length(b.skin(p.map({1, 0}).x, p.map({1, 0}).y).p - mid),
                            frame / length(b.skin(p.map({0, 1}).x, p.map({0, 1}).y).p - mid)});
            p.cut(rims.back() * .52f);
        }
        a.skin(nx, nt, mat, [&](float u, float v) { return b.skin(where(u, v).x, theta * v); }, 0,
               [&](float u, float v) {
                   return std::none_of(panes.begin(), panes.end(), [&](auto& p) { return p.holds(where(u, v)); });
               });
        for (size_t i = 0; i < panes.size(); i++) {
            auto& p = panes[i];
            auto on = [&](Vec2 q, float lift) {
                Vec2 k = p.map(q);
                Skin s = b.skin(k.x, std::max(.001f, k.y));
                return Skin{s.p + s.n * lift, s.n};
            };
            a.as(glazing).skin(56, 6, gasket, [&](float u, float v) {
                float k = 1 - 1.06f * v;
                return on(outline(u, .16f) * (Vec2{1, 1} + rims[i] * k), v < .8f ? .004f : .004f - .10f * (v - .8f));
            });
            a.as(glazing).skin(48, 8, glass, [&](float u, float v) { return on(outline(u, .16f) * v, -.013f); });
        }
    }

    void door(Assembly a, const Body& b, Vec2 c, Vec2 half, bool sill = true) {
        a.ribbon(72, .022f, gap, [&](float u) {
            Vec2 q = outline(u, .16f) * half;
            return b.side(c.x + q.x, c.y + q.y);
        });
        a.ribbon(6, .035f, gap, [&](float u) { return b.side(c.x + half.x * (.25f + .45f * u), c.y - .12f * half.y); });
        if (sill)
            a.as(glazing).skin(24, 1, glass, [&](float u, float v) {
                Vec2 q = outline(u, .9f) * (.085f * v);
                Skin s = b.side(c.x + q.x, c.y + .28f * half.y + 1.3f * q.y);
                return Skin{s.p + s.n * .002f, s.n};
            });
        if (sill)
            a.ribbon(8, .075f, metal, [&](float u) { return b.side(c.x + half.x * (1.9f * u - .95f), c.y - half.y - .06f); });
    }

    // Auxiliary power unit outlet closes the tail cone.
    void outlet(Assembly a, const Body& b) {
        float x = b.length;
        Vec3 c = (b.point(x, 0) + b.point(x, kPi)) * .5f;
        a.skin(3, 40, titanium, [&](float u, float v) {
            return Skin{lerp(b.point(x, v * kTwoPi), c, .42f * u) + X * (.05f * std::sin(kPi * u)), X};
        });
        a.skin(2, 40, cavity, [&](float u, float v) {
            return Skin{lerp(b.point(x, v * kTwoPi), c, .4f + .6f * u) - X * .002f, X};
        });
    }
    void pod(Assembly a, const Body& b, Mat mat, int nx = 48, int nt = 40) {
        a.skin(nx, nt, mat, [&](float u, float v) { return b.skin(b.length * u * u * (2 - u) , v * kTwoPi); });
    }
    void radome(Assembly a, const Body& b, float x) {
        a.ribbon(48, .016f, gap, [&](float u) { return b.skin(x, kPi * u); });
    }
    void wicks(Assembly a, const Wing& w, float k0, float k1, int n) {
        for (int i = 0; i < n; i++) {
            Vec3 p = w.point(lerpf(k0, k1, float(i) / (n - 1)), 1);
            a.as(fitting).rod(p - X * .02f, p + X * .16f, .005f, hose, 5);
        }
    }

    // Skin on a lifting surface between two chordwise boundaries, each a constant tau or tau(k).
    template <class F> static float bound(const F& f, float k) {
        if constexpr (std::is_arithmetic_v<F>)
            return float(f);
        else
            return f(k);
    }
    template <class Lo, class Hi>
    void plate(Assembly a, const Wing& w, float k0, float k1, Lo lo, Hi hi, Mat mat, int cols, float jitter = 0,
               float lift = 0) {
        for (float k = k0; k < k1 - 1e-4f;) {
            float next = std::min(k1, std::floor(k + 1.0001f));
            // Slanted livery edges need finer rows than the skin or their chords cut below it.
            float span = length(w.point(next, 0) - w.point(k, 0));
            int rows = lift > 0 ? std::max(6, int(span / .16f)) : std::max(1, int(std::ceil(span / .8f)));
            (lift > 0 ? a.coating() : a).skin(cols, rows, mat, [&](float u, float v) {
                float s = lerpf(k, next, v);
                Skin q = w.surface(s, lerpf(bound(lo, s), bound(hi, s), u));
                return Skin{q.p + q.n * lift, q.n};
            }, jitter);
            k = next;
        }
    }
    void score(Assembly a, const Wing& w, Vec2 p, Vec2 q, float width = .022f) {
        a.ribbon(40, width, gap, [&](float u) { return w.surface(lerpf(p.x, q.x, u), lerpf(p.y, q.y, u)); }, .0015f);
    }
    void tip(Assembly a, const Wing& w, Mat mat) {
        float k = w.last();
        Vec3 out = normalize(w.point(k, .5f) - w.point(k - .3f, .5f));
        a.patch(18, 6, mat, [&](float u, float v) {
            Vec3 lo = w.point(k, -u), hi = w.point(k, u);
            return lerp(lo, hi, v) + out * (length(hi - lo) * 1.1f * std::sqrt(std::max(0.f, v * (1 - v))));
        });
    }
    // Rectangular control surface: hinge and end gaps on the upper or lower skin.
    void flapOutline(Assembly a, const Wing& w, float k0, float k1, float hinge, float edge = 1, float width = .03f) {
        score(a, w, {k0, hinge}, {k1, hinge}, width);
        for (float k : {k0, k1}) score(a, w, {k, hinge}, {k, std::copysign(edge, hinge)}, width);
        if (edge < .99f) score(a, w, {k0, std::copysign(edge, hinge)}, {k1, std::copysign(edge, hinge)}, width);
    }

    struct Tire {
        uint32_t proto;
        float radius, width, axle;
    };
    Tire tire(float R, float W, float rim) {
        Prototype proto;
        proto.name = "Loaded aircraft tire and wheel";
        auto& m = proto.meshes.emplace_back();
        m.name = proto.name;
        Assembly a{m, rubber}, metalwork{m, gear};
        float axle = R - .035f * R, mean = .5f * (R + rim), tall = .5f * (R - rim);
        a.patch(72, 44, tyre, [&](float u, float v) {
            float t = v * kTwoPi, phi = u * kTwoPi;
            float y = .5f * W * spow(std::cos(t), .72f), r = mean + tall * spow(std::sin(t), .62f);
            if (r > R - .02f * R)
                for (float g : {-.28f, -.095f, .095f, .28f}) r -= .012f * bell((y / W - g) / .022f);
            float z = r * std::sin(phi), sag = std::max(0.f, -axle - z);
            float bulge = 1 + .16f * bell((z + axle) / (.16f * R)) * saturate((r - rim) / tall);
            return Vec3{r * std::cos(phi), y * bulge, z + sag};
        });
        for (float s : sides) {
            auto f = mirrored(metalwork, s);
            Lathe dish{{{.30f, .05f}, {.34f, .22f}, {.20f, .36f}, {.16f, .62f}, {.22f, .84f}, {.40f, .97f}, {.37f, 1.05f}}, 1};
            f.skin(20, 40, strut, [&](float u, float v) {
                Skin k = dish.skin(6 * u, v * kTwoPi);
                Vec3 p{k.p.z * rim, k.p.x * W, k.p.y * rim};
                Vec3 n = normalize(Vec3{k.n.z / rim, k.n.x / W, k.n.y / rim});
                return Skin{p, n.y < 0 ? -n : n};
            });
            for (int i = 0; i < 9; i++) {
                float t = kTwoPi * i / 9;
                Vec3 p{.60f * rim * std::cos(t), .166f * W, .60f * rim * std::sin(t)};
                f.rod(p, p + Y * (.012f * W), .105f * rim, cavity, 12);
                Vec3 q{.40f * rim * std::cos(t + .3f), .19f * W, .40f * rim * std::sin(t + .3f)};
                f.rod(q, q + Y * .02f, .035f * rim, chrome, 6);
            }
            f.rod({0, .26f * W, 0}, {0, .43f * W, 0}, .19f * rim, steel, 14);
        }
        return {asset.add_prototype(std::move(proto)), R, W, axle};
    }
    // One oleo leg. `axles` are longitudinal offsets from the piston foot.
    void leg(Assembly base, const Tire& t, InstanceGroup& wheels, Vec3 top, float x, float y, std::vector<float> axles,
             float track, float r, Vec3 brace, float lean = 0) {
        Assembly a = base.as(gear);
        Vec3 foot{x, y, t.axle}, dir = normalize(top - foot), low = lerp(foot, top, .36f);
        if (axles.size() > 1)
            low = foot + dir * std::max(.36f * length(top - foot), t.radius * .95f);
        a.rod(low, top, r, strut, 24);
        a.rod(foot, low, r * .70f, chrome, 20);
        for (float k : {0.f, .28f, .62f}) {
            Vec3 c = lerp(low, top, k);
            a.rod(c, c + dir * (r * .42f), r * 1.18f, strut, 24);
        }
        float reach = 0;
        for (float dx : axles) {
            reach = std::max(reach, std::abs(dx));
            Vec3 c = foot + Vec3{dx, 0, dx * lean};
            a.rod(c - Y * track, c + Y * track, r * .50f, steel, 14);
            for (float s : sides) {
                a.rod(c + Y * (s * (track - .52f * t.width)), c + Y * (s * (track - .1f * t.width)), t.radius * .37f, steel, 24);
                float spin = Rng(seed.child("wheel", wheels.count())).range(0, kTwoPi);
                InstanceState state;
                state.tint_scale = Vec3(1 + .12f * std::sin(spin));
                wheels.add(a.frame * at(c + Y * (s * track)), state);
            }
        }
        if (axles.size() > 1) {
            a.rod(foot - X * (reach + r), foot + X * (reach + r), r * .74f, strut, 18);
            for (float s : sides) // Brake torque rods below the bogie beam
                a.rod(foot + Vec3{-reach, s * r * 1.3f, -r * .9f}, foot + Vec3{reach, s * r * 1.3f, -r * .9f}, r * .16f, steel, 8);
        }
        // Scissor link, drag and side braces, then the hydraulic runs.
        Vec3 knee = lerp(foot, low, .55f) + X * (r * 3.1f);
        for (float s : sides) {
            Vec3 o = Y * (s * r * .55f);
            a.rod(low + o + X * (r * .8f), knee + o * .6f, r * .17f, strut, 8);
            a.rod(foot + o + X * (r * .4f) + Z * (r * .9f), knee + o * .6f, r * .17f, strut, 8);
        }
        a.rod(knee - Y * (r * .7f), knee + Y * (r * .7f), r * .15f, chrome, 8);
        Vec3 high = lerp(low, top, .30f), elbow = lerp(high, brace, .5f) + Z * (r * .4f);
        a.rod(high, elbow, r * .36f, strut, 12);
        a.rod(elbow, brace, r * .36f, strut, 12);
        a.rod(elbow - Y * (r * .6f), elbow + Y * (r * .6f), r * .3f, chrome, 10);
        for (float s : sides)
            a.tube(24, .011f, hose, [&](float u) {
                Vec3 p = lerp(top, foot, u * .97f);
                return p + Vec3{-r * (1.15f + .9f * std::sin(kPi * u) * u), s * r * (.45f + .35f * std::sin(7 * u)), 0};
            }, 6);
    }

    void antenna(Assembly a, Skin s, float height, float chord, Mat mat, float rake = .5f) {
        Vec3 side = normalize(cross(s.n, X));
        a.as(fitting).patch(14, 4, mat, [&](float u, float v) {
            float tau = 2 * u - 1, c = chord * (1 - .45f * v);
            return s.p + s.n * (height * v - .02f) + X * (c * (tau * tau - .5f) + rake * height * v) +
                   side * (chord * .10f * thickness(tau) * (1 - .4f * v));
        });
        a.as(fitting).box(s.p + s.n * height + X * (rake * height), {chord * .5f, chord * .05f, .012f}, mat);
    }
    void beacon(Assembly a, Skin s, Mat mat, float r = .07f) {
        Vec3 t = Basis::from_normal(s.n).tangent, b = cross(s.n, t);
        a.as(fitting).patch(16, 8, mat, [&](float u, float v) {
            float p = u * kTwoPi, e = v * kHalfPi;
            return s.p + (t * std::cos(p) + b * std::sin(p)) * (r * std::cos(e)) + s.n * (r * 1.2f * std::sin(e));
        });
    }
    // Pitot heads ride on the forward fuselage below the flight-deck side windows.
    void probes(Assembly a, const Body& b, float x, float z) {
        for (int i = 0; i < 3; i++) {
            Skin s = b.side(x + .16f * i, z - .19f * i);
            a.as(fitting).rod(s.p - s.n * .02f, s.p + s.n * .11f, .014f, metal, 8);
            a.as(fitting).rod(s.p + s.n * .11f + X * .05f, s.p + s.n * .12f - X * .16f, .011f, metal, 8);
        }
        a.ribbon(28, .012f, gap, [&](float u) {
            Vec2 q = outline(u, .95f) * .07f;
            return b.side(x + .75f + q.x, z - .3f + q.y);
        });
    }

    // Straight-stroke stencil lettering on a 2 x 4 grid.
    static std::vector<std::vector<Vec2>> glyph(char c) {
        switch (c) {
        case '0': return {{{0, 0}, {2, 0}, {2, 4}, {0, 4}, {0, 0}}};
        case '1': return {{{.5f, 3.2f}, {1.2f, 4}, {1.2f, 0}}};
        case '2': return {{{0, 4}, {2, 4}, {2, 2}, {0, 2}, {0, 0}, {2, 0}}};
        case '3': return {{{0, 4}, {2, 4}, {2, 0}, {0, 0}}, {{.4f, 2}, {2, 2}}};
        case '4': return {{{0, 4}, {0, 1.7f}, {2, 1.7f}}, {{1.6f, 3}, {1.6f, 0}}};
        case '5': return {{{2, 4}, {0, 4}, {0, 2.2f}, {2, 2.2f}, {2, 0}, {0, 0}}};
        case '6': return {{{2, 4}, {0, 4}, {0, 0}, {2, 0}, {2, 2.2f}, {0, 2.2f}}};
        case '7': return {{{0, 4}, {2, 4}, {.7f, 0}}};
        case '8': return {{{0, 0}, {2, 0}, {2, 4}, {0, 4}, {0, 0}}, {{0, 2.1f}, {2, 2.1f}}};
        case '9': return {{{2, 1.8f}, {0, 1.8f}, {0, 4}, {2, 4}, {2, 0}, {0, 0}}};
        case 'A': return {{{0, 0}, {1, 4}, {2, 0}}, {{.4f, 1.4f}, {1.6f, 1.4f}}};
        case 'C': return {{{2, 4}, {0, 4}, {0, 0}, {2, 0}}};
        case 'E': return {{{2, 0}, {0, 0}, {0, 4}, {2, 4}}, {{0, 2}, {1.6f, 2}}};
        case 'H': return {{{0, 0}, {0, 4}}, {{2, 0}, {2, 4}}, {{0, 2}, {2, 2}}};
        case 'K': return {{{0, 0}, {0, 4}}, {{2, 4}, {0, 1.8f}}, {{.6f, 2.4f}, {2, 0}}};
        case 'N': return {{{0, 0}, {0, 4}, {2, 0}, {2, 4}}};
        case 'R': return {{{0, 0}, {0, 4}, {2, 4}, {2, 2}, {0, 2}}, {{.8f, 2}, {2, 0}}};
        case 'S': return {{{2, 4}, {0, 4}, {0, 2}, {2, 2}, {2, 0}, {0, 0}}};
        case 'U': return {{{0, 4}, {0, 0}, {2, 0}, {2, 4}}};
        case 'V': return {{{0, 4}, {1, 0}, {2, 4}}};
        case 'X': return {{{0, 0}, {2, 4}}, {{0, 4}, {2, 0}}};
        case '-': return {{{.3f, 2}, {1.7f, 2}}};
        default: return {};
        }
    }
    std::string serial(int digits) const {
        Rng rng(seed.child("serial").child(asset.asset_name));
        std::string s;
        for (int i = 0; i < digits; i++) s += char('0' + rng.range_int(i ? 0 : 1, 9));
        return s;
    }
    // Stencil text draped by `map`, which carries text metres from the string centre onto a skin.
    template <class F> void stencil(Assembly a, const std::string& text, float height, Mat mat, F map) const {
        float unit = height / 4, advance = 3 * unit, total = advance * text.size() - unit;
        for (size_t i = 0; i < text.size(); i++)
            for (auto& line : glyph(text[i]))
                for (size_t j = 1; j < line.size(); j++)
                    a.ribbon(8, height * .13f, mat, [&](float u) {
                        Vec2 q = lerp2(line[j - 1], line[j], u);
                        return map(Vec2{i * advance + q.x * unit - .5f * total, (q.y - 2) * unit});
                    }, .0024f);
    }
    // Text reads left to right on both flanks: aft on the port side, forward to starboard.
    void lettering(Assembly a, const Body& b, const std::string& text, Vec2 c, float height, bool starboard, Mat mat) const {
        stencil(a, text, height, mat, [&](Vec2 q) { return b.side(c.x + (starboard ? -q.x : q.x), c.y + q.y); });
    }
    // Vertical surfaces are addressed by station and height.
    Skin finSide(const Wing& w, float x, float z, float side) const {
        float k = w.last();
        for (size_t i = 1; i < w.s.size(); i++)
            if (w.s[i].le.z >= z) {
                k = i - 1 + (z - w.s[i - 1].le.z) / (w.s[i].le.z - w.s[i - 1].le.z);
                break;
            }
        Section q = w.section(k);
        return w.surface(k, side * std::sqrt(clampf((x - q.le.x) / q.chord, 0, 1)));
    }
    static Vec2 lerp2(Vec2 a, Vec2 b, float t) { return a * (1 - t) + b * t; }

    // Flight-line pavement. Tire rubber and fluid stains live in measured vertex albedo.
    struct Contact {
        Vec3 p; // z holds stain strength
        float along, across;
    };
    struct Ramp {
        Vec2 half;
        bool asphalt;
        float slab;     // Concrete joint pitch or asphalt paving-lane width
        float noseGear; // Stop bar position along the lead-in line, off the slab for no line
    };
    void pavement(const Ramp& r, std::vector<Contact> stains) {
        Vec2 half = r.half;
        for (int i = 0; i < 44; i++) { // Old fuel and hydraulic spots from earlier turnarounds
            Rng rng(seed.child("spill", i));
            float x = half.x * rng.range(-.9f, .9f), y = half.y * rng.range(-.9f, .9f);
            float size = half.x * rng.range(.005f, .024f), strength = rng.range(.12f, .42f), run = rng.range(.8f, 2.2f);
            stains.push_back({{x, y, strength}, size * run, size});
        }
        auto surface = asset.custom_materials.get(mat_id(r.asphalt ? B::AsphaltWeathered : B::CastConcrete));
        surface.name = asset.asset_name + "_ramp_surface";
        if (!r.asphalt) {
            surface.micro_detail = MicroDetailType::StuccoTrowel;
            surface.bump_scale = 42;
            surface.bump_strength = .10f;
        }
        surface.roughness = .88f;
        Mat mat = asset.custom_materials.register_material(surface);
        Vec3 base = r.asphalt ? Vec3{.092f, .090f, .086f} : Vec3{.236f, .226f, .203f};
        float baseNir = r.asphalt ? .112f : .262f;
        auto& m = asset.meshes.emplace_back();
        m.name = "Ramp surface";
        m.default_material = mat;
        m.default_part = apron;
        float grid = std::max(half.x, half.y) / 105;
        int nx = int(2 * half.x / grid), ny = int(2 * half.y / grid);
        Vec3 offset = Rng(seed.child("apron")).unit_sphere() * 40;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec3 p{half.x * (2.f * i / nx - 1), half.y * (2.f * j / ny - 1), 0};
                Vec3 cell{std::floor(p.x / r.slab), r.asphalt ? 0 : std::floor(p.y / r.slab), 7};
                float tone = 1 + .19f * (value_noise(cell * 3.7f + offset) - .5f) + .12f * fbm(p * .4f + offset, 4) +
                             .06f * gradient_noise(p * Vec3{2.6f, .25f, 1} + offset);
                float dirt = 0;
                for (auto& c : stains) {
                    float n = 1 + .55f * fbm(p * 1.7f + offset, 3);
                    dirt += c.p.z * bell((p.x - c.p.x) / (c.across * n)) * bell((p.y - c.p.y) / (c.along * n));
                }
                dirt = .88f * saturate(dirt * (.45f + .75f * wear));
                m.positions.push_back(p);
                m.normals.push_back(Z);
                m.uvs.push_back({});
                m.vertex_albedo.push_back({lerp(base * tone, {.026f, .025f, .024f}, dirt), lerpf(baseNir * tone, .04f, dirt)});
                SurfaceAttrs t;
                t.moisture = wet * .55f * smoothstep(.04f, .34f, fbm(p * .23f + offset * .5f, 3) + .5f * wet - .16f);
                m.attrs.push_back(t);
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        auto& detail = asset.meshes.emplace_back();
        detail.name = "Thickened pavement edge";
        Assembly g{detail, apron, {}, &films};
        for (float s : sides) { // Thickened edge keeps the slab grounded on sloping sites
            g.box({s * (half.x - .1f), 0, -.241f}, {.2f, 2 * half.y, .48f}, mat, .01f);
            g.box({0, s * (half.y - .1f), -.241f}, {2 * half.x, .2f, .48f}, mat, .01f);
        }
        auto flat = [&](Assembly f, Vec2 p, Vec2 q, float width, Mat paint, float lift) {
            f.ribbon(std::max(1, int(length(q - p))), width, paint, [&](float u) {
                Vec2 c = lerp2(p, q, u);
                return Skin{{c.x, c.y, 0}, Z};
            }, lift);
        };
        Mat sealant = finish("joint_sealant", r.asphalt ? Vec3{.030f, .029f, .028f} : Vec3{.052f, .050f, .047f}, .05f, .8f);
        for (int axis = 0; axis < (r.asphalt ? 1 : 2); axis++) {
            float h = axis ? half.y : half.x, other = axis ? half.x : half.y;
            for (float c = -std::floor(h / r.slab) * r.slab; c < h; c += r.slab)
                axis ? flat(g, {-other, c}, {other, c}, .028f, sealant, .0012f)
                     : flat(g, {c, -other}, {c, other}, .028f, sealant, .0012f);
        }
        // Flush mooring points on the tie-down grid.
        for (float x = -std::floor(half.x / 9) * 9 + 4.5f; x < half.x; x += 9)
            for (float y = -std::floor(half.y / 9) * 9 + 4.5f; y < half.y; y += 9)
                for (auto [radius, coat, lift] : {std::tuple{.11f, steel, .0024f}, {.07f, cavity, .0034f}})
                    g.coating().skin(1, 16, coat, [&](float u, float v) {
                        return Skin{{x + radius * u * std::cos(v * kTwoPi), y + radius * u * std::sin(v * kTwoPi), lift}, Z};
                    });
        auto road = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        road.bump_strength = .07f;
        auto coat = [&](const char* name, Vec3 rgb, float nir) {
            road.name = asset.asset_name + name;
            road.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            return asset.custom_materials.register_material(road);
        };
        Mat line = coat("_marking_yellow", Vec3{.47f, .275f, .028f} * (1 - .22f * wear), .52f);
        Mat border = coat("_marking_black", {.030f, .030f, .031f}, .045f);
        auto k = g.as(marking);
        if (r.noseGear > -half.y) {
            if (!r.asphalt) flat(k, {0, -half.y + .05f}, {0, r.noseGear + 1.4f}, .42f, border, .0022f);
            flat(k, {0, -half.y + .05f}, {0, r.noseGear + 1.4f}, .16f, line, .0036f);
            if (!r.asphalt) flat(k, {-1.25f, r.noseGear + 1.32f}, {1.25f, r.noseGear + 1.32f}, .42f, border, .0024f);
            flat(k, {-1.17f, r.noseGear + 1.32f}, {1.17f, r.noseGear + 1.32f}, .16f, line, .0040f);
        }
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.accent_radius = 0;
        hint.scatter_grass = false;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .12f;
        hint.patch_radius = 1.35f * std::max(half.x, half.y);
        CutoutVolume pad;
        pad.half_extents = {half.x + 7, half.y + 7, .5f};
        pad.target_z = -.03f;
        pad.blend_width = 6;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(pad);
    }

    void groundEquipment(const std::vector<Vec3>& chocks, const std::vector<Vec3>& cones) {
        Mat orange = finish("fluorescent_cone", {.62f, .085f, .012f}, .72f, .45f);
        Prototype wedge, cone;
        wedge.name = "Rubber wheel chock";
        cone.name = "Banded traffic cone";
        Assembly w{wedge.meshes.emplace_back(), handling}, c{cone.meshes.emplace_back(), handling};
        w.mesh.name = wedge.name;
        c.mesh.name = cone.name;
        w.patch(4, 2, yellow, [](float u, float v) {
            constexpr Vec2 q[]{{-.10f, 0}, {-.045f, .15f}, {.045f, .15f}, {.10f, 0}, {.10f, 0}};
            int i = std::clamp(int(u * 4), 0, 3);
            Vec2 p = lerp2(q[i], q[i + 1], u * 4 - i);
            return Vec3{(v - .5f) * .62f, -p.x, p.y};
        });
        for (float s : sides) w.box({s * .305f, 0, .06f}, {.012f, .11f, .11f}, hose);
        c.box({0, 0, .016f}, {.40f, .40f, .032f}, hose, .012f);
        Mat reflect = finish("retroreflective_band", {.62f, .63f, .64f}, .66f, .4f);
        float z[]{.03f, .30f, .42f, .50f, .58f, .75f};
        for (int i = 0; i < 5; i++)
            c.patch(24, 1, i % 2 ? reflect : orange, [&](float u, float v) {
                float h = lerpf(z[i], z[i + 1], v), r = lerpf(.145f, .026f, h / .75f), t = u * kTwoPi;
                return Vec3{r * std::cos(t), r * std::sin(t), h};
            });
        InstanceGroup gw, gc;
        gw.prototype_index = asset.add_prototype(std::move(wedge));
        gc.prototype_index = asset.add_prototype(std::move(cone));
        for (size_t i = 0; i < chocks.size(); i++) {
            Rng rng(seed.child("chock", i));
            float yaw = rng.range(-.12f, .12f);
            gw.add(at(chocks[i]) * Mat4::rotation_z(yaw));
        }
        for (size_t i = 0; i < cones.size(); i++) {
            Rng rng(seed.child("cone", i));
            float dx = rng.range(-.2f, .2f), dy = rng.range(-.2f, .2f), yaw = rng.range(0, kTwoPi);
            bool toppled = rng.chance(env.wind_damage);
            Mat4 xf = at(cones[i] + Vec3{dx, dy, toppled ? .20f : 0}) * Mat4::rotation_z(yaw);
            gc.add(toppled ? xf * Mat4::rotation_x(1.45f) : xf);
        }
        asset.instances.push_back(std::move(gw));
        asset.instances.push_back(std::move(gc));
    }
    // Wheeled flight-line fire bottle: tow bar, two tires, steel cylinder and coiled hose.
    void fireBottle(Vec3 p, float yaw) {
        auto& m = asset.meshes.emplace_back();
        m.name = "Wheeled fire bottle";
        auto a = Assembly{m, handling, at(p) * Mat4::rotation_z(yaw), &films};
        Mat shell = finish("fire_bottle_red", {.27f, .018f, .014f}, .36f, .35f, 0, .5f);
        a.canoe({-.55f, 0, .62f}, {.75f, 0, .62f}, .23f, .23f, shell, 30, 24);
        a.rod({-.42f, 0, .62f}, {.42f, 0, .62f}, .235f, shell, 28);
        for (float s : sides) {
            a.rod({.15f, s * .34f, .26f}, {.15f, s * .44f, .26f}, .26f, tyre, 28);
            a.rod({.15f, s * .335f, .26f}, {.15f, s * .445f, .26f}, .13f, strut, 20);
            a.rod({-.5f, s * .2f, .36f}, {.6f, s * .2f, .36f}, .022f, steel, 8);
            a.rod({-.5f, s * .2f, .36f}, {-1.25f, 0, .12f}, .022f, steel, 8);
        }
        a.rod({.15f, -.4f, .26f}, {.15f, .4f, .26f}, .03f, steel, 10);
        a.rod({.72f, 0, .62f}, {.86f, 0, .72f}, .045f, chrome, 12);
        a.tube(90, .022f, hose, [](float u) {
            float t = u * 5 * kTwoPi;
            return Vec3{-.25f + .5f * u, .25f * std::sin(t), .64f + .26f * std::cos(t)};
        }, 7);
        a.rod({-.5f, 0, .02f}, {-.5f, 0, .4f}, .02f, steel, 8);
    }
    // Asset-frame position of an airframe station (x aft, y starboard).
    Vec3 stand(float x, float y, float z = 0) const { return {y, middle - x, z}; }

    // Framing follows the airframe. The flight line runs on well past the wingtips.
    void frameAirframe(float camera, float target) {
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.bounds.min.z = 0;
        asset.terrain_hint.preferred_camera_dist = camera;
        asset.terrain_hint.preferred_target_z = target;
    }

    // Bake occlusion, then add soot and hydraulic mist that collects on lower,
    // sheltered surfaces and streams aft.
    void weather(float belly, float scale) {
        AttrBakeOptions bake;
        bake.ao_radius = 1.2f;
        bake.ao_samples = 10;
        geom_ops::populate_surface_attrs(asset, bake);
        films.name = "Paint films, panel gaps, registration and stand markings";
        asset.meshes.push_back(std::move(films));
        Vec3 offset = Rng(seed.child("grime")).unit_sphere() * 23;
        for (auto& m : asset.meshes) {
            bool ground = !m.face_parts.empty() ? m.face_parts[0] == apron : m.default_part == apron;
            for (size_t i = 0; i < m.positions.size(); i++) {
                auto& t = m.attrs[i];
                Vec3 p = m.positions[i];
                if (ground) {
                    t.height_above_ground = 1;
                    t.curvature = 0;
                    continue;
                }
                float under = saturate(-m.normals[i].z) * (1 - smoothstep(belly, belly + scale, p.z));
                float stream = .5f + .8f * gradient_noise(p * Vec3{5.5f, .35f, 5.5f} + offset);
                float film = .5f + .7f * fbm(p * .8f + offset, 3);
                t.wear = saturate(wear * (.28f * film + .75f * under * stream + .30f * (1 - t.ao)));
                t.drip_factor = wear * saturate(.7f * under * stream);
                t.color_jitter = clampf(t.color_jitter + .11f * wear * (film - .5f), -1, 1);
            }
        }
    }
};

// Low-observable fuselage loft. Theta runs from the crown (0) over the chine (pi/2) to the
// keel (pi). Crease exponents above one leave a finite edge angle at the chine, one is an ellipse.
struct Station {
    float x, half, chine, top, bottom, upper, lower;
};
struct Chined {
    std::array<Curve, 6> c;
    float length;
    explicit Chined(const std::vector<Station>& s) : length(s.back().x) {
        for (auto& q : s) {
            std::array<float, 6> v{q.half, q.chine, q.top, q.bottom, q.upper, q.lower};
            for (int i = 0; i < 6; i++) {
                c[i].x.push_back(std::sqrt(q.x));
                c[i].y.push_back(v[i]);
            }
        }
        for (auto& k : c) k.fit();
    }
    float half(float x) const { return c[0](std::sqrt(x)); }
    float top(float x) const { return c[2](std::sqrt(x)); }
    Vec3 point(float x, float theta) const {
        float k = std::sqrt(clampf(x, 0, length)), cs = std::cos(theta), z = c[1](k);
        z += cs > 0 ? (c[2](k) - z) * std::pow(cs, c[4](k)) : -(z - c[3](k)) * std::pow(-cs, c[5](k));
        return {x, c[0](k) * std::sin(theta), z};
    }
    // Differences stay on one side of the chine so the edge keeps two distinct normals.
    Skin skin(float x, float theta, bool lower) const {
        if (x < .0004f) return {point(0, 0), -X};
        float dx = std::min(.012f, x * .3f), lo = lower ? kHalfPi + 1e-3f : -.2f, hi = lower ? kPi + .2f : kHalfPi - 1e-3f;
        Skin s = probe([&](float a, float b) { return point(a, clampf(b, lo, hi)); }, std::min(x, length - dx), theta, dx, .012f);
        return {point(x, theta), s.n};
    }
    Skin skin(float x, float theta) const { return skin(x, theta, theta > kHalfPi); }
    float theta(float x, float y) const { return std::asin(clampf(y / std::max(.001f, half(x)), -1, 1)); }
};

struct Fighter : Airframe {
    using Airframe::Airframe;
    Chined body{{{0, 0, 1.93f, 1.93f, 1.93f, 1.5f, 1.4f},
                 {.12f, .095f, 1.93f, 1.985f, 1.875f, 1.5f, 1.4f},
                 {.5f, .285f, 1.935f, 2.11f, 1.745f, 1.5f, 1.35f},
                 {1.2f, .53f, 1.955f, 2.285f, 1.575f, 1.5f, 1.3f},
                 {2.1f, .775f, 1.99f, 2.455f, 1.435f, 1.55f, 1.25f},
                 {3.2f, .96f, 2.04f, 2.60f, 1.325f, 1.6f, 1.2f},
                 {4.4f, 1.07f, 2.09f, 2.70f, 1.225f, 1.6f, 1.15f},
                 {5.6f, 1.17f, 2.13f, 2.78f, 1.13f, 1.5f, 1.1f},
                 {7.2f, 1.30f, 2.16f, 2.82f, 1.08f, 1.4f, 1.f},
                 {9.2f, 1.36f, 2.15f, 2.80f, 1.10f, 1.3f, 1.f},
                 {11.2f, 1.14f, 2.10f, 2.76f, 1.20f, 1.15f, 1.f},
                 {12.6f, .84f, 2.05f, 2.72f, 1.32f, 1.f, 1.f},
                 {13.5f, .66f, 2.02f, 2.675f, 1.365f, 1.f, 1.f}}};
    Wing wing{{{{6.15f, 1.0f, 2.29f}, 5.95f, .060f, 0, 0}, {{6.55f, 1.6f, 2.29f}, 5.40f, .060f, 0, 0},
               {{9.10f, 5.28f, 2.27f}, 1.93f, .048f, -.012f, 0}, {{9.42f, 5.40f, 2.27f}, 1.35f, .040f, -.012f, 0}},
              .008f};
    Wing stab{{{{12.0f, .85f, 2.06f}, 3.25f, .045f, 0, 0}, {{12.45f, 1.45f, 2.06f}, 2.75f, .045f, 0, 0},
               {{14.05f, 3.42f, 2.05f}, 1.12f, .038f, 0, 0}, {{14.28f, 3.52f, 2.05f}, .74f, .034f, 0, 0}}};
    static constexpr float fold = 1.2217f; // Twenty degrees of outward cant
    Wing fin{{{{10.25f, 1.02f, 2.25f}, 3.45f, .055f, 0, fold}, {{10.62f, 1.18f, 2.60f}, 3.10f, .052f, 0, fold},
              {{12.35f, 1.80f, 4.26f}, 1.36f, .042f, 0, fold}, {{12.62f, 1.838f, 4.36f}, .92f, .036f, 0, fold}}};

    Vec3 tone{params.get_float("paint_r", .052f), params.get_float("paint_g", .0555f), params.get_float("paint_b", .060f)};
    Mat paint = matte("absorber_topcoat", tone, .075f, .56f, .05f);
    Mat panel = matte("absorber_panel", tone * 1.18f, .088f, .60f, .05f);
    Mat tape = matte("edge_treatment", tone * 2.1f, .145f, .56f, .05f);
    Mat edge = matte("leading_edge_composite", tone * .74f, .062f, .42f, .16f);
    Mat radomePaint = matte("radome_topcoat", tone * 1.45f, .10f, .58f, .06f);
    Mat ink = matte("low_visibility_stencil", tone * 2.6f, .20f, .6f, 0);
    Mat ceramic = finish("nozzle_ceramic", {.092f, .087f, .083f}, .13f, .48f, .55f);
    Mat scorched = finish("nozzle_hot_side", {.040f, .037f, .035f}, .06f, .66f, .30f);
    Mat formation = finish("formation_light", {.17f, .185f, .11f}, .19f, .5f);
    Mat cloth = finish("seat_cushion", {.050f, .054f, .036f}, .16f, .85f);
    Mat screen = finish("cockpit_display", {.010f, .012f, .016f}, .02f, .12f, 0, .9f);
    Mat canopyGlass = amber("gold_tinted_canopy", {.60f, .455f, .225f}, .10f);
    Mat combiner = amber("hud_combiner", {.70f, .82f, .70f}, .5f);

    Mat amber(const char* name, Vec3 tint, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "_" + name;
        m.reflectance = Spectrum12::from_rgb_and_nir(tint * .10f, .2f);
        m.transmittance = Spectrum12::from_rgb_and_nir(tint, nir);
        return asset.custom_materials.register_material(m);
    }

    // Canopy and dorsal spine share one loft so the bubble runs cleanly into the fuselage.
    Curve crown{{2.18f, 2.55f, 3.0f, 3.5f, 4.05f, 4.6f, 5.2f, 6.2f, 7.6f, 9.0f, 10.2f},
                {2.44f, 2.70f, 2.93f, 3.09f, 3.155f, 3.14f, 3.08f, 2.99f, 2.90f, 2.80f, 2.70f}, {}};
    Curve beam{{2.18f, 2.45f, 2.9f, 3.4f, 4.f, 4.7f, 5.3f, 6.4f, 8.f, 10.2f},
               {.02f, .23f, .385f, .46f, .485f, .475f, .46f, .44f, .40f, .30f}, {}};
    static constexpr float canopyEnd = 5.18f;
    float sill(float x) const {
        return body.point(x, body.theta(x, beam(x))).z - .012f;
    }
    Vec3 bubble(float x, float a) const {
        float base = sill(x);
        return {x, beam(x) * std::sin(a), base + (crown(x) - base) * std::pow(std::max(1e-5f, std::cos(a)), .86f)};
    }

    // Drawn at 15.8 m and fielded at 16.5 m overall.
    static constexpr float grow = 1.045f;
    Assembly group(const char* name, PartId part) {
        Assembly a = Airframe::group(name, part);
        a.frame = Mat4::scale(grow) * a.frame;
        return a;
    }
    Vec3 stand(float x, float y, float z = 0) const { return Airframe::stand(x, y) * grow + Z * z; }

    void seams(Assembly a, std::vector<Vec2> pts, float width, Mat mat, float lift = .0012f) {
        for (size_t i = 1; i < pts.size(); i++)
            a.ribbon(std::max(6, int(20 * std::abs(pts[i].x - pts[i - 1].x)) + 6), width, mat, [&](float u) {
                Vec2 q = lerp2(pts[i - 1], pts[i], u);
                return body.skin(q.x, q.y);
            }, lift);
    }
    // Door outline with sawtooth fore and aft edges, in station and theta.
    static std::vector<Vec2> toothed(Vec2 lo, Vec2 hi, int teeth, float depth) {
        std::vector<Vec2> p;
        for (int i = 0; i <= 2 * teeth; i++) p.push_back({lo.x + (i % 2 ? depth : 0), lerpf(lo.y, hi.y, .5f * i / teeth)});
        for (int i = 2 * teeth; i >= 0; i--) p.push_back({hi.x + (i % 2 ? depth : 0), lerpf(lo.y, hi.y, .5f * i / teeth)});
        p.push_back(p.front());
        return p;
    }

    void fuselage() {
        auto skin = group("Chined fuselage skins", hull);
        std::vector<float> bays{0, 1.42f, 2.18f, 3.6f, 5.35f, 7.0f, 8.8f, 10.6f, 12.2f, 13.5f};
        for (float s : sides) {
            auto a = mirrored(skin, s);
            for (size_t i = 0; i + 1 < bays.size(); i++) {
                float p = bays[i], q = bays[i + 1];
                bool open = p >= 2.f && q <= 5.4f;
                for (bool lower : {false, true}) {
                    Mat m = i == 0 ? radomePaint : i % 2 ? paint : panel;
                    a.skin(open ? 60 : 26, open && !lower ? 64 : 26, m, [&](float u, float v) {
                        float x = i == 0 ? lerpf(p, q, u * u) : lerpf(p, q, u);
                        return body.skin(x, (lower + v) * kHalfPi, lower);
                    }, tint("bay", int(i) * 2 + lower, .04f), [&](float u, float v) {
                        if (!open || lower) return true;
                        float x = lerpf(p, q, u), y = body.half(x) * std::sin(v * kHalfPi);
                        return x > canopyEnd - .05f || y > .90f * beam(x);
                    });
                }
                if (i) seams(a, {{p, i == 3 || i == 2 ? body.theta(p, beam(p)) : 0}, {p, kPi}}, i == 1 ? .035f : .016f, i == 1 ? tape : gap);
            }
            // Radar-absorbing edge treatment along the chine
            a.ribbon(110, .045f, tape, [&](float u) { return body.skin(lerpf(.5f, 4.1f, u), kHalfPi - .05f); });
            seams(a, toothed({1.62f, .62f}, {2.02f, 1.25f}, 2, .07f), .012f, gap);
            seams(a, toothed({2.35f, 1.0f}, {3.1f, 1.42f}, 2, .07f), .014f, tape);
            seams(a, toothed({1.7f, 1.85f}, {3.0f, 2.35f}, 2, .08f), .014f, tape);
            seams(a, toothed({3.25f, 1.80f}, {4.0f, 2.25f}, 2, .07f), .012f, gap);
            seams(a, toothed({5.75f, .52f}, {6.7f, 1.0f}, 2, .09f), .016f, tape);
            seams(a, toothed({7.3f, .42f}, {8.5f, .92f}, 3, .09f), .016f, tape);
            seams(a, toothed({9.2f, .30f}, {10.3f, .85f}, 3, .09f), .014f, tape);
            seams(a, toothed({10.8f, .10f}, {12.0f, .75f}, 3, .09f), .014f, tape);
            a.ribbon(12, .038f, formation, [&](float u) { return body.skin(lerpf(1.62f, 2.12f, u), 1.40f); }, .002f);
            for (int i = 0; i < 2; i++) { // Air data probes
                Skin k = body.skin(1.0f + .22f * i, 1.32f + .45f * i);
                a.as(fitting).rod(k.p - k.n * .02f, k.p + k.n * .07f, .010f, metal, 8);
                a.as(fitting).rod(k.p + k.n * .07f + X * .03f, k.p + k.n * .075f - X * .10f, .008f, metal, 8);
            }
            stencil(a, serial(3), .15f, ink, [&](Vec2 q) { return body.skin(2.72f + (s > 0 ? -q.x : q.x), 1.17f - q.y / .75f); });
        }
        // Faceted electro-optical window under the nose
        auto e = skin.as(glazing);
        Vec3 ring[]{{1.55f, 0, 1.44f}, {1.78f, .20f, 1.40f}, {2.16f, .22f, 1.36f}, {2.42f, 0, 1.36f}, {2.16f, -.22f, 1.36f}, {1.78f, -.20f, 1.40f}};
        Vec3 tipPoint{1.98f, 0, 1.245f};
        for (int i = 0; i < 6; i++) {
            Vec3 p = ring[i], q = ring[(i + 1) % 6], n = normalize(cross(q - p, tipPoint - p));
            if (n.z > 0) n = -n;
            e.skin(4, 4, screen, [&](float u, float v) { return Skin{lerp(lerp(p, q, u), tipPoint, v), n}; });
            e.rod(p, tipPoint, .012f, metal, 6);
            e.rod(p, q, .014f, tape, 6);
        }
        // Refuelling receptacle, spine antenna and rotating beacon
        skin.ribbon(48, .014f, tape, [&](float u) {
            Vec2 q = outline(u, 0);
            return spine(6.9f + .30f * q.x, .34f * q.y);
        });
        antenna(skin, body.skin(4.3f, kPi), .16f, .20f, edge);
        beacon(skin, spine(8.6f, 0), red, .045f);
    }
    Skin spine(float x, float a) const {
        return probe([&](float u, float v) { return bubble(u, v); }, x, a, .012f, .012f);
    }

    void cockpit() {
        auto a = group("Canopy and dorsal spine", glazing);
        constexpr float w = kHalfPi - .012f;
        for (float s : sides) {
            auto f = mirrored(a, s);
            f.skin(70, 30, canopyGlass, [&](float u, float v) { return spine(lerpf(2.20f, canopyEnd, u), w * v); });
            f.as(hull).skin(70, 24, paint, [&](float u, float v) { return spine(lerpf(canopyEnd, 10.15f, u), w * v); });
            // Sill tape and the canopy's aft frame
            f.as(trim()).ribbon(90, .060f, edge, [&](float u) { return spine(lerpf(2.24f, canopyEnd, u), w - .10f); }, .003f);
            f.as(trim()).ribbon(24, .085f, edge, [&](float u) { return spine(canopyEnd, w * u); }, .003f);
            f.as(trim()).ribbon(24, .030f, tape, [&](float u) { return spine(canopyEnd + .07f, w * u); }, .003f);
            f.as(trim()).ribbon(24, .045f, edge, [&](float u) { return spine(3.02f, w * u); }, .003f);
            f.as(hull).ribbon(80, .016f, gap, [&](float u) { return spine(lerpf(5.35f, 9.8f, u), .95f); });
            // Tub wall below the sill
            f.as(hull).skin(40, 6, cavity, [&](float u, float v) {
                float x = lerpf(2.3f, canopyEnd, u);
                return Skin{{x, beam(x) * .92f, lerpf(sill(x) + .015f, 2.02f, v)}, -Y};
            });
        }
        auto c = group("Cockpit", hull);
        c.box({3.8f, 0, 2.0f}, {2.9f, .92f, .05f}, cavity);
        c.box({5.02f, 0, 2.42f}, {.08f, .72f, .80f}, cavity);
        // Coaming, panoramic display and side consoles
        c.patch(20, 14, cavity, [&](float u, float v) {
            float x = lerpf(2.42f, 3.10f, u);
            return Vec3{x, beam(x) * .88f * (2 * v - 1), sill(x) + .16f * std::sin(kHalfPi * u) * std::sqrt(std::max(0.f, 1 - std::pow(2 * v - 1, 2.f)))};
        });
        auto dash = c.local(at({3.13f, 0, 2.44f}) * Mat4::rotation_y(-.22f));
        dash.box({0, 0, 0}, {.05f, .76f, .36f}, hose, .02f);
        dash.box({.028f, 0, .02f}, {.008f, .52f, .22f}, screen, .004f);
        for (float s : sides) {
            c.box({3.85f, s * .37f, 2.33f}, {1.25f, .15f, .10f}, hose, .02f);
            for (int i = 0; i < 6; i++) c.box({3.45f + .15f * i, s * .37f, 2.385f}, {.10f, .09f, .015f}, i % 2 ? strut : steel, .004f);
        }
        c.rod({3.62f, -.37f, 2.38f}, {3.60f, -.36f, 2.52f}, .022f, hose, 10);
        c.rod({3.72f, .37f, 2.38f}, {3.70f, .36f, 2.50f}, .028f, hose, 10);
        // Head-up display: projector housing and combiner on a light frame
        c.box({3.02f, 0, 2.66f}, {.20f, .17f, .07f}, hose, .02f);
        c.as(glazing).patch(4, 4, combiner, [](float u, float v) { return Vec3{3.0f + .10f * v, .20f * (u - .5f), 2.69f + .17f * v}; });
        for (float s : sides) c.rod({3.0f, s * .102f, 2.68f}, {3.10f, s * .102f, 2.865f}, .008f, hose, 6);
        // Ejection seat reclined on its rails
        auto seat = c.local(at({4.40f, 0, 2.28f}) * Mat4::rotation_y(.30f));
        seat.box({-.24f, 0, -.05f}, {.50f, .44f, .13f}, cloth, .04f);
        seat.box({.05f, 0, .28f}, {.13f, .42f, .60f}, cloth, .04f);
        seat.box({.14f, 0, .34f}, {.12f, .40f, .96f}, hose, .02f);
        seat.box({.05f, 0, .72f}, {.17f, .30f, .20f}, cloth, .05f);
        seat.box({.11f, 0, .77f}, {.16f, .32f, .15f}, hose, .03f);
        for (float s : sides) {
            seat.box({-.10f, s * .235f, .02f}, {.62f, .035f, .16f}, strut, .012f);
            seat.rod({.17f, s * .17f, -.1f}, {.15f, s * .15f, .80f}, .018f, metal, 10);
            seat.tube(16, .018f, cloth, [&](float u) { return Vec3{-.03f - .02f * std::sin(kPi * u), s * lerpf(.10f, .05f, u), lerpf(.55f, .08f, u)}; }, 6);
        }
        seat.tube(20, .012f, yellow, [](float u) { return Vec3{-.47f, .05f * std::cos(kPi * u), .02f + .07f * std::sin(kPi * u)}; }, 6);
    }
    PartId trim() const { return hull; }

    // Intake trunks: a canted slab from the wing-body shoulder, round the lower corner, to the belly.
    struct Trunk {
        Curve wide{{4.0f, 4.6f, 5.6f, 7.f, 9.f, 10.8f, 12.4f, 13.6f, 14.6f}, {1.52f, 1.60f, 1.70f, 1.76f, 1.74f, 1.62f, 1.46f, 1.33f, 1.20f}, {}};
        Curve shoulder{{4.0f, 5.5f, 7.f, 10.f, 12.4f, 14.6f}, {2.32f, 2.33f, 2.32f, 2.28f, 2.22f, 2.10f}, {}};
        Curve chin{{4.0f, 5.f, 6.4f, 8.8f, 10.8f, 12.4f, 13.6f, 14.6f}, {1.27f, 1.18f, 1.03f, 1.02f, 1.20f, 1.52f, 1.80f, 2.02f}, {}};
        Trunk() {
            for (auto* c : {&wide, &shoulder, &chin}) c->fit();
        }
        static constexpr float end = 14.6f;
        Vec2 at(const Chined& b, float x, float t) const {
            float split = smoothstep(12.4f, 13.5f, x), y0 = .62f * b.half(std::min(x, b.length));
            Vec2 p0{y0, b.point(std::min(x, b.length), b.theta(std::min(x, b.length), y0)).z - .012f};
            float w = wide(x), zu = shoulder(x), zl = chin(x);
            Vec2 p1{w, zu}, p2{w - .42f * (zu - zl), zl}, p3{0, zl + .02f};
            p0 = lerp2(p0, {.80f, zu + .03f}, split);
            p3 = lerp2(p3, {.80f, zl + .02f}, split);
            auto toward = [](Vec2 a, Vec2 b, float r) {
                Vec2 d = b - a;
                float l = std::max(length(d), 1e-4f);
                return a + d * (std::min(r, .45f * l) / l);
            };
            Vec2 a1 = toward(p1, p0, .05f), b1 = toward(p1, p2, .05f), a2 = toward(p2, p1, .30f), b2 = toward(p2, p3, .30f);
            auto bend = [](Vec2 a, Vec2 m, Vec2 b, float s) { return lerp2(lerp2(a, m, s), lerp2(m, b, s), s); };
            if (t < .30f) return lerp2(p0, a1, t / .30f);
            if (t < .38f) return bend(a1, p1, b1, (t - .30f) / .08f);
            if (t < .60f) return lerp2(b1, a2, (t - .38f) / .22f);
            if (t < .76f) return bend(a2, p2, b2, (t - .60f) / .16f);
            return lerp2(b2, p3, (t - .76f) / .24f);
        }
        // Lip station: the cowl rakes back outboard and downward.
        static float lip(float t) {
            return t < .34f ? lerpf(4.12f, 4.50f, t / .34f) : t < .68f ? lerpf(4.50f, 4.95f, (t - .34f) / .34f) : lerpf(4.95f, 5.02f, (t - .68f) / .32f);
        }
    } trunk;
    Skin shoulderSkin(float x, float t) const {
        return probe([&](float a, float b) {
            Vec2 q = trunk.at(body, a, saturate(b));
            return Vec3{a, q.x, q.y};
        }, clampf(x, 4.f, Trunk::end - .01f), t, .01f, .004f);
    }

    void trunks() {
        auto both = group("Intake trunks and tail booms", hull);
        for (float s : sides) {
            auto a = mirrored(both, s);
            std::vector<float> cut{0, .13f, .36f, .55f, .74f, 1};
            for (size_t i = 0; i + 1 < cut.size(); i++) {
                float from = float(i) / (cut.size() - 1), to = float(i + 1) / (cut.size() - 1);
                a.skin(i == 0 ? 20 : 26, 72, i % 2 ? paint : panel, [&](float u, float t) {
                    float x0 = Trunk::lip(t), x = lerpf(x0, Trunk::end, lerpf(from, to, u));
                    Skin k = shoulderSkin(x, t);
                    Vec2 q = trunk.at(body, x, t);
                    return Skin{{x, q.x, q.y}, k.n};
                }, tint("trunk", int(i), .04f));
                if (i) a.ribbon(60, .016f, i == 2 ? tape : gap, [&](float t) {
                    return shoulderSkin(lerpf(Trunk::lip(t), Trunk::end, from), lerpf(.02f, .98f, t));
                });
            }
            const Vec2 core{1.22f, 1.76f};
            auto inner = [&](float x, float t, float k) {
                Vec2 q = trunk.at(body, x, t);
                q = core + (q - core) * k;
                return Vec3{x, q.x, q.y};
            };
            // Rounded cowl lip in edge treatment, then the duct walls falling away into shadow
            a.patch(6, 90, edge, [&](float u, float t) {
                float p = kPi * u;
                Vec3 q = inner(Trunk::lip(t) + .02f, t, lerpf(1.f, .945f, .5f - .5f * std::cos(p)));
                return q - X * (.045f * std::sin(p) + .02f * (1 - u));
            });
            a.skin(16, 60, panel, [&](float u, float t) {
                float x = Trunk::lip(t) + lerpf(0, .9f, u);
                Vec3 q = inner(x, t, lerpf(.945f, .90f, u));
                Vec2 d = core - Vec2{q.y, q.z};
                return Skin{q, normalize(Vec3{0, d.x, d.y})};
            });
            a.skin(12, 60, cavity, [&](float u, float t) {
                Vec3 q = inner(lerpf(Trunk::lip(t) + .9f, 6.3f, std::min(1.f, 2 * u)), t, .90f * (u < .5f ? 1 : 2 - 2 * u));
                return Skin{q, -X};
            });
            // Diverterless compression bump swelling from the forebody
            a.patch(48, 36, paint, [&](float u, float v) {
                float x = lerpf(3.35f, 6.2f, u), th = lerpf(1.60f, 2.85f, v), edge = smoothstep(0, .12f, v) * smoothstep(1, .88f, v);
                Skin k = body.skin(x, th, true);
                float fore = bell((x - 4.85f) / (x < 4.85f ? .72f : .95f)) - .10f;
                return k.p + normalize(k.n * Vec3{0, 1, 1}) * (std::max(-.004f, .34f * fore * bell((th - 2.12f) / .42f) * edge) + .002f);
            });
            a.ribbon(70, .040f, tape, [&](float t) { return shoulderSkin(Trunk::lip(t) + .16f, lerpf(.01f, .99f, t)); });
            for (auto [x, t0, t1, w] : {std::array{5.75f, .41f, .56f, .85f}, {7.35f, .41f, .58f, 1.1f}, {9.4f, .41f, .56f, .9f}, {11.2f, .41f, .56f, .8f}}) {
                auto door = toothed({x, t0}, {x + w, t1}, 2, .09f);
                for (size_t i = 1; i < door.size(); i++)
                    a.ribbon(10, .013f, x == 7.35f ? tape : gap, [&](float u) {
                        Vec2 q = lerp2(door[i - 1], door[i], u);
                        return shoulderSkin(q.x, q.y);
                    });
            }
            for (float t : {.80f, .97f}) // Weapon bay door lines
                a.ribbon(50, .020f, tape, [&](float u) { return shoulderSkin(lerpf(5.9f, 9.6f, u), t); });
            // Heat-exchanger slots on the shoulder
            for (int i = 0; i < 6; i++) {
                Skin k = shoulderSkin(10.2f + .11f * i, .17f);
                a.box(k.p, {.045f, .20f, .03f}, cavity, .004f);
            }
        }
    }

    void surfaces() {
        auto w = group("Trapezoidal wings", airfoil);
        float root = wing.at(1.45f), tipK = 2.f;
        float flap = std::sqrt(.80f), slat = std::sqrt(.11f);
        for (float s : sides) {
            auto a = mirrored(w, s);
            for (float t : sides) {
                plate(a, wing, 0, 3, 0, t * .14f, edge, 8);
                plate(a, wing, 0, 3, t * .14f, t * slat, paint, 8);
                plate(a, wing, 0, 3, t * slat, t * .72f, t > 0 ? panel : paint, 14);
                plate(a, wing, 0, 3, t * .72f, t * flap, paint, 8);
                plate(a, wing, 0, 3, t * flap, t, panel, 9, .03f);
                score(a, wing, {root, t * slat}, {tipK, t * slat}, .020f);
                flapOutline(a, wing, root + .02f, 1.62f, t * flap, 1, .022f);
                flapOutline(a, wing, 1.62f, 1.97f, t * flap, 1, .022f);
                for (float k : {1.28f, 1.62f}) score(a, wing, {k, t * slat}, {k, t * flap}, .012f);
                a.ribbon(60, .040f, tape, [&](float u) { return wing.surface(lerpf(root, tipK, u), t * .15f); });
                a.ribbon(40, .030f, tape, [&](float u) { return wing.surface(lerpf(root, 1.62f, u), t * .72f); });
            }
            for (int i = 0; i < 5; i++) { // Sawtooth-edged tank access panels
                float k0 = 1.05f + .14f * i, k1 = k0 + .10f;
                std::vector<Vec2> p{{k0, .45f}, {.5f * (k0 + k1), .435f}, {k1, .45f}, {k1, .60f}, {.5f * (k0 + k1), .615f}, {k0, .60f}, {k0, .45f}};
                for (size_t j = 1; j < p.size(); j++)
                    a.ribbon(8, .012f, tape, [&](float u) {
                        Vec2 q = lerp2(p[j - 1], p[j], u);
                        return wing.surface(q.x, q.y);
                    });
            }
            tip(a, wing, edge);
            Vec3 nav = wing.point(1.93f, 0);
            a.as(fitting).canoe(nav - X * .02f, nav + X * .22f, .05f, .035f, s < 0 ? red : green);
            a.ribbon(10, .038f, formation, [&](float u) { return wing.surface(1.955f, lerpf(.42f, .62f, u)); }, .002f);
            wicks(a, wing, 1.4f, 1.9f, 3);

            auto t = a.as(tail);
            for (float r : sides) {
                plate(t, stab, 0, 3, 0, r * .17f, edge, 8);
                plate(t, stab, 0, 3, r * .17f, r * .93f, r > 0 ? panel : paint, 18);
                plate(t, stab, 0, 3, r * .93f, r, edge, 5);
                t.ribbon(40, .035f, tape, [&](float u) { return stab.surface(lerpf(1.02f, 2, u), r * .18f); });
                score(t, stab, {1.35f, r * .2f}, {1.35f, r * .93f}, .012f);
                plate(t, fin, 0, 3, 0, r * .17f, edge, 8);
                plate(t, fin, 0, 3, r * .17f, r * .83f, r > 0 ? paint : panel, 16);
                plate(t, fin, 0, 3, r * .83f, r, panel, 8, .03f);
                flapOutline(t, fin, 1.08f, 1.86f, r * .83f, 1, .020f);
                t.ribbon(40, .035f, tape, [&](float u) { return fin.surface(lerpf(1.0f, 2, u), r * .18f); });
                for (float k : {1.3f, 1.62f}) score(t, fin, {k, r * .2f}, {k, r * .83f}, .012f);
                t.ribbon(10, .038f, formation, [&](float u) { return fin.surface(lerpf(1.62f, 1.84f, u), r * .52f); }, .002f);
                // Outer faces read forward to aft on the port fin and aft to forward to starboard
                bool flip = (s > 0) != (r > 0);
                stencil(t, "RS", .34f, ink, [&](Vec2 q) { return finSide(fin, 12.15f + (flip ? -q.x : q.x), 3.28f + q.y, r); });
                stencil(t, serial(3), .17f, ink, [&](Vec2 q) { return finSide(fin, 12.12f + (flip ? -q.x : q.x), 2.93f + q.y, r); });
            }
            tip(t, stab, edge);
            tip(t, fin, edge);
        }
    }

    // Convergent-divergent nozzle with fifteen overlapping, saw-toothed flaps.
    void nozzle() {
        auto a = group("Afterburner nozzle", power).local(at({0, 0, 2.02f}));
        constexpr int flaps = 15;
        constexpr float x0 = 13.42f, x1 = 14.62f, r0 = .665f, r1 = .505f;
        auto ring = [](float x, float r, float t) { return Vec3{x, r * std::sin(t), r * std::cos(t)}; };
        a.ribbon(72, .10f, titanium, [&](float u) {
            float t = u * kTwoPi;
            return Skin{ring(x0, .672f, t), normalize(ring(0, 1, t))};
        });
        for (int i = 0; i < flaps; i++) {
            for (int over : {0, 1}) { // Seals sit under the main flaps
                float mid = kTwoPi * (i + .5f * over) / flaps, half = kPi / flaps * (over ? .62f : .86f), lift = over ? -.012f : .008f;
                float tilt = Rng(seed.child("flap", 2 * i + over)).range(-.006f, .006f);
                auto face = [&](float u, float v, float sink) {
                    float d = 2 * v - 1, tooth = .15f * (1 - std::abs(d));
                    float x = lerpf(x0, x1 + tooth - (over ? .05f : 0), u), k = saturate((x - x0) / (x1 - x0));
                    float r = lerpf(r0, r1, k * k * (.65f + .35f * k)) + lift + tilt * k - sink - .010f * d * d;
                    return ring(x, r, mid + half * d);
                };
                a.patch(14, 6, ceramic, [&](float u, float v) { return face(u, v, 0); }, tint("petal", 2 * i + over, .22f));
                a.skin(14, 6, scorched, [&](float u, float v) {
                    Vec3 p = face(u, v, .022f);
                    return Skin{p, normalize(Vec3{0, -p.y, -p.z})};
                });
                for (float e : {.02f, .98f})
                    a.tube(12, .007f, over ? scorched : titanium, [&](float u) { return face(u, e, .010f); }, 6);
            }
            float t = kTwoPi * i / flaps;
            a.rod(ring(x0 + .12f, .70f, t), ring(x0 + .55f, .655f, t), .013f, steel, 8); // Actuator links
        }
        // Augmentor bore with flame-holder gutters
        a.skin(10, 48, scorched, [&](float u, float v) {
            Vec3 p = ring(lerpf(12.4f, 14.3f, u), .50f - .03f * u, v * kTwoPi);
            return Skin{p, normalize(Vec3{0, -p.y, -p.z})};
        });
        a.skin(4, 48, cavity, [&](float u, float v) { return Skin{ring(12.7f, .50f * u, v * kTwoPi), X}; });
        for (float r : {.17f, .33f}) a.tube(48, .018f, steel, [&](float u) { return ring(12.95f, r, u * kTwoPi); }, 6);
        for (int i = 0; i < 12; i++) a.rod(ring(12.95f, .08f, i * kTwoPi / 12), ring(12.95f, .48f, i * kTwoPi / 12), .014f, steel, 6);
    }

    void gearLeg(Assembly base, const Tire& t, InstanceGroup& wheels, Vec3 hub, Vec3 top, float inboard, float r, Vec3 brace) {
        Assembly a = base.as(gear);
        Vec3 foot = hub + Y * inboard, dir = normalize(top - foot), low = lerp(foot, top, .42f);
        a.rod(low, top, r, strut, 24);
        a.rod(foot, low, r * .72f, chrome, 20);
        a.rod(low, low + dir * (r * .5f), r * 1.2f, strut, 24);
        a.rod(foot - Y * (std::copysign(.05f, inboard)), hub, r * .62f, steel, 16);
        a.rod(foot + Y * (.35f * -inboard), hub, t.radius * .40f, steel, 24);
        Vec3 knee = lerp(foot, low, .5f) + X * (r * 3.f);
        for (float s : sides) {
            a.rod(low + Y * (s * r * .5f), knee, r * .20f, strut, 8);
            a.rod(foot + Y * (s * r * .5f), knee, r * .20f, strut, 8);
            a.tube(18, .009f, hose, [&](float u) {
                Vec3 p = lerp(top, foot, u);
                return p + Vec3{-r * (1.1f + .8f * std::sin(kPi * u)), s * r * .5f, 0};
            }, 6);
        }
        a.rod(lerp(low, top, .25f), brace, r * .42f, strut, 14);
        a.rod(lerp(low, top, .45f), lerp(low, brace, .75f) + Z * .10f, r * .25f, chrome, 10);
        wheels.add(a.frame * at(hub));
    }

    void undercarriage() {
        Tire main = tire(.42f, .29f, .20f), nose = tire(.30f, .19f, .14f);
        InstanceGroup mains, noses;
        mains.prototype_index = main.proto;
        noses.prototype_index = nose.proto;
        auto l = group("Tricycle landing gear", gear);
        for (float s : sides) {
            auto a = mirrored(l, s);
            gearLeg(a, main, mains, {9.35f, 1.78f, main.axle}, {9.15f, 1.38f, 1.32f}, -.26f, .080f, {8.35f, 1.15f, 1.15f});
            a.box({9.1f, 1.32f, 1.035f}, {1.55f, .62f, .05f}, cavity, .01f);
            a.patch(16, 8, panel, [&](float u, float v) { // Outboard door hangs from the trunk corner
                float x = lerpf(8.35f, 9.95f, u) + .10f * std::abs(2 * v - 1);
                return Vec3{x, 1.70f + .22f * v + .02f * std::sin(kPi * u), 1.22f - .52f * v};
            });
            a.patch(12, 6, liner, [&](float u, float v) {
                float x = lerpf(8.35f, 9.95f, u) + .10f * std::abs(2 * v - 1);
                return Vec3{x, 1.685f + .22f * v + .02f * std::sin(kPi * u), 1.22f - .52f * v};
            });
            a.patch(12, 6, panel, [&](float u, float v) {
                return Vec3{lerpf(3.05f, 4.45f, u), .24f + .11f * v, 1.27f - .36f * v};
            });
        }
        gearLeg(l, nose, noses, {3.75f, 0, nose.axle}, {3.95f, .16f, 1.38f}, .16f, .060f, {3.0f, .05f, 1.30f});
        l.box({3.72f, 0, 1.262f}, {1.4f, .46f, .05f}, cavity, .01f);
        for (float z : {.86f, 1.02f}) {
            l.as(fitting).rod({3.79f, .13f, z}, {3.70f, .13f, z}, .062f, strut, 22);
            l.as(fitting).rod({3.705f, .13f, z}, {3.69f, .13f, z}, .055f, metal, 22);
        }
        asset.instances.push_back(std::move(mains));
        asset.instances.push_back(std::move(noses));
    }

    void build() {
        middle = 7.9f;
        for (auto* c : {&crown, &beam}) c->fit();
        fuselage();
        cockpit();
        trunks();
        surfaces();
        nozzle();
        undercarriage();
        frameAirframe(1, 1.9f);
        if (params.get_float("apron", 1) > 0) {
            Vec3 n = stand(3.75f, 0);
            std::vector<Contact> stains{{{0, n.y - 1.2f, .5f}, 2.4f, .16f}, {{0, stand(10.8f, 0).y, .55f}, 1.6f, .5f}, {{0, stand(17.5f, 0).y, .6f}, 3.2f, 1.0f}};
            std::vector<Vec3> chocks{stand(3.40f, 0), stand(4.10f, 0)}, cones;
            for (float s : sides) {
                stains.push_back({stand(9.6f, s * 1.78f, .6f), 3.6f, .22f});
                chocks.insert(chocks.end(), {stand(8.86f, s * 1.78f), stand(9.84f, s * 1.78f)});
                cones.push_back(stand(10.2f, s * 6.4f));
            }
            pavement({{26, 26}, false, 6.1f, n.y}, stains);
            groundEquipment(chocks, cones);
            fireBottle(stand(2.4f, 4.4f), .7f);
        } else
            asset.terrain_hint.enabled = false;
        weather(1.2f, 1.2f);
        asset.estimated_mass_kg = 14600;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "fighter_jet_aircraft";
    asset.category = "vehicle.defense";
    Fighter(asset, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("fighter_jet_aircraft", "vehicle.defense",
                    "Low-observable multirole fighter with chined fuselage, amber bubble canopy, canted fins and sawtooth nozzle",
                    generate)
