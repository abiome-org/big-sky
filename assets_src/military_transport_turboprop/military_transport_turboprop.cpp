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

struct Airlifter : Airframe {
    using Airframe::Airframe;
    static constexpr float axis = 2.95f;
    Body body{{{0, -.98f, -.98f, 0}, {.05f, -.62f, -1.32f, .36f}, {.2f, -.34f, -1.58f, .67f}, {.55f, -.08f, -1.79f, 1.01f},
               {1.05f, .12f, -1.92f, 1.29f}, {1.5f, .28f, -1.98f, 1.46f}, {1.95f, .58f, -2.05f, 1.63f},
               {2.4f, 1.02f, -2.09f, 1.77f}, {2.9f, 1.47f, -2.12f, 1.90f}, {3.4f, 1.79f, -2.14f, 2.00f},
               {4.1f, 2.01f, -2.15f, 2.09f}, {5.2f, 2.12f, -2.15f, 2.14f}, {6.8f, 2.15f, -2.15f, 2.15f},
               {16.2f, 2.15f, -2.15f, 2.15f}, {18.2f, 2.15f, -1.83f, 2.13f}, {20.2f, 2.15f, -1.20f, 2.05f},
               {22.4f, 2.14f, -.42f, 1.82f}, {24.6f, 2.10f, .34f, 1.38f}, {26.6f, 2.02f, .98f, .86f},
               {28.4f, 1.88f, 1.42f, .38f}, {29.6f, 1.74f, 1.60f, .09f}},
              axis};
    static constexpr float dihedral = .0436f, wingZ = 4.86f;
    Wing wing{{{{10.f, 0, wingZ}, 4.88f, .180f, .045f, 0}, {{10.05f, 5.4f, wingZ + .235f}, 4.75f, .176f, .04f, .04f},
               {{10.72f, 19.9f, wingZ + .868f}, 2.52f, .125f, .005f, .04f},
               {{10.98f, 20.3f, wingZ + .885f}, 1.75f, .105f, .005f, .04f}},
              .024f};
    Wing stab{{{{23.75f, 0, 5.02f}, 4.15f, .12f, 0, 0}, {{25.55f, 7.75f, 5.06f}, 1.95f, .11f, 0, 0},
               {{25.92f, 8.03f, 5.06f}, 1.30f, .10f, 0, 0}}};
    Wing fin{{{{16.9f, 0, 4.85f}, 11.4f, .03f, 0, kHalfPi}, {{20.6f, 0, 5.42f}, 7.8f, .06f, 0, kHalfPi},
              {{22.55f, 0, 6.15f}, 5.92f, .115f, 0, kHalfPi}, {{25.75f, 0, 11.45f}, 2.95f, .12f, 0, kHalfPi},
              {{26.35f, 0, 11.78f}, 2.05f, .11f, 0, kHalfPi}}};
    static constexpr float propX = 7.05f, diskR = 2.055f, hubZ = 4.02f;
    Body nacelle{{{0, .05f, .05f, 0}, {.04f, .35f, -.35f, .35f}, {.30f, .43f, -.60f, .43f}, {1.f, .53f, -.80f, .50f},
                  {2.2f, .67f, -.87f, .54f}, {3.4f, .82f, -.84f, .55f}, {4.6f, .88f, -.66f, .51f}, {5.7f, .84f, -.36f, .41f},
                  {6.5f, .74f, -.05f, .25f}, {7.0f, .60f, .28f, .06f}},
                 0};
    Body sponson{{{0, .02f, .02f, 0}, {.2f, .32f, -.26f, .26f}, {.9f, .66f, -.56f, .55f}, {2.2f, .90f, -.74f, .80f},
                  {3.6f, .96f, -.78f, .88f}, {6.0f, .94f, -.78f, .88f}, {7.4f, .72f, -.62f, .66f}, {8.7f, .34f, -.30f, .30f},
                  {9.3f, .05f, -.05f, .05f}},
                 1.47f};
    Body tank{{{0, .01f, -.01f, .01f}, {.12f, .17f, -.17f, .17f}, {.7f, .40f, -.40f, .40f}, {1.8f, .52f, -.52f, .52f},
               {5.2f, .52f, -.52f, .52f}, {6.8f, .32f, -.32f, .32f}, {7.8f, .06f, -.06f, .06f}},
              0};

    Vec3 tone{params.get_float("paint_r", .098f), params.get_float("paint_g", .106f), params.get_float("paint_b", .112f)};
    Mat paint = matte("airlift_grey", tone, .13f, .62f, .06f);
    Mat upper = matte("sun_chalked_grey", tone * 1.08f, .14f, .68f, .02f);
    Mat patchwork = matte("touch_up_grey", tone * .78f, .12f, .48f, .16f);
    Mat radomePaint = matte("rain_erosion_black", {.0165f, .0165f, .0175f}, .024f, .34f, .30f);
    Mat ink = matte("low_visibility_stencil", tone * .25f, .035f);
    Mat composite = finish("propeller_composite", {.021f, .021f, .023f}, .032f, .50f, 0, .06f);
    Mat tipPaint = matte("propeller_tip_yellow", {.40f, .25f, .03f}, .46f);
    Mat soot = matte("exhaust_soot", {.035f, .034f, .033f}, .045f, .8f, 0);

    void port(Assembly a, float x, float z, float r) {
        for (auto [lift, radius, mat] : {std::tuple{.003f, r * 1.32f, gasket}, {.007f, r, glass}})
            a.as(glazing).skin(28, 2, mat, [&](float u, float v) {
                Vec2 q = outline(u, 1) * (radius * v);
                Skin k = body.side(x + q.x, z + q.y);
                return Skin{k.p + k.n * lift, k.n};
            });
    }

    void fuselage() {
        auto skin = group("Fuselage skins", hull);
        // Two rows of flat transparencies: windshield and quarter panes above, chin panes below.
        std::vector<Pane> panes{{{{{2.12f, .035f}, {2.20f, .40f}, {2.84f, .34f}, {2.78f, .032f}}}},
                                {{{{2.23f, .46f}, {2.42f, .83f}, {3.02f, .67f}, {2.87f, .39f}}}},
                                {{{{2.48f, .88f}, {2.93f, 1.11f}, {3.34f, .86f}, {3.07f, .72f}}}},
                                {{{{3.02f, 1.13f}, {3.62f, 1.20f}, {3.72f, .93f}, {3.42f, .88f}}}},
                                {{{{3.72f, 1.21f}, {4.30f, 1.22f}, {4.30f, .97f}, {3.82f, .945f}}}},
                                {{{{2.62f, 1.31f}, {3.05f, 1.49f}, {3.05f, 1.25f}, {2.72f, 1.13f}}}},
                                {{{{3.15f, 1.51f}, {3.62f, 1.55f}, {3.62f, 1.30f}, {3.15f, 1.27f}}}}};
        auto zero = [](float) { return 0.f; };
        auto under = [](float) { return kPi; };
        constexpr float deck = 1.66f, aft = 4.6f;
        auto brow = [](float) { return deck; };
        for (float s : sides) {
            auto a = mirrored(skin, s);
            flightDeck(a, body, 1.95f, aft, deck, panes, paint, .060f);
            sheets(a, body, 0, 1.22f, zero, under, radomePaint, 34);
            sheets(a, body, 1.22f, 1.95f, zero, brow, paint, 20);
            sheets(a, body, 1.22f, aft, brow, under, paint, 18);
            auto mid = [](float x) { return lerpf(1.15f, .9f, smoothstep(17, 27, x)); };
            sheets(a, body, aft, body.length, zero, mid, upper, 18, 2.4f);
            sheets(a, body, aft, body.length, mid, under, paint, 26, 2.4f);
            for (float th : {.42f, .80f, 1.15f, 1.55f, 1.95f, 2.4f})
                a.ribbon(110, .011f, gap, [&](float u) { return body.skin(lerpf(4.9f, 16, u), th); }, .0008f);
            for (int i = 0; i < 9; i++) { // Replaced and repainted access panels
                Rng rng(seed.child("panel", i + 20 * (s > 0)));
                float x = rng.range(5.5f, 22), z = rng.range(-1.2f, 1.5f), w = rng.range(.18f, .55f), h = rng.range(.12f, .34f);
                a.coating().skin(6, 4, rng.chance(.5f) ? patchwork : upper, [&](float u, float v) {
                    Skin k = body.side(x + w * (2 * u - 1), z + h * (2 * v - 1));
                    return Skin{k.p + k.n * .0010f, k.n};
                });
                a.ribbon(48, .010f, gap, [&](float u) {
                    Vec2 q = outline(u, .1f);
                    return body.side(x + w * q.x, z + h * q.y);
                }, .0018f);
            }

            if (s < 0) { // Crew entry door with its folding step rail
                door(a, body, {4.35f, -.95f}, {.42f, .82f}, false);
                port(a, 4.35f, -.42f, .10f);
            } else
                port(a, 5.1f, .45f, .17f);
            door(a, body, {17.35f, -.18f}, {.48f, .98f}, false); // Paratroop door
            port(a, 17.35f, .32f, .16f);
            for (float x : {7.9f, 9.3f, 15.4f}) port(a, x, .52f, .17f);

            auto seam = [&](float x0, float t0, float x1, float t1, float width) { // Ramp and aft cargo door
                a.ribbon(48, width, ink, [&](float u) { return body.skin(lerpf(x0, x1, u), lerpf(t0, t1, u)); }, .002f);
            };
            seam(16.3f, 2.30f, 16.3f, kPi, .07f);
            seam(16.3f, 2.30f, 19.6f, 2.18f, .05f);
            seam(19.6f, 2.18f, 19.6f, kPi, .07f);
            seam(19.6f, 2.18f, 24.7f, 2.05f, .05f);
            seam(24.7f, 2.05f, 24.7f, kPi, .05f);
            for (int i = 0; i < 5; i++) { // Ramp uplocks
                Skin h = body.skin(16.8f + .62f * i, 2.25f);
                a.box(h.p + h.n * .025f, {.22f, .07f, .09f}, paint, .02f);
            }
            // Beaver-tail strake
            a.patch(20, 5, paint, [&](float u, float v) {
                Skin k = body.skin(lerpf(23.8f, 28.4f, u), 2.35f);
                return k.p + Vec3{0, .5f, -.85f} * (.34f * v * std::sin(kPi * std::min(u + .05f, 1.f)));
            });

            lettering(a, body, "RESCUE", {4.35f, .12f}, .12f, s > 0, ink);
            lettering(a, body, serial(5), {20.7f, 1.05f}, .32f, s > 0, ink);
            a.ribbon(30, .09f, ink, [&](float u) { return body.side(propX, lerpf(-1.0f, 1.6f, u)); }, .002f); // Propeller plane
            probes(a, body, 2.35f, -.62f);
            radome(a, body, 1.22f);

            auto p = mirrored(skin, s).local(at({8.6f, 1.82f, 0}));
            pod(p, sponson, paint, 72, 48);
            for (float x : {1.15f, 2.5f, 6.6f, 7.9f})
                p.ribbon(48, .013f, gap, [&](float u) { return sponson.skin(x, kPi * u); });
            p.ribbon(60, .020f, ink, [&](float u) { // Main-gear door
                Vec2 q = outline(u, .12f);
                return sponson.skin(4.55f + 1.85f * q.x, 1.95f + .42f * q.y);
            });
            p.ribbon(48, .016f, gap, [&](float u) {
                Vec2 q = outline(u, .5f);
                return sponson.skin(1.75f + .36f * q.x, 1.35f + .28f * q.y);
            });
            for (int i = 0; i < 5; i++) { // Auxiliary power unit louvres
                Skin k = sponson.skin(7.0f + .12f * i, 1.2f);
                p.box(k.p, {.05f, .05f, .36f}, cavity, .008f);
            }
            for (float x : {5.7f, 19.2f}) { // Flare dispensers
                Skin k = body.side(x, -1.35f);
                a.box(k.p + k.n * .01f, {.42f, .10f, .30f}, patchwork, .02f);
                for (int i = 0; i < 12; i++)
                    a.box(k.p + k.n * .062f + Vec3{-.15f + .06f * (i % 6), 0, i < 6 ? -.06f : .06f}, {.042f, .012f, .08f}, cavity, .002f);
            }
            Skin warn = body.side(26.9f, 1.45f); // Missile-warning aperture
            a.as(fitting).rod(warn.p - warn.n * .03f, warn.p + warn.n * .10f, .11f, patchwork, 20);
            a.as(fitting).rod(warn.p + warn.n * .10f, warn.p + warn.n * .106f, .08f, glass, 20);
        }
        outlet(skin, body);
        skin.patch(64, 28, upper, [&](float u, float v) { // Wing-to-body fairing
            float x = lerpf(8.7f, 17.f, u), e = smoothstep(8.7f, 10.6f, x) * (1 - smoothstep(13.f, 17.f, x));
            float p = (v - .5f) * kPi, c = std::cos(p), sn = std::sin(p);
            return Vec3{x, lerpf(.7f, 1.22f, e) * spow(sn, lerpf(1.f, .8f, e)),
                        4.45f + lerpf(.60f, .89f, e) * std::pow(std::max(c, 1e-5f), lerpf(1.1f, .5f, e))};
        });
        for (float x : {5.4f, 7.1f, 18.9f}) antenna(skin, body.skin(x, 0), .34f, .34f, patchwork);
        for (float x : {5.9f, 7.6f, 15.8f}) antenna(skin, body.skin(x, kPi), .28f, .30f, patchwork);
        skin.as(fitting).canoe({17.3f, 0, 5.14f}, {19.9f, 0, 5.14f}, .42f, .28f, patchwork, 26, 20); // Satcom fairing
        beacon(skin, body.skin(8.1f, 0), red, .08f);
        beacon(skin, body.skin(14.6f, kPi), red, .08f);
        for (float x : {4.75f, 16.7f}) // Overhead escape hatches
            skin.ribbon(60, .030f, ink, [&](float u) {
                Vec2 q = outline(u, .25f);
                return body.skin(x + .36f * q.x, .17f * q.y);
            }, .002f);
    }

    void wings() {
        auto both = group("High wing", airfoil);
        float inner = wing.at(.3f), joint = wing.at(5.4f), end = wing.at(19.9f), last = wing.last();
        float hinge = std::sqrt(.73f), nose = std::sqrt(.055f), gapY = wing.at(12.45f);
        for (float s : sides) {
            auto a = mirrored(both, s);
            for (auto [p, q, t] : {std::array{inner, joint, .02f}, {joint, wing.at(9.8f), -.02f}, {wing.at(9.8f), wing.at(14.8f), .03f},
                                   {wing.at(14.8f), end, -.03f}, {end, last, 0.f}}) {
                plate(a, wing, p, q, -nose, nose, patchwork, 14, t);
                plate(a, wing, p, q, nose, std::sqrt(.42f), upper, 14, t + tint("skin", int(p * 40), .05f));
                plate(a, wing, p, q, std::sqrt(.42f), hinge, upper, 10, t + tint("skin", int(p * 40) + 1, .05f));
                plate(a, wing, p, q, -1, -nose, paint, 26, -t);
                score(a, wing, {p, nose}, {p, hinge}, .020f);
            }
            for (auto [p, q, t] : {std::array{inner, wing.at(5.95f), .07f}, {wing.at(6.05f), gapY, .03f}, {gapY, end, -.06f}, {end, last, 0.f}}) {
                plate(a, wing, p, q, hinge, 1, upper, 10, t);
                if (q == last) continue;
                flapOutline(a, wing, p, q, hinge, 1, .045f);
                flapOutline(a, wing, p, q, -hinge, 1, .045f);
            }
            for (float y : {2.f, 3.7f, 7.6f, 12.f, 13.4f, 16.4f, 18.2f}) score(a, wing, {wing.at(y), nose}, {wing.at(y), hinge}, .012f);
            for (float c : {.2f, .55f}) score(a, wing, {inner, std::sqrt(c)}, {end, std::sqrt(c)}, .012f);
            for (float y : {3.f, 6.8f, 8.6f, 11.6f, 14.f}) // Fuel tank dipsticks and access doors
                a.ribbon(36, .012f, gap, [&](float u) {
                    Vec2 q = outline(u, .9f);
                    return wing.surface(wing.at(y + .26f * q.x), .61f + .032f * q.y);
                }, .0018f);
            for (float c : {.10f, .70f}) // Walkway limits
                a.ribbon(60, .06f, ink, [&](float u) { return wing.surface(lerpf(inner, wing.at(11.4f), u), std::sqrt(c)); }, .003f);
            a.ribbon(12, .06f, ink, [&](float u) { return wing.surface(wing.at(11.4f), std::sqrt(lerpf(.10f, .70f, u))); }, .003f);
            tip(a, wing, upper);
            for (float y : {2.9f, 6.9f, 9.0f, 11.8f, 14.6f, 17.6f}) {
                float k = wing.at(y), r = y < 12 ? .15f : .10f;
                Vec3 p = wing.point(k, -.78f), q = wing.point(k, -.99f);
                a.canoe(p - Z * (.3f * r), q + Vec3{.12f, 0, -.8f * r}, r * .5f, r, paint, 18, 12);
            }
            wicks(a, wing, wing.at(13.f), wing.at(19.7f), 8);
            Vec3 nav = wing.point(end + .4f, 0);
            a.as(fitting).canoe(nav - X * .05f, nav + X * .34f, .09f, .07f, s < 0 ? red : green);
            for (float y : {12.9f, 13.25f}) { // Leading-edge landing lights
                Skin k = wing.surface(wing.at(y), -.06f);
                a.as(fitting).rod(k.p - k.n * .05f, k.p + k.n * .006f, .12f, metal, 24);
                a.as(fitting).rod(k.p + k.n * .006f, k.p + k.n * .012f, .105f, glass, 24);
            }

            // Underwing fuel tank between the engines
            float y = 7.55f, base = wingZ + dihedral * y;
            auto t = a.local(at({8.75f, y, base - 1.26f}));
            pod(t, tank, paint, 48, 36);
            for (float x : {1.3f, 3.f, 5.2f}) t.ribbon(40, .012f, gap, [&](float u) { return tank.skin(x, kTwoPi * u); });
            pylon(a, y, 10.5f, 14.1f, .16f, [&](float) { return base - .86f; }, [&](float) { return base - .20f; }, paint);
        }
    }

    // Slab-sided pylon with airfoil plan section.
    template <class Lo, class Hi> void pylon(Assembly a, float y, float x0, float x1, float half, Lo lo, Hi hi, Mat mat) {
        a.patch(36, 6, mat, [&](float u, float v) {
            float tau = 2 * u - 1, x = lerpf(x0, x1, tau * tau);
            return Vec3{x, y + 2 * half * thickness(tau), lerpf(lo(x), hi(x), v)};
        });
    }

    void empennage() {
        auto g = group("Conventional tail", tail);
        float hinge = std::sqrt(.66f);
        for (float s : sides) {
            auto a = mirrored(g, s);
            for (float t : sides) {
                Mat m = t > 0 ? upper : paint;
                plate(a, stab, 0, 2, 0, t * .24f, patchwork, 6);
                plate(a, stab, 0, 2, t * .24f, t * hinge, m, 14);
                plate(a, stab, 0, 2, t * hinge, t, m, 8, .05f);
                flapOutline(a, stab, .13f, 1.f, t * hinge, 1, .035f);
                for (float k : {.3f, .55f, .8f}) score(a, stab, {k, t * .24f}, {k, t * hinge}, .012f);
            }
            tip(a, stab, upper);
            wicks(a, stab, .4f, .96f, 5);
        }
        for (float t : sides) {
            plate(g, fin, 0, 4, 0, t * .22f, patchwork, 8);
            plate(g, fin, 0, 4, t * .22f, t * hinge, paint, 18);
            plate(g, fin, 0, 4, t * hinge, t, paint, 9, .04f);
            flapOutline(g, fin, 2.02f, 2.98f, t * hinge, 1, .035f);
            for (float z : {7.3f, 8.7f, 10.1f}) {
                float k = 2 + (z - 6.15f) / 5.3f;
                score(g, fin, {k, t * .22f}, {k, t * hinge}, .012f);
            }
            score(g, fin, {2.f, t * .56f}, {2.98f, t * .56f}, .012f);
            stencil(g, serial(4), .52f, ink, [&](Vec2 q) { return finSide(fin, 26.6f + t * q.x, 8.0f + q.y, t); });
            stencil(g, "RS", .78f, ink, [&](Vec2 q) { return finSide(fin, 26.55f + t * q.x, 9.35f + q.y, t); });
            auto level = [&](float z) { return 2 + (z - 6.15f) / 5.3f; }; // Tail band
            plate(g, fin, level(10.65f), level(11.05f), t * .06f, t * .99f, ink, 16, 0, .003f);
        }
        tip(g, fin, paint);
        beacon(g, {{27.2f, 0, 11.86f}, Z}, red, .09f);
        g.as(fitting).canoe({29.3f, 0, axis + 1.67f}, {30.05f, 0, axis + 1.67f}, .13f, .13f, patchwork, 16, 12);
        wicks(g, fin, 2.2f, 2.95f, 4);
    }

    // Six-blade swept propeller, authored on the +x (aft) shaft axis.
    uint32_t propeller() {
        Prototype proto;
        proto.name = "Six-blade scimitar propeller";
        auto& m = proto.meshes.emplace_back();
        m.name = proto.name;
        Assembly a{m, power};
        auto surface = [](float v, float tau) {
            float r = lerpf(.29f, diskR, v), root = smoothstep(0, .20f, v);
            float chord = lerpf(.17f, .43f * std::pow(std::max(.03f, 1 - std::pow(v, 6.f)), .5f), root);
            float pitch = lerpf(1.02f, .42f, std::pow(v, .75f)), thick = lerpf(.85f, lerpf(.17f, .045f, v), root);
            float c = tau * tau, z = chord * thick * thickness(tau) * (1 - .12f * (1 - root));
            float sweep = .12f * std::sin(2.6f * v) - .44f * v * v * v; // Leading edge runs forward, then sweeps back
            float x = chord * (.38f - c) + sweep * .62f;
            float along = x * std::cos(pitch) + z * std::sin(pitch), axial = -x * std::sin(pitch) + z * std::cos(pitch);
            return Vec3{axial, -along, r};
        };
        for (int i = 0; i < 6; i++) {
            auto f = a.local(Mat4::rotation_x(kTwoPi * i / 6));
            auto zone = [&](float v0, float v1, float t0, float t1, int cols, int rows, Mat mat, float lift) {
                f.skin(cols, rows, mat, [&](float u, float v) {
                    Skin s = probe([&](float t, float r) { return surface(r, t); }, clampf(lerpf(t0, t1, u), -.99f, .99f),
                                   clampf(lerpf(v0, v1, v), .004f, .996f), .004f, .003f);
                    return Skin{s.p + s.n * lift, s.n};
                });
            };
            zone(0, .955f, -1, 1, 28, 40, composite, 0);
            zone(.955f, 1, -1, 1, 28, 8, tipPaint, 0);
            zone(.32f, .95f, -.22f, .22f, 10, 30, titanium, .0012f); // Erosion sheath
            f.rod({0, 0, .20f}, {0, 0, .325f}, .105f, steel, 20);
        }
        Lathe spinner{{{-.62f, .004f}, {-.585f, .075f}, {-.48f, .175f}, {-.29f, .272f}, {-.06f, .333f}, {.19f, .352f}}, 1};
        a.lathe(spinner, 0, 5, 28, 48, patchwork);
        a.ribbon(48, .010f, gap, [&](float u) { return spinner.skin(3.4f, u * kTwoPi); });
        a.skin(2, 40, cavity, [&](float u, float v) {
            float r = .35f * u, t = v * kTwoPi;
            return Skin{{.19f, r * std::sin(t), r * std::cos(t)}, X};
        });
        return asset.add_prototype(std::move(proto));
    }

    void engines() {
        auto g = group("Turboprop nacelles", power);
        InstanceGroup props;
        props.prototype_index = propeller();
        int index = 0;
        for (float y : {4.95f, 10.2f})
            for (float s : sides) {
                float z = hubZ + (y - 4.95f) * dihedral;
                auto a = mirrored(g, s).local(at({propX + .21f, y, z}));
                pod(a, nacelle, paint, 64, 48);
                for (float x : {.45f, 1.5f, 2.7f, 4.6f})
                    a.ribbon(56, .013f, gap, [&](float u) { return nacelle.skin(x, kTwoPi * u); });
                for (float th : {.6f, 1.45f, 2.3f})
                    for (float sign : sides)
                        a.ribbon(24, .012f, gap, [&](float u) { return nacelle.skin(lerpf(.45f, 4.6f, u), sign * th); });
                for (float sign : sides) // Oil cooler and nacelle vents
                    for (int i = 0; i < 5; i++) {
                        Skin k = nacelle.skin(1.9f + .13f * i, sign * 1.95f);
                        a.box(k.p, {.06f, .05f, .26f}, cavity, .008f);
                    }
                // Crescent chin intake with a dark throat
                auto chin = a.local(at({-.03f, 0, -.61f}) * Mat4::scale({1.25f, 1.42f, .66f}));
                Lathe lip{{{.55f, .215f}, {.25f, .215f}, {.06f, .232f}, {.004f, .258f}, {.03f, .290f}, {.16f, .325f}, {.80f, .355f}}, 1};
                chin.lathe(lip, 0, 2, 8, 40, liner);
                chin.lathe(lip, 2, 5, 14, 40, patchwork);
                chin.lathe(lip, 5, 6, 8, 40, paint);
                chin.skin(2, 32, cavity, [&](float u, float v) {
                    float r = .22f * u, t = v * kTwoPi;
                    return Skin{{.42f, r * std::sin(t), r * std::cos(t)}, -X};
                });
                // Flattened tailpipe under the wing and its soot trail
                auto pipe = a.local(at({0, 0, -.10f}) * Mat4::scale({1, 1, .72f}));
                Vec3 p{5.3f, 0, -.20f}, q{7.05f, 0, -.30f};
                pipe.tube(12, .30f, titanium, [&](float u) { return lerp(p, q, u); }, 32);
                pipe.skin(3, 28, cavity, [&](float u, float v) {
                    float r = .295f * u, t = v * kTwoPi;
                    return Skin{q + Vec3{-.03f, r * std::cos(t), r * std::sin(t)}, X};
                });
                a.coating().skin(20, 8, soot, [&](float u, float v) {
                    float w = .20f + .10f * u;
                    Skin k = wing.surface(wing.at(y + w * (2 * v - 1)), -std::sqrt(lerpf(.62f, .985f, u)));
                    return Skin{k.p - Vec3{propX + .21f, y, z} + k.n * .003f, k.n};
                });
                float turn = Rng(seed.child("spool", index++)).range(0, kTwoPi);
                // All four turn the same way, so port hubs are placed, not mirrored.
                props.add(g.frame * at({propX, s * y, z}) * Mat4::rotation_x(turn));
            }
        asset.instances.push_back(std::move(props));
    }

    void undercarriage() {
        Tire main = tire(.71f, .50f, .30f), nose = tire(.49f, .33f, .20f);
        InstanceGroup mains, noses;
        mains.prototype_index = main.proto;
        noses.prototype_index = nose.proto;
        auto l = group("Tandem main gear and nose gear", gear);
        for (float s : sides) {
            auto a = mirrored(l, s);
            for (float x : {12.35f, 13.95f}) {
                Vec3 c{x, 2.19f, main.axle};
                a.rod(c - Y * .62f, c + Y * .05f, .085f, steel, 16);
                a.rod({x, 1.68f, main.axle - .10f}, {x, 1.68f, 2.05f}, .12f, strut, 20);
                a.rod(c - Y * .30f, c - Y * .08f, .27f, steel, 24);
                float spin = Rng(seed.child("wheel", mains.count())).range(0, kTwoPi);
                InstanceState state;
                state.tint_scale = Vec3(1 + .12f * std::sin(spin));
                mains.add(a.frame * at(c), state);
            }
            a.rod({12.35f, 1.68f, .74f}, {13.95f, 1.68f, .74f}, .07f, strut, 14);
            a.box({13.15f, 2.18f, .735f}, {3.35f, .66f, .04f}, cavity, .01f); // Open wheel well
            a.patch(12, 5, paint, [&](float u, float v) {                      // Outboard door edge
                return Vec3{13.15f + 3.3f * (u - .5f), 2.50f + .05f * v + .02f * std::sin(kPi * u), 1.06f - .27f * v};
            });
        }
        leg(l, nose, noses, {3.35f, 0, 1.55f}, 3.05f, 0, {0}, .27f, .10f, {2.2f, 0, 1.30f});
        l.box({3.0f, 0, .925f}, {1.9f, .86f, .06f}, cavity, .01f);
        for (float s : sides)
            l.patch(10, 6, paint, [&](float u, float v) {
                return Vec3{lerpf(2.1f, 3.95f, u), s * (.47f + .10f * v + .02f * std::sin(kPi * u)), .98f - .42f * v};
            });
        l.as(fitting).rod({2.92f, 0, 1.12f}, {2.80f, 0, 1.12f}, .085f, metal, 24);
        l.as(fitting).rod({2.80f, 0, 1.12f}, {2.785f, 0, 1.12f}, .075f, glass, 24);
        asset.instances.push_back(std::move(mains));
        asset.instances.push_back(std::move(noses));
    }

    void build() {
        middle = 14.9f;
        fuselage();
        wings();
        empennage();
        engines();
        undercarriage();
        frameAirframe(1, 4.4f);
        if (params.get_float("apron", 1) > 0) {
            Vec3 n = stand(3.05f, 0);
            std::vector<Contact> stains{{{0, n.y - 2.f, .55f}, 4.f, .3f}};
            std::vector<Vec3> chocks, cones{stand(-1.4f, 0), stand(31.5f, 0)};
            for (float s : sides) {
                stains.push_back({stand(14.5f, s * 2.2f, .72f), 8.f, .5f});
                for (float y : {4.95f, 10.2f}) stains.push_back({stand(9.6f, s * y, .62f), 2.4f, .55f});
                chocks.insert(chocks.end(), {stand(11.52f, s * 2.2f), stand(14.78f, s * 2.2f)});
                cones.insert(cones.end(), {stand(5.4f, s * 7.6f), stand(11.6f, s * 21.2f)});
            }
            pavement({{46, 46}, false, 7.6f, n.y}, stains);
            groundEquipment(chocks, cones);
            fireBottle(stand(3.6f, 5.8f), .5f);
        } else
            asset.terrain_hint.enabled = false;
        weather(1.3f, 2.6f);
        asset.estimated_mass_kg = 41800;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "military_transport_turboprop";
    asset.category = "vehicle.defense";
    Airlifter(asset, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("military_transport_turboprop", "vehicle.defense",
                    "Four-engine tactical airlifter with six-blade scimitar propellers, upswept cargo ramp and tandem sponson gear",
                    generate)
