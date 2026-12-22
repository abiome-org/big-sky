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
    PartId apron = asset.register_part("Flight line pavement", "ground.asphalt");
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

// Flat-plate loft: section corners run from the crown outboard to the keel, each corner follows
// its own curve along the hull. Strips between corners keep hard folds.
struct Facets {
    std::vector<Curve> y, z;
    float x0, x1;
    explicit Facets(const std::vector<std::pair<float, std::vector<Vec2>>>& s) : x0(s.front().first), x1(s.back().first) {
        y.resize(s.front().second.size());
        z.resize(y.size());
        for (auto& [x, ring] : s)
            for (size_t i = 0; i < y.size(); i++) {
                y[i].x.push_back(x);
                z[i].x.push_back(x);
                y[i].y.push_back(ring[i].x);
                z[i].y.push_back(ring[i].y);
            }
        for (auto* c : {&y, &z})
            for (auto& k : *c) k.fit();
    }
    int strips() const { return int(y.size()) - 1; }
    Vec3 corner(float x, int i) const { return {x, y[i](x), z[i](x)}; }
    Vec3 point(float x, int strip, float v) const { return lerp(corner(x, strip), corner(x, strip + 1), v); }
    Skin skin(float x, int strip, float v) const {
        return probe([&](float a, float b) { return point(a, strip, b); }, clampf(x, x0 + .011f, x1 - .011f), v, .01f, .01f);
    }
    Skin at(float x, int strip, float v) const { return {point(x, strip, v), skin(x, strip, v).n}; }
};

struct Gunship : Airframe {
    using Airframe::Airframe;
    Facets body{{{.62f, {{0, 1.63f}, {.24f, 1.62f}, {.37f, 1.52f}, {.40f, 1.30f}, {.37f, 1.08f}, {.24f, .96f}, {0, .95f}}},
                 {1.40f, {{0, 1.87f}, {.36f, 1.86f}, {.49f, 1.66f}, {.53f, 1.35f}, {.49f, 1.04f}, {.33f, .86f}, {0, .84f}}},
                 {2.60f, {{0, 1.94f}, {.44f, 1.94f}, {.55f, 1.72f}, {.58f, 1.36f}, {.54f, 1.00f}, {.38f, .80f}, {0, .79f}}},
                 {4.40f, {{0, 2.10f}, {.48f, 2.10f}, {.59f, 1.82f}, {.62f, 1.42f}, {.58f, 1.00f}, {.42f, .78f}, {0, .77f}}},
                 {5.05f, {{0, 2.72f}, {.44f, 2.66f}, {.62f, 2.12f}, {.64f, 1.50f}, {.60f, 1.00f}, {.42f, .78f}, {0, .77f}}},
                 {7.40f, {{0, 2.74f}, {.42f, 2.68f}, {.61f, 2.20f}, {.62f, 1.56f}, {.56f, 1.09f}, {.38f, .87f}, {0, .86f}}},
                 {8.70f, {{0, 2.44f}, {.34f, 2.38f}, {.48f, 2.08f}, {.49f, 1.62f}, {.43f, 1.24f}, {.29f, 1.04f}, {0, 1.03f}}},
                 {10.5f, {{0, 2.20f}, {.23f, 2.14f}, {.33f, 1.96f}, {.33f, 1.67f}, {.29f, 1.42f}, {.19f, 1.29f}, {0, 1.28f}}},
                 {13.2f, {{0, 2.06f}, {.15f, 2.02f}, {.21f, 1.90f}, {.21f, 1.71f}, {.18f, 1.55f}, {.12f, 1.47f}, {0, 1.46f}}},
                 {14.55f, {{0, 1.98f}, {.07f, 1.96f}, {.10f, 1.90f}, {.10f, 1.78f}, {.09f, 1.70f}, {.06f, 1.66f}, {0, 1.65f}}}}};
    Facets bay{{{1.10f, {{.42f, 1.50f}, {.53f, 1.48f}, {.57f, 1.40f}, {.57f, 1.16f}, {.53f, 1.06f}, {.42f, 1.02f}}},
                {1.75f, {{.48f, 1.64f}, {.80f, 1.60f}, {.93f, 1.45f}, {.94f, 1.03f}, {.82f, .89f}, {.44f, .87f}}},
                {4.70f, {{.52f, 1.66f}, {.84f, 1.62f}, {.97f, 1.47f}, {.98f, 1.03f}, {.86f, .88f}, {.46f, .85f}}},
                {5.65f, {{.55f, 1.55f}, {.64f, 1.52f}, {.68f, 1.42f}, {.68f, 1.12f}, {.64f, 1.02f}, {.46f, .95f}}}}};
    Facets doghouse{{{4.42f, {{0, 2.945f}, {.31f, 2.92f}, {.40f, 2.70f}, {.46f, 2.30f}}},
                     {5.05f, {{0, 3.12f}, {.30f, 3.08f}, {.44f, 2.86f}, {.50f, 2.36f}}},
                     {5.95f, {{0, 3.26f}, {.30f, 3.20f}, {.46f, 2.94f}, {.52f, 2.40f}}},
                     {7.10f, {{0, 3.12f}, {.28f, 3.06f}, {.44f, 2.84f}, {.52f, 2.40f}}},
                     {8.70f, {{0, 2.52f}, {.16f, 2.48f}, {.26f, 2.38f}, {.32f, 2.20f}}},
                     {9.60f, {{0, 2.28f}, {.08f, 2.26f}, {.14f, 2.21f}, {.20f, 2.12f}}}}};
    // Closed nacelle ring about its own axis, first corner repeated.
    static std::vector<Vec2> octagon(float w, float h, float dz = 0, float cut = .42f) {
        float c = 1 - cut;
        return {{0, h + dz}, {w * c, h + dz}, {w, h * c + dz}, {w, -h * c + dz}, {w * c, -h + dz}, {-w * c, -h + dz}, {-w, -h * c + dz}, {-w, h * c + dz}, {-w * c, h + dz}, {0, h + dz}};
    }
    Facets nacelle{{{5.28f, octagon(.255f, .285f)}, {5.45f, octagon(.295f, .33f)}, {5.95f, octagon(.33f, .37f)}, {7.0f, octagon(.34f, .38f)},
                    {7.55f, octagon(.33f, .35f)}, {7.85f, octagon(.30f, .31f)}}};
    Facets suppressor{{{7.62f, octagon(.27f, .29f, -.02f)}, {7.85f, octagon(.33f, .36f, -.04f)}, {8.55f, octagon(.34f, .37f, -.08f)}, {8.85f, octagon(.29f, .32f, -.10f)}}};
    Wing stub{{{{5.42f, .45f, 1.74f}, 1.22f, .17f, .05f, -.02f}, {{5.50f, 1.0f, 1.735f}, 1.14f, .165f, .05f, -.02f}, {{5.66f, 2.55f, 1.70f}, .90f, .15f, .05f, -.02f}}, .02f};
    Wing fin{{{{12.15f, 0, 1.92f}, 2.25f, .10f, 0, kHalfPi}, {{12.62f, 0, 2.25f}, 1.85f, .15f, 0, kHalfPi},
              {{13.52f, 0, 3.52f}, 1.22f, .15f, 0, kHalfPi}, {{13.86f, 0, 3.98f}, .92f, .13f, 0, kHalfPi}}, .0f};
    Wing stab{{{{13.62f, .08f, 1.80f}, 1.02f, .13f, 0, 0}, {{13.76f, 1.62f, 1.80f}, .84f, .12f, 0, 0}, {{13.84f, 1.70f, 1.80f}, .70f, .10f, 0, 0}}};
    static constexpr float mastX = 5.95f, rotorZ = 3.86f, rotorR = 7.31f;

    Vec3 tone{params.get_float("paint_r", .035f), params.get_float("paint_g", .0345f), params.get_float("paint_b", .0195f)};
    Mat paint = matte("aviation_olive_drab", tone, .165f, .74f, .02f);
    Mat faded = matte("sun_faded_drab", tone * 1.22f, .19f, .80f, 0);
    Mat fresh = matte("touch_up_drab", tone * .78f, .14f, .66f, .04f);
    Mat black = matte("flat_black_fittings", {.013f, .013f, .013f}, .022f, .55f, .05f);
    Mat ink = matte("low_visibility_stencil", {.012f, .012f, .011f}, .02f);
    Mat rotorSkin = matte("rotor_blade_black", {.014f, .014f, .0135f}, .025f, .72f, .01f);
    Mat rotorEdge = finish("blade_erosion_strip", {.070f, .070f, .070f}, .10f, .55f, .45f);
    Mat optic = finish("coated_germanium", {.050f, .020f, .012f}, .05f, .06f, .35f, 1);
    Mat optic2 = finish("day_sensor_window", {.012f, .016f, .034f}, .03f, .05f, 0, 1);
    Mat cloth = finish("armored_seat_fabric", {.045f, .046f, .030f}, .16f, .85f);
    Mat screen = finish("cockpit_display", {.010f, .012f, .016f}, .02f, .12f, 0, .9f);
    Mat missile = matte("missile_body", {.030f, .031f, .022f}, .10f, .5f, .08f);
    Mat band = matte("live_round_band", {.36f, .23f, .025f}, .42f);
    Mat gunmetal = finish("phosphated_gunmetal", {.040f, .040f, .042f}, .06f, .42f, .6f);
    Mat pane = canopyGlass();

    Mat canopyGlass() {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "_flat_canopy_pane";
        m.transmittance = Spectrum12::from_rgb_and_nir({.52f, .57f, .54f}, .42f);
        return asset.custom_materials.register_material(m);
    }

    void shell(Assembly a, const Facets& f, int strip, float x0, float x1, Mat mat, float jitter = 0, int nx = 0) {
        int n = nx ? nx : std::max(3, int((x1 - x0) * 9));
        a.skin(n, 4, mat, [&](float u, float v) { return f.at(lerpf(x0, x1, u), strip, v); }, jitter);
    }
    void joint(Assembly a, const Facets& f, float x, int s0, int s1, float width = .010f) {
        for (int i = s0; i < s1; i++) a.ribbon(6, width, gap, [&](float u) { return f.at(x, i, u); });
    }
    // Rectangular access door on one plate, with quarter-turn fasteners on its rim.
    void hatch(Assembly a, const Facets& f, int strip, float x0, float x1, float v0, float v1, bool latch = true) {
        Vec2 c[]{{x0, v0}, {x1, v0}, {x1, v1}, {x0, v1}, {x0, v0}};
        for (int i = 0; i < 4; i++)
            a.ribbon(10, .008f, gap, [&](float u) {
                Vec2 q = lerp2(c[i], c[i + 1], u);
                return f.at(q.x, strip, q.y);
            });
        if (!latch) return;
        int n = std::max(2, int((x1 - x0) / .16f));
        for (int i = 0; i <= n; i++)
            for (float v : {v0, v1}) {
                Skin k = f.at(lerpf(x0 + .025f, x1 - .025f, float(i) / n), strip, lerpf(v, .5f * (v0 + v1), .13f));
                a.rod(k.p - k.n * .004f, k.p + k.n * .004f, .010f, steel, 7);
            }
    }
    void cap(Assembly a, const Facets& f, float x, Mat mat, float dir, float shrink = 0) {
        Vec3 c{};
        int n = f.strips();
        for (int i = 0; i <= n; i++) c += f.corner(x, i) / float(n + 1);
        c.x = x;
        for (int i = 0; i < n; i++)
            a.skin(1, 1, mat, [&](float u, float v) { return Skin{lerp(f.point(x, i, u), c, lerpf(shrink, 1, v)), X * dir}; });
    }

    void fuselage() {
        auto both = group("Faceted fuselage", hull);
        std::vector<float> frames{.62f, 1.40f, 2.90f, 4.45f, 5.6f, 7.0f, 8.3f, 9.7f, 11.2f, 12.6f, 14.55f};
        for (float s : sides) {
            auto a = mirrored(both, s);
            for (size_t i = 0; i + 1 < frames.size(); i++) {
                for (int k = 0; k < body.strips(); k++) {
                    if (k == 0 && (i == 1 || i == 2)) continue; // Open cockpit tub
                    shell(a, body, k, frames[i], frames[i + 1], k < 2 ? faded : paint, tint("plate", int(i) * 8 + k, .07f));
                }
                if (i) joint(a, body, frames[i], 1, body.strips());
            }
            for (int k = 0; k < bay.strips(); k++) {
                shell(a, bay, k, 1.10f, 3.1f, k == 0 ? faded : paint, tint("bay", k, .06f));
                shell(a, bay, k, 3.1f, 5.65f, k == 0 ? faded : paint, tint("bay", k + 9, .06f));
            }
            for (float x : {1.72f, 3.1f, 4.72f}) joint(a, bay, x, 0, bay.strips());
            hatch(a, bay, 2, 1.85f, 2.42f, .12f, .88f);
            hatch(a, bay, 2, 2.50f, 3.02f, .12f, .88f);
            hatch(a, bay, 2, 3.2f, 3.92f, .12f, .88f);
            hatch(a, bay, 2, 4.0f, 4.62f, .12f, .88f);
            hatch(a, body, 3, 5.75f, 6.9f, .15f, .85f);
            hatch(a, body, 2, 5.75f, 6.3f, .15f, .80f);
            hatch(a, body, 2, 7.1f, 8.1f, .15f, .85f);
            hatch(a, body, 3, 7.15f, 7.85f, .15f, .85f);
            hatch(a, body, 2, 9.0f, 9.5f, .2f, .8f, false);
            hatch(a, body, 2, 11.5f, 11.9f, .2f, .8f, false);
            for (int i = 0; i < 3; i++) { // Kick-in steps and grab handles
                Skin k = body.at(4.75f + .22f * i, 2, .85f - .35f * i);
                a.box(k.p, {.16f, .03f, .08f}, cavity, .01f);
            }
            a.tube(16, .012f, black, [&](float u) { return Vec3{lerpf(2.0f, 2.45f, u), .60f + .06f * std::sin(kPi * u), 1.80f}; }, 7);
            a.tube(16, .012f, black, [&](float u) { return Vec3{lerpf(3.4f, 3.85f, u), .64f + .06f * std::sin(kPi * u), 1.90f}; }, 7);
            for (int k = 0; k < doghouse.strips(); k++) {
                shell(a, doghouse, k, 4.42f, 6.6f, k == 0 ? faded : paint, tint("dog", k, .06f));
                shell(a, doghouse, k, 6.6f, 9.6f, k == 0 ? faded : paint, tint("dog", k + 5, .06f));
            }
            joint(a, doghouse, 5.05f, 0, 3);
            joint(a, doghouse, 6.6f, 0, 3);
            joint(a, doghouse, 7.8f, 0, 3);
            hatch(a, doghouse, 2, 5.2f, 6.4f, .12f, .55f);
            for (int i = 0; i < 9; i++) { // Oil-cooler louvres
                Skin k = doghouse.at(6.85f + .085f * i, 1, .5f);
                a.box(k.p, {.045f, .07f, .16f}, cavity, .006f);
            }
            for (int i = 0; i < 2; i++) // Tail-boom formation lights and lap joints
                a.ribbon(8, .045f, liner, [&](float u) { return body.at(lerpf(9.75f, 10.15f, u) + 2.2f * i, 2, .32f); }, .002f);
            a.ribbon(60, .012f, gap, [&](float u) { return body.at(lerpf(8.4f, 13.f, u), 3, .5f); });
            bool star = s > 0;
            stencil(a, "US", .20f, ink, [&](Vec2 q) { return body.at(9.35f + (star ? -q.x : q.x), 2, .52f - q.y / .32f); });
            stencil(a, serial(5), .15f, ink, [&](Vec2 q) { return body.at(10.75f + (star ? -q.x : q.x), 2, .52f - q.y / .29f); });
            // Flare dispenser and radar-warning cups
            Skin d = body.at(11.0f, 3, .4f);
            a.box(d.p + d.n * .03f, {.44f, .12f, .20f}, fresh, .012f);
            for (int i = 0; i < 15; i++) a.box(d.p + d.n * .091f + Vec3{-.16f + .08f * (i % 5), 0, .055f * (i / 5 - 1)}, {.05f, .01f, .034f}, cavity, .002f);
            for (float x : {1.25f, 14.0f}) {
                Skin w = body.at(x, 2, .4f);
                a.as(fitting).rod(w.p - w.n * .03f, w.p + w.n * .06f, .055f, black, 18);
            }
        }
        cap(both, body, .62f, fresh, -1);
        cap(mirrored(both, -1), body, .62f, fresh, -1);
        both.canoe({14.4f, 0, 1.82f}, {14.95f, 0, 1.84f}, .09f, .13f, paint, 16, 14);
        for (float x : {10.2f, 12.0f}) antenna(both, {{x, 0, body.corner(x, 0).z}, Z}, .26f, .20f, black);
        antenna(both, {{8.2f, 0, body.corner(8.2f, 6).z}, -Z}, .22f, .22f, black);
        both.as(fitting).rod({9.9f, 0, 2.24f}, {9.9f, 0, 2.30f}, .10f, liner, 24); // Satellite navigation puck
        beacon(both, {{12.35f, 0, 2.09f}, Z}, red, .05f);
        // Jammer lantern behind the mast
        auto j = both.as(fitting).local(at({7.75f, 0, 2.86f}));
        j.rod({0, 0, 0}, {0, 0, .10f}, .13f, black, 20);
        for (int i = 0; i < 12; i++) {
            float t = i * kTwoPi / 12;
            j.box({.10f * std::cos(t), .10f * std::sin(t), .22f}, {.05f, .05f, .24f}, i % 2 ? optic : metal, .008f);
        }
        j.rod({0, 0, .34f}, {0, 0, .38f}, .13f, black, 20);
        // Upper and lower wire cutters
        for (float d : sides) both.box({4.9f + .06f * d, 0, d > 0 ? 3.20f : 3.12f}, {.05f, .02f, .32f}, black, .004f);
        both.patch(6, 3, black, [](float u, float v) { return Vec3{lerpf(1.0f, 1.45f, u), .012f * (2 * v - 1), lerpf(.90f, .62f, u)}; });
    }

    void cockpit() {
        auto g = group("Stepped tandem cockpit glazing", glazing);
        // Half-canopy corner points: sill, brow and roof of each station
        const Vec3 a0{1.44f, .375f, 1.875f}, a1{2.02f, .295f, 2.44f}, a2{2.86f, .325f, 2.50f}, a3{3.27f, .315f, 2.90f}, a4{4.44f, .335f, 2.94f};
        const Vec3 s0{1.50f, .40f, 1.885f}, s1{2.84f, .485f, 1.965f}, s2{4.44f, .50f, 2.10f};
        auto flip = [](Vec3 p) { return Vec3{p.x, -p.y, p.z}; };
        auto sheet = [&](Assembly a, Vec3 p, Vec3 q, Vec3 r, Vec3 t) {
            Vec3 n = normalize(cross(r - p, t - q)), mid = (p + q + r + t) / 4;
            if (dot(n, mid - Vec3{3.0f, 0, 1.9f}) < 0) n = -n;
            a.skin(2, 2, pane, [&](float u, float v) { return Skin{lerp(lerp(p, q, u), lerp(t, r, u), v), n}; });
        };
        auto bar = [&](Assembly a, Vec3 p, Vec3 q, float w, Mat mat) {
            Vec3 z = normalize(q - p), x = normalize(cross(Y, z));
            if (std::abs(z.y) > .9f) x = X;
            Vec3 y = cross(z, x);
            geom_ops::append_mesh(a.mesh, geom_ops::make_beveled_box({w * .5f, w * .42f, length(q - p) * .5f + w * .3f}, w * .16f, mat, hull),
                                  a.frame * Mat4::from_basis(x, y, z, (p + q) * .5f));
        };
        sheet(g, a0, flip(a0), flip(a1), a1);
        sheet(g, a1, flip(a1), flip(a2), a2);
        sheet(g, a2, flip(a2), flip(a3), a3);
        sheet(g, a3, flip(a3), flip(a4), a4);
        for (auto [p, w] : {std::pair{a0, .055f}, {a1, .06f}, {a2, .06f}, {a3, .06f}, {a4, .07f}}) bar(g, p, flip(p), w, paint);
        for (float s : sides) {
            auto a = mirrored(g, s);
            sheet(a, s0, s1, a2, a1);
            sheet(a, s1, s2, a4, a3);
            sheet(a, s1, a2, a3, a3);
            for (auto [p, q] : {std::pair{a0, a1}, {a1, a2}, {a2, a3}, {a3, a4}, {s0, s1}, {s1, s2}, {s1, a2}, {s1, a3}, {s2, a4}}) bar(a, p, q, .055f, paint);
            Vec3 p = lerp(s0, s1, .52f), q = lerp(a1, a2, .42f);
            bar(a, p, q, .04f, paint);
            p = lerp(s1, s2, .55f), q = lerp(a3, a4, .50f);
            bar(a, p, q, .04f, paint);
            a.tube(12, .011f, black, [&](float u) { return Vec3{lerpf(2.5f, 2.68f, u), .455f + .02f * std::sin(kPi * u), 2.08f}; }, 6);
            a.tube(12, .011f, black, [&](float u) { return Vec3{lerpf(4.1f, 4.28f, u), .475f + .02f * std::sin(kPi * u), 2.22f}; }, 6);
        }
        auto c = group("Cockpit interior", hull);
        c.box({2.95f, 0, 1.30f}, {3.1f, .86f, .05f}, cavity);
        for (float s : sides) c.box({2.95f, s * .43f, 1.62f}, {3.1f, .03f, .62f}, cavity);
        c.box({4.44f, 0, 2.2f}, {.05f, .74f, 1.35f}, cavity);
        c.box({3.0f, 0, 1.78f}, {.05f, .80f, .95f}, hose); // Blast barrier between crew stations
        for (auto [x, z] : {std::pair{2.42f, 1.58f}, {3.98f, 1.92f}}) {
            auto t = c.local(at({x, 0, z}) * Mat4::rotation_y(.16f));
            t.box({-.18f, 0, 0}, {.46f, .42f, .12f}, cloth, .04f);
            t.box({.08f, 0, .34f}, {.10f, .42f, .66f}, cloth, .04f);
            t.box({.15f, 0, .34f}, {.05f, .50f, .80f}, fresh, .02f);
            t.box({.08f, 0, .70f}, {.11f, .26f, .16f}, cloth, .04f);
            for (float s : sides) {
                t.box({-.02f, s * .25f, .26f}, {.36f, .03f, .48f}, fresh, .015f);
                t.tube(14, .018f, black, [&](float u) { return Vec3{.02f, s * lerpf(.10f, .06f, u), lerpf(.62f, .10f, u)}; }, 6);
            }
            auto d = c.local(at({x - .60f, 0, z + .31f}) * Mat4::rotation_y(-.25f));
            d.box({0, 0, 0}, {.10f, .56f, .32f}, hose, .02f);
            for (float s : sides) d.box({.053f, s * .16f, .02f}, {.006f, .20f, .20f}, screen, .004f);
            d.box({-.02f, 0, .17f}, {.20f, .54f, .05f}, hose, .02f);
        }
    }

    // Target acquisition drum below, pilot's night sensor above.
    void sensors() {
        auto a = group("Nose sensor turret", fitting);
        a.rod({.50f, 0, 1.26f}, {.70f, 0, 1.26f}, .28f, fresh, 32);
        a.box({.40f, 0, 1.26f}, {.34f, .20f, .30f}, black, .03f);
        for (float s : sides) {
            auto d = mirrored(a, s);
            // Barrel body with a flat window face looking forward
            for (int k = 0; k < 9; k++) {
                float t0 = -.72f + k * .505f, t1 = t0 + .505f;
                auto p = [&](float t, float y) { return Vec3{.36f - .27f * std::cos(t), y, 1.26f + .27f * std::sin(t)}; };
                d.skin(3, 1, k % 2 ? paint : fresh, [&](float u, float v) {
                    float mid = .5f * (t0 + t1);
                    return Skin{p(lerpf(t0, t1, v), lerpf(.10f, .46f, u)), Vec3{-std::cos(mid), 0, std::sin(mid)}};
                });
            }
            d.box({.38f, .465f, 1.26f}, {.44f, .02f, .44f}, fresh, .008f);
            d.box({.38f, .105f, 1.26f}, {.44f, .02f, .44f}, fresh, .008f);
            d.rod({.38f, .47f, 1.26f}, {.38f, .50f, 1.26f}, .10f, black, 20);
            d.box({.10f, .28f, 1.26f}, {.06f, .33f, .34f}, fresh, .015f);
            d.box({.066f, .28f, s > 0 ? 1.26f : 1.33f}, {.012f, .25f, s > 0 ? .25f : .13f}, s > 0 ? optic : optic2, .003f);
            if (s < 0) d.box({.066f, .28f, 1.18f}, {.012f, .20f, .10f}, optic, .003f);
        }
        a.rod({.50f, .05f, 1.55f}, {.50f, .05f, 1.68f}, .12f, fresh, 24);
        a.rod({.50f, -.10f, 1.80f}, {.50f, .20f, 1.80f}, .145f, paint, 32);
        a.box({.40f, .05f, 1.80f}, {.16f, .22f, .22f}, fresh, .03f);
        a.box({.317f, .05f, 1.80f}, {.012f, .16f, .15f}, optic, .003f);
    }

    void chainGun() {
        auto a = group("Chin gun turret", fitting);
        a.rod({2.55f, 0, .66f}, {2.55f, 0, .82f}, .26f, fresh, 32);
        for (float s : sides) a.box({2.50f, s * .16f, .60f}, {.52f, .035f, .20f}, paint, .015f);
        a.box({2.62f, 0, .575f}, {.72f, .17f, .20f}, gunmetal, .025f);
        a.box({3.02f, 0, .60f}, {.14f, .20f, .22f}, gunmetal, .03f);
        a.rod({2.30f, 0, .56f}, {1.70f, 0, .545f}, .055f, gunmetal, 20);
        a.rod({1.70f, 0, .545f}, {.93f, 0, .525f}, .031f, gunmetal, 18);
        a.rod({.93f, 0, .525f}, {.76f, 0, .521f}, .044f, gunmetal, 18);
        a.rod({.762f, 0, .521f}, {.755f, 0, .521f}, .018f, cavity, 12);
        a.tube(20, .055f, black, [](float u) { // Ammunition feed chute
            return Vec3{2.72f + .30f * std::sin(kPi * u), .10f + .26f * u, .60f + .28f * u};
        }, 10);
        for (float s : sides) a.rod({2.42f, s * .12f, .62f}, {2.05f, s * .05f, .56f}, .016f, chrome, 8);
    }

    void engines() {
        auto g = group("Turboshaft nacelles", power);
        for (float s : sides) {
            auto a = mirrored(g, s).local(at({0, .92f, 2.42f}));
            for (int k = 0; k < nacelle.strips(); k++) {
                shell(a, nacelle, k, 5.28f, 6.45f, k == 0 || k == 8 ? faded : paint, tint("nac", k, .06f));
                shell(a, nacelle, k, 6.45f, 7.85f, k == 0 || k == 8 ? faded : paint, tint("nac", k + 11, .06f));
                shell(a, suppressor, k, 7.62f, 8.85f, fresh, tint("sup", k, .06f));
            }
            for (float x : {5.62f, 6.45f, 7.3f}) joint(a, nacelle, x, 0, nacelle.strips());
            hatch(a, nacelle, 2, 5.7f, 6.38f, .08f, .92f);
            hatch(a, nacelle, 2, 6.52f, 7.22f, .08f, .92f);
            // Annular inlet round the nose gearbox
            cap(a, nacelle, 5.40f, cavity, -1);
            a.tube(60, .030f, fresh, [&](float u) {
                float t = std::min(u, .9999f) * nacelle.strips();
                return nacelle.point(5.28f, int(t), t - int(t));
            }, 10);
            a.canoe({4.72f, 0, -.02f}, {5.95f, 0, 0}, .17f, .18f, fresh, 24, 20);
            a.rod({5.1f, -.1f, -.02f}, {5.1f, -.42f, .02f}, .07f, fresh, 16);
            // Suppressor outlet: finned baffles over a dark plenum, turned outboard and aft
            cap(a, suppressor, 8.85f, cavity, 1, .0f);
            a.box({8.2f, .325f, -.06f}, {.80f, .05f, .40f}, cavity, .01f);
            for (int i = 0; i < 9; i++)
                a.local(at({7.86f + .085f * i, .355f, -.06f}) * Mat4::rotation_z(.55f)).box({0, 0, 0}, {.015f, .10f, .42f}, scorch(), .003f);
            for (int i = 0; i < 5; i++) a.box({8.87f, 0, -.32f + .11f * i}, {.06f, .44f, .015f}, scorch(), .003f);
            a.rod({6.7f, -.28f, -.32f}, {6.7f, -.40f, -.48f}, .06f, paint, 14);
        }
    }
    Mat scorch() { return titanium; }

    void rotorBlade(Assembly a, float r0, float r1, float chord, float thick, float droop, float twist, float sweep, Mat skin) const {
        auto surface = [=](float v, float tau) {
            float r = lerpf(r0, r1, v), root = smoothstep(0, .07f, v), out = smoothstep(.945f, 1.f, v);
            float w = chord * lerpf(.42f, 1, root) * (1 - .35f * out), c = tau * tau, t = lerpf(.24f, thick, root);
            float z = w * t * thickness(tau) + w * .03f * 4 * c * (1 - c), x = w * (c - .27f) + sweep * out * out * chord;
            float k = twist * (.75f - v);
            float s = (r - r0) / (rotorR - 1.f);
            return Vec3{x * std::cos(k) + z * std::sin(k), r, z * std::cos(k) - x * std::sin(k) - droop * s * s};
        };
        auto zone = [&](float v0, float v1, float t0, float t1, int cols, int rows, Mat mat, float lift) {
            a.skin(cols, rows, mat, [&](float u, float v) {
                float vv = lerpf(v0, v1, v), tt = lerpf(t0, t1, u);
                Skin s = probe([&](float t, float r) { return surface(r, t); }, clampf(tt, -.99f, .99f), clampf(vv, .003f, .997f), .004f, .002f);
                return Skin{surface(vv, tt) + s.n * lift, s.n};
            });
        };
        zone(0, .985f, -1, 1, 26, 60, skin, 0);
        zone(.985f, 1, -1, 1, 26, 6, band, 0);
        zone(.12f, .985f, -.26f, .26f, 10, 50, rotorEdge, .0012f);
        zone(.997f, 1, -1, 1, 26, 1, skin, 0);
    }

    void mainRotor() {
        auto a = group("Main rotor head and mast radar", power).local(at({mastX, 0, 0}));
        a.rod({0, 0, 3.05f}, {0, 0, 4.12f}, .105f, steel, 28);
        a.rod({0, 0, 3.18f}, {0, 0, 3.30f}, .30f, fresh, 36);
        a.rod({0, 0, 3.42f}, {0, 0, 3.47f}, .33f, gunmetal, 36); // Swashplate
        a.rod({0, 0, 3.49f}, {0, 0, 3.54f}, .30f, steel, 36);
        a.rod({0, 0, rotorZ - .13f}, {0, 0, rotorZ + .13f}, .26f, fresh, 32);
        for (float z : {-.14f, .12f}) a.rod({0, 0, rotorZ + z}, {0, 0, rotorZ + z + .025f}, .40f, gunmetal, 32);
        for (int i = 0; i < 3; i++) {
            float t = i * kTwoPi / 3 + .4f;
            a.rod({.27f * std::cos(t), .27f * std::sin(t), 3.05f}, {.30f * std::cos(t), .30f * std::sin(t), 3.44f}, .028f, chrome, 12);
        }
        Prototype proto;
        proto.name = "Main rotor blade, grip and lead-lag dampers";
        auto& m = proto.meshes.emplace_back();
        m.name = proto.name;
        Assembly b{m, power};
        rotorBlade(b, 1.12f, rotorR, .533f, .095f, .30f, -.157f, .55f, rotorSkin);
        b.box({0, .62f, .0f}, {.20f, .66f, .13f}, fresh, .03f);
        b.box({0, 1.10f, 0}, {.30f, .36f, .10f}, gunmetal, .03f);
        for (float s : sides) {
            b.rod({s * .10f, 1.16f, -.08f}, {s * .10f, 1.16f, .08f}, .035f, steel, 14);
            b.rod({s * .19f, .42f, .02f}, {s * .17f, 1.02f, .02f}, .042f, black, 16);
            b.rod({s * .19f, .36f, .02f}, {s * .19f, .48f, .02f}, .055f, steel, 16);
        }
        b.box({-.24f, .66f, -.03f}, {.30f, .07f, .05f}, steel, .012f); // Pitch horn and link
        b.rod({-.36f, .66f, -.03f}, {-.24f, .22f, -.34f}, .020f, chrome, 10);
        InstanceGroup blades;
        blades.prototype_index = asset.add_prototype(std::move(proto));
        float park = .56f + .10f * (Rng(seed.child("rotor")).uniform() - .5f);
        for (int i = 0; i < 4; i++) blades.add(a.frame * at({0, 0, rotorZ}) * Mat4::rotation_z(park + i * kHalfPi));
        asset.instances.push_back(std::move(blades));

        // Millimetre-wave radar dome on its de-rotated mast
        a.rod({0, 0, 4.10f}, {0, 0, 4.42f}, .17f, fresh, 28);
        a.rod({0, 0, 4.36f}, {0, 0, 4.44f}, .30f, paint, 36);
        a.patch(64, 28, paint, [](float u, float v) {
            float t = u * kTwoPi, p = (v - .5f) * kPi * .999f, r = .60f * std::pow(std::cos(p), .42f);
            return Vec3{r * std::cos(t), r * std::sin(t), 4.70f + .265f * spow(std::sin(p), .72f)};
        });
        a.tube(64, .008f, gap, [](float u) { return Vec3{.601f * std::cos(u * kTwoPi), .601f * std::sin(u * kTwoPi), 4.66f}; }, 5);
        a.box({.40f, 0, 4.42f}, {.46f, .24f, .15f}, fresh, .03f);
    }

    void tailAssembly() {
        auto g = group("Fin, stabilator and tail rotor", tail);
        float hinge = std::sqrt(.76f);
        for (float t : sides) {
            plate(g, fin, 0, 3, 0, t * hinge, t > 0 ? paint : faded, 22);
            plate(g, fin, 0, 3, t * hinge, t, paint, 8, .05f);
            score(g, fin, {1.f, t * hinge}, {2.9f, t * hinge}, .012f);
            for (float k : {1.3f, 1.75f}) score(g, fin, {k, t * .25f}, {k, t * hinge}, .009f);
            stencil(g, serial(3), .22f, ink, [&](Vec2 q) { return finSide(fin, 13.72f + t * q.x, 2.72f + q.y, t); });
        }
        tip(g, fin, fresh);
        beacon(g, {{14.28f, 0, 4.03f}, Z}, red, .05f);
        for (float s : sides) {
            auto a = mirrored(g, s);
            for (float t : sides) {
                plate(a, stab, 0, 2, 0, t * hinge, t > 0 ? faded : paint, 18);
                plate(a, stab, 0, 2, t * hinge, t, paint, 8, .04f);
                score(a, stab, {.08f, t * hinge}, {.98f, t * hinge}, .010f);
                for (float k : {.35f, .68f}) score(a, stab, {k, t * .2f}, {k, t * hinge}, .008f);
            }
            tip(a, stab, paint);
        }
        // Tail rotor rides on the port face; blade pairs cross at an unequal angle
        constexpr float ty = -.46f, tx = 14.02f, tz = 3.42f;
        g.rod({tx, -.05f, tz}, {tx, ty + .08f, tz}, .11f, fresh, 24);
        g.rod({tx, ty + .10f, tz}, {tx, ty - .10f, tz}, .055f, steel, 18);
        g.box({tx + .02f, -.02f, tz}, {.42f, .24f, .34f}, paint, .07f);
        float park = .35f + Rng(seed.child("tail rotor")).range(-.2f, .2f);
        for (int pair = 0; pair < 2; pair++)
            for (int half = 0; half < 2; half++) {
                float turn = park + pair * deg_to_rad(55) + half * kPi;
                // Local y runs along the blade, local z along the shaft
                Mat4 hub = Mat4::from_basis(Vec3{std::cos(turn), 0, -std::sin(turn)}, Vec3{std::sin(turn), 0, std::cos(turn)}, -Y,
                                            {tx, ty + (pair ? .055f : -.055f), tz});
                auto b = g.local(hub);
                rotorBlade(b, .24f, 1.385f, .255f, .11f, 0, -.12f, 0, rotorSkin);
                b.box({0, .17f, 0}, {.085f, .30f, .05f}, gunmetal, .015f);
                b.rod({-.09f, .22f, -.01f}, {-.05f, .08f, .10f}, .010f, chrome, 8);
            }
        // Tail wheel on a trailing fork
        auto w = g.as(gear);
        w.rod({12.95f, 0, 1.50f}, {13.02f, 0, .72f}, .055f, strut_(), 18);
        w.rod({13.02f, 0, .72f}, {13.05f, 0, .52f}, .036f, chrome, 16);
        w.rod({12.45f, 0, 1.48f}, {13.0f, 0, .82f}, .040f, strut_(), 14);
        for (float s : sides) w.rod({13.05f, s * .09f, .53f}, {13.22f, s * .10f, .205f}, .026f, strut_(), 12);
        w.box({13.05f, 0, .53f}, {.10f, .24f, .07f}, strut_(), .02f);
        w.rod({13.22f, -.12f, .205f}, {13.22f, .12f, .205f}, .022f, steel, 12);
    }
    Mat strut_() const { return fresh; }

    uint32_t missileProto() {
        Prototype proto;
        proto.name = "Laser-guided anti-armor missile";
        auto& m = proto.meshes.emplace_back();
        m.name = proto.name;
        Assembly a{m, fitting};
        constexpr float r = .089f;
        a.patch(20, 10, optic2, [](float u, float v) {
            float t = u * kTwoPi, p = v * kHalfPi * .999f;
            return Vec3{.075f - .085f * std::sin(p), .075f * std::cos(p) * std::sin(t), .075f * std::cos(p) * std::cos(t)};
        });
        a.rod({.07f, 0, 0}, {1.62f, 0, 0}, r, missile, 24);
        a.rod({.055f, 0, 0}, {.10f, 0, 0}, .082f, steel, 24);
        a.rod({.42f, 0, 0}, {.47f, 0, 0}, r + .0015f, band, 24);
        a.rod({1.60f, 0, 0}, {1.625f, 0, 0}, .055f, cavity, 18);
        for (int i = 0; i < 4; i++) {
            auto f = a.local(Mat4::rotation_x(kPi / 4 + i * kHalfPi));
            f.box({.56f, 0, .125f}, {.10f, .010f, .10f}, missile, .002f);
            f.box({1.42f, 0, .125f}, {.34f, .010f, .11f}, missile, .002f);
        }
        return asset.add_prototype(std::move(proto));
    }
    void stores() {
        auto g = group("Stub wings and weapon stations", airfoil);
        InstanceGroup rounds;
        rounds.prototype_index = missileProto();
        for (float s : sides) {
            auto a = mirrored(g, s);
            for (float t : sides) {
                plate(a, stub, 0, 2, 0, t * .85f, t > 0 ? faded : paint, 20);
                plate(a, stub, 0, 2, t * .85f, t, paint, 8, .05f);
                score(a, stub, {1, t * .85f}, {1.96f, t * .85f}, .010f);
                for (float k : {1.25f, 1.6f}) score(a, stub, {k, t * .2f}, {k, t * .85f}, .008f);
            }
            tip(a, stub, fresh);
            a.as(fitting).canoe({5.70f, 2.60f, 1.70f}, {6.02f, 2.60f, 1.70f}, .05f, .045f, s < 0 ? red : green);
            for (float y : {1.42f, 2.18f}) { // Ejector racks
                a.box({6.05f, y, 1.51f}, {.92f, .13f, .24f}, fresh, .03f);
                a.box({6.05f, y, 1.385f}, {.62f, .10f, .05f}, black, .01f);
                for (float x : {5.75f, 6.35f})
                    for (float e : sides) a.rod({x, y, 1.42f}, {x, y + e * .10f, 1.33f}, .016f, steel, 8);
            }
            // Nineteen-tube rocket pod inboard
            auto pod = a.as(fitting).local(at({5.35f, 1.42f, 1.13f}));
            pod.rod({0, 0, 0}, {1.55f, 0, 0}, .205f, fresh, 36);
            for (float x : {.02f, .52f, 1.02f, 1.50f}) pod.rod({x, 0, 0}, {x + .035f, 0, 0}, .211f, paint, 36);
            pod.skin(2, 36, black, [](float u, float v) { return Skin{{-.002f, .20f * u * std::sin(v * kTwoPi), .20f * u * std::cos(v * kTwoPi)}, -X}; });
            for (int i = 0; i < 19; i++) {
                float ring = i == 0 ? 0 : i < 7 ? .080f : .155f, t = i < 7 ? i * kTwoPi / 6 : (i - 7) * kTwoPi / 12;
                Vec3 p{-.002f, ring * std::sin(t), ring * std::cos(t)};
                pod.rod(p, p - X * .012f, .037f, metal, 14);
                pod.rod(p - X * .0125f, p - X * .0135f, .031f, i % 5 == 2 ? cavity : missile, 14);
            }
            pod.skin(2, 36, cavity, [](float u, float v) { return Skin{{1.552f, .19f * u * std::sin(v * kTwoPi), .19f * u * std::cos(v * kTwoPi)}, X}; });
            // Four-rail missile launcher outboard
            auto rack = a.as(fitting).local(at({5.42f, 2.18f, 1.12f}));
            rack.box({.80f, 0, .16f}, {1.30f, .12f, .10f}, fresh, .02f);
            rack.box({.80f, 0, 0}, {1.10f, .055f, .40f}, fresh, .012f);
            for (float e : sides)
                for (float z : {.105f, -.215f}) {
                    rack.box({.85f, e * .165f, z + .105f}, {1.48f, .065f, .035f}, gunmetal, .008f);
                    rack.box({.80f, e * .09f, z + .10f}, {.42f, .13f, .05f}, fresh, .01f);
                    rounds.add(rack.frame * at({-.02f, e * .165f, z - .015f}));
                }
        }
        asset.instances.push_back(std::move(rounds));
    }

    void undercarriage() {
        Tire main = tire(.33f, .22f, .145f), rear = tire(.205f, .13f, .09f);
        InstanceGroup mains, tails;
        mains.prototype_index = main.proto;
        tails.prototype_index = rear.proto;
        auto l = group("Trailing-arm main gear", gear);
        for (float s : sides) {
            auto a = mirrored(l, s);
            Vec3 hub{4.62f, 1.03f, main.axle}, knee{3.95f, .72f, .80f}, inner{4.60f, .80f, main.axle + .02f};
            a.rod({3.95f, .30f, .82f}, {3.95f, .84f, .80f}, .075f, fresh, 20);
            a.rod(knee, inner, .062f, fresh, 18);
            a.rod(inner, hub, .045f, steel, 16);
            a.rod(inner + Y * .02f, hub - Y * .04f, .12f, steel, 22);
            a.rod(lerp(knee, inner, .90f), {4.40f, .66f, 1.10f}, .036f, chrome, 16);
            a.rod({4.46f, .70f, .72f}, {4.38f, .64f, 1.24f}, .056f, fresh, 18);
            a.tube(18, .009f, hose, [&](float u) { return lerp(knee, inner, u) + Vec3{0, .05f, .07f + .03f * std::sin(9 * u)}; }, 6);
            a.box({4.62f, 1.03f, .72f}, {.34f, .19f, .012f}, fresh, .004f); // Mud guard
            a.rod({4.62f, .90f, .72f}, inner, .014f, steel, 8);
            mains.add(a.frame * at(hub));
        }
        tails.add(l.frame * at({13.22f, 0, rear.axle}));
        asset.instances.push_back(std::move(mains));
        asset.instances.push_back(std::move(tails));
    }

    // Touchdown circle and pad letter, worn by skid and tire traffic.
    void padMarkings() {
        auto road = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        road.name = asset.asset_name + "_marking_white";
        road.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.43f, .43f, .41f} * (1 - .25f * wear), .43f);
        road.bump_strength = .07f;
        Mat white = asset.custom_materials.register_material(road);
        Assembly k{films, marking, {}, &films};
        auto stroke = [&](int n, float width, auto path) {
            k.ribbon(n, width, white, [&](float u) { return Skin{path(u), Z}; }, .003f);
        };
        stroke(160, .30f, [](float u) { return Vec3{8.4f * std::cos(kTwoPi * u), 8.4f * std::sin(kTwoPi * u), 0}; });
        for (float s : sides) {
            stroke(8, .42f, [&](float u) { return Vec3{s * 1.7f, lerpf(-3.f, 3.f, u), 0}; });
            stroke(20, .20f, [&](float u) { return Vec3{s * 11.f, lerpf(-11.f, 11.f, u), 0}; });
            stroke(20, .20f, [&](float u) { return Vec3{lerpf(-11.f, 11.f, u), s * 11.f, .0004f}; });
        }
        stroke(4, .42f, [](float u) { return Vec3{lerpf(-1.49f, 1.49f, u), 0, 0}; });
    }

    void build() {
        middle = 7.0f;
        fuselage();
        cockpit();
        sensors();
        chainGun();
        engines();
        mainRotor();
        tailAssembly();
        stores();
        undercarriage();
        frameAirframe(1, 2.1f);
        if (params.get_float("apron", 1) > 0) {
            std::vector<Contact> stains{{{0, stand(6.4f, 0).y, .5f}, 1.4f, .5f}, {{0, stand(13.2f, 0).y, .4f}, .8f, .2f}};
            std::vector<Vec3> chocks, cones;
            for (float s : sides) {
                stains.push_back({stand(4.7f, s * 1.03f, .55f), 1.6f, .2f});
                stains.push_back({stand(8.8f, s * 1.2f, .45f), 1.2f, .4f});
                chocks.insert(chocks.end(), {stand(4.22f, s * 1.03f), stand(5.02f, s * 1.03f)});
            }
            pavement({{24, 24}, true, 5.2f, -99}, stains);
            padMarkings();
            groundEquipment(chocks, cones);
            fireBottle(stand(3.4f, 5.6f), .8f);
        } else
            asset.terrain_hint.enabled = false;
        weather(1.0f, 1.4f);
        asset.estimated_mass_kg = 7480;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "attack_helicopter";
    asset.category = "vehicle.defense";
    Gunship(asset, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("attack_helicopter", "vehicle.defense",
                    "Tandem-seat armored attack helicopter with stepped flat canopy, nose sensors, chin gun, loaded stub wings and mast radar",
                    generate)
