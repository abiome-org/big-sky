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
    // Carry the planform through a circular-arc blend into an upturned winglet.
    void winglet(float radius, float cant, float height, float tipChord, float sweep) {
        Section q = s.back();
        float start = q.cant, base = q.chord;
        constexpr int n = 9;
        float arc = radius * (cant - start), total = arc + height;
        for (int i = 1; i <= n + 3; i++) {
            float along = i <= n ? arc * i / n : arc + height * (i - n) / 3;
            float mid = i <= n ? start + (cant - start) * (i - .5f) / n : cant;
            float step = i <= n ? arc / n : height / 3;
            q.le += Vec3{step * lerpf(.55f * sweep, sweep, saturate(along / arc)), step * std::cos(mid),
                         step * std::sin(mid)};
            q.cant = i <= n ? start + (cant - start) * i / n : cant;
            q.chord = lerpf(base, tipChord, std::pow(along / total, .8f));
            q.thick = lerpf(s.back().thick, .085f, .3f);
            s.push_back(q);
        }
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
    PartId apron = asset.register_part("Portland cement apron", "ground.concrete");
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
    // Pigmented polyurethane topcoat. Gloss falls as the clear film chalks.
    Mat paint(const std::string& name, Vec3 rgb, float nir) {
        return finish(name, rgb, nir, .33f + .15f * wear, 0, .72f - .32f * wear);
    }
    Mat white = paint("gloss_white", {.665f, .672f, .668f}, .69f);
    Mat grey = paint("wing_grey", {.315f, .328f, .335f}, .37f);
    Mat metal = finish("polished_aluminium", {.72f, .73f, .74f}, .80f, .24f + .08f * wear, .93f);
    Mat titanium = finish("heat_tinted_titanium", {.30f, .265f, .235f}, .36f, .37f, .86f);
    Mat blade = finish("fan_blade", {.135f, .140f, .150f}, .19f, .30f, .62f, .2f);
    Mat liner = finish("acoustic_liner", {.20f, .205f, .21f}, .24f, .55f);
    Mat cavity = finish("unlit_cavity", {.010f, .010f, .011f}, .014f, .9f);
    Mat gap = finish("panel_gap", {.105f, .108f, .112f}, .13f, .7f);
    Mat hairline = finish("light_panel_line", {.33f, .335f, .34f}, .38f, .6f);
    Mat gasket = finish("window_seal", {.030f, .031f, .034f}, .04f, .5f);
    Mat glass = finish("coated_acrylic", {.012f, .015f, .019f}, .03f, .075f, 0, 1);
    Mat shade = finish("drawn_window_shade", {.36f, .36f, .345f}, .42f, .3f, 0, .7f);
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

    // A window cell tiles the cabin belt: painted skin, moulded reveal and recessed pane.
    void window(Assembly a, const Body& b, Vec2 c, Vec2 half, Vec2 cell, Mat skin, Mat pane, float round = .72f) {
        auto on = [&](Vec2 q, float depth) {
            Skin s = b.side(c.x + q.x, c.y + q.y);
            return Skin{s.p - s.n * depth, s.n};
        };
        a.skin(32, 2, skin, [&](float u, float v) {
            Vec2 hole = outline(u, round) * half * 1.08f;
            return on(hole + (square(u) * cell - hole) * v, 0);
        });
        a.as(glazing).skin(32, 2, gasket, [&](float u, float v) {
            return on(outline(u, round) * half * lerpf(1.1f, .96f, v), v < .3f ? -.0015f : .014f * v);
        });
        a.as(glazing).skin(32, 3, pane, [&](float u, float v) { return on(outline(u, round) * half * v, .012f); });
    }
    template <class F> void belt(Assembly a, const Body& b, float x0, float x1, float z, Vec2 half, Vec2 cell, Mat skin,
                                 const char* tag, F blank, float round = .72f) {
        int n = std::max(1, int(std::round((x1 - x0) / (2 * cell.x))));
        cell.x = (x1 - x0) / (2 * n);
        for (int i = 0; i < n; i++) {
            float x = x0 + cell.x * (2 * i + 1);
            if (blank(i))
                a.skin(4, 8, skin, [&](float u, float v) {
                    return b.side(x + cell.x * (2 * u - 1), z + cell.y * (2 * v - 1));
                });
            else
                window(a, b, {x, z}, half, cell, skin, Rng(seed.child(tag, i)).chance(.22f) ? shade : glass, round);
        }
    }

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

    // Smooth bump on the underside that carries packs, wheel wells and the wing carry-through.
    void fairing(Assembly a, std::array<float, 4> x, Vec2 wide, Vec2 deep, float z, Mat mat) {
        a.patch(70, 36, mat, [&](float u, float v) {
            float s = lerpf(x[0], x[3], u), e = smoothstep(x[0], x[1], s) * (1 - smoothstep(x[2], x[3], s));
            float p = (v - .5f) * kPi * 1.04f;
            return Vec3{s, lerpf(wide.x, wide.y, e) * spow(std::sin(p), .82f), z - lerpf(deep.x, deep.y, e) * spow(std::cos(p), .70f)};
        });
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
    void radome(Assembly a, const Body& b, float x) {
        for (float th : {.35f, 1.05f, 1.75f, 2.45f}) // Lightning diverter strips
            a.ribbon(24, .010f, hairline, [&](float u) { return b.skin(lerpf(.12f * x, .94f * x, u), th); });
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

    // Stations in outer-cowl radii; the lip highlight sits at x = 0.
    struct Turbofan {
        float radius;
        int blades;
        float cowl = 2.55f;   // Bypass nozzle exit station
        float core = 1;       // Core length factor
        Mat paint;
        bool mixed = false;   // Long-duct cowl hides the core nozzle
    };
    uint32_t fan(const Turbofan& e) {
        Prototype proto;
        proto.name = "Wide-chord fan and spinner";
        auto& m = proto.meshes.emplace_back();
        m.name = proto.name;
        Assembly a{m, power};
        float R = e.radius, rt = .772f * R, rh = .235f * R;
        for (int i = 0; i < e.blades; i++) {
            auto f = a.local(Mat4::rotation_x(kTwoPi * i / e.blades));
            f.patch(7, 14, blade, [&](float u, float v) {
                float r = lerpf(rh, rt, v), pitch = lerpf(.45f, 1.10f, std::pow(v, .8f));
                float chord = R * (.27f + .13f * std::sin(kPi * std::pow(saturate(v), .8f)));
                float c = u - .5f, bow = .10f * R * (1 - 4 * c * c) * (1 - .5f * v);
                float axial = c * chord * std::cos(pitch) + .09f * R * std::sin(3.f * v) * v;
                float swirl = (c * chord * std::sin(pitch) + bow * std::cos(pitch)) / r;
                return Vec3{axial, r * std::sin(swirl), r * std::cos(swirl)};
            });
        }
        Lathe cone{{{-.36f, .004f}, {-.33f, .05f}, {-.24f, .115f}, {-.10f, .19f}, {.02f, .236f}, {.2f, .245f}}, R};
        a.lathe(cone, 0, 5, 24, 40, cavity);
        // Painted spiral shows ground crew that the fan is turning.
        a.ribbon(60, .055f * R, white, [&](float u) { return cone.skin(.9f + 2.3f * u, 5.2f * u); }, .002f);
        return asset.add_prototype(std::move(proto));
    }
    void turbofan(Assembly base, const Turbofan& e, Vec3 p, uint32_t fanProto, InstanceGroup& spools, int index) {
        Assembly a = base.as(power).local(at(p));
        float R = e.radius, L = e.cowl;
        Lathe cowl{{{.62f, .776f}, {.40f, .765f}, {.20f, .745f}, {.075f, .765f}, {.012f, .797f}, {.012f, .845f},
                    {.075f, .893f}, {.20f, .938f}, {.42f, .978f}, {.80f, 1.f}, {.5f * L, .995f}, {.72f * L, .950f},
                    {.88f * L, .885f}, {L, .815f}}, R};
        a.lathe(cowl, 0, 2.5f, 10, 72, liner);
        a.lathe(cowl, 2.5f, 7.15f, 26, 72, metal);
        a.lathe(cowl, 7.15f, 10, 14, 72, e.paint, tint("cowl", index * 3, .05f));
        a.lathe(cowl, 10, 13, 18, 72, e.paint, tint("cowl", index * 3 + 1, .05f));
        for (float t : {8.f, 9.95f}) a.ribbon(72, .016f, gap, [&](float u) { return cowl.skin(t, u * kTwoPi); });
        for (float phi : {.13f, -.13f, kPi})
            a.ribbon(24, .014f, gap, [&](float u) { return cowl.skin(lerpf(8, 12.9f, u), phi); });
        for (float s : sides) // Vortex strakes and an oil-service door
            a.patch(8, 3, e.paint, [&](float u, float v) {
                Skin k = cowl.skin(lerpf(8.4f, 9.4f, u), s * .95f);
                return k.p + k.n * (R * .13f * v * std::sin(kPi * std::min(.96f, u + .04f)));
            });
        a.ribbon(40, .014f, gap, [&](float u) {
            Vec2 q = outline(u, .4f);
            return cowl.skin(9.3f + .25f * q.x, 1.75f + .16f * q.y);
        });
        Mat bore = e.mixed ? titanium : liner;
        Lathe duct{{{L, .812f}, {L - .06f, .795f}, {L - .25f, .80f}, {L - .55f, .82f}}, R};
        a.lathe(duct, 0, 3, 8, 64, bore);
        float c = e.core;
        Lathe core{{{L - .55f, .66f}, {L - .25f, .64f}, {L + .05f, .585f}, {L + .35f * c, .50f}, {L + .62f * c, .405f},
                    {L + .60f * c, .392f}, {L + .40f * c, .40f}, {L + .25f * c, .41f}}, R};
        Lathe plug{{{L + .2f * c, .30f}, {L + .45f * c, .285f}, {L + .75f * c, .205f}, {L + 1.f * c, .09f},
                    {L + 1.12f * c, .012f}}, R};
        a.skin(4, 48, cavity, [&](float u, float v) {
            float r = R * lerpf(.02f, .84f, u), t = v * kTwoPi;
            return Skin{{(L - .5f) * R, r * std::sin(t), r * std::cos(t)}, X};
        });
        if (e.mixed) {
            Lathe tailcone{{{L - .5f, .36f}, {L - .25f, .30f}, {L + .02f, .15f}, {L + .14f, .01f}}, R};
            a.lathe(tailcone, 0, 3, 14, 36, titanium);
        } else {
            a.lathe(core, 0, 4, 20, 56, titanium);
            a.lathe(core, 4, 7, 10, 56, cavity);
            a.lathe(plug, 0, 4, 18, 36, titanium);
            a.skin(3, 40, cavity, [&](float u, float v) {
                float r = R * lerpf(.28f, .41f, u), t = v * kTwoPi;
                return Skin{{(L + .28f * c) * R, r * std::sin(t), r * std::cos(t)}, X};
            });
        }
        // Outlet guide vanes stand behind the rotor; the bore closes on a dark plane.
        a.skin(2, 48, cavity, [&](float u, float v) {
            float r = R * lerpf(.02f, .78f, u), t = v * kTwoPi;
            return Skin{{.88f * R, r * std::sin(t), r * std::cos(t)}, -X};
        });
        for (int i = 0; i < 40; i++) {
            float t = kTwoPi * i / 40;
            Vec3 r{0, std::sin(t), std::cos(t)};
            a.rod(r * (.24f * R) + X * (.84f * R), r * (.79f * R) + X * (.84f * R), .012f * R, liner, 5);
        }
        float turn = Rng(seed.child("spool", index)).range(0, kTwoPi);
        spools.add(a.frame * at({.56f * R, 0, 0}) * Mat4::rotation_x(turn));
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

    // Straight-stroke registration on a 2 x 4 grid.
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
        case 'E': return {{{2, 0}, {0, 0}, {0, 4}, {2, 4}}, {{0, 2}, {1.6f, 2}}};
        case 'H': return {{{0, 0}, {0, 4}}, {{2, 0}, {2, 4}}, {{0, 2}, {2, 2}}};
        case 'K': return {{{0, 0}, {0, 4}}, {{2, 4}, {0, 1.8f}}, {{.6f, 2.4f}, {2, 0}}};
        case 'N': return {{{0, 0}, {0, 4}, {2, 0}, {2, 4}}};
        case 'V': return {{{0, 4}, {1, 0}, {2, 4}}};
        case 'X': return {{{0, 0}, {2, 4}}, {{0, 4}, {2, 0}}};
        default: return {{{0, 0}, {0, 4}, {2, 4}}};
        }
    }
    std::string registration() const {
        Rng rng(seed.child("registration").child(asset.asset_name));
        std::string s = "N";
        s += char('1' + rng.range_int(0, 8));
        for (int i = 0; i < 2; i++) s += char('0' + rng.range_int(0, 9));
        for (int i = 0; i < 2; i++) s += "AEHKNVX"[rng.range_int(0, 6)];
        return s;
    }
    // `forward` flips the reading direction so text runs left to right on both flanks.
    void lettering(Assembly a, const Body& b, const std::string& text, float x, float z, float height, bool forward, Mat mat) {
        float unit = height / 4, advance = 3 * unit, total = advance * text.size() - unit;
        for (size_t i = 0; i < text.size(); i++)
            for (auto& line : glyph(text[i]))
                for (size_t j = 1; j < line.size(); j++)
                    a.ribbon(8, height * .13f, mat, [&](float u) {
                        Vec2 q = lerp2(line[j - 1], line[j], u);
                        float dx = i * advance + q.x * unit - .5f * total;
                        return b.side(x + (forward ? -dx : dx), z + (q.y - 2) * unit);
                    }, .0022f);
    }
    static Vec2 lerp2(Vec2 a, Vec2 b, float t) { return a * (1 - t) + b * t; }

    // Jointed pavement carries rubber and fluid stains in measured vertex albedo.
    struct Contact {
        Vec3 p; // z holds stain strength
        float along, across;
    };
    void pavement(Vec2 half, float noseGear, std::vector<Contact> stains, float slab = 5.f) {
        for (int i = 0; i < 26; i++) { // Old fuel and hydraulic spots from earlier turnarounds
            Rng rng(seed.child("spill", i));
            float x = half.x * rng.range(-.9f, .9f), y = half.y * rng.range(-.9f, .9f);
            float size = half.x * rng.range(.008f, .035f), strength = rng.range(.12f, .42f);
            stains.push_back({{x, y, strength}, size * rng.range(.8f, 2.2f), size});
        }
        auto concrete = asset.custom_materials.get(mat_id(B::CastConcrete));
        concrete.name = asset.asset_name + "_broomed_pavement";
        concrete.micro_detail = MicroDetailType::StuccoTrowel;
        concrete.bump_scale = 42;
        concrete.bump_strength = .10f;
        concrete.roughness = .88f;
        Mat pcc = asset.custom_materials.register_material(concrete);
        auto& m = asset.meshes.emplace_back();
        m.name = "Jointed concrete stand";
        m.default_material = pcc;
        m.default_part = apron;
        float grid = std::max(half.x, half.y) / 92;
        int nx = int(2 * half.x / grid), ny = int(2 * half.y / grid);
        Vec3 offset = Rng(seed.child("apron")).unit_sphere() * 40;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec3 p{half.x * (2.f * i / nx - 1), half.y * (2.f * j / ny - 1), 0};
                Vec3 cell{std::floor(p.x / slab), std::floor(p.y / slab), 7};
                float tone = 1 + .19f * (value_noise(cell * 3.7f + offset) - .5f) + .10f * fbm(p * .4f + offset, 4) +
                             .06f * gradient_noise(p * Vec3{2.6f, .25f, 1} + offset);
                float dirt = 0;
                for (auto& c : stains) {
                    float n = 1 + .55f * fbm(p * 1.7f + offset, 3);
                    dirt += c.p.z * bell((p.x - c.p.x) / (c.across * n)) * bell((p.y - c.p.y) / (c.along * n));
                }
                dirt = saturate(dirt * (.45f + .75f * wear));
                Vec3 rgb = lerp(Vec3{.232f, .220f, .194f} * tone, {.040f, .038f, .036f}, .88f * dirt);
                m.positions.push_back(p);
                m.normals.push_back(Z);
                m.uvs.push_back({p.x, p.y});
                m.vertex_albedo.push_back({rgb, lerpf(.258f * tone, .055f, .88f * dirt)});
                SurfaceAttrs t;
                t.height_above_ground = 1;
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
            g.box({s * (half.x - .1f), 0, -.241f}, {.2f, 2 * half.y, .48f}, pcc, .01f);
            g.box({0, s * (half.y - .1f), -.241f}, {2 * half.x, .2f, .48f}, pcc, .01f);
        }
        auto flat = [&](Assembly f, Vec2 p, Vec2 q, float width, Mat mat, float lift) {
            f.ribbon(std::max(1, int(length(q - p))), width, mat, [&](float u) {
                Vec2 c = lerp2(p, q, u);
                return Skin{{c.x, c.y, 0}, Z};
            }, lift);
        };
        Mat sealant = finish("joint_sealant", {.052f, .050f, .047f}, .06f, .8f);
        for (int axis = 0; axis < 2; axis++) {
            float h = axis ? half.y : half.x, other = axis ? half.x : half.y;
            for (float c = -std::floor(h / slab) * slab; c < h; c += slab)
                axis ? flat(g, {-other, c}, {other, c}, .028f, sealant, .0012f)
                     : flat(g, {c, -other}, {c, other}, .028f, sealant, .0012f);
        }
        auto road = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        road.bump_strength = .07f;
        auto coat = [&](const char* name, Vec3 rgb, float nir) {
            road.name = asset.asset_name + name;
            road.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            return asset.custom_materials.register_material(road);
        };
        Mat line = coat("_marking_yellow", Vec3{.47f, .275f, .028f} * (1 - .22f * wear), .52f);
        Mat border = coat("_marking_black", {.034f, .034f, .035f}, .05f);
        Mat scarlet = coat("_marking_red", {.30f, .035f, .025f}, .42f);
        auto k = g.as(marking);
        flat(k, {0, -half.y + .05f}, {0, noseGear + 1.4f}, .42f, border, .0022f);
        flat(k, {0, -half.y + .05f}, {0, noseGear + 1.4f}, .16f, line, .0036f);
        flat(k, {-1.25f, noseGear + 1.32f}, {1.25f, noseGear + 1.32f}, .42f, border, .0024f);
        flat(k, {-1.17f, noseGear + 1.32f}, {1.17f, noseGear + 1.32f}, .16f, line, .0040f);
        float inset = .55f;
        for (float s : sides) {
            flat(k, {s * (half.x - inset), -half.y + inset}, {s * (half.x - inset), half.y - inset}, .12f, scarlet, .003f);
            flat(k, {-half.x + inset, s * (half.y - inset)}, {half.x - inset, s * (half.y - inset)}, .12f, scarlet, .003f);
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
    // Asset-frame position of an airframe station (x aft, y starboard).
    Vec3 stand(float x, float y, float z = 0) const { return {y, middle - x, z}; }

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
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct BusinessJet : Airframe {
    using Airframe::Airframe;
    Body body{{{0, -.38f, -.38f, 0}, {.08f, -.23f, -.52f, .15f}, {.25f, -.12f, -.63f, .28f}, {.6f, .03f, -.77f, .47f},
               {1.1f, .18f, -.90f, .67f}, {1.7f, .34f, -1.f, .84f}, {2.2f, .52f, -1.06f, .95f},
               {2.6f, .75f, -1.09f, 1.01f}, {3.05f, .98f, -1.12f, 1.07f}, {3.6f, 1.12f, -1.15f, 1.13f},
               {4.5f, 1.19f, -1.19f, 1.18f}, {5.6f, 1.2f, -1.2f, 1.2f}, {13.f, 1.2f, -1.2f, 1.2f},
               {15.2f, 1.19f, -1.03f, 1.12f}, {17.6f, 1.10f, -.56f, .86f}, {19.8f, .92f, .0f, .48f},
               {21.2f, .76f, .32f, .15f}},
              1.98f};
    Wing wing{{{{7.75f, 0, 1.02f}, 5.35f, .125f, .03f, .05f}, {{8.45f, 1.05f, 1.08f}, 4.55f, .125f, .03f, .05f},
               {{8.98f, 1.6f, 1.11f}, 3.92f, .12f, .025f, .05f}, {{10.75f, 4.6f, 1.27f}, 2.72f, .108f, .01f, .055f},
               {{13.6f, 9.33f, 1.54f}, 1.42f, .10f, -.01f, .06f}},
              .016f};
    Wing stab{{{{18.75f, 0, 6.42f}, 2.55f, .105f, 0, -.02f}, {{20.65f, 3.85f, 6.36f}, 1.12f, .09f, 0, -.02f},
               {{20.98f, 4.05f, 6.36f}, .72f, .085f, 0, -.02f}}};
    Wing fin{{{{13.3f, 0, 2.6f}, 7.2f, .05f, 0, kHalfPi}, {{15.55f, 0, 3.22f}, 5.05f, .085f, 0, kHalfPi},
              {{16.3f, 0, 3.75f}, 4.35f, .10f, 0, kHalfPi}, {{18.55f, 0, 6.36f}, 2.75f, .10f, 0, kHalfPi}}};
    Mat graphite = finish("livery_graphite_metallic", {params.get_float("livery_r", .060f), params.get_float("livery_g", .066f),
                                                       params.get_float("livery_b", .078f)}, .10f, .32f, .35f, .75f);
    Mat champagne = finish("livery_champagne_metallic", {.52f, .43f, .30f}, .55f, .26f, .88f, .6f);
    static constexpr float cabin = .27f, band = .38f, cabinStart = 5.62f, cabinEnd = 12.22f;

    // Accent line dips along the belly then climbs through the engine pylon to the fin.
    float line(float x) const {
        float z = lerpf(-.42f, -.74f, smoothstep(0, 7.5f, x));
        return lerpf(std::max(x < 4.3f ? 1.2f : 0.f, body.theta(x, z)), .001f, smoothstep(12.0f, 19.6f, x));
    }

    void fuselage() {
        auto skin = group("Fuselage skins", hull);
        std::vector<Pane> panes{{{{{2.20f, .06f}, {2.42f, .78f}, {3.04f, .57f}, {2.86f, .05f}}}},
                                {{{{2.50f, .82f}, {3.34f, 1.07f}, {3.62f, .73f}, {3.15f, .60f}}}},
                                {{{{3.45f, 1.08f}, {3.97f, 1.13f}, {3.88f, .90f}, {3.72f, .755f}}}}};
        auto zero = [](float) { return 0.f; };
        auto under = [](float) { return kPi; };
        auto top = [&](float x) { return body.theta(x, cabin + band); };
        auto low = [&](float x) { return body.theta(x, cabin - band); };
        auto level = [&](float width) { return [this, width](float x) { return line(x) + width; }; };
        for (float s : sides) {
            auto a = mirrored(skin, s);
            constexpr float deck = 1.2f, pitch = 1.75f;
            auto brow = [](float) { return deck; };
            flightDeck(a, body, 2.05f, 4.2f, deck, panes, white, .05f);
            sheets(a, body, 0, 2.05f, zero, brow, white, 16);
            sheets(a, body, 0, 4.2f, brow, [&](float x) { return std::max(deck, line(x)); }, white, 12);
            sheets(a, body, 4.2f, cabinStart, zero, level(0), white, 24, pitch);
            sheets(a, body, cabinStart, cabinEnd, zero, top, white, 14, pitch);
            belt(a, body, cabinStart, cabinEnd, cabin, {.335f, .235f}, {.55f, band}, white, s < 0 ? "port" : "starboard",
                 [](int) { return false; }, .97f);
            sheets(a, body, cabinStart, cabinEnd, low, level(0), white, 10, pitch);
            sheets(a, body, cabinEnd, 19.6f, zero, level(0), white, 18, pitch);
            sheets(a, body, 0, 19.6f, level(0), level(.075f), champagne, 3, pitch);
            sheets(a, body, 0, 19.6f, level(.075f), level(.115f), white, 1, pitch);
            sheets(a, body, 0, 19.6f, level(.115f), under, graphite, 18, pitch);
            sheets(a, body, 19.6f, body.length, zero, under, graphite, 28, pitch);
            if (s < 0) {
                door(a, body, {4.88f, .02f}, {.40f, .88f});
            } else {
                door(a, body, {12.7f, -.05f}, {.42f, .40f}, false);
            }
            lettering(a, body, registration(), 14.9f, .10f, .30f, s > 0, graphite);
            probes(a, body, 2.35f, -.30f);
            radome(a, body, 1.05f);
        }
        outlet(skin, body);
        fairing(skin, {6.7f, 8.8f, 12.4f, 14.9f}, {.55f, 1.30f}, {.40f, .72f}, 1.30f, graphite);
        antenna(skin, body.skin(6.3f, 0), .24f, .24f, white);
        antenna(skin, body.skin(9.9f, 0), .24f, .24f, white);
        antenna(skin, body.skin(5.6f, kPi), .22f, .22f, graphite);
        beacon(skin, {{10.4f, 0, .59f}, -Z}, red, .05f);
        for (float s : sides) skin.box({15.4f, s * .52f, 3.12f}, {.42f, .05f, .10f}, cavity, .01f);
    }

    void wings() {
        wing.winglet(.42f, 1.36f, 1.18f, .55f, .78f);
        float root = wing.at(.5f), inner = wing.at(1.35f), kink = wing.at(4.6f), end = wing.at(9.33f), last = wing.last();
        float hinge = std::sqrt(.735f), spoiler = std::sqrt(.60f);
        constexpr float lead = .27f, leadLow = -.22f;
        auto both = group("Wings", airfoil);
        for (float s : sides) {
            auto a = mirrored(both, s);
            plate(a, wing, root, inner, -1, 1, white, 42);
            plate(a, wing, inner, end, leadLow, lead, metal, 16);
            plate(a, wing, inner, end, lead, spoiler, white, 14);
            for (auto [p, q, tone] : {std::array{inner, kink, -.05f}, {kink, wing.at(6.6f), .03f}, {wing.at(6.6f), end, -.02f}}) {
                plate(a, wing, p, q, spoiler, hinge, white, 5, -tone);
                plate(a, wing, p, q, hinge, 1, white, 8, tone);
                flapOutline(a, wing, p, q, hinge, 1, .016f);
                flapOutline(a, wing, p, q, -hinge, 1, .016f);
            }
            plate(a, wing, inner, end, -1, leadLow, white, 24, -.03f);
            score(a, wing, {inner, lead}, {end, lead}, .012f);
            for (float y : {2.2f, 3.4f, 4.8f}) flapOutline(a, wing, wing.at(y), wing.at(y + 1.05f), spoiler, hinge - .02f, .013f);
            for (float y : {3.f, 5.2f, 7.2f}) score(a, wing, {wing.at(y), lead}, {wing.at(y), spoiler}, .008f);
            plate(a, wing, end, last, -1, 1, white, 36);
            for (float t : sides) { // Winglet carries the fin colours
                auto cut = [=](float offset) {
                    return [=](float k) { return t * std::sqrt(clampf(.92f - .22f * (k - end - 8) + offset, .02f, .985f)); };
                };
                plate(a, wing, end + 8, last - .02f, cut(0), t * .992f, graphite, 8, 0, .003f);
                plate(a, wing, end + 8, last - .02f, cut(-.10f), cut(0), champagne, 3, 0, .0034f);
            }
            tip(a, wing, white);
            for (float y : {2.9f, 5.4f, 7.3f}) {
                float k = wing.at(y);
                Vec3 p = wing.point(k, -.75f), q = wing.point(k, -1);
                a.canoe(p - Z * .03f, q + Vec3{.32f, 0, -.06f}, .055f, .10f, white, 18, 12);
            }
            wicks(a, wing, wing.at(6.8f), wing.at(8.6f), 4);
            Vec3 nav = wing.point(end + 1, 0);
            a.as(fitting).canoe(nav - X * .02f, nav + X * .20f, .05f, .04f, s < 0 ? red : green);
        }
    }

    void empennage() {
        auto g = group("Swept T-tail", tail);
        float hinge = std::sqrt(.69f);
        for (float s : sides) {
            auto a = mirrored(g, s);
            plate(a, stab, 0, 2, -.24f, .24f, metal, 12);
            for (float t : sides) {
                plate(a, stab, 0, 2, t * .24f, t * hinge, white, 12);
                plate(a, stab, 0, 2, t * hinge, t, white, 7, .04f);
                flapOutline(a, stab, .1f, 1.f, t * hinge, 1, .014f);
            }
            tip(a, stab, white);
            wicks(a, stab, .5f, .95f, 3);
        }
        for (float t : sides) {
            plate(g, fin, 0, 3, t * .20f, t * hinge, white, 20);
            plate(g, fin, 0, 3, t * hinge, t, white, 8, .03f);
            auto curve = [=](float offset) {
                return [=](float k) {
                    float h = saturate((k - 1) / 2);
                    return t * std::sqrt(clampf(.10f + .80f * h * h + offset, .045f, .985f));
                };
            };
            plate(g, fin, 1.02f, 2.98f, curve(.09f), t * .992f, graphite, 12, 0, .003f);
            plate(g, fin, 1.02f, 2.98f, curve(0), curve(.09f), champagne, 5, 0, .0035f);
            flapOutline(g, fin, 1.7f, 2.93f, t * hinge, 1, .014f);
        }
        plate(g, fin, 0, 3, -.20f, .20f, metal, 10);
        g.canoe({18.3f, 0, 6.40f}, {21.75f, 0, 6.42f}, .15f, .16f, white, 32, 20);
        beacon(g, {{19.3f, 0, 6.545f}, Z}, red, .04f);
    }

    void systems() {
        auto g = group("Aft-mounted turbofans", power);
        Turbofan engine{.70f, 20, 4.05f, 1, white, true};
        InstanceGroup spools;
        spools.prototype_index = fan(engine);
        Wing stub{{{{14.35f, .55f, 2.62f}, 2.35f, .11f, 0, .12f}, {{14.55f, 1.75f, 2.76f}, 2.05f, .11f, 0, .12f}}};
        for (float s : sides) {
            auto a = mirrored(g, s);
            turbofan(a, engine, {13.65f, 2.12f, 2.72f}, spools.prototype_index, spools, s > 0);
            plate(a, stub, 0, 1, -1, 1, white, 36);
            Vec3 c{13.65f, 2.12f, 2.72f};
            for (float w : {.034f, .012f}) // Accent ring behind the polished lip
                a.ribbon(72, w, w > .02f ? champagne : gap, [&](float u) {
                    float t = u * kTwoPi, r = .672f;
                    Vec3 n{-.25f, std::sin(t), std::cos(t)};
                    return Skin{c + Vec3{w > .02f ? .205f : .23f, r * std::sin(t), r * std::cos(t)}, normalize(n)};
                }, .004f);
        }
        asset.instances.push_back(std::move(spools));

        Tire main = tire(.41f, .25f, .20f), nose = tire(.27f, .155f, .135f);
        InstanceGroup mains, noses;
        mains.prototype_index = main.proto;
        noses.prototype_index = nose.proto;
        auto l = group("Tricycle landing gear", gear);
        for (float s : sides) {
            auto a = mirrored(l, s);
            leg(a, main, mains, {11.35f, 2.05f, 1.12f}, 11.6f, 2.12f, {0}, .215f, .066f, {11.3f, 1.15f, 1.02f});
            a.patch(8, 8, white, [&](float u, float v) {
                return Vec3{lerpf(11.22f, 11.88f, u), 2.50f + .05f * v + .02f * std::sin(kPi * u), lerpf(.56f, 1.12f, v)};
            });
            a.box({11.5f, 2.34f, .92f}, {.05f, .32f, .035f}, strut, .008f);
            a.patch(8, 6, graphite, [&](float u, float v) {
                return Vec3{lerpf(1.95f, 3.05f, u), .23f + .07f * v + .012f * std::sin(kPi * u), 1.0f - .30f * v};
            });
        }
        leg(l, nose, noses, {2.72f, 0, 1.15f}, 2.62f, 0, {0}, .14f, .044f, {2.0f, 0, 1.08f});
        l.box({2.5f, 0, .985f}, {1.15f, .40f, .05f}, cavity, .01f);
        for (float s : sides) {
            l.as(fitting).rod({2.56f, s * .075f, .80f}, {2.49f, s * .075f, .80f}, .042f, metal, 20);
            l.as(fitting).rod({2.492f, s * .075f, .80f}, {2.478f, s * .075f, .80f}, .037f, glass, 20);
        }
        asset.instances.push_back(std::move(mains));
        asset.instances.push_back(std::move(noses));
    }

    void build() {
        middle = 10.9f;
        fuselage();
        wings();
        empennage();
        systems();
        if (params.get_float("apron", 1) > 0) {
            Vec3 n = stand(2.62f, 0);
            std::vector<Contact> stains{{{0, n.y - 1.2f, .45f}, 2.f, .16f}};
            std::vector<Vec3> chocks, cones{stand(-.45f, 0), stand(20.8f, 1.2f)};
            for (float s : sides) {
                stains.push_back({stand(12.2f, s * 2.12f, .55f), 3.6f, .30f});
                stains.push_back({stand(16.6f, s * 2.12f, .40f), 1.1f, .30f});
                chocks.insert(chocks.end(), {stand(11.05f, s * 2.12f), stand(12.15f, s * 2.12f)});
                cones.push_back(stand(12.4f, s * 10.35f));
            }
            pavement({10.9f, 11.9f}, n.y, stains, 4.5f);
            groundEquipment(chocks, cones);
        } else
            asset.terrain_hint.enabled = false;
        weather(.55f, 1.1f);
        asset.terrain_hint.preferred_target_z = 2.5f;
        asset.terrain_hint.preferred_camera_dist = 1;
        asset.estimated_mass_kg = 16400;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "business_jet_aircraft";
    asset.category = "vehicle.aircraft";
    BusinessJet(asset, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("business_jet_aircraft", "vehicle.aircraft",
                    "Long-range corporate jet with panoramic flight deck, oval cabin windows, aft turbofans and swept T-tail",
                    generate)
