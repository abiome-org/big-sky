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
    // Pylon of airfoil plan section between nacelle crown and wing.
    template <class Lo, class Hi> void pylon(Assembly base, float y, float x0, float x1, float half, Lo lo, Hi hi, Mat mat) {
        Assembly a = base.as(power);
        auto wall = [&](float tau) { return Vec3{lerpf(x0, x1, tau * tau), y + 10 * half * .2f * thickness(tau), 0}; };
        a.patch(36, 6, mat, [&](float u, float v) {
            Vec3 p = wall(2 * u - 1);
            return p + Z * lerpf(lo(p.x), hi(p.x), v);
        });
        a.patch(24, 6, mat, [&](float u, float v) {
            Vec3 l = wall(-u), r = wall(u), p = lerp(l, r, v);
            return p + Z * (hi(p.x) + 1.1f * half * std::sqrt(std::max(0.f, v * (1 - v))));
        });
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

struct Freighter : Airframe {
    using Airframe::Airframe;
    Body body{{{0, -1.05f, -1.05f, 0}, {.15f, -.55f, -1.55f, .55f}, {.4f, -.18f, -1.92f, .98f}, {.9f, .28f, -2.30f, 1.48f},
               {1.6f, .80f, -2.60f, 1.96f}, {2.3f, 1.36f, -2.80f, 2.32f}, {3.f, 2.08f, -2.95f, 2.60f},
               {3.8f, 2.76f, -3.08f, 2.84f}, {4.9f, 3.17f, -3.23f, 3.08f}, {6.5f, 3.36f, -3.35f, 3.27f},
               {8.5f, 3.40f, -3.40f, 3.35f}, {32.f, 3.40f, -3.40f, 3.35f}, {36.f, 3.40f, -2.72f, 3.30f},
               {40.f, 3.36f, -1.32f, 3.02f}, {44.f, 3.18f, .25f, 2.36f}, {48.f, 2.80f, 1.45f, 1.30f},
               {51.f, 2.42f, 1.98f, .40f}},
              4.78f};
    Wing wing{{{{14.2f, 0, 8.12f}, 12.2f, .15f, .03f, -.055f}, {{15.75f, 3.1f, 7.98f}, 10.9f, .145f, .03f, -.055f},
               {{18.95f, 9.f, 7.65f}, 8.0f, .125f, .015f, -.055f}, {{23.05f, 16.5f, 7.24f}, 5.3f, .112f, 0, -.05f},
               {{27.35f, 24.35f, 6.87f}, 3.15f, .105f, -.01f, -.04f}},
              .02f};
    Wing stab{{{{45.1f, 0, 16.35f}, 6.1f, .11f, 0, -.05f}, {{49.35f, 9.4f, 15.88f}, 2.45f, .10f, 0, -.05f},
               {{49.95f, 9.8f, 15.86f}, 1.65f, .09f, 0, -.05f}}};
    Wing fin{{{{35.8f, 0, 7.1f}, 14.4f, .055f, 0, kHalfPi}, {{38.9f, 0, 8.45f}, 11.1f, .09f, 0, kHalfPi},
              {{40.2f, 0, 9.6f}, 10.0f, .115f, 0, kHalfPi}, {{44.6f, 0, 16.2f}, 6.4f, .115f, 0, kHalfPi}}};
    Body sponson{{{0, .05f, .05f, 0}, {.6f, .52f, -.50f, .55f}, {2.4f, 1.10f, -.92f, 1.18f}, {5.5f, 1.32f, -1.06f, 1.45f},
                  {11.f, 1.28f, -1.04f, 1.40f}, {14.5f, .86f, -.72f, .88f}, {17.f, .30f, -.24f, .30f}, {18.f, .06f, -.02f, .05f}},
                 2.35f};

    Mat matte(const char* name, Vec3 rgb, float nir) {
        return finish(name, rgb, nir, .56f + .12f * wear, 0, .10f);
    }
    Mat crown = matte("thermal_white_crown", {.56f, .565f, .56f}, .60f);
    Mat body_ = matte("matte_freight_grey", {params.get_float("livery_r", .165f), params.get_float("livery_g", .180f),
                                             params.get_float("livery_b", .193f)}, .205f);
    Mat upper = matte("matte_wing_grey", {.245f, .260f, .270f}, .29f);
    Mat ink = matte("stencil_black", {.030f, .031f, .034f}, .045f);
    Mat stripe = matte("livery_cheatline_blue", {.016f, .050f, .135f}, .11f);

    float line(float x) const {
        float z = lerpf(-1.12f, .62f, smoothstep(0, 5.5f, x)), base = body.theta(x, z);
        return lerpf(x < 6.f ? std::max(1.12f, base) : base, 1.25f, smoothstep(34, 49, x));
    }

    void fuselage() {
        auto skin = group("Fuselage skins", hull);
        std::vector<Pane> panes{{{{{2.42f, .05f}, {2.70f, .62f}, {3.52f, .42f}, {3.38f, .045f}}}},
                                {{{{2.80f, .65f}, {3.78f, .87f}, {4.12f, .58f}, {3.63f, .45f}}}},
                                {{{{3.93f, .89f}, {4.75f, .95f}, {4.58f, .73f}, {4.27f, .605f}}}}};
        auto zero = [](float) { return 0.f; };
        auto under = [](float) { return kPi; };
        auto level = [&](float width) { return [this, width](float x) { return line(x) + width; }; };
        for (float s : sides) {
            auto a = mirrored(skin, s);
            constexpr float deck = 1.03f, pitch = 3.1f;
            auto brow = [](float) { return deck; };
            flightDeck(a, body, 2.2f, 5.1f, deck, panes, crown);
            sheets(a, body, 0, 2.2f, zero, brow, crown, 16);
            sheets(a, body, 0, 5.1f, brow, level(0), crown, 10);
            sheets(a, body, 5.1f, body.length, zero, level(0), crown, 26, pitch);
            sheets(a, body, 0, body.length, level(0), level(.115f), stripe, 4, pitch);
            sheets(a, body, 0, body.length, level(.115f), under, body_, 30, pitch);
            for (float th : {.36f, .92f, 2.0f, 2.55f})
                a.ribbon(110, .012f, gap, [&](float u) { return body.skin(lerpf(6, 33, u), th); }, .0008f);

            // Clamshell petals and loading ramp: hinge line, sill, side seals and centre split
            auto seam = [&](float x0, float t0, float x1, float t1, float width) {
                a.ribbon(48, width, ink, [&](float u) { return body.skin(lerpf(x0, x1, u), lerpf(t0, t1, u)); }, .002f);
            };
            seam(33.0f, 2.28f, 33.0f, kPi, .085f);
            seam(33.0f, 2.28f, 38.6f, 2.16f, .060f);
            seam(38.6f, 2.16f, 38.6f, kPi, .085f);
            seam(38.6f, 2.16f, 46.6f, 2.05f, .060f);
            seam(46.6f, 2.05f, 46.6f, kPi, .060f);
            seam(38.6f, kPi - .006f, 46.6f, kPi - .012f, .030f);
            for (int i = 0; i < 7; i++) { // External ramp and door hinge fittings
                Skin h = body.skin(33.4f + 2.05f * i, i < 3 ? 2.25f : 2.12f);
                a.box(h.p + h.n * .03f, {.42f, .10f, .12f}, body_, .03f);
            }

            door(a, body, {31.0f, -.55f}, {.52f, 1.05f}, false); // Troop door
            a.ribbon(72, .06f, yellow, [&](float u) {
                Vec2 q = outline(u, .16f);
                return body.side(31.0f + .60f * q.x, -.55f + 1.13f * q.y);
            }, .0018f);
            if (s < 0) door(a, body, {7.7f, -.75f}, {.44f, .98f}, false);
            for (float x : {9.8f, 13.2f, 27.6f, 34.4f}) { // Observation ports
                auto port = [&](float lift, float r, Mat mat) {
                    a.as(glazing).skin(28, 2, mat, [&](float u, float v) {
                        Vec2 q = outline(u, 1) * (r * v);
                        Skin k = body.side(x + q.x, 1.18f + q.y);
                        return Skin{k.p + k.n * lift, k.n};
                    });
                };
                port(.004f, .235f, gasket);
                port(.008f, .175f, glass);
            }
            lettering(a, body, registration(), 38.4f, 1.72f, .75f, s > 0, ink);
            probes(a, body, 3.9f, -.55f);
            radome(a, body, 1.55f);

            auto p = mirrored(skin, s).local(at({15.6f, 2.95f, 0}));
            pod(p, sponson, body_, 72, 48);
            for (float x : {2.4f, 5.4f, 8.6f, 11.8f, 14.4f})
                p.ribbon(48, .014f, gap, [&](float u) { return sponson.skin(x, kPi * u); });
            for (float x : {7.0f, 10.2f}) // Main-gear doors
                p.ribbon(60, .022f, ink, [&](float u) {
                    Vec2 q = outline(u, .12f);
                    return sponson.skin(x + 1.45f * q.x, 2.15f + .55f * q.y);
                });
            p.ribbon(48, .02f, gap, [&](float u) { // Auxiliary power unit door
                Vec2 q = outline(u, .5f);
                return sponson.skin(3.5f + .55f * q.x, 1.25f + .25f * q.y);
            });
            for (int i = 0; i < 6; i++) p.rod({3.1f + .15f * i, 1.18f, 2.95f}, {3.1f + .15f * i, 1.24f, 2.62f}, .018f, cavity, 6);
        }
        outlet(skin, body);
        // Crown saddle carries the wing box over the cargo hold
        skin.patch(60, 28, crown, [&](float u, float v) {
            float x = lerpf(9.4f, 36.f, u), e = smoothstep(9.4f, 15.6f, x) * (1 - smoothstep(23.f, 36.f, x));
            float p = (v - .5f) * kPi, c = std::cos(p), sn = std::sin(p);
            return Vec3{x, lerpf(.8f, 2.72f, e) * spow(sn, lerpf(1.f, .85f, e)),
                        6.72f + lerpf(1.0f, 2.42f, e) * std::pow(std::max(c, 1e-5f), lerpf(1.1f, .55f, e))};
        });
        for (float x : {7.9f, 33.6f}) antenna(skin, body.skin(x, 0), .42f, .38f, crown);
        for (float x : {10.f, 14.f}) antenna(skin, body.skin(x, kPi), .32f, .34f, body_);
        skin.as(fitting).canoe({9.2f, 0, 8.12f}, {12.f, 0, 8.14f}, .48f, .30f, crown, 26, 20);
        beacon(skin, body.skin(34.8f, 0), red, .09f);
        beacon(skin, body.skin(17.5f, kPi), red, .09f);
        for (float x : {8.6f, 36.2f}) // Dorsal escape hatches in rescue markings
            skin.ribbon(60, .055f, yellow, [&](float u) {
                Vec2 q = outline(u, .25f);
                return body.skin(x + .55f * q.x, .30f + .12f * q.y);
            }, .002f);
    }

    void wings() {
        wing.winglet(.62f, 1.30f, 1.85f, .95f, .72f);
        float root = wing.at(.2f), inner = wing.at(2.6f), end = wing.at(24.35f), last = wing.last();
        float hinge = std::sqrt(.72f), spoiler = std::sqrt(.58f);
        constexpr float slat = .34f, slatLow = -.22f;
        auto both = group("High anhedral wing", airfoil);
        for (float s : sides) {
            auto a = mirrored(both, s);
            plate(a, wing, root, inner, -1, 1, upper, 48);
            for (auto [p, q, tone] : {std::array{inner, wing.at(6.9f), .03f}, {wing.at(8.3f), wing.at(13.5f), -.03f},
                                      {wing.at(14.9f), wing.at(19.2f), .02f}, {wing.at(19.2f), end, -.02f}}) {
                plate(a, wing, p, q, slatLow, slat, upper, 18, .5f + tone);
                score(a, wing, {p, slat}, {p, .02f}, .035f);
            }
            for (float y : {6.9f, 13.5f}) plate(a, wing, wing.at(y), wing.at(y + 1.4f), slatLow, slat, upper, 18);
            plate(a, wing, inner, end, slat, spoiler, upper, 14);
            for (auto [p, q, tone] : {std::array{inner, wing.at(7.4f), .08f}, {wing.at(7.4f), wing.at(17.2f), .05f},
                                      {wing.at(17.2f), end, -.06f}}) {
                plate(a, wing, p, q, spoiler, hinge, upper, 5, -tone);
                plate(a, wing, p, q, hinge, 1, upper, 9, tone);
                flapOutline(a, wing, p, q, hinge, 1, .045f);
                flapOutline(a, wing, p, q, -hinge, 1, .045f);
            }
            plate(a, wing, inner, end, -1, slatLow, body_, 24, -.05f);
            score(a, wing, {inner, slat}, {end, slat}, .045f);
            for (float y : {3.6f, 5.6f, 8.2f, 10.4f, 12.6f, 14.8f})
                flapOutline(a, wing, wing.at(y), wing.at(y + 1.95f), spoiler, hinge - .02f, .035f);
            for (float y : {5.f, 9.f, 12.f, 16.5f, 20.f}) score(a, wing, {wing.at(y), slat}, {wing.at(y), spoiler}, .018f);
            score(a, wing, {inner, .54f}, {end, .54f}, .018f);
            // Black walkway border over the inboard wing box
            for (float t : {.39f, .73f}) a.ribbon(40, .07f, ink, [&](float u) { return wing.surface(lerpf(inner, wing.at(11.f), u), t); }, .003f);
            a.ribbon(12, .07f, ink, [&](float u) { return wing.surface(wing.at(11.f), lerpf(.39f, .73f, u)); }, .003f);
            plate(a, wing, end, last, -1, 1, upper, 38);
            tip(a, wing, upper);
            for (float y : {4.6f, 8.4f, 12.0f, 15.6f}) {
                float k = wing.at(y), r = lerpf(.50f, .36f, (y - 4) / 12);
                Vec3 p = wing.point(k, -.68f), q = wing.point(k, -1);
                a.canoe(p - Z * (.35f * r), q + Vec3{1.25f, 0, -.6f * r}, r * .62f, r, body_, 26, 18);
            }
            wicks(a, wing, wing.at(18.f), wing.at(23.4f), 7);
            Vec3 nav = wing.point(end + 1, 0);
            a.as(fitting).canoe(nav - X * .04f, nav + X * .36f, .09f, .07f, s < 0 ? red : green);
        }
    }

    void empennage() {
        auto g = group("Towering T-tail", tail);
        float hinge = std::sqrt(.68f);
        for (float s : sides) {
            auto a = mirrored(g, s);
            for (float t : sides) {
                Mat m = t > 0 ? upper : body_;
                plate(a, stab, 0, 2, 0, t * hinge, m, 18);
                plate(a, stab, 0, 2, t * hinge, t, m, 8, .06f);
                score(a, stab, {0, t * .26f}, {1, t * .26f}, .03f);
                for (float k0 : {.08f, .55f}) flapOutline(a, stab, k0, k0 + .45f, t * hinge, 1, .035f);
            }
            tip(a, stab, upper);
            wicks(a, stab, .5f, .95f, 4);
        }
        for (float t : sides) {
            plate(g, fin, 0, 3, 0, t * hinge, body_, 24);
            plate(g, fin, 0, 3, t * hinge, t, body_, 9, .05f);
            score(g, fin, {1.2f, t * .24f}, {2.95f, t * .24f}, .03f);
            for (float k : {2.f, 2.5f}) score(g, fin, {k, t * .24f}, {k, t * hinge}, .016f);
            for (float k0 : {1.5f, 2.24f}) flapOutline(g, fin, k0, k0 + .70f, t * hinge, 1, .035f);
            auto raked = [=](float c) { return [=](float k) { return t * std::sqrt(clampf(c + .10f * (k - 2.6f), .03f, .98f)); }; };
            plate(g, fin, 2.42f, 2.80f, raked(.06f), raked(.985f), stripe, 14, 0, .006f);
            plate(g, fin, 2.80f, 2.86f, raked(.06f), raked(.985f), crown, 14, 0, .006f);
            plate(g, fin, 2.36f, 2.42f, raked(.06f), raked(.985f), crown, 14, 0, .006f);
        }
        g.canoe({44.0f, 0, 16.3f}, {52.0f, 0, 16.32f}, .52f, .56f, body_, 36, 24);
        beacon(g, {{46.5f, 0, 16.83f}, Z}, red, .08f);
    }

    void systems() {
        auto g = group("Underwing turbofans", power);
        Turbofan engine{1.22f, 24, 2.95f, 1.15f, upper};
        InstanceGroup spools;
        spools.prototype_index = fan(engine);
        struct Mount {
            float x, y, z;
        };
        int index = 0;
        for (Mount m : {Mount{14.45f, 7.6f, 5.72f}, {18.05f, 14.2f, 5.36f}}) {
            Section root = wing.section(wing.at(m.y));
            float lead = root.le.x, base = root.le.z, x0 = m.x + 1.5f, x1 = lead + .62f * root.chord;
            Curve hi{{x0, x0 + 1.7f, lead - .3f, lead + .8f, x1}, {m.z + 1.12f, m.z + 1.62f, base + .02f, base + .10f, base - .12f}, {}};
            Curve lo{{x0, m.x + 3.5f, m.x + 4.6f, lead + 2.6f, x1}, {m.z + .8f, m.z + .75f, m.z + .55f, base - .85f, base - .42f}, {}};
            hi.fit();
            lo.fit();
            for (float s : sides) {
                auto a = mirrored(g, s);
                turbofan(a, engine, {m.x, m.y, m.z}, spools.prototype_index, spools, index++);
                pylon(a, m.y, x0, x1, .24f, lo, hi, body_);
            }
        }
        asset.instances.push_back(std::move(spools));

        Tire main = tire(.62f, .50f, .28f), nose = tire(.51f, .38f, .23f);
        InstanceGroup mains, noses;
        mains.prototype_index = main.proto;
        noses.prototype_index = nose.proto;
        auto l = group("Multi-wheel sponson gear and nose gear", gear);
        for (float s : sides) {
            auto a = mirrored(l, s);
            for (float x : {22.6f, 25.8f}) {
                leg(a, main, mains, {x - .1f, 3.45f, 1.9f}, x, 3.5f, {-.70f, .70f}, .47f, .17f, {x - .9f, 2.7f, 1.7f});
                a.box({x, 3.42f, 1.315f}, {2.55f, 1.5f, .10f}, cavity, .02f);
                a.patch(10, 6, body_, [&](float u, float v) { // Doors hang outboard of the tires
                    return Vec3{x + 2.6f * (u - .5f), 4.28f + .13f * v + .03f * std::sin(kPi * u), 1.62f - .62f * v};
                });
            }
            a.patch(10, 6, body_, [&](float u, float v) {
                return Vec3{lerpf(5.1f, 7.6f, u), .62f + .12f * v + .03f * std::sin(kPi * u), 1.56f - .56f * v};
            });
        }
        leg(l, nose, noses, {6.75f, 0, 2.0f}, 6.4f, 0, {0}, .36f, .125f, {5.2f, 0, 1.75f});
        l.box({6.35f, 0, 1.45f}, {2.6f, 1.14f, .10f}, cavity, .01f);
        for (float s : sides) {
            l.as(fitting).rod({6.3f, s * .22f, 1.24f}, {6.16f, s * .22f, 1.24f}, .10f, metal, 24);
            l.as(fitting).rod({6.165f, s * .22f, 1.24f}, {6.14f, s * .22f, 1.24f}, .09f, glass, 24);
        }
        asset.instances.push_back(std::move(mains));
        asset.instances.push_back(std::move(noses));
    }

    void build() {
        middle = 26.f;
        fuselage();
        wings();
        empennage();
        systems();
        if (params.get_float("apron", 1) > 0) {
            Vec3 n = stand(6.4f, 0);
            std::vector<Contact> stains{{{0, n.y - 2.5f, .55f}, 5.f, .45f}};
            std::vector<Vec3> chocks, cones{stand(-1, 0), stand(47.5f, 2.6f), stand(47.5f, -2.6f)};
            for (float s : sides) {
                stains.push_back({stand(26.5f, s * 3.5f, .72f), 11.f, .7f});
                stains.push_back({stand(18.6f, s * 7.6f, .40f), 1.8f, .7f});
                stains.push_back({stand(22.2f, s * 14.2f, .40f), 1.8f, .7f});
                chocks.insert(chocks.end(), {stand(21.15f, s * 3.5f), stand(27.25f, s * 3.5f)});
                chocks.push_back(stand(6.4f + s * .62f, 0));
                cones.insert(cones.end(), {stand(12.9f, s * 7.6f), stand(16.5f, s * 14.2f), stand(29.5f, s * 25.4f)});
            }
            pavement({26.6f, 27.4f}, n.y, stains, 7.f);
            groundEquipment(chocks, cones);
        } else
            asset.terrain_hint.enabled = false;
        weather(1.4f, 3.4f);
        asset.terrain_hint.preferred_target_z = 6.2f;
        asset.terrain_hint.preferred_camera_dist = 1;
        asset.estimated_mass_kg = 142000;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "heavy_cargo_freighter_jet";
    asset.category = "vehicle.aircraft";
    Freighter(asset, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("heavy_cargo_freighter_jet", "vehicle.aircraft",
                    "High-wing four-engine strategic freighter with clamshell cargo ramp, T-tail and multi-wheel sponson gear",
                    generate)
