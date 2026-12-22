#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr std::array<float, 2> sides{-1.f, 1.f};

float bell(float x) {
    return std::exp(-x * x);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Mat4 mirrored(float side) {
    return Mat4::scale({1, side, 1});
}

// Vessel frame: +X toward the bow, +Y to port, design waterline at z = 0.
// Everything is welded into a mesh through this small set of fabrication tools.
struct Fab {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Fab in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Fab as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tone = 0) const {
        geom_ops::append_mesh(mesh, m, frame * xf, tone);
    }
    void box(Vec3 c, Vec3 size, Mat mat, float bevel = .008f, float tone = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(c), tone);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 10, float tip = -1) const {
        auto f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(b - a), n, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Rectangular hollow section between two points, `h` measured along `up`.
    void beam(Vec3 a, Vec3 b, float w, float h, Mat mat, Vec3 up = Z) const {
        Vec3 z = normalize(b - a), x = normalize(cross(up, z)), y = cross(z, x);
        add(geom_ops::make_beveled_box({w * .5f, h * .5f, length(b - a) * .5f}, std::min(w, h) * .12f, mat, part),
            Mat4::from_basis(x, y, z, (a + b) * .5f));
    }
    void pipe(const std::vector<Vec3>& pts, float r, Mat mat, int n = 8, int steps = 5) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; i++) ring.emplace_back(r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n));
        std::vector<SweepKnot> path;
        for (Vec3 p : pts) path.push_back({p, Vec2(1.f)});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        Vec3 d = normalize(pts[1] - pts[0]);
        o.up = std::abs(d.z) > .9f ? X : Z;
        add(geom_ops::sweep_profile(ring, path, o));
    }
    // Smooth parametric panel. Its winding is chosen so the face looks along `toward`;
    // a zero vector keeps the natural du x dv side.
    template <class F, class C = std::nullptr_t>
    void sheet(int cols, int rows, Mat mat, F point, Vec3 toward, C color = nullptr) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        m.positions.reserve(size_t(cols + 1) * (rows + 1));
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                float u = float(i) / cols, v = float(j) / rows;
                m.positions.push_back(point(u, v));
                m.uvs.emplace_back(u, v);
                if constexpr (!std::is_same_v<C, std::nullptr_t>)
                    m.vertex_albedo.push_back(color(m.positions.back()));
            }
        float facing = 0;
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < cols; i++) {
                uint32_t a = j * (cols + 1) + i, b = a + 1, d = a + cols + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                facing += dot(cross(m.positions[c] - m.positions[a], m.positions[d] - m.positions[b]), toward);
            }
        if (facing < 0)
            for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
        add(m);
    }
    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Mat mat, int cols = 1, int rows = 1) const {
        sheet(cols, rows, mat, [&](float u, float v) { return lerp(lerp(a, b, u), lerp(d, c, u), v); }, {});
    }
    // Revolve an (r, z) outline about local Z, bottom axis to top axis. Hard
    // corners split into separate strips so machined edges stay crisp.
    void lathe(const std::vector<Vec2>& rz, Mat mat, int n = 24, const Mat4& xf = {}) const {
        auto f = in(xf);
        size_t start = 0;
        for (size_t i = 1; i < rz.size(); i++) {
            bool last = i + 1 == rz.size();
            if (!last) {
                Vec2 p = rz[i] - rz[i - 1], q = rz[i + 1] - rz[i];
                if (dot(p, q) > .8f * length(p) * length(q)) continue;
            }
            int spans = int(i - start);
            f.sheet(n, spans, mat, [&](float u, float v) {
                Vec2 p = rz[start + size_t(std::lround(v * spans))];
                return Vec3{p.x * std::cos(kTwoPi * u), p.x * std::sin(kTwoPi * u), p.y};
            }, {});
            start = i;
        }
    }
    void ball(Vec3 c, Vec3 r, Mat mat, int n = 18) const {
        in(at(c)).sheet(n, n / 2, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * kPi * .9999f;
            return r * Vec3{std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b)};
        }, {});
    }
    void ring(const Mat4& xf, float R, float r, Mat mat, int n = 28, int m = 10, float from = 0, float to = 1) const {
        in(xf).sheet(n, m, mat, [&](float u, float v) {
            float a = kTwoPi * lerpf(from, to, u), b = kTwoPi * v, d = R + r * std::cos(b);
            return Vec3{d * std::cos(a), d * std::sin(a), r * std::sin(b)};
        }, {});
    }
    // Convex plate cut from a counterclockwise XY outline, centred on local z.
    void plate(const std::vector<Vec2>& outline, float thick, Mat mat, const Mat4& xf = {}) const {
        auto f = in(xf);
        Mesh caps;
        caps.default_part = part;
        caps.default_material = mat;
        uint32_t n = uint32_t(outline.size());
        for (float s : sides)
            for (Vec2 p : outline) caps.positions.push_back({p.x, p.y, s * thick * .5f});
        for (uint32_t i = 2; i < n; i++)
            caps.indices.insert(caps.indices.end(), {0, i, i - 1, n, n + i - 1, n + i});
        f.add(caps);
        for (uint32_t i = 0; i < n; i++) {
            Vec2 p = outline[i], q = outline[(i + 1) % n];
            float h = thick * .5f;
            f.quad({p.x, p.y, -h}, {q.x, q.y, -h}, {q.x, q.y, h}, {p.x, p.y, h}, mat);
        }
    }
    // Bulkhead a-b along the bottom (left to right seen from outside) and d-c on
    // top, with glazed openings given as {u0, u1, v0, v1} fractions of the panel.
    void wall(Vec3 a, Vec3 b, Vec3 c, Vec3 d, const std::vector<Vec4>& holes, Mat skin, Mat glass, Mat gasket,
              float frameWidth = .045f) const {
        auto p = [&](float u, float v) { return lerp(lerp(a, b, u), lerp(d, c, u), v); };
        Vec3 n = normalize(cross(b - a, d - a));
        std::vector<float> us{0, 1}, vs{0, 1};
        for (Vec4 h : holes) {
            us.insert(us.end(), {h.x, h.y});
            vs.insert(vs.end(), {h.z, h.w});
        }
        for (auto* cuts : {&us, &vs}) {
            std::sort(cuts->begin(), cuts->end());
            cuts->erase(std::unique(cuts->begin(), cuts->end(), [](float s, float t) { return t - s < 1e-4f; }),
                        cuts->end());
        }
        for (size_t j = 1; j < vs.size(); j++)
            for (size_t i = 1; i < us.size(); i++) {
                float u = .5f * (us[i] + us[i - 1]), v = .5f * (vs[j] + vs[j - 1]);
                bool open = std::any_of(holes.begin(), holes.end(), [&](Vec4 h) {
                    return u > h.x && u < h.y && v > h.z && v < h.w;
                });
                if (open) continue;
                Vec3 e = p(us[i - 1], vs[j - 1]), f = p(us[i], vs[j - 1]), g = p(us[i], vs[j]), h = p(us[i - 1], vs[j]);
                int cols = std::max(1, int(length(f - e) / .35f)), rows = std::max(1, int(length(h - e) / .35f));
                quad(e, f, g, h, skin, cols, rows);
            }
        for (Vec4 h : holes) {
            Vec3 e = p(h.x, h.z), f = p(h.y, h.z), g = p(h.y, h.w), k = p(h.x, h.w), in = n * -.028f;
            quad(e + in, f + in, g + in, k + in, glass);
            for (auto [s, t] : {std::pair{e, f}, {f, g}, {g, k}, {k, e}}) {
                Vec3 along = normalize(t - s) * (frameWidth * .42f);
                beam(s - along - n * .012f, t + along - n * .012f, .052f, frameWidth, gasket, cross(n, t - s));
            }
        }
    }
    // Tubular guard rail: posts at `pitch`, evenly spaced intermediate courses.
    void railing(const std::vector<Vec3>& path, float height, int courses, float pitch, float r, Mat mat) const {
        for (size_t i = 1; i < path.size(); i++) {
            Vec3 a = path[i - 1], b = path[i];
            int posts = std::max(1, int(std::lround(length(b - a) / pitch)));
            for (int k = i == 1 ? 0 : 1; k <= posts; k++) {
                Vec3 p = lerp(a, b, float(k) / posts);
                rod(p, p + Z * height, r * 1.12f, mat, 8);
            }
            for (int k = 1; k <= courses; k++) {
                Vec3 up = Z * (height * k / courses);
                rod(a + up, b + up, k == courses ? r * 1.2f : r * .8f, mat, 8);
            }
        }
    }
    void ladder(Vec3 foot, Vec3 head, Vec3 across, float width, Mat mat, float r = .02f) const {
        Vec3 w = normalize(across) * (width * .5f);
        for (float s : sides) rod(foot + w * s, head + w * s, r, mat, 8);
        int n = int(length(head - foot) / .29f);
        for (int i = 1; i <= n; i++) {
            Vec3 p = lerp(foot, head, float(i) / (n + 1));
            rod(p - w, p + w, r * .8f, mat, 6);
        }
    }
    // Closed ring of bulkheads between matching counterclockwise lower and upper outlines.
    void enclosure(const std::vector<Vec3>& lo, const std::vector<Vec3>& hi, const std::vector<std::vector<Vec4>>& holes,
                   Mat skin, Mat glass, Mat gasket, float frameWidth = .045f) const {
        for (size_t i = 0; i < lo.size(); i++) {
            size_t j = (i + 1) % lo.size();
            wall(lo[i], lo[j], hi[j], hi[i], i < holes.size() ? holes[i] : std::vector<Vec4>{}, skin, glass, gasket,
                 frameWidth);
        }
    }
    void bollard(Vec3 p, float r, float h, float gap, Mat mat) const {
        box(p + Z * .02f, {gap + 4 * r, 3.4f * r, .04f}, mat, .008f);
        for (float s : sides)
            lathe({{r, 0}, {r, .78f * h}, {1.3f * r, .84f * h}, {1.3f * r, .96f * h}, {.9f * r, h}, {0, h}}, mat, 16,
                  at(p + X * (s * gap * .5f)));
    }
    void lifeRing(const Mat4& xf, float R, Mat orange, Mat band) const {
        ring(xf, R, R * .19f, orange, 32, 10);
        for (int i = 0; i < 4; i++) ring(xf, R, R * .198f, band, 6, 10, .25f * i + .1f, .25f * i + .15f);
    }
    // Stencilled block lettering. `map` carries text metres onto a painted surface.
    template <class F> void letters(std::string_view text, float size, float stroke, Mat mat, F map, Vec3 toward) const {
        float pen = 0, unit = size / 6;
        int lift = 0;
        for (char ch : text) {
            std::string_view g = glyph(ch);
            Vec2 last;
            bool down = false;
            for (size_t i = 0; i + 1 < g.size();) {
                if (g[i] == ',') {
                    down = false;
                    i++;
                    continue;
                }
                Vec2 p{pen + (g[i] - '0') * unit, (g[i + 1] - '0') * unit};
                if (down) {
                    Vec2 d = p - last;
                    float len = length(d);
                    d = d / len;
                    Vec2 side{-d.y, d.x};
                    float raise = .0004f * float(lift++ % 5);
                    sheet(std::max(1, int(len / .08f)), 1, mat, [&](float u, float v) {
                        Vec2 q = last + d * (lerpf(-.5f * stroke, len + .5f * stroke, u)) + side * ((v - .5f) * stroke);
                        return map(q) + toward * raise;
                    }, toward);
                }
                last = p;
                down = true;
                i += 2;
            }
            pen += (ch == ' ' ? 3.f : ch == 'I' ? 1.8f : 5.7f) * unit;
        }
    }
    static std::string_view glyph(char c) {
        switch (c) {
        case '0': case 'O': return "1030414536160501" "10";
        case '1': return "202615";
        case '2': return "05163645440040";
        case '3': return "064623334241301001";
        case '4': return "36024220,3036";
        case '5': return "460604344341301001";
        case '6': return "4536160501103041423303";
        case '7': return "064610";
        case '8': return "13040516364544331302011030414233";
        case '9': return "0110304145361605041343";
        case 'A': return "002640,1232";
        case 'B': return "000636454433,03334241300" "0";
        case 'C': return "4536160501103041";
        case 'D': return "00062644422000";
        case 'E': return "46060040,0333";
        case 'F': return "460600,0333";
        case 'G': return "45361605011030414323";
        case 'H': return "0006,4046,0343";
        case 'I': return "0006";
        case 'K': return "0006,460340";
        case 'L': return "060040";
        case 'M': return "0006234640";
        case 'N': return "00064046";
        case 'P': return "00063645443303";
        case 'R': return "00063645443303,2340";
        case 'S': return "453616050413334241301001";
        case 'T': return "0646,2026";
        case 'U': return "060110304146";
        case 'V': return "062046";
        case 'W': return "0610233046";
        case 'Y': return "062346,2320";
        case '-': return "0333";
        default: return "";
        }
    }
};

// Point on one side of a hull between two height functions of x. The form supplies
// `aft(z)`, `stem(z)` and `half(x, z)`; stations bunch up toward the stem.
template <class Form, class Lo, class Hi>
Vec3 skin(const Form& f, float u, float v, Lo lo, Hi hi, float side, float inset = 0) {
    float t = 1 - std::pow(1 - u, 1.4f), x = lerpf(f.aft(0), f.stem(0), t), z = 0;
    for (int i = 0; i < 5; i++) {
        z = lerpf(lo(x), hi(x), v);
        x = lerpf(f.aft(z), f.stem(z), t);
    }
    return {x, side * std::max(0.f, f.half(x, z) - inset), z};
}
auto level(float z) {
    return [z](float) { return z; };
}

// Wire and rope. Endpoints are tripled so a cubic B-spline reaches its fittings.
struct Rigging {
    CurveSet set;
    Rigging(const char* name, Mat mat, PartId part) {
        set.name = name;
        set.type = CurveSet::CurveType::RoundBSpline;
        set.material = mat;
        set.part = part;
    }
    void run(std::vector<Vec3> pts, float r, float tone = 0) {
        pts.insert(pts.begin(), pts.front());
        pts.push_back(pts.back());
        set.add_strand(pts, std::vector<float>(pts.size(), r), tone);
    }
    void line(Vec3 a, Vec3 b, float r, float sag = 0) {
        std::vector<Vec3> pts;
        int n = sag > 0 ? 10 : 2;
        for (int i = 0; i <= n; i++) {
            float t = float(i) / n;
            pts.push_back(lerp(a, b, t) - Z * (4 * sag * t * (1 - t)));
        }
        run(pts, r);
    }
    // Flaked-down rope: a flat spiral that climbs into a second and third layer.
    void coil(Vec3 c, float inner, float outer, float r, int layers, Seed seed) {
        Rng rng(seed);
        std::vector<Vec3> pts;
        float a = rng.range(0, kTwoPi);
        for (int k = 0; k < layers; k++) {
            float turns = (outer - inner) / (2.1f * r);
            int n = int(turns * 14);
            for (int i = 0; i < n; i++) {
                float t = float(i) / n;
                float R = lerpf(inner, outer, k % 2 ? 1 - t : t);
                float jx = rng.range(-.25f, .25f) * r, jy = rng.range(-.25f, .25f) * r;
                pts.push_back(c + Vec3{R * std::cos(a) + jx, R * std::sin(a) + jy, r * (1 + 1.75f * k)});
                a += kTwoPi / 14;
            }
        }
        run(pts, r, rng.range(-.4f, .4f));
    }
};

struct Finish {
    Vec3 rgb;
    float nir = .3f, rough = .5f, metal = 0, coat = 0;
    D detail = D::None;
    float bump = 0, scale = 20;
    Vec3 grime{-1.f};
};

// Shared slipway state: materials, meshes under construction and the launch.
struct Yard {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.8f * env.weathering + .2f * env.age);
    std::deque<Mesh> hull = {};

    Fab block(const char* name, PartId part) {
        auto& m = hull.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, const Finish& f) {
        auto m = out.custom_materials.get(f.metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DefaultNeutral));
        m.name = name;
        m.mat_class = f.metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = f.detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(f.rgb, f.nir);
        m.weathering_tint = f.grime.x < 0 ? f.rgb * .66f + Vec3{.016f, .013f, .009f} : f.grime;
        m.roughness = f.rough;
        m.roughness_variation = .06f;
        m.moisture_darkening = .14f;
        m.metallic = f.metal;
        m.anisotropy = 0;
        m.coat_weight = f.coat;
        m.coat_roughness = f.rough < .1f ? .015f : .09f + .1f * wear;
        // Chalked paint and anti-reflection glazing both return little of the bright horizon.
        if (f.coat <= 0 || f.rough < .1f) m.ior = 1.3f;
        m.bump_strength = f.bump;
        m.bump_scale = f.scale;
        return out.custom_materials.register_material(m);
    }
    Mat glazing(const char* name, Vec3 tint, float nir) {
        auto m = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint, nir);
        return out.custom_materials.register_material(m);
    }
    // Weather is baked before the sea is added: the sheet would otherwise shade the
    // whole underbody and wet flank as if the hull stood on a solid floor.
    void launch(double mass, float cameraDist, float targetZ) {
        for (auto& m : hull)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        geom_ops::populate_surface_attrs(out);
        // Every finish here is evaluated in world space. Panel UVs would only be mistaken
        // for road coordinates by the paving detail on nonskid decks.
        auto strip = [](std::vector<Mesh>& meshes) {
            for (auto& m : meshes) {
                m.uvs = {};
                m.tangents = {};
            }
        };
        strip(out.meshes);
        for (auto& p : out.prototypes) strip(p.meshes);
        // Frame the vessel and not the kilometres of open water around it.
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.bounds.min.z = std::max(out.bounds.min.z, -.3f);
        out.estimated_mass_kg = mass;
        auto& hint = out.terrain_hint;
        hint.enabled = false;
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = 0;
        hint.ground_material = hint.accent_material = mat_id(B::ShallowWater);
        hint.preferred_camera_dist = cameraDist;
        hint.preferred_target_z = targetZ;
    }
    struct Sea {
        Vec3 albedo, clarity;       // Volume reflectance and transmittance per metre
        float halfLength, halfBeam; // Finely tessellated zone around the hull
        float cell;                 // Grid pitch inside that zone
        float chop;                 // Significant wave height, metres
        float heading;              // Wave travel direction, radians
    };
    struct Train {
        Vec2 k;
        float length, height, phase;
    };
    std::vector<Train> trains = {};
    // Free surface height that a grid of the given pitch can still carry.
    float swell(Vec3 p, float cell) const {
        float gust = .75f + .8f * gradient_noise(p * .043f), warp = 2.6f * gradient_noise(p * .061f + Vec3{3, 7, 1}), z = 0;
        for (const auto& t : trains) {
            float carry = 1 - smoothstep(.16f, .42f, cell / t.length);
            if (carry <= 0) continue;
            float a = t.k.x * p.x + t.k.y * p.y + t.phase + warp * (1 + 2 / t.length);
            // Sharpened crests and flat troughs.
            z += carry * gust * t.height * (std::exp(std::sin(a) - 1) * 1.6f - .74f);
        }
        return z;
    }
    // Tensor grid with fine cells beside the hull and geometric growth to the horizon. `rise`
    // adds the vessel's own waves and `churn` the milky, aerated water it leaves behind.
    template <class Rise, class Churn> void sea(const Sea& s, Rise rise, Churn churn) {
        PartId part = out.register_part("Open water", "water.surface");
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = out.asset_name + "_water";
        m.reflectance = Spectrum12::from_rgb_and_nir(s.albedo, .004f);
        m.transmittance = Spectrum12::from_rgb_and_nir(s.clarity, .02f);
        m.bump_scale = 2.6f;
        m.bump_strength = .085f + .05f * saturate(s.chop * 3);
        Mat mat = out.custom_materials.register_material(m);
        auto axis = [&](float fine) {
            std::vector<float> v{0};
            float step = s.cell;
            while (v.back() < 5200) {
                v.push_back(v.back() + step);
                if (v.back() > fine) step *= 1.12f;
            }
            std::vector<float> all;
            for (size_t i = v.size(); i-- > 1;) all.push_back(-v[i]);
            all.insert(all.end(), v.begin(), v.end());
            return all;
        };
        auto xs = axis(s.halfLength), ys = axis(s.halfBeam);
        Rng rng(seed.child("sea"));
        float longest = 52 * s.cell;
        for (int i = 0; i < 11; i++) {
            float span = longest * std::pow(.73f, float(i)) * rng.range(.9f, 1.1f);
            float dir = s.heading + rng.normal(0, .48f);
            float height = s.chop * .3f * std::pow(span / longest, .6f);
            float phase = rng.range(0, kTwoPi);
            trains.push_back({Vec2{std::cos(dir), std::sin(dir)} * (kTwoPi / span), span, height, phase});
        }
        // Summer plankton greens the water column; winter water runs clearer and bluer.
        float bloom = 1 - 2 * std::abs(saturate(env.season) - .5f);
        Vec3 body = s.albedo * lerp(Vec3{.8f, .74f, 1.06f}, Vec3{1.f, 1.03f, .99f}, bloom);
        const Vec2 wind{std::cos(s.heading), std::sin(s.heading)};
        auto& w = out.meshes.emplace_back();
        w.name = "Water surface";
        w.default_material = mat;
        w.default_part = part;
        const size_t nx = xs.size(), ny = ys.size();
        w.positions.reserve(nx * ny);
        for (size_t j = 0; j < ny; j++)
            for (size_t i = 0; i < nx; i++) {
                Vec3 p{xs[i], ys[j], 0};
                float dx = xs[std::min(i + 1, nx - 1)] - xs[i ? i - 1 : 0];
                float dy = ys[std::min(j + 1, ny - 1)] - ys[j ? j - 1 : 0];
                float cell = .5f * std::max(dx, dy);
                p.z = swell(p, cell) + rise(p.x, p.y);
                w.positions.push_back(p);
                // Wind-drawn slicks, drifting turbidity and brighter upwelling through the crests.
                Vec3 q{p.x * wind.x + p.y * wind.y, p.y * wind.x - p.x * wind.y, 0};
                float fine = 1 - smoothstep(1.2f * s.cell, 5 * s.cell, cell);
                float tone = 1 + .38f * fbm(Vec3{q.x * .021f, q.y * .075f, 4}, 4) + .3f * gradient_noise(Vec3{q.x * .9f, q.y * .45f, 2}) * fine +
                             .45f * clampf(p.z / std::max(.02f, s.chop), -.7f, .9f);
                float air = saturate(churn(p.x, p.y) * (.8f + .7f * gradient_noise(p * .8f)));
                Vec3 c = lerp(body * std::max(.3f, tone), Vec3{.12f, .20f, .20f}, .75f * air);
                w.vertex_albedo.emplace_back(c, lerpf(.004f, .045f, air));
            }
        w.indices.reserve(6 * (nx - 1) * (ny - 1));
        for (uint32_t j = 0; j + 1 < ny; j++)
            for (uint32_t i = 0; i + 1 < nx; i++) {
                uint32_t a = j * uint32_t(nx) + i, b = a + 1, d = a + uint32_t(nx), c = d + 1;
                w.indices.insert(w.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(w);
        geom_ops::ensure_attrs(w);
    }
    // Broken water. `strength` is the local aeration, torn into rafts and lacework by
    // cellular noise; grid triangles are clipped on the zero contour of the result.
    template <class Rise, class Strength> void foam(Vec2 lo, Vec2 hi, float cell, float waterCell, float grain, Rise rise, Strength strength) {
        auto& m = out.meshes.emplace_back();
        m.name = "Foam";
        m.default_material = finish("sea_foam", {.rgb = {.50f, .53f, .53f}, .nir = .40f, .rough = .92f, .detail = D::StuccoTrowel, .bump = .3f, .scale = 14});
        m.default_part = out.register_part("Wake foam", "water.foam");
        Vec3 shift = Rng(seed.child("foam")).unit_sphere() * 31;
        const int nx = int((hi.x - lo.x) / cell), ny = int((hi.y - lo.y) / cell), row = nx + 1;
        auto xy = [&](int k) { return Vec2{lo.x + cell * (k % row), lo.y + cell * (k / row)}; };
        std::vector<float> field(size_t(row) * (ny + 1));
        for (size_t k = 0; k < field.size(); k++) {
            Vec2 q = xy(int(k));
            float f = strength(q.x, q.y);
            if (f < .02f) {
                field[k] = -1;
                continue;
            }
            Vec3 p = Vec3{q.x, q.y, 0} * (1 / grain) + shift;
            float lump = fbm(p * Vec3{.3f, .55f, 1}, 4);
            Vec2 bubbles = worley_noise(p * Vec3{.8f, 1.2f, 1} + Vec3(.8f * lump));
            float net = 1 - smoothstep(.04f, .42f, bubbles.y - bubbles.x);
            field[k] = f - .8f + saturate(2.4f * f) * (.62f * net + .55f * lump + .3f * gradient_noise(p * 2.7f));
        }
        std::vector<uint32_t> index(field.size(), ~0u);
        std::vector<std::array<uint32_t, 3>> cuts(field.size(), {~0u, ~0u, ~0u});
        // Rafts thin out toward their rims, where the water shows through the bubbles.
        auto vertex = [&](Vec2 q, float depth) {
            float t = smoothstep(0, .5f, depth);
            m.vertex_albedo.emplace_back(lerp(Vec3{.15f, .23f, .235f}, Vec3{.56f, .59f, .58f}, t), lerpf(.06f, .42f, t));
            Vec3 p{q.x, q.y, 0};
            p.z = swell(p, waterCell) + rise(q.x, q.y) + .028f;
            m.positions.push_back(p);
            return uint32_t(m.positions.size() - 1);
        };
        // Neighbouring triangles share the vertices cut on their common edge.
        auto cut = [&](int a, int b) {
            if (a > b) std::swap(a, b);
            auto& id = cuts[a][b - a == 1 ? 0 : b - a == row ? 1 : 2];
            if (id == ~0u) {
                Vec2 p = xy(a), q = xy(b);
                id = vertex(p + (q - p) * (field[a] / (field[a] - field[b])), 0);
            }
            return id;
        };
        auto clip = [&](std::array<int, 3> tri) {
            uint32_t ring[4];
            int n = 0;
            for (int i = 0; i < 3; i++) {
                int a = tri[i], b = tri[(i + 1) % 3];
                if (field[a] > 0) {
                    if (index[a] == ~0u) index[a] = vertex(xy(a), field[a]);
                    ring[n++] = index[a];
                }
                if ((field[a] > 0) != (field[b] > 0)) ring[n++] = cut(a, b);
            }
            for (int i = 2; i < n; i++) m.indices.insert(m.indices.end(), {ring[0], ring[i - 1], ring[i]});
        };
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                int a = j * row + i, b = a + 1, d = a + row, c = d + 1;
                clip({a, b, c});
                clip({a, c, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
    }
};

// Guided-missile frigate, 110 m overall: flared forebody, knuckle and ten-degree tumblehome
// that carries on unbroken into the superstructure sides.
struct Frigate : Yard {
    static constexpr float slope = .176f, knuckle = 3.3f, topB = 9.9f, topA = 12.3f, topC = 11.3f;
    static constexpr float bridgeAft = 5.f, hangarFore = -10.f, hangarAft = -27.2f;

    PartId shell = out.register_part("Hull plating", "vessel.hull");
    PartId livery = out.register_part("Pennant numbers and deck markings", "vessel.marking");
    PartId decks = out.register_part("Weather decks and helideck", "vessel.deck");
    PartId house = out.register_part("Superstructure and hangar", "vessel.superstructure");
    PartId window = out.register_part("Bridge glazing", "vessel.glass");
    PartId mast = out.register_part("Integrated mast and radar arrays", "vessel.sensor_mast");
    PartId gun = out.register_part("Naval gun turret", "vessel.weapon");
    PartId cells = out.register_part("Vertical launch cells", "vessel.weapon");
    PartId tenders = out.register_part("Boat bay and inflatables", "vessel.tender");
    PartId fittings = out.register_part("Rails, rafts and deck fittings", "vessel.fittings");
    PartId wires = out.register_part("Safety nets and antennas", "vessel.rigging");

    Vec3 haze{params.get_float("paint_r", .116f), params.get_float("paint_g", .130f), params.get_float("paint_b", .141f)};
    Mat plating = finish("haze_grey_plating", {.rgb = haze, .nir = .19f, .rough = .50f, .coat = .10f, .detail = D::CorrugatedMetal,
                                               .bump = .004f, .scale = 90});
    Mat paint = finish("haze_grey_fittings", {.rgb = haze * .94f, .nir = .18f, .rough = .54f, .coat = .08f});
    Mat shade = finish("shadowed_recess_grey", {.rgb = haze * .55f, .nir = .10f, .rough = .7f});
    Mat array = finish("phased_array_radome", {.rgb = {.050f, .052f, .052f}, .nir = .08f, .rough = .50f});
    Mat nonskid = finish("deck_nonskid", {.rgb = {.026f, .029f, .032f}, .nir = .045f, .rough = .92f, .detail = D::AsphaltPaving,
                                          .bump = .05f, .scale = 60, .grime = {.055f, .049f, .042f}});
    Mat roofing = finish("house_top_grey", {.rgb = {.060f, .067f, .073f}, .nir = .09f, .rough = .82f, .detail = D::AsphaltPaving,
                                            .bump = .010f, .scale = 12, .grime = {.066f, .066f, .062f}});
    Mat white = finish("marking_white", {.rgb = {.68f, .68f, .66f}, .nir = .66f, .rough = .6f, .grime = {.40f, .38f, .34f}});
    Mat ink = finish("marking_black", {.rgb = {.012f, .012f, .013f}, .nir = .018f, .rough = .5f, .coat = .1f});
    Mat black = finish("black_fittings", {.rgb = {.016f, .016f, .018f}, .nir = .028f, .rough = .6f});
    Mat gasket = finish("window_gasket", {.rgb = {.012f, .012f, .013f}, .nir = .02f, .rough = .6f});
    Mat glass = finish("coated_bridge_glass", {.rgb = {.010f, .014f, .016f}, .nir = .03f, .rough = .06f, .coat = .35f, .grime = {.012f, .015f, .017f}});
    Mat steel = finish("weathered_steel", {.rgb = {.20f, .20f, .20f}, .nir = .22f, .rough = .45f, .metal = .7f});
    Mat orange = finish("buoyancy_orange", {.rgb = {.50f, .10f, .012f}, .nir = .5f, .rough = .55f});
    Mat radome = finish("radome_gelcoat", {.rgb = {.33f, .345f, .35f}, .nir = .36f, .rough = .4f, .coat = .25f});
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat iron = finish("anchor_iron", {.rgb = {.055f, .050f, .047f}, .nir = .08f, .rough = .75f, .detail = D::RustedMetal, .bump = .08f, .scale = 28});
    Mat wire = finish("net_wire", {.rgb = {.16f, .16f, .15f}, .nir = .18f, .rough = .6f});

    Rigging net{"Flight deck safety nets", wire, wires};

    static float sq(float x) { return x * x; }
    float deck(float x) const { return 5.6f + 1.75f * std::pow(saturate((x - 16) / 39), 1.6f); }
    float bulwark(float x) const { return .95f * smoothstep(35.5f, 40.f, x); }
    float sheer(float x) const { return deck(x) + .06f + bulwark(x); }
    float keel(float x) const { return -4.6f + 3.3f * sq(saturate((-26 - x) / 28)); }
    float aft(float z) const { return -54.2f - .10f * z; }
    float stem(float z) const { return z > 0 ? 48.6f + .92f * z : 48.6f + .35f * z; }
    float half(float x, float z) const {
        float fore = smoothstep(12, 44, x), run = 1 - .13f * sq(saturate((-18 - x) / 37));
        float entry = lerpf(47, 29, saturate(z / 7)), s = saturate((stem(z) - x) / entry);
        float plan = std::pow(std::sin(s * kHalfPi), lerpf(1.18f, .86f, saturate(z / 7)));
        float fold = lerpf(knuckle, sheer(x) + 3, fore); // The knuckle climbs out of sight into the bow flare
        float y;
        if (z < 0) y = 6.95f * std::pow(saturate((z - keel(x)) / -keel(x)), .36f);
        else if (z < fold) y = lerpf(6.95f, 7.5f, z / knuckle);
        else y = lerpf(6.95f, 7.5f, fold / knuckle) - (z - fold) * slope;
        // Light hungry-horse dishing between frames and longitudinals
        float dish = .015f * sq(std::sin(kPi * x / 2.4f)) * sq(std::sin(kPi * z / 1.3f));
        return std::min(y, 7.55f) * plan * run - dish + .02f;
    }

    struct Weep {
        float x, z, width, length, power;
    };
    template <class S> Vec4 weathered(Vec3 base, Vec3 p, const S& weeps, Vec3 shift) const {
        float r = 0;
        for (const Weep& w : weeps) {
            float below = w.z - p.z;
            if (below < 0 || below > 3 * w.length) continue;
            r += w.power * bell((p.x - w.x - .04f * gradient_noise(p * 2)) / w.width) * std::exp(-below / w.length);
        }
        r = saturate(r * (.24f + 1.1f * wear));
        // Overlapping touch-up coats leave rectangular fields a shade off the original
        Vec3 cell{std::floor(p.x / 3.7f), 0, std::floor(p.z / 1.6f)};
        float touch = value_noise(cell * 5.3f + shift) > .80f ? .075f : 0;
        Vec3 c = base * (1 + .08f * fbm(p * Vec3{.25f, 1, .8f} + shift, 4) - touch);
        float seam = std::max(bell((p.x / 7.2f - std::round(p.x / 7.2f)) * 7.2f / .045f), .7f * bell((p.z - 4.6f) / .04f));
        c *= 1 - .30f * seam;
        c = lerp(c, {.20f, .088f, .034f}, .80f * r);
        float salt = smoothstep(2.1f, .4f, p.z + .7f * gradient_noise(p * Vec3{.5f, 1, 1.6f} + shift));
        c = lerp(c, {.235f, .235f, .215f}, .28f * salt * wear);
        return Vec4(c, 1.12f * c.y);
    }

    void hullPlating() {
        auto rail = [&](float x) { return sheer(x); };
        auto keelLine = [&](float x) { return keel(x); };
        for (float side : sides) {
            Vec3 toward{0, side, 0}, shift = Rng(seed.child("patina", side > 0)).unit_sphere() * 19;
            std::vector<Weep> weeps{{49.f, 5.0f, .28f, 2.2f, .9f}, {48.1f, 5.0f, .22f, 1.6f, .6f}};
            Rng rng(seed.child("weep", side > 0));
            for (int i = 0; i < 46; i++) {
                float x = rng.range(-53, 47), w = rng.range(.035f, .12f), len = rng.range(.5f, 2.4f), k = rng.range(.15f, .8f);
                float z = rng.chance(.55f) ? sheer(x) - .1f : rng.range(2.2f, 4.4f);
                weeps.push_back({x, z, w, len, k});
            }
            auto topside = [&](Vec3 p) { return weathered(haze, p, weeps, shift); };
            auto boot = [&](Vec3 p) {
                float slime = smoothstep(-.1f, .6f, gradient_noise(p * 3 + shift) + .25f - 2 * std::max(0.f, p.z));
                return Vec4(lerp({.013f, .013f, .014f}, {.026f, .034f, .015f}, .7f * slime), lerpf(.02f, .12f, slime));
            };
            auto bottom = [&](Vec3 p) { return Vec4(Vec3{.12f, .018f, .013f} * (1 + .3f * fbm(p + shift, 3)), .15f); };
            auto a = block("Hull", shell);
            a.sheet(160, 14, plating, [&](float u, float v) { return skin(*this, u, v, keelLine, level(-.4f), side); }, toward, bottom);
            a.sheet(260, 5, plating, [&](float u, float v) { return skin(*this, u, v, level(-.4f), level(.45f), side); }, toward, boot);
            a.sheet(560, 16, plating, [&](float u, float v) { return skin(*this, u, v, level(.45f), level(knuckle), side); }, toward, topside);
            a.sheet(560, 22, plating, [&](float u, float v) { return skin(*this, u, v, level(knuckle), rail, side); }, toward, topside);
            a.sheet(16, 30, plating, [&](float u, float v) {
                float z = lerpf(keel(-54.2f), sheer(-54.2f), v);
                return Vec3{aft(z), side * half(-54.2f, z) * u, z};
            }, -X, [&](Vec3 p) { return p.z < -.4f ? bottom(p) : p.z < .45f ? boot(p) : topside(p); });

            auto b = block("Bulwark and shell fittings", shell);
            b.sheet(120, 1, paint, [&](float u, float v) { // Inboard face of the bow bulwark
                Vec3 p = skin(*this, lerpf(.70f, 1, u), 1, rail, rail, side, .10f);
                p.z = lerpf(deck(p.x) - .03f, sheer(p.x), v);
                return p;
            }, -toward);
            b.sheet(160, 1, paint, [&](float u, float v) { return skin(*this, lerpf(.62f, 1, u), 1, rail, rail, side, .10f * v); }, Z);
            // Recessed anchor pocket behind a flush door frame
            Vec3 h{48.6f, side * (half(48.6f, 5.4f) + .01f), 5.4f};
            auto pocket = b.in(at(h) * Mat4::rotation_z(side * -.42f) * mirrored(side));
            pocket.box({0, 0, 0}, {1.7f, .10f, 1.35f}, shade, .05f);
            pocket.box({0, .02f, 0}, {1.35f, .10f, 1.05f}, black, .04f);
            pocket.beam({0, .10f, .45f}, {0, .10f, -.35f}, .16f, .18f, iron, Y);
            for (float s : sides) pocket.beam({0, .10f, -.38f}, {.5f * s, .12f, .02f}, .10f, .26f, iron, Y);
            for (float x : {-31.f, -14.f, -3.f, 9.f, 21.f}) { // Overboard discharges
                float z = 1.25f;
                b.lathe({{.13f, 0}, {.13f, .06f}, {.09f, .06f}, {0, .01f}}, steel, 14, at({x, side * half(x, z), z}) * Mat4::rotation_x(side * -kHalfPi));
            }
            // Embarkation doors and mooring ports cut flush into the shell
            for (Vec4 d : {Vec4{-36, 4.3f, 1.8f, 1.2f}, {-49, 4.3f, 1.6f, 1.0f}, {17.5f, 4.4f, 1.5f, 1.2f}}) {
                std::vector<Vec3> rim;
                for (Vec2 c : {Vec2{-1, -1}, {1, -1}, {1, 1}, {-1, 1}, {-1, -1}}) {
                    float x = d.x + c.x * d.z * .5f, z = d.y + c.y * d.w * .5f;
                    rim.push_back({x, side * (half(x, z) + .006f), z});
                }
                for (int i = 0; i < 4; i++) b.beam(rim[i], rim[i + 1], .035f, .05f, shade, toward);
            }
            // Pennant number with its drop shadow
            auto place = [&](float x0, float z0, float lift) {
                return [=, this](Vec2 q) {
                    float x = x0 - side * q.x, z = z0 + q.y;
                    return Vec3{x, side * (half(x, z) + lift), z};
                };
            };
            auto l = block("Pennant numbers", livery);
            std::string number = params.get_string("hull_number", "612");
            float reach = 6.9f, bow = side > 0 ? 42.8f : 42.8f - reach;
            l.letters(number, 2.45f, .42f, ink, place(bow - side * .16f, 2.55f, .010f), toward);
            l.letters(number, 2.45f, .40f, white, place(bow, 2.70f, .022f), toward);
            for (int i = 0; i < 8; i++) { // Draught marks
                float z = .6f + .4f * i, x = stem(z) - 1.1f;
                l.box({x, side * (half(x, z) + .008f), z}, {.20f, .012f, .12f}, white, .001f);
            }
        }
        auto c = block("Stem bar", shell);
        std::vector<Vec3> bar;
        for (float z = -3; z < sheer(55.5f); z += .7f) bar.push_back({stem(z) - .04f, 0, z});
        c.pipe(bar, .075f, paint, 12, 3);
        auto l = block("Transom number", livery);
        l.letters(params.get_string("hull_number", "612"), .9f, .15f, white, [&](Vec2 q) { return Vec3{aft(3.6f + q.y) - .012f, 1.3f - q.x, 3.6f + q.y}; }, -X);
    }

    void weatherDecks() {
        auto a = block("Decks", decks);
        auto edge = [&](float x) { return half(x, deck(x)) - (x > 35 ? .10f : .02f); };
        auto surface = [&](float x, float v) {
            float y = (2 * v - 1) * std::max(0.f, edge(x));
            return Vec3{x, y, deck(x) + .05f * (1 - sq(2 * v - 1))};
        };
        a.sheet(110, 24, nonskid, [&](float u, float v) { return surface(lerpf(12, 55.2f, u), v); }, Z);
        a.sheet(60, 24, nonskid, [&](float u, float v) { return surface(lerpf(-54.7f, -26.5f, u), v); }, Z);

        // Helideck markings: landing circle, touchdown grid, lineup and hangar lines
        auto l = block("Helideck markings", livery);
        int lift = 0;
        auto stroke = [&](int n, float w, Mat mat, auto path) {
            float z = 5.662f + .002f * float(lift++ % 6);
            l.sheet(n, 1, mat, [&](float u, float v) {
                Vec2 p = path(u), q = path(std::min(1.f, u + .002f)), r = path(std::max(0.f, u - .002f)), d = q - r;
                d = d / std::max(length(d), 1e-5f);
                return Vec3{p.x - d.y * w * (v - .5f), p.y + d.x * w * (v - .5f), z};
            }, Z);
        };
        const Vec2 spot{-41.5f, 0};
        stroke(90, .34f, white, [&](float u) { return spot + Vec2{std::cos(kTwoPi * u), std::sin(kTwoPi * u)} * 5.15f; });
        stroke(60, .20f, white, [&](float u) { return spot + Vec2{std::cos(kTwoPi * u), std::sin(kTwoPi * u)} * 1.75f; });
        for (float s : sides) {
            stroke(1, .20f, white, [&](float u) { return Vec2{lerpf(-53.8f, -28.2f, u), s * 5.75f}; });
            stroke(1, .20f, white, [&](float u) { return Vec2{lerpf(-41.5f, -28.2f, u), s * 2.2f}; });
            stroke(1, .24f, white, [&](float u) { return spot + Vec2{0, s * lerpf(1.75f, 5.75f, u)}; });
            stroke(1, .20f, white, [&](float u) { return Vec2{s < 0 ? -53.8f : -28.2f, lerpf(-5.85f, 5.85f, u)}; });
        }
        stroke(1, .24f, white, [&](float u) { return Vec2{lerpf(-53.8f, -43.25f, u), 0}; });
        l.letters("12", 2.6f, .36f, white, [&](Vec2 q) { return Vec3{-52.6f + q.y, 4.75f - q.x, 5.67f}; }, Z);
        a.lathe({{0, 0}, {1.12f, 0}, {1.12f, .03f}, {1.0f, .045f}, {0, .045f}}, steel, 40, at({spot.x, 0, 5.645f})); // Harpoon landing grid
        for (int i = -4; i <= 4; i++) {
            float r = std::sqrt(1.f - sq(i * .22f));
            a.box({spot.x + i * .22f, 0, 5.69f}, {.035f, 2 * r * .96f, .012f}, black, .002f);
        }
        for (float s : sides) a.box({-34.8f, s * .32f, 5.665f}, {12.6f, .07f, .035f}, steel, .008f); // Traverse rail
        for (int i = 0; i < 5; i++)
            for (float s : sides)
                for (int k = 0; k < 2; k++)
                    a.lathe({{0, 0}, {.09f, 0}, {.09f, .012f}, {0, .012f}}, steel, 12, at({-51.5f + 5.2f * i, s * (3.1f + 1.7f * k), 5.655f}));

        // Outboard nets on hinged frames
        auto f = block("Net frames", fittings);
        auto panel = [&](Vec3 p, Vec3 q, Vec3 outward) {
            Vec3 o = outward * 1.35f + Z * .10f, d = -Z * .06f;
            f.rod(p + d + o, q + d + o, .035f, paint, 8);
            for (Vec3 e : {p, q}) f.rod(e + d, e + d + o, .035f, paint, 8);
            for (int i = 1; i < 12; i++) net.line(lerp(p, q, i / 12.f) + d, lerp(p, q, i / 12.f) + d + o, .010f, .05f);
            for (int i = 1; i < 7; i++) net.line(p + d + o * (i / 7.f), q + d + o * (i / 7.f), .010f, .05f);
        };
        for (float s : sides)
            for (int i = 0; i < 11; i++) {
                float x0 = -53.7f + 2.36f * i, x1 = x0 + 2.24f;
                panel({x0, s * edge(x0), 5.6f}, {x1, s * edge(x1), 5.6f}, Y * s);
            }
        for (int i = 0; i < 5; i++) {
            float y0 = -5.9f + 2.38f * i;
            panel({aft(5.6f), y0, 5.6f}, {aft(5.6f), y0 + 2.26f, 5.6f}, -X);
        }
        foredeckGear(a.as(fittings));
    }

    void foredeckGear(Fab a) {
        for (float s : sides) {
            // Breakwater ahead of the gun
            Vec3 c{40.4f, 0, deck(40.4f) + .45f}, o{37.4f, s * 4.4f, deck(37.4f) + .40f};
            a.beam(c, o, .07f, .95f, paint);
            for (int i = 1; i < 5; i++) {
                Vec3 p = lerp(c, o, i / 5.f);
                a.beam(p + Vec3{-.75f, 0, -.42f}, p + Vec3{-.05f, 0, .30f}, .05f, .10f, paint, Y);
            }
            for (float x : {51.2f, 44.5f, 31.2f}) a.bollard({x, s * (half(x, deck(x)) - .75f), deck(x) + .04f}, .15f, .62f, .75f, paint);
            for (float x : {-52.6f, -30.2f}) a.bollard({x, s * 6.05f, 5.63f}, .14f, .5f, .7f, paint);
            // Windlass gypsy and its cable run to the hawse
            float x = 45.4f, z = deck(x) + .04f;
            a.lathe({{0, 0}, {.62f, 0}, {.62f, .10f}, {.34f, .22f}, {.34f, .62f}, {.52f, .74f}, {.52f, .90f}, {0, .95f}}, steel, 28, at({x, s * .95f, z}));
            for (int i = 0; i < 26; i++) {
                float t = i / 25.f;
                Vec3 p{lerpf(x + .45f, 50.f, t), s * lerpf(.95f, 1.15f, t), deck(lerpf(x, 50, t)) + .13f};
                a.beam(p - X * .11f, p + X * .11f, i % 2 ? .15f : .05f, i % 2 ? .05f : .15f, iron);
            }
            a.lathe({{.34f, 0}, {.34f, .10f}, {.22f, .12f}, {.20f, .03f}, {0, .03f}}, iron, 20, at({50.2f, s * 1.15f, deck(50.2f) + .02f}));
            // Mushroom vents and hose stations
            for (float vx : {42.6f, 30.6f}) a.lathe({{.16f, 0}, {.16f, .42f}, {.32f, .46f}, {.32f, .60f}, {.18f, .70f}, {0, .72f}}, paint, 20, at({vx, s * 3.2f, deck(vx) + .03f}));
        }
        for (Vec3 h : {Vec3{42.6f, 0, .95f}, {47.8f, 0, .8f}, {-29.f, -5.1f, .9f}}) {
            float z = deck(h.x) + .05f;
            a.box({h.x, h.y, z + .10f}, {h.z, h.z, .22f}, paint, .04f);
            a.box({h.x, h.y, z + .23f}, {h.z + .1f, h.z + .1f, .06f}, paint, .02f);
        }
        a.rod({54.6f, 0, sheer(54.6f) - .1f}, {54.9f, 0, sheer(54.6f) + 2.6f}, .035f, paint, 10);
        a.rod({-54.3f, 0, 5.6f}, {-54.9f, 0, 8.3f}, .035f, paint, 10);
    }

    // Flush wall that continues the hull side; the ends may rake with height.
    template <class A, class F> void flank(Fab a, A x0, F x1, float z0, float z1, float side, float inset = 0) {
        Vec3 shift = Rng(seed.child("house patina", side > 0)).unit_sphere() * 23;
        std::vector<Weep> weeps;
        Rng rng(seed.child("house weep", int(z0 * 10) + int(x0(z0) * 3) + 900 * (side > 0) + 2000));
        for (int i = 0; i < 9; i++) {
            float x = rng.range(x0(z0), x1(z0)), z = rng.range(z0 + .4f * (z1 - z0), z1), w = rng.range(.03f, .08f), len = rng.range(.4f, 1.6f), k = rng.range(.15f, .65f);
            weeps.push_back({x, z, w, len, k});
        }
        int cols = std::max(2, int((x1(z0) - x0(z0)) / .30f)), rows = std::max(2, int((z1 - z0) / .30f));
        a.sheet(cols, rows, plating, [&](float u, float v) {
            float z = lerpf(z0, z1, v), x = lerpf(x0(z), x1(z), u);
            return Vec3{x, side * (half(x, z) - inset), z};
        }, Y * side, [&](Vec3 p) { return weathered(haze * 1.02f, p, weeps, shift); });
    }
    void pane(Fab a, float x0, float x1, float z0, float z1, float side, Mat mat, float lift) {
        a.sheet(2, 2, mat, [&](float u, float v) {
            float x = lerpf(x0, x1, u), z = lerpf(z0, z1, v);
            return Vec3{x, side * (half(x, z) + lift), z};
        }, Y * side);
    }
    void door(Fab a, Vec3 foot, float side, float w = .85f, float h = 1.95f) {
        auto d = a.in(at(foot) * mirrored(side) * Mat4::rotation_x(std::atan(slope)));
        d.box({0, .02f, h * .5f}, {w + .10f, .05f, h + .10f}, shade, .05f);
        d.box({0, .05f, h * .5f}, {w, .06f, h}, paint, .05f);
        d.box({0, .085f, h * .5f}, {w * .80f, .03f, h * .86f}, paint, .05f);
        for (float z : {.18f, .5f, .82f}) {
            d.box({-.46f * w, .10f, z * h}, {.14f, .03f, .07f}, steel, .008f);
            d.box({.42f * w, .11f, z * h}, {.20f, .02f, .035f}, steel, .008f);
        }
    }
    void louvre(Fab a, float x0, float x1, float z0, float z1, float side) {
        pane(a, x0, x1, z0, z1, side, black, .012f);
        int n = int((z1 - z0) / .12f);
        for (int i = 0; i <= n; i++) {
            float z = lerpf(z0, z1, float(i) / n), xm = .5f * (x0 + x1);
            a.box({xm, side * (half(xm, z) + .02f), z}, {x1 - x0 + .06f, .09f, .045f}, paint, .008f);
        }
    }

    void superstructure() {
        auto plated = block("Superstructure sides", house);
        auto a = block("Superstructure", house);
        auto at0 = [](float x) { return [x](float) { return x; }; };
        auto shoulder = [](float z) { return 19.2f - .36f * (z - 5.6f); };
        const float z0 = 5.55f;
        for (float s : sides) {
            flank(plated, at0(bridgeAft), shoulder, z0, topA, s);
            flank(plated, at0(3.4f), at0(bridgeAft), z0, topB, s);
            flank(plated, at0(-7.6f), at0(3.4f), 9.2f, topB, s);
            flank(plated, at0(hangarFore), at0(-7.6f), z0, topB, s);
            flank(plated, at0(hangarAft), at0(hangarFore), z0, topC, s);
            for (float x : {hangarFore + .02f, bridgeAft - .02f}) { // Exposed ends of the taller blocks
                float top = x < 0 ? topC : topA;
                a.quad({x, 0, topB - .1f}, {x, s * half(x, topB - .1f), topB - .1f}, {x, s * half(x, top), top}, {x, 0, top}, paint, 4, 4);
            }
        }

        // Raked bridge front: centre facet between two broad chamfers
        auto P = [&](float z, float s) { return Vec3{shoulder(z), s * half(shoulder(z), z), z}; };
        auto Q = [&](float z, float s) { return Vec3{23.6f - .36f * (z - 5.6f), s * lerpf(3.0f, 2.55f, (z - z0) / (topA - z0)), z}; };
        const float w0 = .705f, w1 = .855f;
        a.wall(Q(z0, -1), Q(z0, 1), Q(topA, 1), Q(topA, -1), {{.03f, .24f, w0, w1}, {.27f, .485f, w0, w1}, {.515f, .73f, w0, w1}, {.76f, .97f, w0, w1}}, paint, glass, gasket, .07f);
        a.wall(Q(z0, 1), P(z0, 1), P(topA, 1), Q(topA, 1), {{.04f, .31f, w0, w1}, {.35f, .64f, w0, w1}, {.68f, .96f, w0, w1}}, paint, glass, gasket, .07f);
        a.wall(P(z0, -1), Q(z0, -1), Q(topA, -1), P(topA, -1), {{.04f, .32f, w0, w1}, {.36f, .65f, w0, w1}, {.69f, .96f, w0, w1}}, paint, glass, gasket, .07f);
        float gz0 = lerpf(z0, topA, w0), gz1 = lerpf(z0, topA, w1);
        for (float s : sides)
            for (int i = 0; i < 3; i++) {
                float x1 = shoulder(gz1) - .35f - 1.75f * i, x0 = x1 - 1.5f;
                pane(a, x0 - .08f, x1 + .08f, gz0 - .08f, gz1 + .08f, s, gasket, .012f);
                pane(a.as(window), x0, x1, gz0, gz1, s, glass, .022f);
            }
        // Roofs with a raised coaming
        auto roof = [&](std::vector<Vec2> plan, float z) {
            a.plate(plan, .08f, paint, at(Z * z));
            Vec2 mid{};
            for (Vec2 p : plan) mid += p / float(plan.size());
            for (auto& p : plan) p = mid + (p - mid) * Vec2{.975f, .945f};
            a.as(decks).plate(plan, .03f, roofing, at(Z * (z + .05f)));
        };
        auto flat = [&](float x0, float x1, float z) {
            return std::vector<Vec2>{{x0, -half(x0, z)}, {x1, -half(x1, z)}, {x1, half(x1, z)}, {x0, half(x0, z)}};
        };
        Vec3 q = Q(topA, 1), p = P(topA, 1);
        float yb = half(bridgeAft, topA);
        roof({{bridgeAft, -yb}, {p.x, -p.y}, {q.x, -q.y}, {q.x, q.y}, {p.x, p.y}, {bridgeAft, yb}}, topA);
        roof(flat(hangarFore, bridgeAft, topB), topB);
        roof(flat(hangarAft, hangarFore, topC), topC);

        // Hangar face: roller door, control cab and floodlights
        float yc = half(hangarAft, z0), yt = half(hangarAft, topC);
        a.quad({hangarAft, yc, z0}, {hangarAft, -yc, z0}, {hangarAft, -yt, topC}, {hangarAft, yt, topC}, paint, 10, 8);
        a.box({hangarAft - .03f, .35f, 8.25f}, {.12f, 6.7f, 5.3f}, shade, .04f);
        for (int i = 0; i < 17; i++) a.box({hangarAft - .11f, .35f, 5.86f + .305f * i}, {.07f, 6.3f, .285f}, paint, .03f, i % 3 ? 0 : -.12f);
        for (float s : sides) a.box({hangarAft - .12f, .35f + s * 3.25f, 8.25f}, {.16f, .16f, 5.3f}, paint, .02f);
        a.box({hangarAft - .10f, .35f, 11.02f}, {.36f, 6.9f, .26f}, paint, .04f);
        a.box({hangarAft - .35f, -4.75f, 9.7f}, {.8f, 1.7f, 1.6f}, paint, .08f);
        a.box({hangarAft - .765f, -4.75f, 9.95f}, {.03f, 1.45f, .72f}, glass, .01f);
        door(a.in(at({hangarAft - .02f, 4.95f, 5.68f}) * Mat4::rotation_z(kHalfPi)), {}, 1);
        for (float y : {-3.2f, 0.f, 3.2f}) a.box({hangarAft - .28f, y + .35f, 11.3f}, {.24f, .5f, .22f}, black, .04f);

        for (float s : sides) {
            for (float x : {12.8f, -8.9f, -12.2f, -24.8f}) door(a, {x, s * (half(x, 5.75f) + .0f), 5.75f}, s);
            louvre(a, -22.8f, -20.3f, 7.4f, 9.3f, s);
            louvre(a, -19.7f, -17.2f, 7.4f, 9.3f, s);
            louvre(a, 6.2f, 8.4f, 8.1f, 9.3f, s);
            // Raft canisters in a flush recess
            pane(a, -16.4f, -12.9f, 8.9f, 10.5f, s, black, .010f);
            for (int i = 0; i < 4; i++)
                for (int k = 0; k < 2; k++) {
                    float x = -15.95f + .87f * i, z = 9.32f + .76f * k;
                    a.as(fittings).lathe({{0, -.38f}, {.24f, -.38f}, {.30f, -.30f}, {.30f, .30f}, {.24f, .38f}, {0, .38f}}, radome, 18,
                                         at({x, s * (half(x, z) + .04f), z}) * Mat4::rotation_y(kHalfPi));
                }
            for (float x : {14.6f, 9.6f, 1.f + bridgeAft, -11.2f}) a.lathe({{0, 0}, {.11f, 0}, {.09f, .10f}, {0, .13f}}, radome, 12, at({x, s * half(x, 7.9f), 7.9f}) * Mat4::rotation_x(s * -kHalfPi));
            boatBay(a.as(tenders), s);
            a.box({14.f, s * (half(14, 12.0f) + .02f), 12.0f}, {.5f, .16f, .34f}, black, .02f);
            a.ball({14.05f, s * (half(14, 12.0f) + .12f), 12.0f}, Vec3{.12f, .09f, .12f}, s > 0 ? lampRed : lampGreen, 14);
        }
    }

    void boatBay(Fab a, float s) {
        const float x0 = -7.6f, x1 = 3.4f, z0 = 5.7f, z1 = 9.2f, depth = 3.3f;
        float yi = half(-2, z0) - depth;
        auto edge = [&](float x, float z) { return half(x, z); };
        a.quad({x0, s * yi, z0}, {x1, s * yi, z0}, {x1, s * yi, z1}, {x0, s * yi, z1}, shade, 8, 4);
        a.sheet(8, 4, nonskid, [&](float u, float v) { float x = lerpf(x0, x1, u); return Vec3{x, s * lerpf(yi, edge(x, z0), v), z0}; }, Z);
        a.sheet(8, 4, shade, [&](float u, float v) { float x = lerpf(x0, x1, u); return Vec3{x, s * lerpf(yi, edge(x, z1), v), z1}; }, -Z);
        for (float x : {x0, x1})
            a.sheet(4, 4, shade, [&](float u, float v) { float z = lerpf(z0, z1, v); return Vec3{x, s * lerpf(yi, edge(x, z), u), z}; }, x < 0 ? X : -X);
        for (auto [p, q] : {std::pair{Vec2{x0, z0}, Vec2{x1, z0}}, {{x0, z1}, {x1, z1}}, {{x0, z0}, {x0, z1}}, {{x1, z0}, {x1, z1}}})
            a.beam({p.x, s * (edge(p.x, p.y) - .03f), p.y}, {q.x, s * (edge(q.x, q.y) - .03f), q.y}, .10f, .16f, paint);
        // Overhead gantry and cradles carry a seven-metre inflatable
        for (float x : {-5.2f, 1.f}) {
            a.beam({x, s * yi, 8.95f}, {x, s * (edge(x, 8.9f) - .1f), 8.95f}, .16f, .24f, paint);
            a.rod({x, s * (yi + 1.75f), 8.85f}, {x, s * (yi + 1.75f), 7.2f}, .018f, steel, 6);
            a.box({x + .4f, s * (yi + 1.75f), 5.95f}, {.18f, 1.7f, .5f}, paint, .04f);
        }
        inflatable(a.in(at({-2.1f, s * (yi + 1.75f), 6.72f}) * Mat4::scale(1.18f)));
        // Roller screen drawn a third of the way down
        for (int i = 0; i < 7; i++) {
            float z = 9.1f - .14f * i;
            a.beam({x0 + .1f, s * (edge(x0, z) - .10f), z}, {x1 - .1f, s * (edge(x1, z) - .10f), z}, .03f, .125f, paint);
        }
    }
    void inflatable(Fab a) {
        const float L = 3.05f, W = .92f, r = .235f;
        std::vector<Vec3> collar;
        for (float x : {-L, -1.6f, 0.f, 1.2f}) collar.push_back({x, -W, .28f});
        for (int i = 0; i <= 10; i++) {
            float t = lerpf(-kHalfPi + .18f, kHalfPi - .18f, i / 10.f);
            collar.push_back({1.55f + 1.42f * std::cos(t), W * std::sin(t), .3f + .2f * std::cos(t)});
        }
        for (float x : {1.2f, 0.f, -1.6f, -L}) collar.push_back({x, W, .28f});
        a.pipe(collar, r, black, 16, 3);
        for (float s : sides) a.lathe({{r, 0}, {.15f, .16f}, {.05f, .27f}, {0, .28f}}, black, 16, at({-L, s * W, .28f}) * Mat4::rotation_y(-kHalfPi));
        a.sheet(24, 12, shade, [&](float u, float v) {
            float x = lerpf(-L, 2.75f, u), y = 2 * v - 1, taper = 1 - std::pow(saturate(x / 2.9f), 2.6f);
            return Vec3{x, y * W * taper, lerpf(-.42f + .5f * std::pow(saturate(x / 2.8f), 2.f), .16f, std::pow(std::abs(y), 1.1f))};
        }, -Z);
        a.sheet(16, 4, black, [&](float u, float v) {
            float x = lerpf(-L, 2.5f, u);
            return Vec3{x, (2 * v - 1) * W * (1 - std::pow(saturate(x / 2.9f), 2.6f)), .17f};
        }, Z);
        a.box({.15f, 0, .58f}, {.55f, .75f, .85f}, paint, .06f);
        for (float x : {-.75f, -1.5f}) {
            a.box({x, 0, .45f}, {.6f, .42f, .56f}, paint, .05f);
            a.box({x - .3f, 0, .92f}, {.08f, .4f, .34f}, orange, .035f);
        }
        a.box({-2.75f, 0, .5f}, {.6f, 1.05f, .5f}, paint, .1f);
        for (float s : sides) a.rod({-2.4f, s * .62f, .2f}, {-2.6f, s * .5f, 1.55f}, .028f, steel, 8);
        a.rod({-2.6f, -.5f, 1.55f}, {-2.6f, .5f, 1.55f}, .028f, steel, 8);
    }

    // Octagon with four broad diagonal faces and four narrow ones square to the ship.
    static std::vector<Vec3> facets(float x, float h, float c, float z) {
        return {{x + h, -c, z}, {x + h, c, z}, {x + c, h, z}, {x - c, h, z}, {x - h, c, z}, {x - h, -c, z}, {x - c, -h, z}, {x + c, -h, z}};
    }
    static std::vector<Vec2> plan(const std::vector<Vec3>& ring) {
        std::vector<Vec2> p;
        for (Vec3 q : ring) p.push_back({q.x, q.y});
        return p;
    }
    void arrayPanel(Fab a, const std::vector<Vec3>& lo, const std::vector<Vec3>& hi, int i, float v, float radius) {
        int j = (i + 1) % 8;
        Vec3 u = normalize(lo[j] - lo[i]), up = normalize((hi[i] + hi[j]) * .5f - (lo[i] + lo[j]) * .5f), n = cross(u, up);
        Vec3 c = lerp((lo[i] + lo[j]) * .5f, (hi[i] + hi[j]) * .5f, v);
        auto disc = [&](float r) {
            std::vector<Vec2> o;
            for (int k = 0; k < 8; k++) o.emplace_back(r * std::cos((k + .5f) * kPi / 4), r * std::sin((k + .5f) * kPi / 4));
            return o;
        };
        Mat4 f = Mat4::from_basis(u, up, n, c);
        a.plate(disc(radius * 1.10f), .20f, paint, f);
        a.plate(disc(radius), .26f, array, f);
        for (int k = 0; k < 16; k++) {
            float t = kTwoPi * k / 16;
            a.lathe({{.028f, 0}, {.028f, .03f}, {0, .03f}}, steel, 6, f * at({radius * .985f * std::cos(t), radius * .985f * std::sin(t), .10f}));
        }
    }
    void dome(Fab a, Vec3 p, float r, float h) {
        std::vector<Vec2> o{{0, 0}, {.7f * r, 0}, {.7f * r, h}, {.95f * r, h + .05f * r}};
        for (int i = 0; i <= 10; i++) {
            float t = lerpf(-.35f, kHalfPi, i / 10.f);
            o.emplace_back(r * std::cos(t), h + .42f * r + r * std::sin(t));
        }
        a.lathe(o, radome, 32, at(p));
    }
    void whip(Fab a, Vec3 p, Vec3 lean, float len) {
        a.rod(p, p + Z * .5f, .07f, black, 10);
        a.rod(p + Z * .5f, p + Z * len + lean, .028f, radome, 7, .008f);
    }

    void integratedMast() {
        auto a = block("Integrated mast", mast);
        const float x = 11.4f, z0 = topA + .05f, z1 = 20.6f;
        auto lo = facets(x, 4.95f, 1.35f, z0), hi = facets(x - .25f, 2.45f, .72f, z1);
        a.enclosure(lo, hi, {}, paint, glass, gasket);
        a.plate(plan(hi), .10f, paint, at(Z * z1));
        for (int i : {1, 3, 5, 7}) {
            arrayPanel(a, lo, hi, i, .57f, 1.62f);
            int j = (i + 1) % 8; // Horizontal service joint under each array
            Vec3 n = normalize(cross(lo[j] - lo[i], hi[i] - lo[i]));
            a.beam(lerp(lo[i], hi[i], .16f) + n * .01f, lerp(lo[j], hi[j], .16f) + n * .01f, .04f, .07f, shade, n);
        }
        for (int i : {0, 4}) { // Electronic-support apertures on the narrow faces
            Vec3 c = lerp((lo[i] + lo[i + 1]) * .5f, (hi[i] + hi[i + 1]) * .5f, .74f);
            a.box(c, {.30f, 1.15f, 1.3f}, array, .05f);
        }
        // Upper drum with a slotted interrogator ring, then the topmast
        auto lo2 = facets(x - .25f, 1.75f, .62f, z1 + .05f), hi2 = facets(x - .25f, 1.35f, .5f, 23.0f);
        a.enclosure(lo2, hi2, {}, paint, glass, gasket);
        a.plate(plan(hi2), .10f, paint, at(Z * 23.0f));
        for (int i = 0; i < 8; i++) {
            int j = (i + 1) % 8;
            for (float t : {.30f, .62f}) a.beam(lerp(lo2[i], hi2[i], t), lerp(lo2[j], hi2[j], t), .06f, .10f, paint);
        }
        const Vec3 m{x - .25f, 0, 23.05f};
        a.lathe({{0, 0}, {.30f, 0}, {.22f, 2.6f}, {0, 2.6f}}, paint, 18, at(m));
        a.lathe({{0, 0}, {.42f, 0}, {.42f, .75f}, {.26f, .95f}, {0, .95f}}, radome, 24, at(m + Z * 2.6f));
        a.rod(m + Z * 3.5f, m + Z * 5.3f, .045f, paint, 8, .012f);
        for (float s : sides) {
            a.beam(m + Z * 1.2f, m + Vec3{-.2f, s * 1.9f, 1.35f}, .10f, .12f, paint);
            a.rod(m + Vec3{-.2f, s * 1.85f, 1.35f}, m + Vec3{-.2f, s * 1.85f, 2.9f}, .03f, radome, 7);
            a.lathe({{0, 0}, {.10f, 0}, {.10f, .16f}, {0, .2f}}, radome, 12, at(m + Vec3{-.15f, s * 1.1f, 1.38f}));
            // Navigation radar on a sponson either side of the mast front
            Vec3 r{x + (s > 0 ? 4.0f : -3.9f), s * 1.1f, 15.4f};
            a.box(r + Vec3{s > 0 ? -.4f : .4f, 0, -.1f}, {1.6f, .7f, .12f}, paint, .02f);
            a.lathe({{0, 0}, {.22f, 0}, {.22f, .28f}, {0, .32f}}, radome, 18, at(r));
            a.add(geom_ops::make_beveled_box({.09f, 1.25f, .09f}, .04f, radome, mast), at(r + Z * .42f) * Mat4::rotation_z(.5f * s));
            whip(a, {6.1f, s * 4.6f, topA + .1f}, {-.6f, s * .5f, 0}, 7.5f);
            dome(a, {17.0f, s * 3.6f, topA + .05f}, .55f, .5f);
        }
        // Electro-optical director over the bridge
        a.lathe({{0, 0}, {.55f, 0}, {.42f, .7f}, {0, .7f}}, paint, 24, at({18.4f, 0, topA + .05f}));
        a.ball({18.4f, 0, topA + 1.22f}, Vec3(.58f), paint, 26);
        a.box({18.86f, 0, topA + 1.24f}, {.18f, .62f, .48f}, black, .05f);
    }

    void aftWorks() {
        auto a = block("Funnel and hangar top", house);
        // Twin raked uptakes with a cooled black cap
        const float z0 = topB + .05f, z1 = 15.2f;
        std::vector<Vec3> lo{{-9.4f, -3.5f, z0}, {-1.6f, -3.5f, z0}, {-.4f, -2.2f, z0}, {-.4f, 2.2f, z0}, {-1.6f, 3.5f, z0}, {-9.4f, 3.5f, z0}};
        std::vector<Vec3> hi{{-8.3f, -2.35f, z1}, {-3.7f, -2.35f, z1}, {-3.0f, -1.5f, z1}, {-3.0f, 1.5f, z1}, {-3.7f, 2.35f, z1}, {-8.3f, 2.35f, z1}};
        a.enclosure(lo, hi, {}, paint, glass, gasket);
        std::vector<Vec3> rim;
        for (Vec3 p : hi) rim.push_back({(p.x + 5.8f) * 1.02f - 5.8f, p.y * 1.02f, p.z - .75f});
        std::vector<Vec3> lip;
        for (Vec3 p : hi) lip.push_back({(p.x + 5.8f) * 1.0f - 5.8f, p.y * 1.0f, p.z + .12f});
        a.enclosure(rim, lip, {}, black, glass, gasket);
        a.plate(plan(hi), .06f, black, at(Z * (z1 + .03f)));
        for (float s : sides)
            for (float x : {-7.1f, -4.9f}) {
                a.lathe({{.62f, 0}, {.62f, 1.0f}, {.52f, 1.0f}, {.50f, .2f}, {0, .2f}}, black, 28, at({x, s * 1.05f, z1}) * Mat4::rotation_y(-.35f));
                a.lathe({{.20f, 0}, {.20f, 1.25f}, {.15f, 1.25f}, {0, .5f}}, black, 16, at({x + 1.05f, s * .7f, z1}) * Mat4::rotation_y(-.35f));
            }
        for (float s : sides) // Air intakes on the casing side
            for (int i = 0; i < 9; i++) {
                float z = z0 + 1.0f + .20f * i, t = (z - z0) / (z1 - z0);
                a.box({lerpf(-5.6f, -5.9f, t), s * lerpf(3.52f, 2.37f, t), z}, {4.4f, .14f, .07f}, i % 2 ? shade : black, .01f);
            }
        // Crossed anti-ship missile canisters between mast and funnel
        auto w = a.as(cells);
        for (float s : sides)
            for (int i = 0; i < 4; i++) {
                float x = 1.05f + (s > 0 ? 0 : 1.95f) + (i % 2) * .82f, z = topB + 1.05f + .80f * (i / 2);
                auto t = w.in(at({x, 0, z}) * Mat4::rotation_x(s * .24f));
                t.box({0, s * .2f, 0}, {.72f, 4.9f, .72f}, paint, .07f);
                for (float y : {-1.6f, -.4f, .8f, 2.0f}) t.box({0, s * .2f + y, 0}, {.78f, .10f, .78f}, paint, .02f);
                t.box({0, s * 2.66f, 0}, {.62f, .03f, .62f}, shade, .03f);
            }
        for (float x : {.9f, 2.9f})
            for (float y : {-1.5f, 1.5f}) w.beam({x, y, topB}, {x + .5f, y * .6f, topB + .9f}, .12f, .14f, paint, X);

        // Close-in launcher on the hangar top
        auto r = w.in(at({-23.4f, 0, topC + .06f}) * Mat4::rotation_z(kPi));
        r.lathe({{0, 0}, {1.15f, 0}, {1.0f, .55f}, {.62f, .62f}, {.62f, 1.0f}, {0, 1.0f}}, paint, 30);
        for (float s : sides) r.box({.1f, s * .82f, 1.55f}, {.75f, .22f, 1.4f}, paint, .05f);
        auto box = r.in(at({.35f, 0, 1.85f}) * Mat4::rotation_y(-.16f));
        box.box({0, 0, 0}, {2.5f, 1.36f, 1.15f}, paint, .06f);
        box.box({1.255f, 0, 0}, {.02f, 1.24f, 1.03f}, shade, .01f);
        for (int i = 0; i < 21; i++) box.box({1.268f, -.5f + .167f * (i % 7), -.32f + .32f * (i / 7)}, {.015f, .135f, .27f}, i % 4 ? array : paint, .005f);
        for (float s : sides) {
            dome(a, {-13.6f, s * 3.7f, topC + .05f}, .95f, .7f);
            dome(a, {-17.6f, s * 3.4f, topC + .05f}, .5f, .5f);
            whip(a, {-11.f, s * 4.9f, topC + .1f}, {-.5f, s * .7f, 0}, 7.f);
            for (int i = 0; i < 2; i++) { // Decoy launchers angled outboard
                auto d = a.in(at({3.0f - 13.4f * i, s * 4.6f, (i ? topC : topB) + .1f}) * Mat4::rotation_x(s * -.75f));
                d.box({0, 0, .35f}, {1.2f, .5f, .3f}, paint, .04f);
                for (int k = 0; k < 6; k++) d.lathe({{.085f, 0}, {.085f, .75f}, {.065f, .75f}, {0, .4f}}, paint, 12, at({-.45f + .36f * (k % 3), k < 3 ? -.12f : .12f, .5f}));
            }
            // Heavy machine-gun tub at the hangar corner
            a.lathe({{.06f, 0}, {.06f, 1.0f}, {0, 1.0f}}, black, 10, at({-26.0f, s * 4.6f, topC + .05f}));
            a.box({-26.0f, s * 4.7f, topC + 1.1f}, {.2f, .7f, .2f}, black, .03f);
            a.rod({-26.0f, s * 4.9f, topC + 1.12f}, {-26.1f, s * 6.1f, topC + 1.2f}, .03f, black, 8);
            a.as(fittings).railing({{hangarAft + .2f, s * (half(-26, topC) - .25f), topC + .06f}, {-10.4f, s * (half(-10, topC) - .25f), topC + .06f}}, 1.0f, 3, 1.8f, .02f, paint);
            a.as(fittings).railing({{bridgeAft + .3f, s * (half(5, topA) - .25f), topA + .06f}, {15.8f, s * (half(15.8f, topA) - .25f), topA + .06f}}, 1.0f, 3, 1.8f, .02f, paint);
            a.as(fittings).ladder({hangarFore + .12f, s * 4.2f, topB + .05f}, {hangarFore + .12f, s * 4.2f, topC + .4f}, Y, .45f, steel, .025f);
        }
        a.box({-19.8f, 0, topC + .45f}, {1.9f, 2.6f, .8f}, paint, .08f);
        a.box({-16.0f, 0, topC + .3f}, {1.4f, 1.4f, .5f}, paint, .08f);
        a.lathe({{0, 0}, {.42f, 0}, {.42f, .3f}, {.28f, .36f}, {.28f, 1.1f}, {0, 1.15f}}, paint, 24, at({-12.0f, 0, topC + .05f})); // Fire-control director
        a.ball({-12.0f, 0, topC + 1.85f}, Vec3{.75f, .85f, .85f}, radome, 26);
    }

    void gunTurret() {
        const float x = 33.6f, z = deck(x) + .05f;
        auto a = block("Stealth gun turret", gun).in(at({x, 0, z}));
        a.lathe({{0, 0}, {2.25f, 0}, {2.25f, .16f}, {1.95f, .24f}, {1.9f, .42f}, {0, .42f}}, paint, 48);
        for (int i = 0; i < 28; i++) a.lathe({{.05f, 0}, {.05f, .06f}, {0, .06f}}, steel, 6, at({2.1f * std::cos(kTwoPi * i / 28), 2.1f * std::sin(kTwoPi * i / 28), .16f}));
        // Low-signature cupola: two-tier faceted shell
        std::vector<Vec3> lo{{-2.5f, 1.05f, .42f}, {-2.5f, -1.05f, .42f}, {-1.5f, -1.72f, .42f}, {.9f, -1.72f, .42f}, {2.45f, -.55f, .42f}, {2.45f, .55f, .42f}, {.9f, 1.72f, .42f}, {-1.5f, 1.72f, .42f}};
        std::vector<Vec3> mid{{-2.55f, 1.0f, 1.15f}, {-2.55f, -1.0f, 1.15f}, {-1.5f, -1.66f, 1.15f}, {.75f, -1.62f, 1.25f}, {2.1f, -.5f, 1.35f}, {2.1f, .5f, 1.35f}, {.75f, 1.62f, 1.25f}, {-1.5f, 1.66f, 1.15f}};
        std::vector<Vec3> hi{{-1.75f, .68f, 2.35f}, {-1.75f, -.68f, 2.35f}, {-1.15f, -.98f, 2.42f}, {.05f, -.92f, 2.45f}, {.75f, -.40f, 2.40f}, {.75f, .40f, 2.40f}, {.05f, .92f, 2.45f}, {-1.15f, .98f, 2.42f}};
        a.enclosure(lo, mid, {}, paint, glass, gasket);
        a.enclosure(mid, hi, {}, paint, glass, gasket);
        for (int i = 1; i + 1 < 8; i++) a.quad(hi[0], hi[i], hi[i + 1], hi[i + 1], paint);
        a.sheet(1, 1, paint, [&](float u, float v) { return lerp(lerp(hi[7], hi[2], u), lerp(hi[6], hi[3], u), v); }, Z);
        a.sheet(1, 1, paint, [&](float u, float v) { return lerp(lerp(hi[0], hi[1], u), lerp(hi[7], hi[2], u), v); }, Z);
        a.sheet(1, 1, paint, [&](float u, float v) { return lerp(lerp(hi[6], hi[3], u), lerp(hi[5], hi[4], u), v); }, Z);
        a.box({1.55f, 0, 1.62f}, {.9f, .50f, .75f}, black, .06f);
        auto barrel = a.in(at({1.7f, 0, 1.68f}) * Mat4::rotation_y(kHalfPi - .10f));
        barrel.lathe({{0, 0}, {.24f, 0}, {.21f, .9f}, {.125f, 1.0f}, {.095f, 4.4f}, {.12f, 4.45f}, {.12f, 4.85f}, {.045f, 4.85f}, {.04f, 4.6f}, {0, 4.6f}}, paint, 22);
        a.box({-1.2f, 1.36f, 1.55f}, {.7f, .05f, .55f}, shade, .02f);
    }

    void launchCells() {
        const float x0 = 24.9f;
        auto a = block("Vertical launch system", cells);
        float z = deck(27.2f) + .26f;
        a.box({27.2f, 0, z - .22f}, {5.6f, 6.7f, .42f}, paint, .05f);
        a.box({27.2f, 0, z}, {5.35f, 6.45f, .04f}, nonskid, .01f);
        for (int block4 = 0; block4 < 2; block4++)
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 2; i++) {
                    float x = x0 + .72f + 2.55f * block4 + i * 1.18f, y = -2.72f + j * .777f;
                    float tone = .5f * (Rng(seed.child("hatch", block4 * 16 + j * 2 + i)).uniform() - .5f);
                    a.box({x, y, z + .05f}, {.96f, .69f, .09f}, paint, .025f, tone);
                    a.box({x, y, z + .098f}, {.74f, .49f, .012f}, shade, .004f, tone);
                    for (float s : sides) a.box({x + s * .40f, y, z + .115f}, {.07f, .34f, .035f}, steel, .008f);
                }
        for (int b = 0; b < 2; b++) // Exhaust uptake hatches between the cell rows
            for (int k = 0; k < 4; k++) a.box({x0 + 1.31f + 2.55f * b, -2.33f + 1.555f * k, z + .10f}, {.17f, 1.4f, .05f}, black, .01f);
    }

    void build() {
        hullPlating();
        weatherDecks();
        superstructure();
        integratedMast();
        aftWorks();
        gunTurret();
        launchCells();
        out.curves.push_back(std::move(net.set));
        launch(3650000, 60, 8);
        if (params.get_float("water_plane", 1) <= 0) return;
        const float pace = params.get_float("speed", .8f), chop = .75f + .6f * saturate(env.wind_damage), cell = .52f;
        auto beam = [&](float x) { return half(clampf(x, -54, 48.4f), 0); };
        auto rise = [&](float x, float y) {
            float edge = std::abs(y) - beam(x), fwd = 48.6f - x;
            if (fwd < -6 || fwd > 220) return 0.f;
            float crest = .95f * bell((edge - .19f * fwd) / (1.0f + .035f * fwd)) * std::exp(-std::max(0.f, fwd) / 34) * smoothstep(-5, 5, fwd);
            float trough = -.30f * bell((edge - .19f * fwd + 3.2f) / (1.4f + .04f * fwd)) * std::exp(-std::max(0.f, fwd) / 40) * smoothstep(0, 8, fwd);
            float train = x < -54 ? .22f * std::sin((x + 54) * .55f) * bell(y / (7 + .10f * (-54 - x))) * std::exp((x + 54) / 45) : 0;
            return pace * (crest + trough + train);
        };
        auto wash = [&](float x, float y) {
            float s = -54.4f - x;
            if (s < -2) return 0.f;
            float wander = 1.1f * std::sin(s * .05f + 1);
            return pace * 1.35f * std::exp(-std::max(0.f, s) / 62) * bell((y - wander) / (5.6f + .055f * s)) * smoothstep(-2, 2, s);
        };
        sea({{.0016f, .0052f, .0080f}, {.10f, .26f, .30f}, 74, 30, cell, chop, 2.6f}, rise, wash);
        foam({-150, -36}, {52, 36}, .33f, cell, 2.1f, rise, [&](float x, float y) {
            float edge = std::abs(y) - beam(x), fwd = 48.8f - x, f = .92f * wash(x, y) * (1 + .3f * gradient_noise({x * .11f, y * .3f, 5}));
            if (x > -54.4f && fwd > -.6f) {
                f += pace * .80f * std::exp(-std::max(0.f, edge) / (.45f + .016f * fwd));
                f += pace * 1.5f * bell((edge - .19f * fwd) / (.7f + .035f * fwd)) * std::exp(-fwd / 42) * smoothstep(74, 48, fwd);
            }
            return f;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "naval_frigate_warship";
    out.category = "vehicle.defense";
    Frigate{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("naval_frigate_warship", "vehicle.defense",
                    "110 m stealth guided-missile frigate with tumblehome hull, faceted array mast, gun, launch cells and helideck",
                    generate)
