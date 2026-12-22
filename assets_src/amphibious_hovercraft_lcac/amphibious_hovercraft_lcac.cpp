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

// Air-cushion landing craft on cushion: a rigid buoyancy raft ringed by a finger skirt, with
// machinery houses either side of a drive-through cargo deck.
struct Hovercraft : Yard {
    static constexpr float halfX = 12.5f, halfY = 6.35f, deckZ = 1.84f, cargo = 4.05f;
    static constexpr float propX = -10.4f, propY = 4.2f, propZ = 4.12f, bore = 1.92f;

    PartId cushion = out.register_part("Air cushion skirt", "vessel.skirt");
    PartId raft = out.register_part("Buoyancy raft and cargo deck", "vessel.deck");
    PartId houses = out.register_part("Machinery side structures", "vessel.superstructure");
    PartId cabins = out.register_part("Command and crew cabins", "vessel.superstructure");
    PartId ramps = out.register_part("Loading ramps", "vessel.ramp");
    PartId thrusters = out.register_part("Rotating bow thrusters", "vessel.propulsion");
    PartId propulsors = out.register_part("Shrouded propellers and rudders", "vessel.propulsion");
    PartId livery = out.register_part("Markings", "vessel.marking");
    PartId fittings = out.register_part("Deck fittings", "vessel.fittings");
    PartId wires = out.register_part("Lashings and antennas", "vessel.rigging");

    Vec3 haze{params.get_float("paint_r", .155f), params.get_float("paint_g", .170f), params.get_float("paint_b", .180f)};
    Mat rubber = finish("skirt_rubber", {.rgb = {.017f, .017f, .018f}, .nir = .03f, .rough = .60f, .detail = D::StuccoTrowel, .bump = .04f, .scale = 9, .grime = {.013f, .013f, .014f}});
    Mat plating = finish("haze_grey_plating", {.rgb = haze, .nir = .19f, .rough = .52f, .coat = .08f, .detail = D::CorrugatedMetal, .bump = .004f, .scale = 60});
    Mat paint = finish("haze_grey_fittings", {.rgb = haze * .95f, .nir = .18f, .rough = .55f, .coat = .06f});
    Mat shade = finish("shadowed_recess_grey", {.rgb = haze * .5f, .nir = .10f, .rough = .7f});
    Mat nonskid = finish("deck_nonskid", {.rgb = {.030f, .033f, .036f}, .nir = .05f, .rough = .92f, .detail = D::AsphaltPaving, .bump = .05f,
                                          .scale = 60, .grime = {.075f, .066f, .052f}});
    Mat tread = finish("worn_aluminium_tread", {.rgb = {.165f, .168f, .168f}, .nir = .22f, .rough = .50f, .metal = .45f, .grime = {.12f, .105f, .085f}});
    Mat black = finish("black_fittings", {.rgb = {.014f, .014f, .016f}, .nir = .025f, .rough = .6f});
    Mat gasket = finish("window_gasket", {.rgb = {.012f, .012f, .013f}, .nir = .02f, .rough = .6f});
    Mat glass = finish("coated_cabin_glass", {.rgb = {.010f, .014f, .016f}, .nir = .03f, .rough = .06f, .coat = .35f, .grime = {.012f, .015f, .017f}});
    Mat steel = finish("weathered_steel", {.rgb = {.24f, .24f, .24f}, .nir = .27f, .rough = .42f, .metal = .75f});
    Mat scorched = finish("exhaust_steel", {.rgb = {.050f, .042f, .036f}, .nir = .09f, .rough = .65f, .metal = .3f});
    Mat blade = finish("propeller_composite", {.rgb = {.026f, .027f, .029f}, .nir = .04f, .rough = .42f, .coat = .2f});
    Mat white = finish("marking_white", {.rgb = {.62f, .62f, .60f}, .nir = .62f, .rough = .6f, .grime = {.36f, .34f, .30f}});
    Mat yellow = finish("marking_yellow", {.rgb = {.52f, .31f, .025f}, .nir = .6f, .rough = .6f, .grime = {.26f, .18f, .06f}});
    Mat red = finish("warning_red", {.rgb = {.34f, .022f, .016f}, .nir = .4f, .rough = .55f});
    Mat radome = finish("radome_gelcoat", {.rgb = {.40f, .41f, .41f}, .nir = .42f, .rough = .4f, .coat = .25f});
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat chain = finish("lashing_chain", {.rgb = {.10f, .085f, .07f}, .nir = .13f, .rough = .6f, .metal = .5f});

    Rigging lines{"Lashings and stays", chain, wires};

    struct Rim {
        Vec2 p, n;
    };
    static constexpr float bowR = 2.7f, sternR = 1.5f;
    static constexpr float girth = 4 * halfX + 4 * halfY - 4 * (bowR + sternR) + kPi * (bowR + sternR);
    // Counterclockwise walk round the raft edge from the middle of the starboard side.
    static Rim rim(float t) {
        float s = (t - std::floor(t)) * girth;
        const Vec2 dir[]{{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
        const float r[]{bowR, bowR, sternR, sternR};
        const float run[]{halfX - bowR, 2 * (halfY - bowR), 2 * halfX - bowR - sternR, 2 * (halfY - sternR), halfX - sternR};
        Vec2 p{0, -halfY};
        for (int i = 0; i < 5; i++) {
            Vec2 d = dir[i % 4], n{d.y, -d.x};
            if (s <= run[i] || i == 4) return {p + d * s, n};
            p += d * run[i];
            s -= run[i];
            float a = s / r[i];
            Vec2 c = p - n * r[i];
            if (a < kHalfPi) {
                Vec2 m = n * std::cos(a) + d * std::sin(a);
                return {c + m * r[i], m};
            }
            p = c + d * r[i];
            s -= kHalfPi * r[i];
        }
        return {};
    }
    static float clearance(float x, float y) { // Signed distance outside the raft edge
        Vec2 q{std::abs(x) - halfX + 2, std::abs(y) - halfY + 2};
        return std::hypot(std::max(q.x, 0.f), std::max(q.y, 0.f)) + std::min(std::max(q.x, q.y), 0.f) - 2;
    }
    Vec4 stained(Vec3 p, Vec3 shift) const {
        float touch = value_noise(Vec3{std::floor(p.x / 1.9f), std::floor(p.y / 2.3f), std::floor(p.z / .9f)} * 5.3f + shift) > .78f ? .07f : 0;
        Vec3 c = haze * (1 + .10f * fbm(p * Vec3{.6f, .6f, .9f} + shift, 4) - touch);
        // Runs below fasteners and seams, plus the salt haze every cushion craft sits in
        float streak = smoothstep(.30f, .75f, gradient_noise(Vec3{p.x * 4.2f, p.y * 4.2f, p.z * .25f} + shift));
        c = lerp(c, {.17f, .085f, .04f}, .5f * streak * (.25f + wear));
        float salt = smoothstep(.0f, .5f, fbm(p * 1.3f + shift, 3) + .35f - .22f * (p.z - 1.8f));
        c = lerp(c, {.27f, .27f, .25f}, .34f * salt * (.4f + wear));
        return Vec4(c, 1.12f * c.y);
    }

    void skirt() {
        const int fingers = 132, cols = fingers * 12;
        auto a = block("Finger skirt", cushion);
        const std::vector<Vec2> profile{{.22f, -.06f}, {.36f, .10f}, {.48f, .28f}, {.56f, .46f}, {.59f, .62f}, {.52f, .70f}, {.60f, .80f},
                                        {.67f, .94f}, {.68f, 1.08f}, {.62f, 1.22f}, {.48f, 1.35f}, {.28f, 1.44f}, {.02f, 1.48f}};
        std::vector<float> sag(fingers), splay(fingers);
        Rng rng(seed.child("fingers"));
        for (int i = 0; i < fingers; i++) {
            sag[i] = rng.range(-.05f, .05f);
            splay[i] = rng.normal(0, .028f) - (rng.chance(.05f) ? .10f : 0);
        }
        const int rows = 30;
        Vec3 shift = Rng(seed.child("skirt salt")).unit_sphere() * 17;
        a.sheet(cols, rows, rubber, [&](float u, float v) {
            float t = v * (profile.size() - 1), w = u * fingers;
            size_t i = std::min(size_t(t), profile.size() - 2);
            Vec2 q = profile[i] + (profile[i + 1] - profile[i]) * (t - float(i));
            int k = int(w) % fingers;
            float phase = 2 * (w - std::floor(w)) - 1, lobe = std::sqrt(std::max(0.f, 1 - phase * phase));
            Rim e = rim(u);
            float hang = 1 - smoothstep(.50f, .70f, q.y), low = saturate((.62f - q.y) / .68f);
            float d = q.x + hang * (.24f * (lobe - .72f)) + low * splay[k] * lobe;
            float z = q.y + low * (sag[k] + .05f * (1 - lobe));
            // The upper bag puckers at every finger attachment and quilts between its tie-backs
            float bag = smoothstep(.70f, .85f, q.y) * smoothstep(1.46f, 1.2f, q.y);
            Vec3 p{e.p.x, e.p.y, q.y};
            d += bag * (.022f * lobe + .05f * std::abs(std::sin(kPi * u * 33)) + .03f * gradient_noise(p * Vec3{1.1f, 1.1f, 2.6f} + shift));
            Vec2 o = e.p + e.n * d;
            return Vec3{o.x, o.y, z};
        }, {}, [&](Vec3 p) {
            float dust = saturate(.5f + .9f * fbm(p * Vec3{1.4f, 1.4f, 2.4f} + shift, 4));
            float dry = smoothstep(.05f, .55f, p.z + .2f * gradient_noise(p * 2.2f));
            Vec3 c = lerp({.007f, .007f, .008f}, lerp({.014f, .014f, .015f}, {.034f, .034f, .033f}, .55f * dust), dry);
            return Vec4(c, 1.4f * c.x + .008f);
        });
        auto f = block("Skirt clamp band", raft);
        auto band = [&](float o, float z0, float z1, Mat mat) {
            f.sheet(240, 1, mat, [&](float u, float v) {
                Rim e = rim(u);
                return Vec3{e.p.x + e.n.x * o, e.p.y + e.n.y * o, lerpf(z0, z1, v)};
            }, {});
        };
        band(.05f, 1.44f, 1.56f, steel);
        band(.0f, 1.52f, deckZ, paint);
        for (int i = 0; i < 200; i++) {
            Rim e = rim((i + .5f) / 200);
            f.box({e.p.x + e.n.x * .055f, e.p.y + e.n.y * .055f, 1.50f}, {.05f, .05f, .05f}, shade, .01f);
        }
    }

    void raftDeck() {
        auto a = block("Raft and cargo deck", raft);
        std::vector<Vec2> edge, inner;
        for (int i = 0; i < 96; i++) {
            Rim e = rim(i / 96.f);
            edge.push_back(e.p);
            inner.push_back(e.p - e.n * .16f);
        }
        a.plate(edge, .10f, paint, at(Z * (deckZ - .05f)));
        a.plate(inner, .02f, nonskid, at(Z * (deckZ + .012f)));
        // Extruded aluminium planking, polished in the wheel tracks and dull between them
        auto deck = block("Cargo planking", raft);
        const float x0 = -11.9f, x1 = 12.0f, z = deckZ + .07f;
        Vec3 shift = Rng(seed.child("deck wear")).unit_sphere() * 13;
        auto worn = [&](Vec3 p) {
            float y = std::abs(p.y), track = bell((y - 1.05f) / .42f) + .7f * bell((y - 2.75f) / .5f);
            float scuff = saturate(track * (.55f + .8f * fbm(p * Vec3{.35f, 2.2f, 1} + shift, 4)));
            float dirt = saturate(.45f + 1.1f * fbm(p * Vec3{.5f, .7f, 1} + shift * 2, 4));
            Vec3 c = lerp(Vec3{.060f, .064f, .066f}, Vec3{.029f, .030f, .031f}, scuff);
            c = lerp(c, {.088f, .083f, .073f}, .34f * dirt * (.4f + wear));
            float seam = bell((p.x / 2.4f - std::round(p.x / 2.4f)) * 2.4f / .05f);
            return Vec4(c * (1 - .5f * seam), 1.2f * c.x + .01f);
        };
        deck.sheet(200, 1, nonskid, [&](float u, float v) { return Vec3{lerpf(x0, x1, u), lerpf(-cargo, cargo, v), z}; }, Z, worn);
        deck.sheet(200, 64, nonskid, [&](float u, float v) { return Vec3{lerpf(x0, x1, u), lerpf(-cargo, cargo, v), z + .004f}; }, Z, worn);
        for (int i = 0; i <= 26; i++) {
            float y = lerpf(-cargo + .05f, cargo - .05f, i / 26.f);
            deck.sheet(200, 3, nonskid, [&](float u, float v) {
                const Vec2 rib[]{{-.035f, 0}, {-.022f, .035f}, {.022f, .035f}, {.035f, 0}};
                Vec2 q = rib[std::lround(v * 3)];
                return Vec3{lerpf(x0, x1, u), y + q.x, z + q.y};
            }, Z, [&](Vec3 p) { return worn(p) * 1.4f; });
        }
        // Recessed cloverleaf tie-downs
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 7; j++) {
                Vec3 p{lerpf(-10.6f, 10.8f, i / 9.f), -3.42f + 1.14f * j, z + .037f};
                a.lathe({{0, 0}, {.095f, 0}, {.095f, .006f}, {0, .006f}}, black, 16, at(p));
                for (int k = 0; k < 2; k++) a.box(p + Z * .008f, k ? Vec3{.17f, .022f, .012f} : Vec3{.022f, .17f, .012f}, steel, .003f);
            }
        for (float s : sides) { // Kerbs and the yellow drive lane limits
            a.box({0, s * (cargo + .05f), z + .06f}, {23.6f, .10f, .22f}, paint, .02f);
            for (int i = 0; i < 12; i++) a.as(livery).box({-10.8f + 1.96f * i, s * 3.86f, z + .040f}, {1.3f, .10f, .006f}, yellow, .002f);
        }
        // Lashing chains stowed along the kerb, some still hooked across the planking
        Rng rng(seed.child("lashings"));
        for (int i = 0; i < 9; i++) {
            float s = i % 2 ? 1.f : -1.f, x = -9.5f + 2.3f * i + rng.range(-.4f, .4f);
            lines.coil({x, s * 3.5f, z + .04f}, .05f, .16f, .014f, 2, seed.child("chain", i));
        }
    }

    // Machinery house between two stations; the outer face leans inboard.
    struct House {
        float x0, x1, top, side, lean = .30f;
        float outer(float z) const { return 6.12f - lean * (z - deckZ) / (top - deckZ); }
    };
    void house(Fab a, const House& h) {
        Vec3 shift = Rng(seed.child("house", int(h.x0 * 10) + (h.side > 0 ? 1000 : 0))).unit_sphere() * 29;
        auto tone = [&](Vec3 p) { return stained(p, shift); };
        float in = cargo + .14f;
        auto rect = [&](float z) {
            float o = h.outer(z), e = .05f * (z > deckZ);
            return std::array<Vec3, 4>{{{h.x0 + e, h.side * o, z}, {h.x1 - e, h.side * o, z}, {h.x1 - e, h.side * in, z}, {h.x0 + e, h.side * in, z}}};
        };
        auto lo = rect(deckZ), hi = rect(h.top);
        const Vec3 look[]{Y * h.side, X, Y * -h.side, -X};
        for (int i = 0; i < 4; i++) {
            int j = (i + 1) % 4;
            a.sheet(std::max(4, int(length(lo[j] - lo[i]) / .12f)), 18, plating,
                    [&](float u, float v) { return lerp(lerp(lo[i], lo[j], u), lerp(hi[i], hi[j], u), v); }, look[i], tone);
        }
        a.sheet(20, 14, plating, [&](float u, float v) { return lerp(lerp(hi[0], hi[1], u), lerp(hi[3], hi[2], u), v); }, Z, tone);
    }
    void grille(Fab a, const House& h, float x0, float x1, float z0, float z1) {
        float zm = .5f * (z0 + z1), xm = .5f * (x0 + x1);
        auto f = a.in(at({xm, h.side * h.outer(zm), zm}) * mirrored(h.side) * Mat4::rotation_x(std::atan(h.lean / (h.top - deckZ))));
        float w = x1 - x0, t = z1 - z0;
        f.box({0, .005f, 0}, {w, .03f, t}, black, .01f);
        for (float s : sides) {
            f.box({s * w * .5f, .03f, 0}, {.06f, .08f, t + .06f}, paint, .01f);
            f.box({0, .03f, s * t * .5f}, {w + .06f, .08f, .06f}, paint, .01f);
        }
        int n = int(t / .085f);
        for (int i = 1; i < n; i++) f.in(at({0, .035f, -.5f * t + t * i / n}) * Mat4::rotation_x(.6f)).box({}, {w - .05f, .075f, .014f}, paint, .004f);
        if (w > 1.3f) f.box({0, .055f, 0}, {.05f, .06f, t}, paint, .01f);
    }
    void hatch(Fab a, const House& h, float x, float z, float w, float t, bool latched = true) {
        auto f = a.in(at({x, h.side * h.outer(z), z}) * mirrored(h.side) * Mat4::rotation_x(std::atan(h.lean / (h.top - deckZ))));
        f.box({0, .005f, 0}, {w + .07f, .03f, t + .07f}, shade, .03f);
        f.box({0, .025f, 0}, {w, .05f, t}, paint, .03f);
        if (latched)
            for (float s : sides) {
                f.box({s * w * .38f, .055f, -.32f * t}, {.05f, .02f, .10f}, steel, .006f);
                f.box({s * w * .38f, .055f, .47f * t}, {.12f, .03f, .035f}, steel, .006f);
            }
    }
    void roofFan(Fab a, Vec3 p, float r) { // Lift-fan inlet: bellmouth, blades and a wire guard
        auto f = a.in(at(p));
        f.lathe({{r + .10f, 0}, {r + .10f, .14f}, {r + .06f, .20f}, {r, .18f}, {r - .03f, .02f}}, paint, 40);
        f.lathe({{r - .02f, .02f}, {0, .02f}}, black, 36, Mat4{});
        f.sheet(36, 1, black, [&](float u, float v) { return Vec3{std::cos(kTwoPi * u), std::sin(kTwoPi * u), 0} * (r * v) + Z * .03f; }, Z);
        for (int i = 0; i < 12; i++) f.in(Mat4::rotation_z(kTwoPi * i / 12) * at({.55f * r, 0, .07f}) * Mat4::rotation_x(.55f)).box({}, {.8f * r, .15f, .012f}, shade, .003f);
        f.lathe({{.18f * r, .04f}, {.18f * r, .15f}, {0, .18f}}, paint, 18);
        for (int i = 1; i <= 4; i++) f.ring(at(Z * .19f), r * i / 4.2f, .008f, steel, 32, 6);
        for (int i = 0; i < 4; i++) {
            Vec3 d{std::cos(kPi * i / 4), std::sin(kPi * i / 4), 0};
            f.rod(d * r + Z * .19f, d * -r + Z * .19f, .010f, steel, 6);
        }
    }

    void sideStructures() {
        for (float s : sides) {
            auto a = block("Side structures", houses);
            auto b = block("Side structure fittings", houses);
            const House lift{2.9f, 6.5f, 3.75f, s}, engine{-2.0f, 2.8f, 3.95f, s}, turbine{-5.6f, -2.1f, 4.15f, s}, gear{-9.0f, -5.7f, 3.75f, s};
            for (const House& h : {lift, engine, turbine, gear}) house(a, h);
            for (const House& h : {lift, engine, turbine, gear})
                for (float z : {deckZ + .06f, h.top - .03f}) b.beam({h.x0, s * (h.outer(z) + .01f), z}, {h.x1, s * (h.outer(z) + .01f), z}, .05f, .08f, paint);
            grille(b, engine, -1.6f, .3f, 2.35f, 3.55f);
            grille(b, engine, .7f, 2.4f, 2.35f, 3.55f);
            grille(b, turbine, -3.9f, -2.5f, 2.9f, 3.85f);
            hatch(b, lift, 3.7f, 2.75f, .8f, 1.35f);
            hatch(b, lift, 5.2f, 2.45f, 1.2f, .75f);
            hatch(b, turbine, -4.9f, 2.75f, .8f, 1.35f);
            hatch(b, turbine, -3.2f, 2.35f, 1.1f, .55f);
            hatch(b, gear, -6.6f, 2.75f, 1.2f, .95f);
            hatch(b, gear, -8.1f, 2.75f, 1.0f, .95f);
            for (float x : {5.7f, 3.8f, 1.4f, -.9f, -3.2f, -5.0f, -7.0f}) { // Inboard access doors facing the cargo deck
                b.box({x, s * (cargo + .125f), 2.85f}, {.95f, .04f, 1.45f}, shade, .04f);
                b.box({x, s * (cargo + .11f), 2.85f}, {.88f, .05f, 1.38f}, paint, .04f);
                b.box({x + .36f, s * (cargo + .075f), 2.85f}, {.04f, .03f, .18f}, steel, .008f);
            }
            roofFan(b, {4.05f, s * 5.0f, lift.top}, .72f);
            roofFan(b, {-6.65f, s * 5.0f, gear.top}, .66f);
            // Demister intakes on the engine house and paired gas-turbine uptakes behind them
            for (float x : {-.95f, .4f, 1.75f}) {
                b.box({x, s * 4.98f, engine.top + .17f}, {1.18f, 1.35f, .34f}, paint, .04f);
                b.box({x, s * 4.98f, engine.top + .345f}, {1.02f, 1.18f, .02f}, black, .005f);
                for (int i = 0; i < 9; i++) b.in(at({x - .44f + .11f * i, s * 4.98f, engine.top + .36f}) * Mat4::rotation_y(.6f)).box({}, {.07f, 1.16f, .012f}, paint, .003f);
            }
            for (float x : {-2.95f, -4.55f}) {
                auto e = b.in(at({x, s * 5.15f, turbine.top}) * mirrored(s) * Mat4::rotation_x(-.35f));
                e.box({0, 0, .26f}, {1.15f, .78f, .62f}, paint, .05f);
                e.box({0, 0, .60f}, {1.02f, .66f, .12f}, scorched, .03f);
                e.box({0, 0, .665f}, {.88f, .52f, .02f}, black, .004f);
                for (float y : {-.13f, .13f}) e.box({0, y, .66f}, {.9f, .02f, .06f}, scorched, .004f);
            }
            for (float x : {-8.4f, 6.1f}) b.lathe({{0, 0}, {.12f, 0}, {.12f, .22f}, {.2f, .25f}, {.2f, .34f}, {0, .38f}}, paint, 16, at({x, s * 4.6f, 3.74f}));
            // Side walkway stanchions with lifelines
            for (int i = 0; i < 9; i++) {
                float x = -8.6f + 1.86f * i;
                if (i < 8) for (float z : {.32f, .62f}) lines.line({x, s * 6.26f, deckZ + z}, {x + 1.86f, s * 6.26f, deckZ + z}, .008f, .03f);
                b.as(fittings).rod({x, s * 6.26f, deckZ}, {x, s * 6.26f, deckZ + .66f}, .018f, paint, 8);
            }
            auto l = block("Craft numbers", livery);
            std::string number = params.get_string("craft_number", "58");
            auto face = [&](const House& h, float x0, float z0, float lift) {
                return [=](Vec2 q) { return Vec3{x0 - s * q.x, s * (h.outer(z0 + q.y) + lift), z0 + q.y}; };
            };
            l.letters(number, .62f, .10f, white, face(gear, s > 0 ? -6.7f : -7.9f, 3.0f, .062f), Y * s);
            boxFrames(b, s);
        }
    }
    void boxFrames(Fab b, float s) { // Life raft canisters and fire points on the outer walkway
        for (float x : {1.7f, -7.4f})
            b.as(fittings).lathe({{0, -.42f}, {.18f, -.42f}, {.22f, -.35f}, {.22f, .35f}, {.18f, .42f}, {0, .42f}}, radome, 18,
                                 at({x, s * 6.02f, deckZ + .27f}) * Mat4::rotation_y(kHalfPi));
        b.as(fittings).box({-3.2f, s * 6.02f, deckZ + .16f}, {.7f, .24f, .28f}, red, .03f);
        for (float x : {10.6f, -11.3f}) b.as(fittings).bollard({x, s * 5.45f, deckZ + .02f}, .07f, .26f, .34f, steel);
    }

    void cabin(float x0, float x1, float y0, float y1, float top, bool command) {
        auto a = block("Cabins", cabins);
        const float z0 = deckZ, sill = command ? .56f : .52f, head = command ? .84f : .80f;
        auto ring = [&](float z, float t) {
            float rake = (command ? .75f : .5f) * t, in = .14f * t, c = .45f;
            return std::vector<Vec3>{{x0, y0 + in, z}, {x1 - rake - c, y0 + in, z}, {x1 - rake, y0 + in + c, z}, {x1 - rake, y1 - in - c, z}, {x1 - rake - c, y1 - in, z}, {x0, y1 - in, z}};
        };
        auto lo = ring(z0, 0), hi = ring(top, 1);
        std::vector<Vec4> flank, front{{.06f, .47f, sill, head}, {.53f, .94f, sill, head}}, corner{{.12f, .88f, sill, head}}, rear{{.55f, .85f, sill, head}};
        int n = command ? 3 : 2;
        for (int i = 0; i < n; i++) flank.push_back({(i + .10f) / n, (i + .90f) / n, sill, head});
        a.enclosure(lo, hi, {flank, corner, front, corner, flank, rear}, paint, glass, gasket, .06f);
        std::vector<Vec2> roof, brow;
        Vec2 mid{.5f * (x0 + x1 - .6f), .5f * (y0 + y1)};
        for (Vec3 p : hi) {
            roof.push_back({p.x, p.y});
            brow.push_back(mid + (Vec2{p.x, p.y} - mid) * 1.045f);
        }
        a.plate(brow, .07f, paint, at(Z * (top + .02f)));
        a.plate(roof, .03f, nonskid, at(Z * (top + .065f)));
        // Side door, grab rail and wipers
        float yd = y0 + y1 < 0 ? y1 : y0, s = y0 + y1 < 0 ? 1.f : -1.f, o = y0 + y1 < 0 ? y0 : y1;
        a.box({x0 + .62f, yd + s * .02f, z0 + .72f}, {.74f, .05f, 1.30f}, shade, .04f);
        a.box({x0 + .62f, yd + s * .04f, z0 + .72f}, {.68f, .05f, 1.24f}, paint, .04f);
        a.rod({x0 + .3f, o - s * .07f, z0 + 1.12f}, {x1 - .9f, o - s * .07f, z0 + 1.12f}, .02f, steel, 8);
        for (int i = 0; i < 2; i++) {
            Vec3 p = lerp(lerp(lo[2], lo[3], i ? .74f : .26f), lerp(hi[2], hi[3], i ? .74f : .26f), head + .03f);
            a.box(p + X * .05f, {.10f, .14f, .08f}, black, .02f);
            a.rod(p + X * .08f, p + Vec3{.08f + .30f * (command ? .75f : .5f), .20f, -.62f}, .012f, black, 6);
        }
        a.ladder({x0 - .06f, .5f * (y0 + y1) - s * .5f, z0}, {x0 - .06f, .5f * (y0 + y1) - s * .5f, top + .1f}, Y, .4f, steel, .018f);
        float zr = top + .08f;
        if (command) {
            // Radar mast, satellite dome, horn and searchlight over the control station
            Vec3 m{x0 + .75f, .5f * (y0 + y1), zr};
            for (float t : sides) a.rod(m + Vec3{-.35f, t * .45f, 0}, m + Z * 1.35f, .035f, paint, 10);
            a.rod(m + X * .5f, m + Z * 1.35f, .035f, paint, 10);
            a.lathe({{0, 0}, {.16f, 0}, {.16f, .22f}, {0, .25f}}, radome, 18, at(m + Z * 1.35f));
            a.in(at(m + Z * 1.66f) * Mat4::rotation_z(.7f)).box({}, {.11f, 1.75f, .11f}, radome, .045f);
            a.rod(m + Vec3{-.3f, 0, 1.0f}, m + Vec3{-.3f, 0, 2.75f}, .022f, paint, 8, .012f);
            a.ball(m + Vec3{-.3f, 0, 2.78f}, Vec3(.055f), radome, 12);
            a.lathe({{0, 0}, {.20f, 0}, {.27f, .12f}, {.27f, .26f}, {.18f, .40f}, {0, .45f}}, radome, 24, at({x1 - 1.55f, y0 + .55f, zr}));
            a.rod({x1 - 1.35f, y1 - .5f, zr}, {x1 - 1.35f, y1 - .5f, zr + .22f}, .03f, paint, 8);
            a.lathe({{0, -.14f}, {.12f, -.10f}, {.16f, .10f}, {.16f, .14f}, {0, .13f}}, steel, 20, at({x1 - 1.35f, y1 - .5f, zr + .34f}) * Mat4::rotation_y(kHalfPi));
        } else {
            a.lathe({{0, 0}, {.05f, 0}, {.05f, .5f}, {0, .5f}}, black, 10, at({x0 + .6f, .5f * (y0 + y1), zr}));
            a.box({x0 + .75f, .5f * (y0 + y1), zr + .56f}, {.65f, .13f, .16f}, black, .03f);
            a.rod({x0 + 1.05f, .5f * (y0 + y1), zr + .58f}, {x0 + 1.95f, .5f * (y0 + y1), zr + .60f}, .022f, black, 8);
        }
        for (float dx : {.2f, 1.25f}) lines.line({x0 + dx, o - (-s) * .25f, zr}, {x0 + dx - .35f, o + s * .15f, zr + 2.3f}, .009f);
        a.box({x1 - 1.5f, o - s * -.10f, top - .12f}, {.22f, .12f, .14f}, black, .02f);
        a.ball({x1 - 1.45f, o - s * .0f, top - .12f}, Vec3{.06f, .05f, .06f}, command ? lampGreen : lampRed, 12);
        // Forward identity on the raked cabin flank
        auto l = block("Cabin numbers", livery);
        l.letters("LCAC", .30f, .05f, white, [&](Vec2 q) {
            float z = z0 + .55f + q.y, in = .14f * (z - z0) / (top - z0);
            float x = o < 0 ? x0 + .55f + q.x : x0 + 1.65f - q.x;
            return Vec3{x, o - s * (.012f - in) , z};
        }, Y * -s);
    }

    void bowThruster(float s) {
        auto a = block("Bow thruster", thrusters).in(at({5.55f, s * 5.02f, 3.74f}) * Mat4::rotation_z(s * params.get_float("thruster_yaw", .30f)));
        a.lathe({{0, 0}, {.72f, 0}, {.72f, .10f}, {.60f, .14f}, {.60f, .26f}, {.50f, .28f}, {.47f, .5f}}, paint, 36);
        for (int i = 0; i < 20; i++) a.lathe({{.022f, 0}, {.022f, .03f}, {0, .03f}}, steel, 6, at({.66f * std::cos(kTwoPi * i / 20), .66f * std::sin(kTwoPi * i / 20), .10f}));
        // Mitred elbow sweeping from the turntable round to an aft-facing jet
        const float bend = .72f, r0 = .47f, r1 = .40f;
        a.sheet(32, 20, paint, [&](float u, float v) {
            float t = v * kHalfPi, r = lerpf(r0, r1, v), c = kTwoPi * u;
            Vec3 axis{-bend * (1 - std::cos(t)), 0, .5f + bend * std::sin(t)}, out{std::cos(t), 0, std::sin(t)};
            return axis + out * (r * std::cos(c)) + Y * (r * std::sin(c));
        }, {});
        for (float v : {.33f, .66f, 1.f}) {
            float t = v * kHalfPi, r = lerpf(r0, r1, v);
            a.ring(at({-bend * (1 - std::cos(t)), 0, .5f + bend * std::sin(t)}) * Mat4::rotation_y(-t), r + .005f, .022f, paint, 32, 6);
        }
        auto jet = a.in(at({-bend, 0, .5f + bend}) * Mat4::rotation_y(-kHalfPi));
        jet.lathe({{r1, 0}, {r1, .35f}, {.35f, .95f}, {.35f, 1.02f}, {.31f, 1.02f}, {.33f, .5f}}, paint, 32);
        jet.lathe({{.33f, .45f}, {0, .45f}}, black, 28);
        for (int i = -1; i <= 1; i++) jet.box({i * .15f, 0, .88f}, {.018f, 2 * std::sqrt(.33f * .33f - .0225f * i * i), .22f}, shade, .004f);
        jet.ring(at(Z * .94f), .355f, .018f, red, 32, 6);
        a.rod({.35f, .3f, .2f}, {-.35f, .36f, .95f}, .035f, steel, 10);
    }

    void propulsor(float s) {
        // Local frame: x up, y to port, z aft along the shaft.
        const Mat4 frame = at({propX, s * propY, propZ}) * Mat4::rotation_y(-kHalfPi);
        auto a = block("Ducted propeller", propulsors).in(frame);
        a.lathe({{bore + .06f, -.86f}, {bore + .15f, -.84f}, {bore + .22f, -.72f}, {bore + .245f, -.45f}, {bore + .22f, .0f}, {bore + .14f, .55f}, {bore + .05f, .86f}}, plating, 80);
        a.lathe({{bore + .05f, .86f}, {bore + .02f, .86f}}, shade, 80);
        a.lathe({{bore + .02f, .86f}, {bore, .3f}, {bore, -.3f}, {bore + .015f, -.62f}, {bore + .04f, -.78f}, {bore + .06f, -.86f}}, shade, 80);
        for (float z : {-.36f, .22f}) a.ring(at(Z * z), bore + .235f - .05f * (z > 0), .018f, paint, 80, 6);
        a.sheet(80, 1, red, [&](float u, float v) { // Plane-of-rotation warning band
            float r = bore + .247f - .010f * v;
            return Vec3{r * std::cos(kTwoPi * u), r * std::sin(kTwoPi * u), -.13f + .10f * v};
        }, {});
        a.lathe({{0, -.62f}, {.14f, -.56f}, {.25f, -.38f}, {.29f, -.18f}, {.29f, .10f}, {.26f, .5f}, {.12f, .85f}, {0, .92f}}, paint, 28);
        for (int i = 0; i < 7; i++) { // Swirl-recovery stators hold the hub in the duct
            auto v = a.in(Mat4::rotation_z(kTwoPi * (i + .5f) / 7) * at({.5f * (bore + .25f), 0, .42f}) * Mat4::rotation_x(.16f));
            v.box({}, {bore - .22f, .045f, .34f}, paint, .018f);
        }
        const float turn = params.get_float("prop_angle", .4f) + (s > 0 ? .3f : 0);
        for (int i = 0; i < 4; i++) {
            auto b = a.in(Mat4::rotation_z(turn + kTwoPi * i / 4));
            for (float face : sides)
                b.sheet(20, 16, blade, [&](float u, float v) {
                    float r = lerpf(.24f, bore - .03f, u), chord = lerpf(.30f, .44f, std::sin(kPi * std::min(1.f, .25f + .75f * u))) * (1 - .25f * std::pow(u, 8.f));
                    float pitch = lerpf(1.15f, .42f, std::sqrt(u)), c = v - .4f, thick = lerpf(.10f, .018f, u) * std::sqrt(std::max(0.f, v * (1 - v))) * (1.3f - .6f * v);
                    Vec2 q{c * chord, face * thick + .05f * chord * std::sin(kPi * v)};
                    return Vec3{r, -q.x * std::cos(pitch) - q.y * std::sin(pitch), -.08f - (-q.x * std::sin(pitch) + q.y * std::cos(pitch))};
                }, {0, 0, -face});
            b.box({bore - .10f, .0f, -.08f}, {.13f, .10f, .05f}, yellow, .01f);
        }
        // Pedestal, side braces and shaft fairing from the gear house
        auto w = block("Propulsor mount", propulsors);
        const float y = s * propY, foot = propZ - bore - .2f;
        w.box({propX, y, .5f * (foot + deckZ) + .06f}, {1.35f, 1.7f, foot - deckZ + .26f}, paint, .05f);
        for (float t : sides) {
            for (float x : {-.5f, .45f}) w.beam({propX + x, y + t * 1.55f, deckZ}, {propX + x * .8f, y + t * 1.72f, propZ - 1.05f}, .10f, .14f, paint, X);
        }
        w.lathe({{.0f, 0}, {.27f, 0}, {.27f, 1.1f}, {.20f, 1.35f}, {0, 1.35f}}, paint, 24, at({-8.55f, y, propZ}) * Mat4::rotation_y(-kHalfPi));
        w.beam({-8.8f, y, 3.7f}, {-8.8f, y, propZ}, .34f, .5f, paint, X);
        // Twin rudders on arms carried by the trailing rim
        const float deflect = params.get_float("rudder", .12f);
        for (float t : {-.78f, .78f}) {
            float h = 2 * std::sqrt(bore * bore - t * t) + .16f;
            for (float e : sides) {
                float z = propZ + e * .5f * h;
                w.beam({propX - .70f, y + t, z}, {propX - 1.62f, y + t, z}, .09f, .08f, paint);
            }
            auto r = w.in(at({propX - 1.34f, y + t, propZ}) * Mat4::rotation_z(deflect));
            for (float face : sides)
                r.sheet(14, 1, plating, [&](float u, float v) {
                    float thick = .13f * (1.48f * std::sqrt(u) - .63f * u - 1.76f * u * u + 1.42f * u * u * u - .51f * u * u * u * u);
                    return Vec3{.24f - .92f * u, face * (thick + .002f), (v - .5f) * (h - .14f)};
                }, {0, face, 0});
            for (float e : sides) r.box({-.17f, 0, e * .5f * (h - .14f)}, {.88f, .10f, .03f}, paint, .012f);
            r.rod({0, 0, -.5f * h - .06f}, {0, 0, .5f * h + .06f}, .035f, steel, 10);
        }
        w.rod({propX - 1.75f, y - .72f, propZ - 1.7f}, {propX - 1.75f, y + .84f, propZ - 1.7f}, .025f, steel, 8);
        w.lathe({{0, 0}, {.05f, 0}, {.05f, .10f}, {0, .12f}}, lampRed, 10, at({propX, y, propZ + bore + .24f}));
    }

    // Ramp hinged on the raft edge; `raise` is the angle above the horizontal.
    void ramp(float hingeX, float dir, float width, float reach, float raise) {
        auto a = block("Ramps", ramps).in(at({hingeX, 0, deckZ + .10f}) * mirroredX(dir) * Mat4::rotation_y(-raise));
        a.box({reach * .5f, 0, -.09f}, {reach, width, .06f}, paint, .015f);
        int ribs = int(width / .62f);
        for (int i = 0; i <= ribs; i++) a.box({reach * .5f, lerpf(-.5f, .5f, float(i) / ribs) * (width - .10f), -.20f}, {reach - .06f, .075f, .20f}, paint, .012f);
        for (int i = 0; i <= 4; i++) a.box({lerpf(.06f, reach - .06f, i / 4.f), 0, -.20f}, {.075f, width - .02f, .19f}, paint, .012f);
        a.box({reach * .5f, 0, -.045f}, {reach - .1f, width - .16f, .03f}, nonskid, .006f);
        int cleats = int(reach / .24f);
        for (int i = 0; i < cleats; i++)
            for (float s : sides) a.box({.18f + .24f * i, s * width * .27f, -.02f}, {.045f, width * .36f, .045f}, tread, .01f);
        for (float s : sides) {
            a.box({reach * .5f, s * (width * .5f - .05f), .03f}, {reach - .1f, .08f, .20f}, paint, .015f);
            a.box({reach + .10f, s * width * .27f, -.09f}, {.32f, width * .42f, .045f}, tread, .015f); // Hinged toe flaps
        }
        for (int i = 0; i <= 6; i++) a.rod({0, lerpf(-.48f, .48f, i / 6.f) * width - .14f, -.1f}, {0, lerpf(-.48f, .48f, i / 6.f) * width + .14f, -.1f}, .065f, steel, 12);
        auto w = block("Ramp hoists", ramps);
        for (float s : sides) {
            Vec3 top = Vec3{hingeX, s * (width * .5f - .02f), deckZ + .10f} + Vec3{dir * std::cos(raise), 0, std::sin(raise)} * (reach * .72f);
            Vec3 base{hingeX - dir * 1.55f, s * (width * .5f + .10f), deckZ + .22f};
            w.box(base - Z * .08f, {.42f, .26f, .26f}, paint, .03f);
            w.rod(base, lerp(base, top, .56f), .062f, paint, 14);
            w.rod(lerp(base, top, .54f), top, .034f, steel, 12);
        }
    }
    static Mat4 mirroredX(float dir) { return Mat4::rotation_z(dir > 0 ? 0 : kPi); }

    void build() {
        skirt();
        raftDeck();
        sideStructures();
        cabin(6.95f, 10.55f, -6.15f, -4.12f, 5.0f, true);
        cabin(6.95f, 9.75f, 4.25f, 6.12f, 3.95f, false);
        for (float s : sides) {
            bowThruster(s);
            propulsor(s);
        }
        ramp(11.95f, 1, 7.9f, 3.0f, params.get_float("bow_ramp", 1.02f));
        ramp(-11.95f, -1, 3.9f, 2.3f, params.get_float("stern_ramp", 1.12f));
        out.curves.push_back(std::move(lines.set));
        launch(93000, 14, 2.6f);
        if (params.get_float("water_plane", 1) <= 0) return;

        const float pace = params.get_float("speed", .7f), cell = .20f;
        auto rise = [&](float x, float y) { // The cushion presses a shallow dish into the sea
            float d = clearance(x, y);
            float bow = .22f * bell((d - 1.3f) / .9f) * smoothstep(4, 13, x);
            float train = x < -13 ? .13f * std::sin((x + 13) * 1.15f) * bell(y / (7.5f - .10f * (x + 13))) * std::exp((x + 13) / 14) : 0;
            return -.14f * smoothstep(.8f, -.8f, d) + pace * (bow + train);
        };
        auto wash = [&](float x, float y) {
            float d = std::max(0.f, clearance(x, y) - .5f), s = -12.8f - x;
            float trail = s > 0 ? 1.0f * std::exp(-s / 15) * bell(y / (6.9f + .13f * s)) : 0;
            float edges = s > 0 ? .8f * std::exp(-s / 22) * bell((std::abs(y) - 7.2f - .16f * s) / 1.1f) : 0;
            return std::max(pace * 1.45f * (trail + edges), 1.25f * std::exp(-d / 1.25f));
        };
        sea({{.0065f, .0190f, .0185f}, {.10f, .30f, .28f}, 26, 18, cell, .30f + .4f * saturate(env.wind_damage), 2.7f}, rise, wash);
        foam({-46, -15}, {19, 15}, .15f, cell, .85f, rise, [&](float x, float y) {
            float d = std::max(0.f, clearance(x, y) - .55f), drift = 1 + .5f * gradient_noise({x * .35f, y * .35f, 8});
            return clearance(x, y) < -.6f ? 0.f : std::max(.80f * wash(x, y), 1.25f * std::exp(-d / (1.15f * drift)));
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "amphibious_hovercraft_lcac";
    out.category = "vehicle.defense";
    Hovercraft{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("amphibious_hovercraft_lcac", "vehicle.defense",
                    "26 m air-cushion landing craft with finger skirt, open cargo deck, loading ramps and shrouded propellers", generate)
