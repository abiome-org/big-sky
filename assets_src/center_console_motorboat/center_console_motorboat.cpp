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

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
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
        m.coat_roughness = .09f + .1f * wear;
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
        Vec3 albedo, clarity;    // Volume reflectance and transmittance per metre
        float halfLength, halfBeam; // Finely tessellated zone around the hull
        float chop;              // Significant wave height, metres
        float heading;           // Wave travel direction, radians
    };
    // Tensor grid with fine cells beside the hull and geometric growth to the horizon.
    // Each wave train fades out where the local cell can no longer carry it.
    void sea(const Sea& s) {
        if (params.get_float("water_plane", 1) <= 0) return;
        PartId part = out.register_part("Open water", "water.surface");
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = out.asset_name + "_water";
        m.reflectance = Spectrum12::from_rgb_and_nir(s.albedo, .004f);
        m.transmittance = Spectrum12::from_rgb_and_nir(s.clarity, .02f);
        m.bump_scale = 2.6f;
        m.bump_strength = .085f + .05f * saturate(s.chop * 3);
        Mat mat = out.custom_materials.register_material(m);

        auto axis = [](float fine) {
            std::vector<float> v{0};
            float step = .21f;
            while (v.back() < 4200) {
                v.push_back(v.back() + step);
                if (v.back() > fine) step *= 1.12f;
            }
            std::vector<float> all;
            for (size_t i = v.size(); i-- > 1;) all.push_back(-v[i]);
            all.insert(all.end(), v.begin(), v.end());
            return all;
        };
        auto xs = axis(s.halfLength), ys = axis(s.halfBeam);
        struct Train {
            Vec2 k;
            float length, height, phase;
        };
        std::vector<Train> trains;
        Rng rng(seed.child("sea"));
        for (int i = 0; i < 11; i++) {
            float span = 11.f * std::pow(.73f, float(i)) * rng.range(.9f, 1.1f);
            float dir = s.heading + rng.normal(0, .48f);
            float height = s.chop * .3f * std::pow(span / 11.f, .6f);
            float phase = rng.range(0, kTwoPi);
            trains.push_back({Vec2{std::cos(dir), std::sin(dir)} * (kTwoPi / span), span, height, phase});
        }
        // Summer plankton greens the water column; winter water runs clearer and bluer.
        float bloom = 1 - 2 * std::abs(saturate(env.season) - .5f);
        Vec3 body = s.albedo * lerp(Vec3{.8f, .74f, 1.06f}, Vec3{1.f, 1.03f, .99f}, bloom);
        const Vec2 wind{std::cos(s.heading), std::sin(s.heading)};
        auto near = [](float cell) { return 1 - smoothstep(.25f, 1.1f, cell); };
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
                float gust = .75f + .8f * gradient_noise(p * .043f);
                float warp = 2.6f * gradient_noise(p * .061f + Vec3{3, 7, 1});
                for (const auto& t : trains) {
                    float carry = 1 - smoothstep(.16f, .42f, cell / t.length);
                    if (carry <= 0) continue;
                    float a = t.k.x * p.x + t.k.y * p.y + t.phase + warp * (1 + 2 / t.length);
                    // Sharpened crests and flat troughs.
                    p.z += carry * gust * t.height * (std::exp(std::sin(a) - 1) * 1.6f - .74f);
                }
                w.positions.push_back(p);
                // Wind-drawn slicks, drifting turbidity and brighter upwelling through the crests.
                Vec3 q{p.x * wind.x + p.y * wind.y, p.y * wind.x - p.x * wind.y, 0};
                float tone = 1 + .38f * fbm(Vec3{q.x * .021f, q.y * .075f, 4}, 4) + .3f * gradient_noise(Vec3{q.x * .9f, q.y * .45f, 2}) * near(cell) +
                             .45f * clampf(p.z / std::max(.02f, s.chop), -.7f, .9f);
                w.vertex_albedo.emplace_back(body * std::max(.3f, tone), .004f);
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
};

// Deep-V center console, 8.2 m overall and 2.6 m beam, twin outboards on an integrated bracket.
struct CenterConsole : Yard {
    static constexpr float beam = 1.3f, sole = .42f, castX = 1.62f, castZ = .86f, topZ = 2.72f;

    PartId shell = out.register_part("Fiberglass hull", "vessel.hull");
    PartId liner = out.register_part("Deck liner and gunwales", "vessel.deck");
    PartId console = out.register_part("Helm console", "vessel.superstructure");
    PartId window = out.register_part("Windscreen", "vessel.glass");
    PartId seats = out.register_part("Leaning post and cushions", "vessel.seating");
    PartId ttop = out.register_part("T-top frame and canvas", "vessel.canopy");
    PartId engine = out.register_part("Outboard engines", "vessel.propulsion");
    PartId tackle = out.register_part("Rods and tackle", "vessel.fishing_gear");
    PartId fit = out.register_part("Rails and hardware", "vessel.fittings");
    PartId wires = out.register_part("Hoses and lines", "vessel.rigging");

    Vec3 accent = clamp({params.get_float("paint_r", .235f), params.get_float("paint_g", .5f), params.get_float("paint_b", .425f)}, 0, 1);
    Mat white = finish("gelcoat_white", {.rgb = {.66f, .665f, .65f}, .nir = .66f, .rough = .19f, .coat = .78f, .grime = {.45f, .4f, .29f}});
    Mat foam = finish("gelcoat_seafoam", {.rgb = accent, .nir = .47f, .rough = .19f, .coat = .78f, .grime = accent * .7f});
    Mat moulded = finish("liner_gelcoat", {.rgb = {.55f, .555f, .54f}, .nir = .57f, .rough = .34f, .coat = .4f, .grime = {.35f, .31f, .23f}});
    Mat nonskid = finish("diamond_nonskid", {.rgb = {.3f, .305f, .295f}, .nir = .33f, .rough = .78f, .detail = D::MembraneRoof,
                                             .bump = .012f, .scale = 95, .grime = {.19f, .165f, .125f}});
    Mat vinyl = finish("marine_vinyl", {.rgb = {.51f, .5f, .465f}, .nir = .56f, .rough = .46f, .coat = .2f, .grime = {.3f, .265f, .2f}});
    Mat piping = finish("vinyl_navy", {.rgb = {.012f, .026f, .07f}, .nir = .16f, .rough = .5f, .coat = .15f});
    Mat canvas = finish("acrylic_canvas_navy", {.rgb = {.0095f, .021f, .062f}, .nir = .22f, .rough = .93f, .detail = D::StuccoTrowel,
                                                .bump = .01f, .scale = 70, .grime = {.03f, .037f, .06f}});
    Mat rubber = finish("rub_rail", {.rgb = {.015f, .015f, .016f}, .nir = .026f, .rough = .55f, .coat = .08f});
    Mat black = finish("black_abs", {.rgb = {.013f, .013f, .014f}, .nir = .022f, .rough = .38f, .coat = .25f});
    Mat screen = finish("chartplotter_glass", {.rgb = {.006f, .008f, .011f}, .nir = .01f, .rough = .06f, .coat = .95f});
    Mat alloy = finish("anodized_tube", {.rgb = {.56f, .57f, .575f}, .nir = .54f, .rough = .3f, .metal = .78f});
    Mat stainless = finish("polished_stainless", {.rgb = {.55f, .555f, .55f}, .nir = .56f, .rough = .18f, .metal = .95f});
    Mat cowl = finish("cowl_graphite", {.rgb = {.017f, .019f, .022f}, .nir = .03f, .rough = .2f, .coat = .85f});
    Mat leg = finish("outboard_satin_black", {.rgb = {.02f, .021f, .023f}, .nir = .035f, .rough = .42f, .coat = .3f});
    Mat silver = finish("cowl_silver", {.rgb = {.43f, .45f, .46f}, .nir = .44f, .rough = .28f, .metal = .3f, .coat = .6f});
    Mat glass = glazing("windscreen_acrylic", {.86f, .9f, .9f}, .85f);
    Mat gold = finish("reel_gold", {.rgb = {.5f, .29f, .06f}, .nir = .55f, .rough = .26f, .metal = .85f});
    Mat cork = finish("rod_grip", {.rgb = {.03f, .028f, .026f}, .nir = .06f, .rough = .9f});
    Mat blank = finish("rod_blank", {.rgb = {.06f, .02f, .014f}, .nir = .1f, .rough = .25f, .coat = .6f});
    Mat braid = finish("dock_line", {.rgb = {.03f, .07f, .19f}, .nir = .3f, .rough = .9f});
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat lens = finish("led_lens", {.rgb = {.65f, .67f, .66f}, .nir = .6f, .rough = .12f, .metal = .3f, .coat = .8f});

    Rigging hose{"Engine rigging hoses", black, wires};
    Rigging line{"Dock and fishing lines", braid, wires};

    static float sq(float x) { return x * x; }
    float sheer(float x) const { return .93f + .5f * std::pow(saturate((x + 2.6f) / 6.8f), 1.7f); }
    float keel(float x) const { return -.46f + .05f * saturate(x / 3); }
    float aft(float z) const { return -3.62f - .16f * z; }
    float stem(float z) const { return z > 0 ? 3.42f + .52f * z : 3.42f + .3f * z - 2.2f * z * z; }
    float chineZ(float x) const { return .015f + .74f * std::pow(saturate((x + .6f) / 4.6f), 2.1f); }
    float half(float x, float z) const {
        float s = saturate((x + 1.1f) / (stem(z) + 1.1f)), top = sheer(x), zc = std::min(chineZ(x), top - .15f);
        float yc = beam * .845f * (1 - std::pow(s, 1.9f)), yd = beam * (1 - std::pow(s, 3.1f)) * (1 - .035f * saturate((-1 - x) / 3));
        if (z < zc) {
            float t = saturate((z - keel(x)) / (zc - keel(x)));
            // Lifting strakes step the bottom between keel and chine.
            float strake = .012f * (smoothstep(.3f, .33f, t) - smoothstep(.33f, .44f, t) + smoothstep(.62f, .65f, t) - smoothstep(.65f, .76f, t));
            return yc * std::pow(t, .94f) + strake * (1 - s) + .012f;
        }
        float t = saturate((z - zc) / (top - zc));
        float chineFlat = .035f * (1 - smoothstep(0, .06f, t)) * (1 - s);
        return lerpf(yc, yd, std::pow(t, lerpf(.75f, 1.75f, s))) + chineFlat + .012f;
    }

    void hullShell() {
        auto rail = [&](float x) { return sheer(x); };
        auto keelLine = [&](float x) { return keel(x); };
        for (float s : sides) {
            Vec3 toward{0, s, 0}, o = Rng(seed.child("patina", s > 0)).unit_sphere() * 15;
            auto coat = [&](Vec3 base) {
                return [=, this](Vec3 p) {
                    float scum = smoothstep(.3f, .04f, p.z + .05f * gradient_noise(p * Vec3{6, 1, 9} + o));
                    float run = smoothstep(.3f, .75f, gradient_noise(p * Vec3{8, 1, .8f} + o));
                    Vec3 c = base * (1 + .03f * gradient_noise(p * 1.4f + o));
                    c = lerp(c, {.36f, .3f, .17f}, wear * (.45f * scum + .08f * run));
                    return Vec4(c, .35f * c.x + .65f * c.y);
                };
            };
            auto a = block("Hull", shell);
            auto split = [&](float x) { return std::max(.1f, chineZ(x) + .015f); };
            auto upper = [&](float x) { return sheer(x) - .15f; };
            a.sheet(160, 34, white, [&](float u, float v) { return skin(*this, u, v, keelLine, [&](float x) { return chineZ(x); }, s); }, toward, coat({.63f, .635f, .62f}));
            a.sheet(160, 7, white, [&](float u, float v) { return skin(*this, u, v, [&](float x) { return chineZ(x); }, split, s); }, toward, coat({.63f, .635f, .62f}));
            a.sheet(200, 34, foam, [&](float u, float v) { return skin(*this, u, v, split, upper, s); }, toward, coat(accent));
            a.sheet(200, 6, white, [&](float u, float v) { return skin(*this, u, v, upper, rail, s); }, toward, coat({.66f, .665f, .65f}));
            a.sheet(20, 22, white, [&](float u, float v) {
                float z = lerpf(keel(-3.6f), sheer(-3.7f) - .22f * (1 - smoothstep(.55f, .75f, u)), v), x = aft(z);
                return Vec3{x, s * u * half(x, z), z};
            }, -X, coat({.65f, .655f, .64f}));
            auto b = block("Rub rail and stripe", shell);
            b.sheet(180, 8, rubber, [&](float u, float v) {
                float w = (v - .5f) * kPi;
                return skin(*this, u, 1, rail, rail, s) + Vec3{0, s * (.034f * std::cos(w) - .004f), .034f * std::sin(w) - .035f};
            }, toward);
            b.sheet(180, 4, stainless, [&](float u, float v) {
                float w = (v - .5f) * kPi;
                return skin(*this, u, 1, rail, rail, s) + Vec3{0, s * (.026f + .012f * std::cos(w)), .011f * std::sin(w) - .035f};
            }, toward);
            b.sheet(170, 1, piping, [&](float u, float v) {
                auto z = [&](float x) { return upper(x) - .008f + .022f * (v - .5f); };
                return skin(*this, lerpf(.01f, .985f, u), 0, z, z, s) + toward * .002f;
            }, toward);
            auto numbers = [&](Vec2 q) {
                float x = (s > 0 ? 2.72f : 1.5f) - s * q.x, z = .77f + q.y + .06f * (x - 1.5f);
                return Vec3{x, s * (half(x, z) + .003f), z};
            };
            b.letters("CB 4172", .165f, .026f, piping, numbers, toward);
            // Through-hulls and a boarding eye.
            for (float x : {-2.9f, -2.5f, -1.f}) b.as(fit).lathe({{.028f, 0}, {.028f, .008f}, {.016f, .008f}, {0, .001f}}, stainless, 16, at({x, s * half(x, .3f), .3f}) * Mat4::rotation_x(s * -kHalfPi));
        }
        auto e = block("Bow eye", fit);
        e.ring(at({stem(.62f) + .035f, 0, .62f}) * Mat4::rotation_x(kHalfPi), .04f, .009f, stainless, 20, 8);
    }

    void deckLiner() {
        auto a = block("Deck liner", liner);
        const float cap = .2f;
        // The flare narrows quickly below the sheer; keep the liner within the shell.
        auto inside = [&](float x, float z) { return std::max(0.f, half(x, std::min(z, sheer(x))) - .035f); };
        auto rail = [&](float x) { return sheer(x); };
        for (float s : sides) {
            a.sheet(150, 8, moulded, [&](float u, float v) {
                Vec3 p = skin(*this, u, 1, rail, rail, s, lerpf(0, cap, v));
                return p + Z * (.022f * std::sin(kPi * std::min(1.f, .15f + v)));
            }, Z);
            // Coaming face with a padded bolster.
            a.sheet(130, 6, moulded, [&](float u, float v) {
                Vec3 p = skin(*this, u, 1, rail, rail, s, cap);
                // Ahead of the casting deck the face follows the raked stem upward.
                float deck = std::max(p.x > castX ? castZ : sole, (p.x + .1f - stem(0)) / .52f);
                p.z = lerpf(std::min(deck, p.z) - .02f, p.z + .01f, v);
                p.y = s * std::min(std::abs(p.y) + .035f * (1 - v), inside(p.x, p.z));
                return p;
            }, Y * -s);
            a.as(seats).sheet(46, 8, vinyl, [&](float u, float v) {
                float x = lerpf(-2.9f, 1.3f, u), w = kPi * (v - .5f), ends = std::pow(saturate(8 * std::min(u, 1 - u)), .4f);
                return Vec3{x, s * (half(x, sheer(x)) - cap - .045f * std::cos(w) * ends), sheer(x) - .1f + .075f * std::sin(w) * ends};
            }, Y * -s);
            // Flush gunwale hardware: rod holders, cleats.
            for (float x : {-2.75f, -1.35f, .65f}) {
                Vec3 p{x, s * (half(x, sheer(x)) - .1f), sheer(x) + .022f};
                a.as(fit).lathe({{.045f, 0}, {.043f, .008f}, {.026f, .006f}, {.024f, -.02f}, {0, -.02f}}, stainless, 20, at(p) * Mat4::rotation_y(-.25f));
            }
            for (float x : {-3.25f, -.2f, 3.05f}) {
                Vec3 p{x, s * std::max(.1f, half(x, sheer(x)) - .1f), sheer(x) + .035f};
                a.as(fit).box(p, {.07f, .026f, .035f}, stainless, .008f);
                a.as(fit).pipe({p + Vec3{-.1f, 0, .02f}, p + Vec3{-.04f, 0, .022f}, p + Vec3{.04f, 0, .022f}, p + Vec3{.1f, 0, .02f}}, .0105f, stainless, 8, 3);
            }
            // Low stainless bow rail.
            std::vector<Vec3> bow;
            for (int i = 0; i <= 9; i++) {
                float x = lerpf(1.55f, 3.92f, i / 9.f), lift = .15f * std::pow(std::sin(kPi * std::min(1.f, .06f + i / 9.f * .62f)), .6f);
                Vec3 p{x, s * std::max(.07f, half(x, sheer(x)) - .1f), sheer(x) + .02f};
                bow.push_back(p + Z * (i ? lift : 0.f));
                if (i > 1 && i % 2 == 0) a.as(fit).rod(p, p + Z * lift, .009f, stainless, 8);
            }
            a.as(fit).pipe(bow, .0125f, stainless, 10, 3);
            a.as(fit).box({3.72f, s * .19f, sheer(3.7f) + .05f}, {.08f, .035f, .04f}, s > 0 ? lampRed : lampGreen, .012f);
        }
        auto inner = [&](float x, float z) { return std::min(inside(x, z), std::max(0.f, half(x, sheer(x)) - cap + .04f)); };
        a.sheet(80, 30, nonskid, [&](float u, float v) {
            float x = lerpf(-3.1f, castX, u);
            return Vec3{x, (2 * v - 1) * inner(x, sole), sole};
        }, Z);
        a.sheet(50, 24, nonskid, [&](float u, float v) {
            float x = lerpf(castX, 3.66f, u);
            return Vec3{x, (2 * v - 1) * inner(x, castZ), castZ};
        }, Z);
        a.sheet(16, 5, moulded, [&](float u, float v) { 
            float z = lerpf(sole, castZ, v);
            return Vec3{castX, (2 * u - 1) * inner(castX, z), z};
        }, -X);
        a.box({castX - .012f, 0, .64f}, {.03f, .62f, .3f}, moulded, .012f);
        a.as(fit).box({castX - .035f, 0, .74f}, {.012f, .1f, .035f}, stainless, .004f);
        // Foredeck cap and anchor locker lid.
        a.sheet(16, 12, moulded, [&](float u, float v) {
            float x = lerpf(3.5f, 4.06f, u);
            return Vec3{x, (2 * v - 1) * std::max(0.f, half(x, sheer(x)) - .01f), sheer(x) + .018f};
        }, Z);
        a.box({3.62f, 0, sheer(3.6f) + .024f}, {.3f, .3f, .018f}, white, .008f);
        // Sole hatches with gasket shadow lines.
        for (auto [x, y, l, w] : {std::tuple{.88f, 0.f, .7f, .62f}, {-2.15f, .34f, .62f, .46f}, {-2.15f, -.34f, .62f, .46f}, {2.35f, 0.f, .46f, .4f}}) {
            float z = x > castX ? castZ : sole;
            a.box({x, y, z + .001f}, {l + .03f, w + .03f, .008f}, black, .002f);
            a.box({x, y, z + .006f}, {l, w, .014f}, moulded, .006f);
            a.box({x, y, z + .009f}, {l - .08f, w - .08f, .012f}, nonskid, .003f);
            a.as(fit).lathe({{0, 0}, {.032f, 0}, {.032f, .006f}, {0, .006f}}, stainless, 16, at({x - .4f * l, y, z + .013f}));
        }
        // Transom bench, livewell and cutting board across the stern.
        a.box({-3.2f, 0, .66f}, {.44f, 2.02f, .5f}, moulded, .05f);
        a.as(seats).box({-3.18f, -.15f, .94f}, {.38f, 1.2f, .09f}, vinyl, .035f);
        a.box({-3.2f, .76f, .925f}, {.32f, .4f, .03f}, white, .012f);
        a.box({-3.2f, .76f, .945f}, {.26f, .32f, .012f}, screen, .005f);
        // Splashwell and engine bracket platform.
        a.box({-3.58f, 0, .74f}, {.34f, 2.1f, .12f}, moulded, .03f);
        for (float s : sides) {
            a.box({-3.96f, s * .93f, .3f}, {.62f, .5f, .13f}, white, .045f);
            a.box({-3.96f, s * .93f, .368f}, {.52f, .4f, .012f}, nonskid, .004f);
        }
        a.box({-3.88f, 0, .17f}, {.5f, 1.25f, .56f}, white, .06f);
        a.as(fit).pipe({{-3.7f, .99f, .9f}, {-3.74f, .99f, 1.14f}, {-3.74f, .78f, 1.14f}, {-3.7f, .78f, .9f}}, .0115f, stainless, 10, 5);
        line.coil({2.9f, .14f, castZ + .015f}, .05f, .17f, .008f, 4, seed.child("bow line"));
        line.coil({-2.82f, -.8f, sole + .012f}, .05f, .16f, .008f, 3, seed.child("stern line"));
    }

    // Upholstered pad: plump top rolling down to a stitched welt.
    template <class F> void pad(Fab a, F plan, float z, float thick, Mat top) {
        a.sheet(40, 24, top, [&](float u, float v) {
            float e = std::min({u, v, 1 - u, 1 - v});
            Vec2 p = plan(u, v);
            float crown = std::pow(saturate(e / .13f), .38f);
            return Vec3{p.x, p.y, z + thick * (crown + .06f * std::sin(kPi * u) * std::sin(kPi * v))};
        }, Z);
    }

    void bowCushions() {
        auto a = block("Casting deck cushions", seats);
        for (float s : sides) {
            pad(a, [&](float u, float v) {
                float x = lerpf(castX + .05f, 2.98f, u), hi = std::min(half(x, sheer(x)) - .24f, half(x, castZ) - .07f), lo = std::min(lerpf(.36f, .23f, u), .8f * hi);
                return Vec2{x, s * lerpf(lo, hi, v)};
            }, castZ + .004f, .095f, vinyl);
            std::vector<Vec3> welt;
            for (int i = 0; i <= 14; i++) {
                float x = lerpf(castX + .08f, 2.95f, i / 14.f);
                float hi = std::min(half(x, sheer(x)) - .24f, half(x, castZ) - .07f);
                welt.push_back({x, s * (std::min(lerpf(.36f, .23f, i / 14.f), .8f * hi) - .003f), castZ + .035f});
            }
            a.pipe(welt, .009f, piping, 6, 2);
            // Backrest bolsters stood against the coaming.
            a.sheet(30, 10, vinyl, [&](float u, float v) {
                float x = lerpf(1.8f, 2.85f, u), w = kPi * (v - .5f), ends = std::pow(saturate(7 * std::min(u, 1 - u)), .45f);
                return Vec3{x, s * (half(x, sheer(x)) - .19f - .085f * std::cos(w) * ends), castZ + .23f + .13f * std::sin(w) * ends};
            }, Y * -s);
        }
        pad(a, [&](float u, float v) {
            float x = lerpf(3.02f, 3.42f, u);
            return Vec2{x, (2 * v - 1) * std::max(.05f, std::min(half(x, sheer(x)) - .23f, half(x, castZ) - .07f))};
        }, castZ + .004f, .095f, vinyl);
    }

    void helm() {
        auto a = block("Console", console);
        // Side profile in (x, z): raked front, brow, sloped dash facing aft.
        const std::vector<Vec2> outline{{-.52f, sole - .01f}, {.42f, sole - .01f}, {.3f, 1.34f}, {.02f, 1.5f}, {-.22f, 1.49f}, {-.6f, 1.2f}, {-.56f, 1.12f}};
        a.plate(outline, .88f, moulded, Mat4::from_basis(X, Z, -Y, {}));
        for (float s : sides) {
            // Rounded side shells soften the slab and carry a door to port.
            a.sheet(16, 16, moulded, [&](float u, float v) {
                float z = lerpf(sole, 1.42f, v), x0 = lerpf(-.52f, -.55f, v), x1 = lerpf(.41f, .28f, v), e = 2 * u - 1;
                return Vec3{lerpf(x0, x1, u), s * (.44f + .045f * std::pow(1 - std::pow(std::abs(e), 6.f), .5f) * std::pow(saturate(6 * std::min(v, 1.02f - v)), .5f)), z};
            }, Y * s);
            a.as(fit).pipe({{.12f, s * .5f, 1.0f}, {.12f, s * .545f, 1.03f}, {.09f, s * .545f, 1.3f}, {.08f, s * .5f, 1.33f}}, .011f, stainless, 10, 4);
        }
        a.box({-.07f, .487f, .88f}, {.52f, .014f, .74f}, white, .006f);
        a.as(fit).box({-.27f, .5f, .92f}, {.05f, .014f, .08f}, stainless, .005f);
        // Forward console seat with cooler below.
        a.box({.58f, 0, .64f}, {.42f, .74f, .44f}, moulded, .05f);
        pad(a.as(seats), [](float u, float v) { return Vec2{lerpf(.38f, .8f, u), lerpf(-.37f, .37f, v)}; }, .86f, .085f, vinyl);
        a.as(seats).add(geom_ops::make_beveled_box({.04f, .34f, .16f}, .035f, vinyl, seats), at({.375f, 0, 1.13f}) * Mat4::rotation_y(-.13f));
        // Dash: twin plotters, compass, switch panel, wheel, binnacle throttles.
        Mat4 dash = Mat4::from_basis(Y * -1.f, normalize(Vec3{.38f, 0, .29f}), normalize(Vec3{-.29f, 0, .38f}), {-.41f, 0, 1.345f});
        auto d = a.in(dash);
        for (float x : {-.19f, .19f}) {
            d.box({x, .05f, .012f}, {.35f, .235f, .03f}, black, .01f);
            d.box({x - .012f, .055f, .03f}, {.3f, .19f, .006f}, screen, .002f);
        }
        for (int i = 0; i < 8; i++) d.box({-.3f + .034f * i, -.135f, .012f}, {.022f, .036f, .02f}, black, .005f);
        d.box({.2f, -.14f, .008f}, {.2f, .06f, .015f}, black, .005f);
        a.lathe({{0, 0}, {.06f, 0}, {.06f, .025f}, {.05f, .06f}, {.028f, .085f}, {0, .092f}}, screen, 24, at({-.1f, 0, 1.5f}));
        Mat4 wheel = at({-.68f, .16f, 1.16f}) * Mat4::rotation_y(-kHalfPi + .5f);
        a.as(fit).ring(wheel, .19f, .014f, black, 40, 10);
        a.as(fit).lathe({{0, -.05f}, {.03f, -.05f}, {.035f, .01f}, {0, .02f}}, stainless, 18, wheel);
        for (int i = 0; i < 5; i++) {
            float t = kTwoPi * i / 5 + .3f;
            a.as(fit).rod(wheel.transform_point({}), wheel.transform_point({.185f * std::cos(t), .185f * std::sin(t), 0}), .008f, stainless, 8);
        }
        a.box({-.6f, -.25f, 1.24f}, {.1f, .16f, .07f}, black, .02f);
        for (float y : {-.29f, -.21f}) {
            a.as(fit).rod({-.6f, y, 1.26f}, {-.62f, y, 1.38f}, .009f, stainless, 8);
            a.as(fit).ball({-.62f, y, 1.39f}, {.022f, .026f, .022f}, black, 12);
        }
        a.box({-.545f, 0, .8f}, {.02f, .62f, .42f}, white, .008f);

        // Wraparound screen in a black channel.
        auto pane = [&](float u, float v, float off) {
            float t = lerpf(-1.32f, 1.32f, u), h = lerpf(0, .5f - .13f * sq(2 * u - 1), v);
            float w = .455f + off, l = .4f + off;
            return Vec3{-.2f + l * std::pow(std::cos(t), .6f) - .36f * h, w * std::copysign(std::pow(std::abs(std::sin(t)), .75f), t), 1.41f + h};
        };
        a.as(window).sheet(44, 10, glass, [&](float u, float v) { return pane(u, v, 0); }, X);
        std::vector<Vec3> lower, upper;
        for (int i = 0; i <= 26; i++) {
            lower.push_back(pane(i / 26.f, 0, .003f));
            upper.push_back(pane(i / 26.f, 1, 0));
        }
        a.as(fit).pipe(lower, .014f, black, 8, 2);
        a.as(fit).pipe(upper, .0085f, stainless, 8, 2);

        // Leaning post.
        auto p = block("Leaning post", seats);
        p.box({-1.42f, 0, .74f}, {.42f, .84f, .5f}, moulded, .05f);
        for (float z : {.62f, .82f}) p.box({-1.642f, 0, z}, {.02f, .66f, .16f}, white, .008f);
        for (float z : {.62f, .82f}) p.as(fit).box({-1.655f, 0, z + .04f}, {.012f, .09f, .025f}, stainless, .004f);
        for (float s : sides) {
            p.as(fit).pipe({{-1.18f, s * .47f, sole}, {-1.2f, s * .47f, .95f}, {-1.3f, s * .47f, 1.08f}, {-1.55f, s * .47f, 1.1f}, {-1.64f, s * .47f, 1.0f}, {-1.66f, s * .47f, sole}}, .0175f, alloy, 12, 5);
            p.as(fit).pipe({{-1.6f, s * .45f, 1.08f}, {-1.66f, s * .45f, 1.3f}, {-1.7f, s * .43f, 1.52f}}, .0165f, alloy, 12, 4);
        }
        for (float s : sides) {
            pad(p, [&](float u, float v) { return Vec2{lerpf(-1.62f, -1.2f, u), s * lerpf(.012f, .47f, v)}; }, 1.09f, .13f, vinyl);
            p.add(geom_ops::make_beveled_box({.045f, .22f, .15f}, .04f, vinyl, seats), at({-1.7f, s * .235f, 1.42f}) * Mat4::rotation_y(-.15f));
            p.box({-1.652f, s * .235f, 1.42f}, {.012f, .36f, .05f}, piping, .004f);
        }
        p.as(fit).rod({-1.32f, -.47f, .6f}, {-1.32f, .47f, .6f}, .015f, alloy, 10);
    }

    void tTop() {
        auto a = block("T-top", ttop);
        const float x0 = -1.62f, x1 = .74f, w = .92f;
        auto crown = [&](float x, float y) { return topZ + .075f * (1 - sq(y / w)) + .03f * (1 - sq((2 * x - x0 - x1) / (x1 - x0))); };
        for (float s : sides) {
            // Welded legs sweep up from sole flanges and splay into the hoop.
            a.pipe({{.36f, s * .56f, sole}, {.28f, s * .56f, 1.3f}, {.2f, s * .58f, 2.1f}, {.3f, s * .7f, 2.52f}, {.52f, s * .86f, 2.68f}}, .024f, alloy, 14, 6);
            a.pipe({{-.68f, s * .56f, sole}, {-.72f, s * .56f, 1.3f}, {-.8f, s * .58f, 2.1f}, {-.98f, s * .7f, 2.52f}, {-1.3f, s * .86f, 2.68f}}, .024f, alloy, 14, 6);
            a.rod({.29f, s * .56f, 1.24f}, {-.72f, s * .56f, 1.34f}, .017f, alloy, 10);
            a.rod({.2f, s * .58f, 2.1f}, {-.8f, s * .58f, 2.1f}, .019f, alloy, 12);
            a.rod({.2f, s * .58f, 2.1f}, {-.74f, s * .56f, 1.36f}, .0145f, alloy, 10);
            for (float x : {.36f, -.68f}) a.lathe({{0, 0}, {.06f, 0}, {.06f, .01f}, {.03f, .016f}, {0, .016f}}, alloy, 20, at({x, s * .56f, sole}));
            a.pipe({{x0 + .12f, s * w, topZ - .01f}, {x0 + .7f, s * w, topZ + .01f}, {x1 - .5f, s * w, topZ + .01f}, {x1 - .1f, s * w, topZ - .01f}}, .021f, alloy, 14, 4);
            a.pipe({{x1 - .1f, s * w, topZ - .01f}, {x1 - .015f, s * (w - .06f), topZ}, {x1, s * .5f, topZ + .045f}, {x1, 0, topZ + .07f}}, .021f, alloy, 14, 6);
            a.pipe({{x0 + .12f, s * w, topZ - .01f}, {x0 + .015f, s * (w - .06f), topZ}, {x0, s * .5f, topZ + .045f}, {x0, 0, topZ + .07f}}, .021f, alloy, 14, 6);
            a.box({x1 - .02f, s * .45f, topZ - .05f}, {.05f, .14f, .06f}, black, .015f);
            a.quad({x1 + .006f, s * .45f - .055f, topZ - .07f}, {x1 + .006f, s * .45f + .055f, topZ - .07f}, {x1 + .006f, s * .45f + .055f, topZ - .03f}, {x1 + .006f, s * .45f - .055f, topZ - .03f}, lens);
            a.box({x0 + .02f, s * .5f, topZ - .06f}, {.05f, .12f, .06f}, black, .015f);
        }
        for (float x : {-1.2f, -.72f, -.24f, .24f})
            a.pipe({{x, -w, topZ}, {x, -.45f, crown(x, .45f) - .035f}, {x, .45f, crown(x, .45f) - .035f}, {x, w, topZ}}, .0145f, alloy, 10, 4);
        // Laced canvas, dished slightly between the bows.
        for (float up : {1.f, -1.f})
            a.sheet(64, 34, canvas, [&](float u, float v) {
                float x = lerpf(x0 + .03f, x1 - .03f, u), y = (2 * v - 1) * (w - .03f);
                float corner = std::max(0.f, std::hypot(std::max(0.f, std::abs(y) - w + .15f), std::max(0.f, std::abs(2 * x - x0 - x1) * .5f - (x1 - x0) * .5f + .15f)) - .12f);
                y *= 1 - .5f * corner;
                float dip = .012f * sq(std::sin(kPi * (x - .24f) / .48f));
                return Vec3{x, y, crown(x, y) - dip + .004f * up};
            }, Z * up);
        for (float s : sides)
            for (int i = 0; i < 21; i++) {
                float x = lerpf(x0 + .16f, x1 - .16f, i / 20.f);
                a.ring(at({x, s * (w - .004f), topZ + .012f}) * Mat4::rotation_y(kHalfPi), .025f, .0032f, vinyl, 12, 5);
            }
        // Rocket launcher tubes and rods along the after hoop.
        auto r = block("Rocket launchers and rods", tackle);
        Rng rng(seed.child("rods"));
        for (int i = 0; i < 5; i++) {
            float y = -.62f + .31f * i;
            Vec3 base{x0 - .035f, y, topZ - .06f}, dir = normalize(Vec3{-.34f, 0, 1});
            Vec3 lip = base + dir * .3f;
            auto f = Basis::from_normal(dir);
            Mat4 xf = Mat4::from_basis(f.tangent, f.bitangent, f.normal, base);
            r.lathe({{.021f, 0}, {.025f, 0}, {.025f, .28f}, {.031f, .3f}, {.027f, .3f}, {.021f, .27f}, {.021f, 0}}, alloy, 18, xf);
            r.box(base + dir * .06f + X * .022f, {.04f, .03f, .06f}, alloy, .006f);
            if (i == 2) continue;
            float len = rng.range(1.75f, 2.05f), bend = rng.range(.05f, .12f), sway = rng.range(-.05f, .05f);
            r.rod(base + dir * .06f, lip + dir * .3f, .0155f, cork, 12, .0125f);
            std::vector<Vec3> spine;
            for (int k = 0; k <= 7; k++) {
                float t = k / 7.f;
                spine.push_back(lip + dir * (.28f + len * t) + Vec3{-bend * t * t, sway * t * t, 0});
            }
            for (int k = 0; k < 7; k++) r.rod(spine[size_t(k)], spine[size_t(k + 1)], lerpf(.0085f, .003f, k / 7.f), blank, 8, lerpf(.0085f, .003f, (k + 1) / 7.f));
            for (int k = 1; k < 8; k++) r.ring(at(spine[size_t(k)] - f.tangent * .012f) * Mat4::from_basis(f.tangent, f.bitangent, f.normal, {}), .011f, .002f, stainless, 12, 5);
            // Conventional reel hanging on the foregrip.
            Vec3 c = lip + dir * .13f + f.tangent * .055f;
            r.lathe({{0, -.042f}, {.045f, -.042f}, {.045f, -.032f}, {.028f, -.03f}, {.028f, .03f}, {.045f, .032f}, {.045f, .042f}, {0, .042f}}, gold, 22, at(c) * Mat4::rotation_x(kHalfPi));
            r.rod(c + Y * .042f, c + Vec3{.02f, .065f, .035f}, .004f, stainless, 6);
            r.ball(c + Vec3{.02f, .072f, .035f}, {.01f, .012f, .01f}, black, 8);
        }
        // Electronics on top: GPS puck, VHF whip, anchor light, open radar dome.
        a.lathe({{0, 0}, {.21f, 0}, {.225f, .05f}, {.22f, .13f}, {.17f, .18f}, {0, .195f}}, white, 30, at({.05f, 0, topZ + .14f}));
        a.box({.05f, 0, topZ + .12f}, {.3f, .24f, .05f}, alloy, .012f);
        a.lathe({{0, 0}, {.045f, 0}, {.05f, .03f}, {.03f, .055f}, {0, .06f}}, white, 18, at({-.55f, .42f, crown(-.55f, .42f)}));
        a.rod({-.95f, -.78f, topZ + .03f}, {-1.f, -.78f, topZ + .18f}, .017f, black, 10);
        a.rod({-1.f, -.78f, topZ + .18f}, {-1.75f, -.8f, topZ + 2.05f}, .0075f, white, 8, .003f);
        a.rod({-.6f, 0, topZ + .08f}, {-.6f, 0, topZ + .5f}, .009f, alloy, 8);
        a.lathe({{0, 0}, {.022f, 0}, {.022f, .055f}, {0, .065f}}, lens, 14, at({-.6f, 0, topZ + .5f}));
        // Overhead electronics box under the canvas.
        a.box({-.28f, 0, topZ - .1f}, {.42f, .86f, .16f}, moulded, .035f);
        a.box({-.5f, 0, topZ - .1f}, {.014f, .5f, .1f}, black, .004f);
    }

    void outboard(float y, uint64_t id) {
        auto a = block("Outboard", engine).in(at({-4.02f, y, 0}) * Mat4::rotation_z(id ? .025f : .018f));
        // Cowl sections: half length, half width, forward offset, by height.
        struct Ring {
            float z, l, w, c, n;
        };
        const std::vector<Ring> rings{{.82f, .245f, .145f, -.05f, 3}, {.88f, .275f, .17f, -.06f, 3.2f}, {.98f, .305f, .195f, -.075f, 3.2f}, {1.02f, .312f, .2f, -.08f, 3.2f},
                                      {1.14f, .325f, .208f, -.09f, 3}, {1.3f, .328f, .207f, -.1f, 2.9f}, {1.44f, .315f, .195f, -.11f, 2.8f}, {1.53f, .285f, .17f, -.115f, 2.7f},
                                      {1.59f, .225f, .13f, -.115f, 2.5f}, {1.615f, .13f, .07f, -.11f, 2.3f}, {1.62f, .001f, .001f, -.11f, 2}};
        auto shape = [&](float t, float u, float grow) {
            t = clampf(t, 0, .9999f) * float(rings.size() - 1);
            size_t i = size_t(t);
            float k = t - float(i);
            const Ring &p = rings[i], &q = rings[i + 1];
            float a0 = kTwoPi * u, c = std::cos(a0), s = std::sin(a0), n = lerpf(p.n, q.n, k);
            float r = std::pow(std::pow(std::abs(c), n) + std::pow(std::abs(s), n), -1 / n);
            float z = lerpf(p.z, q.z, k), slope = .11f * c * smoothstep(1.2f, 1.6f, z);
            return Vec3{lerpf(p.c, q.c, k) + (lerpf(p.l, q.l, k) + grow) * r * c, (lerpf(p.w, q.w, k) + grow) * r * s * (1 - .12f * std::max(0.f, -c)), z + slope * .5f};
        };
        a.sheet(56, 9, leg, [&](float u, float v) { return shape(.28f * v, u, 0); }, {});
        a.sheet(56, 40, cowl, [&](float u, float v) { return shape(lerpf(.3f, 1, v), u, .004f); }, {});
        a.sheet(56, 3, black, [&](float u, float v) { return shape(lerpf(.275f, .305f, v), u, -.002f); }, {});
        // Swept silver graphic with horsepower figures, air intake behind it.
        for (float s : sides) {
            a.sheet(28, 3, silver, [&](float u, float v) {
                float t = lerpf(.47f, .53f, v) + .11f * u, ang = lerpf(.13f, .41f, u);
                return shape(t, s > 0 ? ang : 1 - ang, .006f);
            }, Y * s);
            a.letters("250", .105f, .018f, silver, [&](Vec2 q) {
                float x = -.08f - s * (q.x - .11f), z = 1.08f + q.y;
                float r = std::pow(std::max(0.f, 1 - std::pow(std::abs((x + .09f) / .33f), 3.f)), 1 / 3.f);
                return Vec3{x, s * (.21f * r + .003f), z};
            }, Y * s);
            for (int i = 0; i < 4; i++) a.box({-.33f + .012f * i, s * .105f, 1.3f + .035f * i}, {.05f, .09f, .014f}, black, .004f);
        }
        // Swivel bracket, tilt tube and clamp onto the platform.
        for (float s : sides) a.plate({{.13f, .18f}, {.34f, .22f}, {.34f, .78f}, {.24f, .84f}, {.1f, .72f}}, .035f, leg, Mat4::from_basis(X, Z, -Y, Y * (s * .115f)));
        a.rod({.27f, -.17f, .76f}, {.27f, .17f, .76f}, .028f, stainless, 14);
        a.box({.16f, 0, .55f}, {.2f, .17f, .44f}, leg, .04f);
        a.rod({.2f, 0, .3f}, {.12f, 0, .7f}, .025f, stainless, 12);
        // Exhaust housing, splash and anti-ventilation plates, gearcase, skeg.
        auto strut = [&](float z0, float z1, float l0, float l1, float w0, float w1, float c0, float c1) {
            a.sheet(30, 8, leg, [&](float u, float v) {
                float t = kTwoPi * u, l = lerpf(l0, l1, v), w = lerpf(w0, w1, v);
                float taper = 1 - .35f * std::max(0.f, -std::cos(t));
                return Vec3{lerpf(c0, c1, v) + l * std::cos(t), w * std::sin(t) * taper, lerpf(z0, z1, v)};
            }, {});
        };
        strut(.1f, .84f, .15f, .2f, .075f, .12f, -.06f, -.05f);
        strut(-.42f, .1f, .14f, .15f, .035f, .07f, -.05f, -.06f);
        a.plate({{.06f, -.07f}, {.06f, .07f}, {-.1f, .13f}, {-.37f, .12f}, {-.4f, 0}, {-.37f, -.12f}, {-.1f, -.13f}}, .014f, leg, at(Z * -.03f));
        a.plate({{.12f, -.06f}, {.12f, .06f}, {-.06f, .115f}, {-.26f, .1f}, {-.26f, -.1f}, {-.06f, -.115f}}, .012f, leg, at(Z * .12f));
        a.lathe({{0, -.27f}, {.03f, -.24f}, {.052f, -.15f}, {.062f, 0}, {.06f, .16f}, {.052f, .22f}, {.05f, .33f}, {.03f, .35f}, {0, .35f}}, leg, 24, at({-.06f, 0, -.42f}) * Mat4::rotation_y(-kHalfPi));
        a.plate({{.1f, -.44f}, {-.13f, -.44f}, {-.17f, -.66f}, {-.08f, -.68f}}, .014f, leg, Mat4::from_basis(X, Z, -Y, {}));
        for (int i = 0; i < 3; i++) {
            Mat4 turn = at({-.33f, 0, -.42f}) * Mat4::rotation_x(kTwoPi * i / 3 + .5f * float(id));
            a.in(turn).sheet(10, 8, stainless, [&](float u, float v) {
                float r = lerpf(.045f, .19f, v), chord = .15f * std::sin(kPi * std::min(1.f, .3f + .62f * v)), pitch = lerpf(1.0f, .5f, v), k = (u - .5f) * chord;
                return Vec3{-k * std::sin(pitch), k * std::cos(pitch) + .03f * v, r};
            }, X);
        }
        for (float s : sides) {
            Vec3 from{-3.66f, y * .6f + s * .05f, .82f}, to{-3.74f, y + s * .05f, .95f};
            hose.run({from, from + Vec3{-.02f, 0, .16f}, lerp(from, to, .5f) + Vec3{0, 0, .24f}, to + Vec3{.02f, 0, .12f}, to}, .017f);
        }
    }

    void build() {
        hullShell();
        deckLiner();
        bowCushions();
        helm();
        tTop();
        outboard(.37f, 0);
        outboard(-.37f, 1);
        auto tie = block("Engine tie bar", engine);
        tie.rod({-3.7f, -.37f, .86f}, {-3.7f, .37f, .86f}, .013f, stainless, 10);
        for (auto* r : {&hose, &line}) out.curves.push_back(std::move(r->set));
        launch(2350, 5, 1.5f);
        sea({{.0045f, .0165f, .0165f}, {.24f, .5f, .47f}, 11, 9, .08f + .3f * saturate(env.wind_damage), 2.5f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "center_console_motorboat";
    out.category = "vehicle.maritime";
    CenterConsole{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("center_console_motorboat", "vehicle.maritime",
                    "8.2 m deep-V center console with seafoam hull, canvas T-top, rod launchers and twin outboards",
                    generate)
