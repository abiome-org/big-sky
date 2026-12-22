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

// Masthead cruising sloop, 12.5 m overall, 3.95 m beam, lying to a mooring buoy.
struct Sloop : Yard {
    static constexpr float beam = 1.975f;
    static constexpr float wellA = -5.35f, wellB = -1.95f, wellHalf = 1.12f, sole = .52f;
    static constexpr float mastX = .72f, mastTop = 16.9f, boomZ = 2.85f;

    PartId shell = out.register_part("Fiberglass hull", "vessel.hull");
    PartId appendage = out.register_part("Keel and rudder", "vessel.keel");
    PartId decks = out.register_part("Deck and coachroof", "vessel.deck");
    PartId cockpit = out.register_part("Teak cockpit", "vessel.cockpit");
    PartId window = out.register_part("Portlights and hatches", "vessel.glass");
    PartId spar = out.register_part("Mast, boom and spreaders", "vessel.spar");
    PartId sail = out.register_part("Mainsail cover, jib and dodger", "vessel.sail");
    PartId rigging = out.register_part("Standing and running rigging", "vessel.rigging");
    PartId steel = out.register_part("Pulpits, stanchions and hardware", "vessel.fittings");
    PartId mooring = out.register_part("Mooring buoy", "marine.buoy");

    Vec3 canvasRgb = clamp({params.get_float("canvas_r", .01f), params.get_float("canvas_g", .024f), params.get_float("canvas_b", .074f)}, 0, 1);
    Mat gelcoat = finish("gelcoat_white", {.rgb = {.66f, .665f, .645f}, .nir = .66f, .rough = .2f, .coat = .75f, .grime = {.45f, .4f, .29f}});
    Mat deckGel = finish("deck_nonskid_cream", {.rgb = {.25f, .245f, .22f}, .nir = .28f, .rough = .66f, .coat = .05f,
                                                .detail = D::MembraneRoof, .bump = .01f, .scale = 90, .grime = {.17f, .15f, .115f}});
    Mat house = finish("coachroof_gelcoat", {.rgb = {.54f, .54f, .515f}, .nir = .56f, .rough = .3f, .coat = .5f, .grime = {.42f, .37f, .27f}});
    Mat navy = finish("navy_gelcoat", {.rgb = {.008f, .017f, .062f}, .nir = .04f, .rough = .2f, .coat = .75f});
    Mat gold = finish("cove_gold", {.rgb = {.46f, .27f, .05f}, .nir = .5f, .rough = .35f, .metal = .3f, .coat = .3f});
    Mat canvas = finish("acrylic_canvas", {.rgb = canvasRgb, .nir = .24f, .rough = .93f, .detail = D::StuccoTrowel, .bump = .012f, .scale = 60,
                                           .grime = lerp(canvasRgb, Vec3{.12f, .12f, .12f}, .3f)});
    Mat cloth = finish("furled_dacron", {.rgb = {.6f, .59f, .54f}, .nir = .62f, .rough = .82f});
    Mat teak = [&] {
        auto m = out.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = "weathered_teak";
        Vec3 fresh{.29f, .15f, .062f}, silver{.225f, .185f, .14f};
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(fresh, silver, saturate(.25f + .8f * wear)), .42f);
        m.weathering_tint = {.15f, .125f, .095f};
        m.roughness = .7f;
        m.bump_strength = .06f;
        return out.custom_materials.register_material(m);
    }();
    Mat caulk = finish("deck_caulk", {.rgb = {.012f, .012f, .012f}, .nir = .02f, .rough = .8f});
    Mat alloy = finish("clear_anodized", {.rgb = {.52f, .53f, .54f}, .nir = .5f, .rough = .36f, .metal = .72f});
    Mat stainless = finish("polished_stainless", {.rgb = {.55f, .555f, .55f}, .nir = .56f, .rough = .2f, .metal = .95f});
    Mat black = finish("black_fittings", {.rgb = {.014f, .014f, .015f}, .nir = .024f, .rough = .45f, .coat = .2f});
    Mat smoke = finish("smoked_acrylic", {.rgb = {.012f, .015f, .017f}, .nir = .02f, .rough = .07f, .coat = .9f});
    Mat vinyl = finish("clear_vinyl", {.rgb = {.11f, .13f, .14f}, .nir = .15f, .rough = .1f, .coat = .9f});
    Mat antifoul = finish("antifouling_blue", {.rgb = {.012f, .024f, .05f}, .nir = .05f, .rough = .85f});
    Mat orange = finish("buoy_orange", {.rgb = {.6f, .12f, .014f}, .nir = .6f, .rough = .5f, .coat = .15f});
    Mat white = finish("vinyl_white", {.rgb = {.62f, .62f, .6f}, .nir = .62f, .rough = .4f, .coat = .3f});
    Mat blueLine = finish("line_blue", {.rgb = {.02f, .07f, .3f}, .nir = .3f, .rough = .85f});
    Mat whiteLine = finish("line_white", {.rgb = {.52f, .51f, .47f}, .nir = .58f, .rough = .88f});
    Mat redLine = finish("line_red", {.rgb = {.38f, .025f, .02f}, .nir = .45f, .rough = .85f});
    Mat galvanized = mat_id(B::GalvanizedSteel);
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});

    Rigging stay{"Standing rigging", stainless, rigging};
    Rigging sheet{"White sheets and halyards", whiteLine, rigging};
    Rigging blue{"Blue control lines", blueLine, rigging};
    Rigging red{"Red halyard tails", redLine, rigging};

    static float sq(float x) { return x * x; }
    float sheer(float x) const { return 1.12f + .0115f * sq(x + 1.4f) * (x > -1.4f ? .72f : .5f); }
    float keel(float x) const {
        // Fair canoe body: deepest just aft of midships, rising into the counter.
        float t = (x + .4f) / 6.f;
        return -.52f + .5f * std::pow(std::abs(t), 2.1f) * (x < -.4f ? 1.12f : .8f);
    }
    float aft(float z) const { return -6.18f + .34f * z; }
    float stem(float z) const { return z > 0 ? 5.72f + .33f * z : 5.72f + .33f * z - 1.6f * z * z; }
    float half(float x, float z) const {
        float hz = saturate((z + .5f) / 1.9f), s = saturate((x + 1.1f) / (stem(z) + 1.1f));
        float plan = 1 - std::pow(s, lerpf(1.6f, 2.25f, hz)), q = saturate((-1.1f - x) / 5.1f);
        float run = 1 - lerpf(.62f, .2f, smoothstep(.1f, .75f, hz)) * std::pow(q, 2.2f);
        float t = saturate((z - keel(x)) / std::max(.05f, sheer(x) - keel(x)));
        float section = std::pow(1 - std::pow(1 - t, 2.9f), .62f);
        return beam * plan * run * section + .012f;
    }
    float camber(float x, float y) const {
        float h = std::max(.1f, half(x, sheer(x)));
        return sheer(x) + .012f + .07f * (h / beam) * (1 - sq(std::min(1.f, y / h)));
    }

    void hullShell() {
        auto keelLine = [&](float x) { return keel(x); };
        auto rail = [&](float x) { return sheer(x); };
        for (float s : sides) {
            Vec3 toward{0, s, 0};
            Vec3 o = Rng(seed.child("patina", s > 0)).unit_sphere() * 15;
            auto stained = [&](Vec3 base, float power) {
                return [=, this](Vec3 p) {
                    float scum = smoothstep(.42f, .1f, p.z + .06f * gradient_noise(p * Vec3{5, 1, 9} + o));
                    float run = smoothstep(.25f, .7f, gradient_noise(p * Vec3{5.5f, 1, .5f} + o)) * saturate(1.3f - p.z);
                    Vec3 c = base * (1 + .035f * gradient_noise(p * 1.3f + o));
                    c = lerp(c, {.4f, .34f, .2f}, power * wear * (.42f * scum + .13f * run));
                    return Vec4(c, 1.02f * c.x);
                };
            };
            auto bottom = [=, this](Vec3 p) {
                float weed = smoothstep(-.35f, .05f, p.z + .12f * gradient_noise(p * 7 + o));
                Vec3 c = lerp(Vec3{.012f, .024f, .05f}, {.03f, .042f, .02f}, .7f * weed * (.4f + wear));
                return Vec4(c, lerpf(.05f, .16f, weed));
            };
            auto a = block("Hull", shell);
            a.sheet(120, 22, antifoul, [&](float u, float v) { return skin(*this, u, v, keelLine, [&](float x) { return std::max(.035f, keel(x) + .01f); }, s); }, toward, bottom);
            auto band = [&](float lo, float hi, int rows, Mat m, auto color) {
                a.sheet(200, rows, m, [&](float u, float v) {
                    return skin(*this, u, v, [&](float x) { return std::max(lo, keel(x) + .01f); }, [&](float x) { return std::max(hi, keel(x) + .012f); }, s);
                }, toward, color);
            };
            band(.035f, .07f, 2, gelcoat, stained({.64f, .645f, .62f}, 1));
            band(.07f, .16f, 3, navy, [](Vec3) { return Vec4{.008f, .017f, .062f, .04f}; });
            a.sheet(260, 40, gelcoat, [&](float u, float v) {
                return skin(*this, u, v, [&](float x) { return std::max(.16f, keel(x) + .012f); }, rail, s);
            }, toward, stained({.66f, .665f, .645f}, 1));

            auto b = block("Cove stripe and toe rail", shell);
            for (auto [drop, width, mat] : {std::tuple{.155f, .032f, navy}, {.196f, .011f, gold}})
                b.sheet(170, 1, mat, [&](float u, float v) {
                    auto z = [&](float x) { return sheer(x) - drop + width * (v - .5f); };
                    Vec3 p = skin(*this, lerpf(.035f, .955f, u), 0, z, z, s);
                    return p + toward * .003f;
                }, toward);
            // Perforated alloy toe rail on the hull-to-deck joint.
            b.sheet(170, 1, alloy, [&](float u, float v) {
                Vec3 p = skin(*this, u, 1, rail, rail, s, .012f);
                return p + Z * (.05f * v);
            }, toward);
            b.sheet(170, 1, alloy, [&](float u, float v) {
                Vec3 p = skin(*this, u, 1, rail, rail, s, .02f);
                return p + Z * (.05f * v);
            }, -toward);
            b.sheet(170, 1, alloy, [&](float u, float v) { return skin(*this, u, 1, rail, rail, s, lerpf(-.012f, .03f, v)) + Z * .05f; }, Z);
            b.sheet(170, 4, black, [&](float u, float v) {
                float w = (v - .5f) * kPi;
                return skin(*this, u, 1, rail, rail, s) + Vec3{0, s * (.018f * std::cos(w) - .003f), .018f * std::sin(w) - .012f};
            }, toward);
            // Reverse transom halves.
            a.sheet(26, 22, gelcoat, [&](float u, float v) {
                float z = lerpf(keel(-6.2f) + .015f, sheer(-5.8f), v), x = aft(z);
                return Vec3{x, s * u * half(x, z), z};
            }, -X, [&](Vec3 p) { return p.z < .05f ? bottom(p) : p.z > .07f && p.z < .16f ? Vec4{.008f, .017f, .062f, .04f} : stained({.66f, .665f, .645f}, 1)(p); });
        }
        auto t = block("Transom fittings", steel);
        auto onTransom = [&](Vec2 q) { float z = .66f + q.y; return Vec3{aft(z) - .004f, .74f - q.x, z}; };
        t.as(shell).letters("WINDHOVER", .17f, .024f, navy, onTransom, -X);
        // Folding swim ladder.
        for (float s : sides) t.pipe({{aft(1.1f) - .03f, -.95f + s * .17f, 1.12f}, {aft(.7f) - .05f, -.95f + s * .17f, .7f}, {aft(.22f) - .05f, -.95f + s * .17f, .22f}}, .0125f, stainless);
        for (float z : {.3f, .55f, .8f, 1.03f}) t.box({aft(z) - .055f, -.95f, z}, {.05f, .36f, .022f}, z < .4f ? teak : stainless, .004f);

        auto k = block("Fin keel and rudder", appendage);
        auto foil = [&](Vec3 root, Vec3 tip, float rootChord, float tipChord, float thick) {
            k.sheet(36, 8, antifoul, [&](float u, float v) {
                float a = kTwoPi * u, c = lerpf(rootChord, tipChord, v), x = .5f * std::cos(a);
                float y = .5f * thick * std::sin(a) * std::sqrt((.5f + .5f * std::cos(a)) * .6f + .4f);
                return lerp(root, tip, v) + Vec3{c * x, c * y, 0};
            }, {});
        };
        foil({.05f, 0, -.4f}, {-.35f, 0, -1.95f}, 2.1f, 1.45f, .14f);
        foil({-5.0f, 0, -.05f}, {-5.1f, 0, -1.6f}, .7f, .48f, .13f);
        k.ball({-.35f, 0, -2.0f}, {1.05f, .2f, .16f}, antifoul, 26);
    }

    // Coachroof section: superelliptic crown over a tapering plan.
    float roofHalf(float x) const { return 1.24f - .62f * std::pow(saturate((x - .2f) / 3.6f), 1.9f); }
    float roofTop(float x) const { return 1.68f - .27f * std::pow(saturate((x - .3f) / 3.5f), 1.6f); }
    static constexpr float roofA = -1.95f, roofB = 3.75f;
    Vec3 roof(float x, float a, float lift = 0) const {
        // `a` runs 0 (port foot) .. 1 (starboard foot).
        float t = kPi * a, c = std::cos(t), s = std::sin(t), w = roofHalf(x) + lift;
        float y = w * std::copysign(std::pow(std::abs(c), .36f), c), base = sheer(x) - .02f;
        float h = roofTop(x) + .05f * (1 - sq(y / w)) + lift - base;
        float nose = 1 - std::pow(saturate((x - 3.05f) / .7f), 2.4f);
        return {x, y, base + h * std::pow(std::max(0.f, s), .3f) * lerpf(.18f, 1, nose)};
    }

    void deckMoulding() {
        auto a = block("Deck moulding", decks);
        auto edge = [&](float x) { return std::max(0.f, half(x, sheer(x)) - .014f); };
        for (float s : sides)
            a.sheet(50, 10, deckGel, [&](float u, float v) {
                float x = lerpf(wellA, wellB, u), y = s * lerpf(wellHalf, edge(x), v);
                return Vec3{x, y, camber(x, y)};
            }, Z);
        a.sheet(14, 20, deckGel, [&](float u, float v) {
            float x = lerpf(aft(1.1f) + .01f, wellA, u), y = (2 * v - 1) * edge(x);
            return Vec3{x, y, camber(x, y)};
        }, Z);
        a.sheet(90, 34, deckGel, [&](float u, float v) {
            float x = lerpf(wellB, stem(1.5f) - .06f, u), y = (2 * v - 1) * edge(x);
            return Vec3{x, y, camber(x, y)};
        }, Z);
        a.sheet(110, 46, house, [&](float u, float v) { return roof(lerpf(roofA, roofB, u), v); }, Z);
        // After bulkhead of the house with the companionway cut into it.
        for (float s : sides)
            a.quad({roofA, s * .36f, sole}, {roofA, s * 1.24f, sole}, {roofA, s * 1.2f, 1.66f}, {roofA, s * .36f, 1.72f}, house);
        a.quad({roofA + .02f, .37f, sole}, {roofA + .02f, -.37f, sole}, {roofA + .02f, -.37f, 1.05f}, {roofA + .02f, .37f, 1.05f}, teak);
        a.quad({roofA + .16f, .37f, 1.f}, {roofA + .16f, -.37f, 1.f}, {roofA + .16f, -.37f, 1.74f}, {roofA + .16f, .37f, 1.74f}, caulk);
        for (float s : sides) a.box({roofA - .012f, s * .385f, 1.13f}, {.05f, .05f, 1.22f}, teak, .008f);
        a.box({-1.55f, 0, 1.755f}, {.86f, .8f, .045f}, smoke, .018f);
        for (float s : sides) {
            a.beam({-2.f, s * .43f, 1.745f}, {-.35f, s * .43f, 1.755f}, .035f, .04f, teak);
            // Long tinted portlights following the house side.
            for (auto [x0, x1] : {std::pair{-1.55f, -.5f}, {-.3f, .85f}, {1.05f, 2.15f}}) {
                auto pane = [&](float grow, Mat m, float lift) {
                    a.as(window).sheet(22, 8, m, [&](float u, float v) {
                        float cx = .5f * (x0 + x1), hx = .5f * (x1 - x0) + grow, hz = .095f - .018f * saturate(x0 / 2) + grow;
                        float px = 2 * u - 1, pz = 2 * v - 1;
                        float x = cx + hx * px * (1 - .045f * std::pow(std::abs(pz), 4.f)), z = 1.44f - .018f * (cx + 1) + hz * pz * (1 - .1f * std::pow(std::abs(px), 5.f));
                        // Walk the section until it reaches this height.
                        float lo = 0, hi = .5f;
                        for (int i = 0; i < 18; i++) (roof(x, .5f * (lo + hi)).z < z ? lo : hi) = .5f * (lo + hi);
                        Vec3 p = roof(x, lo, lift);
                        return Vec3{p.x, s * p.y, z};
                    }, Y * s);
                };
                pane(.02f, alloy, .005f);
                pane(0, smoke, .009f);
            }
            // Teak grab rails on their scalloped feet.
            std::vector<Vec3> rail;
            for (int i = 0; i <= 12; i++) {
                float x = lerpf(-.95f, 2.25f, i / 12.f);
                Vec3 p = roof(x, .285f);
                rail.push_back({p.x, s * p.y, p.z + .055f});
                if (i % 2 == 0) a.box({p.x, s * p.y, p.z + .025f}, {.075f, .026f, .06f}, teak, .006f);
            }
            a.pipe(rail, .0145f, teak, 8, 2);
            // Halyard clutches, coachroof winches, handhold coamings.
            Vec3 w = roof(-1.45f, .22f);
            winch(a, {w.x, s * .72f, 1.73f}, .062f);
            a.as(steel).box({-1.02f, s * .72f, 1.755f}, {.17f, .2f, .06f}, black, .012f);
            for (int i = 0; i < 4; i++) a.as(steel).box({-1.05f, s * (.65f + .045f * i), 1.8f}, {.12f, .024f, .035f}, i % 2 ? alloy : black, .006f);
        }
        // Flush deck hatches and dorade ventilators.
        auto hatch = [&](float x, float z, float w, float l) {
            a.as(window).box({x, 0, z}, {l + .07f, w + .07f, .035f}, alloy, .015f);
            a.as(window).box({x, 0, z + .016f}, {l, w, .025f}, smoke, .012f);
            for (float s : sides) a.as(steel).box({x - .5f * l, s * .2f, z + .025f}, {.06f, .05f, .025f}, black, .006f);
        };
        hatch(4.35f, camber(4.35f, 0) + .015f, .52f, .52f);
        hatch(2.5f, roofTop(2.5f) + .065f, .46f, .46f);
        hatch(-.35f, roofTop(-.3f) + .066f, .4f, .36f);
        for (float s : sides) {
            Vec3 p{1.45f, s * .55f, roofTop(1.45f) + .045f};
            a.box(p + Z * .035f, {.22f, .18f, .09f}, house, .02f);
            a.as(steel).pipe({p + Z * .07f, p + Z * .17f, p + Vec3{.045f, 0, .235f}, p + Vec3{.12f, 0, .25f}}, .042f, stainless, 14, 4);
        }
    }

    void winch(Fab a, Vec3 p, float r) {
        a.as(steel).lathe({{1.15f * r, 0}, {1.15f * r, .16f * r}, {.82f * r, .4f * r}, {.76f * r, 1.2f * r}, {r, 1.55f * r}, {r, 1.8f * r}, {.5f * r, 1.95f * r}, {.42f * r, 2.05f * r}, {0, 2.05f * r}}, stainless, 26, at(p));
        a.as(steel).lathe({{0, 1.9f * r}, {.36f * r, 1.9f * r}, {.36f * r, 2.12f * r}, {0, 2.12f * r}}, black, 18, at(p));
    }

    void cockpitWell() {
        auto a = block("Cockpit", cockpit);
        const float seat = .98f, inner = .52f, top = 1.38f;
        auto slats = [&](float x0, float x1, float y0, float y1, float z, uint64_t id) {
            a.box({.5f * (x0 + x1), .5f * (y0 + y1), z - .012f}, {x1 - x0, std::abs(y1 - y0), .012f}, caulk, .002f);
            Rng rng(seed.child("slat", id));
            float lo = std::min(y0, y1), hi = std::max(y0, y1);
            int n = std::max(1, int(std::lround((hi - lo) / .053f)));
            float w = (hi - lo) / n;
            for (int i = 0; i < n; i++) {
                float tone = rng.range(-.55f, .55f), cut = rng.range(.3f, .7f);
                float y = lo + (i + .5f) * w, xm = lerpf(x0, x1, cut);
                a.box({.5f * (x0 + xm), y, z}, {xm - x0 - .005f, w - .0065f, .016f}, teak, .003f, tone);
                a.box({.5f * (x1 + xm), y, z}, {x1 - xm - .005f, w - .0065f, .016f}, teak, .003f, tone * .6f);
            }
        };
        slats(wellA + .55f, wellB - .02f, -inner, inner, sole + .02f, 0);
        a.box({.5f * (wellA + wellB), 0, sole - .02f}, {wellB - wellA, 2 * wellHalf, .04f}, house, .004f);
        for (float s : sides) {
            slats(wellA + .55f, wellB - .05f, s * inner, s * 1.03f, seat, s > 0 ? 1 : 2);
            a.quad({wellA + .55f, s * inner, sole}, {wellB, s * inner, sole}, {wellB, s * inner, seat - .015f}, {wellA + .55f, s * inner, seat - .015f}, house);
            // Raked seat back rising to a rounded coaming.
            a.sheet(30, 12, house, [&](float u, float v) {
                float x = lerpf(wellA + .1f, wellB, u), t = v * 3;
                float h = lerpf(.55f, 1, smoothstep(0, .3f, u));
                Vec2 p = t < 1 ? Vec2{lerpf(1.02f, 1.12f, t), lerpf(seat - .02f, lerpf(1.1f, top, h), t)}
                       : t < 2 ? Vec2{lerpf(1.12f, 1.3f, t - 1), lerpf(1.1f, top, h) + .025f * std::sin(kPi * (t - 1))}
                               : Vec2{lerpf(1.3f, 1.37f, t - 2), lerpf(lerpf(1.1f, top, h), 1.08f, t - 2)};
                return Vec3{x, s * p.x, p.y};
            }, Z);
            winch(a, {-3.05f, s * 1.21f, top + .015f}, .082f);
            winch(a, {-4.25f, s * 1.21f, top + .005f}, .065f);
            blue.coil({-4.62f, s * .8f, seat + .012f}, .05f, .15f, .0065f, 3, seed.child("sheet tail", s > 0));
            a.as(steel).box({-2.6f, s * 1.21f, top + .035f}, {.2f, .035f, .03f}, black, .01f);
        }
        // Helm seat across the stern.
        a.box({wellA + .27f, 0, seat - .03f}, {.54f, 2.1f, .05f}, house, .012f);
        slats(wellA + .03f, wellA + .52f, -.95f, .95f, seat + .008f, 3);
        a.quad({wellA + .55f, inner, sole}, {wellA + .55f, -inner, sole}, {wellA + .55f, -inner, seat}, {wellA + .55f, inner, seat}, house);

        auto p = block("Pedestal and helm", steel).in(at({-4.25f, 0, sole + .02f}));
        p.lathe({{.17f, 0}, {.17f, .03f}, {.1f, .08f}, {.075f, .4f}, {.085f, .8f}, {.12f, .88f}, {.12f, .94f}, {0, .96f}}, white, 26);
        p.lathe({{.1f, 0}, {.1f, .03f}, {.085f, .08f}, {.05f, .11f}, {0, .12f}}, black, 24, at(Z * .95f));
        p.pipe({{.2f, -.17f, 0}, {.2f, -.17f, .95f}, {.18f, -.12f, 1.12f}, {.18f, .12f, 1.12f}, {.2f, .17f, .95f}, {.2f, .17f, 0}}, .0135f, stainless, 10, 4);
        Mat4 wheel = at({-.16f, 0, .72f}) * Mat4::rotation_y(kHalfPi - .12f);
        p.ring(wheel, .5f, .0145f, stainless, 60, 10);
        p.ring(wheel, .5f, .0175f, black, 60, 8, .02f, .98f);
        for (int i = 0; i < 6; i++) {
            float t = kTwoPi * i / 6 + .2f;
            p.rod(wheel.transform_point({.04f * std::cos(t), .04f * std::sin(t), 0}), wheel.transform_point({.5f * std::cos(t), .5f * std::sin(t), 0}), .0075f, stainless, 8);
        }
        p.lathe({{0, -.03f}, {.05f, -.03f}, {.05f, .03f}, {0, .035f}}, stainless, 20, wheel);
        p.box({.34f, 0, .78f}, {.42f, .5f, .025f}, teak, .008f);
        p.box({.23f, 0, 1.2f}, {.07f, .3f, .2f}, black, .02f);
    }

    void sprayhood() {
        auto a = block("Dodger", sail);
        // Canvas over two bows, with clear panels in the raked front.
        auto shape = [&](float u, float v, float lift) {
            float a0 = kPi * v, c = std::cos(a0), sn = std::sin(a0);
            float x = lerpf(-1.08f, -2.45f, u), w = lerpf(1.02f, 1.2f, u);
            float h = lerpf(.06f, .72f, std::pow(std::sin(kHalfPi * std::min(1.f, u * 1.18f)), .8f));
            float y = w * std::copysign(std::pow(std::abs(c), .42f), c);
            float snp = std::max(0.f, sn);
            return Vec3{x, y * (1 + lift), 1.62f + h * std::pow(snp, .45f) + lift - .16f * (1 - std::pow(snp, .3f))};
        };
        a.sheet(34, 46, canvas, [&](float u, float v) { return shape(u, v, 0); }, Z);
        a.sheet(34, 46, canvas, [&](float u, float v) { return shape(u, v, -.008f); }, -Z);
        for (auto [v0, v1] : {std::pair{.3f, .44f}, {.455f, .545f}, {.56f, .7f}})
            a.as(window).sheet(12, 12, vinyl, [&](float u, float v) { return shape(lerpf(.09f, .42f, u), lerpf(v0, v1, v), .007f); }, Z);
        for (float u : {.62f, 1.f}) {
            std::vector<Vec3> bow;
            for (int i = 0; i <= 16; i++) bow.push_back(shape(u, .001f + .998f * i / 16.f, -.022f));
            a.as(steel).pipe(bow, .0125f, stainless, 10, 2);
        }
        std::vector<Vec3> grab;
        for (int i = 0; i <= 8; i++) grab.push_back(shape(1, lerpf(.2f, .8f, i / 8.f), .03f) - X * .03f);
        a.as(steel).pipe(grab, .0125f, stainless, 10, 2);
    }

    void rig() {
        auto a = block("Spars", spar);
        const float step = roofTop(mastX) + .04f, rake = .16f;
        auto mastAt = [&](float z) { return Vec3{mastX - rake * (z - step) / (mastTop - step), 0, z}; };
        a.sheet(26, 40, alloy, [&](float u, float v) {
            float z = lerpf(step, mastTop, v), taper = 1 - .32f * std::pow(saturate((v - .72f) / .28f), 1.5f), t = kTwoPi * u;
            float r = std::pow(std::pow(std::abs(std::cos(t)), 2.3f) + std::pow(std::abs(std::sin(t)), 2.3f), -1 / 2.3f);
            Vec3 c = mastAt(z);
            return Vec3{c.x + .112f * taper * r * std::cos(t), .074f * taper * r * std::sin(t), z};
        }, {});
        a.box(mastAt(step) + Z * .015f, {.36f, .28f, .05f}, alloy, .012f);
        a.box(mastAt(mastTop) + Vec3{-.03f, 0, .02f}, {.42f, .12f, .06f}, alloy, .012f);
        a.beam(mastAt(step + .9f) - X * .118f, mastAt(mastTop - .2f) - X * .082f, .016f, .02f, black, X);
        // Swept twin spreaders.
        struct Spread {
            float z, reach;
        };
        std::array<Spread, 2> cross{{{6.75f, 1.02f}, {11.75f, .76f}}};
        const float chainX = .42f;
        for (float s : sides) {
            Vec3 chain{chainX, s * (half(chainX, sheer(chainX)) - .1f), sheer(chainX) + .06f};
            Vec3 inner{chainX + .02f, s * 1.36f, sheer(chainX) + .07f};
            std::array<Vec3, 2> tip;
            for (size_t i = 0; i < 2; i++) {
                Vec3 root = mastAt(cross[i].z) + Y * (s * .07f);
                tip[i] = root + Vec3{-.26f, s * cross[i].reach, .06f};
                a.sheet(12, 6, alloy, [&](float u, float v) {
                    float t = kTwoPi * u;
                    Vec3 p = lerp(root, tip[i], v);
                    float w = lerpf(.062f, .038f, v);
                    return p + Vec3{w * std::cos(t), 0, .016f * std::sin(t)};
                }, {});
                a.ball(tip[i], Vec3{.045f, .025f, .03f}, black, 10);
            }
            stay.line(chain + Z * .33f, tip[0], .0048f);
            stay.line(tip[0], tip[1], .0048f);
            stay.line(tip[1], mastAt(mastTop - .12f) + Y * (s * .05f), .0048f);
            stay.line(tip[0], mastAt(cross[1].z - .1f) + Y * (s * .07f), .0042f);
            for (float dx : {.42f, -.5f}) {
                stay.line(inner + Vec3{dx, 0, .33f}, mastAt(cross[0].z - .12f) + Y * (s * .07f), .0046f);
                turnbuckle(inner + X * dx, mastAt(cross[0].z));
            }
            turnbuckle(chain, tip[0]);
        }
        // Backstay splits above the cockpit; furled genoa on the forestay.
        Vec3 head = mastAt(mastTop) - X * .2f, split{-4.35f, 0, 5.3f};
        stay.line(head, split, .0046f);
        for (float s : sides) {
            Vec3 foot{aft(1.1f) + .12f, s * 1.18f, camber(-5.7f, 1.18f) + .04f};
            stay.line(split, foot + (split - foot) * .08f, .0046f);
            turnbuckle(foot, split);
        }
        a.ball(split, {.05f, .02f, .07f}, stainless, 10);
        Vec3 tack{stem(1.55f) - .12f, 0, sheer(5.9f) + .14f}, peak = mastAt(mastTop - .1f) + X * .12f;
        Vec3 along = normalize(peak - tack);
        auto f = Basis::from_normal(along);
        float run = length(peak - tack);
        a.as(sail).sheet(26, 240, cloth, [&](float u, float v) {
            float t = kTwoPi * u, z = lerpf(.5f, .955f * run, v), swell = std::sin(kPi * std::min(1.f, .16f + .9f * v));
            // Overlapping cloth leaves a spiral lip along the roll.
            float r = .024f + .052f * std::pow(std::max(0.f, swell), .8f);
            float phase = u - 1.7f * z;
            r += .009f * (phase - std::floor(phase)) + .004f * gradient_noise({std::cos(t) * 2, std::sin(t) * 2, z * 2.6f});
            return tack + along * z + (f.tangent * std::cos(t) + f.bitangent * std::sin(t)) * r;
        }, {});
        // Navy sacrificial strip shows as a barber-pole wrap.
        a.as(sail).sheet(520, 3, canvas, [&](float u, float v) {
            float z = lerpf(.52f, .93f * run, u), swell = std::sin(kPi * std::min(1.f, .16f + .9f * (z - .5f) / (.955f * run - .5f)));
            float t = kTwoPi * (1.7f * z + .3f + .56f * (v - .5f));
            float r = .036f + .052f * std::pow(std::max(0.f, swell), .8f);
            return tack + along * z + (f.tangent * std::cos(t) + f.bitangent * std::sin(t)) * r;
        }, {});
        stay.line(tack, tack + along * .5f, .006f);
        stay.line(tack + along * (.955f * run), peak, .006f);
        a.as(steel).lathe({{.03f, 0}, {.1f, .0f}, {.1f, .015f}, {.055f, .03f}, {.055f, .1f}, {.1f, .115f}, {.1f, .13f}, {0, .14f}}, black, 24,
                          Mat4::from_basis(f.tangent, f.bitangent, f.normal, tack + along * .2f));

        // Boom, rigid vang, stack-pack with the flaked mainsail bulging inside.
        Vec3 goose = mastAt(boomZ) - X * .13f, end{-4.05f, 0, boomZ + .1f};
        a.sheet(20, 12, alloy, [&](float u, float v) {
            float t = kTwoPi * u;
            return lerp(goose, end, v) + Vec3{0, .058f * std::cos(t), .09f * std::sin(t) * (1 - .18f * v)};
        }, {});
        a.box(end - X * .02f, {.05f, .11f, .17f}, black, .015f);
        a.rod(mastAt(step + .28f) - X * .1f, lerp(goose, end, .27f) - Z * .08f, .024f, alloy, 14);
        Vec3 o = Rng(seed.child("flake")).unit_sphere() * 8;
        auto cover = [&](float u, float v) {
            float t = kTwoPi * u, body = lerpf(1, .5f, std::pow(v, .85f));
            float h = (.35f * body + .05f) * (1 + .1f * std::sin(v * 31) * (1 - v)), w = .155f * body + .035f;
            Vec3 c = lerp(goose - X * .02f, end + X * .08f, v);
            float cs = std::cos(t), sn = std::sin(t);
            float rumple = 1 + .13f * fbm(Vec3{v * 13, cs * 1.6f, sn * 1.6f} + o, 3);
            float y = w * cs * rumple * (1 - .5f * std::pow(std::max(0.f, sn), 2.f));
            return Vec3{c.x, y, c.z + .02f + (sn > 0 ? h * sn : .075f * sn) * (sn > 0 ? rumple : 1.f)};
        };
        a.as(sail).sheet(38, 150, canvas, cover, {});
        a.as(sail).pipe({cover(.25f, .01f) + Z * .004f, cover(.25f, .2f) + Z * .004f, cover(.25f, .4f) + Z * .004f, cover(.25f, .6f) + Z * .004f, cover(.25f, .8f) + Z * .004f, cover(.25f, .98f) + Z * .004f}, .011f, black, 6, 8);
        for (int i = 1; i < 8; i++) {
            std::vector<Vec3> tie;
            for (int k = 0; k <= 18; k++) {
                Vec3 p = cover(float(k) / 18, i / 8.f), c = lerp(goose, end, i / 8.f);
                tie.push_back(c + (p - c) * 1.035f + X * (i / 8.f * .1f - .02f));
            }
            sheet.run(tie, .005f);
        }
        // Boot around the mast above the gooseneck.
        a.as(sail).sheet(22, 14, canvas, [&](float u, float v) {
            float t = kTwoPi * u, z = lerpf(boomZ + .1f, boomZ + 1.35f, v), r = lerpf(.2f, .125f, std::pow(v, .6f)) * (1 + .07f * gradient_noise({t, z * 5, 2}));
            return mastAt(z) + Vec3{r * std::cos(t) * 1.15f - .04f * (1 - v), r * std::sin(t) * .85f, 0};
        }, {});
        for (float s : sides) {
            Vec3 hang = mastAt(cross[0].z + .5f) + Y * (s * .06f), knot = lerp(hang, lerp(goose, end, .5f), .58f) + Y * (s * .09f);
            sheet.line(hang, knot, .003f);
            for (float t : {.25f, .55f, .85f}) sheet.line(knot, cover(s > 0 ? .06f : .44f, t), .0026f);
        }
        sheet.line(end + Z * .1f, head - Z * .1f, .0036f, .1f);
        // Mainsheet to its traveller on the bridge deck, halyards down the mast.
        Vec3 fall = lerp(goose, end, .62f) - Z * .1f;
        for (float dy : {-.03f, 0.f, .03f}) blue.line(fall + Y * dy, Vec3{fall.x - .1f, .1f + dy, sole + .5f}, .006f);
        a.as(steel).box({fall.x - .1f, .1f, sole + .47f}, {.08f, .06f, .09f}, black, .02f);
        a.as(steel).box({fall.x - .1f, 0, sole + .41f}, {.05f, 1.0f, .035f}, black, .008f);
        for (int i = 0; i < 4; i++) {
            float y = (i - 1.5f) * .035f;
            (i % 2 ? red : sheet).line(mastAt(step + .5f) + Vec3{-.06f, y > 0 ? .085f : -.085f, 0}, mastAt(12.f + i) + Vec3{-.02f, y > 0 ? .08f : -.08f, 0}, .0045f);
            for (float s : sides) (i % 2 ? blue : red).line({mastX - .1f, s * (.16f + .04f * i), step + .02f}, {-.98f, s * (.65f + .045f * i), 1.79f}, .005f);
        }
        // Masthead instruments and steaming light, radar half way up.
        Vec3 crown = mastAt(mastTop) + Z * .05f;
        a.rod(crown, crown + Z * .95f, .006f, black, 6, .003f);
        a.lathe({{0, 0}, {.035f, 0}, {.035f, .09f}, {0, .1f}}, white, 14, at(crown + X * .08f));
        a.pipe({crown - X * .12f, crown + Vec3{-.3f, 0, .12f}, crown + Vec3{-.42f, 0, .13f}}, .006f, black, 6);
        for (int i = 0; i < 3; i++) a.ball(crown + Vec3{-.42f + .055f * std::cos(i * 2.094f), .055f * std::sin(i * 2.094f), .16f}, Vec3(.018f), black, 8);
        Vec3 dome = mastAt(8.6f) + X * .36f;
        a.beam(mastAt(8.55f) + X * .1f, dome - Z * .02f, .1f, .04f, alloy);
        a.lathe({{0, 0}, {.22f, 0}, {.245f, .06f}, {.24f, .15f}, {.18f, .21f}, {0, .225f}}, white, 28, at(dome));
        a.box(mastAt(9.6f) + X * .12f, {.07f, .06f, .1f}, white, .015f);
    }

    void turnbuckle(Vec3 deckPoint, Vec3 toward) {
        auto a = block("Turnbuckle", steel);
        Vec3 d = normalize(toward - deckPoint);
        a.box(deckPoint - Z * .03f, {.06f, .025f, .09f}, stainless, .004f);
        a.rod(deckPoint, deckPoint + d * .1f, .006f, stainless, 8);
        a.rod(deckPoint + d * .08f, deckPoint + d * .27f, .0125f, stainless, 10);
        a.rod(deckPoint + d * .26f, deckPoint + d * .4f, .0075f, stainless, 8);
    }

    void railsAndDeckGear() {
        auto a = block("Stainless rails", steel);
        auto edge = [&](float x, float s) { return Vec3{x, s * (half(x, sheer(x)) - .07f), sheer(x) + .02f}; };
        const float h = .64f, r = .0125f;
        const std::array<float, 5> post{3.25f, 1.65f, -.05f, -1.75f, -3.35f};
        for (float s : sides) {
            Vec3 bow = edge(4.75f, s), stern = edge(-4.7f, s);
            std::vector<Vec3> line{bow};
            for (float x : post) {
                Vec3 p = edge(x, s);
                a.rod(p, p + Vec3{0, s * .02f, h}, r, stainless, 10);
                a.lathe({{.03f, 0}, {.03f, .012f}, {.018f, .05f}, {0, .05f}}, stainless, 14, at(p));
                line.push_back(p + Vec3{0, s * .02f, 0});
            }
            line.push_back(stern);
            for (size_t i = 1; i < line.size(); i++)
                for (float k : {.5f, .98f}) stay.line(line[i - 1] + Z * (k * h), line[i] + Z * (k * h), .0032f, .006f);
            // Pulpit and pushpit share an authored half that closes on the centreline.
            Vec3 nose{stem(1.6f) + .1f, s * .16f, sheer(6) + .7f};
            a.pipe({bow, bow + Z * (.55f * h), bow + Vec3{.05f, -s * .01f, h}, lerp(bow + Z * h, nose, .5f) + Y * (s * .07f), nose}, r, stainless, 10, 6);
            a.pipe({bow + Z * (.5f * h), lerp(bow, nose, .5f) + Vec3{0, s * .05f, .1f}, nose - Vec3{.22f, 0, .33f}}, .0105f, stainless, 10, 5);
            Vec3 fore = edge(5.45f, s);
            a.rod(fore, lerp(bow + Z * h, nose, .56f) + Y * (s * .055f), r, stainless, 10);
            Vec3 c1{aft(1.1f) + .16f, s * 1.36f, sheer(-5.7f) + .03f};
            a.pipe({stern, stern + Z * (.55f * h), stern + Vec3{-.05f, 0, h}, c1 + Vec3{.12f, 0, h}, c1 + Vec3{0, -s * .14f, h}, c1 + Vec3{-.02f, -s * .62f, h}}, r, stainless, 10, 6);
            a.rod(c1 + Vec3{.02f, -s * .06f, 0}, c1 + Vec3{.02f, -s * .06f, h}, r, stainless, 10);
            a.pipe({stern + Z * (.5f * h), c1 + Vec3{.1f, 0, .5f * h}, c1 + Vec3{0, -s * .14f, .5f * h}, c1 + Vec3{-.02f, -s * .62f, .5f * h}}, .0105f, stainless, 10, 6);
            a.rod(c1 + Vec3{-.02f, -s * .62f, 0}, c1 + Vec3{-.02f, -s * .62f, h}, r, stainless, 10);
            // Mooring cleats, genoa tracks, fender on the quarter.
            for (float x : {4.55f, -.9f, -5.15f}) {
                Vec3 p = edge(x, s) + Vec3{0, -s * .07f, .03f};
                a.box(p, {.1f, .035f, .05f}, stainless, .012f);
                a.pipe({p + Vec3{-.125f, 0, .035f}, p + Vec3{-.05f, 0, .03f}, p + Vec3{.05f, 0, .03f}, p + Vec3{.125f, 0, .035f}}, .0125f, stainless, 8, 3);
            }
            a.beam({-1.6f, s * 1.5f, camber(-1.6f, 1.5f) + .012f}, {1.1f, s * 1.46f, camber(1.1f, 1.46f) + .012f}, .032f, .02f, black);
            a.box({-.7f, s * 1.485f, camber(-.7f, 1.5f) + .05f}, {.13f, .045f, .07f}, black, .015f);
            Vec3 fd = edge(-3.1f, s) + Vec3{0, s * .2f, -.42f};
            a.lathe({{0, -.32f}, {.07f, -.3f}, {.115f, -.2f}, {.12f, 0}, {.115f, .2f}, {.07f, .3f}, {.03f, .36f}, {0, .37f}}, s > 0 ? navy : white, 22, at(fd));
            sheet.line(fd + Z * .36f, edge(-3.35f, s) + Z * (.48f * h), .006f);
            a.box({5.62f, s * .3f, sheer(5.6f) + .55f}, {.07f, .05f, .06f}, s > 0 ? lampRed : lampGreen, .015f);
        }
        a.pipe({{stem(1.6f) + .1f, -.16f, sheer(6) + .7f}, {stem(1.6f) + .14f, 0, sheer(6) + .7f}, {stem(1.6f) + .1f, .16f, sheer(6) + .7f}}, r, stainless, 10, 5);
        // Bow roller, plough anchor, windlass and chain.
        float bz = sheer(6) + .07f;
        a.box({5.98f, 0, bz}, {.62f, .13f, .035f}, stainless, .01f);
        a.lathe({{0, -.05f}, {.045f, -.05f}, {.03f, 0}, {.045f, .05f}, {0, .05f}}, black, 16, at({6.24f, 0, bz + .03f}) * Mat4::rotation_x(kHalfPi));
        a.beam({5.72f, 0, bz + .08f}, {6.33f, 0, bz + .03f}, .03f, .06f, galvanized);
        for (float s : sides) a.plate({{0, 0}, {.3f, -.06f}, {.34f, .02f}, {.05f, .17f}}, .014f, galvanized, at({6.24f, 0, bz - .2f}) * Mat4::rotation_y(.9f) * Mat4::rotation_x(s * .75f));
        a.lathe({{.09f, 0}, {.09f, .1f}, {.07f, .14f}, {.04f, .16f}, {.085f, .2f}, {0, .22f}}, stainless, 24, at({5.15f, 0, camber(5.15f, 0)}));
        for (int i = 0; i < 9; i++) a.ring(at({5.27f + .052f * i, 0, camber(5.3f, 0) + .055f}) * (i % 2 ? Mat4::rotation_x(kHalfPi) : Mat4{}) * Mat4::scale({1.4f, .85f, 1}), .021f, .006f, galvanized, 12, 6);
        // Horseshoe buoy and dan light on the pushpit.
        a.ring(at({-5.62f, -1.32f, sheer(-5.7f) + .43f}) * Mat4::rotation_x(kHalfPi) * Mat4::rotation_z(-kHalfPi + .5f), .18f, .055f, orange, 26, 10, 0, .84f);
        a.lathe({{0, -.32f}, {.17f, -.32f}, {.19f, -.27f}, {.19f, .27f}, {.17f, .32f}, {0, .32f}}, white, 24, at({2.98f, 0, roofTop(3) + .16f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1.1f, .7f, 1}));
        // Ensign on its staff.
        Vec3 staff{aft(1.1f) + .1f, .52f, sheer(-5.8f) + .1f}, tip = staff + Vec3{-.42f, 0, 1.25f};
        a.rod(staff, tip, .012f, teak, 10);
        a.as(sail).sheet(18, 10, redFlag(), [&](float u, float v) {
            Vec3 p = lerp(staff + (tip - staff) * .5f, tip, v) + Vec3{-.5f * u, .05f * std::sin(u * 7) * u, -.34f * u * u - .1f * u};
            return p;
        }, Y);
        a.as(sail).sheet(18, 10, redFlag(), [&](float u, float v) {
            Vec3 p = lerp(staff + (tip - staff) * .5f, tip, v) + Vec3{-.5f * u, .05f * std::sin(u * 7) * u - .003f, -.34f * u * u - .1f * u};
            return p;
        }, -Y);
    }
    Mat redFlag() {
        Mat id = out.custom_materials.find_by_name("ensign_red");
        return id ? id : finish("ensign_red", {.rgb = {.36f, .02f, .024f}, .nir = .42f, .rough = .9f});
    }

    void mooringBuoy() {
        auto a = block("Mooring buoy", mooring);
        Vec3 c{8.5f, .55f, .1f};
        a.sheet(34, 18, white, [&](float u, float v) {
            float t = kTwoPi * u, b = (v - .5f) * kPi * .999f;
            return c + Vec3{.36f * std::cos(t) * std::cos(b), .36f * std::sin(t) * std::cos(b), .33f * std::sin(b)};
        }, {});
        a.ring(at(c + Z * .06f), .322f, .042f, navy, 40, 10);
        a.rod(c + Z * .3f, c + Z * .46f, .02f, galvanized, 10);
        a.ring(at(c + Z * .52f) * Mat4::rotation_x(kHalfPi), .06f, .013f, galvanized, 20, 8);
        for (float s : sides) {
            Vec3 bow{5.9f, s * .14f, sheer(6) + .06f};
            sheet.run({c + Z * .52f, lerp(c + Z * .5f, bow, .25f) - Z * .14f, lerp(c + Z * .5f, bow, .5f) - Z * .12f, lerp(c + Z * .5f, bow, .8f) - Z * .02f, bow, {4.75f, s * .55f, camber(4.7f, .5f) + .05f}}, .0105f);
        }
    }

    void build() {
        hullShell();
        deckMoulding();
        cockpitWell();
        sprayhood();
        rig();
        railsAndDeckGear();
        if (params.get_float("mooring", 1) > 0) mooringBuoy();
        for (auto* r : {&stay, &sheet, &blue, &red}) out.curves.push_back(std::move(r->set));
        launch(9400, 10, 6);
        sea({{.004f, .0125f, .0135f}, {.2f, .42f, .4f}, 14, 11, .09f + .3f * saturate(env.wind_damage), 2.6f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cruising_sailboat_moored";
    out.category = "vehicle.maritime";
    Sloop{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cruising_sailboat_moored", "vehicle.maritime",
                    "12.5 m cruising sloop on a mooring with teak cockpit, twin-spreader rig, furled jib and navy sail cover",
                    generate)
