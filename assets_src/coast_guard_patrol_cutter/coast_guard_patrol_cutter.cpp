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

// Fast patrol cutter, 36 m overall: hard-chine hull with deep flare forward, stern notch aft.
struct Cutter : Yard {
    static constexpr float beam = 3.62f, notch = 1.58f, notchX = -10.6f;

    PartId shell = out.register_part("Hull plating", "vessel.hull");
    PartId livery = out.register_part("Hull stripe and numerals", "vessel.marking");
    PartId decks = out.register_part("Weather decks", "vessel.deck");
    PartId house = out.register_part("Deckhouse and bridge", "vessel.superstructure");
    PartId window = out.register_part("Bridge glazing", "vessel.glass");
    PartId mast = out.register_part("Lattice mast and antennas", "vessel.sensor_mast");
    PartId gun = out.register_part("Foredeck gun mount", "vessel.deck_gear");
    PartId rib = out.register_part("Rigid inflatable and launch ramp", "vessel.tender");
    PartId rails = out.register_part("Rails, rafts and fittings", "vessel.fittings");
    PartId wires = out.register_part("Halyards and lifelines", "vessel.rigging");

    Mat plating = finish("cutter_hull_white", {.rgb = {.61f, .615f, .6f}, .nir = .6f, .rough = .33f, .coat = .5f,
                                               .detail = D::CorrugatedMetal, .bump = .003f, .scale = 110});
    Mat white = finish("cutter_house_white", {.rgb = {.6f, .605f, .59f}, .nir = .6f, .rough = .4f, .coat = .35f,
                                              .detail = D::CorrugatedMetal, .bump = .003f, .scale = 110,
                                              .grime = {.36f, .3f, .22f}});
    Mat red = finish("stripe_red", {.rgb = {.42f, .022f, .016f}, .nir = .44f, .rough = .36f, .coat = .45f});
    Mat navy = finish("stripe_navy", {.rgb = {.009f, .026f, .1f}, .nir = .06f, .rough = .36f, .coat = .45f});
    Mat ink = finish("numeral_black", {.rgb = {.014f, .014f, .016f}, .nir = .02f, .rough = .45f, .coat = .25f});
    Mat nonskid = finish("deck_nonskid", {.rgb = {.058f, .063f, .068f}, .nir = .085f, .rough = .88f,
                                          .detail = D::AsphaltPaving, .bump = .05f, .scale = 60,
                                          .grime = {.075f, .064f, .052f}});
    Mat roofGrey = finish("house_top_grey", {.rgb = {.17f, .18f, .188f}, .nir = .2f, .rough = .72f,
                                             .detail = D::RustedMetal, .bump = .012f, .scale = 12,
                                             .grime = {.12f, .105f, .085f}});
    Mat grey = finish("haze_grey", {.rgb = {.115f, .126f, .134f}, .nir = .14f, .rough = .5f, .coat = .15f,
                                    .detail = D::CorrugatedMetal, .bump = .008f, .scale = 14});
    Mat alloy = finish("mast_aluminum", {.rgb = {.46f, .47f, .475f}, .nir = .45f, .rough = .47f, .metal = .55f});
    Mat steel = mat_id(B::GalvanizedSteel);
    Mat black = finish("black_fittings", {.rgb = {.016f, .016f, .018f}, .nir = .028f, .rough = .55f, .coat = .1f});
    Mat gasket = finish("window_gasket", {.rgb = {.012f, .012f, .013f}, .nir = .02f, .rough = .6f});
    Mat glass = glazing("bridge_solar_glass", {.2f, .25f, .26f}, .12f);
    Mat cabin = finish("bridge_lining", {.rgb = {.06f, .062f, .066f}, .nir = .1f, .rough = .8f});
    Mat radome = finish("radome_gelcoat", {.rgb = {.68f, .68f, .67f}, .nir = .67f, .rough = .3f, .coat = .5f});
    Mat orange = finish("collar_orange", {.rgb = {.62f, .13f, .014f}, .nir = .6f, .rough = .52f, .coat = .1f});
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat lens = finish("floodlight_lens", {.rgb = {.62f, .64f, .62f}, .nir = .55f, .rough = .12f, .metal = .4f, .coat = .8f});
    Mat rust = finish("anchor_iron", {.rgb = {.06f, .052f, .047f}, .nir = .08f, .rough = .75f, .detail = D::RustedMetal,
                                      .bump = .08f, .scale = 28});
    Mat cable = finish("stainless_wire", {.rgb = {.42f, .43f, .43f}, .nir = .4f, .rough = .35f, .metal = .8f});
    Mat braid = finish("mooring_braid", {.rgb = {.3f, .3f, .27f}, .nir = .4f, .rough = .9f});

    Rigging wire{"Lifelines and halyards", cable, wires};
    Rigging rope{"Mooring lines", braid, rails};

    static float sq(float x) { return x * x; }
    float deck(float x) const { return 1.86f + 1.95f * std::pow(saturate((x + 5) / 23), 1.6f); }
    float sheer(float x) const { return deck(x) + .1f + .52f * smoothstep(8.5f, 13, x); }
    float keel(float x) const { return -1.75f + .75f * sq(saturate((-4 - x) / 14)); }
    float aft(float z) const { return -18 + .06f * z; }
    float stem(float z) const { return z > 0 ? 15.55f + .52f * z : 15.55f - .75f * z * z; }
    float chineZ(float x) const { return -.12f + 2.35f * std::pow(saturate((x - 1) / 16), 2.2f); }
    float half(float x, float z) const {
        float s = saturate((x + 2) / (stem(z) + 2)), top = sheer(x), zc = std::min(chineZ(x), top - .4f);
        float run = 1 - .07f * sq(saturate((-6 - x) / 12));
        float yc = beam * .925f * (1 - std::pow(s, 1.95f)) * run, yd = beam * (1 - std::pow(s, 3.3f)) * run;
        float y;
        if (z < zc) y = yc * std::pow(saturate((z - keel(x)) / (zc - keel(x))), .82f);
        else y = lerpf(yc, yd, std::pow(saturate((z - zc) / (top - zc)), 1.18f));
        float dish = .005f * sq(std::sin(kPi * x / .8f)) * sq(std::sin(kPi * z / .9f)) * (1 - s);
        return y - dish + .025f;
    }

    void hullPlating() {
        auto rail = [&](float x) { return sheer(x); };
        auto keelLine = [&](float x) { return keel(x); };
        for (float side : sides) {
            Vec3 toward{0, side, 0}, shift = Rng(seed.child("patina", side > 0)).unit_sphere() * 19;
            struct Weep {
                float x, z, width, length, power;
            };
            std::vector<Weep> weeps{{14.9f, 2.72f, .1f, 1.5f, .75f}};
            Rng rng(seed.child("weep", side > 0));
            for (int i = 0; i < 36; i++) {
                float x = rng.range(-17.5f, 16.f), w = rng.range(.016f, .05f), len = rng.range(.2f, 1.f), k = rng.range(.12f, .5f);
                weeps.push_back({x, sheer(x) - .1f, w, len, k});
            }
            auto stain = [&](Vec3 base, Vec3 p) {
                float r = 0;
                for (const auto& w : weeps) {
                    float below = w.z - p.z;
                    if (below < 0 || below > 3 * w.length) continue;
                    r += w.power * bell((p.x - w.x - .02f * gradient_noise(p * 3)) / w.width) * std::exp(-below / w.length);
                }
                r = saturate(r * (.15f + 1.2f * wear));
                Vec3 c = base * (1 + .07f * fbm(p * Vec3{.6f, 1, 1.7f} + shift, 3));
                c = lerp(c, {.27f, .125f, .05f}, .8f * r);
                // Diesel soot fans aft from the side exhausts.
                float back = -9.3f - p.x;
                float soot = back > 0 ? bell((p.z - .75f - .03f * back) / (.13f + .09f * back)) * std::exp(-back / 2.6f) : 0;
                c = lerp(c, {.03f, .029f, .028f}, .72f * soot * (.4f + wear));
                float film = smoothstep(.95f, .3f, p.z + .22f * gradient_noise(p * Vec3{1.4f, 1, 3} + shift));
                c = lerp(c, {.31f, .29f, .2f}, .34f * film * wear);
                return Vec4(c, .98f * c.x);
            };
            auto topside = [&](Vec3 p) { return stain({.61f, .615f, .6f}, p); };
            auto boot = [&](Vec3 p) {
                float slime = smoothstep(-.1f, .5f, gradient_noise(p * 8 + shift) + .25f - 3 * std::max(0.f, p.z));
                Vec3 c = lerp({.015f, .015f, .017f}, {.031f, .04f, .016f}, .7f * slime);
                return Vec4(c, lerpf(.02f, .13f, slime));
            };
            auto bottom = [&](Vec3 p) {
                Vec3 c = Vec3{.15f, .022f, .016f} * (1 + .3f * fbm(p * 2 + shift, 3));
                return Vec4(c, .17f);
            };
            auto a = block("Hull", shell);
            a.sheet(170, 22, plating, [&](float u, float v) { return skin(*this, u, v, keelLine, level(-.2f), side); }, toward, bottom);
            a.sheet(260, 8, plating, [&](float u, float v) { return skin(*this, u, v, level(-.2f), level(.3f), side); }, toward, boot);
            a.sheet(480, 54, plating, [&](float u, float v) { return skin(*this, u, v, level(.3f), rail, side); }, toward, topside);
            a.sheet(14, 30, plating, [&](float u, float v) {
                float z = lerpf(keel(-18), sheer(-18), v), inner = z > .25f ? notch : 0;
                return Vec3{aft(z), side * lerpf(std::min(inner, half(-18, z)), half(-18, z), u), z};
            }, -X, [&](Vec3 p) { return p.z < -.2f ? bottom(p) : p.z < .3f ? boot(p) : topside(p); });

            auto b = block("Toe rail, chine and rubbing strake", shell);
            b.sheet(170, 1, plating, [&](float u, float v) {
                Vec3 p = skin(*this, u, 1, rail, rail, side, .09f);
                p.z = lerpf(deck(p.x) - .03f, sheer(p.x), v);
                return p;
            }, -toward);
            b.sheet(170, 1, white, [&](float u, float v) { return skin(*this, u, 1, rail, rail, side, lerpf(0, .09f, v)); }, Z);
            auto strip = [&](auto height, float u0, float u1, float r, Mat mat) {
                b.sheet(180, 6, mat, [&](float u, float v) {
                    Vec3 p = skin(*this, lerpf(u0, u1, u), 0, height, height, side);
                    float w = (v - .5f) * kPi;
                    return p + Vec3{0, side * (r * std::cos(w) - .008f), r * std::sin(w)};
                }, toward);
            };
            strip([&](float x) { return deck(x) - .06f; }, 0, .8f, .055f, black);
            strip([&](float x) { return chineZ(x) + .02f; }, .06f, .93f, .035f, plating);

            // Racing slash: broad red bar, white gap, narrow navy bar, raked with the stem.
            auto l = block("Livery", livery);
            auto bar = [&](float x0, float x1, Mat mat) {
                l.sheet(14, 34, mat, [&](float u, float v) {
                    float x = lerpf(x0, x1, u) + .52f * v * 2.9f, z = 0;
                    z = lerpf(.31f, sheer(x) - .015f, v);
                    return Vec3{x, side * (half(x, z) + .004f), z};
                }, toward);
            };
            bar(8.1f, 9.95f, red);
            bar(7.25f, 7.8f, navy);
            auto place = [&](float x0, float z0) {
                return [=, this](Vec2 q) {
                    float x = x0 - side * q.x, z = z0 + q.y;
                    return Vec3{x, side * (half(x, z) + .005f), z};
                };
            };
            l.letters("274", 1.05f, .2f, ink, place(side > 0 ? 14.05f : 11.25f, 1.5f), toward);
            l.letters("COAST GUARD", .84f, .145f, ink, place(side > 0 ? 6.1f : -1.75f, .74f), toward);
            // Draught marks at the stem and transom.
            for (int i = 0; i < 5; i++) {
                float z = .4f + .3f * i, x = stem(z) - .55f;
                l.box({x, side * (half(x, z) + .004f), z}, {.1f, .008f, .07f}, ink, .001f);
            }
            // Recessed anchor pocket.
            Vec3 h{14.85f, side * (half(14.85f, 2.85f) + .01f), 2.85f};
            b.box(h, {.75f, .06f, .62f}, black, .03f);
            b.beam(h + Vec3{0, side * .06f, .26f}, h + Vec3{0, side * .05f, -.28f}, .07f, .09f, rust, toward);
            for (float s : sides) b.beam(h + Vec3{0, side * .05f, -.27f}, h + Vec3{s * .3f, side * .08f, .02f}, .05f, .13f, rust, toward);
            // Side exhaust and overboard discharges.
            Vec3 e{-9.2f, side * half(-9.2f, .78f), .78f};
            b.lathe({{.2f, 0}, {.24f, 0}, {.24f, .07f}, {.18f, .07f}, {.17f, -.02f}, {0, -.02f}}, black, 24, at(e) * Mat4::rotation_x(side * -kHalfPi));
            for (float x : {-6.f, -4.6f, -1.2f, 3.3f})
                b.lathe({{.06f, 0}, {.06f, .03f}, {.04f, .03f}, {0, .0f}}, steel, 14, at({x, side * half(x, .55f), .55f}) * Mat4::rotation_x(side * -kHalfPi));
            // Rows of flush portlights in the forward berthing.
            for (float x : {-3.6f, -2.5f}) {
                float z = 1.45f;
                b.lathe({{.17f, 0}, {.17f, .03f}, {.13f, .03f}, {.12f, .01f}, {0, .01f}}, steel, 22, at({x - .4f, side * half(x - .4f, z), z}) * Mat4::rotation_x(side * -kHalfPi));
            }
        }
        auto c = block("Stem and transom", shell);
        std::vector<Vec3> bar;
        for (float z = -1.35f; z < 4.35f; z += .38f) bar.push_back({stem(z) - .02f, 0, z});
        c.pipe(bar, .04f, plating, 10, 3);
        c.pipe({{stem(4.0f), 0, 4.2f}, {stem(4.4f), 0, 4.42f}}, .045f, plating, 10, 2);
    }

    void weatherDecks() {
        auto a = block("Decks", decks);
        auto surface = [&](float x, float y) { return Vec3{x, y, deck(x) + .045f * (1 - sq(y / beam))}; };
        a.sheet(96, 30, nonskid, [&](float u, float v) {
            float x = lerpf(notchX, 17.6f, u);
            return surface(x, (2 * v - 1) * std::max(0.f, half(x, deck(x)) - .06f));
        }, Z);
        for (float s : sides) {
            a.sheet(26, 8, nonskid, [&](float u, float v) {
                float x = lerpf(-17.95f, notchX, u);
                return surface(x, s * lerpf(notch, half(x, deck(x)) - .06f, v));
            }, Z);
            // Notch walls and ramp guides.
            a.sheet(26, 6, white, [&](float u, float v) {
                float x = lerpf(-17.98f, notchX, u);
                return Vec3{x, s * notch, lerpf(-.35f, deck(x) + .04f, v)};
            }, Y * -s);
            a.box({-14.3f, s * notch, deck(-14) + .09f}, {7.3f, .1f, .14f}, black, .03f);
        }
        auto ramp = [](float x) { return lerpf(1.02f, -.3f, saturate((notchX - x) / 7.4f)); };
        a.as(rib).sheet(30, 8, grey, [&](float u, float v) {
            float x = lerpf(-17.99f, notchX, u);
            return Vec3{x, (2 * v - 1) * notch, ramp(x)};
        }, Z);
        a.quad({notchX, notch, .5f}, {notchX, -notch, .5f}, {notchX, -notch, deck(notchX) + .04f}, {notchX, notch, deck(notchX) + .04f}, white, 6, 4);
        for (float y : {-.62f, .62f}) {
            for (int i = 0; i < 9; i++) {
                float x = notchX - .5f - .8f * i;
                a.as(rib).rod({x, y - .14f, ramp(x) + .07f}, {x, y + .14f, ramp(x) + .07f}, .05f, black, 12);
            }
            a.as(rib).beam({notchX - .2f, y, ramp(notchX - .2f) + .03f}, {-17.8f, y, ramp(-17.8f) + .03f}, .1f, .05f, black);
        }
        // Foredeck breakwater, hatches and mooring bitts.
        for (float s : sides) {
            a.beam({9.15f, 0, deck(9.1f) + .2f}, {8.4f, s * 2.1f, deck(8.6f) + .17f}, .05f, .38f, white);
            for (float x : {13.6f, 6.9f, -9.6f}) {
                float y = half(x, deck(x)) - .42f;
                a.as(rails).bollard({x, s * y, deck(x) + .03f}, .075f, .3f, .32f, grey);
            }
            a.as(rails).bollard({-16.9f, s * 2.6f, deck(-16.9f) + .02f}, .075f, .3f, .32f, grey);
            rope.coil({12.8f, s * .75f, deck(12.8f) + .06f}, .1f, .34f, .017f, 3, seed.child("line", s > 0));
            rope.coil({-10.2f, s * 2.35f, deck(-10.2f) + .05f}, .1f, .36f, .017f, 3, seed.child("aft line", s > 0));
        }
        auto hatch = [&](float x, float y, float w) {
            float z = deck(x) + .05f;
            a.box({x, y, z + .06f}, {w, w, .14f}, grey, .03f);
            a.box({x, y, z + .15f}, {w + .08f, w + .08f, .05f}, grey, .02f);
            for (float s : sides) a.rod({x + s * .3f * w, y - .5f * w, z + .17f}, {x + s * .3f * w, y - .5f * w - .08f, z + .1f}, .02f, steel, 8);
        };
        hatch(14.2f, 0, .72f);
        hatch(-9.1f, 0, .85f);
        hatch(8.35f, 0, .7f);
        a.as(rails).box({15.2f, 0, deck(15.2f) + .23f}, {.6f, .55f, .4f}, grey, .05f);
        for (float s : sides)
            a.as(rails).lathe({{.1f, 0}, {.17f, .03f}, {.1f, .13f}, {.17f, .23f}, {0, .24f}}, steel, 18, at({15.2f, s * .3f, deck(15.2f) + .3f}) * Mat4::rotation_x(s * -kHalfPi));
    }

    void superstructure() {
        auto a = block("Deckhouse and bridge", house);
        const float z0 = 1.8f, z1 = 4.72f, z2 = 7.12f, w = 2.52f, t = 2.42f;
        std::vector<Vec3> lo{{-7.2f, w, z0}, {-7.2f, -w, z0}, {5.6f, -w, z0}, {7.7f, -1.3f, z0}, {7.7f, 1.3f, z0}, {5.6f, w, z0}};
        std::vector<Vec3> hi{{-7.f, t, z1}, {-7.f, -t, z1}, {5.1f, -t, z1}, {6.75f, -1.25f, z1}, {6.75f, 1.25f, z1}, {5.1f, t, z1}};
        auto ports = [](std::initializer_list<float> centres) {
            std::vector<Vec4> v;
            for (float u : centres) v.push_back({u - .024f, u + .024f, .56f, .74f});
            return v;
        };
        a.enclosure(lo, hi, {{}, ports({.43f, .53f, .773f, .89f}), {}, {}, {}, ports({.11f, .227f, .47f, .57f})}, white, glass, gasket);
        std::vector<Vec2> plan;
        for (Vec3 p : hi) plan.push_back({p.x * 1.012f, p.y * 1.03f});
        a.plate(plan, .07f, white, at(Z * (z1 + .03f)));
        for (auto& p : plan) p = p * .975f;
        a.as(decks).plate(plan, .02f, nonskid, at(Z * (z1 + .07f)));

        const float b0 = z1 + .07f;
        std::vector<Vec3> bl{{-1.1f, 2.18f, b0}, {-1.1f, -2.18f, b0}, {3.75f, -2.18f, b0}, {5.7f, -1.05f, b0}, {5.7f, 1.05f, b0}, {3.75f, 2.18f, b0}};
        std::vector<Vec3> bh{{-.95f, 1.98f, z2}, {-.95f, -1.98f, z2}, {3.25f, -1.98f, z2}, {4.72f, -.98f, z2}, {4.72f, .98f, z2}, {3.25f, 1.98f, z2}};
        const float v0 = .47f, v1 = .85f;
        a.enclosure(bl, bh, {{{.1f, .4f, v0, v1}, {.6f, .9f, v0, v1}},
                             {{.22f, .4f, v0, v1}, {.43f, .69f, v0, v1}, {.72f, .98f, v0, v1}},
                             {{.03f, .485f, v0, v1}, {.515f, .97f, v0, v1}},
                             {{.02f, .325f, v0, v1}, {.35f, .65f, v0, v1}, {.675f, .98f, v0, v1}},
                             {{.03f, .485f, v0, v1}, {.515f, .97f, v0, v1}},
                             {{.02f, .28f, v0, v1}, {.31f, .57f, v0, v1}, {.6f, .78f, v0, v1}}}, white, glass, gasket, .05f);
        std::vector<Vec2> top;
        for (Vec3 p : bh) top.push_back({1.9f + (p.x - 1.9f) * 1.09f, p.y * 1.08f});
        a.plate(top, .08f, white, at(Z * (z2 + .04f)));
        for (auto& p : top) p = {1.9f + (p.x - 1.9f) * .94f, p.y * .94f};
        a.plate(top, .03f, roofGrey, at(Z * (z2 + .09f)));
        // Pennant repeated on the bridge roof for aircraft.
        a.as(livery).letters("274", .95f, .15f, ink, [&](Vec2 q) { return Vec3{1.75f + q.y, 1.12f - q.x, z2 + .109f}; }, Z);

        auto in = block("Bridge interior", house);
        in.box({2.2f, 0, b0 + .02f}, {5.8f, 3.9f, .03f}, cabin);
        in.box({.1f, 0, b0 + 1.1f}, {.06f, 3.8f, 2.1f}, cabin);
        in.box({4.1f, 0, b0 + .55f}, {.6f, 3.1f, 1.05f}, cabin, .04f);
        for (float y : {-1.1f, -.4f, .4f, 1.1f}) in.box({4.05f, y, b0 + 1.2f}, {.08f, .5f, .28f}, black, .02f);
        for (float y : {-.9f, .9f}) {
            in.box({3.f, y, b0 + .75f}, {.5f, .5f, .14f}, black, .05f);
            in.box({2.76f, y, b0 + 1.15f}, {.12f, .5f, .75f}, black, .05f);
        }

        // Doors, grab rails, lockers and the engine room casing with louvres.
        for (float s : sides) {
            for (float x : {-5.f, 1.05f}) {
                float z = deck(x) + .1f, y = lerpf(w, t, (z + 1 - z0) / (z1 - z0));
                auto d = a.in(at({x, s * (y + .01f), z}) * mirrored(s) * Mat4::rotation_x(.034f));
                d.box({0, 0, .93f}, {.78f, .05f, 1.86f}, white, .02f);
                d.box({0, .03f, .93f}, {.62f, .03f, 1.68f}, white, .03f);
                for (float dz : {.25f, .93f, 1.6f}) d.box({-.36f, .05f, dz}, {.12f, .03f, .06f}, steel, .006f);
                d.lathe({{.13f, 0}, {.13f, .02f}, {.1f, .02f}, {0, .01f}}, gasket, 20, at({0, .045f, 1.36f}) * Mat4::rotation_x(-kHalfPi));
            }
            a.rod({-6.5f, s * (w + .02f), 3.55f}, {-1.5f, s * (w + .02f), 3.55f}, .018f, steel, 8);
            for (int i = 0; i < 9; i++)
                a.box({-6.5f, s * (w - .02f), 2.55f + .085f * i}, {.95f, .07f, .035f}, grey, .008f);
            a.as(rails).lifeRing(at({-3.5f, s * (w - .02f), 3.3f}) * Mat4::rotation_x(kHalfPi), .33f, orange, radome);
            a.as(rails).ladder({-7.17f, s * 1.6f, 1.86f}, {-7.05f, s * 1.6f, z1 + .5f}, Y, .4f, steel);
        }
        a.box({-4.6f, 0, z1 + .62f}, {2.5f, 2.1f, 1.2f}, white, .05f);
        for (float s : sides) {
            for (int i = 0; i < 9; i++) a.box({-4.6f, s * 1.05f, z1 + .2f + .1f * i}, {1.9f, .08f, .045f}, grey, .01f);
            a.lathe({{.24f, 0}, {.24f, .7f}, {.33f, .74f}, {.33f, .86f}, {.2f, .98f}, {0, 1.f}}, white, 24, at({-6.1f, s * .7f, z1 + .05f}));
        }
        a.box({-4.6f, 0, z1 + 1.24f}, {2.3f, 1.9f, .04f}, roofGrey, .01f);
    }

    void latticeMast() {
        auto a = block("Lattice mast", mast);
        const float z0 = 7.2f, z1 = 12.6f, cx = -.05f;
        auto corner = [&](int i, float t) {
            float r = lerpf(.62f, .2f, t), sx = (i == 0 || i == 3) ? 1.f : -1.f, sy = i < 2 ? 1.f : -1.f;
            return Vec3{cx - .35f * t + sx * r, sy * r, lerpf(z0, z1, t)};
        };
        const int bays = 8;
        for (int i = 0; i < 4; i++) {
            a.rod(corner(i, 0), corner(i, 1), .038f, alloy, 10);
            for (int k = 0; k < bays; k++) {
                float t = float(k) / bays, n = float(k + 1) / bays;
                a.rod(corner(i, n), corner((i + 1) % 4, n), .02f, alloy, 8);
                a.rod(corner(i, t), corner((i + 1) % 4, n), .018f, alloy, 8);
                a.rod(corner((i + 1) % 4, t), corner(i, n), .018f, alloy, 8);
            }
        }
        auto platform = [&](float x, float z, float lx, float ly) {
            a.box({x, 0, z}, {lx, ly, .05f}, alloy, .01f);
            for (float s : sides) a.rod({x, s * ly * .4f, z}, {x - .5f, s * .18f, z - .55f}, .02f, alloy, 8);
        };
        auto scanner = [&](Vec3 p, float len, float yaw) {
            a.lathe({{0, 0}, {.2f, 0}, {.2f, .2f}, {.12f, .28f}, {0, .28f}}, radome, 22, at(p));
            a.add(geom_ops::make_beveled_box({.09f, len * .5f, .075f}, .035f, radome, mast), at(p + Z * .36f) * Mat4::rotation_z(yaw));
        };
        platform(.75f, 9.35f, 1.f, .8f);
        scanner({.85f, 0, 9.38f}, 2.3f, .45f);
        platform(.45f, 11.0f, .8f, .7f);
        scanner({.5f, 0, 11.03f}, 1.4f, -.6f);
        for (float z : {10.2f, 11.9f}) a.beam({cx - .25f, -1.75f + (z > 11 ? .5f : 0), z}, {cx - .25f, 1.75f - (z > 11 ? .5f : 0), z}, .07f, .07f, alloy);
        a.rod({cx - .35f, 0, z1}, {cx - .35f, 0, z1 + 1.5f}, .035f, alloy, 10, .02f);
        a.lathe({{0, 0}, {.09f, 0}, {.09f, .14f}, {0, .17f}}, lens, 16, at({cx - .35f, 0, z1 + 1.5f}));
        std::vector<Vec2> dome{{0, 0}, {.35f, 0}, {.37f, .05f}};
        for (int i = 0; i <= 10; i++) {
            float t = lerpf(-.3f, kHalfPi, i / 10.f);
            dome.emplace_back(.4f * std::cos(t), .42f + .4f * std::sin(t));
        }
        for (float s : sides) {
            for (float y : {.9f, 1.6f}) {
                a.rod({cx - .25f, s * y, 10.2f}, {cx - .25f, s * y, 10.85f}, .022f, radome, 8);
                if (y > 1) a.rod({cx - .25f, s * y, 10.85f}, {cx - .25f, s * y, 13.1f}, .012f, radome, 6, .005f);
            }
            a.lathe({{0, 0}, {.07f, 0}, {.07f, .13f}, {0, .15f}}, lens, 14, at({cx - .25f, s * 1.15f, 11.94f}));
            // Satcom domes on pedestals aft of the mast.
            a.rod({-2.35f, s * 1.45f, 4.75f}, {-2.35f, s * 1.45f, 6.2f}, .11f, white, 16);
            for (float k : {0.f, 2.094f, 4.189f}) a.rod({-2.35f + .5f * std::cos(k), s * 1.45f + .5f * std::sin(k), 4.78f}, {-2.35f, s * 1.45f, 5.9f}, .03f, white, 8);
            a.lathe(dome, radome, 34, at({-2.35f, s * 1.45f, 6.2f}) * Mat4::scale(1.25f));
            // Tall whips, floodlights and side lights.
            a.rod({3.1f, s * 1.85f, 7.24f}, {3.05f, s * 1.9f, 7.7f}, .035f, black, 8);
            a.rod({3.05f, s * 1.9f, 7.7f}, {2.4f, s * 2.1f, 12.4f}, .013f, radome, 6, .004f);
            a.box({4.55f, s * .75f, 7.4f}, {.16f, .3f, .22f}, black, .03f);
            a.quad({4.635f, s * .75f - .12f, 7.32f}, {4.635f, s * .75f + .12f, 7.32f}, {4.635f, s * .75f + .12f, 7.48f}, {4.635f, s * .75f - .12f, 7.48f}, lens);
            a.box({2.2f, s * 2.16f, 7.02f}, {.34f, .1f, .24f}, black, .01f);
            a.ball({2.24f, s * 2.24f, 7.02f}, Vec3{.08f, .06f, .08f}, s > 0 ? lampRed : lampGreen, 14);
            wire.line({cx - .25f, s * 1.7f, 10.2f}, {-6.6f, s * 2.2f, 4.85f}, .005f, .05f);
            wire.line({cx - .25f, s * 1.2f, 11.9f}, {-2.9f, s * 2.1f, 4.8f}, .005f);
        }
        // Electro-optic ball on its own post over the bridge.
        a.rod({3.9f, 0, 7.2f}, {3.9f, 0, 7.75f}, .09f, white, 16);
        a.ball({3.9f, 0, 7.98f}, Vec3(.24f), grey, 24);
        a.box({4.1f, 0, 7.98f}, {.08f, .24f, .2f}, black, .02f);
        a.box({.95f, -1.45f, 7.33f}, {.7f, .45f, .3f}, white, .04f);
        // Horn pair.
        for (float y : {.85f, 1.02f}) a.lathe({{.02f, 0}, {.03f, .3f}, {.09f, .42f}, {.08f, .42f}, {0, .3f}}, steel, 16, at({4.1f, y, 7.42f}) * Mat4::rotation_y(kHalfPi));
    }

    void gunMount() {
        const float x = 11.1f, z = deck(x) + .05f;
        auto a = block("Gun mount", gun).in(at({x, 0, z}));
        a.lathe({{0, 0}, {1.05f, 0}, {1.05f, .06f}, {.82f, .1f}, {.78f, .36f}, {0, .36f}}, grey, 36);
        for (int i = 0; i < 20; i++) {
            float t = kTwoPi * i / 20;
            a.lathe({{.03f, 0}, {.03f, .04f}, {0, .04f}}, steel, 8, at({.96f * std::cos(t), .96f * std::sin(t), .06f}));
        }
        // Faceted low-signature shield.
        std::vector<Vec3> lo{{-1.f, .62f, .36f}, {-1.f, -.62f, .36f}, {.25f, -.82f, .36f}, {.95f, -.36f, .36f}, {.95f, .36f, .36f}, {.25f, .82f, .36f}};
        std::vector<Vec3> hi{{-.8f, .42f, 1.18f}, {-.8f, -.42f, 1.18f}, {.1f, -.55f, 1.28f}, {.42f, -.26f, 1.26f}, {.42f, .26f, 1.26f}, {.1f, .55f, 1.28f}};
        a.enclosure(lo, hi, {}, grey, glass, gasket);
        a.sheet(1, 1, grey, [&](float u, float v) { return lerp(lerp(hi[0], hi[1], u), lerp(hi[5], hi[2], u), v); }, Z);
        a.sheet(1, 1, grey, [&](float u, float v) { return lerp(lerp(hi[5], hi[2], u), lerp(hi[4], hi[3], u), v); }, Z);
        a.box({.72f, 0, .86f}, {.36f, .3f, .4f}, black, .06f);
        a.lathe({{0, 0}, {.13f, 0}, {.13f, .7f}, {.085f, .76f}, {.066f, 2.75f}, {.09f, 2.78f}, {.09f, 3.05f}, {.035f, 3.05f}, {.03f, 2.9f}, {0, 2.9f}}, black, 20,
                at({.75f, 0, .9f}) * Mat4::rotation_y(kHalfPi - .16f));
        a.box({.1f, .72f, .98f}, {.42f, .26f, .32f}, grey, .04f);
        a.lathe({{.09f, 0}, {.09f, .03f}, {.07f, .03f}, {0, .01f}}, black, 16, at({.31f, .72f, 1.f}) * Mat4::rotation_y(kHalfPi));
        a.box({-.45f, -.05f, 1.24f}, {.5f, .5f, .06f}, grey, .02f);
    }

    // Seven-metre class boat resting on the stern ramp, bow outboard-in.
    void tender() {
        auto a = block("Rigid inflatable", rib).in(at({-14.0f, 0, .98f}) * Mat4::rotation_y(-.176f));
        const float L = 3.05f, W = .92f, r = .235f;
        std::vector<Vec3> collar;
        for (float x : {-L, -1.6f, 0.f, 1.2f}) collar.push_back({x, -W, .28f});
        for (int i = 0; i <= 10; i++) {
            float t = lerpf(-kHalfPi + .18f, kHalfPi - .18f, i / 10.f);
            collar.push_back({1.55f + 1.42f * std::cos(t), W * std::sin(t), .3f + .2f * std::cos(t)});
        }
        for (float x : {1.2f, 0.f, -1.6f, -L}) collar.push_back({x, W, .28f});
        a.pipe(collar, r, orange, 20, 4);
        for (float s : sides) {
            a.lathe({{r, 0}, {.15f, .16f}, {.05f, .27f}, {0, .28f}}, orange, 20, at({-L, s * W, .28f}) * Mat4::rotation_y(-kHalfPi));
            a.beam({-2.6f, s * (W + r), .28f}, {1.1f, s * (W + r), .28f}, .02f, .09f, black);
            for (float x : {-2.f, -.6f, .8f}) a.ring(at({x, s * W, .28f}) * Mat4::rotation_y(kHalfPi), r + .003f, .008f, black, 24, 6);
        }
        a.sheet(30, 14, grey, [&](float u, float v) {
            float x = lerpf(-L, 2.75f, u), y = 2 * v - 1, taper = 1 - std::pow(saturate(x / 2.9f), 2.6f);
            return Vec3{x, y * W * taper, lerpf(-.42f + .5f * std::pow(saturate(x / 2.8f), 2.f), .16f, std::pow(std::abs(y), 1.1f))};
        }, -Z);
        a.sheet(20, 6, black, [&](float u, float v) {
            float x = lerpf(-L, 2.5f, u);
            return Vec3{x, (2 * v - 1) * W * (1 - std::pow(saturate(x / 2.9f), 2.6f)), .17f};
        }, Z);
        a.quad({-L, W, -.3f}, {-L, -W, -.3f}, {-L, -W, .42f}, {-L, W, .42f}, grey);
        a.box({.15f, 0, .58f}, {.55f, .75f, .85f}, grey, .06f);
        a.sheet(1, 8, glass, [&](float u, float v) { return Vec3{.36f - .16f * u, (v - .5f) * .7f, 1.f + .36f * u}; }, X);
        a.ring(at({-.17f, .05f, .82f}) * Mat4::rotation_y(1.2f), .17f, .014f, black, 24, 6);
        for (float x : {-.75f, -1.5f}) {
            a.box({x, 0, .42f}, {.6f, .42f, .5f}, grey, .05f);
            a.box({x, 0, .71f}, {.64f, .46f, .12f}, black, .05f);
            a.box({x - .3f, 0, .92f}, {.08f, .4f, .34f}, black, .035f);
        }
        a.box({-2.75f, 0, .5f}, {.6f, 1.05f, .5f}, grey, .1f);
        for (float s : sides) {
            a.rod({-2.4f, s * .62f, .2f}, {-2.6f, s * .5f, 1.75f}, .028f, steel, 10);
            a.rod({-1.95f, s * .62f, .2f}, {-2.6f, s * .5f, 1.6f}, .022f, steel, 10);
        }
        a.rod({-2.6f, -.5f, 1.75f}, {-2.6f, .5f, 1.75f}, .028f, steel, 10);
        a.lathe({{0, 0}, {.05f, 0}, {.05f, .12f}, {0, .14f}}, lampRed, 12, at({-2.6f, 0, 1.78f}));
        // Handling davit beside the notch.
        auto c = block("Boat crane", rib);
        c.lathe({{.26f, 0}, {.26f, .05f}, {.17f, .1f}, {.17f, 1.5f}, {.22f, 1.55f}, {.22f, 1.75f}, {0, 1.75f}}, white, 24, at({-9.75f, -2.15f, deck(-9.75f)}));
        Vec3 k{-9.75f, -2.15f, deck(-9.75f) + 1.7f};
        c.beam(k, k + Vec3{-2.5f, .55f, .95f}, .2f, .26f, white);
        c.beam(k + Vec3{-2.4f, .53f, .92f}, k + Vec3{-3.9f, .86f, .9f}, .15f, .19f, white);
        c.rod(k + Vec3{-.1f, .02f, -.5f}, k + Vec3{-1.5f, .33f, .45f}, .06f, steel, 14);
        wire.line(k + Vec3{-3.85f, .85f, .82f}, k + Vec3{-3.85f, .85f, .1f}, .009f);
        c.ball(k + Vec3{-3.85f, .85f, .05f}, Vec3{.07f, .07f, .1f}, orange, 12);
    }

    void railings() {
        auto a = block("Guard rails and rafts", rails);
        for (float s : sides) {
            Vec3 prev;
            for (int i = 0; i <= 28; i++) {
                float x = lerpf(-17.7f, 17.1f, i / 28.f), y = s * (std::max(.05f, half(x, sheer(x)) - .12f)), z = sheer(x);
                float h = x > 12 ? .72f : 1.02f;
                Vec3 p{x, y, z};
                a.rod(p, p + Z * h, .021f, alloy, 8);
                if (i)
                    for (float k : {.36f, .68f, 1.f}) {
                        Vec3 q0 = prev + Z * (k * (prev.x > 12 ? .72f : 1.02f)), q1 = p + Z * (k * h);
                        if (k == 1) a.rod(q0, q1, .019f, alloy, 8);
                        else wire.line(q0, q1, .006f);
                    }
                prev = p;
            }
            a.railing({{-6.9f, s * 2.36f, 4.8f}, {-1.2f, s * 2.36f, 4.8f}}, .98f, 3, 1.15f, .018f, alloy);
            a.railing({{-1.2f, s * 2.36f, 4.8f}, {5.f, s * 2.36f, 4.8f}, {6.6f, s * 1.2f, 4.8f}}, .6f, 1, 1.2f, .016f, alloy);
            // Raft canisters racked in pairs along the house top.
            for (float x : {-6.3f, -4.75f}) {
                auto raft = a.in(at({x + .05f, s * 1.92f, 5.22f}) * Mat4::rotation_y(kHalfPi));
                raft.lathe({{0, -.62f}, {.2f, -.62f}, {.3f, -.52f}, {.3f, -.03f}, {.325f, -.03f}, {.325f, .03f}, {.3f, .03f}, {.3f, .52f}, {.2f, .62f}, {0, .62f}}, radome, 28);
                for (float d : {-.33f, .33f}) {
                    raft.ring(at(Z * d), .305f, .013f, black, 28, 6);
                    a.box({x + .05f + d, s * 1.92f, 4.88f}, {.06f, .56f, .16f}, steel);
                }
            }
        }
        a.railing({{-6.9f, 2.36f, 4.8f}, {-6.9f, -2.36f, 4.8f}}, .98f, 3, 1.1f, .018f, alloy);
        // Bow staff and ensign staff.
        a.rod({17.3f, 0, 4.3f}, {17.55f, 0, 5.9f}, .02f, alloy, 8);
        for (float s : sides) a.box({-17.4f, s * 2.9f, deck(-17.4f) + .35f}, {.5f, .5f, .6f}, white, .04f);
    }

    void build() {
        hullPlating();
        weatherDecks();
        superstructure();
        latticeMast();
        gunMount();
        tender();
        railings();
        for (auto* r : {&wire, &rope}) out.curves.push_back(std::move(r->set));
        launch(168000, 20, 4);
        sea({{.0028f, .0078f, .0112f}, {.13f, .32f, .35f}, 23, 12, .26f + .3f * saturate(env.wind_damage), 2.7f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "coast_guard_patrol_cutter";
    out.category = "vehicle.maritime";
    Cutter{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coast_guard_patrol_cutter", "vehicle.maritime",
                    "36 m fast patrol cutter with racing slash, raked bridge, lattice radar mast and stern boat ramp",
                    generate)
