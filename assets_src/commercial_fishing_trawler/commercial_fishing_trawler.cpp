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

// Round-bilge stern trawler, 24 m overall and 7.4 m beam, raised foredeck forward.
struct Trawler : Yard {
    static constexpr float stern = -12, deckZ = 1.02f, breakX = 4.7f;
    float beam = 3.7f;

    PartId shell = out.register_part("Welded shell plating", "vessel.hull");
    PartId decks = out.register_part("Weather decks", "vessel.deck");
    PartId house = out.register_part("Deckhouse and wheelhouse", "vessel.superstructure");
    PartId window = out.register_part("Wheelhouse glazing", "vessel.glass");
    PartId gear = out.register_part("Gantry, masts and winches", "vessel.deck_gear");
    PartId net = out.register_part("Trawl net and rope", "vessel.fishing_gear");
    PartId cargo = out.register_part("Fish totes and buoys", "vessel.cargo");
    PartId wires = out.register_part("Standing and running rigging", "vessel.rigging");
    PartId fit = out.register_part("Rails and fittings", "vessel.fittings");

    Vec3 topside = clamp({params.get_float("paint_r", .009f), params.get_float("paint_g", .025f),
                          params.get_float("paint_b", .066f)}, 0, 1);
    Mat plating = finish("hull_enamel", {.rgb = topside, .nir = .07f, .rough = .42f, .coat = .32f,
                                         .detail = D::CorrugatedMetal, .bump = .008f, .scale = 9});
    Mat white = finish("house_enamel", {.rgb = {.6f, .605f, .575f}, .nir = .6f, .rough = .43f, .coat = .3f,
                                        .detail = D::CorrugatedMetal, .bump = .006f, .scale = 7,
                                        .grime = {.32f, .235f, .15f}});
    Mat topGrey = finish("house_top_grey", {.rgb = {.3f, .315f, .31f}, .nir = .32f, .rough = .66f, .coat = .06f,
                                            .detail = D::RustedMetal, .bump = .02f, .scale = 11,
                                            .grime = {.14f, .11f, .075f}});
    Mat buff = finish("gantry_buff", {.rgb = {.46f, .245f, .043f}, .nir = .47f, .rough = .52f, .coat = .18f,
                                      .detail = D::CorrugatedMetal, .bump = .012f, .scale = 16,
                                      .grime = {.17f, .062f, .022f}});
    Mat green = finish("deck_paint", {.rgb = {.055f, .098f, .078f}, .nir = .13f, .rough = .74f,
                                      .detail = D::RustedMetal, .bump = .05f, .scale = 14,
                                      .grime = {.12f, .062f, .034f}});
    Mat inner = finish("bulwark_lining", {.rgb = {.37f, .385f, .36f}, .nir = .39f, .rough = .6f, .coat = .08f,
                                          .detail = D::RustedMetal, .bump = .02f, .scale = 9,
                                          .grime = {.2f, .1f, .048f}});
    Mat black = finish("black_fittings", {.rgb = {.018f, .018f, .019f}, .nir = .03f, .rough = .58f, .coat = .1f,
                                          .detail = D::CorrugatedMetal, .bump = .02f, .scale = 30,
                                          .grime = {.09f, .045f, .024f}});
    Mat rust = finish("scaled_rust", {.rgb = {.056f, .035f, .023f}, .nir = .09f, .rough = .86f, .detail = D::RustedMetal,
                                      .bump = .16f, .scale = 24, .grime = {.05f, .027f, .016f}});
    Mat zinc = mat_id(B::GalvanizedSteel);
    Mat rubber = finish("tire_rubber", {.rgb = {.014f, .014f, .015f}, .nir = .026f, .rough = .84f});
    Mat gasket = finish("window_gasket", {.rgb = {.014f, .014f, .015f}, .nir = .02f, .rough = .6f});
    Mat glass = glazing("wheelhouse_glass", {.52f, .62f, .6f}, .34f);
    Mat cabin = finish("wheelhouse_lining", {.rgb = {.105f, .083f, .058f}, .nir = .2f, .rough = .75f});
    Mat orange = finish("safety_orange", {.rgb = {.62f, .115f, .012f}, .nir = .6f, .rough = .47f, .coat = .2f});
    Mat radome = finish("radome_gelcoat", {.rgb = {.67f, .67f, .65f}, .nir = .66f, .rough = .3f, .coat = .5f});
    Mat blue = finish("tote_blue", {.rgb = {.022f, .105f, .27f}, .nir = .33f, .rough = .55f, .coat = .12f});
    Mat mesh = finish("net_twine_green", {.rgb = {.018f, .125f, .072f}, .nir = .29f, .rough = .88f});
    Mat bulk = finish("net_mass", {.rgb = {.011f, .058f, .036f}, .nir = .16f, .rough = .95f,
                                   .detail = D::ForestDuff, .bump = .4f, .scale = 34});
    Mat tan = finish("manila_rope", {.rgb = {.33f, .235f, .125f}, .nir = .42f, .rough = .9f});
    Mat poly = finish("polypropylene_rope", {.rgb = {.04f, .19f, .36f}, .nir = .4f, .rough = .7f});
    Mat cable = finish("wire_rope", {.rgb = {.09f, .085f, .078f}, .nir = .11f, .rough = .52f, .metal = .55f});
    Mat plank = [&] {
        auto m = out.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = "sheathing_plank";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .108f, .076f}, .24f);
        m.weathering_tint = {.07f, .06f, .05f};
        m.roughness = .72f;
        return out.custom_materials.register_material(m);
    }();
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat lens = finish("floodlight_lens", {.rgb = {.62f, .64f, .62f}, .nir = .55f, .rough = .12f, .metal = .4f, .coat = .8f});

    Rigging wire{"Standing and running wire", cable, wires};
    Rigging twine{"Net twine", mesh, net};
    Rigging manila{"Manila mooring line", tan, net};
    Rigging polyline{"Polypropylene warps", poly, net};

    float sheer(float x) const {
        return 1.98f + 2.42f * std::pow(saturate((x + 1.5f) / 13.5f), 1.45f) + .1f * std::pow(saturate(-x / 12), 2.f);
    }
    float foredeck(float x) const { return 2.5f + .085f * (x - breakX); }
    float deck(float x) const { return x < breakX ? deckZ : foredeck(x); }
    float keel(float x) const { return -2.65f + .3f * saturate((x + 12) / 22); }
    float stem(float z) const { return z > 0 ? 10.05f + .44f * z : 10.05f - .33f * z * z * .6f; }
    float half(float x, float z) const {
        float hz = saturate((z + 2.6f) / 6.6f);
        float s = saturate((x - 1.f) / (stem(z) - 1.f));
        float plan = 1 - std::pow(s, lerpf(1.55f, 3.7f, hz));
        float q = saturate((-3 - x) / 9);
        float run = 1 - lerpf(.95f, .05f, smoothstep(.05f, .5f, hz)) * q * q;
        float t = saturate((z - keel(x)) / 2.05f);
        float bilge = std::sqrt(1 - std::pow(1 - t, 2.5f));
        // Shell plate dishes slightly between frames and longitudinals.
        float dish = .011f * sq(std::sin(kPi * x / .62f)) * sq(std::sin(kPi * z / 1.15f)) * (1 - s * s);
        return beam * plan * run * bilge * (1 + .012f * z) + .035f - dish;
    }
    float aft(float z) const { return stern - .05f * z; }
    static float sq(float x) { return x * x; }

    struct Weep {
        float x, z, width, length, strength;
    };
    std::vector<Weep> weeps(Seed s) const {
        Rng rng(s);
        std::vector<Weep> list;
        for (float x : {-10.2f, -8.1f, -6.f, -3.9f, -1.8f, .4f, 2.4f}) {
            float len = rng.range(.6f, 1.2f), power = rng.range(.65f, 1.f);
            list.push_back({x, deckZ + .05f, .13f, len, power});
        }
        list.push_back({10.1f, 2.75f, .16f, 1.7f, 1.2f});
        for (int i = 0; i < 74; i++) {
            float x = rng.range(-11.8f, 10.8f);
            bool rail = rng.chance(.5f);
            float z = rail ? sheer(x) - .16f : rng.range(.7f, 1.5f);
            float w = rng.range(.018f, .07f), len = rng.range(.2f, 1.05f), power = rng.range(.2f, .85f);
            list.push_back({x, z, w, len, power});
        }
        return list;
    }

    void shellPlating() {
        auto keelLine = [&](float x) { return keel(x); };
        auto rail = [&](float x) { return sheer(x); };
        for (float side : sides) {
            auto sources = weeps(seed.child("weep", side > 0));
            Vec3 shift = Rng(seed.child("patina", side > 0)).unit_sphere() * 23;
            float decay = .35f + .9f * wear;
            auto corrode = [&](Vec3 base, Vec3 p, float amount) {
                float x = p.x, z = p.z, r = 0;
                for (const auto& w : sources) {
                    float below = w.z - z;
                    if (below < -.03f || below > 3.2f * w.length) continue;
                    float path = w.x + .035f * gradient_noise({x * 2, z * 3.1f, w.x * 5});
                    r += w.strength * bell((x - path) / (w.width * (1 + .7f * below))) * std::exp(-below / w.length);
                }
                float seam = bell((z - 1.62f - .05f * x) / .02f) + bell((std::fmod(x + 30, 3.1f) - 1.5f) / .02f);
                float pits = smoothstep(.2f, .62f, fbm(p * 2.3f + shift, 4) + .28f * seam);
                r = saturate(decay * (1.35f * r + .85f * pits) * amount);
                float mottling = fbm(p * Vec3{.8f, 1, 2.2f} + shift, 3);
                float scuff = smoothstep(.3f, .6f, gradient_noise(p * Vec3{1.3f, 1, 12} + shift)) * bell((z - 1.1f) / .7f);
                Vec3 c = base * (1 + .5f * mottling) + Vec3(.03f * wear * saturate(mottling + .25f) + .07f * scuff * wear);
                Vec3 oxide = lerp(Vec3{.215f, .073f, .022f}, Vec3{.095f, .034f, .016f},
                                  saturate(.5f + gradient_noise(p * 9 + shift)));
                c = lerp(c, oxide, .93f * r);
                float bloom = lerpf(.09f, .19f, r) + .6f * base.x;
                return Vec4(c, bloom);
            };
            auto a = block("Hull topsides", shell);
            auto top = [&](Vec3 p) { return corrode(topside, p, 1); };
            auto boot = [&](Vec3 p) {
                Vec3 q = p * 7 + shift;
                float slime = smoothstep(-.15f, .35f, gradient_noise(q) + .4f - 2.4f * std::max(0.f, p.z));
                Vec4 c = corrode({.017f, .017f, .018f}, p, .45f);
                Vec3 rgb = lerp(c.xyz(), {.034f, .046f, .016f}, .75f * slime);
                return Vec4(rgb, lerpf(c.w, .16f, slime));
            };
            auto antifoul = [&](Vec3 p) {
                Vec4 c = corrode({.17f, .028f, .018f}, p, .35f);
                Vec3 weed = lerp(c.xyz(), {.045f, .055f, .02f}, .7f * smoothstep(-.7f, .0f, p.z + .3f * gradient_noise(p * 4)));
                return Vec4(weed, c.w);
            };
            Vec3 toward{0, side, 0};
            a.sheet(150, 18, plating, [&](float u, float v) { return skin(*this, u, v, keelLine, level(-.16f), side); }, toward, antifoul);
            a.sheet(300, 9, plating, [&](float u, float v) { return skin(*this, u, v, level(-.16f), level(.34f), side); }, toward, boot);
            a.sheet(560, 62, plating, [&](float u, float v) { return skin(*this, u, v, level(.34f), rail, side); }, toward, top);
            // Transom, open between the quarters for the stern ramp.
            a.sheet(26, 36, plating, [&](float u, float v) {
                float z = lerpf(keel(stern) + .02f, deckZ - .02f, v), x = stern - .05f * z;
                return Vec3{x, side * u * half(x, z), z};
            }, -X, [&](Vec3 p) { return p.z < -.16f ? antifoul(p) : p.z < .34f ? boot(p) : top(p); });
            a.sheet(14, 12, plating, [&](float u, float v) {
                float z = lerpf(deckZ - .02f, sheer(stern), v), x = stern - .05f * z;
                return Vec3{x, side * lerpf(1.45f, half(x, z), u), z};
            }, -X, top);

            auto b = block("Bulwark lining and rubbing strakes", shell);
            b.sheet(150, 6, inner, [&](float u, float v) {
                return skin(*this, u, v, [&](float x) { return deck(x) - .06f; }, rail, side, .075f);
            }, -toward);
            b.quad({stern + .02f, side * 1.45f, deckZ}, {stern + .02f, side * (half(stern, 1.6f) - .05f), deckZ},
                   {stern - .02f, side * (half(stern, 1.9f) - .05f), sheer(stern)}, {stern - .02f, side * 1.45f, sheer(stern)}, inner);
            // Flat cap rail along the bulwark.
            for (float up : {1.f, -1.f})
                b.sheet(170, 1, black, [&](float u, float v) {
                    Vec3 p = skin(*this, u, 1, rail, rail, side, lerpf(-.045f, .15f, v));
                    p.z += up * .022f;
                    return p;
                }, Z * up);
            for (float inset : {-.045f, .15f})
                b.sheet(170, 1, black, [&](float u, float v) {
                    Vec3 p = skin(*this, u, 1, rail, rail, side, inset);
                    p.z += lerpf(-.022f, .022f, v);
                    return p;
                }, toward * (inset < 0 ? 1.f : -1.f));
            auto strake = [&](float z0, float rise, float u1, float r) {
                b.sheet(170, 7, black, [&](float u, float v) {
                    auto h = [&](float x) { return z0 + rise * std::pow(saturate((x + 2) / 13), 1.6f); };
                    Vec3 p = skin(*this, u * u1, 0, h, h, side);
                    float w = (v - .5f) * kPi;
                    return p + Vec3{0, side * (r * std::cos(w) - .01f), r * std::sin(w)};
                }, toward);
            };
            strake(.96f, 1.35f, .985f, .085f);
            strake(.47f, .4f, .7f, .06f);
            // Freeing ports with hinged flaps, above the scuppers that feed the streaks.
            for (float x : {-10.2f, -8.1f, -6.f, -3.9f, -1.8f, .4f, 2.4f}) {
                Vec3 p{x, side * (half(x, 1.27f) + .012f), 1.27f};
                b.box(p, {.72f, .03f, .3f}, black, .012f);
                b.box(p + toward * .02f, {.6f, .022f, .2f}, gasket, .004f);
                for (float dx : {-.2f, .2f}) b.rod(p + Vec3{dx, side * .03f, .13f}, p + Vec3{dx, side * .03f, -.1f}, .012f, rust, 6);
            }
            for (int i = 0; i < 26; i++) {
                float x = -11.4f + .84f * i;
                if (x > 10.2f) break;
                float z = deck(x), h = sheer(x) - z - .05f, y = half(x, z + .3f) - .075f;
                if (h < .3f) continue;
                float yt = half(x, sheer(x)) - .09f;
                b.beam({x, side * (y - .2f), z}, {x, side * (yt - .02f), z + h}, .012f, .16f, inner, toward);
            }
            // Name forward and registration below it.
            float nameX = side > 0 ? 9.35f : 5.75f;
            auto onHull = [&](Vec2 q) {
                float x = nameX - side * q.x, z = 2.02f + q.y + .06f * (x - 5.7f);
                return Vec3{x, side * (half(x, z) + .006f), z};
            };
            b.letters("NORTHERN GANNET", .33f, .045f, white, onHull, toward);
            auto number = [&](Vec2 q) {
                float x = side > 0 ? 8.2f - q.x : 6.6f + q.x, z = 1.1f + q.y;
                return Vec3{x, side * (half(x, z) + .006f), z};
            };
            b.letters("FV 2417", .3f, .042f, white, number, toward);
            // Stocked anchor hard up in its hawse pipe.
            Vec3 h{10.05f, side * half(10.05f, 2.85f), 2.85f};
            b.ring(at(h + toward * .02f) * Mat4::rotation_x(kHalfPi), .17f, .05f, black);
            b.beam(h + toward * .05f, h + Vec3{-.12f, side * -.03f, -.72f}, .09f, .13f, rust, toward);
            for (float s : sides)
                b.beam(h + Vec3{-.12f, side * -.02f, -.72f}, h + Vec3{-.12f + s * .4f, side * .06f, -.3f}, .05f, .17f, rust, toward);
            // Old tire fenders slung from the rail.
            for (float x : {-9.1f, -4.9f, -.6f, 3.4f}) {
                float z = .92f, y = side * (half(x, z) + .16f);
                b.lathe({{.21f, -.085f}, {.24f, -.1f}, {.34f, -.115f}, {.405f, -.1f}, {.43f, -.082f}, {.432f, -.034f}, {.42f, -.031f},
                         {.42f, -.022f}, {.433f, -.019f}, {.433f, .019f}, {.42f, .022f}, {.42f, .031f}, {.432f, .034f}, {.43f, .082f},
                         {.405f, .1f}, {.34f, .115f}, {.24f, .1f}, {.21f, .085f}, {.27f, .06f}, {.35f, .05f}, {.37f, 0},
                         {.35f, -.05f}, {.27f, -.06f}, {.21f, -.085f}}, rubber, 36, at({x, y, z}) * Mat4::rotation_x(kHalfPi));
                manila.line({x - .05f, side * (half(x, sheer(x)) + .05f), sheer(x)}, {x - .02f, y, z + .43f}, .014f);
            }
        }
        auto c = block("Stem bar and keel", shell);
        std::vector<Vec3> bar;
        for (float z = -2.3f; z < 4.36f; z += .37f) bar.push_back({stem(z) - .02f, 0, z});
        bar.push_back({stem(4.36f), 0, 4.36f});
        c.pipe(bar, .065f, black, 10, 3);
        c.box({-1.5f, 0, -2.6f}, {21, .22f, .34f}, black, .03f);
        c.box({-11.2f, 0, -1.3f}, {.9f, .12f, 2.3f}, black, .04f);
        // Stern ramp cheeks and roller.
        c.quad({stern - .06f, 1.45f, deckZ + .01f}, {stern - .06f, -1.45f, deckZ + .01f}, {stern + 1.7f, -1.45f, deckZ + .035f},
               {stern + 1.7f, 1.45f, deckZ + .035f}, rust, 12, 8);
        c.rod({stern - .06f, -1.42f, deckZ - .02f}, {stern - .06f, 1.42f, deckZ - .02f}, .13f, rust, 18);
        for (float s : sides) c.box({stern + .02f, s * 1.47f, deckZ + .5f}, {.16f, .13f, 1.05f}, black, .015f);
        auto sternText = [&](Vec2 q) { return Vec3{stern - .05f * (.52f + q.y) - .008f, 1.43f - q.x, .5f + q.y}; };
        c.letters("NORTHERN GANNET", .24f, .034f, white, sternText, -X);
    }

    void weatherDecks() {
        auto a = block("Steel decks", decks);
        a.sheet(70, 34, green, [&](float u, float v) {
            float x = lerpf(stern, breakX + .1f, u);
            return Vec3{x, (2 * v - 1) * (half(x, deckZ) - .05f), deckZ - .035f + .05f * (1 - sq(2 * v - 1))};
        }, Z);
        a.sheet(46, 26, green, [&](float u, float v) {
            float x = lerpf(breakX, 11.3f, u);
            return Vec3{x, (2 * v - 1) * std::max(0.f, half(x, foredeck(x)) - .05f), foredeck(x) + .06f * (1 - sq(2 * v - 1))};
        }, Z);
        a.sheet(20, 6, white, [&](float u, float v) {
            float y = (2 * u - 1) * (half(breakX, 1.8f) - .08f);
            return Vec3{breakX, y, lerpf(deckZ - .05f, foredeck(breakX) + .05f, v)};
        }, -X);
        // Sacrificial planking over the working deck, laid fore and aft.
        Rng rng(seed.child("planks"));
        for (int i = -21; i <= 21; i++) {
            float y = i * .152f, x = -10.2f;
            while (x < -.15f) {
                float len = rng.range(2.2f, 4.1f), end = std::min(-.12f, x + len);
                float tone = rng.range(-.75f, .75f), lift = rng.range(-.004f, .004f);
                if (std::abs(y) < half(x, deckZ) - .32f)
                    a.box({.5f * (x + end), y, deckZ + .032f + lift}, {end - x - .008f, .143f, .045f}, plank, .006f, tone);
                x = end;
                if (end > -.2f) break;
            }
        }
        // Fish hold hatch with dogged cover.
        auto h = block("Hold hatch", decks).in(at({-3.5f, 0, deckZ}));
        for (float s : sides) {
            h.box({0, s * .86f, .24f}, {1.75f, .05f, .5f}, buff);
            h.box({s * .85f, 0, .24f}, {.05f, 1.7f, .5f}, buff);
            for (float dx : {-.5f, 0.f, .5f}) h.box({dx, s * .92f, .42f}, {.06f, .1f, .13f}, zinc, .01f);
        }
        h.box({0, 0, .53f}, {1.85f, 1.84f, .08f}, green, .02f);
        for (float dx : {-.42f, .42f}) h.box({dx, 0, .585f}, {.07f, 1.7f, .05f}, green, .01f);
        h.lathe({{0, .57f}, {.3f, .57f}, {.3f, .64f}, {.25f, .67f}, {0, .67f}}, zinc, 24);
    }

    void superstructure() {
        const float base = deckZ - .03f, roof = 3.34f, bridge = 5.62f;
        auto a = block("Deckhouse", house);
        auto g = a;
        // Lower house: port and starboard sides, after end with weathertight doors.
        const float x0 = .15f, x1 = 6.35f, w = 2.62f;
        for (float side : sides) {
            Vec3 p{side > 0 ? x1 : x0, side * w, base}, q{side > 0 ? x0 : x1, side * w, base};
            std::vector<Vec4> ports;
            for (float x : {2.5f, 3.7f}) {
                float u = (x - x0) / (x1 - x0), r = .036f;
                if (side > 0) u = 1 - u;
                ports.push_back({u - r, u + r, .57f, .76f});
            }
            std::sort(ports.begin(), ports.end(), [](Vec4 s, Vec4 t) { return s.x < t.x; });
            g.wall(p, q, {q.x, q.y, roof}, {p.x, p.y, roof}, ports, white, glass, zinc);
            // Weathertight side door: dished leaf, coaming, dogs and hinges.
            auto door = g.in(at({1.15f, side * (w + .012f), base + .22f}) * mirrored(side));
            door.box({0, 0, .92f}, {.86f, .035f, 1.86f}, white, .012f);
            door.box({0, .028f, .92f}, {.7f, .035f, 1.7f}, white, .03f);
            for (float dz : {.25f, .92f, 1.6f}) {
                door.box({-.4f, .045f, dz}, {.13f, .03f, .06f}, zinc, .006f);
                door.rod({.3f, .05f, dz}, {.42f, .05f, dz + .06f}, .014f, zinc, 8);
            }
            door.ring(at({0, .05f, 1.32f}) * Mat4::rotation_x(kHalfPi), .14f, .022f, zinc, 24, 8);
            door.lathe({{0, 0}, {.13f, 0}, {.13f, .006f}, {0, .006f}}, gasket, 24, at({0, .046f, 1.32f}) * Mat4::rotation_x(-kHalfPi));
            g.rod({.8f, side * (w + .07f), 2.35f}, {5.9f, side * (w + .07f), 2.35f}, .018f, zinc, 8);
            for (float x : {1.7f, 3.1f, 4.5f, 5.8f}) g.rod({x, side * w, 2.35f}, {x, side * (w + .07f), 2.35f}, .012f, zinc, 6);
            // Lifebuoy bracketed to the house side.
            g.as(cargo).lifeRing(at({4.75f, side * (w + .09f), 2.72f}) * Mat4::rotation_x(kHalfPi), .31f, orange, radome);
            // Vertical exhaust trunk behind the wheelhouse.
            g.box({.75f, side * 1.75f, roof + .8f}, {.62f, .55f, 1.7f}, white, .06f);
            g.box({.75f, side * 1.75f, roof + 1.52f}, {.66f, .59f, .24f}, black, .05f);
            g.pipe({{.75f, side * 1.75f, roof + 1.6f}, {.75f, side * 1.75f, roof + 2.1f}, {.6f, side * 1.75f, roof + 2.4f}, {.3f, side * 1.75f, roof + 2.55f}}, .1f, black, 14);
            for (int i = 0; i < 6; i++) g.box({.43f, side * 1.75f, roof + .45f + .12f * i}, {.03f, .42f, .04f}, black, .005f);
        }
        g.wall({x0, w, base}, {x0, -w, base}, {x0, -w, roof}, {x0, w, roof}, {{.44f, .56f, .55f, .76f}}, white, glass, zinc);
        g.wall({x1, -w, base}, {x1, w, base}, {x1, w, roof}, {x1, -w, roof}, {}, white, glass, zinc);
        // Boat deck overhangs the house by a hand's breadth, with a rolled gutter.
        g.box({3.15f, 0, roof + .03f}, {6.75f, 5.56f, .07f}, white, .02f);
        g.as(decks).box({3.15f, 0, roof + .072f}, {6.6f, 5.4f, .02f}, green, .004f);

        // Wheelhouse with forward-raked windows.
        const float f0 = 6.05f, f1 = 6.55f, back = 2.3f, wb = 2.25f, wt = 2.2f, zb = roof + .07f;
        const float flat = 1.35f;
        std::array<Vec3, 6> lo{Vec3{back, wb, zb}, {f0 - .7f, wb, zb}, {f0, flat, zb}, {f0, -flat, zb}, {f0 - .7f, -wb, zb}, {back, -wb, zb}};
        std::array<Vec3, 6> hi{Vec3{back, wt, bridge}, {f1 - .75f, wt, bridge}, {f1, flat, bridge}, {f1, -flat, bridge}, {f1 - .75f, -wt, bridge}, {back, -wt, bridge}};
        auto side = [&](int i, int j, const std::vector<Vec4>& holes) { g.wall(lo[i], lo[j], hi[j], hi[i], holes, white, glass, gasket, .06f); };
        side(1, 0, {{.04f, .3f, .47f, .87f}, {.35f, .61f, .47f, .87f}});
        side(2, 1, {{.08f, .92f, .44f, .88f}});
        side(3, 2, {{.02f, .34f, .44f, .88f}, {.36f, .64f, .44f, .88f}, {.66f, .98f, .44f, .88f}});
        side(4, 3, {{.08f, .92f, .44f, .88f}});
        side(5, 4, {{.39f, .65f, .47f, .87f}, {.7f, .96f, .47f, .87f}});
        side(0, 5, {{.12f, .4f, .48f, .84f}, {.6f, .88f, .48f, .84f}});
        for (float s : sides) {
            auto d = g.in(at({2.95f, s * (wb + .005f), zb + .06f}) * mirrored(s));
            d.box({0, 0, .98f}, {.8f, .05f, 1.95f}, white, .015f);
            d.box({0, .03f, 1.4f}, {.46f, .012f, .56f}, gasket, .006f);
            d.rod({-.3f, .06f, .9f}, {-.3f, .06f, 1.15f}, .015f, zinc, 8);
        }
        std::vector<Vec2> plan{{1.95f, -2.45f}, {6.1f, -2.45f}, {6.95f, -1.5f}, {6.95f, 1.5f}, {6.1f, 2.45f}, {1.95f, 2.45f}};
        g.plate(plan, .09f, white, at({0, 0, bridge + .045f}));
        std::vector<Vec2> crown;
        for (Vec2 p : plan) crown.push_back({4.3f + .9f * (p.x - 4.3f), .9f * p.y});
        g.plate(crown, .05f, topGrey, at({0, 0, bridge + .1f}));
        // Visible interior through the glass: sole, console, chair, helm.
        auto in = block("Wheelhouse interior", house);
        in.box({4.1f, 0, zb + .02f}, {3.5f, 4.3f, .04f}, cabin);
        in.box({2.42f, 0, zb + .6f}, {.06f, 4.3f, 1.1f}, cabin);
        in.box({5.35f, 0, zb + .5f}, {.7f, 3.2f, .95f}, cabin, .03f);
        for (float y : {-.95f, -.3f, .4f, 1.f}) in.box({5.42f, y, zb + 1.13f}, {.1f, .42f, .3f}, gasket, .01f);
        in.ring(at({4.92f, .1f, zb + .95f}) * Mat4::rotation_y(kHalfPi), .27f, .02f, zinc);
        in.box({4.3f, .1f, zb + .72f}, {.5f, .5f, .12f}, gasket, .04f);
        in.box({4.06f, .1f, zb + 1.05f}, {.1f, .48f, .62f}, gasket, .04f);
        in.rod({4.3f, .1f, zb}, {4.3f, .1f, zb + .68f}, .05f, zinc);

        // Boat deck rails, ladder, raft canisters and ventilators.
        auto r = block("Rails and boat deck outfit", fit);
        for (float s : sides) {
            r.railing({{6.3f, s * 2.68f, roof + .07f}, {-.1f, s * 2.68f, roof + .07f}}, .95f, 3, 1.05f, .019f, white);
            // Life raft in its two-piece canister on a cradle.
            auto raft = r.as(cargo).in(at({1.55f, s * 2.2f, roof + .42f}) * Mat4::rotation_y(kHalfPi));
            raft.lathe({{0, -.55f}, {.2f, -.55f}, {.28f, -.47f}, {.28f, -.02f}, {.3f, -.02f}, {.3f, .02f}, {.28f, .02f}, {.28f, .47f}, {.2f, .55f}, {0, .55f}}, radome, 28);
            for (float dz : {-.3f, .3f}) {
                raft.ring(at({0, 0, dz}), .285f, .012f, gasket, 28, 6);
                r.box({1.55f + dz, s * 2.2f, roof + .12f}, {.06f, .5f, .14f}, zinc);
            }
            // Bow bulwark top rail.
            r.box({6.75f, s * 2.0f, foredeck(6.75f) + .3f}, {.34f, .5f, .5f}, white, .03f);
        }
        r.railing({{-.1f, 2.68f, roof + .07f}, {-.1f, .5f, roof + .07f}}, .95f, 3, 1.05f, .019f, white);
        r.railing({{-.1f, -.1f, roof + .07f}, {-.1f, -2.68f, roof + .07f}}, .95f, 3, 1.05f, .019f, white);
        r.ladder({.02f, .2f, deckZ}, {.02f, .2f, roof + .9f}, Y, .42f, zinc);
        r.railing({{2.1f, -2.1f, bridge + .09f}, {2.1f, 2.1f, bridge + .09f}}, .35f, 1, 1.f, .016f, white);
    }

    void foredeckGear() {
        auto a = block("Windlass and mooring", gear);
        float z = foredeck(8.3f) + .05f;
        a.box({8.3f, 0, z + .06f}, {1.1f, 1.5f, .12f}, buff);
        for (float s : sides) {
            a.lathe({{.3f, 0}, {.3f, .05f}, {.14f, .1f}, {.14f, .34f}, {.3f, .39f}, {.3f, .44f}, {0, .44f}}, rust, 24,
                    at({8.3f, s * .1f, z + .48f}) * Mat4::rotation_x(s * -kHalfPi));
            a.lathe({{.1f, 0}, {.19f, .04f}, {.12f, .16f}, {.19f, .29f}, {0, .3f}}, zinc, 20,
                    at({8.3f, s * .72f, z + .48f}) * Mat4::rotation_x(s * -kHalfPi));
            a.box({8.3f, s * .62f, z + .3f}, {.46f, .06f, .55f}, buff, .02f);
            a.bollard({9.55f, s * .85f, foredeck(9.55f) + .03f}, .1f, .42f, .42f, black);
            a.bollard({-9.4f, s * 3.02f, deckZ + .05f}, .1f, .42f, .42f, black);
            a.bollard({-1.1f, s * 3.18f, deckZ + .02f}, .09f, .4f, .4f, black);
            // Mushroom ventilators.
            a.lathe({{.11f, 0}, {.11f, .42f}, {.2f, .44f}, {.21f, .5f}, {.13f, .6f}, {0, .62f}}, white, 20, at({7.35f, s * 1.75f, foredeck(7.35f)}));
            // Chain cable from the windlass out through the hawse.
            Vec3 p{8.55f, s * .28f, z + .66f}, q{9.95f, s * (half(10.f, 2.95f) - .12f), 3.0f};
            int links = int(length(q - p) / .105f);
            Vec3 dir = normalize(q - p);
            auto f = Basis::from_normal(dir);
            for (int i = 0; i < links; i++) {
                Vec3 c = lerp(p, q, (i + .5f) / links) - Z * (.3f * (1 - sq(2.f * i / links - 1)));
                Mat4 xf = Mat4::from_basis(f.normal, i % 2 ? f.tangent : f.bitangent, i % 2 ? f.bitangent : -f.tangent, c);
                a.ring(xf * Mat4::scale({1.35f, .85f, 1}), .05f, .015f, rust, 12, 6);
            }
        }
        a.box({8.35f, 0, z + .3f}, {.5f, .3f, .5f}, buff, .04f);
        a.rod({7.6f, .9f, foredeck(7.6f) + .28f}, {7.6f, 1.3f, foredeck(7.6f) + .28f}, .24f, rust, 20);
        manila.coil({9.2f, -.05f, foredeck(9.2f) + .07f}, .1f, .4f, .021f, 3, seed.child("bowline"));
        polyline.coil({7.55f, -1.f, foredeck(7.55f) + .06f}, .12f, .46f, .024f, 3, seed.child("bowline", 1));
        // Bow rail above the bulwark.
        std::vector<Vec3> rail[2];
        for (int k = 0; k < 2; k++)
            for (float x = 6.9f; x < 11.7f; x += .78f) rail[k].push_back({x, sides[k] * (half(x, sheer(x)) - .06f), sheer(x)});
        for (auto& r : rail) a.as(fit).railing(r, .36f, 1, 1.2f, .021f, white);
    }

    void sheave(Fab a, Vec3 p, float r) {
        // Rigging block: two cheeks, sheave, shackle.
        for (float s : sides)
            a.lathe({{0, 0}, {r, 0}, {r, .018f}, {0, .018f}}, buff, 18, at(p + Y * (s * .05f - .009f)) * Mat4::rotation_x(-kHalfPi));
        a.lathe({{0, 0}, {.85f * r, 0}, {.7f * r, .03f}, {.85f * r, .06f}, {0, .06f}}, zinc, 18, at(p - Y * .03f) * Mat4::rotation_x(-kHalfPi));
        a.ring(at(p + Z * (r + .05f)) * Mat4::rotation_x(kHalfPi), .05f, .014f, zinc, 14, 6);
    }

    void gantry() {
        auto a = block("Stern gantry", gear);
        const float zt = 7.1f, fx = -10.35f, tx = -11.25f;
        for (float s : sides) {
            Vec3 foot{fx, s * 3.05f, deckZ - .02f}, head{tx, s * 2.3f, zt};
            a.beam(foot, head, .3f, .34f, buff, X);
            a.box(foot + Z * .03f, {.62f, .52f, .05f}, buff);
            Vec3 aft{fx + 2.35f, s * 3.05f, deckZ}, knee = lerp(foot, head, .63f);
            a.beam(aft, knee, .16f, .18f, buff, X);
            a.box(aft + Z * .03f, {.42f, .36f, .05f}, buff);
            a.beam(lerp(aft, knee, .5f), lerp(foot, head, .34f), .11f, .11f, buff);
            a.ladder(lerp(foot, head, .1f) + Vec3{.24f, s * .02f, 0}, lerp(foot, head, .9f) + Vec3{.24f, 0, 0}, Y, .3f, zinc, .014f);
            for (float y : {.62f, 1.55f}) sheave(a, {tx - .05f, s * y, zt - .42f}, .19f);
            // Otter board hung off the quarter by its chains.
            auto d = a.as(net).in(at({-11.62f, s * 3.42f, 2.15f}) * Mat4::rotation_z(s * .06f) * Mat4::rotation_x(s * -.06f));
            d.sheet(12, 10, rust, [&](float u, float v) { return Vec3{(u - .5f) * 1.75f, s * (.06f * (1 - sq(2 * u - 1))), (v - .5f) * 1.25f}; }, Y * s);
            d.sheet(12, 10, rust, [&](float u, float v) { return Vec3{(u - .5f) * 1.75f, s * (.06f * (1 - sq(2 * u - 1)) - .035f), (v - .5f) * 1.25f}; }, Y * -s);
            for (float z : {-.62f, -.2f, .2f, .62f}) d.box({0, s * .055f, z}, {1.8f, .07f, .075f}, black, .01f);
            for (float x : {-.87f, -.3f, .3f, .87f}) d.box({x, s * .05f, 0}, {.075f, .07f, 1.28f}, black, .01f);
            wire.line({-11.4f, s * 3.36f, 2.75f}, {tx, s * 2.3f, zt - .3f}, .014f);
            wire.line({-11.95f, s * 3.36f, 2.75f}, {tx, s * 2.3f, zt - .3f}, .014f);
        }
        a.beam({tx, -2.55f, zt}, {tx, 2.55f, zt}, .34f, .36f, buff);
        a.beam({tx + .2f, -2.42f, zt - 1.45f}, {tx + .2f, 2.42f, zt - 1.45f}, .2f, .2f, buff);
        for (float s : sides) a.beam({tx + .18f, s * 2.4f, zt - 1.4f}, {tx + .02f, s * 1.5f, zt - .1f}, .12f, .12f, buff);
        for (float y : {-1.9f, 0.f, 1.9f}) {
            a.box({tx + .3f, y, zt - .22f}, {.17f, .34f, .24f}, black, .02f);
            a.quad({tx + .395f, y - .14f, zt - .31f}, {tx + .395f, y + .14f, zt - .31f}, {tx + .395f, y + .14f, zt - .13f}, {tx + .395f, y - .14f, zt - .13f}, lens);
        }
        a.railing({{tx, -2.2f, zt + .18f}, {tx, 2.2f, zt + .18f}}, .5f, 1, 1.1f, .018f, buff);

        // Cargo mast and twin derricks.
        auto m = block("Cargo mast and derricks", gear);
        const float mx = -.55f, mh = 9.3f;
        m.rod({mx, 0, deckZ}, {mx, 0, mh}, .19f, buff, 22, .12f);
        m.lathe({{.34f, 0}, {.34f, .05f}, {.2f, .3f}, {0, .3f}}, buff, 22, at({mx, 0, deckZ}));
        m.beam({mx, -1.35f, mh - 1.3f}, {mx, 1.35f, mh - 1.3f}, .13f, .15f, buff);
        m.lathe({{0, 0}, {.09f, 0}, {.1f, .16f}, {.06f, .2f}, {0, .2f}}, lens, 16, at({mx, 0, mh}));
        for (float s : sides) {
            Vec3 heel{mx - .3f, s * .42f, 2.35f}, tip{-7.35f, s * 2.45f, 7.1f};
            m.box(heel + X * .14f, {.32f, .16f, .3f}, buff);
            Vec3 mid = lerp(heel, tip, .45f);
            m.rod(heel, mid, .085f, buff, 14, .125f);
            m.rod(mid, tip, .125f, buff, 14, .075f);
            m.box({mx - .12f, s * .3f, 2.3f}, {.3f, .5f, .14f}, buff);
            for (float t : {.18f, .82f}) m.ring(at(lerp(heel, tip, t)) * Mat4::rotation_y(kHalfPi - .55f), .13f, .022f, zinc, 16, 6);
            Vec3 masthead{mx, s * 1.25f, mh - 1.2f};
            sheave(m, tip - Z * .24f, .13f);
            for (float dy : {-.035f, .035f}) wire.line(tip + Y * dy, masthead + Y * dy, .011f, .06f);
            wire.line(tip + Vec3{-.04f, 0, -.3f}, tip + Vec3{-.1f, 0, -2.6f}, .011f);
            wire.line(tip + Vec3{.04f, 0, -.3f}, heel + Z * .4f, .011f, .16f);
            wire.line(tip, {-8.4f, s * (half(-8.4f, 2) - .06f), sheer(-8.4f)}, .012f, .05f);
            // Cargo hook and headache ball.
            m.ball(tip + Vec3{-.1f, 0, -2.68f}, Vec3{.09f, .09f, .12f}, rust, 14);
            m.ring(at(tip + Vec3{-.1f, 0, -2.88f}) * Mat4::rotation_x(kHalfPi), .07f, .018f, rust, 16, 8, .1f, .85f);
            wire.line({mx, s * 1.3f, mh - 1.3f}, {1.4f, s * 2.66f, 3.42f}, .013f);
            wire.line({mx, s * .1f, mh - .15f}, {tx, s * 2.2f, zt + .18f}, .014f, .12f);
            wire.line({mx, s * 1.3f, mh - 1.3f}, {-2.3f, s * (half(-2.3f, 2) - .06f), sheer(-2.3f)}, .013f);
        }
        wire.line({mx, 0, mh - .1f}, {4.1f, 0, 8.4f}, .012f, .05f);
        wire.line({4.1f, 0, 8.3f}, {11.6f, 0, 4.3f}, .013f, .08f);
    }

    void electronics() {
        auto a = block("Signal mast and electronics", gear);
        const float z = 5.75f;
        a.rod({4.1f, 0, z}, {4.1f, 0, 8.7f}, .075f, white, 16, .05f);
        for (float s : sides) {
            a.rod({3.3f, s * .7f, z}, {4.07f, s * .04f, 7.6f}, .032f, white, 10);
            // Whip aerials on the wheelhouse corners.
            a.rod({2.3f, s * 2.f, z}, {2.25f, s * 2.03f, z + .3f}, .028f, black, 8);
            a.rod({2.25f, s * 2.03f, z + .3f}, {2.f, s * 2.1f, z + 3.7f}, .011f, radome, 6, .004f);
            a.box({5.35f, s * 2.32f, z + .02f}, {.3f, .05f, .24f}, gasket, .01f);
            a.ball({5.38f, s * 2.4f, z + .02f}, Vec3{.08f, .06f, .08f}, s > 0 ? lampRed : lampGreen, 14);
            a.box({6.5f, s * 1.1f, z + .2f}, {.16f, .28f, .2f}, black, .03f);
            a.quad({6.585f, s * 1.1f - .115f, z + .12f}, {6.585f, s * 1.1f + .115f, z + .12f}, {6.585f, s * 1.1f + .115f, z + .28f}, {6.585f, s * 1.1f - .115f, z + .28f}, lens);
        }
        a.beam({4.1f, -.95f, 7.7f}, {4.1f, .95f, 7.7f}, .07f, .07f, white);
        a.box({4.55f, 0, 7.02f}, {.85f, .5f, .05f}, white);
        a.beam({4.12f, 0, 6.6f}, {4.8f, 0, 7.f}, .06f, .06f, white);
        a.lathe({{0, 0}, {.17f, 0}, {.17f, .16f}, {.1f, .22f}, {0, .22f}}, radome, 20, at({4.62f, 0, 7.05f}));
        a.add(geom_ops::make_beveled_box({.075f, .92f, .06f}, .03f, radome, gear), at({4.62f, 0, 7.33f}) * Mat4::rotation_z(.5f));
        // Radar dome and satellite compass.
        std::vector<Vec2> dome{{0, 0}, {.33f, 0}, {.35f, .1f}};
        for (int i = 1; i <= 9; i++) dome.emplace_back(.35f * std::cos(i * kHalfPi / 9), .1f + .3f * std::sin(i * kHalfPi / 9));
        a.lathe(dome, radome, 30, at({3.4f, -1.25f, z + .5f}));
        a.rod({3.4f, -1.25f, z}, {3.4f, -1.25f, z + .5f}, .07f, white, 14);
        a.lathe({{0, 0}, {.12f, 0}, {.15f, .05f}, {.11f, .12f}, {0, .14f}}, radome, 20, at({4.1f, .8f, 7.74f}));
        a.lathe({{0, 0}, {.05f, 0}, {.06f, .1f}, {.05f, .17f}, {0, .17f}}, lens, 14, at({4.1f, 0, 8.7f}));
        for (float dz : {.45f, .9f}) a.lathe({{0, 0}, {.06f, 0}, {.06f, .13f}, {0, .15f}}, lens, 14, at({4.22f, 0, 7.75f + dz - .2f}));
        a.box({3.1f, 1.1f, z + .16f}, {.7f, .5f, .3f}, white, .04f);
    }

    void trawl() {
        auto a = block("Net drum and winches", gear);
        const float dx = -6.75f, dz = 2.28f, w = 1.55f;
        for (float s : sides) {
            a.lathe({{.1f, 0}, {1.02f, 0}, {1.02f, .05f}, {.1f, .05f}}, buff, 40, at({dx, s * w - .025f, dz}) * Mat4::rotation_x(-kHalfPi));
            a.ring(at({dx, s * w, dz}) * Mat4::rotation_x(kHalfPi), 1.02f, .035f, buff, 44, 8);
            for (int i = 0; i < 8; i++) {
                float t = kTwoPi * i / 8;
                a.beam({dx + .2f * std::cos(t), s * (w + .045f), dz + .2f * std::sin(t)}, {dx + .98f * std::cos(t), s * (w + .045f), dz + .98f * std::sin(t)}, .05f, .07f, buff, Y);
            }
            for (float x : {-.75f, .75f}) a.beam({dx + x, s * (w + .3f), deckZ + .03f}, {dx, s * (w + .3f), dz + .1f}, .13f, .13f, buff, Y);
            a.box({dx, s * (w + .3f), dz}, {.36f, .18f, .36f}, black, .04f);
            a.beam({dx - .85f, s * (w + .3f), deckZ + .09f}, {dx + .85f, s * (w + .3f), deckZ + .09f}, .14f, .12f, buff);
        }
        a.rod({dx, -w - .3f, dz}, {dx, w + .3f, dz}, .1f, zinc, 16);
        a.lathe({{0, 0}, {.2f, 0}, {.2f, .34f}, {.12f, .42f}, {0, .42f}}, black, 20, at({dx, w + .38f, dz}) * Mat4::rotation_x(-kHalfPi));
        // Wound net: bunched layers under a skin of twine.
        Vec3 shift = Rng(seed.child("net")).unit_sphere() * 9;
        auto lay = [&](float t, float y) {
            Vec3 q{std::cos(t), y * 1.3f, std::sin(t)};
            return .76f + .13f * fbm(q * 1.6f + shift, 3) + .035f * std::sin(9 * y + 2.2f * t) - .18f * std::pow(std::abs(y / w), 6.f);
        };
        a.as(net).sheet(72, 40, bulk, [&](float u, float v) {
            float t = kTwoPi * u, y = lerpf(-w + .02f, w - .02f, v), r = lay(t, y);
            return Vec3{dx - r * std::cos(t), y, dz + r * std::sin(t)};
        }, {});
        Rng rng(seed.child("winding"));
        for (int k = 0; k < 150; k++) {
            std::vector<Vec3> pts;
            float y = rng.range(-w + .05f, w - .05f), t = rng.range(0, kTwoPi), drift = rng.normal(0, .03f);
            float sweep = rng.range(1.5f, 5.f), r0 = rng.range(.0f, .03f), phase = rng.range(0, 6);
            int n = int(sweep / .16f);
            for (int i = 0; i < n; i++) {
                float yy = clampf(y + drift * i + .03f * std::sin(i * .7f + phase), -w + .03f, w - .03f), r = lay(t, yy) + r0;
                pts.push_back({dx - r * std::cos(t), yy, dz + r * std::sin(t)});
                t += .16f;
            }
            float gauge = rng.range(.005f, .013f), tone = rng.range(-.8f, .8f);
            twine.run(pts, gauge, tone);
        }
        // Codend flaked on deck beside the ramp.
        auto heap = [&](Vec3 c, Vec3 size, uint64_t id) {
            Vec3 o = Rng(seed.child("heap", id)).unit_sphere() * 11;
            auto top = [&, c, size, o](float px, float py) {
                float r = std::hypot(px, py), h = std::pow(saturate(1 - r * r), .6f);
                return c + Vec3{size.x * px, size.y * py, size.z * h * (.75f + .7f * fbm(Vec3{px * 2.4f, py * 2.4f, 0} + o, 4))};
            };
            a.as(net).sheet(44, 24, bulk, [&](float u, float v) {
                float t = kTwoPi * u, r = 1 - v, edge = 1 + .22f * gradient_noise(Vec3{std::cos(t), std::sin(t), 0} * 1.7f + o);
                Vec3 p = top(r * std::cos(t), r * std::sin(t));
                return c + (p - c) * Vec3{edge, edge, 1};
            }, Z);
            Rng q(seed.child("strand", id));
            for (int k = 0; k < 120; k++) {
                std::vector<Vec3> pts;
                float x = q.range(-.8f, .8f), y = q.range(-.8f, .8f), t = q.range(0, kTwoPi);
                for (int i = 0; i < 18; i++) {
                    if (x * x + y * y > .95f) break;
                    pts.push_back(top(x, y) + Z * .014f);
                    t += q.normal(0, .5f);
                    x += .07f * std::cos(t);
                    y += .07f * std::sin(t);
                }
                float gauge = q.range(.005f, .012f), tone = q.range(-.8f, .8f);
                if (pts.size() > 3) twine.run(pts, gauge, tone);
            }
        };
        heap({-9.05f, -1.35f, deckZ + .04f}, {1.05f, .95f, .55f}, 0);
        heap({-9.2f, .95f, deckZ + .04f}, {.85f, .75f, .36f}, 1);
        // Headline floats caught in the heap and hung along the drum.
        for (int i = 0; i < 16; i++) {
            float t = rng.range(0, kTwoPi), r = rng.range(.25f, .85f), px = -9.05f + r * std::cos(t), py = -1.35f + .85f * r * std::sin(t);
            a.as(cargo).ball({px, py, deckZ + .2f + .4f * (1 - r * r)}, Vec3(.1f), orange, 16);
        }
        // Split trawl winches with wire leading aft to the gantry blocks.
        for (float s : sides) {
            Vec3 c{-1.75f, s * 1.75f, deckZ + .62f};
            for (float e : sides) {
                a.lathe({{.08f, 0}, {.47f, 0}, {.47f, .035f}, {.08f, .035f}}, buff, 30, at(c + Y * (e * .42f - .017f)) * Mat4::rotation_x(-kHalfPi));
                a.box(c + Vec3{0, e * .54f, -.3f}, {.5f, .08f, .6f}, buff, .015f);
            }
            for (int i = 0; i < 17; i++) a.ring(at(c + Y * (-.38f + .0475f * i)) * Mat4::rotation_x(kHalfPi), .3f, .025f, cable, 26, 6);
            a.box(c + Vec3{.42f, 0, -.25f}, {.4f, .5f, .5f}, black, .04f);
            wire.line(c + Vec3{-.05f, s * .1f, .31f}, {-11.25f, s * 1.55f, 6.85f}, .012f, .1f);
            wire.line({-11.35f, s * 1.55f, 6.5f}, {-11.62f, s * 3.3f, 2.6f}, .012f);
            a.pipe({{-1.4f, s * 1.75f, deckZ + .3f}, {-.9f, s * 1.9f, deckZ + .12f}, {-.2f, s * 2.1f, deckZ + .12f}, {.12f, s * 2.2f, deckZ + .5f}}, .025f, gasket);
        }
        // Dories' worth of deck clutter: mooring line and hose.
        manila.coil({-7.95f, 2.65f, deckZ + .06f}, .14f, .43f, .022f, 4, seed.child("coil", 0));
        polyline.coil({-5.35f, 2.75f, deckZ + .06f}, .12f, .38f, .018f, 4, seed.child("coil", 1));
        manila.coil({-2.6f, -2.85f, deckZ + .06f}, .12f, .36f, .02f, 3, seed.child("coil", 2));
        polyline.coil({-10.5f, 2.15f, deckZ + .06f}, .12f, .4f, .02f, 3, seed.child("coil", 3));
    }

    void totes() {
        Prototype p;
        p.name = "Insulated fish tote";
        Mesh m;
        m.name = p.name;
        Fab a{m, cargo};
        const float L = .82f, W = .5f, H = .3f;
        a.box({0, 0, .02f}, {L - .06f, W - .06f, .03f}, blue);
        for (float s : sides) {
            a.beam({-L / 2, s * (W / 2 - .02f), H / 2}, {L / 2, s * (W / 2 - .02f), H / 2}, .025f, H - .02f, blue);
            a.beam({s * (L / 2 - .02f), -W / 2, H / 2}, {s * (L / 2 - .02f), W / 2, H / 2}, .025f, H - .02f, blue);
            a.box({0, s * W / 2, H - .02f}, {L + .03f, .045f, .04f}, blue);
            a.box({s * L / 2, 0, H - .02f}, {.045f, W + .03f, .04f}, blue);
            for (float x : {-.27f, 0.f, .27f}) a.box({x, s * (W / 2 + .002f), H / 2}, {.035f, .03f, H - .05f}, blue, .006f);
            a.box({s * (L / 2 + .004f), 0, H * .62f}, {.02f, .16f, .05f}, gasket, .006f);
        }
        p.meshes.push_back(std::move(m));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        Rng rng(seed.child("totes"));
        auto stack = [&](Vec3 c, int n, float yaw) {
            for (int i = 0; i < n; i++) {
                float turn = yaw + rng.normal(0, .035f), dx = rng.normal(0, .012f), dy = rng.normal(0, .012f);
                InstanceState st;
                st.instance_id = uint32_t(g.count() + 1);
                float hue = rng.uniform();
                if (hue > .72f) st.tint_scale = {21, 4.4f, 1.5f};
                else if (hue > .55f) st.tint_scale = {10, 2.1f, .1f};
                else st.tint_scale = Vec3(rng.range(.75f, 1.35f));
                g.add(at(c + Vec3{dx, dy, .29f * i}) * Mat4::rotation_z(turn), st);
            }
        };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++) {
                int n = rng.range_int(2, 4);
                stack({-4.f - .9f * i, -2.05f - .57f * j, deckZ + .055f}, n, 0);
            }
        stack({-3.2f, 2.35f, deckZ + .055f}, 4, 0);
        stack({-4.15f, 2.4f, deckZ + .055f}, 3, .05f);
        stack({-8.6f, 2.25f, deckZ + .055f}, 1, .5f);
        out.instances.push_back(std::move(g));
    }

    void build() {
        shellPlating();
        weatherDecks();
        superstructure();
        foredeckGear();
        gantry();
        electronics();
        trawl();
        totes();
        for (auto* r : {&wire, &twine, &manila, &polyline}) out.curves.push_back(std::move(r->set));
        launch(178000, 20, 3.2f);
        sea({{.0036f, .0088f, .0106f}, {.16f, .33f, .33f}, 17, 12, .22f + .3f * saturate(env.wind_damage), 2.5f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "commercial_fishing_trawler";
    out.category = "vehicle.maritime";
    Trawler{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("commercial_fishing_trawler", "vehicle.maritime",
                    "24 m steel stern trawler with rust-streaked hull, A-frame gantry, twin derricks and wound net drum",
                    generate)
