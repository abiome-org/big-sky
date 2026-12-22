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

// Inland tow, 55 m overall: a 19 m push boat faced up to one 36 m open hopper barge.
struct Tow : Yard {
    static constexpr float sternX = -27.4f, faceX = -8.55f, bargeA = -8.1f, bargeB = 27.6f;
    static constexpr float tugHalf = 4.15f, tugDeck = 1.18f, bargeHalf = 4.9f, bargeDeck = 1.02f;
    static constexpr float holdA = -5.6f, holdB = 22.4f, holdHalf = 3.85f, coaming = 2.12f;

    PartId shell = out.register_part("Towboat hull", "vessel.hull");
    PartId barge = out.register_part("Hopper barge", "vessel.barge");
    PartId load = out.register_part("Bulk coal", "cargo.coal");
    PartId decks = out.register_part("Towboat decks", "vessel.deck");
    PartId house = out.register_part("Deckhouse and pilot house", "vessel.superstructure");
    PartId window = out.register_part("Pilot house glazing", "vessel.glass");
    PartId knees = out.register_part("Push knees", "vessel.push_knee");
    PartId stack = out.register_part("Exhaust stacks", "vessel.exhaust");
    PartId rails = out.register_part("Stairs, rails and deck fittings", "vessel.fittings");
    PartId wires = out.register_part("Face wires and lines", "vessel.rigging");

    Mat steelwork = finish("marine_enamel", {.rgb = Vec3(.3f), .nir = .3f, .rough = .5f, .coat = .2f,
                                             .detail = D::CorrugatedMetal, .bump = .012f, .scale = 60});
    Mat white = finish("house_white", {.rgb = {.6f, .6f, .57f}, .nir = .6f, .rough = .42f, .coat = .32f,
                                       .detail = D::CorrugatedMetal, .bump = .003f, .scale = 90,
                                       .grime = {.33f, .25f, .165f}});
    Mat trim = finish("house_trim_red", {.rgb = {.31f, .021f, .016f}, .nir = .33f, .rough = .42f, .coat = .3f});
    Mat deckRed = finish("deck_oxide", {.rgb = {.078f, .024f, .018f}, .nir = .13f, .rough = .82f, .detail = D::RustedMetal,
                                        .bump = .035f, .scale = 16, .grime = {.075f, .046f, .031f}});
    Mat roofGrey = finish("house_top_grey", {.rgb = {.17f, .178f, .175f}, .nir = .2f, .rough = .74f, .detail = D::RustedMetal,
                                             .bump = .014f, .scale = 13, .grime = {.13f, .1f, .07f}});
    Mat black = finish("black_enamel", {.rgb = {.016f, .016f, .017f}, .nir = .028f, .rough = .52f, .coat = .14f,
                                        .detail = D::CorrugatedMetal, .bump = .02f, .scale = 32,
                                        .grime = {.07f, .04f, .024f}});
    Mat worn = finish("chafed_steel", {.rgb = {.11f, .088f, .072f}, .nir = .15f, .rough = .62f, .metal = .3f,
                                       .detail = D::RustedMetal, .bump = .06f, .scale = 22});
    Mat coal = finish("crushed_coal", {.rgb = {.0135f, .0135f, .0145f}, .nir = .019f, .rough = .3f, .coat = .16f,
                                       .detail = D::CorrugatedMetal, .bump = .05f, .scale = 80, .grime = {.021f, .019f, .017f}});
    Mat fines = finish("coal_fines", {.rgb = {.0072f, .007f, .0071f}, .nir = .012f, .rough = .93f, .detail = D::SoilGravel,
                                      .bump = .34f, .scale = 21, .grime = {.018f, .016f, .014f}});
    Mat rubber = finish("fender_rubber", {.rgb = {.017f, .017f, .018f}, .nir = .03f, .rough = .86f});
    Mat gasket = finish("window_gasket", {.rgb = {.013f, .013f, .014f}, .nir = .02f, .rough = .6f});
    Mat glass = glazing("pilot_house_glass", {.44f, .54f, .53f}, .3f);
    Mat cabin = finish("pilot_house_lining", {.rgb = {.13f, .1f, .07f}, .nir = .22f, .rough = .75f});
    Mat zinc = mat_id(B::GalvanizedSteel);
    Mat radome = finish("radome_gelcoat", {.rgb = {.67f, .67f, .65f}, .nir = .66f, .rough = .3f, .coat = .5f});
    Mat orange = finish("safety_orange", {.rgb = {.62f, .115f, .012f}, .nir = .6f, .rough = .47f, .coat = .2f});
    Mat yellow = finish("safety_yellow", {.rgb = {.58f, .34f, .02f}, .nir = .58f, .rough = .5f, .coat = .2f});
    Mat cable = finish("wire_rope", {.rgb = {.1f, .09f, .08f}, .nir = .12f, .rough = .5f, .metal = .55f});
    Mat hawser = finish("lock_line", {.rgb = {.34f, .29f, .2f}, .nir = .42f, .rough = .92f});
    Mat lampRed = finish("port_light", {.rgb = {.5f, .01f, .01f}, .nir = .4f, .rough = .2f, .coat = .7f});
    Mat lampGreen = finish("starboard_light", {.rgb = {.01f, .3f, .1f}, .nir = .3f, .rough = .2f, .coat = .7f});
    Mat lens = finish("searchlight_lens", {.rgb = {.62f, .64f, .62f}, .nir = .55f, .rough = .12f, .metal = .4f, .coat = .8f});

    Rigging wire{"Face wires", cable, wires};
    Rigging rope{"Lock lines", hawser, wires};

    static float sq(float x) { return x * x; }

    // Paint, scrapes, rust bleeding from the deck edge and a river-mud line.
    auto patina(Vec3 base, float top, float abuse, uint64_t id) const {
        struct Weep {
            float s, width, length, power;
        };
        std::vector<Weep> list;
        Rng rng(seed.child("weep", id));
        for (int i = 0; i < 90; i++) {
            float s = rng.range(-28, 28), w = rng.range(.02f, .11f), len = rng.range(.2f, 1.1f), k = rng.range(.2f, 1.f);
            list.push_back({s, w, len, k});
        }
        Vec3 o = rng.unit_sphere() * 21;
        float decay = abuse * (.35f + 1.f * wear);
        return [=](Vec3 p) {
            float along = p.x + p.y, below = top - p.z, r = 0;
            for (const auto& w : list) {
                float d = (along - w.s - .04f * gradient_noise(p * 2.4f + o)) / w.width;
                if (std::abs(d) < 3) r += w.power * bell(d) * std::exp(-std::max(0.f, below) / w.length);
            }
            float broad = fbm(p * 1.1f + o, 4), scrape = gradient_noise(Vec3{p.x * .9f, p.y * .9f, p.z * 17} + o);
            r = saturate(decay * (r + 1.3f * smoothstep(.08f, .5f, broad + .35f * scrape)));
            Vec3 c = base * (1 + .35f * fbm(p * Vec3{.7f, .7f, 2} + o, 3)) + Vec3(.05f * abuse * smoothstep(.35f, .6f, scrape));
            Vec3 oxide = lerp(Vec3{.17f, .062f, .023f}, Vec3{.07f, .032f, .018f}, saturate(.5f + 1.2f * gradient_noise(p * 6 + o)));
            c = lerp(c, oxide, .9f * r);
            float mud = smoothstep(.42f, .02f, p.z + .17f * gradient_noise(p * Vec3{2.2f, 2.2f, 4} + o));
            c = lerp(c, {.068f, .056f, .032f}, .72f * mud);
            return Vec4(c, lerpf(1.05f * c.x + .01f, .2f, .5f * r));
        };
    }

    void bargeHull() {
        const float bottom = -2.7f;
        auto a = block("Barge shell", barge);
        auto coat = patina({.052f, .018f, .015f}, bargeDeck, 1.25f, 0);
        // Frames print through the side plating where it has been leaned on.
        auto dent = [&](float x, float z) {
            return .02f * sq(std::sin(kPi * (x + 8) / .61f)) * (.3f + saturate(.6f + 1.4f * gradient_noise({x * .4f, z, 3}))) +
                   .05f * smoothstep(.22f, .6f, gradient_noise({x * .7f, z * 1.4f, 9}));
        };
        auto underside = [&](float x) {
            // Raked bow and a shorter stern rake.
            float bow = saturate((x - (bargeB - 6.8f)) / 6.8f), stern = saturate((bargeA + 1.2f - x) / 1.2f);
            return std::max(lerpf(bottom, .25f, std::pow(bow, 1.35f)), lerpf(bottom, -1.6f, stern));
        };
        for (float s : sides) {
            a.sheet(560, 40, steelwork, [&](float u, float v) {
                float x = lerpf(bargeA, bargeB, u), z = lerpf(underside(x), bargeDeck, v);
                float corner = .28f * sq(saturate((x - bargeB + .5f) / .5f)) + .2f * sq(saturate((bargeA + .4f - x) / .4f));
                return Vec3{x, s * (bargeHalf - corner - dent(x, z)), z};
            }, Y * s, coat);
            auto b = block("Barge gunwale", barge);
            b.beam({bargeA + .2f, s * (bargeHalf - .02f), bargeDeck - .05f}, {bargeB - .3f, s * (bargeHalf - .02f), bargeDeck - .05f}, .11f, .16f, worn);
            // Hull numerals.
            auto text = [&](Vec2 q) {
                float x = s > 0 ? 18.6f - q.x : 12.9f + q.x;
                return Vec3{x, s * (bargeHalf + .012f), .26f + q.y};
            };
            b.letters("RB 1408", .5f, .08f, white, text, Y * s);
        }
        for (float end : {bargeA, bargeB})
            a.sheet(150, 24, steelwork, [&](float u, float v) {
                float z = lerpf(underside(end), bargeDeck, v);
                return Vec3{end, (2 * u - 1) * (bargeHalf - (end > 0 ? .28f : .2f) - dent(end, z)), z};
            }, X * (end > 0 ? 1.f : -1.f), coat);
        a.sheet(30, 12, steelwork, [&](float u, float v) {
            float x = lerpf(bargeB - 6.8f, bargeB, u);
            return Vec3{x, (2 * v - 1) * (bargeHalf - .1f), underside(x)};
        }, -Z, coat);

        // Deck plates with wear, coal dust and wheel-rolled welds.
        Vec3 o = Rng(seed.child("dust")).unit_sphere() * 13;
        auto deckPaint = [&](Vec3 p) {
            float rusty = smoothstep(-.3f, .45f, fbm(p * .9f + o, 4) + .3f * wear);
            float hold = std::max({std::abs(p.y) - holdHalf, holdA - p.x, p.x - holdB});
            float dust = saturate(std::exp(-hold * 1.7f) * (1.05f + 1.4f * fbm(p * 2.1f + o, 3)));
            Vec3 c = lerp(Vec3{.062f, .03f, .024f}, Vec3{.115f, .054f, .029f}, rusty) * (1 + .3f * gradient_noise(p * 8));
            float weld = bell(std::fmod(p.x + 40, 2.44f) / .03f - 40);
            c = lerp(c * (1 - .3f * weld), {.012f, .0115f, .0115f}, .88f * dust);
            return Vec4(c, lerpf(1.3f * c.x, .016f, dust));
        };
        auto d = block("Barge deck", barge);
        for (float s : sides)
            d.sheet(300, 10, steelwork, [&](float u, float v) {
                float x = lerpf(bargeA, bargeB, u);
                float corner = .28f * sq(saturate((x - bargeB + .5f) / .5f)) + .2f * sq(saturate((bargeA + .4f - x) / .4f));
                return Vec3{x, s * lerpf(holdHalf - .02f, bargeHalf - corner, v), bargeDeck - .012f * sq(std::sin(kPi * x / 1.22f))};
            }, Z, deckPaint);
        for (auto [x0, x1] : {std::pair{bargeA, holdA}, {holdB, bargeB}})
            d.sheet(50, 74, steelwork, [&](float u, float v) {
                return Vec3{lerpf(x0, x1, u), (2 * v - 1) * holdHalf, bargeDeck - .012f * sq(std::sin(kPi * lerpf(x0, x1, u) / 1.22f))};
            }, Z, deckPaint);

        // Hopper coaming: plate wall, rolled top edge and side brackets at each web frame.
        auto c = block("Hopper coaming", barge);
        auto wallPaint = patina({.058f, .021f, .017f}, coaming, 1.1f, 3);
        auto wallMesh = block("Coaming plate", barge);
        const float cz = .5f * (coaming + bargeDeck), ch = coaming - bargeDeck;
        for (float s : sides) {
            for (float in : {0.f, .05f})
                wallMesh.sheet(420, 14, steelwork, [&](float u, float v) {
                    float x = lerpf(holdA, holdB, u), z = lerpf(bargeDeck - .02f, coaming, v);
                    return Vec3{x, s * (holdHalf - in - .6f * dent(x + 7, z)), z};
                }, Y * (in > 0 ? -s : s), wallPaint);
            c.beam({holdA - .05f, s * (holdHalf + .02f), coaming}, {holdB + .05f, s * (holdHalf + .02f), coaming}, .2f, .11f, worn);
            for (int i = 0; i <= 23; i++) {
                float x = lerpf(holdA + .1f, holdB - .1f, i / 23.f);
                c.plate({{0, -.5f * ch}, {.36f, -.5f * ch}, {.07f, .47f * ch}, {0, .47f * ch}}, .022f, black,
                        Mat4::from_basis(Y * s, Z, X * s, {x, s * holdHalf, cz}));
            }
        }
        for (float x : {holdA, holdB}) {
            float s = x < 0 ? -1.f : 1.f;
            for (float in : {0.f, .05f})
                wallMesh.sheet(110, 14, steelwork, [&](float u, float v) {
                    float z = lerpf(bargeDeck - .02f, coaming, v);
                    return Vec3{x - s * (in + .5f * dent(u * 8, z)), (2 * u - 1) * holdHalf, z};
                }, X * (in > 0 ? -s : s), wallPaint);
            c.beam({x, -holdHalf - .1f, coaming}, {x, holdHalf + .1f, coaming}, .2f, .11f, worn);
            for (int i = 0; i < 7; i++)
                c.plate({{0, -.5f * ch}, {.36f, -.5f * ch}, {.07f, .47f * ch}, {0, .47f * ch}}, .022f, black,
                        Mat4::from_basis(X * s, Z, Y * -s, {x, lerpf(-3.4f, 3.4f, i / 6.f), cz}));
        }

        // Deck fittings: timberheads, buttons, cleats, manholes, draft gauges.
        auto f = block("Barge fittings", barge);
        for (float s : sides) {
            for (float x : {-7.2f, 7.8f, 23.6f, 26.1f}) f.bollard({x, s * 4.35f, bargeDeck}, .105f, .42f, .46f, black);
            for (float x : {-6.2f, -.6f, 14.8f, 24.9f}) {
                f.beam({x - .34f, s * 4.45f, bargeDeck + .17f}, {x + .34f, s * 4.45f, bargeDeck + .17f}, .08f, .07f, worn);
                f.box({x, s * 4.45f, bargeDeck + .08f}, {.26f, .12f, .15f}, worn, .02f);
            }
            for (float x : {-6.9f, 1.9f, 11.4f, 20.2f, 24.2f}) {
                float y = x > holdB || x < holdA ? s * 2.4f : s * 4.38f;
                f.lathe({{.3f, 0}, {.3f, .05f}, {.26f, .065f}, {0, .07f}}, worn, 26, at({x, y, bargeDeck - .005f}));
                for (int k = 0; k < 6; k++) f.lathe({{.025f, .06f}, {.025f, .09f}, {0, .09f}}, black, 6, at({x + .22f * std::cos(k * 1.047f), y + .22f * std::sin(k * 1.047f), bargeDeck}));
            }
            f.as(rails).railing({{26.9f, s * 1.1f, bargeDeck}, {26.9f, s * 4.1f, bargeDeck}}, .9f, 2, 1.5f, .02f, yellow);
        }
        f.box({24.6f, 0, bargeDeck + .18f}, {.9f, 1.2f, .36f}, black, .04f);
        rope.coil({25.7f, .9f, bargeDeck + .02f}, .16f, .5f, .026f, 3, seed.child("bow line"));
        f.lathe({{0, 0}, {.09f, 0}, {.09f, .2f}, {.05f, .24f}, {0, .24f}}, lampRed, 14, at({27.2f, 4.2f, bargeDeck + .95f}));
        f.rod({27.2f, 4.2f, bargeDeck}, {27.2f, 4.2f, bargeDeck + .95f}, .03f, zinc);
        f.lathe({{0, 0}, {.09f, 0}, {.09f, .2f}, {.05f, .24f}, {0, .24f}}, lampGreen, 14, at({27.2f, -4.2f, bargeDeck + .95f}));
        f.rod({27.2f, -4.2f, bargeDeck}, {27.2f, -4.2f, bargeDeck + .95f}, .03f, zinc);
    }

    // Height of the loaded coal: overlapping cones dropped along the centreline.
    float heap(float x, float y) const {
        Vec3 o = Rng(seed.child("heap")).unit_sphere() * 17;
        float h = 0;
        const uint32_t key = uint32_t(seed.value % 9973);
        for (uint32_t i = 0; i < 9; i++) {
            float cx = lerpf(holdA + 2.4f, holdB - 2.4f, i / 8.f) + 2.6f * (hash_float(key + 3 * i) - .5f);
            float cy = 1.5f * (hash_float(key + 3 * i + 1) - .5f);
            float peak = 1.95f + 1.05f * hash_float(key + 3 * i + 2);
            float d = std::hypot(x - cx, y - cy);
            float cone = peak - .62f * (std::sqrt(d * d + .7f) - .5f);
            // Later drops bury the flank of the pile before them.
            float k = std::max(.8f - std::abs(h - cone), 0.f) / .8f;
            h = std::max(h, cone) + .2f * k * k;
        }
        return 1.28f + std::max(.12f, h) + .22f * fbm(Vec3{x * .55f, y * .55f, 0} + o, 4) + .05f * gradient_noise(Vec3{x * 3.1f, y * 3.1f, 1} + o);
    }

    void cargoLoad() {
        auto a = block("Coal heap", load);
        a.sheet(330, 92, fines, [&](float u, float v) {
            float x = lerpf(holdA + .06f, holdB - .06f, u), y = lerpf(-holdHalf + .06f, holdHalf - .06f, v);
            return Vec3{x, y, heap(x, y)};
        }, Z);
        std::vector<uint32_t> lumps;
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 9;
            o.fracture_strength = .38f;
            o.ridge_strength = .08f;
            o.micro_roughness = .03f;
            o.flatten_bottom = 0;
            o.material = coal;
            o.part = load;
            Prototype p;
            p.name = "Coal lump";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("lump", uint64_t(i)), {1, .78f, .66f}, o));
            lumps.push_back(out.add_prototype(std::move(p)));
        }
        std::vector<InstanceGroup> groups(lumps.size());
        for (size_t i = 0; i < lumps.size(); i++) groups[i].prototype_index = lumps[i];
        Rng rng(seed.child("lumps"));
        auto drop = [&](float x, float y, float z, float size) {
            size_t k = size_t(rng.range_int(0, int(lumps.size()) - 1));
            float yaw = rng.range(0, kTwoPi), roll = rng.range(-.9f, .9f), tone = rng.range(.7f, 1.7f);
            InstanceState st;
            st.instance_id = uint32_t(groups[k].count() + 1);
            st.tint_scale = Vec3(tone);
            st.nir_scale = tone;
            groups[k].add(at({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale(size), st);
        };
        for (int i = 0; i < 17000; i++) {
            float x = rng.range(holdA + .1f, holdB - .1f), y = rng.range(-holdHalf + .1f, holdHalf - .1f);
            // Big lumps roll to the toe of each cone; the crown keeps the smalls.
            float toe = 1 - saturate((heap(x, y) - 1.5f) / 2.2f), pick = rng.uniform();
            float size = lerpf(.032f, .1f, pick * pick * pick * (1 + .5f * toe)) * (.85f + .5f * toe);
            drop(x, y, heap(x, y) + .25f * size, size);
        }
        // Spillage along the gunwale and end decks.
        for (int i = 0; i < 1500; i++) {
            float x = rng.range(bargeA + .4f, bargeB - 1.5f), out_ = std::abs(rng.normal(0, .3f)), side = rng.chance(.5f) ? 1.f : -1.f;
            float size = rng.range(.018f, .055f), y = side * (holdHalf + .08f + out_);
            if (x < holdA || x > holdB) y = rng.range(-holdHalf, holdHalf);
            if (std::abs(y) > bargeHalf - .2f) continue;
            if (x > holdB && x - holdB > 2 * out_ + .3f) continue;
            if (x < holdA && holdA - x > 2 * out_ + .3f) continue;
            drop(x, y, bargeDeck + .4f * size, size);
        }
        for (auto& g : groups) out.instances.push_back(std::move(g));
    }

    void towboatHull() {
        auto a = block("Towboat shell", shell);
        auto paint = patina({.014f, .0145f, .016f}, tugDeck, .8f, 5);
        auto underside = [&](float x) {
            return lerpf(lerpf(-2.1f, -.5f, sq(saturate((sternX + 5 - x) / 5))), -1.2f, sq(saturate((x - faceX + 2.2f) / 2.2f)));
        };
        auto halfW = [&](float x) {
            float aft = saturate((sternX + 1.6f - x) / 1.6f), fore = saturate((x - faceX + .9f) / .9f);
            return tugHalf - 1.2f * (1 - std::sqrt(1 - sq(aft) * .999f)) - .5f * (1 - std::sqrt(1 - sq(fore) * .999f));
        };
        for (float s : sides)
            a.sheet(300, 34, steelwork, [&](float u, float v) {
                float x = lerpf(sternX, faceX, .5f - .5f * std::cos(kPi * u)), z = lerpf(underside(x), tugDeck, v);
                return Vec3{x, s * (halfW(x) - .007f * sq(std::sin(kPi * x / .61f))), z};
            }, Y * s, paint);
        for (float x : {sternX, faceX})
            a.sheet(110, 26, steelwork, [&](float u, float v) {
                return Vec3{x, (2 * u - 1) * halfW(x), lerpf(underside(x), tugDeck, v)};
            }, X * (x < faceX ? -1.f : 1.f), paint);
        auto b = block("Towboat rub rails", shell);
        for (float s : sides) {
            for (float z : {tugDeck - .1f, .42f})
                b.sheet(140, 7, black, [&](float u, float v) {
                    float x = lerpf(sternX + .02f, faceX - .02f, .5f - .5f * std::cos(kPi * u)), w = (v - .5f) * kPi;
                    return Vec3{x, s * (halfW(x) + .1f * std::cos(w) - .01f), z + .1f * std::sin(w)};
                }, Y * s);
            // Truck tires chained along the side.
            for (float x : {-24.2f, -20.4f, -16.6f, -12.8f}) {
                Mat4 xf = at({x, s * (tugHalf + .2f), .62f}) * Mat4::rotation_x(kHalfPi);
                b.lathe({{.27f, -.1f}, {.3f, -.13f}, {.42f, -.145f}, {.49f, -.12f}, {.52f, -.1f}, {.52f, .1f}, {.49f, .12f}, {.42f, .145f},
                         {.3f, .13f}, {.27f, .1f}, {.35f, .06f}, {.45f, 0}, {.35f, -.06f}, {.27f, -.1f}}, rubber, 36, xf);
                for (float d : {-.3f, .3f}) wire.line({x + d, s * (tugHalf + .06f), tugDeck + .02f}, {x + d * .8f, s * (tugHalf + .2f), 1.0f}, .014f);
            }
            auto name = [&](Vec2 q) {
                float x = s > 0 ? -12.6f - q.x + 3.2f : -14.4f + q.x + .3f;
                return Vec3{x, s * (tugHalf + .004f), .66f + q.y};
            };
            b.letters("CEDAR BEND", .28f, .045f, white, name, Y * s);
        }
        auto sternName = [&](Vec2 q) { return Vec3{sternX - .006f, 1.95f - q.x, .5f + q.y}; };
        b.letters("CEDAR BEND", .4f, .062f, white, sternName, -X);

        auto d = block("Towboat main deck", decks);
        d.sheet(110, 44, deckRed, [&](float u, float v) {
            float x = lerpf(sternX, faceX, u);
            return Vec3{x, (2 * v - 1) * halfW(x), tugDeck + .04f * (1 - sq(2 * v - 1))};
        }, Z);
        // Low bulwark aft with freeing slots.
        for (float s : sides) {
            for (float x = -26.f; x < -11.f; x += 1.f) d.box({x + .5f, s * (halfW(x) - .06f), tugDeck + .13f}, {.86f, .05f, .22f}, black, .01f);
        }

        // Square push bow: two tall knees with rubber faces and climbing rungs.
        auto k = block("Push knees", knees);
        for (float s : sides) {
            const float y = s * 2.55f, top = 4.35f;
            k.box({faceX + .12f, y, .5f * (top - .7f)}, {.34f, 1.05f, top + .7f}, black, .03f);
            k.box({faceX + .36f, y, .5f * (top - .55f) + .02f}, {.17f, .84f, top + .3f}, rubber, .05f);
            for (int i = 0; i < 15; i++) k.box({faceX + .45f, y, -.25f + .31f * i}, {.05f, .86f, .1f}, rubber, .02f);
            for (float e : {-.4f, .4f})
                k.plate({{0, 0}, {-2.35f, 0}, {-.12f, top - tugDeck - .12f}, {0, top - tugDeck - .12f}}, .05f, black,
                        Mat4::from_basis(X, Z, -Y, {faceX - .02f, y + e, tugDeck}));
            for (int i = 1; i < 10; i++) {
                float t = i / 10.5f;
                k.rod({faceX - 2.3f * (1 - t) - .05f, y - .4f, tugDeck + t * 3.f}, {faceX - 2.3f * (1 - t) - .05f, y + .4f, tugDeck + t * 3.f}, .02f, yellow, 8);
            }
            k.box({faceX + .02f, y, top + .02f}, {.62f, 1.1f, .06f}, yellow, .01f);
        }
        k.beam({faceX + .05f, -2.1f, 1.75f}, {faceX + .05f, 2.1f, 1.75f}, .24f, .3f, black);
        k.beam({faceX + .22f, -4.0f, tugDeck - .16f}, {faceX + .22f, 4.0f, tugDeck - .16f}, .24f, .36f, rubber);
        k.as(rails).railing({{faceX - .1f, -2.f, tugDeck + .04f}, {faceX - .1f, 2.f, tugDeck + .04f}}, 1.f, 3, 1.3f, .022f, yellow);
    }

    void stairs(Fab a, Vec3 foot, Vec3 head, float width) {
        Vec3 run = head - foot;
        for (float s : sides) {
            Vec3 o = Y * (s * width * .5f);
            a.beam(foot + o, head + o, .04f, .2f, white);
            a.rod(foot + o + Z * .92f, head + o + Z * .92f, .021f, yellow, 8);
            a.rod(foot + o + Z * .5f, head + o + Z * .5f, .015f, white, 8);
            for (float t : {.03f, .36f, .68f, .97f}) a.rod(foot + o + run * t, foot + o + run * t + Z * .92f, .019f, white, 8);
        }
        int n = int(run.z / .21f);
        for (int i = 1; i <= n; i++) a.box(foot + run * (float(i) / (n + 1)), {.25f, width, .035f}, zinc, .005f);
    }

    void superstructure() {
        auto a = block("Deckhouse", house);
        const float z0 = tugDeck, z1 = 3.82f, zp = 4.55f, z2 = 7.05f;
        const float x0 = -24.6f, x1 = -12.1f, w = 3.05f;
        std::vector<Vec3> lo{{x0, w, z0}, {x0, -w, z0}, {x1, -w, z0}, {x1, w, z0}};
        std::vector<Vec3> hi = lo;
        for (auto& p : hi) p.z = z1;
        auto row = [](std::initializer_list<float> c, float half, float v0, float v1) {
            std::vector<Vec4> v;
            for (float u : c) v.push_back({u - half, u + half, v0, v1});
            return v;
        };
        a.enclosure(lo, hi, {row({.5f}, .07f, .5f, .8f), row({.26f, .38f, .62f, .74f}, .028f, .5f, .8f),
                             row({.25f, .75f}, .07f, .5f, .8f), row({.26f, .38f, .62f, .74f}, .028f, .5f, .8f)}, white, glass, gasket);
        for (float s : sides) a.box({.5f * (x0 + x1), s * (w + .01f), z0 + .15f}, {x1 - x0 + .02f, .025f, .3f}, trim, .004f);
        // Second deck slab projects over the side passage on posts.
        const float dl = -25.3f, dr = -11.3f, dh = 3.85f;
        a.box({.5f * (dl + dr), 0, z1 + .05f}, {dr - dl, 2 * dh, .1f}, white, .02f);
        a.box({.5f * (dl + dr), 0, z1 + .02f}, {dr - dl + .05f, 2 * dh + .05f, .07f}, trim, .02f);
        a.as(decks).box({.5f * (dl + dr), 0, z1 + .107f}, {dr - dl - .16f, 2 * dh - .16f, .02f}, roofGrey, .003f);
        for (float s : sides)
            for (int i = 0; i < 7; i++) a.rod({lerpf(dl + .15f, dr - .15f, i / 6.f), s * (dh - .12f), z0}, {lerpf(dl + .15f, dr - .15f, i / 6.f), s * (dh - .12f), z1}, .04f, white, 12);

        // Raised pilot house forward, crew cabin behind it on the same deck.
        const float ph0 = -16.9f, ph1 = -12.6f, pw = 2.15f, base = z1 + .1f;
        std::vector<Vec3> cl{{-21.0f, 2.1f, base}, {-21.0f, -2.1f, base}, {ph0, -2.1f, base}, {ph0, 2.1f, base}};
        std::vector<Vec3> ch = cl;
        for (auto& p : ch) p.z = 6.15f;
        a.enclosure(cl, ch, {row({.5f}, .09f, .48f, .8f), row({.2f, .5f, .8f}, .07f, .48f, .8f), {}, row({.2f, .5f, .8f}, .07f, .48f, .8f)}, white, glass, gasket);
        a.box({-18.95f, 0, 6.18f}, {4.5f, 4.6f, .09f}, white, .02f);
        a.box({-18.95f, 0, 6.235f}, {4.3f, 4.4f, .03f}, roofGrey, .004f);

        std::vector<Vec3> pl{{ph0, pw, base}, {ph0, -pw, base}, {ph1 - .75f, -pw, base}, {ph1, -1.3f, base}, {ph1, 1.3f, base}, {ph1 - .75f, pw, base}};
        std::vector<Vec3> pm = pl;
        for (auto& p : pm) p.z = zp + .75f;
        a.enclosure(pl, pm, {}, white, glass, gasket);
        std::vector<Vec3> pt;
        for (Vec3 p : pm) pt.push_back({p.x + (p.x > ph0 + .1f ? .22f : 0.f), p.y * 1.03f, z2 + .22f});
        const float v0 = .03f, v1 = .8f;
        a.enclosure(pm, pt, {{{.06f, .47f, v0, v1}, {.53f, .94f, v0, v1}},
                             {{.03f, .33f, v0, v1}, {.36f, .65f, v0, v1}, {.68f, .97f, v0, v1}},
                             {{.05f, .95f, v0, v1}},
                             {{.02f, .325f, v0, v1}, {.35f, .65f, v0, v1}, {.675f, .98f, v0, v1}},
                             {{.05f, .95f, v0, v1}},
                             {{.03f, .32f, v0, v1}, {.35f, .64f, v0, v1}, {.67f, .97f, v0, v1}}}, white, glass, gasket, .05f);
        std::vector<Vec2> cap;
        for (Vec3 p : pt) cap.push_back({-14.6f + (p.x + 14.6f) * 1.17f, p.y * 1.17f});
        a.plate(cap, .11f, white, at(Z * (z2 + .27f)));
        a.plate(cap, .05f, trim, at(Z * (z2 + .2f)) * Mat4::scale({1.0004f, 1.004f, 1}));
        for (auto& p : cap) p = {-14.6f + (p.x + 14.6f) * .94f, p.y * .94f};
        a.plate(cap, .03f, roofGrey, at(Z * (z2 + .335f)));
        auto board = [&](float s) {
            return [=](Vec2 q) { return Vec3{s > 0 ? -13.55f - q.x : -16.45f + q.x, s * (pw + .035f), 4.55f + q.y}; };
        };
        for (float s : sides) {
            a.box({-15.f, s * (pw + .015f), 4.7f}, {3.3f, .03f, .62f}, trim, .006f);
            a.letters("CEDAR BEND", .31f, .05f, white, board(s), Y * s);
        }

        auto in = block("Pilot house interior", house);
        in.box({-14.7f, 0, zp + .1f}, {4.f, 4.f, .04f}, cabin);
        in.box({-13.35f, 0, zp + .6f}, {.75f, 2.7f, .95f}, cabin, .04f);
        for (float y : {-.8f, 0.f, .8f}) in.box({-13.3f, y, zp + 1.2f}, {.07f, .5f, .3f}, gasket, .02f);
        in.box({-14.7f, 0, zp + .8f}, {.6f, .6f, .16f}, gasket, .05f);
        in.box({-15.f, 0, zp + 1.25f}, {.12f, .56f, .8f}, gasket, .05f);
        in.rod({-14.7f, 0, zp + .1f}, {-14.7f, 0, zp + .75f}, .06f, zinc);
        for (float y : {-.35f, .35f}) in.rod({-13.85f, y, zp + .95f}, {-14.35f, y * 1.3f, zp + 1.05f}, .018f, zinc);

        // Doors, exterior stairs, rails.
        auto r = block("Stairs and rails", rails);
        for (float s : sides) {
            for (float x : {-22.9f, -18.35f, -13.25f}) {
                auto d = r.as(house).in(at({x, s * (w + .012f), z0 + .1f}) * mirrored(s));
                if (x < -20 || x > -15 || s > 0) {
                    d.box({0, 0, .95f}, {.82f, .05f, 1.9f}, trim, .02f);
                    d.box({0, .03f, .95f}, {.66f, .02f, 1.72f}, white, .012f);
                    d.rod({-.27f, .06f, .92f}, {-.27f, .06f, 1.06f}, .014f, zinc, 8);
                    d.box({0, .042f, 1.42f}, {.3f, .012f, .4f}, gasket, .02f);
                }
            }
            stairs(r, {-26.35f, s * 2.75f, tugDeck + .05f}, {-24.75f, s * 2.75f, z1 + .1f}, .72f);
            stairs(r, {-17.6f, s * 2.62f, z1 + .12f}, {-16.35f, s * 2.62f, 5.35f}, .6f);
            r.box({-15.6f, s * 2.64f, 5.36f}, {1.6f, .85f, .05f}, zinc, .01f);
            r.railing({{-16.35f, s * 3.04f, 5.38f}, {-14.8f, s * 3.04f, 5.38f}, {-14.8f, s * 2.3f, 5.38f}}, .95f, 3, .8f, .019f, white);
            r.railing({{-24.35f, s * 3.78f, z1 + .11f}, {dr + .06f, s * 3.78f, z1 + .11f}}, 1.02f, 3, 1.35f, .021f, white);
            r.railing({{dl + .06f, s * 2.3f, z1 + .11f}, {dl + .06f, s * 3.78f, z1 + .11f}, {-24.35f, s * 3.78f, z1 + .11f}}, 1.02f, 3, .8f, .021f, white);
            r.lifeRing(at({-20.6f, s * (w + .05f), 2.95f}) * Mat4::rotation_x(kHalfPi), .27f, orange, radome);
        }
        r.railing({{dr + .06f, 3.78f, z1 + .11f}, {dr + .06f, -3.78f, z1 + .11f}}, 1.02f, 3, 1.35f, .021f, white);
        r.railing({{dl + .06f, 2.3f, z1 + .11f}, {dl + .06f, -2.3f, z1 + .11f}}, 1.02f, 3, 1.1f, .021f, white);

        // Workboat skiff on the second deck aft, AC units, lockers.
        r.box({-20.1f, .9f, 6.52f}, {1.15f, .9f, .55f}, roofGrey, .05f);
        r.lathe({{.34f, 0}, {.34f, .05f}, {.3f, .05f}, {0, .02f}}, black, 26, at({-20.1f, .9f, 6.8f}));
        r.box({-18.2f, -1.1f, 6.45f}, {.9f, .75f, .42f}, white, .05f);
        r.box({-12.0f, 0, 4.25f}, {.6f, 2.f, .6f}, white, .04f);
    }

    void exhaust() {
        auto a = block("Exhaust stacks", stack);
        for (float s : sides) {
            std::vector<Vec2> base, slope;
            for (int i = 0; i < 28; i++) {
                float t = kTwoPi * i / 28;
                base.emplace_back(.78f * std::copysign(std::pow(std::abs(std::cos(t)), .75f), std::cos(t)), .5f * std::copysign(std::pow(std::abs(std::sin(t)), .75f), std::sin(t)));
            }
            auto f = a.in(at({-22.7f, s * 2.35f, 3.9f}));
            auto tier = [&](float za, float zb, float grow, Mat m) {
                f.sheet(28, 3, m, [&](float u, float v) {
                    Vec2 p = base[size_t(std::lround(u * 28)) % 28];
                    float z = lerpf(za, zb, v);
                    return Vec3{p.x * grow - .1f * z, p.y * grow, z};
                }, {});
            };
            tier(0, 2.2f, 1, white);
            tier(2.2f, 2.75f, 1.02f, trim);
            tier(2.75f, 3.5f, 1.02f, black);
            std::vector<Vec2> lid;
            for (Vec2 p : base) lid.push_back({p.x * 1.02f - .35f, p.y * 1.02f});
            f.plate(lid, .02f, black, at(Z * 3.45f));
            for (float x : {-.7f, -.08f})
                f.pipe({{x, 0, 3.3f}, {x - .02f, 0, 3.85f}, {x - .16f, 0, 4.2f}, {x - .5f, 0, 4.4f}}, .13f, worn, 16);
            for (int i = 0; i < 7; i++) f.box({-.08f, s * .5f, .5f + .13f * i}, {.8f, .06f, .05f}, roofGrey, .01f);
            f.as(rails).ladder({.8f, 0, .1f}, {.5f, 0, 3.3f}, Y, .34f, zinc, .015f);
        }
        a.beam({-22.95f, -1.9f, 6.5f}, {-22.95f, 1.9f, 6.5f}, .1f, .14f, white);
    }

    void topHamper() {
        auto a = block("Radar mast and searchlights", stack);
        const float z = 7.4f;
        for (float s : sides) {
            a.rod({-15.9f, s * .55f, z}, {-15.6f, s * .08f, 10.f}, .045f, white, 12);
            // Carbon-arc style searchlights either side of the pilot house roof.
            a.rod({-12.75f, s * 1.45f, z}, {-12.75f, s * 1.45f, z + .38f}, .06f, white, 14);
            auto lamp = a.in(at({-12.95f, s * 1.45f, z + .66f}) * Mat4::rotation_y(kHalfPi + .05f));
            lamp.lathe({{0, -.06f}, {.16f, -.02f}, {.26f, .08f}, {.28f, .5f}, {.26f, .5f}}, white, 28);
            lamp.lathe({{.26f, .46f}, {0, .47f}}, lens, 28);
            a.rod({-14.5f, s * 2.2f, z}, {-14.9f, s * 2.3f, z + 3.6f}, .013f, radome, 6, .005f);
            a.box({-12.55f, s * 2.35f, 7.05f}, {.4f, .06f, .3f}, black, .01f);
            a.ball({-12.5f, s * 2.43f, 7.05f}, Vec3{.09f, .06f, .09f}, s > 0 ? lampRed : lampGreen, 14);
            a.box({-16.95f, s * 1.5f, 7.5f}, {.18f, .32f, .24f}, black, .03f);
        }
        a.rod({-15.6f, 0, 9.7f}, {-15.6f, 0, 11.3f}, .05f, white, 14, .03f);
        a.beam({-15.6f, -1.1f, 10.2f}, {-15.6f, 1.1f, 10.2f}, .08f, .08f, white);
        a.box({-15.2f, 0, 9.35f}, {.9f, .6f, .05f}, white);
        a.lathe({{0, 0}, {.2f, 0}, {.2f, .2f}, {.1f, .28f}, {0, .28f}}, radome, 22, at({-15.1f, 0, 9.38f}));
        a.add(geom_ops::make_beveled_box({.085f, 1.3f, .07f}, .034f, radome, stack), at({-15.1f, 0, 9.73f}) * Mat4::rotation_z(.7f));
        a.lathe({{0, 0}, {.17f, 0}, {.17f, .16f}, {.08f, .22f}, {0, .22f}}, radome, 20, at({-14.2f, .7f, z + .2f}));
        a.add(geom_ops::make_beveled_box({.07f, .85f, .06f}, .03f, radome, stack), at({-14.2f, .7f, z + .5f}) * Mat4::rotation_z(-.4f));
        for (float y : {-.95f, 0.f, .95f}) a.lathe({{0, 0}, {.07f, 0}, {.07f, .14f}, {0, .16f}}, lens, 14, at({-15.6f, y, y == 0 ? 11.3f : 10.24f}));
        for (float y : {-.35f, -.55f}) a.lathe({{.025f, 0}, {.03f, .4f}, {.11f, .55f}, {.1f, .55f}, {0, .4f}}, zinc, 18, at({-14.1f, y, z + .15f}) * Mat4::rotation_y(kHalfPi));
        wire.line({-15.6f, 0, 11.2f}, {-22.9f, 0, 6.6f}, .009f, .12f);
    }

    void winchesAndWires() {
        auto a = block("Winches and bitts", rails);
        for (float s : sides) {
            // Hand winch for the face wire.
            Vec3 c{-10.55f, s * 3.25f, tugDeck + .48f};
            a.box(c - Z * .4f, {1.f, .9f, .08f}, black, .01f);
            for (float e : sides) {
                a.lathe({{.06f, 0}, {.36f, 0}, {.36f, .04f}, {.06f, .04f}}, trim, 28, at(c + Y * (e * .26f - .02f)) * Mat4::rotation_x(-kHalfPi));
                a.plate({{-.32f, -.4f}, {.32f, -.4f}, {.09f, .1f}, {-.09f, .1f}}, .03f, black, Mat4::from_basis(X, Z, -Y, c + Y * (e * .35f)));
            }
            for (int i = 0; i < 11; i++) a.ring(at(c + Y * (-.21f + .042f * i)) * Mat4::rotation_x(kHalfPi), .2f, .023f, cable, 24, 6);
            a.ring(at(c + Vec3{0, s * .48f, 0}) * Mat4::rotation_x(kHalfPi), .3f, .02f, yellow, 28, 8);
            for (int i = 0; i < 4; i++) a.rod(c + Y * (s * .48f), c + Vec3{.3f * std::cos(i * kHalfPi + .4f), s * .48f, .3f * std::sin(i * kHalfPi + .4f)}, .014f, yellow, 6);
            a.bollard({-9.5f, s * 3.62f, tugDeck + .02f}, .12f, .5f, .5f, black);
            a.bollard({-25.9f, s * 3.2f, tugDeck + .02f}, .12f, .5f, .5f, black);
            a.bollard({-17.f, s * 3.62f, tugDeck + .02f}, .09f, .4f, .4f, black);
            // Face wires: straight to the near timberhead, then crossed under tension.
            Vec3 lead{-9.5f, s * 3.62f, tugDeck + .3f}, near{-7.2f, s * 4.35f, bargeDeck + .3f}, far{-7.2f, s * -1.4f, bargeDeck + .25f};
            wire.line(c + Vec3{.05f, 0, .2f}, lead + Vec3{-.3f, 0, .08f}, .015f);
            wire.line(lead + Vec3{-.25f, s * .12f, .05f}, near, .015f, .02f);
            wire.line(lead + Vec3{.25f, s * -.12f, .02f}, near + Vec3{.2f, 0, -.05f}, .015f, .03f);
            wire.line({-9.35f, s * 1.75f, tugDeck + .3f}, far, .015f, .03f);
            a.bollard({-9.35f, s * 1.75f, tugDeck + .03f}, .09f, .36f, .36f, black);
            a.bollard({-7.2f, s * 1.4f, bargeDeck}, .1f, .4f, .42f, black);
            // Turns of rope and wire on the timberheads.
            for (int i = 0; i < 4; i++) a.ring(at({-7.43f, s * 4.35f, bargeDeck + .13f + .035f * i}), .122f, .018f, cable, 20, 6);
            for (int i = 0; i < 4; i++) a.ring(at({-25.65f, s * 3.2f, tugDeck + .15f + .045f * i}), .142f, .022f, hawser, 20, 6);
            rope.coil({-25.2f, s * 3.55f, tugDeck + .06f}, .13f, .42f, .024f, 3, seed.child("stern line", s > 0));
            rope.coil({-12.0f, s * 3.62f, tugDeck + .04f}, .1f, .32f, .02f, 3, seed.child("head line", s > 0));
            a.lathe({{.13f, 0}, {.13f, .5f}, {.23f, .52f}, {.24f, .6f}, {.14f, .7f}, {0, .72f}}, white, 20, at({-26.6f, s * 1.2f, tugDeck}));
        }
        // Capstan and ratchet box between the knees, engine hatch aft.
        a.lathe({{.36f, 0}, {.36f, .06f}, {.2f, .12f}, {.16f, .42f}, {.24f, .56f}, {.22f, .62f}, {0, .62f}}, trim, 26, at({-10.6f, 0, tugDeck + .04f}));
        a.box({-25.6f, 0, tugDeck + .25f}, {1.1f, 1.5f, .42f}, deckRed, .04f);
        for (int i = 0; i < 6; i++) a.box({-11.4f, -.8f + .32f * i, tugDeck + .11f}, {.62f, .1f, .1f}, worn, .02f);
    }

    void build() {
        towboatHull();
        bargeHull();
        cargoLoad();
        superstructure();
        exhaust();
        topHamper();
        winchesAndWires();
        for (auto* r : {&wire, &rope}) out.curves.push_back(std::move(r->set));
        launch(1240000, 30, 3);
        // Silt-laden inland water: brown-olive volume with little clarity.
        sea({{.02f, .0192f, .0105f}, {.1f, .09f, .035f}, 32, 12, .2f + .3f * saturate(env.wind_damage), 2.9f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "river_push_tug_barge";
    out.category = "vehicle.maritime";
    Tow{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("river_push_tug_barge", "vehicle.maritime",
                    "55 m inland push boat with twin stacks and push knees faced up to a coal-heaped open hopper barge",
                    generate)
