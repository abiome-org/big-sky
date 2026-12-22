#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto granite = mat_id(B::SierraGranite), asphalt = mat_id(B::AsphaltWeathered);
constexpr auto zinc = mat_id(B::GalvanizedSteel), dark = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float walkZ = .15f, deep = 1.12f, curbW = .15f;
constexpr float wheelR = .335f, wheelbase = 1.09f, tireR = .0215f;

float sq(float x) { return x * x; }

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

template <class Point> Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

// Assembly frame: X along the curb, Y toward the street, Z up.
struct Frame {
    Mesh& m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4& t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void ring(Vec3 p, float r, float gauge, float h, MaterialId id, int n = 40) const {
        append_mesh(m, geom_ops::make_hollow_cylinder(r - gauge, r, h, n, 1, id, part),
                    xf * Mat4::translation(p));
    }
    void tube(const std::vector<Vec3>& points, float r, MaterialId id, int n = 14) const {
        std::vector<Vec2> section;
        for (int i = 0; i < n; i++) section.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> path;
        for (Vec3 p : points) path.push_back({p, Vec2(1)});
        SweepOptions o;
        o.cap_ends = true;
        o.material = id;
        o.part = part;
        append_mesh(m, geom_ops::sweep_profile(section, path, o), xf);
    }
    // Six-sided patch between two surfaces, for curved plate and folded sheet.
    template <class Top, class Bottom>
    void shell(int nx, int ny, MaterialId id, Top top, Bottom bottom, float tint = 0) const {
        auto put = [&](int a, int b, auto f) {
            append_mesh(m, grid(a, b, id, part, [&](float u, float v, SurfaceAttrs&) { return f(u, v); }), xf, tint);
        };
        put(nx, ny, [&](float u, float v) { return top(u, v); });
        put(nx, ny, [&](float u, float v) { return bottom(1 - u, v); });
        for (int s : {0, 1}) {
            put(nx, 1, [&](float u, float v) { float q = s ? 1 - u : u; return lerp(bottom(q, s), top(q, s), v); });
            put(ny, 1, [&](float u, float v) { float q = s ? u : 1 - u; return lerp(bottom(s, q), top(s, q), v); });
        }
    }
    void pane(float w, float h, MaterialId id) const {
        Mesh p;
        p.default_material = id;
        p.default_part = part;
        p.positions = {{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}};
        p.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(m, p, xf);
    }
};

// Single-stroke sign lettering on a 4 x 6 grid. Digit pairs are x, y and a
// space lifts the pen. Drawn round-capped, it resembles routed transit type.
const char* strokes(char c) {
    switch (c) {
    case 'A': return "002640 1232";
    case 'B': return "00063645443303 3342413000";
    case 'C': return "4536160501103041";
    case 'D': return "00062644422000";
    case 'E': return "46060040 0333";
    case 'F': return "460600 0333";
    case 'G': return "45361605011030414323";
    case 'H': return "0006 4046 0343";
    case 'I': return "2026";
    case 'K': return "0006 4603 1440";
    case 'L': return "060040";
    case 'M': return "0006234640";
    case 'N': return "00064046";
    case 'O':
    case '0': return "100105163645413010";
    case 'P': return "00063645443303";
    case 'R': return "00063645443303 2340";
    case 'S': return "453616050413334241301001";
    case 'T': return "0646 2026";
    case 'U': return "060110304146";
    case 'V': return "062046";
    case 'W': return "0610243046";
    case 'Y': return "062346 2320";
    case '1': return "152620";
    case '2': return "05163645430040";
    case '3': return "05163645443323 334241301001";
    case '4': return "30360242";
    case '5': return "460603334241301001";
    case '6': return "36160501103041423303";
    case '7': return "064610";
    case '8': return "13040516364544331302011030414233 1333";
    case '9': return "10304145361605041343";
    default: return "";
    }
}

struct Canvas {
    int w, h;
    std::vector<Vec4> px;
    Canvas(int w, int h, Vec3 fill) : w(w), h(h), px(size_t(w) * h, Vec4(fill, 1)) {}

    template <class Distance> void paint(Vec2 lo, Vec2 hi, Vec3 rgb, Distance d) {
        for (int y = std::max(0, int(lo.y) - 1); y < std::min(h, int(hi.y) + 2); y++)
            for (int x = std::max(0, int(lo.x) - 1); x < std::min(w, int(hi.x) + 2); x++) {
                float cover = saturate(.5f - d(Vec2{x + .5f, y + .5f}));
                Vec4& p = px[size_t(y) * w + x];
                p = Vec4(lerp(p.xyz(), rgb, cover), 1);
            }
    }
    void line(Vec2 a, Vec2 b, float r, Vec3 rgb) {
        Vec2 ab = b - a;
        paint({std::min(a.x, b.x) - r, std::min(a.y, b.y) - r}, {std::max(a.x, b.x) + r, std::max(a.y, b.y) + r}, rgb,
              [&](Vec2 p) {
                  float t = saturate(dot(p - a, ab) / std::max(1e-6f, dot(ab, ab)));
                  return length(p - a - ab * t) - r;
              });
    }
    void rect(Vec2 lo, Vec2 hi, Vec3 rgb, float r = 0) {
        Vec2 c = (lo + hi) * .5f, e = (hi - lo) * .5f - Vec2(r);
        paint(lo, hi, rgb, [&](Vec2 p) {
            float dx = std::abs(p.x - c.x) - e.x, dy = std::abs(p.y - c.y) - e.y;
            return length(Vec2{std::max(0.f, dx), std::max(0.f, dy)}) + std::min(0.f, std::max(dx, dy)) - r;
        });
    }
    void disc(Vec2 c, float r, Vec3 rgb) { line(c, c, r, rgb); }
    float width(std::string_view s, float size) const { return (s.size() * 5.8f - 1.8f) * size / 6; }
    void text(Vec2 p, float size, std::string_view s, Vec3 rgb, float weight = .11f) {
        float k = size / 6;
        for (char c : s) {
            Vec2 last;
            bool pen = false;
            for (const char* q = strokes(c); *q;) {
                if (*q == ' ') {
                    pen = false;
                    ++q;
                    continue;
                }
                Vec2 v = p + Vec2{(q[0] - '0') * k, size - (q[1] - '0') * k};
                if (pen) line(last, v, weight * size * .62f, rgb);
                last = v;
                pen = true;
                q += 2;
            }
            p.x += 5.8f * k;
        }
    }
    void centered(float y, float size, std::string_view s, Vec3 rgb, float weight = .11f) {
        text({.5f * (w - width(s, size)), y}, size, s, rgb, weight);
    }

    // Box filter to the press resolution, keeping antialiased edges.
    Canvas reduced(int k) const {
        Canvas c(w / k, h / k, {});
        for (int y = 0; y < c.h; y++)
            for (int x = 0; x < c.w; x++) {
                Vec4 sum;
                for (int j = 0; j < k * k; j++) sum = sum + px[size_t(y * k + j / k) * w + x * k + j % k];
                c.px[size_t(y) * c.w + x] = sum * (1.f / (k * k));
            }
        return c;
    }
    Vec4 at_texel(int x, int y) const { return px[size_t(std::min(y, h - 1)) * w + std::min(x, w - 1)]; }

    // Print the artwork as vertex reflectance on a sheet facing +Y. Cells split
    // only where corner interpolation misses a texel, so flat ink stays coarse.
    void press(Mesh& m, const Mat4& xf, float width, float height, MaterialId id, PartId part) const {
        Mesh sheet;
        sheet.default_material = id;
        sheet.default_part = part;
        auto emit = [&](int x, int y, int nx, int ny) {
            uint32_t k = sheet.positions.size();
            for (auto [a, b] : {std::pair{x, y}, {x, y + ny}, {x + nx, y + ny}, {x + nx, y}}) {
                Vec4 c = at_texel(a, b);
                c.w = saturate(.04f + 1.04f * luminance(c.xyz()));
                sheet.positions.push_back({(.5f - float(a) / w) * width, 0, (.5f - float(b) / h) * height});
                sheet.uvs.push_back({float(a) / w, float(b) / h});
                sheet.vertex_albedo.push_back(c);
            }
            sheet.indices.insert(sheet.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        };
        auto split = [&](auto&& self, int x, int y, int nx, int ny) -> void {
            bool flat = true;
            Vec4 a = at_texel(x, y), b = at_texel(x + nx, y), c = at_texel(x, y + ny), d = at_texel(x + nx, y + ny);
            for (int j = 0; j <= ny && flat; j++)
                for (int i = 0; i <= nx && flat; i++) {
                    float u = float(i) / nx, v = float(j) / ny;
                    Vec4 e = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v + at_texel(x + i, y + j) * -1.f;
                    flat = max_component(abs_v(e.xyz())) < .035f;
                }
            if (flat || (nx < 2 && ny < 2)) return emit(x, y, nx, ny);
            int hx = nx > 1 ? nx / 2 : nx, hy = ny > 1 ? ny / 2 : ny;
            for (int j = 0; j < ny; j += hy)
                for (int i = 0; i < nx; i += hx) self(self, x + i, y + j, hx, hy);
        };
        constexpr int cell = 32;
        for (int y = 0; y < h; y += cell)
            for (int x = 0; x < w; x += cell) split(split, x, y, cell, cell);
        append_mesh(m, sheet, xf);
    }
};

struct Station {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    int docks = int(clampf(params.get_float("docks", 8), 3, 24));
    int bikes = int(clampf(params.get_float("bikes", 5), 0, float(docks)));
    float pitch = .76f;
    float half = .5f * (docks * pitch + 2.92f);
    float first = -half + 2.36f; // First dock, beyond the kiosk zone.
    float swing = deg_to_rad(clampf(params.get_float("dock_angle", 34), 0, 45));
    float wear = saturate(.35f * env.age + .65f * env.weathering);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 17;

    PartId pad = out.register_part("Concrete island", "ground.sidewalk");
    PartId curb = out.register_part("Granite curb", "ground.curb");
    PartId lane = out.register_part("Street apron", "ground.asphalt");
    PartId paint = out.register_part("Buffer markings", "ground.road_marking");
    PartId dock = out.register_part("Locking docks", "structure.bike_dock");
    PartId plate = out.register_part("Base plates", "structure.base_plate");
    PartId kiosk = out.register_part("Payment kiosk", "structure.kiosk");
    PartId solar = out.register_part("Solar mast", "structure.solar");
    PartId map = out.register_part("Map panel", "structure.signage");
    PartId bollard = out.register_part("Flexible delineators", "structure.bollard");
    PartId frameset = out.register_part("Bicycle frames", "vehicle.bicycle");
    PartId wheel = out.register_part("Bicycle wheels", "vehicle.wheel");
    PartId trim = out.register_part("Bicycle controls", "vehicle.trim");
    PartId litter = out.register_part("Leaves and grit", "ground.litter");

    MaterialId finish(MaterialId from, const char* name, Vec3 rgb, float nir, float rough, float metallic = 0, float coat = 0, D detail = D::None) {
        auto m = out.custom_materials.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metallic;
        m.coat_weight = coat;
        m.anisotropy = 0;
        if (detail != D::None) m.micro_detail = detail;
        m.weathering_tint = lerp(rgb * .55f, {.10f, .088f, .068f}, .3f);
        return out.custom_materials.register_material(m);
    }
    Vec3 livery{params.get_float("livery_r", .012f), params.get_float("livery_g", .170f), params.get_float("livery_b", .205f)};
    MaterialId enamel = finish(dark, "livery_enamel", livery, .30f, .30f, 0, .55f);
    MaterialId accent = finish(dark, "accent_enamel", {.56f, .215f, .018f}, .58f, .32f, 0, .45f);
    MaterialId alloy = finish(zinc, "brushed_alloy", {.50f, .505f, .50f}, .53f, .32f, .92f);
    MaterialId stainless = finish(zinc, "stainless", {.49f, .48f, .455f}, .53f, .25f, .95f);
    MaterialId galvanized = finish(zinc, "galvanized_plate", {.33f, .34f, .345f}, .33f, .50f, .72f);
    MaterialId charcoal = finish(zinc, "charcoal_powdercoat", {.034f, .036f, .039f}, .055f, .46f, 0, .06f);
    MaterialId tire = finish(dark, "tire_rubber", {.028f, .027f, .026f}, .04f, .84f);
    MaterialId polymer = finish(dark, "black_polymer", {.021f, .021f, .022f}, .036f, .56f);
    MaterialId vinyl = finish(dark, "saddle_vinyl", {.027f, .026f, .026f}, .045f, .48f, 0, .08f);
    MaterialId white = finish(dark, "white_polymer", {.58f, .585f, .57f}, .62f, .38f, 0, .15f);
    MaterialId ruby = finish(dark, "ruby_reflector", {.30f, .008f, .006f}, .32f, .14f, 0, .8f);
    MaterialId print_ink = finish(dark, "printed_vinyl", {.4f, .4f, .38f}, .45f, .36f, 0, .12f);
    MaterialId cellGlass = finish(dark, "solar_panel", {.012f, .023f, .046f}, .027f, .16f);
    MaterialId screen = finish(dark, "kiosk_display", {.018f, .026f, .032f}, .03f, .10f, 0, .8f);
    MaterialId slab = finish(mat_id(B::CastConcrete), "broomed_island", {.268f, .254f, .222f}, .295f, .87f, 0, 0, D::LimeMortar);
    MaterialId joint = finish(mat_id(B::LimeMortar), "joint_filler", {.066f, .06f, .05f}, .10f, .92f);
    MaterialId marking = finish(asphalt, "buffer_line_white", {.47f, .465f, .43f}, .49f, .82f);
    MaterialId leaf = foliage();

    MaterialId foliage() {
        auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        m.name = "fallen_leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.21f, .112f, .035f}, .41f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.09f, .042f, .01f}, .3f);
        return out.custom_materials.register_material(m);
    }

    Mesh prints{};
    void print(const Frame& f, float w, float h, const Canvas& art, MaterialId id) { art.press(prints, f.xf, w, h, id, f.part); }

    Frame group(const char* name, PartId part, Mat4 xf = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto& g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }

    // Convex polygon in local XZ, extruded across Y with eased edges.
    static void slabbed(const Frame& f, const std::vector<Vec2>& outline, float thick, float bevel, MaterialId id) {
        Vec2 mid;
        for (Vec2 p : outline) mid += p * (1.f / outline.size());
        Mesh m;
        m.default_material = id;
        m.default_part = f.part;
        size_t n = outline.size();
        auto ring = [&](float y, float inset) {
            std::vector<Vec3> r;
            for (Vec2 p : outline) {
                Vec2 d = p - mid;
                Vec2 q = mid + d * std::max(0.f, 1 - inset / std::max(1e-4f, length(d)));
                r.push_back({q.x, y, q.y});
            }
            return r;
        };
        auto quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
            uint32_t k = m.positions.size();
            Vec3 normal = normalize(cross(b - a, d - a));
            m.positions.insert(m.positions.end(), {a, b, c, d});
            m.normals.insert(m.normals.end(), 4, normal);
            m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        };
        std::array<std::vector<Vec3>, 4> r{ring(-thick / 2, bevel), ring(-thick / 2 + bevel, 0), ring(thick / 2 - bevel, 0), ring(thick / 2, bevel)};
        for (int j = 0; j < 3; j++)
            for (size_t i = 0; i < n; i++) quad(r[j][i], r[j][(i + 1) % n], r[j + 1][(i + 1) % n], r[j + 1][i]);
        for (int side : {0, 3}) {
            uint32_t k = m.positions.size();
            for (Vec3 p : r[side]) {
                m.positions.push_back(p);
                m.normals.push_back(Y * (side ? 1.f : -1.f));
            }
            for (uint32_t i = 1; i + 1 < n; i++)
                if (side) m.indices.insert(m.indices.end(), {k, k + i + 1, k + i});
                else m.indices.insert(m.indices.end(), {k, k + i, k + i + 1});
        }
        append_mesh(f.m, m, f.xf);
    }
    // Counterclockwise outline with rounded corners.
    static std::vector<Vec2> rounded(const std::vector<Vec2>& corner, float radius, int n = 6) {
        std::vector<Vec2> r;
        for (size_t i = 0; i < corner.size(); i++) {
            Vec2 c = corner[i], a = corner[(i + corner.size() - 1) % corner.size()] - c, b = corner[(i + 1) % corner.size()] - c;
            Vec2 p = c + a * (std::min(radius, .48f * length(a)) / length(a)), q = c + b * (std::min(radius, .48f * length(b)) / length(b));
            for (int j = 0; j <= n; j++) {
                float t = float(j) / n, u = 1 - t;
                r.push_back(p * (u * u) + c * (2 * u * t) + q * (t * t));
            }
        }
        return r;
    }

    // ---- Bicycle: X forward from the rear axle, Y to the rider's left, Z up.
    size_t wheel_id = 0, bike_id = 0;
    Prototype road_wheel() const {
        Prototype p;
        p.name = "Spoked wheel";
        Mesh m;
        m.default_material = tire;
        m.default_part = wheel;
        float R = wheelR - tireR;
        append_mesh(m, grid(64, 14, tire, wheel, [&](float u, float v, SurfaceAttrs& a) {
            float b = -kTwoPi * u, c = kTwoPi * v;
            // Shallow file tread on the crown and a reflective sidewall groove.
            float crown = std::max(0.f, std::cos(c)), tread = .0011f * crown * (std::sin(b * 180) > 0 ? 1.f : 0.f);
            float r = R + (tireR + tread) * std::cos(c);
            a.wear = wear * crown;
            return Vec3{r * std::cos(b), (tireR * .95f) * std::sin(c), r * std::sin(b)};
        }));
        for (float s : {-1.f, 1.f})
            append_mesh(m, grid(64, 1, white, wheel, [&](float u, float v, SurfaceAttrs&) {
                float b = -s * kTwoPi * u, r = R + .0055f - .004f * v;
                return Vec3{r * std::cos(b), s * (tireR * .95f + .0005f), r * std::sin(b)};
            }));
        // Box-section rim.
        const std::array<Vec2, 9> rim{Vec2{-.0135f, .000f}, {-.0150f, -.010f}, {-.0125f, -.021f}, {-.006f, -.026f}, {.006f, -.026f}, {.0125f, -.021f}, {.0150f, -.010f}, {.0135f, .000f}, {-.0135f, .000f}};
        append_mesh(m, grid(64, 8, alloy, wheel, [&](float u, float v, SurfaceAttrs&) {
            float b = -kTwoPi * u;
            Vec2 q = rim[std::lround(v * 8)];
            float r = R - .010f + q.y;
            return Vec3{r * std::cos(b), -q.x, r * std::sin(b)};
        }));
        Frame f{m, wheel};
        auto h = f.local(Mat4::rotation_x(kHalfPi));
        h.rod({0, 0, -.050f}, {0, 0, .050f}, .017f, alloy, 20);
        for (float s : {-1.f, 1.f}) {
            h.rod({0, 0, s * .030f - .0015f}, {0, 0, s * .030f + .0015f}, .030f, alloy, 24);
            h.rod({0, 0, s * .050f}, {0, 0, s * .064f}, .009f, stainless, 6);
        }
        p.meshes.push_back(std::move(m));
        CurveSet spokes;
        spokes.name = "Spokes";
        spokes.type = CurveSet::CurveType::RoundBSpline;
        spokes.material = stainless;
        spokes.part = wheel;
        for (int i = 0; i < 32; i++) {
            float a = kTwoPi * i / 32, s = i & 1 ? 1.f : -1.f, cross_by = (i & 2 ? 1.f : -1.f) * .92f;
            Vec3 hub{.028f * std::cos(a + cross_by), s * .030f, .028f * std::sin(a + cross_by)};
            Vec3 rim_point{(R - .032f) * std::cos(a), s * .002f, (R - .032f) * std::sin(a)};
            spokes.add_strand({hub, lerp(hub, rim_point, .5f), rim_point}, {.00115f, .00095f, .0012f}, 0);
        }
        // Valve stem and spoke reflectors.
        spokes.add_strand({{0, 0, R - .034f}, {0, 0, R - .07f}}, {.003f, .0025f}, 0);
        p.curves.push_back(std::move(spokes));
        Mesh& w = p.meshes.front();
        Frame g{w, wheel};
        for (int i = 0; i < 2; i++) g.local(Mat4::rotation_y(kPi * i + .5f)).box({0, 0, .21f}, {.075f, .007f, .024f}, accent, .003f);
        return p;
    }

    void fender(Frame f, Vec3 hub, float from, float to, float width, MaterialId id) const {
        auto arc = [&](float u, float v, float lift) {
            float a = lerpf(from, to, v), s = 2 * u - 1, r = wheelR + .019f - .011f * s * s + lift;
            float w = width * (1 - .35f * std::pow(std::abs(2 * v - 1), 7.f));
            return hub + Vec3{r * std::cos(a), -s * w / 2, r * std::sin(a)};
        };
        f.shell(8, 36, id, [&](float u, float v) { return arc(u, v, .0012f); }, [&](float u, float v) { return arc(u, v, -.0012f); });
    }

    // Tapered oval beam along a smoothed centreline.
    static void beam(const Frame& f, const std::vector<Vec3>& path, const std::vector<Vec2>& radii, MaterialId id) {
        std::vector<Vec2> section;
        for (int i = 0; i < 18; i++) section.push_back({std::cos(kTwoPi * i / 18), std::sin(kTwoPi * i / 18)});
        std::vector<SweepKnot> knots;
        for (size_t i = 0; i < path.size(); i++) knots.push_back({path[i], radii[i]});
        SweepOptions o;
        o.cap_ends = true;
        o.steps_per_span = 5;
        o.material = id;
        o.part = f.part;
        append_mesh(f.m, geom_ops::sweep_profile(section, knots, o), f.xf);
    }

    Prototype bicycle() const {
        Prototype p;
        p.name = "Share bicycle";
        Mesh m;
        Frame f{m, frameset};
        const Vec3 rear{0, 0, wheelR}, front{wheelbase, 0, wheelR}, bracket{.435f, 0, .285f};
        const Vec3 seat{.285f, 0, .70f}, crown{.985f, 0, .705f}, head{.948f, 0, .845f};
        // Deep step-through main tube, seat mast and stays.
        beam(f, {{.955f, 0, .775f}, {.865f, 0, .600f}, {.735f, 0, .432f}, {.585f, 0, .330f}, bracket}, {{.031f, .037f}, {.031f, .043f}, {.031f, .046f}, {.031f, .043f}, {.032f, .036f}}, enamel);
        beam(f, {bracket, lerp(bracket, seat, .5f), seat}, {{.024f, .027f}, {.021f, .023f}, {.0195f, .0195f}}, enamel);
        beam(f, {{.735f, 0, .455f}, {.56f, 0, .455f}, {.375f, 0, .500f}}, {{.016f, .017f}, {.014f, .015f}, {.013f, .014f}}, enamel);
        auto across = f.local(Mat4::rotation_x(kHalfPi));
        across.rod({bracket.x, bracket.z, -.045f}, {bracket.x, bracket.z, .045f}, .026f, enamel, 20);
        for (float s : {-1.f, 1.f}) {
            beam(f, {bracket + Vec3{-.02f, s * .024f, 0}, {.25f, s * .042f, .300f}, {.06f, s * .060f, .325f}, rear + Y * (s * .060f)}, {Vec2(.0125f), Vec2(.012f), Vec2(.010f), Vec2(.009f)}, enamel);
            beam(f, {{.305f, s * .012f, .655f}, {.245f, s * .038f, .575f}, {.10f, s * .058f, .430f}, rear + Y * (s * .060f)}, {Vec2(.0095f), Vec2(.0095f), Vec2(.0085f), Vec2(.008f)}, enamel);
            f.box(rear + Vec3{0, s * .062f, 0}, {.044f, .007f, .032f}, enamel, .003f);
            // Fork blades with forward rake.
            beam(f, {crown + Vec3{.004f, s * .036f, -.02f}, {1.022f, s * .053f, .575f}, {1.062f, s * .056f, .445f}, front + Y * (s * .056f)}, {{.013f, .016f}, {.0125f, .015f}, {.011f, .012f}, {.010f, .010f}}, enamel);
            f.box(front + Vec3{0, s * .058f, 0}, {.03f, .007f, .03f}, stainless, .003f);
        }
        f.box(crown + Vec3{.003f, 0, -.012f}, {.046f, .098f, .034f}, enamel, .010f);
        f.rod(crown - Z * .005f, head, .0255f, enamel, 20);
        for (float t : {.05f, .97f}) f.rod(lerp(crown, head, t) - Z * .008f, lerp(crown, head, t) + Z * .008f, .0285f, polymer, 20);
        // Docking tongue ahead of the head tube.
        f.box({1.012f, 0, .755f}, {.085f, .032f, .052f}, stainless, .006f);

        // Seatpost, clamp and a padded saddle.
        auto t = f.as(trim);
        const Vec3 saddle{.225f, 0, .925f};
        t.rod(seat, saddle - Z * .035f, .0145f, alloy, 18);
        t.rod(seat - Vec3{-.004f, 0, .012f}, seat + Vec3{-.005f, 0, .014f}, .025f, polymer, 18);
        t.rod(seat + Vec3{0, .02f, 0}, seat + Vec3{.0f, .075f, -.004f}, .005f, alloy, 10);
        auto cushion = [&](float u, float v, float lower) {
            // Nose to tail; the rear flares into two sit-bone lobes.
            float x = lerpf(.155f, -.125f, u), s = 2 * v - 1, tail = smoothstep(.25f, .85f, u);
            float w = lerpf(.021f, .098f, std::pow(tail, 1.15f)) * (1 - .55f * std::pow(std::max(0.f, (u - .86f) / .14f), 2.f)) * std::sqrt(std::min(1.f, .12f + 9 * u));
            float edge = std::pow(std::abs(s), 3.2f), channel = .008f * std::exp(-sq(s / .22f)) * smoothstep(.1f, .5f, u);
            float z = .022f + .017f * tail - .008f * std::sin(kPi * u) - channel - (.036f + .01f * tail) * edge;
            return saddle + Vec3{x, s * w, lerpf(z, -.030f + .012f * tail, lower)};
        };
        t.shell(22, 16, vinyl, [&](float u, float v) { return cushion(1 - u, v, 0); }, [&](float u, float v) { return cushion(1 - u, v, .8f); });
        t.box(saddle + Vec3{-.01f, 0, -.038f}, {.15f, .042f, .012f}, polymer, .004f);

        // Swept handlebar, quill stem, grips, levers and bell.
        const Vec3 clamp{.935f, 0, 1.075f};
        t.rod(head, {.915f, 0, 1.055f}, .0135f, alloy, 18);
        t.box({.923f, 0, 1.068f}, {.062f, .044f, .046f}, polymer, .012f);
        std::vector<Vec3> bar{{.735f, .315f, 1.055f}, {.80f, .300f, 1.068f}, {.885f, .235f, 1.096f}, {.932f, .12f, 1.088f}, clamp, {.932f, -.12f, 1.088f}, {.885f, -.235f, 1.096f}, {.80f, -.300f, 1.068f}, {.735f, -.315f, 1.055f}};
        t.tube(bar, .0115f, alloy, 14);
        for (float s : {-1.f, 1.f}) {
            Vec3 a{.728f, s * .3165f, 1.0535f}, b{.835f, s * .2795f, 1.0785f};
            t.rod(a, b, .0165f, polymer, 16);
            for (int i = 0; i < 9; i++) {
                Vec3 c = lerp(a, b, .08f + .1f * i), d = normalize(b - a);
                t.rod(c, c + d * .004f, .0178f, tire, 16);
            }
            t.box(b + Vec3{.018f, -s * .008f, .001f}, {.034f, .030f, .034f}, polymer, .007f);
            t.tube({b + Vec3{.030f, 0, -.006f}, b + Vec3{.030f, s * .012f, -.018f}, b + Vec3{-.02f, s * .035f, -.030f}, b + Vec3{-.075f, s * .045f, -.034f}}, .0045f, alloy, 10);
        }
        t.rod({.905f, .175f, 1.108f}, {.905f, .175f, 1.124f}, .024f, alloy, 24);
        t.rod({.905f, .175f, 1.124f}, {.905f, .175f, 1.131f}, .015f, alloy, 20);
        CurveSet cable;
        cable.name = "Brake cables";
        cable.type = CurveSet::CurveType::RoundBSpline;
        cable.material = polymer;
        cable.part = trim;
        for (float s : {-1.f, 1.f}) {
            cable.add_strand({{.87f, s * .24f, 1.082f}, {.985f, s * .19f, 1.09f}, {1.025f, s * .09f, 1.00f}, {.995f, s * .035f, .90f}, {.965f, s * .030f, .79f}, {.90f, s * .034f, .62f}}, std::vector<float>(6, .0026f), 0);
        }
        p.curves.push_back(std::move(cable));

        // Front cargo carrier: wire sides over a pressed tray, elastic strap.
        CurveSet wire;
        wire.name = "Basket wire";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = alloy;
        wire.part = trim;
        const Vec3 lo{1.035f, .135f, .795f}, hi{1.315f, .175f, 1.005f};
        auto corner = [&](float u, float v, float h) {
            float grow = .82f + .18f * h, cx = (lo.x + hi.x) / 2 + .012f * h;
            return Vec3{cx + (u - .5f) * (hi.x - lo.x) * grow, (v - .5f) * 2 * hi.y * grow, lerpf(lo.z, hi.z, h)};
        };
        t.box({(lo.x + hi.x) / 2, 0, lo.z}, {(hi.x - lo.x) * .82f, 2 * hi.y * .82f, .007f}, charcoal, .003f);
        for (int side = 0; side < 4; side++)
            for (int i = 0; i <= 11; i++) {
                float k = i / 11.f, u = side == 0 ? k : side == 1 ? 1 : side == 2 ? 1 - k : 0, v = side == 0 ? 0 : side == 1 ? k : side == 2 ? 1 : 1 - k;
                wire.add_strand({corner(u, v, 0), corner(u, v, .5f), corner(u, v, 1)}, {.0018f, .0018f, .0018f}, 0);
            }
        for (float h : {.30f, .62f}) {
            std::vector<Vec3> loop{corner(0, 0, h), corner(1, 0, h), corner(1, 1, h), corner(0, 1, h), corner(0, 0, h)};
            for (int i = 0; i < 4; i++) wire.add_strand({loop[i], lerp(loop[i], loop[i + 1], .5f), loop[i + 1]}, {.0021f, .0021f, .0021f}, 0);
        }
        p.curves.push_back(std::move(wire));
        for (int i = 0; i < 4; i++) {
            const std::array<Vec2, 5> c{Vec2{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 0}};
            t.rod(corner(c[i].x, c[i].y, 1), corner(c[i + 1].x, c[i + 1].y, 1), .0068f, polymer, 12);
            t.rod(corner(c[i].x, c[i].y, 0), corner(c[i].x, c[i].y, 1), .0045f, alloy, 10);
        }
        // Branded front panel and the carrier's fork-mounted struts.
        t.box(corner(1, .5f, .52f) + X * .006f, {.004f, .235f, .105f}, enamel, .0015f);
        t.box(corner(1, .5f, .52f) + X * .0086f, {.0016f, .15f, .022f}, white, .0004f);
        for (float s : {-1.f, 1.f}) t.tube({{1.045f, s * .10f, .795f}, {1.02f, s * .075f, .74f}, {1.006f, s * .042f, .690f}}, .008f, charcoal, 10);
        t.box({1.335f, 0, .815f}, {.030f, .052f, .036f}, polymer, .009f);
        t.box({1.351f, 0, .815f}, {.004f, .042f, .026f}, white, .001f);

        // Fenders, rear skirt guards and lamp.
        fender(f, front, .32f, 2.75f, .066f, enamel);
        fender(f, rear, .10f, 3.55f, .070f, enamel);
        for (float s : {-1.f, 1.f}) {
            for (float a : {1.2f, 3.2f}) t.rod(rear + Vec3{0, s * .062f, 0}, rear + Vec3{(wheelR + .012f) * std::cos(a), s * .036f, (wheelR + .012f) * std::sin(a)}, .0024f, stainless, 7);
            t.rod(front + Vec3{0, s * .058f, 0}, front + Vec3{(wheelR + .012f) * std::cos(2.6f), s * .034f, (wheelR + .012f) * std::sin(2.6f)}, .0024f, stainless, 7);
            auto guard = [&](float u, float v, float gap) {
                float a = lerpf(.62f, 2.62f, u), r = lerpf(.165f, wheelR + .014f, v);
                return rear + Vec3{r * std::cos(a), s * (.049f - .012f * v + gap), r * std::sin(a)};
            };
            f.shell(24, 4, white, [&](float u, float v) { return guard(s > 0 ? 1 - u : u, v, .001f); }, [&](float u, float v) { return guard(s > 0 ? 1 - u : u, v, -.001f); });
            // Livery band printed around the guard.
            f.shell(24, 2, enamel, [&](float u, float v) { return guard(s > 0 ? 1 - u : u, lerpf(.62f, .92f, v), .0021f); }, [&](float u, float v) { return guard(s > 0 ? 1 - u : u, lerpf(.62f, .92f, v), .0008f); });
        }
        t.box({-.225f, 0, .655f}, {.040f, .062f, .040f}, polymer, .010f);
        t.box({-.246f, 0, .655f}, {.006f, .050f, .028f}, ruby, .002f);

        // Enclosed drive with cranks, treadle pedals and a side stand.
        auto drive = f.as(trim);
        std::vector<Vec2> cover;
        for (int i = 0; i <= 14; i++) {
            float a = -kHalfPi + kPi * i / 14;
            cover.push_back({bracket.x + .098f * std::cos(a), bracket.z + .098f * std::sin(a)});
        }
        for (int i = 0; i <= 14; i++) {
            float a = kHalfPi + kPi * i / 14;
            cover.push_back({.058f * std::cos(a), wheelR + .058f * std::sin(a)});
        }
        slabbed(drive.offset(0, -.072f, 0), cover, .026f, .006f, polymer);
        for (float s : {-1.f, 1.f}) {
            float a = s > 0 ? .55f : .55f + kPi;
            Vec3 c = bracket + Y * (s * .098f), e = c + Vec3{.165f * std::cos(a), s * .008f, .165f * std::sin(a)};
            beam(drive, {c, lerp(c, e, .5f), e}, {{.013f, .008f}, {.011f, .007f}, {.012f, .008f}}, alloy);
            drive.rod(bracket + Y * (s * .04f), c, .012f, stainless, 14);
            drive.box(e + Y * (s * .058f), {.088f, .094f, .023f}, polymer, .006f);
            for (float x : {-.045f, .045f}) drive.box(e + Vec3{x, s * .058f, 0}, {.002f, .05f, .012f}, accent);
        }
        drive.rod({.33f, .055f, .285f}, {.17f, .085f, .245f}, .009f, alloy, 12);
        drive.rod({.17f, .085f, .245f}, {.155f, .088f, .24f}, .012f, polymer, 12);
        p.meshes.push_back(std::move(m));

        InstanceGroup g;
        g.prototype_index = out.instances[wheel_id].prototype_index;
        g.add(Mat4::translation(rear) * Mat4::rotation_y(.4f));
        g.add(Mat4::translation(front) * Mat4::rotation_y(1.3f));
        p.sub_instances.push_back(std::move(g));
        return p;
    }

    // ---- Dock hardware: X points toward the bicycle.
    void dock_point(Frame f, int number, bool occupied) {
        // Two triangular cheeks cradle the front wheel.
        const std::vector<Vec2> cheek = rounded({{-.30f, .012f}, {.27f, .012f}, {.055f, .835f}, {-.075f, .835f}}, .045f);
        for (float s : {-1.f, 1.f}) {
            slabbed(f.offset(0, s * .058f, 0), cheek, .020f, .004f, alloy);
            // Livery cap riveted over the upper cheek.
            slabbed(f.offset(0, s * .0695f, 0), rounded({{-.143f, .47f}, {.148f, .47f}, {.062f, .812f}, {-.082f, .812f}}, .025f), .004f, .001f, enamel);
            for (Vec2 q : {Vec2{-.115f, .50f}, {.118f, .50f}, {-.06f, .785f}, {.044f, .785f}}) f.rod({q.x, s * .071f, q.y}, {q.x, s * .0745f, q.y}, .006f, stainless, 10);
            f.box({-.01f, s * .073f, .11f}, {.44f, .016f, .035f}, charcoal, .003f);
        }
        // Rear spine, lock head and reader.
        Vec3 a{-.292f, 0, .02f}, b{-.082f, 0, .80f};
        Vec3 d = normalize(b - a);
        f.local(Mat4::from_basis(cross(Y, d), Y, d, (a + b) * .5f)).box({}, {.024f, .112f, length(b - a)}, charcoal, .004f);
        f.box({-.01f, 0, .842f}, {.150f, .145f, .040f}, charcoal, .012f);
        f.box({.052f, 0, .775f}, {.045f, .094f, .080f}, polymer, .008f);
        f.box({.077f, 0, .775f}, {.006f, .044f, .062f}, dark, .001f);
        f.local(at(-.022f, 0, .8635f)).rod({}, {0, 0, .004f}, .030f, polymer, 24);
        f.local(at(-.022f, 0, .8655f)).ring({}, .024f, .0035f, .0035f, occupied ? signal_red : signal_green, 24);
        f.box({.042f, 0, .8635f}, {.026f, .062f, .003f}, screen, .001f);
        // Dock number.
        Canvas c(48, 32, {.62f, .62f, .60f});
        c.centered(6, 20, std::string(1, char('0' + number / 10)) + char('0' + number % 10), {.02f, .03f, .035f}, .13f);
        for (float s : {-1.f, 1.f}) print(f.as(dock).local(at(-.012f, s * .0722f, .665f) * Mat4::rotation_z(s > 0 ? 0 : kPi)), .072f, .048f, c, print_ink);
        for (float x : {-.24f, .20f})
            for (float s : {-1.f, 1.f}) {
                f.box({x, s * .098f, .014f}, {.06f, .06f, .010f}, galvanized, .002f);
                f.rod({x, s * .103f, .018f}, {x, s * .103f, .030f}, .010f, stainless, 6);
            }
        // Wheel guide hoop on the approach.
        for (float s : {-1.f, 1.f}) f.tube({{.24f, s * .062f, .045f}, {.36f, s * .068f, .042f}, {.44f, s * .080f, .024f}}, .009f, galvanized, 10);
    }
    MaterialId signal_red = finish(dark, "status_red", {.42f, .02f, .012f}, .45f, .2f, 0, .5f);
    MaterialId signal_green = finish(dark, "status_green", {.05f, .36f, .09f}, .4f, .2f, 0, .5f);

    void station() {
        wheel_id = repeat(road_wheel());
        bike_id = repeat(bicycle());
        auto f = group("Docks", dock);
        auto p = group("Base plates", plate);
        // Occupancy comes from shuffling the bays once.
        std::vector<int> order(docks);
        for (int i = 0; i < docks; i++) order[i] = i;
        Rng deal(seed.child("occupancy"));
        for (int i = docks - 1; i > 0; i--) std::swap(order[i], order[deal.range_int(0, i)]);
        std::vector<bool> filled(docks);
        for (int i = 0; i < bikes; i++) filled[order[i]] = true;

        Vec3 toward{std::sin(swing), std::cos(swing), 0}; // From dock to saddle.
        Vec3 left{-toward.y, toward.x, 0};
        float y = -deep + curbW + .47f;
        for (int i = 0; i < docks; i++) {
            Vec3 o{first + i * pitch, y, walkZ};
            dock_point(f.local(Mat4::from_basis(toward, left, Z, o)), i + 1, filled[i]);
            if (!filled[i]) continue;
            Rng r(seed.child("bike", i));
            float lean = r.range(-.022f, .022f), slip = r.range(-.012f, .012f), yaw = r.range(-.012f, .012f), tone = r.range(.90f, 1.08f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.weathering = .25f * r.uniform() * wear;
            // Bicycle forward runs into the dock.
            Vec3 axle = o + toward * (wheelbase + .165f + slip) + Z * .012f;
            out.instances[bike_id].add(Mat4::from_basis(-toward, -left, Z, axle) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean), st);
        }
        // Interlocking plates carry pairs of docks, with a cable tray at the rear.
        int modules = (docks + 1) / 2;
        for (int i = 0; i < modules; i++) {
            Rng r(seed.child("plate", i));
            float x = first + (2 * i + .5f) * pitch, w = 2 * pitch - .012f, tint = r.range(-.35f, .35f);
            p.box({x + .10f, y + .12f, walkZ + .006f}, {w, .92f, .014f}, galvanized, .004f, tint);
            p.box({x + .10f, y - .365f, walkZ + .028f}, {w, .10f, .052f}, charcoal, .008f);
            for (float s : {-1.f, 1.f})
                for (float t : {-1.f, 1.f}) p.rod({x + .10f + s * (w / 2 - .07f), y + .12f + t * .40f, walkZ + .012f}, {x + .10f + s * (w / 2 - .07f), y + .12f + t * .40f, walkZ + .024f}, .014f, stainless, 6);
            // Raised anti-slip lozenges.
            for (int a = 0; a < 36; a++)
                for (int b = 0; b < 20; b++) {
                    float px = x + .10f + ((a + .5f) / 36 - .5f) * (w - .05f), py = y + .12f + ((b + .5f) / 20 - .5f) * .86f;
                    out.instances[lozenge].add(at(px, py, walkZ + .0128f) * Mat4::rotation_z((a + b) & 1 ? .785f : -.785f));
                }
        }
    }
    size_t lozenge = 0;

    Canvas city_map() const {
        Canvas c(512, 640, {.66f, .67f, .63f});
        // Street blocks, a park and the river.
        for (int j = 0; j < 11; j++)
            for (int i = 0; i < 9; i++) {
                float n = hash_float(uint32_t(i * 37 + j * 101));
                Vec3 tone = n < .12f ? Vec3{.36f, .50f, .28f} : Vec3{.52f, .525f, .49f} * (.92f + .16f * n);
                c.rect({14.f + 56 * i, 96.f + 48 * j}, {62.f + 56 * i, 137.f + 48 * j}, tone, 2);
            }
        c.rect({182, 240}, {342, 377}, {.24f, .42f, .19f}, 6);
        for (int i = 0; i < 40; i++) {
            float t = i / 40.f, u = (i + 1) / 40.f;
            auto river = [](float s) { return Vec2{512 * s, 545 - 90 * s + 28 * std::sin(6 * s)}; };
            c.line(river(t), river(u), 17, {.17f, .34f, .46f});
        }
        c.line({14, 610}, {500, 120}, 5, {.70f, .56f, .22f});
        const std::array<Vec2, 11> stop{Vec2{96, 180}, {204, 168}, {330, 206}, {432, 178}, {122, 296}, {394, 324}, {146, 420}, {268, 402}, {452, 420}, {84, 520}, {362, 500}};
        for (Vec2 p : stop) {
            c.disc(p, 13, livery);
            c.disc(p, 7, {.75f, .75f, .72f});
        }
        c.disc({268, 402}, 20, {.60f, .10f, .03f});
        c.disc({268, 402}, 9, {.75f, .75f, .72f});
        c.rect({0, 0}, {512, 84}, livery);
        c.text({24, 24}, 38, "BIKE SHARE", {.72f, .73f, .70f}, .11f);
        c.rect({12, 566}, {196, 628}, {.70f, .71f, .67f}, 6);
        for (int i = 0; i < 3; i++) {
            c.disc({30, 580.f + 17 * i}, 5, i == 0 ? Vec3{.60f, .10f, .03f} : i == 1 ? livery : Vec3{.70f, .56f, .22f});
            c.line({46, 580.f + 17 * i}, {120.f + 24 * (i & 1), 580.f + 17 * i}, 2.4f, {.12f, .13f, .13f});
        }
        return c;
    }

    void payment() {
        auto f = group("Kiosk totem", kiosk, at(-half + 1.36f, -.43f, walkZ) * Mat4::rotation_z(.04f));
        f.box({0, 0, .008f}, {.72f, .46f, .016f}, galvanized, .004f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) f.rod({s * .31f, t * .19f, .012f}, {s * .31f, t * .19f, .030f}, .013f, stainless, 6);
        f.box({0, 0, .06f}, {.46f, .25f, .10f}, polymer, .006f);
        f.box({0, 0, 1.03f}, {.50f, .28f, 1.86f}, charcoal, .028f);
        for (float s : {-1.f, 1.f}) f.box({s * .254f, 0, 1.03f}, {.012f, .20f, 1.78f}, alloy, .004f);
        // Header lightbox with the service pictogram.
        Canvas c(256, 192, livery);
        Vec3 ink{.72f, .73f, .70f};
        for (float x : {72.f, 184.f}) {
            c.disc({x, 112}, 34, ink);
            c.disc({x, 112}, 27, livery);
        }
        c.line({72, 112}, {110, 62}, 4, ink);
        c.line({110, 62}, {128, 112}, 4, ink);
        c.line({128, 112}, {72, 112}, 4, ink);
        c.line({110, 66}, {166, 58}, 4, ink);
        c.line({128, 112}, {166, 58}, 4, ink);
        c.line({160, 38}, {184, 112}, 4, ink);
        c.line({160, 38}, {180, 38}, 4, ink);
        c.line({100, 50}, {120, 50}, 5, ink);
        c.centered(156, 22, "BIKE SHARE", ink, .12f);
        print(f.offset(0, .1412f, 1.76f), .43f, .3225f, c.reduced(2), print_ink);
        // Raked display, reader, pin pad and receipt slot.
        auto d = f.local(at(0, .145f, 1.40f) * Mat4::rotation_x(.10f));
        d.box({}, {.38f, .030f, .28f}, polymer, .010f);
        d.box({0, .016f, 0}, {.325f, .003f, .225f}, screen, .001f);
        auto k = f.local(at(-.085f, .146f, 1.12f) * Mat4::rotation_x(.22f));
        k.box({}, {.17f, .034f, .19f}, alloy, .006f);
        for (int row = 0; row < 4; row++)
            for (int col = 0; col < 3; col++) k.box({(col - 1) * .042f, .019f, .058f - .039f * row}, {.031f, .008f, .027f}, stainless, .003f);
        auto r = f.offset(.115f, .146f, 1.12f);
        r.box({}, {.135f, .036f, .19f}, polymer, .008f);
        r.box({0, .019f, .035f}, {.085f, .004f, .055f}, accent, .002f);
        r.box({0, .020f, -.045f}, {.082f, .005f, .008f}, dark);
        f.box({0, .142f, .90f}, {.20f, .010f, .045f}, stainless, .003f);
        f.box({0, .148f, .90f}, {.15f, .004f, .013f}, dark);
        f.box({0, .1405f, .50f}, {.42f, .004f, .58f}, enamel, .002f);
        f.box({0, .1435f, .74f}, {.32f, .003f, .020f}, white, .001f);
        f.rod({.18f, .141f, .29f}, {.18f, .148f, .29f}, .012f, stainless, 16);
        // Mast and photovoltaic head stand behind the cabinet.
        auto s = group("Solar mast", solar, at(-half + 1.36f, -.70f, walkZ));
        s.rod({}, {0, 0, 3.05f}, .044f, charcoal, 24);
        s.rod({}, {0, 0, .016f}, .115f, galvanized, 28);
        s.rod({0, 0, 3.05f}, {0, 0, 3.065f}, .047f, polymer, 24);
        for (float z : {.62f, 1.72f}) s.box({0, .075f, z}, {.10f, .12f, .05f}, charcoal, .005f);
        auto head = s.local(at(0, 0, 3.05f) * Mat4::rotation_z(-.35f) * Mat4::rotation_x(-.62f));
        head.box({0, 0, .055f}, {.13f, .40f, .035f}, galvanized, .005f);
        for (float x : {-.28f, .28f}) head.box({x, 0, .085f}, {.035f, .62f, .03f}, alloy, .003f);
        head.box({0, 0, .085f}, {.60f, .035f, .03f}, alloy, .003f);
        head.box({0, 0, .118f}, {1.02f, .70f, .036f}, alloy, .004f);
        Canvas cells(300, 200, {.009f, .014f, .030f});
        for (int i = 0; i <= 6; i++) cells.line({i * 50.f, 0}, {i * 50.f, 200}, 1.2f, {.085f, .09f, .10f});
        for (int i = 0; i <= 4; i++) cells.line({0, i * 50.f}, {300, i * 50.f}, 1.2f, {.085f, .09f, .10f});
        for (int i = 0; i < 40; i++) cells.line({0, i * 5.f + 2}, {300, i * 5.f + 2}, .35f, {.045f, .05f, .065f});
        print(head.offset(0, 0, .1368f).local(Mat4::rotation_x(kHalfPi)), .97f, .65f, cells, cellGlass);
        s.tube({{.045f, 0, 2.92f}, {.10f, .02f, 2.98f}, {.10f, .03f, 3.08f}, {.05f, .02f, 3.13f}}, .007f, polymer, 8);
        s.rod({0, 0, 3.065f}, {0, 0, 3.10f}, .03f, polymer, 16);

        auto m = group("Map panel", map, at(-half + .60f, -.40f, walkZ) * Mat4::rotation_z(-.16f));
        for (float x : {-.44f, .44f}) {
            m.box({x, 0, .98f}, {.052f, .062f, 1.94f}, charcoal, .008f);
            m.box({x, 0, .008f}, {.16f, .20f, .016f}, galvanized, .003f);
            for (float t : {-1.f, 1.f}) m.rod({x, t * .07f, .012f}, {x, t * .07f, .028f}, .010f, stainless, 6);
        }
        m.box({0, 0, 1.26f}, {.84f, .046f, 1.12f}, alloy, .006f);
        m.box({0, 0, 1.86f}, {.93f, .075f, .055f}, charcoal, .010f);
        print(m.offset(0, .0242f, 1.26f), .79f, .99f, city_map().reduced(2), print_ink);
        m.offset(0, .031f, .755f).pane(.81f, 1.02f, glass);
        m.box({0, -.0245f, 1.26f}, {.80f, .004f, 1.06f}, enamel, .001f);
    }

    void island() {
        auto f = group("Island", pad);
        float ex = half - curbW, ey = deep - curbW;
        f.box({0, 0, -.12f}, {2 * ex - .02f, 2 * ey - .02f, 2 * walkZ + .19f}, joint);
        int nx = int(std::lround(2 * ex / 1.24f));
        float dx = 2 * ex / nx, dy = ey;
        for (int j = 0; j < 2; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("slab", j * nx + i));
                float tint = r.range(-.4f, .4f), settle = r.range(-.003f, .002f), x0 = -ex + i * dx, y0 = -ey + j * dy;
                f.box({x0 + dx / 2, y0 + dy / 2, walkZ - .06f + settle}, {dx - .011f, dy - .011f, .12f}, slab, .007f, tint);
                append_mesh(f.m, grid(26, 20, slab, pad, [&](float u, float v, SurfaceAttrs& a) {
                    Vec3 p{x0 + .016f + u * (dx - .032f), y0 + .016f + v * (dy - .032f), walkZ + settle + .0007f};
                    float grime = fbm(phase + p * 1.8f, 4), rubber = std::exp(-sq((p.y - .55f) / .16f)) * smoothstep(-.1f, .4f, gradient_noise(phase + p * Vec3{9, 1.6f, 1}));
                    if (p.x < first - .2f) rubber = 0;
                    a.color_jitter = clampf(tint + .75f * grime - .55f * rubber * wear, -1, 1);
                    a.wear = saturate(wear * (.45f * grime + .3f * rubber));
                    a.moisture = saturate(.4f * grime * env.moisture);
                    return p;
                }), f.xf);
            }
        auto c = f.as(curb);
        auto run = [&](Vec3 a, Vec3 b, Vec3 outward, Seed key) {
            float len = length(b - a);
            int n = std::max(1, int(std::lround(len / 1.2f)));
            Vec3 u = (b - a) / len;
            for (int i = 0; i < n; i++) {
                Rng r(key.child(i));
                float tint = r.range(-.5f, .5f), lift = r.range(-.003f, .003f);
                c.box(a + u * (len * (i + .5f) / n) + outward * (curbW / 2) + Z * (walkZ - .2f + lift), abs_v(u) * (len / n - .008f) + abs_v(outward) * curbW + Z * .404f, granite, .012f, tint);
            }
        };
        run({-half, ey, 0}, {half, ey, 0}, Y, seed.child("curb", 0));
        run({-half, -ey, 0}, {half, -ey, 0}, -Y, seed.child("curb", 1));
        run({-ex, -ey, 0}, {-ex, ey, 0}, -X, seed.child("curb", 2));
        run({ex, -ey, 0}, {ex, ey, 0}, X, seed.child("curb", 3));

        auto a = f.as(lane);
        float y1 = deep + .78f, ox = half + .45f;
        a.box({0, .5f * (deep + y1), -.045f}, {2 * ox, y1 - deep, .098f}, asphalt, .003f);
        append_mesh(a.m, grid(int(ox * 34), 22, asphalt, lane, [&](float u, float v, SurfaceAttrs& t) {
            Vec3 p{lerpf(-ox, ox, u), lerpf(deep, y1, v), .0052f};
            float gutter = std::exp(-v * 7);
            t.color_jitter = clampf(.8f * fbm(phase + p * 1.6f, 4) - .55f * gutter, -1, 1);
            t.moisture = .3f * gutter * env.moisture;
            return p;
        }), a.xf);
        auto s = f.as(paint);
        int n = int(2 * ox / .062f);
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("line", i));
            bool lost = r.chance(.10f * wear);
            float w = r.range(.092f, .102f), tint = r.range(-.8f, .15f);
            if (!lost) s.box({-ox + (i + .5f) * 2 * ox / n, y1 - .12f, .0062f}, {2 * ox / n, w, .0022f}, marking, 0, tint);
        }
        // Reflective posts guard the approach line.
        auto b = f.as(bollard);
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("post", i));
            float x = lerpf(-half + .25f, half - .25f, i / 3.f), tilt = r.range(-.035f, .035f), dip = r.range(-.03f, .03f);
            auto q = b.local(at(x, y1 - .38f, .005f) * Mat4::rotation_x(tilt) * Mat4::rotation_y(dip));
            q.rod({}, {0, 0, .032f}, .105f, polymer, 28);
            q.rod({0, 0, .030f}, {0, 0, .055f}, .055f, polymer, 24);
            q.rod({0, 0, .05f}, {0, 0, .78f}, .038f, white, 24);
            q.rod({0, 0, .78f}, {0, 0, .795f}, .030f, white, 24);
            for (float z : {.56f, .67f}) q.ring({0, 0, z}, .0392f, .002f, .055f, alloy, 24);
        }
    }

    void debris() {
        std::array<size_t, 3> leaves;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .5f);
            Prototype p;
            p.name = "Fallen leaf";
            auto m = grid(6, 8, leaf, litter, [&](float u, float v, SurfaceAttrs&) {
                float s = 2 * u - 1, w = .024f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .7f))), .85f);
                return Vec3{s * w, .066f * (v - .5f), .003f + .013f * curl * (s * s + sq(2 * v - 1))};
            });
            m.double_sided = true;
            p.meshes.push_back(std::move(m));
            leaves[i] = repeat(std::move(p));
        }
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        for (int i = 0; i < int(70 + 460 * autumn); i++) {
            Rng r(seed.child("leaf", i));
            bool gutter = r.chance(.5f);
            float x = r.range(-half + .2f, half - .2f), y = gutter ? deep + .02f + std::abs(r.normal(0, .10f)) : r.range(-deep + .2f, deep - .2f);
            float yaw = r.uniform() * kTwoPi, k = r.range(.6f, 1.2f), tone = r.range(.5f, 1.3f), hue = r.range(.8f, 1.5f);
            InstanceState st;
            st.tint_scale = {tone, tone * hue, tone};
            out.instances[leaves[i % 3]].add(at(x, y, gutter ? .008f : walkZ + .014f) * Mat4::rotation_z(yaw) * Mat4::scale(k), st);
        }
        Prototype g;
        g.name = "Grit";
        g.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit"), Vec3(1), {.subdivisions = 1, .material = granite, .part = litter}));
        size_t grit = repeat(std::move(g));
        for (int i = 0; i < 1300; i++) {
            Rng r(seed.child("grain", i));
            float x = r.range(-half, half), y = deep + std::abs(r.normal(0, .10f)), k = .0018f + .006f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.4f, 1.1f));
            if (y < deep + .7f) out.instances[grit].add(at(x, y, .0055f) * Mat4::rotation_z(yaw) * Mat4::scale({k, k * .8f, k * .55f}), st);
        }
    }

    void build() {
        out.meshes.reserve(96); // Frames hold references into this list.
        Prototype stud;
        stud.name = "Tread lozenge";
        stud.meshes.push_back(geom_ops::make_beveled_box({.012f, .0032f, .0012f}, .0009f, galvanized, plate));
        lozenge = repeat(std::move(stud));
        island();
        station();
        payment();
        debris();
        prints.name = "Printed graphics";
        out.meshes.push_back(std::move(prints));
        CutoutVolume level;
        level.center = {0, .3f, 0};
        level.half_extents = {half + 1.0f, 4.8f, 1};
        level.blend_width = 1.8f;
        level.surface_material = asphalt;
        out.cutouts.push_back(level);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 38;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = asphalt;
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 7;
        hint.preferred_target_z = .85f;
        out.estimated_mass_kg = 2350. * 4 * half * deep * .27 + docks * 62. + bikes * 21. + 260;
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            // The slab drains to the street, so damp starts at the curb foot.
            if (m.name == "Island")
                for (size_t i = 0; i < m.attrs.size(); i++) m.attrs[i].height_above_ground = .12f + .8f * smoothstep(.02f, walkZ, m.positions[i].z);
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "bike_share_dock_station";
    out.category = "structure.urban";
    Station{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("bike_share_dock_station", "structure.urban",
                    "Curbside bike-share strip with solar payment kiosk, map panel, eight locking docks and step-through bicycles",
                    generate)
