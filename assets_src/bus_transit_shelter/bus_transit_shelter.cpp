#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto cast = mat_id(B::CastConcrete);
constexpr auto granite = mat_id(B::SierraGranite), asphalt = mat_id(B::AsphaltWeathered);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

// Platform plan. The curb line and carriageway are on +Y.
constexpr float walkZ = .15f, padBack = -1.80f, curbY = 1.56f, laneY = 3.05f;
constexpr float roofBack = -1.24f, roofFront = .76f, postY = -1.0f;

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

// Assembly frame: X to the viewer's left, Y toward the street, Z up.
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
    case '7': return "064610";
    case '8': return "13040516364544331302011030414233 1333";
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

struct Shelter {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float half = .5f * clampf(params.get_float("length", 4.8f), 3.2f, 9.f);
    float padX = half + 1.35f; // Room for the route post and bin beyond the end screens.
    int bays = std::max(2, int(std::lround(2 * half / 1.6f)));
    float wear = saturate(.4f * env.age + .6f * env.weathering);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 23;

    PartId pad = out.register_part("Platform slabs", "ground.sidewalk");
    PartId curb = out.register_part("Granite curb", "ground.curb");
    PartId tactile = out.register_part("Tactile warning strip", "ground.tactile_paving");
    PartId lane = out.register_part("Bus bay", "ground.asphalt");
    PartId paint = out.register_part("Bay markings", "ground.road_marking");
    PartId frame = out.register_part("Posts and cantilever ribs", "structure.frame");
    PartId roof = out.register_part("Canopy", "structure.roof");
    PartId solar = out.register_part("Roof solar modules", "structure.solar");
    PartId glazing = out.register_part("Windscreens", "structure.glass");
    PartId advert = out.register_part("Illuminated poster case", "structure.signage");
    PartId bench = out.register_part("Perforated bench", "furniture.bench");
    PartId bin = out.register_part("Litter bin", "furniture.bin");
    PartId sign = out.register_part("Route flag and timetable", "structure.sign");
    PartId litter = out.register_part("Leaves and grit", "ground.litter");

    MaterialId finish(MaterialId from, const char* name, Vec3 rgb, float nir, float rough, float metallic,
                      float coat = 0, D detail = D::None) {
        auto m = out.custom_materials.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metallic;
        m.coat_weight = coat;
        m.anisotropy = 0;
        if (detail != D::None) m.micro_detail = detail;
        // Grime films settle toward the finish: dark coatings chalk only slightly.
        m.weathering_tint = lerp(rgb * .55f, {.10f, .088f, .068f}, .35f);
        return out.custom_materials.register_material(m);
    }
    MaterialId anodized = finish(zinc, "dark_anodized_aluminum",
                                 {params.get_float("frame_r", .024f), params.get_float("frame_g", .025f),
                                  params.get_float("frame_b", .028f)},
                                 .045f, .38f, .12f, .10f);
    MaterialId satin = finish(zinc, "satin_aluminum", {.49f, .495f, .49f}, .52f, .31f, .9f);
    MaterialId stainless = finish(zinc, "brushed_stainless", {.50f, .49f, .465f}, .54f, .28f, .95f);
    MaterialId soffit = finish(mat_id(B::StandingSeamSteel), "soffit_composite", {.44f, .445f, .435f}, .5f, .5f, 0, .1f);
    MaterialId cover = finish(mat_id(B::StandingSeamSteel), "roof_folded_sheet", {.10f, .104f, .108f}, .15f, .43f, .12f, .12f);
    MaterialId white = finish(dark, "polyester_white", {.62f, .625f, .60f}, .66f, .38f, 0, .2f);
    MaterialId rubber = finish(dark, "epdm_gasket", {.022f, .022f, .021f}, .035f, .82f, 0);
    MaterialId safety = finish(mat_id(B::LimeMortar), "tactile_yellow", {.46f, .262f, .026f}, .50f, .78f, 0);
    MaterialId marking = finish(asphalt, "bay_marking_yellow", {.50f, .325f, .055f}, .55f, .8f, 0);
    MaterialId panel = finish(cast, "broomed_sidewalk", {.275f, .260f, .226f}, .30f, .87f, 0, 0, D::LimeMortar);
    MaterialId iron = finish(rust, "cast_iron_grate", {.075f, .058f, .046f}, .09f, .72f, .2f);
    MaterialId grout = finish(mat_id(B::LimeMortar), "joint_filler", {.066f, .06f, .05f}, .10f, .92f, 0);
    MaterialId gum = finish(dark, "trodden_gum", {.045f, .044f, .042f}, .07f, .8f, 0);
    MaterialId leaf = foliage();

    MaterialId foliage() {
        auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        m.name = "fallen_plane_leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.20f, .105f, .035f}, .40f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.09f, .04f, .01f}, .3f);
        return out.custom_materials.register_material(m);
    }
    Mesh prints{};
    MaterialId vinyl = finish(dark, "printed_vinyl", {.4f, .4f, .38f}, .45f, .34f, 0, .15f);
    MaterialId cellGlass = finish(dark, "solar_panel", {.012f, .023f, .046f}, .027f, .16f, 0);
    void print(const Frame& f, float w, float h, const Canvas& art, MaterialId id) {
        art.press(prints, f.xf, w, h, id, f.part);
    }
    void print(const Frame& f, float w, float h, const Canvas& art) { print(f, w, h, art, vinyl); }

    // Ridge lines step toward the viewer, darkening with distance from the sun.
    Canvas travel_poster() const {
        Canvas c(512, 768, {});
        for (int y = 0; y < c.h; y++)
            for (int x = 0; x < c.w; x++) {
                float u = float(x) / c.w, v = float(y) / c.h;
                Vec3 sky = lerp({.075f, .24f, .36f}, {.82f, .47f, .20f}, smoothstep(.05f, .58f, v));
                sky = lerp(sky, {.93f, .80f, .48f}, 1 - smoothstep(.115f, .118f, std::hypot(u - .66f, (v - .37f) * 1.5f)));
                constexpr std::array<Vec3, 5> ridge{Vec3{.46f, .235f, .165f}, {.25f, .15f, .15f}, {.11f, .115f, .13f},
                                                    {.045f, .092f, .082f}, {.018f, .046f, .037f}};
                for (int k = 0; k < 5; k++) {
                    float line = .47f + .085f * k - (.17f - .02f * k) * fbm({u * (2.1f + .8f * k), k * 7.3f, 1.4f}, 4);
                    if (v > line) sky = ridge[k];
                }
                c.px[size_t(y) * c.w + x] = Vec4(sky, 1);
            }
        c.centered(48, 58, "TAKE THE", {.90f, .86f, .72f}, .10f);
        c.centered(128, 58, "HILL LINE", {.90f, .86f, .72f}, .10f);
        c.rect({0, 690}, {512, 768}, {.80f, .77f, .67f});
        c.text({34, 716}, 26, "ROUTE 12 TO THE RIDGE", {.025f, .06f, .055f}, .1f);
        return c;
    }
    Canvas network_map() const {
        Canvas c(512, 768, {.72f, .73f, .70f});
        c.rect({0, 0}, {512, 92}, {.018f, .085f, .15f});
        c.text({28, 30}, 34, "NETWORK MAP", {.8f, .82f, .8f});
        c.rect({26, 330}, {486, 372}, {.42f, .56f, .62f}, 20);
        for (int i = 0; i < 9; i++) c.line({30.f + i * 56, 112}, {30.f + i * 56, 560}, .8f, {.55f, .56f, .54f});
        for (int i = 0; i < 8; i++) c.line({24, 122.f + i * 60}, {488, 122.f + i * 60}, .8f, {.55f, .56f, .54f});
        constexpr std::array<Vec3, 4> ink{Vec3{.60f, .06f, .035f}, {.02f, .19f, .42f}, {.05f, .30f, .10f}, {.72f, .34f, .02f}};
        const std::array<std::vector<Vec2>, 4> route{
            std::vector<Vec2>{{40, 170}, {150, 170}, {260, 280}, {260, 450}, {340, 530}, {470, 530}},
            {{60, 520}, {170, 410}, {330, 410}, {460, 280}, {460, 140}},
            {{110, 130}, {110, 330}, {220, 440}, {220, 550}},
            {{480, 220}, {360, 220}, {300, 280}, {90, 280}, {50, 320}}};
        for (int k = 0; k < 4; k++)
            for (size_t i = 0; i + 1 < route[k].size(); i++) {
                Vec2 a = route[k][i], b = route[k][i + 1];
                c.line(a, b, 6, ink[k]);
                int stops = std::max(1, int(length(b - a) / 46));
                for (int s = 0; s < stops; s++) {
                    Vec2 p = a + (b - a) * (float(s) / stops);
                    c.disc(p, 7.5f, ink[k]);
                    c.disc(p, 4, {.8f, .8f, .78f});
                }
            }
        for (int k = 0; k < 4; k++) {
            float y = 592.f + 40 * k;
            c.rect({30, y}, {84, y + 28}, ink[k], 5);
            for (int j = 0; j < 11; j++) {
                float x = 104.f + 34 * j;
                float end = x + 14 + 14 * hash_float(uint32_t(k * 31 + j));
                c.line({x, y + 9}, {end, y + 9}, 2, {.09f, .1f, .1f});
                c.line({x, y + 20}, {end - 5, y + 20}, 1.6f, {.25f, .26f, .26f});
            }
        }
        return c;
    }
    Canvas route_flag() const {
        Vec3 navy{.013f, .075f, .15f}, paper{.76f, .77f, .74f};
        Canvas c(384, 512, navy);
        c.rect({14, 14}, {370, 498}, paper, 26);
        c.rect({20, 20}, {364, 492}, navy, 21);
        // Front view of a bus.
        c.rect({122, 52}, {262, 202}, paper, 20);
        c.rect({136, 82}, {248, 146}, navy, 7);
        c.rect({158, 61}, {226, 73}, navy, 4);
        for (float x : {146.f, 238.f}) c.disc({x, 172}, 9, navy);
        c.rect({134, 196}, {158, 220}, paper, 5);
        c.rect({226, 196}, {250, 220}, paper, 5);
        c.centered(248, 50, "BUS STOP", paper);
        const std::array<std::pair<const char*, Vec3>, 3> tag{
            std::pair{"12", Vec3{.56f, .055f, .03f}}, {"28", {.045f, .28f, .10f}}, {"45", {.68f, .32f, .02f}}};
        for (int i = 0; i < 3; i++) {
            float x = 40.f + 104 * i;
            c.rect({x, 332}, {x + 96, 404}, tag[i].second, 10);
            c.text({x + 24, 348}, 40, tag[i].first, paper, .13f);
        }
        c.centered(434, 30, "CIVIC PLAZA", paper);
        return c;
    }
    Canvas cells() const {
        Canvas c(300, 270, {.009f, .014f, .030f});
        for (int i = 0; i <= 6; i++) c.line({i * 50.f, 0}, {i * 50.f, 270}, 1.3f, {.085f, .09f, .10f});
        for (int i = 0; i <= 6; i++) c.line({0, i * 45.f}, {300, i * 45.f}, 1.3f, {.085f, .09f, .10f});
        for (int i = 0; i < 54; i++) c.line({0, i * 5.f + 2}, {300, i * 5.f + 2}, .35f, {.05f, .055f, .07f});
        return c;
    }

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

    static float crown(float y) {
        float t = (y - roofBack) / (roofFront - roofBack);
        return walkZ + 2.27f + .31f * t - .15f * t * t;
    }

    void platform() {
        auto f = group("Platform and bus bay", pad);
        f.box({0, .5f * (padBack + curbY), -.12f}, {2 * padX - .02f, curbY - padBack - .02f, 2 * walkZ + .19f}, grout);
        int nx = int(std::lround(2 * padX / 1.25f)), ny = 3;
        float strip = .61f, depth = curbY - padBack;
        float dx = 2 * padX / nx, dy = depth / ny;
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("slab", j * nx + i));
                float tint = r.range(-.42f, .42f), settle = r.range(-.003f, .002f);
                float x0 = -padX + i * dx, y0 = padBack + j * dy;
                f.box({x0 + dx / 2, y0 + dy / 2, walkZ - .06f + settle}, {dx - .011f, dy - .011f, .12f}, panel, .007f, tint);
                // Traffic films and drip lines are continuous across the slabs.
                auto skin = grid(24, 22, panel, pad, [&](float u, float v, SurfaceAttrs& a) {
                    Vec3 p{x0 + .016f + u * (dx - .032f), y0 + .016f + v * (dy - .032f), walkZ + settle + .0008f};
                    float drip = std::exp(-sq((p.y - roofFront - .02f) / .05f)) + std::exp(-sq((p.y - roofBack) / .07f));
                    if (std::abs(p.x) > half) drip = 0;
                    float walked = std::exp(-sq((p.y - .1f) / .55f));
                    float grime = fbm(phase + p * 1.9f, 4);
                    a.color_jitter = clampf(tint + .7f * grime - .32f * drip * wear - .16f * walked * wear, -1, 1);
                    a.moisture = saturate((.35f * drip + .22f * grime) * env.moisture * 1.6f);
                    a.wear = saturate(wear * (.35f * drip + .5f * grime));
                    return p;
                });
                append_mesh(f.m, skin, f.xf);
            }
        // Tactile strip along the boarding edge.
        auto t = f.as(tactile);
        int plates = int(std::lround(2 * half / .61f));
        Prototype dome;
        dome.name = "Truncated dome";
        dome.meshes.push_back(geom_ops::make_cylinder(.0117f, .0062f, .0052f, 10, 1, safety, tactile));
        size_t domes = repeat(std::move(dome));
        for (int i = 0; i < plates; i++) {
            Rng r(seed.child("tactile", i));
            float x = (i + .5f - .5f * plates) * .61f, y = curbY - .5f * strip - .02f, tint = r.range(-.3f, .3f);
            t.box({x, y, walkZ - .004f}, {.604f, .604f, .021f}, safety, .003f, tint);
            for (int a = 0; a < 10; a++)
                for (int b = 0; b < 10; b++) {
                    InstanceState st;
                    st.tint_scale = Vec3(1 + .1f * tint - .12f * wear * r.uniform());
                    out.instances[domes].add(at(x + (a - 4.5f) * .06f, y + (b - 4.5f) * .06f, walkZ + .0062f), st);
                }
            for (float sx : {-1.f, 1.f})
                for (float sy : {-1.f, 1.f}) t.rod({x + sx * .275f, y + sy * .275f, walkZ + .006f}, {x + sx * .275f, y + sy * .275f, walkZ + .009f}, .008f, stainless, 8);
        }
        // Granite curb units on all four sides.
        auto c = f.as(curb);
        auto run = [&](Vec3 a, Vec3 b, Vec3 outward, Seed key) {
            float len = length(b - a);
            int n = std::max(1, int(std::lround(len / 1.18f)));
            Vec3 u = (b - a) / len;
            for (int i = 0; i < n; i++) {
                Rng r(key.child(i));
                float tint = r.range(-.55f, .5f), lift = r.range(-.003f, .003f);
                Vec3 p = a + u * (len * (i + .5f) / n) + outward * .075f + Z * (walkZ - .20f + lift);
                Vec3 size = abs_v(u) * (len / n - .008f) + abs_v(outward) * .15f + Z * .41f;
                c.box(p, size, granite, .012f, tint);
            }
        };
        run({-padX, curbY, 0}, {padX, curbY, 0}, Y, seed.child("curb", 0));
        run({-padX, padBack, 0}, {padX, padBack, 0}, -Y, seed.child("curb", 1));
        run({-padX, padBack - .15f, 0}, {-padX, curbY + .15f, 0}, -X, seed.child("curb", 2));
        run({padX, padBack - .15f, 0}, {padX, curbY + .15f, 0}, X, seed.child("curb", 3));
        bay(f.as(lane));
    }
    static float sq(float x) { return x * x; }

    void bay(Frame f) {
        float y0 = curbY + .15f, ex = padX + .15f;
        f.box({0, .5f * (y0 + laneY), -.045f}, {2 * ex, laneY - y0, .1f}, asphalt, .004f);
        auto top = grid(150, 34, asphalt, lane, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p{lerpf(-ex, ex, u), lerpf(y0, laneY, v), .0062f};
            float gutter = std::exp(-v * 9);
            float track = std::exp(-sq((p.y - y0 - .62f) / .16f));
            float drops = smoothstep(.2f, .55f, gradient_noise(phase + p * Vec3{1.2f, 3.1f, 1})) * std::exp(-sq((v - .85f) / .22f));
            float n = fbm(phase + p * 1.7f, 4);
            a.color_jitter = clampf(.8f * n - .55f * gutter - .5f * track * wear - .8f * drops * wear, -1, 1);
            a.moisture = saturate(.35f * gutter * env.moisture + .5f * drops * wear);
            return p;
        });
        append_mesh(f.m, top, f.xf);
        // Worn boarding-zone line in short thermoplastic runs.
        auto p = f.as(paint);
        Rng r(seed.child("marking"));
        for (int i = 0; i < 120; i++) {
            float x = -ex + .1f + (2 * ex - .2f) * (i + .5f) / 120, w = (2 * ex - .2f) / 120;
            bool lost = r.chance(.10f * wear);
            float width = r.range(.092f, .102f), tint = r.range(-.7f, .2f);
            if (!lost) p.box({x, y0 + .28f, .0072f}, {w, width, .003f}, marking, 0, tint);
        }
        // Bituminous sealant poured over wandering cracks.
        for (int k = 0; k < int(1 + 5 * wear); k++) {
            Rng q(seed.child("sealant", k));
            Vec2 a{q.range(-ex, ex * .7f), q.range(y0 + .5f, laneY - .1f)};
            float heading = q.range(-.5f, .5f);
            std::vector<Vec2> path{a};
            for (int j = 0; j < 26; j++) {
                heading += q.range(-.45f, .45f);
                Vec2 b = path.back() + Vec2{std::cos(heading), std::sin(heading)} * .085f;
                if (std::abs(b.x) > ex - .05f || b.y > laneY - .05f || b.y < y0 + .4f) break;
                path.push_back(b);
            }
            if (path.size() < 6) continue;
            append_mesh(f.m, grid(int(path.size()) - 1, 1, gum, lane, [&](float u, float v, SurfaceAttrs&) {
                size_t i = std::lround(u * (path.size() - 1));
                Vec2 t = path[std::min(i + 1, path.size() - 1)] - path[i ? i - 1 : 0];
                float w = .013f + .007f * gradient_noise(Vec3{path[i].x * 9, path[i].y * 9, 2});
                Vec2 n = Vec2{-t.y, t.x} * ((v - .5f) * 2 * w / length(t));
                return Vec3{path[i].x + n.x, path[i].y + n.y, .0078f};
            }), f.xf);
        }
        // Curb inlet with a cast grate.
        auto g = f.as(curb).offset(-1.55f, y0 + .21f, 0);
        g.box({0, 0, .004f}, {.62f, .38f, .012f}, dark);
        for (float s : {-1.f, 1.f}) {
            g.box({s * .305f, 0, .008f}, {.035f, .40f, .02f}, iron, .003f);
            g.box({0, s * .19f, .008f}, {.62f, .032f, .02f}, iron, .003f);
        }
        for (int i = -7; i <= 7; i++) g.box({i * .038f, 0, .007f}, {.017f, .36f, .018f}, iron, .003f, .02f * i);
    }

    void bolt(Frame f, float r = .011f) const {
        f.rod({}, {0, 0, .004f}, r * 1.7f, stainless, 14);
        f.rod({0, 0, .003f}, {0, 0, .004f + r}, r, stainless, 6);
    }

    void structure() {
        auto f = group("Posts, ribs and rails", frame);
        float pitch = (2 * half - .4f) / bays;
        for (int i = 0; i <= bays; i++) {
            auto a = f.offset((i - .5f * bays) * pitch, 0, 0);
            float top = crown(postY) - .02f;
            a.box({0, postY, .5f * (top + walkZ)}, {.075f, .13f, top - walkZ}, anodized, .008f);
            a.box({0, postY, walkZ + .007f}, {.21f, .27f, .014f}, anodized, .003f);
            for (float s : {-1.f, 1.f})
                for (float t : {-1.f, 1.f}) bolt(a.offset(s * .078f, postY + t * .103f, walkZ + .014f));
            // Tapered blade follows the crown and carries the canopy from below.
            auto depth = [](float y) { return .055f + .155f * std::pow(1 - saturate((y - roofBack) / (roofFront - roofBack)), 1.6f); };
            auto level = [&](float u, float v, float drop) {
                float y = lerpf(roofBack + .07f, roofFront - .10f, v);
                return Vec3{(u - .5f) * .05f, y, crown(y) - .055f - drop * depth(y)};
            };
            a.shell(1, 18, anodized, [&](float u, float v) { return level(u, v, 0); },
                    [&](float u, float v) { return level(u, v, 1); });
            // Welded haunch and access cover on the post.
            a.box({0, postY + .10f, crown(postY) - .29f}, {.03f, .13f, .19f}, anodized, .003f);
            a.box({0, postY + .068f, walkZ + .52f}, {.05f, .006f, .16f}, satin, .002f);
        }
        // Rear windscreens stand proud of the posts on stand-off clamps.
        auto g = f.as(glazing);
        Rng damage(seed.child("damage"));
        int broken = env.wind_damage > .55f ? damage.range_int(0, bays - 1) : -1;
        for (int i = 0; i < bays; i++) {
            auto a = g.offset((i + .5f - .5f * bays) * pitch, postY + .095f, 0);
            float w = pitch - .055f, lo = walkZ + .17f, hi = walkZ + 2.02f;
            screen(a, w, lo, hi, i != broken);
            if (i == broken) crumbs(a.xf.transform_point({}), w);
        }
        // Side return on the windward end.
        auto side = g.local(at(-half + .13f, postY + .14f + .56f, 0) * Mat4::rotation_z(kHalfPi));
        screen(side, 1.08f, walkZ + .17f, walkZ + 2.02f, true);
        auto h = f.offset(-half + .13f, postY + 1.27f, 0);
        h.box({0, 0, .5f * (walkZ + crown(.27f) - .06f)}, {.06f, .06f, crown(.27f) - .06f - walkZ}, anodized, .006f);
        h.box({0, 0, walkZ + .006f}, {.14f, .14f, .012f}, anodized, .003f);
        for (float s : {-1.f, 1.f}) bolt(h.offset(s * .05f, s * .05f, walkZ + .012f), .008f);
        // Map case fixed inside one rear bay.
        auto m = f.as(sign).offset((bays - .5f - .5f * bays) * pitch - .02f, postY + .145f, walkZ + 1.38f);
        m.box({0, -.012f, 0}, {.66f, .03f, .98f}, satin, .005f);
        print(m.offset(0, .0045f, 0), .61f, .92f, network_map().reduced(4));
        m.offset(0, .011f, -.46f).pane(.61f, .92f, glass);
    }

    void screen(Frame a, float w, float lo, float hi, bool intact) {
        auto f = a.as(frame);
        for (float z : {lo, hi}) f.box({0, 0, z}, {w, .042f, .052f}, satin, .004f);
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w / 2 - .013f), 0, .5f * (lo + hi)}, {.026f, .042f, hi - lo}, satin, .003f);
            for (float z : {lo + .22f, hi - .22f}) f.box({s * (w / 2 - .02f), -.035f, z}, {.05f, .05f, .07f}, satin, .005f);
            f.box({s * (w / 2 - .029f), 0, .5f * (lo + hi)}, {.007f, .022f, hi - lo - .05f}, rubber);
        }
        for (float z : {lo + .029f, hi - .029f}) f.box({0, 0, z}, {w - .05f, .022f, .007f}, rubber);
        if (!intact) return;
        a.offset(0, 0, lo + .02f).pane(w - .045f, hi - lo - .04f, glass);
        // Ceramic frit dots keep the screens visible to pedestrians and birds.
        if (frit == size_t(-1)) {
            Prototype p;
            p.name = "Ceramic frit dot";
            p.meshes.push_back(geom_ops::make_cylinder(.0075f, .0075f, .0012f, 10, 1, white, glazing));
            frit = repeat(std::move(p));
        }
        int n = int((w - .16f) / .034f);
        for (float band : {.98f, 1.46f})
            for (int j = 0; j < 3; j++)
                for (int i = 0; i < n; i++) {
                    float k = 1 - .27f * j;
                    out.instances[frit].add(a.xf * at((i + .5f * (j & 1) - .5f * (n - .5f)) * .034f, .0035f, walkZ + band + .03f * j) *
                                            Mat4::rotation_x(-kHalfPi) * Mat4::scale({k, k, 1}));
                }
    }
    size_t frit = size_t(-1);

    void crumbs(Vec3 p, float w) {
        Prototype c;
        c.name = "Tempered glass cube";
        c.meshes.push_back(geom_ops::make_beveled_box({.005f, .004f, .003f}, .001f, white, litter));
        size_t id = repeat(std::move(c));
        for (int i = 0; i < 900; i++) {
            Rng r(seed.child("crumb", i));
            float x = r.range(-.5f, .5f) * w, y = std::abs(r.normal(0, .24f)), yaw = r.uniform() * kTwoPi, k = r.range(.5f, 1.4f);
            out.instances[id].add(at(p.x + x, p.y + y, walkZ + .003f) * Mat4::rotation_z(yaw) * Mat4::scale(k));
        }
    }

    void canopy() {
        auto f = group("Canopy sheet, fascia and soffit", roof);
        auto point = [&](float u, float v, float z) {
            float y = lerpf(roofBack, roofFront, v);
            return Vec3{(2 * u - 1) * half, y, crown(y) + z};
        };
        f.shell(1, 20, cover, [&](float u, float v) { return point(u, v, .026f); }, [&](float u, float v) { return point(u, v, .008f); });
        auto weathered = grid(120, 40, cover, roof, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p = point(lerpf(.008f, .992f, u), lerpf(.02f, .98f, v), .0272f);
            float run = fbm(phase + p * Vec3{7, .7f, 1}, 4), pool = std::exp(-v * 7);
            a.color_jitter = clampf(.7f * run - .3f * pool, -1, 1);
            a.drip_factor = saturate(wear * (.4f + .8f * run));
            a.wear = wear * saturate(.25f + .6f * pool + .5f * run);
            return p;
        });
        append_mesh(f.m, weathered, f.xf);
        // Folded seams at each sheet joint.
        int seams = int(std::lround(2 * half / .4f));
        for (int i = 1; i < seams; i++) {
            float x = -half + 2 * half * i / seams;
            auto rib = [&](float u, float v, float z) {
                Vec3 p = point(.5f, lerpf(.02f, .985f, v), z);
                p.x = x + (u - .5f) * .016f;
                return p;
            };
            f.shell(1, 16, cover, [&](float u, float v) { return rib(u, v, .052f); }, [&](float u, float v) { return rib(u, v, .02f); });
        }
        // Continuous edge extrusions with a drip lip.
        for (float s : {-1.f, 1.f}) {
            auto edge = [&](float u, float v, float z) {
                Vec3 p = point(.5f, v, z);
                p.x = s * half + (u - .5f) * .05f;
                return p;
            };
            f.shell(1, 20, anodized, [&](float u, float v) { return edge(u, v, .058f); }, [&](float u, float v) { return edge(u, v, -.072f); });
        }
        f.box({0, roofFront + .01f, crown(roofFront) - .008f}, {2 * half + .05f, .045f, .134f}, anodized, .009f);
        f.box({0, roofFront + .034f, crown(roofFront) - .03f}, {2 * half - .1f, .006f, .04f}, satin, .002f);
        // Rear gutter, open to the sky, with an outlet into the end post.
        float gz = crown(roofBack);
        f.box({0, roofBack - .10f, gz - .055f}, {2 * half + .05f, .012f, .15f}, anodized, .003f);
        f.box({0, roofBack - .05f, gz - .12f}, {2 * half + .05f, .11f, .012f}, anodized, .003f);
        for (float s : {-1.f, 1.f}) f.box({s * (half + .019f), roofBack - .05f, gz - .055f}, {.012f, .11f, .15f}, anodized, .003f);
        f.box({0, roofBack - .05f, gz - .108f}, {2 * half, .095f, .006f}, gum);
        // Composite ceiling panels, open shadow gaps and lensed light channels.
        for (int i = 0; i < bays * 2; i++) {
            float w = 2 * half / (2 * bays), x = -half + (i + .5f) * w;
            Rng r(seed.child("ceiling", i));
            float tint = r.range(-.12f, .12f);
            auto sheet = [&](float u, float v, float z) {
                Vec3 p = point(.5f, lerpf(.03f, .97f, v), z);
                p.x = x + (u - .5f) * (w - .012f);
                return p;
            };
            f.shell(1, 14, soffit, [&](float u, float v) { return sheet(u, v, -.034f); }, [&](float u, float v) { return sheet(u, v, -.046f); }, tint);
        }
        f.offset(0, .18f, crown(.18f) - .056f).box({}, {2 * half - .5f, .07f, .022f}, satin, .004f);
        f.offset(0, .18f, crown(.18f) - .069f).box({}, {2 * half - .56f, .05f, .008f}, lens, .002f);
        // Two modules supply the case lighting.
        auto cell = cells();
        float lean = std::atan2(crown(.35f) - crown(-.75f), 1.1f);
        for (float s : {-1.f, 1.f}) {
            auto a = f.as(solar).local(at(s * .84f, -.2f, crown(-.2f) + .10f) * Mat4::rotation_x(lean));
            a.box({}, {1.12f, .98f, .034f}, satin, .003f);
            print(a.offset(0, 0, .0178f).local(Mat4::rotation_x(kHalfPi)), 1.07f, .93f, cell, cellGlass);
            for (float y : {-.3f, .3f}) a.box({0, y, -.044f}, {1.2f, .035f, .045f}, satin, .003f);
            for (float x : {-.42f, .42f})
                for (float y : {-.3f, .3f}) a.box({x, y, -.066f}, {.05f, .06f, .05f}, satin, .003f);
        }
        f.as(solar).tube({{-.3f, -.55f, crown(-.55f) + .06f}, {0, -.62f, crown(-.62f) + .045f}, {.3f, -.55f, crown(-.55f) + .06f}}, .009f, rubber, 8);
    }
    MaterialId lens = finish(dark, "opal_light_lens", {.68f, .68f, .65f}, .70f, .4f, 0, .1f);

    void poster_case() {
        auto f = group("Backlit poster case", advert, at(half - .17f, postY + .92f, 0));
        constexpr float w = 1.32f, lo = walkZ + .22f, h = 1.92f;
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * .42f, walkZ + .11f}, {.10f, .13f, .24f}, anodized, .006f);
            f.box({0, s * .42f, walkZ + .006f}, {.24f, .22f, .012f}, anodized, .003f);
            for (float t : {-1.f, 1.f}) bolt(f.offset(t * .095f, s * .42f + t * .07f, walkZ + .012f), .009f);
            f.box({0, s * (w / 2 - .03f), lo + h / 2}, {.17f, .06f, h}, anodized, .018f);
        }
        f.box({0, 0, lo + .035f}, {.17f, w, .07f}, anodized, .014f);
        f.box({0, 0, lo + h - .05f}, {.17f, w, .10f}, anodized, .014f);
        f.box({0, 0, lo + h / 2}, {.05f, w - .1f, h - .1f}, white);
        std::array<Canvas, 2> art{travel_poster().reduced(2), network_map().reduced(2)};
        for (int s : {0, 1}) {
            auto a = f.local(Mat4::rotation_z(s ? kHalfPi : -kHalfPi));
            print(a.offset(0, .062f, lo + h / 2 - .01f), w - .15f, h - .2f, art[s]);
            a.offset(0, .078f, lo + .07f).pane(w - .12f, h - .17f, glass);
            for (float e : {-1.f, 1.f}) a.box({e * (w / 2 - .066f), .076f, lo + h / 2}, {.014f, .02f, h - .16f}, rubber, .003f);
            for (float e : {lo + .075f, lo + h - .105f}) a.box({0, .076f, e}, {w - .12f, .02f, .014f}, rubber, .003f);
            a.rod({.55f, .083f, lo + .035f}, {.55f, .089f, lo + .035f}, .012f, stainless);
            // Conduit gland and maker's strip below the glass.
            a.box({-.38f, .087f, lo + .035f}, {.19f, .004f, .026f}, satin, .001f);
        }
    }

    // Four edge strips around an octagonal hole. Shared pitch hides the joints.
    Mesh perforated(float pitch, float hole, float gauge) const {
        Mesh m;
        m.default_material = stainless;
        m.default_part = bench;
        float e = pitch / 2;
        const std::array<Vec2, 8> edge{Vec2{e, 0}, {e, e}, {0, e}, {-e, e}, {-e, 0}, {-e, -e}, {0, -e}, {e, -e}};
        auto quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n) {
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {a, b, c, d});
            m.normals.insert(m.normals.end(), 4, n);
            m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        };
        for (int i = 0; i < 8; i++) {
            float a = kTwoPi * i / 8, b = kTwoPi * (i + 1) / 8;
            Vec3 p{hole * std::cos(a), hole * std::sin(a), 0}, q{hole * std::cos(b), hole * std::sin(b), 0};
            Vec3 r{edge[i].x, edge[i].y, 0}, s{edge[(i + 1) % 8].x, edge[(i + 1) % 8].y, 0}, d{0, 0, gauge};
            quad(p, r, s, q, Z);
            quad(p - d, q - d, s - d, r - d, -Z);
            quad(p, q, q - d, p - d, normalize(p + q) * -1.f);
        }
        return m;
    }

    void seating() {
        auto f = group("Bench frame", bench, at(-.42f, postY + .16f, walkZ));
        constexpr float pitch = .0248f, w = 2.46f;
        // Seat section: low back, tight fold, slight dish and a rolled front lip.
        const std::vector<Vec2> side{{.02f, .83f}, {.05f, .66f}, {.082f, .50f}, {.115f, .455f}, {.17f, .438f},
                                     {.29f, .432f}, {.41f, .444f}, {.465f, .441f}, {.492f, .415f}, {.496f, .38f}};
        std::vector<Vec2> even;
        float carry = 0;
        for (size_t i = 0; i + 1 < side.size(); i++) {
            float len = length(side[i + 1] - side[i]);
            for (; carry < len; carry += pitch) even.push_back(side[i] + (side[i + 1] - side[i]) * (carry / len));
            carry -= len;
        }
        Prototype p;
        p.name = "Perforated sheet cell";
        p.meshes.push_back(perforated(pitch, .0075f, .0025f));
        size_t sheet = repeat(std::move(p));
        int n = int(w / pitch);
        for (size_t j = 0; j + 1 < even.size(); j++) {
            Vec2 mid = (even[j] + even[j + 1]) * .5f;
            Vec3 along = normalize(Vec3{0, even[j + 1].x - even[j].x, even[j + 1].y - even[j].y});
            for (int i = 0; i < n; i++) {
                InstanceState st;
                float worn = .9f + .22f * gradient_noise(phase + Vec3{i * .07f, j * .11f, 0});
                st.tint_scale = Vec3(worn);
                out.instances[sheet].add(f.xf * Mat4::from_basis(X, along, cross(X, along), {(i + .5f - .5f * n) * pitch, mid.x, mid.y}), st);
            }
        }
        std::vector<Vec3> rail;
        for (float s : {-1.f, 1.f}) {
            rail.clear();
            for (Vec2 q : side) rail.push_back({s * (w / 2 + .002f), q.x, q.y});
            f.tube(rail, .013f, stainless, 10);
        }
        for (Vec2 q : {side.front(), side.back()}) f.rod({-w / 2, q.x, q.y}, {w / 2, q.x, q.y}, .0135f, stainless);
        for (float x : {-.92f, 0.f, .92f}) {
            f.box({x, .27f, .405f}, {.05f, .40f, .035f}, anodized, .004f);
            f.box({x, .24f, .205f}, {.055f, .11f, .39f}, anodized, .006f);
            f.box({x, .24f, .006f}, {.15f, .25f, .012f}, anodized, .003f);
            for (float s : {-1.f, 1.f}) bolt(f.offset(x + s * .05f, .24f + s * .09f, .012f), .008f);
        }
        for (float x : {-1.15f, -.38f, .38f, 1.15f}) {
            f.tube({{x, .075f, .56f}, {x, .10f, .66f}, {x, .20f, .688f}, {x, .36f, .682f}, {x, .425f, .64f}, {x, .43f, .45f}}, .0155f, stainless, 14);
            f.box({x, .26f, .701f}, {.046f, .24f, .014f}, rubber, .006f);
        }
    }

    void litter_bin() {
        auto f = group("Litter bin", bin, at(padX - .48f, -.55f, walkZ) * Mat4::rotation_z(.5f));
        constexpr float r = .235f, h = .80f;
        f.rod({}, {0, 0, .03f}, r - .03f, anodized, 36);
        f.ring({0, 0, .03f}, r, .012f, .05f, anodized);
        f.ring({0, 0, .42f}, r - .004f, .008f, .035f, anodized);
        f.ring({0, 0, h - .04f}, r + .006f, .02f, .05f, anodized);
        f.ring({0, 0, .05f}, r - .035f, .003f, h - .07f, satin);
        for (int i = 0; i < 22; i++) {
            auto a = f.local(Mat4::rotation_z(kTwoPi * i / 22));
            a.box({r - .004f, 0, h / 2}, {.007f, .043f, h - .06f}, anodized, .002f, .1f * std::sin(i * 2.1f));
        }
        // Liner folded over the rim, then a domed rain hood on three straps.
        auto bag = grid(60, 3, gum, bin, [&](float u, float v, SurfaceAttrs&) {
            float a = -kTwoPi * u, fold = .006f * std::sin(17 * a) + .004f * std::sin(29 * a);
            float rr = lerpf(r - .03f, r + .012f + fold, smoothstep(0, .5f, v));
            return Vec3{rr * std::cos(a), rr * std::sin(a), h + .012f + .01f * std::sin(v * kPi) - .075f * smoothstep(.5f, 1, v)};
        });
        append_mesh(f.m, bag, f.xf);
        f.rod({0, 0, h - .09f}, {0, 0, h - .085f}, r - .04f, gum, 30);
        for (int i = 0; i < 3; i++) {
            auto a = f.local(Mat4::rotation_z(kTwoPi * i / 3 + .3f));
            a.box({r - .01f, 0, h + .10f}, {.006f, .035f, .22f}, anodized, .002f);
        }
        auto dome = [&](float u, float v, float lift) {
            float a = kTwoPi * u, rr = (r + .02f) * v;
            return Vec3{rr * std::cos(a), rr * std::sin(a), h + .20f + .075f * std::cos(v * kHalfPi) + lift};
        };
        append_mesh(f.m, grid(40, 8, anodized, bin, [&](float u, float v, SurfaceAttrs&) { return dome(1 - u, std::max(v, .002f), .006f); }), f.xf);
        append_mesh(f.m, grid(40, 8, anodized, bin, [&](float u, float v, SurfaceAttrs&) { return dome(u, std::max(v, .002f), 0); }), f.xf);
        f.ring({0, 0, h + .195f}, r + .024f, .012f, .018f, anodized);
    }

    void route_post() {
        auto f = group("Route post", sign, at(-padX + .62f, curbY - .92f, walkZ));
        f.rod({}, {0, 0, 2.86f}, .038f, satin, 24);
        f.rod({0, 0, 2.86f}, {0, 0, 2.885f}, .041f, anodized, 24);
        f.rod({}, {0, 0, .016f}, .105f, satin, 28);
        f.rod({0, 0, .016f}, {0, 0, .055f}, .052f, satin, 24);
        for (int i = 0; i < 4; i++) bolt(f.local(Mat4::rotation_z(kHalfPi * i + .78f) * at(.081f, 0, .016f)), .008f);
        auto flag = f.local(Mat4::rotation_z(deg_to_rad(-38)));
        auto art = route_flag().reduced(2);
        flag.box({.31f, 0, 2.44f}, {.50f, .014f, .667f}, satin, .003f);
        print(flag.offset(.31f, .0082f, 2.44f), .49f, .653f, art);
        print(flag.local(at(.31f, -.0082f, 2.44f) * Mat4::rotation_z(kPi)), .49f, .653f, art);
        for (float z : {2.20f, 2.68f}) {
            flag.box({.035f, 0, z}, {.09f, .03f, .034f}, satin, .004f);
            flag.ring({0, 0, z - .017f}, .043f, .006f, .034f, satin, 24);
        }
        auto a = f.local(Mat4::rotation_z(.12f)).offset(0, .055f, 1.42f);
        a.box({}, {.31f, .03f, .46f}, anodized, .006f);
        print(a.offset(0, .0165f, 0), .27f, .41f, network_map().reduced(4));
        a.offset(0, .021f, -.21f).pane(.28f, .42f, glass);
        f.ring({0, 0, 1.30f}, .044f, .006f, .03f, anodized, 24);
        f.ring({0, 0, 1.52f}, .044f, .006f, .03f, anodized, 24);
    }

    void ground_scatter() {
        std::vector<size_t> leaves, grit;
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.1f, .5f), skew = r.range(-.2f, .2f);
            Prototype p;
            p.name = "Fallen leaf";
            // Shallow lobes on an ovate blade.
            auto m = grid(8, 8, leaf, litter, [&](float u, float v, SurfaceAttrs&) {
                float s = 2 * u - 1, w = .036f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .75f))), .8f) * (1 + .27f * std::sin(v * 17));
                return Vec3{s * w + skew * .03f * v * v, .085f * (v - .5f), .004f + .016f * curl * (s * s + sq(2 * v - 1))};
            });
            m.double_sided = true;
            p.meshes.push_back(std::move(m));
            leaves.push_back(repeat(std::move(p)));
            RockOptions o;
            o.subdivisions = 1;
            o.material = i % 2 ? granite : mat_id(B::GravelRoad);
            o.part = litter;
            Prototype s;
            s.name = "Street grit";
            s.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            grit.push_back(repeat(std::move(s)));
        }
        float y0 = curbY + .15f;
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        for (int i = 0; i < int(46 + 420 * autumn); i++) {
            Rng r(seed.child("leaf", i));
            bool gutter = r.chance(.55f);
            float x = r.range(-padX, padX), drift = std::abs(r.normal(0, .13f));
            float y = gutter ? y0 + .02f + drift : r.chance(.6f) ? postY - .05f - drift : r.range(padBack, curbY);
            float yaw = r.uniform() * kTwoPi, roll = r.range(-.3f, .3f), k = r.range(.55f, 1.15f), tone = r.range(.55f, 1.35f);
            InstanceState st;
            st.tint_scale = {tone, tone * r.range(.8f, 1.35f), tone};
            out.instances[leaves[i % 4]].add(at(x, y, gutter ? .012f : walkZ + .003f) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale(k), st);
        }
        for (int i = 0; i < 1500; i++) {
            Rng r(seed.child("grain", i));
            float x = r.range(-padX, padX), y = y0 + std::abs(r.normal(0, .11f)), k = .0018f + .006f * std::pow(r.uniform(), 3.f);
            float yaw = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.4f, 1.1f));
            out.instances[grit[i % 4]].add(at(x, y, .007f) * Mat4::rotation_z(yaw) * Mat4::scale({k, k * .8f, k * .55f}), st);
        }
        auto f = group("Trodden gum", pad);
        for (int i = 0; i < int(wear * 70); i++) {
            Rng r(seed.child("gum", i));
            float x = clampf(r.normal(-.3f, 1.4f), -padX + .1f, padX - .1f), y = clampf(r.normal(.15f, .45f), -.8f, curbY - .7f);
            float k = r.range(.008f, .019f);
            f.rod({x, y, walkZ}, {x, y, walkZ + .0022f}, k, gum, 9);
        }
    }

    void build() {
        out.meshes.reserve(96); // Frames hold references into this list.
        platform();
        structure();
        canopy();
        poster_case();
        seating();
        litter_bin();
        route_post();
        ground_scatter();
        prints.name = "Printed graphics";
        out.meshes.push_back(std::move(prints));
        CutoutVolume dig;
        dig.center = {0, .5f * (padBack + laneY), 0};
        dig.half_extents = {padX + 1.4f, .5f * (laneY - padBack) + 2.7f, 1};
        dig.blend_width = 1.8f;
        dig.surface_material = asphalt;
        out.cutouts.push_back(dig);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 34;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = asphalt;
        hint.scatter_grass = false;
        hint.accent_radius = 2;
        hint.preferred_camera_dist = 6;
        hint.preferred_target_z = 1.25f;
        out.estimated_mass_kg = 1450 + 2380 * 2 * padX * (curbY - padBack) * .25;
        geom_ops::populate_surface_attrs(out);
        // Paving drains to the curb and is swept, so soil damp stops at the kerb foot.
        for (auto& m : out.meshes)
            if (m.name == "Platform and bus bay")
                for (size_t i = 0; i < m.attrs.size(); i++)
                    m.attrs[i].height_above_ground = .12f + .8f * smoothstep(.02f, walkZ, m.positions[i].z);
        for (auto& m : out.meshes) {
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
    out.asset_name = "bus_transit_shelter";
    out.category = "structure.urban";
    Shelter{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("bus_transit_shelter", "structure.urban",
                    "Glazed cantilever bus shelter with backlit poster case, perforated bench, route post and curbed platform",
                    generate)
