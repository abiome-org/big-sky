#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"
#include "sierra/structure_gen.hpp"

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
constexpr auto asphalt = mat_id(B::AsphaltWeathered), granite = mat_id(B::SierraGranite);
constexpr auto zinc = mat_id(B::GalvanizedSteel), dark = mat_id(B::DarkInterior);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float span = 1.5f, eave = 2.12f, peak = 3.22f, tableZ = .75f;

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

// Stall frame: X to the customer's left, Y toward the customer, Z up.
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
    case '$': return "453616050413334241301001 2521";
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

// Which cloth hangs over a pitch. Raffia is woven in bands.
struct Cloth {
    const char* name;
    Vec3 rgb, band;
    int bands = 0;
};
constexpr std::array<Cloth, 9> cloths{{{"blue_tarp", {.03f, .105f, .29f}, {}}, {"silver_tarp", {.42f, .43f, .43f}, {}}, {"orange_tarp", {.48f, .15f, .025f}, {}},
                                           {"green_tarp", {.045f, .16f, .085f}, {}}, {"flour_sack", {.47f, .41f, .3f}, {}}, {"brown_canvas", {.17f, .12f, .072f}, {}},
                                           {"red_raffia", {.4f, .045f, .035f}, {.5f, .49f, .45f}, 11}, {"blue_raffia", {.04f, .12f, .33f}, {.5f, .5f, .47f}, 15},
                                           {"yellow_tarp", {.47f, .33f, .045f}, {}}}};

struct Market {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    int count = int(clampf(params.get_float("stalls", 3), 1, 6));
    float pitch = clampf(params.get_float("pitch", 3.12f), 3.05f, 4.5f);
    float half = .5f * (count - 1) * pitch + span;
    float wear = saturate(.35f * env.age + .65f * env.weathering);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 19;

    PartId canopy = out.register_part("Canopy fabric", "structure.canopy");
    PartId frame = out.register_part("Folding steel frame", "structure.frame");
    PartId ballast = out.register_part("Leg sandbags", "structure.ballast");
    PartId table = out.register_part("Trestle tables", "furniture.table");
    PartId cloth = out.register_part("Tablecloths", "furniture.textile");
    PartId crate = out.register_part("Slatted crates", "furniture.crate");
    PartId goods = out.register_part("Produce", "goods.produce");
    PartId blooms = out.register_part("Cut flowers", "goods.flowers");
    PartId board = out.register_part("Chalkboard and tickets", "structure.signage");
    PartId kit = out.register_part("Trader's equipment", "furniture.equipment");
    PartId ground = out.register_part("Market lot", "ground.asphalt");
    PartId stripe = out.register_part("Parking bay lines", "ground.road_marking");
    PartId litter = out.register_part("Leaves and straw", "ground.litter");

    MaterialId finish(MaterialId from, const char* name, Vec3 rgb, float nir, float rough, float coat = 0, float metallic = 0, D detail = D::None) {
        auto m = out.custom_materials.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metallic;
        m.coat_weight = coat;
        m.anisotropy = 0;
        if (detail != D::None) m.micro_detail = detail;
        m.weathering_tint = lerp(rgb * .5f, {.11f, .092f, .068f}, .35f);
        return out.custom_materials.register_material(m);
    }
    // Woven polyester and cotton: sunlight bleeds through to the shaded side.
    MaterialId textile(const char* name, Vec3 rgb, float through, float rough = .86f) {
        auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        m.name = name;
        m.micro_detail = D::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, .60f);
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * through, .26f);
        m.roughness = rough;
        m.coat_weight = 0;
        m.ior = 1.45f;
        m.weathering_tint = lerp(rgb * .6f, {.12f, .105f, .08f}, .4f);
        m.density_kg_m3 = 420;
        m.combustibility = .7f;
        return out.custom_materials.register_material(m);
    }
    MaterialId living(const char* name, Vec3 rgb, float nir, Vec3 through) {
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, .3f);
        return out.custom_materials.register_material(m);
    }
    MaterialId forest = textile("forest_canopy", {.026f, .105f, .052f}, .42f);
    MaterialId cream = textile("natural_canvas", {.56f, .50f, .385f}, .42f);
    MaterialId red = textile("madder_canvas", {.36f, .040f, .026f}, .42f);
    MaterialId teal = textile("teal_canopy", {.024f, .140f, .175f}, .42f);
    MaterialId linen = textile("unbleached_linen", {.47f, .405f, .295f}, .25f, .94f);
    MaterialId gingham = textile("indigo_cotton", {.050f, .082f, .175f}, .25f, .94f);
    MaterialId burlap = textile("jute_burlap", {.255f, .175f, .088f}, .1f, .97f);
    MaterialId white = finish(dark, "white_powdercoat", {.56f, .565f, .545f}, .60f, .42f, .15f);
    MaterialId steel = finish(zinc, "zinc_plated_steel", {.43f, .435f, .43f}, .44f, .36f, 0, .9f);
    MaterialId rubber = finish(dark, "black_polymer", {.024f, .024f, .025f}, .04f, .6f);
    MaterialId bag = finish(dark, "vinyl_sandbag", {.036f, .038f, .042f}, .06f, .58f, .08f);
    MaterialId pine = finish(mat_id(B::PonderosaSapwood), "table_pine", {.32f, .205f, .108f}, .50f, .74f, 0, 0, D::WoodGrain);
    MaterialId crateWood = finish(mat_id(B::PonderosaSapwood), "poplar_slat", {.375f, .265f, .150f}, .54f, .80f, 0, 0, D::WoodGrain);
    MaterialId stained = finish(mat_id(B::DarkPaintedWood), "walnut_stain", {.090f, .047f, .024f}, .20f, .55f, .1f, 0, D::WoodGrain);
    MaterialId slate = finish(dark, "chalkboard", {.024f, .027f, .026f}, .035f, .78f);
    MaterialId vinyl = finish(dark, "chalk_and_print", {.2f, .2f, .2f}, .25f, .82f);
    MaterialId marking = finish(asphalt, "bay_line_white", {.45f, .445f, .415f}, .47f, .84f);
    MaterialId amber = finish(dark, "clover_honey", {.33f, .125f, .012f}, .42f, .07f, .9f);
    MaterialId gold = finish(zinc, "lacquered_lid", {.52f, .33f, .075f}, .50f, .3f, .3f, .7f);
    MaterialId cooler = finish(dark, "cooler_shell", {.045f, .115f, .27f}, .30f, .45f, .15f);
    MaterialId stem = living("cut_stem", {.055f, .115f, .028f}, .48f, {.04f, .09f, .012f});
    MaterialId lettuce = living("lettuce_leaf", {.155f, .275f, .042f}, .54f, {.15f, .27f, .03f});
    MaterialId petal = living("flower_petal", {.60f, .59f, .56f}, .60f, {.26f, .25f, .23f});
    MaterialId leaf = living("fallen_leaf", {.21f, .115f, .036f}, .41f, {.09f, .045f, .01f});
    MaterialId skin(const char* name, Vec3 rgb, float rough, float coat) { return finish(dark, name, rgb, .56f, rough, coat); }

    Mesh prints{};
    void print(const Frame& f, float w, float h, const Canvas& art) { art.press(prints, f.xf, w, h, vinyl, f.part); }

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

    // Tensioned four-sided roof. Hips stay taut over the struts; panels dish between them.
    float roof(float x, float y, Seed key) const {
        float ax = std::abs(x) / span, ay = std::abs(y) / span, m = std::max(ax, ay), n = std::min(ax, ay);
        float soft = std::pow(std::pow(ax, 26.f) + std::pow(ay, 26.f), 1 / 26.f);
        float d = std::min(1.f, lerpf(soft, m, smoothstep(.62f, 1, m)));
        float open = m > 1e-4f ? 1 - sq(n / m) : 0;
        float sag = (.055f + .15f * env.snow_load) * std::sin(kPi * d) * open;
        Vec3 shift = phase + Vec3(float(key.value % 97));
        // Creases fan from the peak and the corner sockets.
        float bearing = std::atan2(y, x), fan = gradient_noise(shift + Vec3{std::cos(bearing) * 5, std::sin(bearing) * 5, d * .8f});
        float crease = .014f * fan * std::sin(kPi * d) * open + .006f * gradient_noise(shift + Vec3{x * 4.5f, y * 4.5f, 0});
        float cap = .020f * std::exp(-sq(d / .05f));
        return eave + (peak - eave) * std::pow(1 - d, 1 + .12f * open) - sag + crease + cap;
    }

    void tent(int id, Mat4 xf) {
        Seed key = seed.child("tent", id);
        auto f = group("Canopy", canopy, xf);
        int scheme = (id + int(params.get_float("scheme", 0))) % 3;
        MaterialId main = scheme == 0 ? forest : scheme == 1 ? cream : teal;
        constexpr int n = 60;
        auto dye = [&](Mesh& m, int nx, int ny, auto across) {
            if (scheme != 1) return;
            m.face_materials.assign(m.triangle_count(), main);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++)
                    if (int(std::floor(across(i) / .25f)) & 1)
                        for (int k : {0, 1}) m.face_materials[2 * (j * nx + i) + k] = red;
        };
        auto top = grid(n, n, main, canopy, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p{(2 * u - 1) * span, (2 * v - 1) * span, 0};
            p.z = roof(p.x, p.y, key);
            float fade = fbm(phase + p * 1.3f + X * float(id * 9), 4), low = std::max(std::abs(p.x), std::abs(p.y)) / span;
            a.color_jitter = clampf(.55f * fade + .15f * low, -1, 1);
            a.wear = wear * saturate(.25f * smoothstep(.75f, 1, low) + .6f * std::max(0.f, fade));
            a.drip_factor = .5f * wear * low;
            return p;
        });
        // Fold every cell along the nearest hip so the cloth clears the struts.
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
                if ((i < n / 2) == (j < n / 2)) {
                    uint32_t k = j * (n + 1) + i, b = k + n + 1;
                    const std::array<uint32_t, 6> cell{k, k + 1, b + 1, k, b + 1, b};
                    std::copy(cell.begin(), cell.end(), top.indices.begin() + 6 * (j * n + i));
                }
        top.normals.clear();
        geom_ops::compute_tangents(top);
        dye(top, n, n, [&](int i) { return 2 * span * (i + .5f) / n + .125f; });
        top.double_sided = true;
        append_mesh(f.m, top, f.xf);
        // Scalloped valance, slack between its corner grommets.
        for (int side = 0; side < 4; side++) {
            auto s = f.local(Mat4::rotation_z(kHalfPi * side));
            Rng r(key.child("valance", side));
            float gust = (.012f + .08f * env.wind_damage) * r.range(.7f, 1.4f), shift = r.uniform() * 9;
            auto skirt = grid(n, 7, main, canopy, [&](float u, float v, SurfaceAttrs& a) {
                float x = (1 - 2 * u) * span, q = 1 - v;
                float scallop = .045f * std::abs(std::cos(kPi * x / .25f));
                float free = q * smoothstep(0, .12f, 1 - std::abs(x) / span);
                float flutter = gust * free * (std::sin(5.1f * x + shift) + .6f * std::sin(12.7f * x + 2 * shift)) + .012f * free;
                float rise = roof(x, span, key) - eave;
                a.wear = wear * .3f * q;
                a.color_jitter = .3f * gradient_noise(phase + Vec3{x * 3, float(side), 0});
                return Vec3{x, span + .004f + flutter, eave + rise * (1 - q) - q * (.225f + scallop)};
            });
            dye(skirt, n, 7, [&](int i) { return 2 * span * (i + .5f) / n + .125f; });
            skirt.double_sided = true;
            append_mesh(s.m, skirt, s.xf);
            // Hem and sewn hip binding.
            append_mesh(s.m, grid(n, 1, main, canopy, [&](float u, float v, SurfaceAttrs& a) {
                float x = (1 - 2 * u) * span;
                a.color_jitter = -.35f;
                return Vec3{x, span + .009f, roof(x, span, key) - .035f + .03f * v};
            }), s.xf, -.2f);
        }
        skeleton(f.as(frame), key);
        if (id % 3 == 0) {
            // Rear weather curtain, gathered on the top rail.
            auto sheet = grid(120, 14, scheme == 1 ? cream : main, canopy, [&](float u, float v, SurfaceAttrs& a) {
                float x = (2 * u - 1) * (span - .05f), z = lerpf(.06f, eave - .05f, v), fall = 1 - v;
                float fold = .020f * std::sin(23 * x + 1.4f * std::sin(3 * x)) + .012f * std::sin(51 * x);
                a.color_jitter = clampf(9 * fold - .2f * fall, -1, 1);
                a.wear = wear * smoothstep(.75f, 1, fall);
                return Vec3{x, -span + .055f + fold * (.35f + .65f * fall) + .05f * fall * gradient_noise(phase + Vec3{x, z, 3}), z};
            });
            sheet.double_sided = true;
            append_mesh(f.m, sheet, f.xf);
        }
    }

    void skeleton(Frame f, Seed key) {
        constexpr float leg = span - .035f;
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                auto a = f.offset(sx * leg, sy * leg, 0);
                a.box({0, 0, .5f * (.90f + eave)}, {.038f, .038f, eave - .93f}, white, .004f);
                a.box({0, 0, .50f}, {.030f, .030f, .98f}, white, .003f);
                a.box({-sx * .015f, -sy * .015f, .006f}, {.095f, .095f, .012f}, steel, .002f);
                a.box({0, 0, .945f}, {.052f, .052f, .075f}, rubber, .007f);
                a.rod({-sx * .02f, 0, .945f}, {-sx * .040f, 0, .945f}, .008f, steel, 10);
                a.box({0, 0, eave - .035f}, {.062f, .062f, .075f}, rubber, .008f);
                a.box({0, 0, eave - .47f}, {.058f, .058f, .085f}, rubber, .008f);
                a.rod({0, sy * .030f, eave - .47f}, {0, sy * .046f, eave - .47f}, .013f, steel, 12);
                for (int i = 0; i < 5; i++) a.rod({.0155f, 0, .20f + .1f * i}, {.0162f, 0, .20f + .1f * i}, .005f, rubber, 8);
            }
        // Paired scissor links along each eave and a cross truss up to the king post.
        auto link = [&](Vec3 a, Vec3 b, Vec3 lateral, float shift) {
            Vec3 d = normalize(b - a), y = normalize(lateral);
            Mat4 xf = Mat4::from_basis(d, y, cross(d, y), (a + b) * .5f + y * shift);
            f.local(xf).box({}, {length(b - a), .011f, .024f}, white, .002f);
        };
        for (int side = 0; side < 4; side++) {
            Mat4 r = Mat4::rotation_z(kHalfPi * side);
            Vec3 n = r.transform_vector(Y);
            auto at_side = [&](float x, float z) { return r.transform_point({x, leg - .004f, z}); };
            for (float s : {-1.f, 1.f}) {
                Vec3 h0 = at_side(s * leg, eave - .04f), l0 = at_side(s * leg, eave - .47f), h1 = at_side(0, eave - .04f), l1 = at_side(0, eave - .47f);
                link(h0, l1, n, .008f);
                link(l0, h1, n, -.008f);
                Vec3 mid = (h0 + l1) * .5f;
                f.rod(mid - n * .018f, mid + n * .018f, .007f, steel, 10);
            }
            Vec3 h = at_side(0, eave - .04f), l = at_side(0, eave - .47f), across = r.transform_vector(X);
            f.box(h, {.045f, .045f, .05f}, rubber, .005f);
            f.box(l, {.045f, .045f, .05f}, rubber, .005f);
            link(h, Vec3{0, 0, eave + .02f}, across, .007f);
            link(l, Vec3{0, 0, eave + .42f}, across, -.007f);
            // Roof struts follow the hips under the cloth.
            Vec3 corner = Mat4::rotation_z(kHalfPi * side).transform_point({leg, leg, eave - .055f});
            link(corner, Vec3{0, 0, peak - .125f}, cross(corner, Z), 0);
        }
        f.rod({0, 0, eave - .03f}, {0, 0, peak - .05f}, .016f, white, 14);
        f.box({0, 0, eave + .02f}, {.06f, .06f, .055f}, rubber, .006f);
        f.box({0, 0, eave + .42f}, {.06f, .06f, .055f}, rubber, .006f);
        f.rod({0, 0, peak - .055f}, {0, 0, peak - .015f}, .055f, rubber, 20);
        // Weighted saddlebags straddle every foot.
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Rng r(key.child("ballast", int(sx + 1) * 2 + int(sy + 1)));
                float yaw = r.range(-.25f, .25f), k = r.range(.92f, 1.08f);
                out.instances[bags[r.range_int(0, 1)]].add(f.xf * at(sx * leg, sy * leg, 0) * Mat4::rotation_z(yaw + (sy > 0 ? 0 : kPi)) * Mat4::scale(k));
            }
    }
    std::array<size_t, 2> bags{};

    void sandbags() {
        for (int i = 0; i < 2; i++) {
            Prototype p;
            p.name = "Saddle sandbag";
            Mesh m;
            Frame f{m, ballast};
            Vec3 shift = Rng(seed.child("bag", i)).unit_sphere() * 9;
            for (float s : {-1.f, 1.f}) {
                // Sand slumps into the lower corners below the strapped neck.
                append_mesh(m, grid(36, 22, bag, ballast, [&](float u, float v, SurfaceAttrs& a) {
                    float b = kTwoPi * u, h = v, fill = std::pow(std::sin(kPi * std::pow(std::clamp(h, .002f, .998f), .62f)), .42f);
                    float cx = std::cos(b), cy = std::sin(b), square = std::pow(std::pow(std::abs(cx), 3.4f) + std::pow(std::abs(cy), 3.4f), -1 / 3.4f);
                    Vec3 q{.115f * fill * square * cx, .058f * fill * square * cy, .285f * h};
                    float crease = .008f * gradient_noise(shift + q * Vec3{30, 30, 14}) + .004f * gradient_noise(shift + q * 70);
                    q += Vec3{cx, cy, 0} * crease;
                    q.z = std::max(.0f, q.z - .012f);
                    a.wear = wear * saturate(.7f - 2.2f * q.z);
                    return Vec3{q.x, q.y + s * .083f, q.z};
                }), {}, .15f * s);
                f.box({0, s * .083f, .278f}, {.15f, .012f, .03f}, bag, .003f);
                for (float x : {-.05f, .05f}) f.box({x, s * .143f, .15f}, {.026f, .003f, .22f}, rubber, .001f);
            }
            for (float x : {-.05f, .05f}) {
                f.tube({{x, -.085f, .27f}, {x, -.05f, .305f}, {x, 0, .315f}, {x, .05f, .305f}, {x, .085f, .27f}}, .006f, rubber, 8);
                f.box({x, 0, .33f}, {.026f, .075f, .004f}, rubber, .001f);
            }
            p.meshes.push_back(std::move(m));
            bags[i] = repeat(std::move(p));
        }
    }

    // Plank top on folding X-trestles.
    void trestle(Frame f, float w, float d, Seed key) {
        int planks = int(std::lround(d / .145f));
        for (int i = 0; i < planks; i++) {
            Rng r(key.child("plank", i));
            float tint = r.range(-.45f, .4f), over = r.range(-.012f, .012f);
            f.box({over, (i + .5f - .5f * planks) * d / planks, tableZ - .014f}, {w, d / planks - .005f, .028f}, pine, .003f, tint);
        }
        for (float s : {-1.f, 1.f}) {
            float x = s * (w / 2 - .26f);
            f.box({x, 0, tableZ - .052f}, {.044f, d - .06f, .046f}, pine, .003f);
            for (float t : {-1.f, 1.f}) {
                Vec3 a{x + t * .022f, t * (d / 2 - .06f), .0f}, b{x + t * .022f, -t * (d / 2 - .10f), tableZ - .07f};
                Vec3 dir = normalize(b - a);
                f.local(Mat4::from_basis(dir, X, cross(dir, X), (a + b) * .5f)).box({}, {length(b - a), .036f, .056f}, pine, .003f, .2f * t);
            }
            f.rod({x - .045f, .01f, .36f}, {x + .045f, .01f, .36f}, .006f, steel, 10);
        }
        f.box({0, 0, tableZ - .30f}, {w - .52f, .058f, .022f}, pine, .003f, -.2f);
    }

    // Square cloth over a rectangular top, breaking into cones at the corners.
    void drape(Frame f, float w, float d, float drop, MaterialId id, MaterialId check, Seed key) {
        Rng r(key);
        float a = w / 2 + .006f, b = d / 2 + .006f, shift = r.uniform() * 20;
        int nx = int((w + 2 * drop) / .025f), ny = int((d + 2 * drop) / .025f);
        auto m = grid(nx, ny, id, cloth, [&](float u, float v, SurfaceAttrs& s) {
            float x = (2 * u - 1) * (a + drop), y = (2 * v - 1) * (b + drop);
            float ex = std::max(0.f, std::abs(x) - a), ey = std::max(0.f, std::abs(y) - b), down = std::hypot(ex, ey);
            Vec3 p{std::clamp(x, -a, a), std::clamp(y, -b, b), tableZ + .004f};
            s.color_jitter = .25f * gradient_noise(phase + Vec3{x, y, 0} * 5);
            if (down <= 0) {
                p.z += .0018f * gradient_noise(phase + Vec3{x, y, 0} * 8);
                return p;
            }
            Vec3 o{std::copysign(ex, x) / down, std::copysign(ey, y) / down, 0};
            float along = std::abs(o.x) > std::abs(o.y) ? y : x, t = std::min(1.f, down / drop);
            float corner = 2 * std::abs(o.x * o.y);
            float wave = std::sin(17 * along + shift + 1.7f * std::sin(5 * along)) + .5f * std::sin(37 * along + 2 * shift);
            float flare = .010f + t * (.028f + .022f * wave) + .085f * corner * t;
            p += o * flare;
            p.z = std::max(.015f, tableZ + .004f - std::max(0.f, down - .006f) * (.985f - .05f * corner));
            s.color_jitter += .16f * wave * t;
            s.wear = wear * .5f * smoothstep(.8f, 1.2f, down / drop);
            return p;
        });
        if (check != id) {
            m.face_materials.assign(m.triangle_count(), id);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++)
                    if (((i / 3) & 1) && ((j / 3) & 1))
                        for (int k : {0, 1}) m.face_materials[2 * (j * nx + i) + k] = check;
        }
        m.double_sided = true;
        append_mesh(f.m, m, f.xf);
    }

    static constexpr Vec3 bin{.46f, .32f, .145f};
    size_t box_id = 0;
    void crates() {
        Prototype p;
        p.name = "Slatted produce crate";
        Mesh m;
        Frame f{m, crate};
        for (float s : {-1.f, 1.f}) {
            for (int i = 0; i < 2; i++) f.box({s * (bin.x / 2 - .006f), 0, .036f + .072f * i}, {.011f, bin.y, .064f}, crateWood, .0015f, .3f * s - .2f * i);
            for (int i = 0; i < 3; i++) f.box({0, s * (bin.y / 2 + .004f), .024f + .049f * i}, {bin.x, .007f, .041f}, crateWood, .0012f, .25f * std::sin(i * 3.f + s));
            for (float t : {-1.f, 1.f}) f.box({s * (bin.x / 2 - .023f), t * (bin.y / 2 - .011f), .074f}, {.021f, .021f, .148f}, crateWood, .002f);
            for (float t : {-1.f, 1.f})
                for (int i = 0; i < 3; i++) f.rod({s * (bin.x / 2 - .022f), t * (bin.y / 2 + .007f), .024f + .049f * i}, {s * (bin.x / 2 - .022f), t * (bin.y / 2 + .0085f), .024f + .049f * i}, .0022f, steel, 6);
        }
        for (int i = 0; i < 4; i++) f.box({0, (i - 1.5f) * .08f, .004f}, {bin.x - .02f, .068f, .007f}, crateWood, .0012f, .2f * std::cos(i * 2.f));
        p.meshes.push_back(std::move(m));
        box_id = repeat(std::move(p));
    }

    struct Crop {
        size_t id;
        Vec3 size; // Resting half extents at unit scale.
        float roll;
        Vec3 tint{1, 1, 1};
    };
    // Turned fruit with optional lobes, dimpled poles and a dried stalk.
    Crop fruit(const char* name, MaterialId id, float r, float tall, int lobes, float depth, float dimple, float taper, bool stalk, float roll) {
        Prototype p;
        p.name = name;
        Mesh m;
        append_mesh(m, grid(20, 13, id, goods, [&](float u, float v, SurfaceAttrs& a) {
            float b = kTwoPi * u, q = -std::cos(kPi * v), s = std::sin(kPi * v);
            float lobe = lobes ? 1 + depth * (std::abs(std::cos(.5f * lobes * b)) - .6f) : 1;
            float rr = r * s * lobe * (1 - taper * q), z = r * tall * (q - dimple * std::copysign(std::exp(-sq(s / .33f)), q));
            a.color_jitter = clampf(.55f * q * .6f + .5f * gradient_noise(Vec3{std::cos(b), std::sin(b), q} * 2.f + Vec3(r * 90)), -1, 1);
            return Vec3{rr * std::cos(b), rr * std::sin(b), z};
        }));
        if (stalk) Frame{m, goods}.rod({0, 0, r * tall * .72f}, {r * .12f, 0, r * tall * 1.16f}, r * .05f, stem, 5);
        p.meshes.push_back(std::move(m));
        return {repeat(std::move(p)), {r, r, r * tall}, roll};
    }
    Crop head(Seed key) {
        Prototype p;
        p.name = "Leaf lettuce";
        Mesh m;
        m.default_material = lettuce;
        m.default_part = goods;
        for (int i = 0; i < 22; i++) {
            Rng r(key.child(i));
            float a = 2.4f * i, open = .25f + .75f * i / 22, len = .085f + .055f * open, shift = r.uniform() * 9;
            auto l = grid(10, 6, lettuce, goods, [&](float u, float v, SurfaceAttrs& s) {
                float side = 2 * u - 1, w = .055f * std::sqrt(v) * (1 - .25f * v), edge = std::abs(side) * v + smoothstep(.75f, 1, v);
                float ruffle = .013f * edge * std::sin(16 * side + shift) * (1 + open), lean = open * 1.25f * v;
                s.color_jitter = clampf(.9f * edge - .6f, -1, 1);
                return Vec3{side * w, len * std::sin(lean) * v + .010f + ruffle * .5f, len * v * std::cos(lean) + ruffle};
            });
            append_mesh(m, l, Mat4::rotation_z(a));
        }
        m.double_sided = true;
        p.meshes.push_back(std::move(m));
        return {repeat(std::move(p)), {.085f, .085f, .055f}, 0};
    }
    Crop bunch(MaterialId root) {
        Prototype p;
        p.name = "Bunched carrots";
        Mesh m;
        CurveSet tops;
        tops.name = "Carrot tops";
        tops.material = stem;
        tops.part = goods;
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("carrot", i));
            float x = (i % 4 - 1.5f) * .026f, z = i / 4 * .023f, yaw = r.range(-.13f, .13f), len = r.range(.13f, .18f);
            append_mesh(m, grid(12, 10, root, goods, [&](float u, float v, SurfaceAttrs& a) {
                float b = kTwoPi * u, rr = .0145f * std::pow(1 - v, .55f) * smoothstep(-.06f, .06f, v) * (1 + .05f * std::sin(v * 60));
                a.color_jitter = .3f * std::sin(v * 60);
                return Vec3{rr * std::cos(b), v * len, rr * std::sin(b)};
            }), at(x, 0, z) * Mat4::rotation_z(yaw), r.range(-.3f, .3f));
            for (int j = 0; j < 16; j++) {
                float dx = r.range(-.06f, .06f), dz = r.range(.0f, .05f), l = r.range(.10f, .19f);
                tops.add_strand({{x, 0, z}, {x + dx * .4f, -.5f * l, z + dz}, {x + dx, -l, z + dz * .4f}}, {.0016f, .0024f, .0012f}, r.range(-.6f, .6f));
            }
        }
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(tops));
        return {repeat(std::move(p)), {.056f, .11f, .024f}, .001f};
    }

    // Fill a crate with a raked heap. Pieces settle on a jittered hexagonal lattice.
    void fill(const Mat4& xf, const Crop& c, Seed key, Vec3 inner, float base) {
        float dx = 2 * c.size.x * .96f, dy = 2 * c.size.y * .90f;
        int nx = std::max(1, int(inner.x / dx)), ny = std::max(1, int(inner.y / dy));
        for (int layer = 0; layer < 2; layer++)
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    Rng r(key.child("piece", layer * 4096 + j * 64 + i));
                    float x = (i + .5f + .5f * ((j + layer) & 1) - .5f * nx - .25f) * inner.x / nx + r.range(-.12f, .12f) * dx;
                    float y = (j + .5f + .45f * layer - .5f * ny) * inner.y / ny + r.range(-.12f, .12f) * dy;
                    x = std::clamp(x, -inner.x / 2 + c.size.x * .8f, std::max(-inner.x / 2 + c.size.x * .8f, inner.x / 2 - c.size.x * .8f));
                    y = std::clamp(y, -inner.y / 2 + c.size.y * .7f, std::max(-inner.y / 2 + c.size.y * .7f, inner.y / 2 - c.size.y * .7f));
                    float crown = 1 - sq(2 * x / inner.x) * .6f - sq(2 * y / inner.y) * .6f;
                    if (layer && (crown < .40f || r.chance(.10f))) continue;
                    float k = r.range(.88f, 1.09f), z = base + c.size.z * (.5f + 1.15f * layer) + .018f * crown + r.range(-.004f, .004f);
                    float yaw = c.roll > .01f ? r.uniform() * kTwoPi : r.range(-.15f, .15f), roll = r.range(-c.roll, c.roll), tone = r.range(.72f, 1.2f), hue = r.range(.84f, 1.2f);
                    InstanceState st;
                    st.tint_scale = c.tint * Vec3{tone, tone * hue, tone};
                    out.instances[c.id].add(xf * at(x, y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale(k), st);
                }
    }
    void stocked(const Mat4& xf, const Crop* c, Seed key) {
        Rng r(key);
        InstanceState st;
        float tone = r.range(.72f, 1.18f);
        st.tint_scale = {tone, tone * .99f, tone * r.range(.86f, 1.05f)};
        out.instances[box_id].add(xf, st);
        if (c) fill(xf, *c, key.child("fill"), {bin.x - .045f, bin.y - .02f, bin.z}, bin.z - .062f);
    }

    void ticket(const Mat4& xf, std::string_view price) {
        Canvas c(96, 64, {.60f, .57f, .47f});
        c.rect({3, 3}, {93, 61}, {.045f, .05f, .045f}, 5);
        c.centered(15, 34, price, {.68f, .67f, .60f}, .12f);
        auto f = group("Price ticket", board, xf);
        f.box({0, -.0025f, .055f}, {.104f, .003f, .071f}, crateWood, .001f);
        f.rod({0, -.004f, -.06f}, {0, -.004f, .03f}, .0022f, steel, 6);
        print(f.offset(0, .0002f, .055f), .098f, .065f, c);
    }

    void produce_stall(int id, Mat4 xf, const std::vector<Crop>& crops, const std::vector<const char*>& prices, bool dressed) {
        Seed key = seed.child("display", id);
        auto t = group("Produce table", table, xf * at(0, .93f, 0));
        constexpr float w = 2.52f, d = .87f;
        trestle(t, w, d, key.child("table"));
        if (dressed) drape(t.as(cloth), w, d, .56f, linen, gingham, key.child("cloth"));
        else {
            drape(t.as(cloth), w * .985f, d * .35f, .20f, burlap, burlap, key.child("runner"));
        }
        // Two raked rows, the rear one packed up on empty crates.
        size_t k = 0;
        for (int row = 0; row < 2; row++)
            for (int i = 0; i < 5; i++, k++) {
                Rng r(key.child("bin", row * 8 + i));
                float x = (2 - i) * .492f + r.range(-.008f, .008f), y = row ? -.20f : .215f, yaw = r.range(-.03f, .03f);
                float z = tableZ + (row ? .175f : .040f), rake = .24f;
                Mat4 b = xf * at(x, .93f + y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_x(-rake);
                stocked(b, &crops[k % crops.size()], key.child("stock", row * 8 + i));
                if (row) stocked(xf * at(x, .93f + y - .03f, tableZ + .006f), nullptr, key.child("riser", i));
                else t.box({x, y - .13f, tableZ + .03f}, {.42f, .045f, .05f}, crateWood, .003f);
                if (i % 2 == row) ticket(b * at(.12f, bin.y / 2 - .02f, .185f) * Mat4::rotation_x(.10f), prices[k % prices.size()]);
            }
        // Reserve stock stands behind the table.
        auto s = group("Service table", table, xf * at(-.35f * (id % 2 ? -1 : 1), -.98f, 0));
        trestle(s, 1.7f, .58f, key.child("service"));
        for (int i = 0; i < 3; i++) {
            Rng r(key.child("reserve", i));
            float yaw = r.range(-.12f, .12f);
            stocked(s.xf * at((i - 1) * .52f, 0, tableZ + .002f) * Mat4::rotation_z(yaw), &crops[(i * 3 + 1) % crops.size()], key.child("reserve stock", i));
            if (i != 1) stocked(s.xf * at((i - 1) * .52f, .01f, tableZ + .002f + bin.z + .055f) * Mat4::rotation_z(yaw + .06f), &crops[(i * 2 + 2) % crops.size()], key.child("upper stock", i));
        }
    }

    void flowers(int id, Mat4 xf) {
        Seed key = seed.child("florist", id);
        auto t = group("Florist table", table, xf * at(0, .80f, 0));
        trestle(t, 2.46f, .74f, key.child("table"));
        drape(t.as(cloth), 2.46f, .74f, .60f, cream, cream, key.child("cloth"));
        // Petals overlap in whorls around a domed centre.
        std::array<size_t, 3> heads;
        MaterialId eye = finish(dark, "disc_floret", {.30f, .15f, .018f}, .42f, .9f);
        for (int s = 0; s < 3; s++) {
            Prototype p;
            p.name = s == 0 ? "Daisy head" : s == 1 ? "Dahlia head" : "Rose head";
            Mesh m;
            m.double_sided = true;
            int whorls = s == 0 ? 2 : 5, petals = s == 0 ? 11 : 9;
            for (int j = 0; j < whorls; j++)
                for (int i = 0; i < petals; i++) {
                    float lift = s == 0 ? .12f + .16f * j : lerpf(.15f, 1.32f, float(j) / (whorls - 1)), len = s == 0 ? .036f : .036f * (1 - .13f * j);
                    float w = s == 0 ? .0075f : .0105f;
                    append_mesh(m, grid(2, 4, petal, blooms, [&](float u, float v, SurfaceAttrs& a) {
                        float e = (2 * u - 1) * w * std::sin(kPi * std::min(.93f, .16f + .8f * v)), bend = lift + (s == 2 ? .5f : -.35f) * v;
                        a.color_jitter = clampf(.8f * v - .5f, -1, 1);
                        a.ao = .55f + .45f * v;
                        return Vec3{e, .004f + len * v * std::cos(bend), len * v * std::sin(bend) + 14 * e * e};
                    }), Mat4::rotation_z(kTwoPi * (i + .5f * (j & 1)) / petals));
                }
            if (s == 0) append_mesh(m, geom_ops::make_displaced_rock(key.child("eye"), {.0105f, .0105f, .006f}, {.subdivisions = 1, .fracture_planes = 0, .material = eye, .part = blooms}));
            p.meshes.push_back(std::move(m));
            heads[s] = repeat(std::move(p));
        }
        const std::array<Vec3, 8> dye{Vec3{1.f, .66f, .055f}, {.92f, .16f, .30f}, {.98f, .96f, .92f}, {.86f, .30f, .045f}, {.46f, .13f, .62f}, {.70f, .035f, .05f}, {.98f, .55f, .50f}, {.30f, .28f, .80f}};
        auto pail = group("Flower pails", blooms, xf);
        CurveSet stems;
        stems.name = "Cut stems";
        stems.material = stem;
        stems.part = blooms;
        auto bucket = [&](Vec3 p, float k, int n) {
            auto b = pail.local(at(p.x, p.y, p.z) * Mat4::scale(k));
            Mesh wall = grid(36, 6, steel, blooms, [&](float u, float v, SurfaceAttrs& a) {
                float c = kTwoPi * u, r = lerpf(.088f, .122f, v) + .0022f * std::sin(v * 40);
                a.wear = wear * .6f * (1 - v);
                return Vec3{r * std::cos(c), r * std::sin(c), .27f * v};
            });
            wall.double_sided = true;
            append_mesh(b.m, wall, b.xf);
            b.ring({0, 0, .262f}, .127f, .007f, .011f, steel, 36);
            b.rod({0, 0, .001f}, {0, 0, .005f}, .088f, steel, 36);
            b.rod({0, 0, .20f}, {0, 0, .204f}, .112f, rubber, 30);
            Rng r(key.child("bucket", n));
            Vec3 color = dye[n % dye.size()];
            int style = n % 3;
            for (int i = 0; i < 40; i++) {
                Vec2 d = r.disk();
                float h = r.range(.40f, .56f) * (1 - .25f * dot(d, d)), size = r.range(.82f, 1.25f) * k, tone = r.range(.72f, 1.15f), spin = r.uniform() * kTwoPi;
                Vec3 foot = Vec3{p.x, p.y, p.z} + Vec3{d.x * .05f, d.y * .05f, .20f} * k, tip = Vec3{p.x, p.y, p.z} + Vec3{d.x * .235f, d.y * .235f, h} * k;
                Vec3 mid = lerp(foot, tip, .55f) + Vec3{-d.x, -d.y, .25f} * (.05f * k);
                stems.add_strand({xf.transform_point(foot), xf.transform_point(mid), xf.transform_point(tip)}, {.0022f, .0019f, .0015f}, r.range(-.5f, .5f));
                for (int j = 0; j < 4; j++) {
                    Vec3 q = lerp(mid, tip, r.uniform()), e = r.unit_sphere() * (.075f * k);
                    e.z = std::abs(e.z) * .5f;
                    stems.add_strand({xf.transform_point(q), xf.transform_point(q + e * .55f + Z * .012f), xf.transform_point(q + e)}, {.0016f, .0058f, .0006f}, r.range(-.6f, .6f));
                }
                Basis f = Basis::from_normal(normalize(Vec3{d.x * .85f, d.y * .85f + .22f, 1}));
                InstanceState st;
                st.tint_scale = color * tone;
                out.instances[heads[style]].add(xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, tip) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
            }
        };
        int n = 0;
        for (int i = 0; i < 5; i++) bucket({(2 - i) * .44f, .95f - .015f * (i & 1), tableZ + .006f}, .86f, n++);
        for (int i = 0; i < 4; i++) bucket({-.92f + .36f * i, 1.47f + .04f * (i & 1), .001f}, 1.12f, n++);
        for (int i = 0; i < 2; i++) bucket({1.02f + .08f * i, 1.50f - .37f * i, .001f}, 1.18f, n++);
        out.curves.push_back(std::move(stems));
        // Honey jars fill the back edge of the table.
        Prototype jar;
        jar.name = "Honey jar";
        Mesh m;
        Frame j{m, goods};
        append_mesh(m, grid(8, 9, amber, goods, [&](float u, float v, SurfaceAttrs&) {
            constexpr std::array<Vec2, 10> s{Vec2{.026f, .001f}, {.033f, .005f}, {.036f, .012f}, {.036f, .03f}, {.036f, .05f}, {.036f, .068f}, {.034f, .076f}, {.028f, .083f}, {.026f, .087f}, {.026f, .09f}};
            Vec2 q = s[std::lround(v * 9)];
            float a = kTwoPi * u;
            return Vec3{q.x * std::cos(a), q.x * std::sin(a), q.y};
        }));
        j.rod({0, 0, .089f}, {0, 0, .106f}, .030f, gold, 24);
        j.box({0, .0335f, .040f}, {.030f, .002f, .036f}, linen, .0005f);
        jar.meshes.push_back(std::move(m));
        size_t jars = repeat(std::move(jar));
        for (int row = 0; row < 3; row++)
            for (int i = 0; i < 13 - 2 * row; i++) {
                Rng r(key.child("jar", row * 20 + i));
                float dx = r.range(-.005f, .005f), yaw = r.range(-.4f, .4f), tone = r.range(.65f, 1.3f);
                InstanceState st;
                st.tint_scale = Vec3(tone);
                out.instances[jars].add(xf * at((i - .5f * (12 - 2 * row)) * .083f + dx, .585f, tableZ + .006f + .106f * row) * Mat4::rotation_z(yaw), st);
            }
        ticket(xf * at(-.72f, .62f, tableZ + .07f), "$9");
    }

    void chalkboard(Mat4 xf) {
        auto f = group("A-frame board", board, xf);
        constexpr float w = .62f, h = 1.06f, lean = .19f;
        Vec3 chalk{.60f, .60f, .55f}, warm{.66f, .47f, .13f}, green{.27f, .47f, .22f};
        for (int side : {0, 1}) {
            Canvas c(384, 640, {.024f, .027f, .026f});
            // Wiped ghosts of earlier lettering.
            for (int y = 0; y < c.h; y++)
                for (int x = 0; x < c.w; x++) {
                    float dust = fbm(Vec3{x * .011f + 1.6f * side, y * .004f, 2.f}, 4);
                    c.px[size_t(y) * c.w + x] = Vec4(Vec3{.024f, .027f, .026f} + Vec3(.035f * saturate(dust + .25f)), 1);
                }
            c.centered(34, 62, side ? "OPEN" : "FARM", warm, .10f);
            c.centered(118, 62, side ? "TODAY" : "FRESH", warm, .10f);
            c.line({56, 208}, {328, 203}, 2.4f, chalk);
            const std::array<std::pair<const char*, const char*>, 5> list{std::pair{"APPLES", "$3"}, {"TOMATOES", "$4"}, {"CARROTS", "$2"}, {"LETTUCE", "$3"}, {"HONEY", "$9"}};
            for (int i = 0; i < 5; i++) {
                float y = 240.f + 62 * i;
                c.text({34, y}, 32, list[i].first, chalk, .09f);
                c.text({312, y}, 32, list[i].second, green, .10f);
            }
            for (int i = 0; i < 9; i++) c.line({60.f + 32 * i, 588}, {74.f + 32 * i, 570.f + 6 * (i & 1)}, 2.4f, green);
            auto a = f.local(Mat4::rotation_z(side ? kPi : 0) * at(0, .5f * h * std::sin(lean) * 2, 0) * Mat4::rotation_x(lean));
            a.box({0, 0, h / 2 + .03f}, {w - .05f, .012f, h - .11f}, slate, .001f);
            print(a.offset(0, .0075f, h / 2 + .045f), w - .075f, h - .15f, c.reduced(2));
            for (float s : {-1.f, 1.f}) a.box({s * (w / 2 - .022f), 0, h / 2}, {.044f, .024f, h}, stained, .004f);
            for (float z : {.10f, h - .024f}) a.box({0, .001f, z}, {w - .088f, .022f, .048f}, stained, .004f);
        }
        for (float s : {-1.f, 1.f}) {
            f.rod({s * .20f, -.03f, h * .982f}, {s * .20f, .03f, h * .982f}, .007f, steel, 10);
            f.box({s * (w / 2 - .022f), 0, .36f}, {.003f, .27f, .014f}, steel);
        }
    }

    void equipment(Mat4 xf, Mat4 aside) {
        auto f = group("Cooler and scale", kit, xf);
        f.box({}, {.62f, .37f, .32f}, cooler, .035f);
        f.box({0, 0, .185f}, {.64f, .39f, .065f}, white, .022f);
        for (float s : {-1.f, 1.f}) f.tube({{s * .315f, -.09f, .06f}, {s * .345f, -.07f, .10f}, {s * .345f, .07f, .10f}, {s * .315f, .09f, .06f}}, .009f, white, 10);
        f.box({0, .188f, .11f}, {.05f, .014f, .075f}, rubber, .004f);
        // Folding chair with a slack canvas seat.
        auto c = group("Folding chair", kit, aside);
        for (float s : {-1.f, 1.f}) {
            c.tube({{s * .22f, .22f, .012f}, {s * .22f, .02f, .36f}, {s * .22f, -.17f, .82f}}, .011f, steel, 10);
            c.tube({{s * .20f, -.24f, .012f}, {s * .20f, -.02f, .28f}, {s * .20f, .19f, .45f}}, .011f, steel, 10);
        }
        for (float y : {.19f, -.02f}) c.rod({-.22f, y, y > 0 ? .45f : .44f}, {.22f, y, y > 0 ? .45f : .44f}, .010f, steel);
        auto seat = grid(12, 10, forest, kit, [&](float u, float v, SurfaceAttrs&) {
            return Vec3{(2 * u - 1) * .21f, lerpf(-.12f, .21f, v), .458f - .022f * std::sin(kPi * v)};
        });
        auto rest = grid(12, 6, forest, kit, [&](float u, float v, SurfaceAttrs&) {
            return Vec3{(1 - 2 * u) * .22f, lerpf(-.112f, -.165f, v) - .025f * std::sin(kPi * u), lerpf(.60f, .81f, v)};
        });
        for (auto* m : {&seat, &rest}) {
            m->double_sided = true;
            append_mesh(c.m, *m, c.xf);
        }
    }

    void hanging_scale(Mat4 xf) {
        auto f = group("Hanging scale", kit, xf);
        f.rod({0, 0, -.10f}, {0, 0, 0}, .003f, steel, 6);
        f.local(at(0, -.028f, -.21f) * Mat4::rotation_x(-kHalfPi)).rod({}, {0, 0, .056f}, .105f, forestPaint, 36);
        f.local(at(0, .028f, -.21f) * Mat4::rotation_x(-kHalfPi)).rod({}, {0, 0, .002f}, .092f, white, 36);
        for (int i = 0; i < 24; i++) {
            auto d = f.local(at(0, .0305f, -.21f) * Mat4::rotation_y(kTwoPi * i / 24));
            d.box({0, 0, i % 6 ? .080f : .075f}, {.0022f, .001f, i % 6 ? .010f : .020f}, rubber);
        }
        f.local(at(0, .032f, -.21f) * Mat4::rotation_y(.4f)).box({0, 0, .03f}, {.004f, .0015f, .085f}, redPaint);
        auto pan = grid(36, 6, steel, kit, [&](float u, float v, SurfaceAttrs&) {
            float a = kTwoPi * u, r = .004f + .15f * v;
            return Vec3{r * std::cos(a), r * std::sin(a), -.68f + .055f * v * v};
        });
        pan.double_sided = true;
        append_mesh(f.m, pan, f.xf);
        for (int i = 0; i < 3; i++) {
            float a = kTwoPi * i / 3 + .5f;
            f.rod({.152f * std::cos(a), .152f * std::sin(a), -.627f}, {0, 0, -.33f}, .0018f, steel, 6);
        }
    }
    MaterialId forestPaint = finish(dark, "green_enamel", {.022f, .085f, .05f}, .09f, .3f, .4f);
    MaterialId redPaint = finish(dark, "red_enamel", {.42f, .03f, .018f}, .45f, .35f, .3f);

    void lot() {
        float ex = half + .55f, y0 = -2.05f, y1 = 2.55f;
        auto f = group("Asphalt lot", ground);
        f.box({0, .5f * (y0 + y1), -.045f}, {2 * ex, y1 - y0, .098f}, asphalt, .003f);
        append_mesh(f.m, grid(int(ex * 34), 78, asphalt, ground, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p{lerpf(-ex, ex, u), lerpf(y0, y1, v), .0052f};
            float n = fbm(phase + p * 1.5f, 4), spill = smoothstep(.28f, .52f, gradient_noise(phase + p * 1.1f));
            a.color_jitter = clampf(.8f * n - .6f * spill * wear, -1, 1);
            a.moisture = saturate(spill * (.15f + .6f * env.moisture));
            return p;
        }), f.xf);
        auto s = f.as(stripe);
        int bays = int(std::lround(2 * ex / 2.7f));
        for (int i = 0; i <= bays; i++) {
            float x = lerpf(-ex + .2f, ex - .2f, float(i) / bays);
            for (int j = 0; j < 58; j++) {
                Rng r(seed.child("stripe", i * 100 + j));
                bool lost = r.chance(.13f * wear);
                float w = r.range(.088f, .102f), tint = r.range(-.9f, .15f), dy = (y1 - y0 - .3f) / 58;
                if (!lost) s.box({x, y0 + .15f + dy * (j + .5f), .0062f}, {w, dy, .0022f}, marking, 0, tint);
            }
        }
        // Trodden leaf, straw and grit.
        std::array<size_t, 3> bits;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .5f);
            Prototype p;
            p.name = "Trodden leaf";
            auto m = grid(5, 7, i == 2 ? lettuce : leaf, litter, [&](float u, float v, SurfaceAttrs&) {
                float e = 2 * u - 1, w = .022f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .7f))), .85f);
                return Vec3{e * w, .060f * (v - .5f), .003f + .010f * curl * (e * e + sq(2 * v - 1))};
            });
            m.double_sided = true;
            p.meshes.push_back(std::move(m));
            bits[i] = repeat(std::move(p));
        }
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        for (int i = 0; i < int(80 + 420 * autumn); i++) {
            Rng r(seed.child("leaf", i));
            float x = r.range(-ex + .1f, ex - .1f), y = r.range(y0 + .1f, y1 - .1f), yaw = r.uniform() * kTwoPi, k = r.range(.5f, 1.15f), tone = r.range(.5f, 1.3f);
            InstanceState st;
            st.tint_scale = {tone, tone * r.range(.85f, 1.5f), tone};
            out.instances[bits[r.chance(.12f) ? 2 : i % 2]].add(at(x, y, .0065f) * Mat4::rotation_z(yaw) * Mat4::scale(k), st);
        }
        CurveSet straw;
        straw.name = "Loose straw";
        straw.material = mat_id(B::DryGrass);
        straw.part = litter;
        for (int i = 0; i < 520; i++) {
            Rng r(seed.child("straw", i));
            float x = r.normal(0, half * .55f), y = r.normal(.9f, .75f), a = r.uniform() * kTwoPi, l = r.range(.02f, .075f);
            if (std::abs(x) > ex - .1f || y < y0 + .1f || y > y1 - .1f) continue;
            Vec3 d{std::cos(a) * l, std::sin(a) * l, .002f};
            straw.add_strand({{x, y, .0075f}, Vec3{x, y, .0085f} + d}, {.0013f, .0010f}, r.range(-.6f, .5f));
        }
        out.curves.push_back(std::move(straw));
        Prototype g;
        g.name = "Grit";
        g.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit"), Vec3(1), {.subdivisions = 1, .material = granite, .part = litter}));
        size_t grit = repeat(std::move(g));
        for (int i = 0; i < 1300; i++) {
            Rng r(seed.child("grain", i));
            float x = r.range(-ex, ex), y = r.range(y0, y1), k = .0018f + .006f * std::pow(r.uniform(), 4.f), yaw = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.35f, 1.1f));
            out.instances[grit].add(at(x, y, .0055f) * Mat4::rotation_z(yaw) * Mat4::scale({k, k * .75f, k * .55f}), st);
        }
    }

    void arcade(const std::vector<Crop>& garden, const std::vector<Crop>& orchard, const Crop& gourd) {
        const std::vector<const char*> prices{"$3", "$4", "$2", "$5"};
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("pitch", i));
            float x = (.5f * (count - 1) - i) * pitch, y = r.range(-.05f, .05f), yaw = r.range(-.014f, .014f);
            Mat4 xf = at(x, y, 0) * Mat4::rotation_z(yaw);
            tent(i, xf);
            if (i % 3 == 0) produce_stall(i, xf, garden, prices, false);
            if (i % 3 == 1) produce_stall(i, xf, orchard, prices, true);
            if (i % 3 == 2) flowers(i, xf);
            if (i % 3 == 0) {
                hanging_scale(xf * at(-1.05f, .62f, eave - .42f));
                for (int j = 0; j < 5; j++) {
                    Rng q(seed.child("pumpkin", i * 10 + j));
                    float px = 1.02f - .31f * j + q.range(-.03f, .03f), py = 1.60f + .05f * (j & 1), spin = q.uniform() * kTwoPi, k = q.range(.82f, 1.2f);
                    out.instances[gourd.id].add(xf * at(px, py, .078f * k) * Mat4::rotation_z(spin) * Mat4::scale(k));
                }
            }
            if (i % 3 == 1)
                for (int j = 0; j < 4; j++) {
                    Rng q(seed.child("empties", i * 10 + j));
                    float turn = q.range(-.09f, .09f);
                    stocked(xf * at(1.12f, -.28f, .004f + .149f * j) * Mat4::rotation_z(kHalfPi + turn), j == 3 ? &orchard[1] : nullptr, seed.child("empty", i * 10 + j));
                }
            if (i % 3 == 2) equipment(xf * at(.72f, -.92f, .165f) * Mat4::rotation_z(.12f), xf * at(-.45f, -.55f, 0) * Mat4::rotation_z(.4f));
        }
        chalkboard(at(-.5f * pitch * std::min(1, count - 1) + .12f, 1.98f, .008f) * Mat4::rotation_z(-.20f));
        prints.name = "Painted signs";
        out.meshes.push_back(std::move(prints));
        CutoutVolume pad;
        pad.center = {0, .25f, 0};
        pad.half_extents = {half + 1.2f, 4.6f, 1};
        pad.blend_width = 1.8f;
        pad.surface_material = asphalt;
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 38;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = asphalt;
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 7;
        hint.preferred_target_z = 1.35f;
        out.estimated_mass_kg = count * 410.;
    }

    // --- Informal pitches: poles, tarps and salvaged sheets on bare earth
    const std::string style = params.get_string("style", "");
    const bool informal = style == "informal" || style == "earth" || (style != "paved" && params.get_float("site_context", 1) < .5f);
    Seed look = params.scalars.contains("facade_seed") ? Seed::from_u64(uint64_t(params.get_float("facade_seed", 0))) : seed.child("facade");
    structgen::MaterialKit materials{out};
    MaterialId polewood = 0, brick = 0, pail = 0, scale_rust = 0; // made on demand

    enum class Shade { Tarp, Sheets, Umbrella };
    enum class Trade { Crates, Piles, Sacks, Clothes, Plastics };

    MaterialId dyed(const char* name, Vec3 rgb) {
        rgb = lerp(rgb, Vec3(luminance(rgb)), .3f * wear); // sun-bleached
        return materials.cloth(name, rgb, .3f + .5f * luminance(rgb), rgb * .3f, .16f);
    }
    template <class Point> void sheeting(Frame f, int nx, int ny, const Cloth& c, Point point) {
        MaterialId main = dyed(c.name, c.rgb);
        auto m = grid(nx, ny, main, f.part, point);
        if (c.bands) {
            MaterialId band = dyed("raffia_band", c.band);
            m.face_materials.assign(m.triangle_count(), main);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++)
                    if (i * c.bands / nx & 1)
                        for (int k : {0, 1}) m.face_materials[2 * (j * nx + i) + k] = band;
        }
        m.double_sided = true;
        append_mesh(f.m, m, f.xf);
    }
    // Cut pole with the taper and bow it grew with.
    void pole(Frame f, Seed key, Vec3 a, Vec3 b, float r) {
        structgen::Frame{f.m, f.part, f.xf}.weathered_timber(key, a, b, Vec2(r), polewood, true, .02f);
    }

    // Front corners first. Every post goes half a metre into the ground.
    struct Booth {
        float w, d, front, back; // plan and the height of the two bars
        float height(float v) const { return lerpf(back, front, v); }
    };
    void posts(Frame f, Seed key, const Booth& b) {
        auto g = f.as(frame);
        for (int i = 0; i < 4; i++) {
            Rng r(key.child("post", i));
            float sx = i & 1 ? 1.f : -1.f, sy = i & 2 ? -1.f : 1.f, top = sy > 0 ? b.front : b.back;
            float lean = r.range(-.05f, .05f), rake = r.range(-.05f, .05f), spare = r.range(.04f, .22f), thick = r.range(.026f, .04f);
            pole(g, key.child("post", i), {sx * b.w / 2 + lean, sy * b.d / 2 + rake, -.5f}, {sx * b.w / 2, sy * b.d / 2, top + spare}, thick);
        }
        for (float sy : {1.f, -1.f}) {
            Rng r(key.child("bar", sy > 0));
            float z = (sy > 0 ? b.front : b.back) - .03f, a = r.range(.1f, .3f), c = r.range(.1f, .3f), tilt = r.range(-.03f, .03f);
            pole(g, key.child("bar", sy > 0), {-b.w / 2 - a, sy * b.d / 2, z - tilt}, {b.w / 2 + c, sy * b.d / 2, z + tilt}, .024f);
            // Lashings of inner tube.
            for (float sx : {-1.f, 1.f}) g.rod({sx * b.w / 2, sy * b.d / 2, z - .055f}, {sx * b.w / 2, sy * b.d / 2, z + .05f}, .047f, rubber, 10);
        }
    }

    void tarp_roof(Frame f, Seed key, const Booth& b, const Cloth& c) {
        Rng r(key.child("tarp"));
        float side = r.range(.12f, .38f), flap = r.range(.18f, .55f), tail = r.range(.1f, .35f), sag = r.range(.07f, .2f) + .15f * env.snow_load, slip = r.range(-.12f, .12f);
        Vec3 shift = r.unit_sphere() * 17;
        // Run over both bars, measured along the cloth, with free edges at the front and the back.
        float run = b.d + flap + tail;
        auto cover = [=, this](float u, float v, float lift) {
            float x = (2 * u - 1) * (b.w / 2 + side) + slip, along = v * run - tail, y = clampf(along, 0, b.d) / b.d;
            float over = std::max(along - b.d, 0.f), under = std::max(-along, 0.f), across = saturate((b.w / 2 + side - std::abs(x - slip)) / b.w * 2);
            float belly = 4 * y * (1 - y) * std::sin(kPi * saturate(x / b.w + .5f));
            Vec3 p{x, (y - .5f) * b.d + .45f * over - .35f * under, b.height(y) + .02f + lift};
            p.z -= sag * belly + .86f * over + .9f * under + .35f * std::max(0.f, std::abs(x) - b.w / 2);
            Vec3 q = shift + Vec3{x, along, 0};
            p.z += .018f * gradient_noise(q * 2.6f) + .008f * gradient_noise(q * Vec3{9, 3, 1});
            p.y += (over + under) * (.12f * std::sin(6.5f * x + shift.x) + .3f * gradient_noise(q * 1.7f)) * (1 + 2 * env.wind_damage);
            p.z += over * .22f * gradient_noise(shift + Vec3{x * 3.1f, 4, 0}) + .02f * (1 - across);
            return p;
        };
        sheeting(f, 66, 48, c, [&](float u, float v, SurfaceAttrs& a) {
            a.color_jitter = clampf(.8f * fbm(shift + Vec3{u * 3, v * 3, 0}, 4), -1, 1);
            a.wear = wear * saturate(.35f + fbm(shift + Vec3{v * 5, u * 5, 3}, 3));
            return cover(u, v, 0);
        });
        // A second-hand sheet stays patched.
        if (r.chance(.45f)) {
            Vec2 at{r.range(.12f, .6f), r.range(.2f, .55f)}, size{r.range(.16f, .3f), r.range(.14f, .3f)};
            const Cloth& other = cloths[r.range_int(0, int(cloths.size()) - 1)];
            sheeting(f, 14, 12, {other.name, other.rgb, other.band, 0}, [&](float u, float v, SurfaceAttrs&) { return cover(at.x + size.x * u, at.y + size.y * v, .008f); });
        }
        // Guys run back and sideways, clear of the customers.
        auto g = f.as(frame);
        for (float s : {-1.f, 1.f}) {
            Rng q(key.child("guy", s > 0));
            Vec3 peg{s * (b.w / 2 + q.range(.12f, .3f)), -b.d / 2 - q.range(.5f, .9f), .02f};
            g.rod({s * b.w / 2, -b.d / 2, b.back}, peg, .004f, burlap, 6);
            g.rod(peg - Vec3{0, -.06f, .22f}, peg + Vec3{0, -.03f, .09f}, .011f, steel, 7);
        }
    }

    void sheet_roof(Frame f, Seed key, const Booth& b) {
        const float over = .32f, run = std::hypot(b.d + 2 * over, (b.front - b.back) * (1 + 2 * over / b.d)), pitch_x = .78f;
        const float slope = std::atan2(b.front - b.back, b.d);
        int n = std::max(2, int(std::ceil((b.w + .3f) / pitch_x)));
        auto deck = f.local(at(0, 0, (b.front + b.back) / 2 + .02f) * Mat4::rotation_x(slope)).as(canopy);
        for (float x : {-.5f, 0.f, .5f}) pole(deck.as(frame), key.child("rafter", int(2 * x) + 1), {x * b.w, -run / 2 + .08f, 0}, {x * b.w, run / 2 - .08f, 0}, .021f);
        for (int i = 0; i < n; i++) {
            Seed id = key.child("roof sheet", i);
            Rng r(id);
            // Corrugated stock takes the first ten places of the palette.
            auto& stock = structgen::sheet_finishes()[r.chance(.62f) ? r.range_int(0, 2) : r.range_int(3, 9)];
            float yaw = r.range(-.035f, .035f), dy = r.range(-.12f, .12f), tint = r.range(-.4f, .4f);
            auto at_sheet = deck.offset((i + .5f - .5f * n) * pitch_x, dy, .035f + .009f * (i & 1)).local(Mat4::rotation_z(yaw));
            structgen::Frame{at_sheet.m, at_sheet.part, at_sheet.xf}.corrugated_sheet(id, .84f, run, materials.sheet(stock), scale_rust,
                                                                                   {.curl = .02f, .rust = stock.rust + .25f * wear, .samples_per_wave = 6}, tint);
            // Loose bricks hold it down.
            float weight = r.range(-.35f, .35f), fired = r.range(-.5f, .5f);
            if (r.chance(.6f)) deck.box({(i + .5f - .5f * n) * pitch_x, weight * run, .085f}, {.22f, .11f, .07f}, brick, .006f, fired);
        }
    }

    void umbrella(Frame f, Seed key, const Cloth& c, const Cloth& other) {
        Rng r(key.child("umbrella"));
        float radius = r.range(1.25f, 1.5f), top = r.range(2.3f, 2.5f), rise = r.range(.38f, .52f), lean = r.range(-.09f, .09f), nod = r.range(-.1f, .04f);
        MaterialId a = dyed(c.name, c.rgb), b = dyed(other.name, other.rgb);
        auto g = f.offset(0, -.1f, 0).local(Mat4::rotation_y(lean) * Mat4::rotation_x(nod));
        g.as(frame).rod({0, 0, -.5f}, {0, 0, top}, .019f, steel, 12);
        g.as(frame).rod({0, 0, 0}, {0, 0, .24f}, .17f, pail, 20); // set in a paint can of concrete
        constexpr int panels = 8, per = 8;
        auto rim = [](float turn) { return std::abs(std::cos(turn * panels / 2)); };
        auto m = grid(panels * per, 9, a, canopy, [&](float u, float v, SurfaceAttrs& s) {
            float t = kTwoPi * u, rr = radius * v * (1 - .05f * (1 - rim(t)));
            s.color_jitter = .4f * gradient_noise(phase + Vec3{std::cos(t) * 3, std::sin(t) * 3, v});
            s.wear = wear * .5f * v;
            return Vec3{rr * std::cos(t), rr * std::sin(t), top - rise * std::pow(v, 1.5f) - .06f * v * v * (1 - rim(t))};
        });
        m.face_materials.assign(m.triangle_count(), a);
        for (int j = 0; j < 9; j++)
            for (int i = 0; i < panels * per; i++)
                if (i / per & 1)
                    for (int k : {0, 1}) m.face_materials[2 * (j * panels * per + i) + k] = b;
        m.double_sided = true;
        append_mesh(g.m, m, g.as(canopy).xf);
        // Hanging fringe between the rib tips.
        auto fringe = grid(panels * per, 2, a, canopy, [&](float u, float v, SurfaceAttrs&) {
            float t = kTwoPi * u, rr = radius * (1 - .05f * (1 - rim(t))) + .01f * v;
            return Vec3{rr * std::cos(t), rr * std::sin(t), top - rise - .06f * (1 - rim(t)) - .11f * v};
        });
        fringe.double_sided = true;
        append_mesh(g.m, fringe, g.xf);
        for (int i = 0; i < panels; i++) {
            Vec3 out{std::cos(kTwoPi * i / panels), std::sin(kTwoPi * i / panels), 0};
            g.as(frame).rod(out * (.52f * radius) + Z * (top - .52f * rise), out * (.02f) + Z * (top - .62f), .004f, steel, 6);
            g.as(frame).rod(Z * (top - .02f), out * (.99f * radius) + Z * (top - rise - .012f), .0035f, steel, 6);
        }
    }

    // Cloth tied to a bar, gathered and open at the foot. X runs along the bar.
    void hanging(Frame f, Seed key, float w, float top, float foot, const Cloth& c) {
        Rng r(key);
        float waves = r.range(9, 17), shift = r.uniform() * 9, gather = r.range(.012f, .035f), skew = r.range(-.12f, .12f);
        sheeting(f, 70, 18, c, [&](float u, float v, SurfaceAttrs& a) {
            float x = (2 * u - 1) * w / 2, fall = 1 - v, fold = gather * std::sin(waves * x + shift + 1.3f * std::sin(2.3f * x));
            a.color_jitter = clampf(8 * fold + .5f * fbm(phase + Vec3{x, v * 2, shift}, 3), -1, 1);
            a.wear = wear * smoothstep(.55f, 1, fall);
            float low = foot + skew * (u - .5f) + .05f * gradient_noise(phase + Vec3{x * 2, shift, 1});
            return Vec3{x, fold * (.3f + fall) + .09f * fall * gradient_noise(phase + Vec3{x * .8f, v, shift}), lerpf(low, top - .03f * std::abs(std::sin(5 * x + shift)), v)};
        });
    }

    // Table of whatever boards came to hand, on driven legs.
    void rough_table(Frame f, Seed key, float w, float d, float h) {
        int n = std::max(3, int(std::lround(d / .17f)));
        for (int i = 0; i < n; i++) {
            Rng r(key.child("board", i));
            float tint = r.range(-.8f, .6f), over = r.range(-.09f, .09f), z = r.range(-.006f, .006f), cut = r.range(-.05f, .08f), thick = r.range(.02f, .03f);
            f.box({over, (i + .5f - .5f * n) * d / n, h - .015f + z}, {w + cut, d / n - r.range(.004f, .02f), thick}, i % 3 ? crateWood : pine, .002f, tint);
        }
        for (float sx : {-1.f, 1.f}) {
            pole(f, key.child("rail", sx > 0), {sx * (w / 2 - .16f), -d / 2, h - .055f}, {sx * (w / 2 - .16f), d / 2, h - .055f}, .022f);
            for (float sy : {-1.f, 1.f}) pole(f, key.child("leg", 2 * (sx > 0) + (sy > 0)), {sx * (w / 2 - .12f), sy * (d / 2 - .07f), -.35f}, {sx * (w / 2 - .16f), sy * (d / 2 - .07f), h - .04f}, .026f);
        }
    }
    // Cloth thrown over the boards, or straight on the earth when h is nearly zero.
    void spread(Frame f, Seed key, float w, float d, float h, const Cloth& c) {
        Rng r(key);
        float drop = h > .2f ? r.range(.12f, .42f) : 0, shift = r.uniform() * 9, skew = r.range(-.05f, .05f);
        sheeting(f.as(cloth), 58, 32, c, [&](float u, float v, SurfaceAttrs& a) {
            float x = (2 * u - 1) * (w / 2 + drop), y = (2 * v - 1) * (d / 2 + drop), ex = std::max(0.f, std::abs(x) - w / 2 - .01f), ey = std::max(0.f, std::abs(y) - d / 2 - .01f);
            float down = std::hypot(ex, ey), wave = .02f * std::sin(15 * (x + y) + shift);
            Vec3 p{clampf(x, -w / 2 - .01f, w / 2 + .01f), clampf(y, -d / 2 - .01f, d / 2 + .01f), h + .006f - .95f * down};
            p.x += std::copysign(ex > 0 ? .015f + wave * down * 3 : 0, x) + skew * y;
            p.y += std::copysign(ey > 0 ? .015f + wave * down * 3 : 0, y);
            p.z += (h > .2f ? .003f : .012f) * (1 + gradient_noise(phase + Vec3{x * 5, y * 5, shift}));
            a.color_jitter = .4f * gradient_noise(phase + Vec3{x * 4, y * 4, shift});
            return p;
        });
    }

    // Little pyramids, each sold as one lot.
    void piles(const Mat4& xf, Seed key, const std::vector<Crop>& crops, float w, float d) {
        int columns = std::max(3, int(w / .3f)), rows = std::max(2, int(d / .27f));
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < columns; i++) {
                Rng r(key.child("pile", j * 32 + i));
                const Crop& c = crops[size_t(i * 7 / columns + j) % crops.size()];
                float s = 2.02f * c.size.x, x = ((i + .5f) / columns - .5f) * w + r.range(-.02f, .02f), y = ((j + .5f) / rows - .5f) * d + r.range(-.02f, .02f), turn = r.uniform() * kTwoPi;
                int base = s < .1f ? 3 : 2;
                if (c.size.x > .08f) base = 1;
                if (r.chance(.09f)) continue; // sold
                for (int layer = 0; layer < base; layer++)
                    for (int a = 0; a < (base - layer) * (base - layer); a++) {
                        Rng q(key.child("lot", (j * 32 + i) * 64 + layer * 16 + a));
                        int side = base - layer;
                        Vec3 p{(a % side - .5f * (side - 1)) * s, (a / side - .5f * (side - 1)) * s, c.size.z + layer * .74f * s};
                        InstanceState st;
                        float tone = q.range(.75f, 1.2f), hue = q.range(.86f, 1.18f), yaw = q.uniform() * kTwoPi, k = q.range(.92f, 1.06f);
                        st.tint_scale = c.tint * Vec3{tone, tone * hue, tone};
                        out.instances[c.id].add(xf * at(x, y, 0) * Mat4::rotation_z(turn) * Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(c.roll > .5f ? .3f * yaw : 0) * Mat4::scale(k), st);
                    }
            }
    }

    // Open-mouthed sack with a rolled collar and a heap of grain.
    void sack(Frame f, Seed key, float k, Vec3 grain) {
        Rng r(key);
        float lean = r.range(-.07f, .07f), shift = r.uniform() * 9, tall = r.range(.36f, .52f) * k, wide = r.range(.2f, .25f) * k;
        Vec3 dye = r.chance(.5f) ? Vec3{.27f, .19f, .1f} : Vec3{.5f, .49f, .45f};
        MaterialId weave = materials.cloth(dye.x < .4f ? "jute_sack" : "polypropylene_sack", dye, .5f, dye * .08f, .08f);
        auto g = f.local(Mat4::rotation_x(lean));
        auto skin_of = grid(36, 18, weave, goods, [&](float u, float v, SurfaceAttrs& a) {
            float t = kTwoPi * u, body = v < .82f ? v / .82f : 1, roll = v < .82f ? 0 : (v - .82f) / .18f * kPi;
            float bulge = 1 + .16f * std::sin(kPi * std::pow(body, .7f)) - .08f * body, crease = .03f * gradient_noise(Vec3{std::cos(t) * 2, std::sin(t) * 2, v * 3} + Vec3(shift));
            float rr = wide * (bulge + crease) + .022f * std::sin(roll), z = tall * body + .022f * (std::sin(roll) - 1 + std::cos(roll)) * (v < .82f ? 0 : 1);
            a.color_jitter = clampf(9 * crease, -1, 1);
            a.wear = wear * (1 - body);
            return Vec3{rr * std::cos(t), rr * .92f * std::sin(t), z - .02f};
        });
        skin_of.double_sided = true;
        append_mesh(g.m, skin_of, g.xf);
        MaterialId heap = materials.paint("grain_" + std::to_string(int(grain.x * 900) * 1000 + int(grain.y * 900)), grain, .55f, .85f);
        append_mesh(g.m, grid(28, 10, heap, goods, [&](float u, float v, SurfaceAttrs& a) {
            float t = kTwoPi * u, rr = wide * 1.05f * v;
            Vec3 q{rr * std::cos(t), rr * .92f * std::sin(t), 0};
            a.color_jitter = gradient_noise(q * 120 + Vec3(shift));
            q.z = tall - .05f * k + .12f * k * (1 - v * v) + .004f * gradient_noise(q * 60);
            return q;
        }), g.xf);
    }

    MaterialId moulded(int i) {
        constexpr std::array<Vec3, 7> dyes{Vec3{.03f, .1f, .3f}, {.48f, .3f, .03f}, {.4f, .035f, .03f}, {.045f, .22f, .1f}, {.52f, .52f, .48f}, {.4f, .1f, .2f}, {.05f, .25f, .27f}};
        i %= int(dyes.size());
        return materials.paint("moulded_plastic_" + std::to_string(i), dyes[i], .3f + .5f * dyes[i].x, .42f);
    }
    // Thin turned vessel. `n` of them nest.
    void basins(Frame f, float r, float h, int n, MaterialId id) {
        for (int k = 0; k < n; k++) {
            auto m = grid(32, 7, id, goods, [&](float u, float v, SurfaceAttrs&) {
                float t = kTwoPi * u, rr = v < .3f ? r * .72f * v / .3f : v < .95f ? r * lerpf(.72f, 1, (v - .3f) / .65f) : r * 1.07f, z = v < .3f ? 0 : h * std::min(1.f, (v - .3f) / .65f);
                return Vec3{rr * std::cos(t), rr * std::sin(t), z + .035f * k};
            });
            m.double_sided = true;
            append_mesh(f.m, m, f.as(goods).xf);
        }
    }
    void jerrycan(Frame f, MaterialId id) {
        auto g = f.as(goods);
        g.box({0, 0, .17f}, {.27f, .16f, .33f}, id, .028f);
        for (float s : {-1.f, 1.f}) g.box({s * .07f, 0, .372f}, {.022f, .03f, .06f}, id, .006f);
        g.box({0, 0, .4f}, {.17f, .032f, .024f}, id, .008f);
        g.rod({.1f, 0, .33f}, {.1f, 0, .38f}, .024f, rubber, 14);
    }

    void garments(Frame f, Seed key, float w, float top) {
        int n = std::max(4, int(w / .3f));
        f.as(frame).rod({-w / 2, 0, top}, {w / 2, 0, top}, .003f, burlap, 6);
        for (int i = 0; i < n; i++) {
            Rng r(key.child("garment", i));
            float x = ((i + .5f) / n - .5f) * w, wide = r.range(.19f, .25f), drop = r.range(.5f, .85f), shift = r.uniform() * 9, turn = r.range(-.35f, .35f), hem = r.range(1, 1.35f);
            bool sleeved = r.chance(.6f);
            Vec3 dye{std::pow(r.uniform(), 1.6f) * .45f + .02f, std::pow(r.uniform(), 1.6f) * .35f + .02f, std::pow(r.uniform(), 1.6f) * .4f + .02f};
            auto id = materials.cloth("garment_" + std::to_string(key.value % 1000) + "_" + std::to_string(i), dye, .45f, dye * .15f, .12f);
            auto g = f.offset(x, 0, top).local(Mat4::rotation_z(turn));
            for (float s : {-1.f, 1.f}) {
                auto m = grid(16, 18, id, cloth, [&](float u, float v, SurfaceAttrs& a) {
                    float e = 2 * u - 1, fall = 1 - v, sleeve = sleeved ? smoothstep(.3f, .12f, fall) : 0;
                    float half_w = wide * lerpf(1, hem, fall) * (1 + .55f * sleeve), fold = .018f * std::sin(9 * e + shift) * fall;
                    a.color_jitter = clampf(14 * fold, -1, 1);
                    return Vec3{e * half_w, s * (.012f + .035f * fall * (1 - e * e)) + fold, -.05f - drop * fall - .1f * std::abs(e) * (1 + sleeve) * (fall < .3f ? 1 : .4f)};
                });
                m.double_sided = true;
                append_mesh(g.m, m, g.xf);
            }
            g.as(frame).rod({-wide * .8f, 0, -.09f}, {0, 0, -.03f}, .004f, steel, 6);
            g.as(frame).rod({wide * .8f, 0, -.09f}, {0, 0, -.03f}, .004f, steel, 6);
        }
    }

    void informal_stall(int i, const Mat4& xf, const std::vector<Crop>& garden, const std::vector<Crop>& orchard, const Crop& gourd) {
        Seed key = look.child("pitch", i);
        Rng r(key), mix(look.child("mix"));
        // Neighbours follow one shuffled cycle, so that no two in a row match.
        int trade_from = mix.range_int(0, 4), trade_step = mix.range_int(1, 4), shade_from = mix.range_int(0, 3), cloth_from = mix.range_int(0, 8), cloth_step = mix.range_int(0, 1) ? 4 : 2;
        constexpr std::array<Shade, 4> shades{Shade::Tarp, Shade::Sheets, Shade::Tarp, Shade::Umbrella};
        Trade trade = Trade((trade_from + trade_step * i) % 5);
        Shade shade = shades[(shade_from + i) % 4];
        auto cloth_at = [&](int k) -> const Cloth& { return cloths[(cloth_from + cloth_step * i + k) % int(cloths.size())]; };
        Booth b{r.range(1.9f, 2.55f), r.range(1.55f, 2.1f), r.range(2.05f, 2.45f), 0};
        b.back = b.front - r.range(.18f, .5f);
        auto f = group("Pole booth", canopy, xf);
        if (shade == Shade::Umbrella) umbrella(f, key, cloth_at(0), cloth_at(3));
        else {
            posts(f, key, b);
            if (shade == Shade::Tarp) tarp_roof(f, key, b, cloth_at(0));
            else sheet_roof(f, key, b);
            if (r.chance(.7f)) hanging(f.offset(0, -b.d / 2 - .04f, 0), key.child("back cloth"), b.w - .06f, b.back - .05f, r.range(.08f, .75f), cloth_at(1));
            for (float s : {-1.f, 1.f})
                if (r.chance(.34f)) {
                    float wide = b.d * r.range(.45f, .95f), foot = r.range(.1f, 1.1f);
                    hanging(f.offset(s * (b.w / 2 + .03f), -b.d / 2 + wide / 2, 0).local(Mat4::rotation_z(kHalfPi)), key.child("side cloth", s > 0), wide, b.back + .02f, foot, cloth_at(2));
                }
        }

        auto t = group("Goods table", table, xf);
        const std::vector<Crop>& stock = r.chance(.5f) ? garden : orchard;
        const std::vector<const char*> prices{"$3", "$4", "$2", "$5"};
        float w = b.w - r.range(.2f, .45f), d = r.range(.62f, .88f), y = b.d / 2 - d / 2 + r.range(-.05f, .22f);
        // Goods lie on boards, on boards across upturned crates, or on a cloth on the ground.
        int bench = r.range_int(0, 2);
        if (trade == Trade::Sacks || trade == Trade::Clothes) bench = r.range_int(0, 1);
        if (trade == Trade::Crates) bench = 0;
        float h = bench == 0 ? r.range(.58f, .78f) : bench == 1 ? .149f * 3 + .04f : .008f;
        auto top = t.offset(0, y, 0);
        if (bench == 0) rough_table(top, key.child("table"), w, d, h);
        if (bench == 1) {
            for (float s : {-1.f, 1.f})
                for (int k = 0; k < 3; k++) {
                    Rng q(key.child("trestle crate", k + 3 * (s > 0)));
                    float turn = q.range(-.09f, .09f);
                    stocked(top.xf * at(s * (w / 2 - .3f), 0, .004f + .149f * k) * Mat4::rotation_z(kHalfPi + turn), nullptr, key.child("under", k + 3 * (s > 0)));
                }
            for (int k = 0; k < 4; k++) {
                Rng q(key.child("plank", k));
                float tint = q.range(-.7f, .5f), over = q.range(-.1f, .1f), yaw = q.range(-.02f, .02f);
                top.offset(over, (k - 1.5f) * d / 4, h - .014f).local(Mat4::rotation_z(yaw)).box({}, {w, d / 4 - .012f, .027f}, k & 1 ? pine : crateWood, .002f, tint);
            }
        }
        if (bench == 2 || r.chance(.6f)) spread(top, key.child("spread"), bench == 2 ? w + .25f : w, bench == 2 ? d + .3f : d, h, cloth_at(5));
        const Mat4 on = top.xf * at(0, 0, h + (bench == 2 ? .024f : .016f));
        auto wares = group("Wares", goods, xf);
        switch (trade) {
        case Trade::Crates: {
            int n = std::max(3, int(w / .5f));
            size_t from = size_t(r.range_int(0, 5));
            for (int row = 0; row < 2; row++)
                for (int k = 0; k < n; k++) {
                    Rng q(key.child("crate", row * 8 + k));
                    float turn = q.range(-.06f, .06f), slide = q.range(-.012f, .012f);
                    if (q.chance(.1f)) continue;
                    stocked(on * at(((k + .5f) / n - .5f) * w + slide, row ? -.17f : .19f, row ? .09f : .02f) * Mat4::rotation_z(turn) * Mat4::rotation_x(-.2f), &stock[(from + k + 2 * row) % stock.size()], key.child("crop", row * 8 + k));
                    if (!row && q.chance(.45f)) ticket(on * at(((k + .5f) / n - .5f) * w, .33f, .2f), prices[k % 4]);
                }
            break;
        }
        case Trade::Piles:
            piles(on, key.child("piles"), stock, w - .12f, d - .08f);
            for (int k = 0; k < 4; k++) {
                Rng q(key.child("gourd", k));
                float turn = q.uniform() * kTwoPi, size = q.range(.7f, 1.2f), slide = q.range(-.06f, .06f);
                if (q.chance(.6f)) out.instances[gourd.id].add(xf * at(-w / 2 + .3f + .33f * k + slide, y + d / 2 + .24f, .08f * size) * Mat4::rotation_z(turn) * Mat4::scale(size));
            }
            break;
        case Trade::Sacks: {
            constexpr std::array<Vec3, 7> grains{Vec3{.52f, .48f, .38f}, {.4f, .24f, .07f}, {.2f, .06f, .035f}, {.36f, .05f, .02f}, {.3f, .22f, .13f}, {.08f, .055f, .04f}, {.4f, .33f, .08f}};
            int from = r.range_int(0, 6), n = std::max(4, int(b.w / .46f));
            for (int k = 0; k < n; k++) {
                Rng q(key.child("sack at", k));
                float dx = q.range(-.03f, .03f), dy = q.range(-.06f, .06f), size = q.range(.85f, 1.08f);
                sack(wares.offset(((k + .5f) / n - .5f) * (b.w - .1f) + dx, y + d / 2 + .3f + dy, 0), key.child("sack", k), size, grains[(from + k) % 7]);
            }
            for (int k = 0; k < std::max(3, int(w / .38f)); k++) {
                float x = -w / 2 + .22f + .38f * k;
                basins(Frame{wares.m, goods, on * at(x, .05f, 0)}, .15f, .09f, 1, k & 1 ? steel : moulded(from + k));
                fill(on * at(x, .05f, 0), stock[(from + k) % stock.size()], key.child("bowl", k), {.18f, .18f, .1f}, .03f);
            }
            break;
        }
        case Trade::Clothes: {
            if (shade != Shade::Umbrella) garments(wares.offset(0, b.d / 2 + .05f, 0), key.child("line"), b.w - .15f, b.front - .12f);
            else {
                for (float s : {-1.f, 1.f}) pole(wares.as(frame), key.child("rail post", s > 0), {s * (w / 2 - .05f), y - d / 2 - .15f, -.45f}, {s * (w / 2 - .05f), y - d / 2 - .15f, 1.72f}, .02f);
                garments(wares.offset(0, y - d / 2 - .15f, 0), key.child("line"), w - .1f, 1.66f);
            }
            int n = std::max(4, int(w / .34f));
            for (int k = 0; k < 2 * n; k++) {
                Rng q(key.child("stack", k));
                int folds = q.range_int(3, 8);
                for (int j = 0; j < folds; j++) {
                    float tint = q.range(-.4f, .4f), yaw = q.range(-.09f, .09f);
                    auto dye = moulded(q.range_int(0, 6));
                    Frame{wares.m, cloth, on * at(((k % n + .5f) / n - .5f) * w, k < n ? .18f : -.17f, .018f + .03f * j) * Mat4::rotation_z(yaw)}.box({}, {.26f, .24f, .027f}, dye, .011f, tint);
                }
            }
            break;
        }
        case Trade::Plastics: {
            int from = r.range_int(0, 6), n = std::max(4, int(w / .42f));
            for (int k = 0; k < n; k++) {
                Rng q(key.child("basin", k));
                int nest = q.range_int(2, 7);
                float rad = q.range(.15f, .2f), yaw = q.range(-.2f, .2f), x = ((k + .5f) / n - .5f) * w;
                basins({wares.m, goods, on * at(x, -.12f, 0)}, rad, .12f, nest, moulded(from + k));
                if (q.chance(.75f)) basins({wares.m, goods, on * at(x + .02f, .22f, 0)}, .09f, .1f, q.range_int(2, 6), moulded(from + 3 * k + 1));
                if (q.chance(.7f)) jerrycan(wares.offset(x, y + d / 2 + .2f, .002f).local(Mat4::rotation_z(yaw)), moulded(from + k + (k & 1)));
            }
            if (shade != Shade::Umbrella)
                for (int k = 0; k < 3; k++) basins(wares.offset((k - 1) * .5f, b.d / 2, b.front - .42f).local(Mat4::rotation_x(1.25f)), .16f, .1f, 1, moulded(from + 2 * k));
            break;
        }
        }

        // Behind the counter: a seat, a water can and reserve stock.
        float seat = r.range(-.5f, .5f);
        if (r.chance(.5f)) stocked(xf * at(seat, -b.d / 4, .15f) * Mat4::rotation_x(kPi), nullptr, key.child("seat"));
        else basins(wares.offset(seat, -b.d / 4, .3f).local(Mat4::rotation_x(kPi)), .17f, .3f, 1, moulded(r.range_int(0, 6)));
        jerrycan(wares.offset(b.w / 2 - .3f, -b.d / 2 + .25f, .002f).local(Mat4::rotation_z(r.range(-.6f, .6f))), moulded(1));
        for (int k = 0, n = r.range_int(1, 4); k < n; k++) {
            Rng q(key.child("reserve", k));
            float turn = q.range(-.1f, .1f);
            stocked(xf * at(-b.w / 2 + .35f, -b.d / 2 + .3f, .004f + .149f * k) * Mat4::rotation_z(turn), k == n - 1 ? &stock[k % stock.size()] : nullptr, key.child("reserve crop", k));
        }
        // Trodden straw and stalks.
        CurveSet straw;
        straw.name = "Trodden straw";
        straw.material = mat_id(B::DryGrass);
        straw.part = litter;
        for (int k = 0; k < 90; k++) {
            Rng q(key.child("straw", k));
            float x = q.normal(0, .6f), sy = q.normal(.2f, .7f), a = q.uniform() * kTwoPi, l = q.range(.03f, .1f), tint = q.range(-.6f, .5f);
            Vec3 p{x, sy, .006f}, dir{std::cos(a) * l, std::sin(a) * l, .003f};
            straw.add_strand({xf.transform_point(p), xf.transform_point(p + dir)}, {.0014f, .001f}, tint);
        }
        out.curves.push_back(std::move(straw));
    }

    void bazaar(const std::vector<Crop>& garden, const std::vector<Crop>& orchard, const Crop& gourd) {
        polewood = materials.finish(B::WeatheredTimber, "cut_pole", {.21f, .165f, .115f}, .36f, .86f);
        brick = materials.finish(B::WeatheredRedBrick, "loose_brick", {.25f, .095f, .055f}, .33f, .9f);
        pail = materials.paint("paint_can", {.4f, .4f, .37f}, .44f, .5f);
        scale_rust = materials.finish(B::RustedSteel, "sheet_scale", {.13f, .056f, .027f}, .175f, .87f);
        for (int i = 0; i < count; i++) {
            Rng r(look.child("plot", i));
            float x = (.5f * (count - 1) - i) * pitch + r.range(-.12f, .12f), y = r.range(-.22f, .22f), yaw = r.range(-.07f, .07f);
            informal_stall(i, at(x, y, 0) * Mat4::rotation_z(yaw), garden, orchard, gourd);
        }
        std::erase_if(out.instances, [](auto& g) { return g.transforms.empty(); });
        CutoutVolume pad;
        pad.half_extents = {half + .3f, 1.9f, 1};
        pad.blend_width = 1.6f;
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 30;
        hint.slope_deg = .8f;
        hint.relief_amplitude = .1f;
        hint.accent_radius = half + 3;
        hint.accent_material = mat_id(B::SierraSoil);
        hint.preferred_camera_dist = 7;
        hint.preferred_target_z = 1.2f;
        out.estimated_mass_kg = count * 260.;
    }

    void build() {
        out.meshes.reserve(96); // Frames hold references into this list.
        if (!informal) sandbags();
        crates();
        if (!informal) lot();
        MaterialId apple = skin("red_apple", {.30f, .030f, .020f}, .26f, .45f), russet = skin("green_apple", {.255f, .335f, .055f}, .28f, .4f);
        MaterialId orange = skin("orange_rind", {.58f, .195f, .013f}, .42f, .25f), lemon = skin("lemon_rind", {.62f, .43f, .035f}, .40f, .25f);
        MaterialId tomato = skin("tomato", {.40f, .036f, .015f}, .18f, .55f), potato = skin("potato", {.30f, .195f, .095f}, .85f, 0);
        MaterialId pepper = skin("yellow_pepper", {.56f, .31f, .018f}, .17f, .6f), plum = skin("aubergine", {.030f, .010f, .032f}, .16f, .6f);
        MaterialId squash = skin("pumpkin", {.46f, .155f, .020f}, .50f, .12f), carrot = skin("carrot", {.50f, .145f, .014f}, .52f, .1f);
        std::vector<Crop> orchard{fruit("Apple", apple, .038f, .90f, 5, .05f, .26f, .08f, true, .7f), fruit("Orange", orange, .040f, .95f, 0, 0, .06f, 0, false, 2),
                                  fruit("Green apple", russet, .037f, .92f, 5, .05f, .25f, .08f, true, .7f), fruit("Lemon", lemon, .029f, 1.40f, 0, 0, -.16f, 0, false, 1.6f),
                                  fruit("Plum", plum, .024f, 1.12f, 0, 0, .10f, .05f, false, 1.2f)};
        std::vector<Crop> garden{fruit("Tomato", tomato, .036f, .82f, 6, .05f, .20f, .03f, true, .5f), head(seed.child("lettuce")), bunch(carrot),
                                 fruit("Yellow pepper", pepper, .039f, 1.18f, 4, .17f, .22f, .12f, true, .9f), fruit("Potato", potato, .032f, 1.35f, 3, .06f, 0, .10f, false, 1.6f),
                                 fruit("Aubergine", plum, .038f, 1.75f, 0, 0, .05f, .20f, true, 1.5f)};
        Crop gourd = fruit("Pumpkin", squash, .125f, .74f, 14, .13f, .24f, 0, true, .15f);
        informal ? bazaar(garden, orchard, gourd) : arcade(garden, orchard, gourd);
        geom_ops::populate_surface_attrs(out);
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
    out.asset_name = "street_market_canopy_stall";
    out.category = "structure.urban";
    Market{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("street_market_canopy_stall", "structure.urban",
                    "Row of market stalls: folding-frame canopies on a paved lot, or pole, tarp and sheet-metal booths on bare earth",
                    generate)
