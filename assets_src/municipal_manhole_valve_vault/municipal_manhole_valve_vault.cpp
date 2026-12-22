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

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Decal frame on a surface: x runs right as the viewer reads it, y up, z out.
Mat4 facing(Vec3 origin, Vec3 outward, Vec3 up = Z) {
    return Mat4::from_basis(normalize(cross(up, outward)), up, outward, origin);
}

// Flat quad patch spanned by u and v, facing `n`, gridded no coarser than `step`.
// Vertex colour carries rust and stains, so painted faces need regular vertices.
void patch(Mesh &m, Vec3 o, Vec3 u, Vec3 v, Vec3 n, float step) {
    if (dot(cross(u, v), n) < 0) std::swap(u, v);
    int nu = std::max(1, int(std::ceil(length(u) / step))), nv = std::max(1, int(std::ceil(length(v) / step)));
    uint32_t base = uint32_t(m.positions.size()), row = uint32_t(nu + 1);
    for (int j = 0; j <= nv; j++)
        for (int i = 0; i <= nu; i++) {
            float s = float(i) / nu, t = float(j) / nv;
            m.positions.push_back(o + u * s + v * t);
            m.normals.push_back(normalize(n));
            m.uvs.push_back({s * length(u), t * length(v)});
            if (i == nu || j == nv) continue;
            uint32_t k = base + uint32_t(j) * row + uint32_t(i);
            m.indices.insert(m.indices.end(), {k, k + 1, k + row, k + row, k + 1, k + row + 1});
        }
}

Mesh block(Vec3 size, float bevel, float step, MaterialId id, PartId part) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    Vec3 h = size * .5f, in = h - Vec3(std::min(bevel, .45f * std::min({size.x, size.y, size.z})));
    std::array<Vec3, 3> axis{X, Y, Z};
    for (int i = 0; i < 3; i++) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        Vec3 u = axis[size_t(j)] * in[j], v = axis[size_t(k)] * in[k];
        for (float s : {-1.f, 1.f}) {
            Vec3 n = axis[size_t(i)] * s, p = n * h[i];
            patch(m, p - u - v, u * 2, v * 2, n, step);
            if (bevel > 0)
                for (float t : {-1.f, 1.f}) {
                    Vec3 a = p + u * t, b = n * in[i] + axis[size_t(j)] * (t * h[j]);
                    patch(m, a - v, v * 2, b - a, n + axis[size_t(j)] * t, step);
                }
        }
    }
    if (bevel > 0)
        for (int c = 0; c < 8; c++) {
            Vec3 s{c & 1 ? 1.f : -1.f, c & 2 ? 1.f : -1.f, c & 4 ? 1.f : -1.f}, p = in * s;
            uint32_t k = uint32_t(m.positions.size());
            for (Vec3 q : {Vec3{s.x * h.x, p.y, p.z}, Vec3{p.x, s.y * h.y, p.z}, Vec3{p.x, p.y, s.z * h.z}}) {
                m.positions.push_back(q);
                m.normals.push_back(normalize(s));
                m.uvs.push_back({q.x, q.y});
            }
            bool flip = s.x * s.y * s.z < 0;
            m.indices.insert(m.indices.end(), {k, k + 1 + flip, k + 2 - flip});
        }
    return m;
}

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    float step = 100; // Longest quad edge in metres
    Frame as(PartId id) const { return {m, id, xf, step}; }
    Frame local(const Mat4 &t) const { return {m, part, xf * t, step}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &src, const Mat4 &t = {}, float tint = 0) const { append_mesh(m, src, xf * t, tint); }
    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        add(block(size, bevel, step, id, part), Mat4::translation(p), tint);
    }
    // One-sided sheet, for skins whose back is never seen.
    void sheet(Vec3 center, Vec3 u, Vec3 v, Vec3 n, MaterialId id) const {
        Mesh p;
        p.default_material = id;
        p.default_part = part;
        patch(p, center - (u + v) * .5f, u, v, n, step);
        add(p);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 14) const {
        Basis f = Basis::from_normal(b - a);
        float len = length(b - a);
        add(geom_ops::make_cylinder(r, r, len, n, int(std::ceil(len / step)), id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void ring(Vec3 a, Vec3 dir, float inner, float outer, float h, MaterialId id, int n = 32) const {
        Basis f = Basis::from_normal(dir);
        add(geom_ops::make_hollow_cylinder(inner, outer, h, n, int(std::ceil(h / step)), id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void pipe(const std::vector<Vec3> &points, float r, MaterialId id, int n = 10, int steps = 5) const {
        std::vector<Vec2> section;
        for (int i = 0; i < n; i++) section.push_back(Vec2{std::cos(kTwoPi * i / n), std::sin(kTwoPi * i / n)} * r);
        std::vector<SweepKnot> path;
        for (Vec3 p : points) path.push_back({p, Vec2{1, 1}});
        SweepOptions o;
        o.up = std::abs(normalize(points[1] - points[0]).z) > .8f ? X : Z;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = id;
        o.part = part;
        add(geom_ops::sweep_profile(section, path, o));
    }
    // Convex counterclockwise XY section extruded from z0 to z1 with hard edges.
    void prism(const std::vector<Vec2> &section, float z0, float z1, MaterialId id, float tint = 0) const {
        Mesh p;
        p.default_material = id;
        p.default_part = part;
        size_t n = section.size();
        for (size_t i = 0; i < n; i++) {
            Vec2 a = section[i], e = section[(i + 1) % n] - a;
            patch(p, {a.x, a.y, z0}, {e.x, e.y, 0}, Z * (z1 - z0), {e.y, -e.x, 0}, step);
        }
        for (bool top : {false, true}) {
            uint32_t base = uint32_t(p.positions.size());
            for (size_t i = 0; i < n; i++) {
                p.positions.push_back({section[i].x, section[i].y, top ? z1 : z0});
                p.normals.push_back(top ? Z : -Z);
                p.uvs.push_back(section[i]);
                if (i < 2) continue;
                uint32_t k = base + uint32_t(i);
                p.indices.insert(p.indices.end(), {base, k - top, k - !top});
            }
        }
        add(p, {}, tint);
    }
};

template <class Point> Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            m.positions.push_back(point(u, v));
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = uint32_t(j * (nx + 1) + i), b = k + uint32_t(nx) + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// `shade` maps position, normal and baked attributes to linear RGB plus 850 nm.
template <class Shade> void colour(Mesh &m, Shade shade) {
    m.vertex_albedo.resize(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++) {
        Vec4 c = shade(m.positions[i], m.normals[i], m.attrs[i]);
        m.vertex_albedo[i] = {clamp(c.xyz(), .004f, .9f), saturate(c.w)};
    }
}
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

Vec2 lerpf2(Vec2 a, Vec2 b, float t) { return a + (b - a) * t; }

// Single-stroke stencil letters on a 4 by 6 grid; each digit pair is a point.
const char *glyph(char c) {
    static constexpr std::array<const char *, 26> letters{
        "000516364540 0343", "0006 063645443303 3342413000", "4536160501103041", "0006 063645413000",
        "46060040 0333", "460600 0333", "45361605011030414323", "0006 4046 0343", "2026", "4641301001",
        "0006 4602 1340", "060040", "0006234640", "00064046", "051636454130100105", "00063645443303",
        "051636454130100105 2240", "00063645443303 2340", "453616050413334241301001", "0646 2620",
        "060110304146", "062046", "0610233046", "0046 0640", "062346 2320", "06460040"};
    static constexpr std::array<const char *, 10> digits{
        "051636454130100105", "152620", "05163645440040", "05163645443323 334241301001", "30360242",
        "460603334241301001", "4536160501103041423303", "064610", "13040516364544331302011030414233",
        "0110304145361605041343"};
    if (c >= 'A' && c <= 'Z') return letters[size_t(c - 'A')];
    if (c >= '0' && c <= '9') return digits[size_t(c - '0')];
    return c == '-' ? "0343" : "";
}

// Paint letters centred on the decal frame; `loss` is the flaked-off fraction.
void lettering(Frame f, std::string_view text, float h, MaterialId id, Seed seed, float loss, float weight = .15f) {
    Mesh m;
    m.default_material = id;
    m.default_part = f.part;
    float cell = h / 6, w = weight * h, pitch = cell * 5.6f;
    float left = -.5f * (pitch * float(text.size()) - 1.6f * cell);
    Rng r(seed);
    for (char c : text) {
        Vec2 last;
        bool pen = false;
        for (const char *p = glyph(c); *p; p++) {
            if (*p == ' ') {
                pen = false;
                continue;
            }
            Vec2 q{left + float(p[0] - '0') * cell, (float(p[1] - '0') - 3) * cell};
            p++;
            if (pen) {
                float len = length(q - last);
                Vec2 dir = (q - last) / len, side = Vec2{-dir.y, dir.x} * (.5f * w);
                Vec2 a = last - dir * (.32f * w), b = q + dir * (.32f * w);
                int n = std::max(1, int(len / (.55f * w)));
                for (int i = 0; i < n; i++) {
                    float keep = r.uniform(), trim = r.range(.55f, 1.f);
                    if (keep < loss) continue;
                    if (keep > loss * 2.2f) trim = 1;
                    Vec2 s = lerpf2(a, b, float(i) / n), t = lerpf2(a, b, float(i + 1) / n);
                    uint32_t k = uint32_t(m.positions.size());
                    for (Vec2 v : {s - side, t - side * trim, t + side, s + side * trim}) {
                        m.positions.push_back({v.x, v.y, .0009f});
                        m.uvs.push_back(v);
                    }
                    m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
                }
            }
            pen = true;
            last = q;
        }
        left += pitch;
    }
    f.add(m);
}

// Irregular paint loss, stain or scrap of paper lying on a decal frame.
void flake(Frame f, Rng &r, Vec2 half, MaterialId id, float lift = .0006f, float tint = 0) {
    Mesh m;
    m.default_material = id;
    m.default_part = f.part;
    m.positions.push_back({0, 0, lift});
    m.uvs.push_back({});
    int n = r.range_int(7, 12);
    for (int i = 0; i < n; i++) {
        float a = kTwoPi * (float(i) + r.range(-.3f, .3f)) / float(n), k = r.range(.5f, 1.f);
        Vec2 p{half.x * k * std::cos(a), half.y * k * std::sin(a)};
        m.positions.push_back({p.x, p.y, lift});
        m.uvs.push_back(p);
        m.indices.insert(m.indices.end(), {0u, uint32_t(i + 1), uint32_t((i + 1) % n + 1)});
    }
    f.add(m, {}, tint);
}

// Street runs along X. The curb and planted verge close the -Y side.
constexpr float halfX = 2.5f, streetY = 2.f, gutterY = -.95f, curbY = -1.3f, vergeY = -1.45f, backY = -2.f;
constexpr float road = .005f, curbTop = .145f;
constexpr Vec2 manhole{-1.22f, .52f}, vault{1.16f, .56f}, valve{-.02f, -.46f}, gasBox{-2.12f, -.52f};
constexpr Vec2 cutLo{-2.02f, -.3f}, cutHi{-.4f, 1.36f};
constexpr float hatchW = 1.5f, hatchD = 1.1f;

struct Vault {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.36f * env.age + .74f * env.weathering);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 37;

    MaterialId finish(B source, const char *name, Vec3 rgb, float nir, float rough, D detail, float bump = .05f,
                      float scale = 50, float metallic = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(source));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.metallic = metallic;
        m.coat_weight = coat;
        if (metallic < .3f) {
            m.anisotropy = 0;
            m.mat_class = MaterialClass::OpaqueDielectric;
        }
        // Grime must not lift dark polymers and paints far above their own value.
        m.weathering_tint = vmin(Vec3{.112f, .092f, .07f}, rgb * 1.5f + Vec3{.018f, .015f, .012f});
        return asset.custom_materials.register_material(m);
    }
    Frame group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }

    PartId pavement = asset.register_part("Asphalt street and patch", "ground.asphalt");
    PartId sealing = asset.register_part("Bitumen crack seal", "ground.sealant");
    PartId cover = asset.register_part("Cast-iron manhole", "utility.manhole");
    PartId collar = asset.register_part("Concrete vault collar", "utility.vault");
    PartId hatch = asset.register_part("Diamond-plate hatch doors", "utility.hatch");
    PartId boxes = asset.register_part("Valve box lids", "utility.valve_box");
    PartId posts = asset.register_part("Utility marker posts", "utility.marker");
    PartId locate = asset.register_part("Locate paint", "ground.marking");
    PartId curb = asset.register_part("Curb and gutter", "ground.curb");
    PartId verge = asset.register_part("Verge soil and grass", "vegetation.grass");
    PartId litter = asset.register_part("Gutter grit and leaves", "ground.litter");

    MaterialId bitumen = finish(B::DarkInterior, "crack_sealant", {.013f, .013f, .013f}, .016f, .52f, D::LimeMortar, .03f, 40);
    MaterialId iron = finish(B::RustedSteel, "cast_iron", {.05f, .041f, .034f}, .08f, .7f, D::CorrugatedMetal, .14f, 80, .3f);
    MaterialId tread = finish(B::GalvanizedSteel, "traffic_polished_iron", {.135f, .122f, .11f}, .16f, .42f, D::CorrugatedMetal, .06f, 70, .7f);
    MaterialId plate = finish(B::GalvanizedSteel, "hatch_plate", {.2f, .198f, .19f}, .2f, .52f, D::CorrugatedMetal, .05f, 50, .55f);
    MaterialId lug = finish(B::GalvanizedSteel, "burnished_lug", {.3f, .295f, .28f}, .28f, .36f, D::CorrugatedMetal, .03f, 60, .75f);
    MaterialId zinc = finish(B::GalvanizedSteel, "hatch_hardware", {.27f, .265f, .25f}, .26f, .44f, D::CorrugatedMetal, .05f, 60, .75f);
    MaterialId concrete = finish(B::LimeMortar, "curb_concrete", {.27f, .257f, .226f}, .3f, .88f, D::LimeMortar, .11f, 85);
    MaterialId blue = finish(B::LimeMortar, "marker_blue", {.016f, .07f, .26f}, .3f, .46f, D::LimeMortar, .01f, 30);
    MaterialId yellow = finish(B::LimeMortar, "marker_yellow", {.6f, .37f, .02f}, .64f, .46f, D::LimeMortar, .01f, 30);
    MaterialId white = finish(B::LimeMortar, "decal_white", {.57f, .57f, .54f}, .6f, .5f, D::None);
    MaterialId black = finish(B::DarkInterior, "decal_black", {.018f, .018f, .018f}, .03f, .55f, D::None);
    MaterialId sprayBlue = finish(B::LimeMortar, "locate_blue", {.03f, .12f, .33f}, .33f, .85f, D::AsphaltPaving, .15f, 24);
    MaterialId sprayYellow = finish(B::LimeMortar, "locate_yellow", {.46f, .3f, .03f}, .5f, .85f, D::AsphaltPaving, .15f, 24);
    MaterialId loam = finish(B::SierraSoil, "verge_loam", {.075f, .052f, .032f}, .13f, .93f, D::SoilGravel, .38f, 45);
    MaterialId stone = finish(B::LimeMortar, "street_grit", {.19f, .175f, .155f}, .23f, .9f, D::LimeMortar, .2f, 70);
    MaterialId leaf = finish(B::PineDuffLitter, "dry_leaf", {.17f, .092f, .035f}, .36f, .8f, D::None);
    MaterialId hollow = mat_id(B::DarkInterior);

    static bool inside(Vec2 p, Vec2 lo, Vec2 hi) { return p.x > lo.x && p.x < hi.x && p.y > lo.y && p.y < hi.y; }

    // Brushed-on band whose edges wander; used for sealant and sprayed lines.
    void ribbon(Frame f, const std::vector<Vec2> &path, float width, float z, MaterialId id, Seed key, float ragged) const {
        Rng r(key);
        float shift = r.uniform() * 50;
        std::vector<Vec2> pts;
        for (size_t i = 0; i + 1 < path.size(); i++) {
            int n = std::max(1, int(length(path[i + 1] - path[i]) / .022f));
            for (int k = 0; k < n; k++) pts.push_back(path[i] + (path[i + 1] - path[i]) * (float(k) / n));
        }
        pts.push_back(path.back());
        Mesh m = grid(int(pts.size()) - 1, 4, id, f.part, [&](float u, float v) {
            size_t i = size_t(std::lround(u * float(pts.size() - 1)));
            Vec2 a = pts[i ? i - 1 : 0], b = pts[std::min(i + 1, pts.size() - 1)], d = (b - a) / length(b - a);
            float s = shift + float(i) * .022f, side = v * 2 - 1;
            float half = .5f * width * (1 + ragged * (gradient_noise({s * 9, side > 0 ? 4.f : 11.f, 0}) + .5f * gradient_noise({s * 31, side, 2})));
            float ends = std::min(1.f, .35f + .5f * std::min(float(i), float(pts.size() - 1 - i)));
            Vec2 p = pts[i] + Vec2{-d.y, d.x} * (side * half * ends);
            return Vec3{p.x, p.y, z + .0016f * (1 - side * side)};
        });
        f.add(m);
    }

    void street() {
        Mesh m = grid(236, 142, mat_id(B::AsphaltWeathered), pavement, [&](float u, float v) {
            Vec3 p{lerpf(-halfX, halfX, u), lerpf(gutterY - .004f, streetY, v), road};
            // The backfilled trench has settled a few millimetres.
            Vec2 q{p.x, p.y};
            float in = std::min({q.x - cutLo.x, cutHi.x - q.x, q.y - cutLo.y, cutHi.y - q.y});
            p.z += .0022f * fbm(phase + p * 2.2f, 3) - .004f * smoothstep(0, .25f, in);
            // Feather the outer edge just below grade so it never casts a crease.
            float rim = std::min(halfX - std::abs(p.x), streetY - p.y);
            p.z = lerpf(-.004f, p.z, smoothstep(0, .22f, rim));
            return p;
        });
        std::vector<uint32_t> keep;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 c = (m.positions[m.indices[i]] + m.positions[m.indices[i + 1]] + m.positions[m.indices[i + 2]]) / 3;
            Vec2 p{c.x, c.y};
            if (length(p - manhole) < .385f || length(p - valve) < .185f || length(p - gasBox) < .085f) continue;
            if (std::abs(p.x - vault.x) < .93f && std::abs(p.y - vault.y) < .73f) continue;
            keep.insert(keep.end(), {m.indices[i], m.indices[i + 1], m.indices[i + 2]});
        }
        m.indices = std::move(keep);
        m.name = "Asphalt street";
        colour(m, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            Vec2 q{p.x, p.y};
            float broad = fbm(phase + p * 1.1f, 5), fine = fbm(phase + p * 16, 3);
            Vec4 aged{.063f, .062f, .059f, .085f};
            Vec4 c = aged * (1 + .3f * broad + .2f * fine);
            // Newer hot mix in the cut keeps more binder; its lift is rolled in lanes.
            if (inside(q, cutLo, cutHi)) c = Vec4{.015f, .015f, .0155f, .021f} * (1 + .25f * broad + .35f * fine + .1f * std::sin(p.x * 21));
            float gutter = std::exp(-7 * (p.y - gutterY));
            c = mix(c, {.105f, .09f, .068f, .14f}, saturate(gutter * (.6f + 1.4f * broad)) * wear);
            float oil = std::exp(-std::pow((p.y - 1.72f + .2f * broad) / .13f, 2.f)) * smoothstep(-.05f, .3f, fbm(phase + p * 3.3f, 3));
            c = mix(c, {.017f, .016f, .015f, .022f}, .75f * oil * wear);
            float ring = length(q - manhole);
            c = mix(c, {.075f, .055f, .038f, .1f}, wear * .6f * std::exp(-std::pow((ring - .42f) / .05f, 2.f)));
            // Converge on the surrounding pavement so the tile has no visible edge.
            float edge = std::min(halfX - std::abs(p.x), streetY - p.y);
            return mix({.059f, .058f, .056f, .081f}, c, smoothstep(.02f, .55f, edge + .25f * broad));
        });
        asset.meshes.push_back(std::move(m));

        auto s = group("Bitumen seal", sealing);
        float w = .062f, z = road + .0012f, over = .09f;
        ribbon(s, {{cutLo.x - over * .4f, cutLo.y}, {cutHi.x + over, cutLo.y}}, w, z, bitumen, seed.child("seal", 0), .32f);
        ribbon(s, {{cutLo.x - over, cutHi.y}, {cutHi.x + over * .5f, cutHi.y}}, w, z + .0003f, bitumen, seed.child("seal", 1), .32f);
        ribbon(s, {{cutLo.x, cutLo.y - over}, {cutLo.x, cutHi.y + over * .3f}}, w, z + .0006f, bitumen, seed.child("seal", 2), .32f);
        ribbon(s, {{cutHi.x, cutLo.y - over * .5f}, {cutHi.x, cutHi.y + over}}, w, z + .0009f, bitumen, seed.child("seal", 3), .32f);
        // Overlay cracks routed and sealed on an earlier visit.
        auto wander = [&](Vec2 a, Vec2 b, uint64_t id) {
            Rng r(seed.child("crack", id));
            float shift = r.uniform() * 30;
            std::vector<Vec2> pts;
            for (int i = 0; i <= 26; i++) {
                float t = float(i) / 26, n = .3f * fbm({shift + t * 3, 1, 0}, 4);
                Vec2 d = b - a;
                pts.push_back(a + d * t + Vec2{-d.y, d.x} * (n * (.35f + .3f * std::sin(t * kPi))));
            }
            ribbon(s, pts, .034f, z, bitumen, seed.child("crack seal", id), .75f);
        };
        wander({-2.48f, 1.62f}, {.1f, 1.78f}, 0);
        wander({.1f, 1.78f}, {2.48f, 1.58f}, 1);
        wander({-.4f, .82f}, {.17f, .3f}, 2);
        wander({.25f, 1.74f}, {-.08f, -.24f}, 3);
        wander({2.15f, -.3f}, {2.45f, -.9f}, 4);
    }

    size_t pads = 0, lugs = 0;
    void castings() {
        auto small = [&](const char *name, Vec3 size, float bevel, MaterialId id, PartId part) {
            Prototype p;
            p.name = name;
            Frame f{p.meshes.emplace_back(), part};
            f.box({}, size, id, bevel);
            return repeat(std::move(p));
        };
        pads = small("Raised tread block", {.03f, .024f, .012f}, .0026f, tread, cover);
        // Rolled lozenge: tapered in plan, rounded in section.
        Prototype p;
        p.name = "Diamond-plate lug";
        p.meshes.push_back(grid(8, 4, lug, hatch, [](float u, float v) {
            float x = 2 * u - 1, y = 2 * v - 1, w = .0052f * (1 - x * x);
            return Vec3{.0165f * x, w * y, .0021f * (1 - y * y) * (1 - x * x * x * x)};
        }));
        lugs = repeat(std::move(p));

        auto f = group("Sewer casting", cover);
        f.xf = at(manhole.x, manhole.y, 0);
        // The frame flange sits proud of the seat, leaving the lid recessed.
        f.ring({0, 0, -.12f}, Z, .327f, .345f, .126f, iron, 96);
        f.ring({0, 0, -.02f}, Z, .327f, .425f, .027f, iron, 96);
        f.ring({0, 0, .0068f}, Z, .333f, .352f, .0012f, tread, 96);
        f.rod({0, 0, -.07f}, {0, 0, -.034f}, .33f, hollow, 48);
        f.rod({0, 0, -.034f}, {0, 0, -.0085f}, .3205f, iron, 96);
        for (float r : {.316f, .238f, .176f, .084f}) f.ring({0, 0, -.012f}, Z, r - .011f, r, .0098f, tread, 96);
        auto wheel = [&](float r, float len, float wide, float offset) {
            int n = int(std::round(kTwoPi * r / (wide + .0135f)));
            for (int i = 0; i < n; i++) {
                float a = kTwoPi * (float(i) + offset) / n;
                asset.instances[pads].add(f.xf * Mat4::rotation_z(a) * at(r, 0, -.0082f) * Mat4::scale({len / .03f, wide / .024f, 1}));
            }
        };
        wheel(.2885f, .024f, .026f, 0);
        wheel(.257f, .024f, .024f, .5f);
        wheel(.15f, .024f, .024f, 0);
        wheel(.115f, .024f, .021f, .5f);
        // Legend cast into the blank band between the two tread fields.
        Mesh flat;
        lettering(Frame{flat, cover}, "SANITARY SEWER", .036f, tread, seed.child("legend"), 0, .19f);
        for (float turn : {0.f, kPi}) {
            Mesh m = flat;
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 q = m.positions[i];
                float a = kHalfPi - q.x / .2f + turn, r = .202f + q.y;
                m.positions[i] = {r * std::cos(a), r * std::sin(a), -.0045f};
                m.normals[i] = Z;
            }
            f.add(m);
        }
        lettering(f.local(facing({0, 0, -.0045f}, Z, Y)), "S", .09f, tread, seed.child("legend", 1), 0, .2f);
        // Pick holes packed with road dirt.
        for (float a : {.55f, .55f + kPi}) {
            Vec3 c{.2f * std::cos(a), .2f * std::sin(a), -.0083f};
            f.rod(c, c + Z * .0012f, .0165f, hollow, 20);
            f.ring(c, Z, .0165f, .0225f, .003f, tread, 24);
        }

        auto b = group("Valve boxes", boxes);
        auto box = [&](Vec2 c, std::string_view label, float r, Seed key) {
            auto g = b.offset(c.x, c.y, 0);
            g.ring({0, 0, -.1f}, Z, r + .004f, r + .017f, .107f, iron, 48);
            g.rod({0, 0, -.06f}, {0, 0, .001f}, r, iron, 48);
            g.ring({0, 0, 0}, Z, r - .009f, r, .0045f, tread, 48);
            lettering(g.local(facing({0, 0, .0028f}, Z, Y)), label, .5f * r, tread, key, 0, .2f);
            for (float s : {-1.f, 1.f}) g.box({0, s * r * .62f, .002f}, {r * .9f, .007f, .0045f}, tread, .001f);
        };
        box(valve, "WATER", .078f, seed.child("box", 0));
        box(gasBox, "GAS", .068f, seed.child("box", 1));
    }

    void hatchway(Frame ring, Frame leaf, Frame hard) {
        auto c = ring.offset(vault.x, vault.y, 0);
        constexpr float w = hatchW, d = hatchD, band = .2f, top = .027f, deep = .3f;
        // Collar poured in one lift, chamfered toward traffic.
        for (float s : {-1.f, 1.f}) {
            c.box({0, s * (d + band) * .5f, top - deep / 2}, {w + 2 * band, band, deep}, concrete, .012f);
            c.box({s * (w + band) * .5f, 0, top - deep / 2}, {band, d + .024f, deep}, concrete, .012f);
        }
        auto h = hard.offset(vault.x, vault.y, 0);
        h.box({0, 0, -.06f}, {w, d, .02f}, hollow);
        for (float s : {-1.f, 1.f}) {
            h.box({0, s * (d / 2 - .012f), top - .034f}, {w, .024f, .075f}, zinc, .0025f);
            h.box({s * (w / 2 - .012f), 0, top - .034f}, {.024f, d - .048f, .075f}, zinc, .0025f);
        }
        for (float s : {-1.f, 1.f}) {
            constexpr float z = top - .004f, lw = .5f * w - .031f, ld = d - .058f, px = .16f, py = .1f, sink = .034f;
            float sag = s > 0 ? -.0035f : 0;
            Mat4 place = at(vault.x + s * (.5f * w - .027f - lw / 2), vault.y, z) * Mat4::rotation_y(-s * sag / lw);
            auto l = leaf.local(place);
            auto g = hard.local(place);
            // Four strips frame the handle pocket near the meeting edge.
            Vec2 k{-s * (lw / 2 - .155f), -.02f};
            float x0 = -lw / 2, x1 = lw / 2, y0 = -ld / 2, y1 = ld / 2;
            auto strip = [&](float a, float b, float e, float f) {
                l.sheet({(a + b) / 2, (e + f) / 2, 0}, X * (b - a), Y * (f - e), Z, plate);
            };
            strip(x0, k.x - px / 2, y0, y1);
            strip(k.x + px / 2, x1, y0, y1);
            strip(k.x - px / 2, k.x + px / 2, y0, k.y - py / 2);
            strip(k.x - px / 2, k.x + px / 2, k.y + py / 2, y1);
            for (float t : {-1.f, 1.f}) {
                l.sheet({t * lw / 2, 0, -.005f}, Y * ld, Z * .01f, X * t, plate);
                l.sheet({0, t * ld / 2, -.005f}, X * lw, Z * .01f, Y * t, plate);
                g.sheet({k.x + t * px / 2, k.y, -sink / 2}, Y * py, Z * sink, X * -t, zinc);
                g.sheet({k.x, k.y + t * py / 2, -sink / 2}, X * px, Z * sink, Y * -t, zinc);
            }
            g.sheet({k.x, k.y, -sink}, X * px, Y * py, Z, iron);
            g.pipe({{k.x - .066f, k.y, -sink}, {k.x - .06f, k.y, -.011f}, {k.x - .045f, k.y, -.0065f}, {k.x + .045f, k.y, -.0065f}, {k.x + .06f, k.y, -.011f}, {k.x + .066f, k.y, -sink}}, .0068f, lug, 12);
            // Slam lock with its threaded plug.
            Vec3 lock{-s * (lw / 2 - .06f), .3f, 0};
            g.ring(lock, Z, .017f, .027f, .003f, zinc, 28);
            g.rod(lock, lock + Z * .0012f, .017f, iron, 24);
            g.rod(lock, lock + Z * .0024f, .0075f, hollow, 6);
            for (float y : {-.38f, 0.f, .38f}) {
                Vec3 q{s * (lw / 2 + .004f), y, .001f};
                g.rod(q - Y * .05f, q - Y * .0008f, .0085f, zinc, 14);
                g.rod(q + Y * .0008f, q + Y * .05f, .0085f, zinc, 14);
                g.box({s * (lw / 2 - .035f), y, .001f}, {.06f, .096f, .004f}, zinc, .001f);
                for (float t : {-.03f, .03f}) g.rod({s * (lw / 2 - .04f), y + t, .002f}, {s * (lw / 2 - .04f), y + t, .006f}, .0075f, zinc, 12);
            }
            constexpr float pitch = .031f;
            int nx = int(lw / pitch), ny = int(ld / pitch);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    Vec2 q{(float(i) + .5f - .5f * float(nx)) * lw / float(nx), (float(j) + .5f - .5f * float(ny)) * ld / float(ny)};
                    bool pocket = std::abs(q.x - k.x) < px / 2 + .014f && std::abs(q.y - k.y) < py / 2 + .014f;
                    bool fitting = length(q - Vec2{lock.x, lock.y}) < .042f;
                    bool hinge = q.x * s > lw / 2 - .08f && std::abs(std::remainder(q.y, .38f)) < .062f;
                    if (pocket || fitting || hinge) continue;
                    InstanceState st;
                    float polish = 1 + .5f * fbm(phase + Vec3{q.x * 5, q.y * 5, s}, 3);
                    st.tint_scale = Vec3(polish);
                    st.nir_scale = polish;
                    asset.instances[lugs].add(place * at(q.x, q.y, 0) * Mat4::rotation_z((i + j) & 1 ? kPi / 4 : -kPi / 4), st);
                }
            if (s > 0) {
                auto tag = g.offset(.06f, -.42f, .001f);
                tag.box({}, {.2f, .07f, .003f}, zinc, .001f);
                lettering(tag.local(facing({0, .014f, .0016f}, Z, Y)), "H-20 RATED", .017f, black, seed.child("tag", 0), 0, .17f);
                lettering(tag.local(facing({0, -.014f, .0016f}, Z, Y)), "VAULT 0318", .017f, black, seed.child("tag", 1), 0, .17f);
            }
        }
        lettering(h.local(facing({0, -.5f * (d + band), top + .0006f}, Z, Y)), "ELECTRIC", .07f, black, seed.child("collar"), .3f * wear, .17f);
    }

    void markers(Frame f, Frame decal) {
        // Buried-line posts: a dome-topped tube and a flat fibreglass blade.
        Rng r(seed.child("post"));
        float ax = r.range(-.03f, .03f), ay = r.range(-.02f, .045f), bx = r.range(-.05f, .05f), by = r.range(-.03f, .03f);
        Mat4 a = at(2.06f, -1.7f, .06f) * Mat4::rotation_y(ax) * Mat4::rotation_x(ay);
        Mat4 b = at(-2.1f, -1.68f, .06f) * Mat4::rotation_y(bx) * Mat4::rotation_x(by);
        f.local(a).add(grid(40, 46, yellow, posts, [](float u, float v) {
            float t = kTwoPi * u, rr = .046f, z = lerpf(-.2f, 1.1f, std::min(1.f, v / .84f));
            if (v > .84f) {
                float e = (v - .84f) / .16f * kHalfPi;
                rr = .052f * std::cos(e);
                z = 1.1f + .058f * std::sin(e);
            }
            return Vec3{rr * std::cos(t), rr * std::sin(t), z};
        }));
        f.local(a).ring({0, 0, 1.04f}, Z, .046f, .053f, .062f, yellow, 40);
        auto bent = [&](std::string_view text, float h, float z, Seed key) {
            Mesh m;
            lettering(Frame{m, posts}, text, h, black, key, .06f * wear, .18f);
            for (size_t i = 0; i < m.positions.size(); i++) {
                // Letters stack down the tube, each line turned upright.
                Vec3 q = m.positions[i];
                float t = q.y / .0468f;
                m.positions[i] = Vec3{std::sin(t) * .0468f, std::cos(t) * .0468f, z - q.x};
                m.normals[i] = {std::sin(t), std::cos(t), 0};
            }
            decal.local(a).add(m);
        };
        decal.local(a).ring({0, 0, .56f}, Z, .046f, .0464f, .42f, white, 40);
        bent("WARNING", .042f, .77f, seed.child("post text", 0));
        decal.local(a).ring({0, 0, .5f}, Z, .046f, .0466f, .045f, black, 40);
        auto blade = [&](float v0, float v1, float lift, float w, MaterialId id, Frame g) {
            for (float side : {1.f, -1.f}) {
                Mesh m = grid(10, 30, id, posts, [&](float u, float v) {
                    float x = side * (.5f - u) * w, z = lerpf(v0, v1, v);
                    return Vec3{x, side * (.0055f + lift) - .012f * (1 - 4 * x * x / .0092f), z};
                });
                g.local(b).add(m);
            }
        };
        blade(-.2f, 1.16f, 0, .096f, blue, f);
        for (float s : {-1.f, 1.f}) f.local(b).box({s * .048f, -.0005f, .48f}, {.005f, .0135f, 1.36f}, blue, .002f);
        f.local(b).box({0, -.006f, 1.16f}, {.1f, .018f, .006f}, blue, .002f);
        blade(.72f, 1.1f, .0006f, .082f, white, decal);
        auto face = decal.local(b);
        auto line = [&](std::string_view t, float h, float z, MaterialId id, uint64_t k) {
            lettering(face.local(facing({0, -.0042f, z}, Y)), t, h, id, seed.child("blade", k), .05f * wear, .19f);
        };
        line("WATER", .0165f, 1.05f, blue, 0);
        line("PIPELINE", .0112f, 1.02f, blue, 1);
        line("CALL", .0165f, .95f, black, 2);
        line("BEFORE", .0135f, .92f, black, 3);
        line("YOU DIG", .0125f, .89f, black, 4);
        line("811", .028f, .82f, blue, 5);
    }

    void locates(Frame f) {
        float z = road + .0026f;
        float loss = .08f + .18f * wear;
        auto text = [&](Vec2 p, std::string_view t, float h, MaterialId id, float turn, uint64_t k) {
            lettering(f.local(facing({p.x, p.y, z}, Z, -Y) * Mat4::rotation_z(turn)), t, h, id, seed.child("spray", k), loss, .17f);
        };
        // One-call marks: water main along the curb, power feed into the vault.
        for (auto [a, b] : {std::pair<Vec2, Vec2>{{-1.72f, -.62f}, {-1.4f, -.6f}}, {{-1.05f, -.59f}, {-.72f, -.56f}}, {{-.52f, -.54f}, {-.28f, -.5f}}, {{.26f, -.44f}, {.6f, -.43f}}, {{.95f, -.44f}, {1.3f, -.46f}}})
            ribbon(f, {a, b}, .034f, z, sprayBlue, seed.child("dash", uint64_t(a.x * 100 + 400)), .8f);
        text({-1.22f, -.6f}, "W", .16f, sprayBlue, .04f, 0);
        text({.78f, -.43f}, "W", .16f, sprayBlue, -.05f, 1);
        for (auto [a, b] : {std::pair<Vec2, Vec2>{{1.12f, 1.96f}, {1.13f, 1.78f}}, {{1.75f, -.35f}, {1.79f, -.55f}}, {{1.83f, -.72f}, {1.87f, -.92f}}})
            ribbon(f, {a, b}, .034f, z, sprayYellow, seed.child("dash y", uint64_t(a.x * 100 + 400)), .8f);
        text({1.4f, 1.68f}, "E", .17f, sprayYellow, .08f, 2);
        std::vector<Vec2> halo;
        for (int i = 0; i <= 34; i++) {
            float a = kTwoPi * i / 34 * .96f;
            halo.push_back(valve + Vec2{std::cos(a), std::sin(a)} * (.255f + .008f * std::sin(a * 5)));
        }
        ribbon(f, halo, .03f, z, sprayBlue, seed.child("halo"), .8f);
    }

    void roadside(Frame c) {
        // Ten-foot forms leave a tooled joint in both the pan and the curb.
        float joint = .38f;
        for (auto [a, b] : {std::pair<float, float>{-halfX, joint - .004f}, {joint + .004f, halfX}}) {
            c.local(at(.5f * (a + b), .5f * (gutterY + curbY), road - .083f) * Mat4::rotation_x(.03f)).box({}, {b - a, gutterY - curbY, .16f}, concrete, .005f);
            c.box({.5f * (a + b), .5f * (curbY + vergeY), curbTop - .16f}, {b - a, curbY - vergeY, .32f}, concrete, .017f);
        }
        auto soil = grid(120, 20, loam, verge, [&](float u, float v) {
            Vec3 p{lerpf(-halfX, halfX, u), lerpf(backY, vergeY + .01f, v), 0};
            p.z = lerpf(-.05f, curbTop - .022f, smoothstep(0, .42f, v)) + .02f * fbm(phase + p * 6, 4);
            return p;
        });
        colour(soil, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float t = fbm(phase + p * 5, 4);
            return mix({.08f, .055f, .034f, .14f}, {.125f, .095f, .058f, .2f}, saturate(.4f + 1.3f * t));
        });
        soil.name = "Verge soil";
        asset.meshes.push_back(std::move(soil));
        std::array<size_t, 4> tuft;
        bool dormant = env.season < .12f || env.season > .8f;
        for (size_t i = 0; i < tuft.size(); i++) {
            Prototype p;
            p.name = "Verge grass";
            p.curves.resize(2);
            for (size_t k : {0u, 1u}) {
                p.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
                p.curves[k].part = verge;
            }
            for (int j = 0; j < 46; j++) {
                Rng r(seed.child("tuft", i).child(uint64_t(j)));
                Vec2 d = r.disk();
                float h = r.range(.05f, .17f), t = r.range(-.8f, .8f), w = r.range(.0011f, .0021f);
                bool dry = r.chance(dormant ? .85f : .05f + .16f * env.age);
                Vec3 root{d.x * .045f, d.y * .045f, -.015f}, lean{d.x * h * .75f, d.y * h * .75f, 0};
                p.curves[dry].add_strand({root, root + lean * .22f + Z * (h * .6f), root + lean + Z * (h * (1 - .3f * length(d)))}, {w, w * .8f, .0001f}, t);
            }
            tuft[i] = repeat(std::move(p));
        }
        for (int i = 0; i < 520; i++) {
            Rng r(seed.child("turf", uint64_t(i)));
            float x = r.range(-halfX + .03f, halfX - .03f), y = r.range(backY + .05f, vergeY - .02f);
            if (!r.chance(saturate(.75f + 1.6f * fbm(phase + Vec3{x * 1.7f, y * 3, 9}, 3)))) continue;
            float v = (y - backY) / (vergeY + .01f - backY), yaw = r.uniform() * kTwoPi, s = r.range(.6f, 1.25f);
            float z = lerpf(-.05f, curbTop - .022f, smoothstep(0, .42f, v));
            asset.instances[tuft[size_t(i % 4)]].add(at(x, y, z) * Mat4::rotation_z(yaw) * Mat4::scale(s));
        }
        // A few weeds root in the gutter line and the vault perimeter.
        for (int i = 0; i < 17; i++) {
            Rng r(seed.child("weed", uint64_t(i)));
            float x = i < 12 ? r.range(-halfX, halfX) : vault.x + (r.chance(.5f) ? .955f : -.955f);
            float y = i < 12 ? curbY + .006f : r.range(-.15f, 1.2f), s = r.range(.2f, .5f);
            asset.instances[tuft[size_t(i % 4)]].add(at(x, y, road) * Mat4::rotation_z(float(i)) * Mat4::scale(s));
        }

        std::array<size_t, 3> grit;
        for (size_t i = 0; i < grit.size(); i++) {
            Prototype p;
            p.name = "Street grit";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_strength = .5f;
            o.material = stone;
            o.part = litter;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit rock", i), {1, .8f, .62f}, o));
            grit[i] = repeat(std::move(p));
        }
        for (int i = 0; i < 2600; i++) {
            Rng r(seed.child("grit", uint64_t(i)));
            bool swept = r.chance(.72f);
            float x = r.range(-halfX + .02f, halfX - .02f);
            float y = swept ? curbY + .012f + std::abs(r.normal(0, .12f)) : r.range(gutterY, streetY - .02f);
            float s = .0012f + .0062f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi, tone = r.range(.5f, 1.4f);
            Vec2 q{x, y};
            if (length(q - manhole) < .43f || (std::abs(x - vault.x) < .96f && std::abs(y - vault.y) < .76f)) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            asset.instances[grit[size_t(i % 3)]].add(at(x, y, road + .3f * s) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        }
        auto l = group("Leaves", litter);
        for (int i = 0; i < 95; i++) {
            Rng r(seed.child("leaf", uint64_t(i)));
            bool swept = r.chance(.8f);
            float x = r.range(-halfX + .05f, halfX - .05f), y = swept ? curbY + .03f + std::abs(r.normal(0, .09f)) : r.range(-.9f, 1.9f);
            float size = r.range(.008f, .023f), yaw = r.uniform() * kTwoPi, tilt = r.range(-.35f, .35f), t = r.range(-.8f, .7f);
            float z = std::abs(x - vault.x) < .96f && std::abs(y - vault.y) < .76f ? .032f : road + .005f;
            flake(l.local(at(x, y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt)), r, {size * 1.5f, size}, leaf, 0, t);
        }
        l.m.double_sided = true;
    }

    void build() {
        asset.meshes.reserve(16);
        street();
        castings();
        size_t concreteMesh = asset.meshes.size();
        Frame ring = group("Collar, curb and gutter", collar);
        ring.step = .03f;
        size_t leafMesh = asset.meshes.size();
        Frame leaf = group("Hatch leaves", hatch);
        leaf.step = .026f;
        hatchway(ring, leaf, group("Hatch hardware", hatch));
        ring.add(grid(72, 5, concrete, boxes, [](float u, float v) {
            float r = lerpf(.205f, .095f, v), a = kTwoPi * u;
            return Vec3{valve.x + r * std::cos(a), valve.y + r * std::sin(a), v == 0 ? -.03f : road + .004f};
        }));
        Frame tubes = group("Marker posts", posts);
        size_t postMesh = asset.meshes.size() - 1;
        markers(tubes, group("Marker decals", posts));
        locates(group("Locate paint", locate));
        roadside(ring.as(curb));

        CutoutVolume pad;
        pad.half_extents = {halfX + 3, streetY + 3, 1};
        pad.blend_width = 2.5f;
        asset.cutouts.push_back(pad);
        // Open the terrain under the tile so castings and pockets have real depth.
        CutoutVolume pit;
        pit.kind = CutoutVolume::Kind::TunnelHole;
        pit.half_extents = {halfX - .14f, streetY - .14f, .5f};
        pit.radius = 0;
        asset.cutouts.push_back(pit);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 20;
        hint.slope_deg = .3f;
        hint.relief_amplitude = .02f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 6.2f;
        hint.preferred_target_z = .4f;

        geom_ops::populate_surface_attrs(asset);
        colour(asset.meshes[concreteMesh], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            float t = fbm(phase + p * 1.9f, 5), fine = fbm(phase + p * 15, 3), run = fbm(phase + Vec3{p.x * 19, p.y * 2, p.z * 2}, 3);
            Vec4 c = Vec4{.27f, .257f, .226f, .3f} * (1 + .3f * t + .26f * fine);
            // Silt marks the flow line; tyres scuff the curb face.
            float flow = std::exp(-std::pow((p.y - curbY - .03f) / .1f, 2.f)) * (p.z < .06f);
            c = mix(c, {.075f, .062f, .045f, .11f}, saturate(flow * (.75f + 1.2f * t)) * saturate(.4f + wear));
            float scuff = saturate(n.y) * (p.y < curbY + .03f) * smoothstep(0, .3f, fbm(phase + Vec3{p.x * 2.4f, 0, p.z * 34}, 3));
            c = mix(c, {.045f, .043f, .04f, .06f}, .65f * scuff * wear);
            Vec2 q{std::abs(p.x - vault.x) - hatchW / 2, std::abs(p.y - vault.y) - hatchD / 2};
            float steel = std::exp(-22 * std::max(0.f, std::max(q.x, q.y))) * (p.y > gutterY);
            c = mix(c, {.16f, .082f, .04f, .2f}, saturate(steel * (.45f + 1.8f * run + fine)) * wear);
            a.color_jitter = 0;
            return mix(c, {.11f, .098f, .078f, .15f}, saturate(.25f + 1.1f * t) * wear * .6f);
        });
        colour(asset.meshes[leafMesh], [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float t = fbm(phase + p * 3.2f, 4), fine = fbm(phase + p * 17, 3);
            Vec2 q{std::abs(p.x - vault.x), std::abs(p.y - vault.y)};
            float edge = std::max(smoothstep(.55f, .75f, q.x), std::max(smoothstep(.36f, .55f, q.y), 1 - smoothstep(0, .09f, q.x)));
            Vec4 c = Vec4{.19f, .188f, .18f, .19f} * (1 + .22f * t);
            c = mix(c, {.105f, .088f, .066f, .13f}, saturate(.3f + .5f * edge + 1.1f * t + .3f * fine) * wear);
            return mix(c, {.13f, .058f, .027f, .17f}, smoothstep(.42f, .62f, wear * (.2f + .3f * edge) + .8f * fine + .35f * t));
        });
        colour(asset.meshes[postMesh], [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float t = fbm(phase + p * 6, 4), run = fbm(phase + Vec3{p.x * 60, p.y * 60, p.z * 3}, 3);
            Vec4 c = p.x > 0 ? Vec4{.58f, .355f, .025f, .63f} : Vec4{.02f, .085f, .28f, .3f};
            c = mix(c, p.x > 0 ? Vec4{.55f, .43f, .17f, .6f} : Vec4{.11f, .17f, .29f, .32f}, wear * saturate(.35f + .8f * t));
            float splash = std::exp(-7 * std::max(0.f, p.z - .13f));
            return mix(c, {.11f, .085f, .057f, .16f}, saturate(splash * (.8f + 2 * run) + .5f * run * wear));
        });
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                for (auto &a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 5200;
        pack();
    }
    void pack() {
        auto trim = [](Mesh &m) {
            m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit(), m.attrs.shrink_to_fit(), m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit(), m.vertex_albedo.shrink_to_fit();
        };
        for (auto &m : asset.meshes) trim(m);
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes) trim(m);
        for (auto &g : asset.instances) g.transforms.shrink_to_fit(), g.states.shrink_to_fit();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "municipal_manhole_valve_vault";
    asset.category = "structure.utility";
    Vault{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("municipal_manhole_valve_vault", "structure.utility",
                    "Street utility apron with cast sewer manhole, diamond-plate vault hatch and marker posts", generate)
