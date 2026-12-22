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

constexpr float bodyX = 3.08f, sheetY = 1.12f, deck = .28f, rail = 1.9f;
constexpr float bayPitch = (2 * bodyX - .12f) / 12;

struct RollOff {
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

    PartId hull = asset.register_part("Ribbed steel body", "dumpster.body");
    PartId under = asset.register_part("Sills, crossmembers and rollers", "dumpster.undercarriage");
    PartId gate = asset.register_part("Hinged tailgate and latch", "dumpster.gate");
    PartId bail = asset.register_part("Hook-lift bail", "dumpster.lift_point");
    PartId marks = asset.register_part("Stencils and reflective tape", "dumpster.marking");
    PartId load = asset.register_part("Construction debris", "debris.construction");
    PartId ground = asset.register_part("Bearing planks and spill", "ground.gravel");

    Vec3 livery{params.get_float("color_r", .013f), params.get_float("color_g", .049f),
                params.get_float("color_b", .1f)};
    float fill = clampf(params.get_float("fill", 1), 0, 1.15f);

    MaterialId paint = finish(B::StandingSeamSteel, "rolloff_enamel", livery, .16f, .5f, D::CorrugatedMetal, .045f, 40);
    MaterialId liner = finish(B::RustedSteel, "scoured_liner", {.13f, .08f, .055f}, .2f, .62f, D::RustedMetal, .1f, 40, .2f);
    MaterialId oxide = finish(B::RustedSteel, "flaked_oxide", {.085f, .034f, .017f}, .14f, .85f, D::RustedMetal, .2f, 60);
    MaterialId worn = finish(B::GalvanizedSteel, "polished_wear_steel", {.23f, .215f, .2f}, .25f, .42f, D::CorrugatedMetal, .05f, 60, .7f);
    MaterialId stencil = finish(B::LimeMortar, "stencil_white", {.56f, .55f, .51f}, .6f, .6f, D::None);
    MaterialId redTape = finish(B::LimeMortar, "reflective_red", {.4f, .025f, .02f}, .5f, .3f, D::None, 0, 1, 0, .4f);
    MaterialId rubble = finish(B::LimeMortar, "broken_concrete", {.2f, .187f, .163f}, .24f, .9f, D::LimeMortar, .2f, 60);
    MaterialId brick = finish(B::WeatheredRedBrick, "salvage_brick", {.23f, .083f, .05f}, .27f, .88f, D::BrickMasonry, .2f, 45);
    MaterialId pine = finish(B::WeatheredTimber, "framing_lumber", {.38f, .25f, .13f}, .5f, .76f, D::WoodGrain, .08f, 45);
    MaterialId gypsum = finish(B::LimeMortar, "gypsum_board", {.43f, .41f, .37f}, .47f, .92f, D::LimeMortar, .05f, 40);
    MaterialId pvc = finish(B::LimeMortar, "pvc_pipe", {.6f, .6f, .57f}, .64f, .38f, D::None);
    MaterialId copper = finish(B::GalvanizedSteel, "tarnished_copper", {.3f, .13f, .07f}, .5f, .42f, D::CorrugatedMetal, .05f, 50, .8f);
    MaterialId film = finish(B::DarkInterior, "poly_sheeting", {.018f, .018f, .02f}, .03f, .34f, D::None, 0, 1, 0, .3f);
    MaterialId fines = finish(B::LimeMortar, "demolition_fines", {.2f, .17f, .135f}, .25f, .95f, D::SoilGravel, .35f, 36);

    // Loader strikes bow the sheet between the ribs. Decals share the field.
    float dent(Vec3 p) const {
        float bay = std::cos((p.x + bodyX - .06f) / bayPitch * kPi);
        float span = saturate((p.z - .4f) * 3) * saturate((1.78f - p.z) * 5);
        float hit = gradient_noise(phase + Vec3{p.x * 1.6f, p.y > 0 ? 3.f : 19.f, p.z * 2.1f});
        return span * (.026f * hit * (.45f + .55f * bay * bay) - .006f) * (.5f + wear);
    }
    void batter(Mesh &m) const {
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 &p = m.positions[i], &n = m.normals[i];
            if (std::abs(p.y) < 1.05f || std::abs(p.x) > bodyX - .02f) continue;
            float side = p.y > 0 ? 1.f : -1.f, e = .012f, d = dent(p);
            float dx = (dent(p + X * e) - d) / e, dz = (dent(p + Z * e) - d) / e;
            n = normalize(Vec3{n.x - side * n.y * dx, n.y, n.z - side * n.y * dz});
            p.y += side * d;
        }
    }

    void walls(Frame f, Frame in) {
        for (float turn : {0.f, kPi}) {
            auto s = f.local(Mat4::rotation_z(turn));
            s.sheet({0, sheetY, 1.05f}, X * (2 * bodyX), Z * 1.6f, Y, paint);
            in.local(Mat4::rotation_z(turn)).sheet({0, sheetY - .008f, 1.05f}, X * (2 * bodyX), Z * 1.6f, -Y, liner);
            // Rounded rectangular tube, open for a tarp hook every other bay.
            s.box({0, 1.137f, rail - .05f}, {2 * bodyX + .04f, .126f, .1f}, paint, .014f);
            s.box({0, 1.155f, .335f}, {2 * bodyX + .02f, .09f, .13f}, paint, .008f);
            s.box({0, 1.17f, .272f}, {2 * bodyX, .06f, .012f}, paint, .002f);
            for (int i = 0; i <= 12; i++) {
                float u = -bodyX + .06f + i * bayPitch;
                s.prism({{u + .056f, sheetY}, {u + .034f, 1.194f}, {u - .034f, 1.194f}, {u - .056f, sheetY}}, .395f,
                        rail - .1f, paint);
                // Angled foot plate ties each rib to the bottom rail.
                s.local(Mat4::translation({u, 1.165f, .43f}) * Mat4::rotation_x(.5f)).box({}, {.1f, .012f, .1f}, paint, .002f);
            }
        }
        auto nose = f.local(Mat4::rotation_z(-kHalfPi));
        nose.sheet({0, bodyX, 1.05f}, X * 2.24f, Z * 1.6f, Y, paint);
        in.local(Mat4::rotation_z(-kHalfPi)).sheet({0, bodyX - .008f, 1.05f}, X * 2.24f, Z * 1.6f, -Y, liner);
        nose.box({0, bodyX + .012f, rail - .05f}, {2.4f, .12f, .1f}, paint, .014f);
        nose.box({0, bodyX + .026f, .335f}, {2.4f, .09f, .13f}, paint, .008f);
        nose.box({0, bodyX + .026f, 1.12f}, {2.3f, .07f, .11f}, paint, .008f);
        for (float u : {-1.13f, -.72f, .72f, 1.13f})
            nose.box({u, bodyX + .03f, 1.08f}, {.09f, .078f, 1.46f}, paint, .008f);
    }

    void chassis(Frame f, Frame bare) {
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * .46f, .2f}, {2 * bodyX, .11f, .014f}, paint, .002f);
            f.box({0, s * .46f, .05f}, {2 * bodyX, .11f, .014f}, paint, .002f);
            f.box({0, s * .46f, .125f}, {2 * bodyX, .01f, .14f}, paint);
            for (int i = 0; i < 15; i++)
                f.box({-3.f + i * .4286f, s * .46f, .125f}, {.01f, .1f, .138f}, paint);
            // The nose rolls over the truck's rear sill, so its lip is scoured.
            bare.local(Mat4::translation({bodyX - .04f, s * .46f, .09f}) * Mat4::rotation_y(.62f)).box({}, {.16f, .11f, .014f}, worn, .003f);
        }
        for (int i = 0; i < 17; i++) f.box({-3.03f + i * .378f, 0, .24f}, {.052f, 2.26f, .064f}, paint, .004f);
        f.box({0, 0, deck - .004f}, {2 * bodyX, 2.24f, .008f}, paint);
        for (float u : {-2.86f, 2.55f})
            for (float s : {-1.f, 1.f}) {
                float v = s * .93f;
                for (float t : {-.125f, .125f}) {
                    f.box({u, v + t, .17f}, {.17f, .014f, .2f}, paint, .003f);
                    bare.rod({u, v + t * 1.02f, .1f}, {u, v + t * 1.24f, .1f}, .028f, worn, 8);
                }
                bare.rod({u, v - .108f, .096f}, {u, v + .108f, .096f}, .102f, worn, 40);
                bare.rod({u, v - .118f, .096f}, {u, v + .118f, .096f}, .04f, oxide, 20);
            }
    }

    void tailgate(Frame f, Frame bare, Frame inner) {
        auto g = f.as(gate).local(Mat4::rotation_z(kHalfPi));
        auto h = bare.as(gate).local(Mat4::rotation_z(kHalfPi));
        for (float s : {-1.f, 1.f}) g.box({s * 1.145f, bodyX - .02f, 1.09f}, {.11f, .11f, 1.6f}, paint, .01f);
        inner.local(Mat4::rotation_z(kHalfPi)).sheet({0, bodyX + .036f, 1.06f}, X * 2.2f, Z * 1.56f, -Y, liner);
        // A small sag at the latch side leaves an uneven reveal.
        auto d = g.local(Mat4::translation({0, bodyX + .045f, 1.06f}) * Mat4::rotation_y(-.006f));
        d.box({0, 0, 0}, {2.16f, .008f, 1.52f}, paint);
        for (float z : {-.715f, -.36f, 0.f, .36f, .715f})
            d.box({0, .038f, z}, {2.16f, .07f, std::abs(z) > .7f ? .09f : .07f}, paint, .009f);
        for (float u : {-1.035f, -.35f, .35f, 1.035f}) d.box({u, .032f, 0}, {.085f, .058f, 1.42f}, paint, .008f);
        for (float z : {.46f, 1.06f, 1.66f}) {
            h.rod({1.165f, bodyX + .085f, z - .1f}, {1.165f, bodyX + .085f, z + .1f}, .03f, oxide, 18);
            h.rod({1.165f, bodyX + .085f, z + .1f}, {1.165f, bodyX + .085f, z + .118f}, .02f, worn, 12);
            g.box({1.0f, bodyX + .122f, z}, {.31f, .012f, .1f}, paint, .003f);
            g.box({1.16f, bodyX + .05f, z}, {.07f, .06f, .12f}, paint, .004f);
        }
        // Latch post, two hooked cams and the ratchet binder chain.
        h.rod({-1.1f, bodyX + .125f, .38f}, {-1.1f, bodyX + .125f, 1.74f}, .022f, worn, 16);
        for (float z : {.52f, .98f, 1.6f}) {
            h.ring({-1.1f, bodyX + .125f, z - .03f}, Z, .023f, .038f, .06f, oxide, 18);
            h.box({-1.1f, bodyX + .095f, z}, {.05f, .05f, .05f}, oxide, .004f);
        }
        for (float z : {.44f, 1.68f}) h.box({-1.15f, bodyX + .115f, z}, {.12f, .03f, .045f}, worn, .006f);
        h.pipe({{-1.1f, bodyX + .13f, 1.18f}, {-1.02f, bodyX + .15f, 1.14f}, {-.86f, bodyX + .15f, 1.02f}, {-.72f, bodyX + .13f, .98f}}, .014f, worn);
        CurveSet links;
        links.name = "Binder chain";
        links.type = CurveSet::CurveType::RoundBSpline;
        links.material = oxide;
        links.part = gate;
        for (int i = 0; i < 21; i++) {
            float t = float(i) / 20;
            Vec3 c{-1.0f + .7f * t, bodyX + .118f, .8f - .3f * t * (1 - t) - .1f * t};
            std::vector<Vec3> loop;
            for (int j = 0; j <= 9; j++) {
                float a = kTwoPi * j / 8;
                Vec3 q{.026f * std::cos(a), i & 1 ? .013f * std::sin(a) : 0, i & 1 ? 0 : .013f * std::sin(a)};
                loop.push_back(h.xf.transform_point(c + q));
            }
            links.add_strand(loop, std::vector<float>(loop.size(), .0045f), .3f * std::sin(i * 7.f));
        }
        asset.curves.push_back(std::move(links));
    }

    void hook(Frame f, Frame bare) {
        auto n = f.as(bail).local(Mat4::rotation_z(-kHalfPi));
        auto b = bare.as(bail).local(Mat4::rotation_z(-kHalfPi));
        for (float s : {-1.f, 1.f}) {
            n.rod({s * .56f, bodyX + .06f, .31f}, {s * .19f, bodyX + .25f, 1.56f}, .05f, paint, 24);
            n.rod({s * .4f, bodyX + .03f, 1.4f}, {s * .19f, bodyX + .25f, 1.56f}, .034f, paint, 18);
            n.box({s * .56f, bodyX + .05f, .37f}, {.22f, .08f, .2f}, paint, .006f);
            n.box({s * .4f, bodyX + .035f, 1.4f}, {.2f, .02f, .2f}, paint, .004f);
            n.box({s * .19f, bodyX + .235f, 1.57f}, {.024f, .15f, .19f}, paint, .004f);
        }
        n.rod({-.4f, bodyX + .14f, .86f}, {.4f, bodyX + .14f, .86f}, .036f, paint, 18);
        b.rod({-.23f, bodyX + .28f, 1.6f}, {.23f, bodyX + .28f, 1.6f}, .03f, worn, 24);
    }

    // Rungs, tarp cleats, weld beads and the sight-line stencils.
    void fittings(Frame bare) {
        auto b = bare.as(hull);
        Frame decal = group("Stencils and losses", marks);
        CurveSet bead;
        bead.name = "Weld beads";
        bead.type = CurveSet::CurveType::RoundBSpline;
        bead.material = paint;
        bead.part = hull;
        Prototype cleat;
        Frame c{cleat.meshes.emplace_back(), hull};
        cleat.name = "Tarp cleat";
        c.pipe({{0, -.01f, 0}, {0, .03f, 0}, {0, .045f, -.02f}, {0, .043f, -.055f}}, .007f, worn, 8, 4);
        c.box({0, 0, 0}, {.03f, .006f, .03f}, oxide, .001f);
        size_t cleats = repeat(std::move(cleat));
        for (int s : {0, 1}) {
            float side = s ? -1.f : 1.f;
            auto turn = Mat4::rotation_z(s ? kPi : 0);
            for (int i = 0; i < 12; i++) {
                float u = -bodyX + .06f + (i + .5f) * bayPitch;
                asset.instances[cleats].add(turn * at(u, 1.2f, rail - .055f));
                for (float e : {-.208f, .208f}) {
                    Rng r(seed.child("bead", uint64_t(i * 4 + s * 2 + (e > 0))));
                    std::vector<Vec3> pts;
                    std::vector<float> rad;
                    for (float z = .41f; z < 1.79f; z += .021f) {
                        Vec3 p = turn.transform_point({u + e + r.range(-.0016f, .0016f), sheetY, z});
                        p.y += side * dent(p);
                        pts.push_back(p);
                        rad.push_back(r.range(.0032f, .0062f));
                    }
                    bead.add_strand(pts, rad);
                }
            }
            for (int i = 0; i < 4; i++) {
                float z = .55f + i * .32f, u = 2.35f * side;
                b.local(turn).pipe({{u * side - .17f, 1.12f, z}, {u * side - .17f, 1.2f, z}, {u * side - .13f, 1.222f, z}, {u * side + .13f, 1.222f, z}, {u * side + .17f, 1.2f, z}, {u * side + .17f, 1.12f, z}}, .011f, worn, 10, 4);
            }
            Vec3 out{0, side, 0};
            auto bay = [&](int i) { return side * (-bodyX + .06f + (i + .5f) * bayPitch); };
            auto put = [&](int i, float z, std::string_view t, float h, float loss, float weight = .15f) {
                lettering(decal.local(facing({bay(i), side * (sheetY + .0005f), z}, out)), t, h, stencil,
                          seed.child(t, uint64_t(s)), loss * wear, weight);
            };
            put(9, 1.24f, "30", .205f, .14f, .17f);
            put(9, 1.0f, "YD", .15f, .18f, .17f);
            put(4, 1.36f, "R-3047", .066f, .16f, .17f);
            put(6, 1.42f, "DO NOT", .058f, .2f);
            put(6, 1.335f, "OVERFILL", .049f, .2f);
            put(2, .62f, "8620 LB", .054f, .22f);
            put(2, .705f, "TARE", .054f, .22f);
            for (float u : {-3.05f, -2.55f, 2.55f, 3.05f}) {
                auto tape = decal.local(facing({u, side * 1.2005f, .335f}, out));
                for (int k = -2; k <= 2; k++) tape.box({k * .055f, 0, 0}, {.054f, .05f, .0012f}, k & 1 ? stencil : redTape);
            }
        }
        // Chipped enamel concentrates on the ribs and along the bottom rail.
        for (int i = 0; i < int(980 * wear); i++) {
            Rng r(seed.child("chip", uint64_t(i)));
            float side = r.chance(.5f) ? 1.f : -1.f;
            float size = .004f + .03f * std::pow(r.uniform(), 4.f), stretch = r.range(.8f, 2.6f);
            bool low = r.chance(.38f), top = !low && r.chance(.3f);
            int k = r.range_int(0, 12);
            float u = low || top ? r.range(-3.1f, 3.1f) : -bodyX + .06f + k * bayPitch + r.range(-.026f, .026f);
            float z = low ? r.range(.285f, .385f) : top ? r.range(1.82f, 1.88f) : r.range(.48f, 1.76f);
            float y = side * (low || top ? 1.2003f : 1.1945f);
            // The remainder pepper the open sheet, denser near the floor line.
            if (i % 5 > 2) {
                u = r.range(-3.f, 3.f);
                z = lerpf(.42f, 1.76f, std::pow(r.uniform(), 1.9f));
                y = side * (sheetY + .0004f);
                size *= .6f;
            }
            flake(decal.local(facing({u, y, z}, {0, side, 0})), r, {size, size * stretch}, oxide, .0007f, r.range(-.5f, .5f));
        }
        batter(decal.m);
        asset.curves.push_back(std::move(bead));
    }

    float heap(float x, float y) const {
        float u = std::abs(x) / 3.2f, v = std::abs(y) / 1.12f;
        float crown = std::max(0.f, 1 - std::pow(u, 3.2f)) * std::max(0.f, 1 - std::pow(v, 2.4f));
        float lumps = fbm(phase + Vec3{x * .8f, y * .9f, 1}, 4);
        return deck + .06f + fill * (.98f + .56f * crown + .42f * lumps + .09f * gradient_noise(phase + Vec3{x * 4.4f, y * 4.4f, 5}));
    }
    Vec3 slope(float x, float y) const {
        float e = .08f;
        return normalize(Vec3{heap(x - e, y) - heap(x + e, y), heap(x, y - e) - heap(x, y + e), 2 * e});
    }
    // Rest an item on the heap; the caller's half lengths keep it inside the walls.
    Mat4 rest(Rng &r, float length, float lift, float tilt) const {
        float yaw = r.range(-1.f, 1.f);
        yaw = yaw * yaw * yaw * 1.5f + (r.chance(.16f) ? 1.1f : 0);
        float reachX = std::abs(std::cos(yaw)) * length * .5f, reachY = std::abs(std::sin(yaw)) * length * .5f;
        float x = r.range(-1.f, 1.f) * std::max(.05f, 2.84f - reachX);
        float y = r.range(-1.f, 1.f) * std::max(.03f, .98f - reachY);
        float pitch = r.normal(0, tilt), roll = r.normal(0, tilt * 1.6f);
        Vec3 n = slope(x, y), along = normalize(Vec3{std::cos(yaw), std::sin(yaw), 0});
        along = normalize(along - n * dot(along, n));
        return Mat4::from_basis(along, cross(n, along), n, {x, y, heap(x, y) + lift}) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll);
    }
    InstanceState tone(Rng &r, float lo, float hi, float hue = .05f) const {
        InstanceState s;
        float t = r.range(lo, hi), a = r.range(-hue, hue);
        s.tint_scale = {t * (1 + a), t, t * (1 - a)};
        s.nir_scale = t;
        return s;
    }

    void debris() {
        auto bed = grid(170, 60, fines, load, [&](float u, float v) {
            float x = (u - .5f) * (2 * bodyX - .03f), y = (v - .5f) * 2.2f;
            return Vec3{x, y, heap(x, y)};
        });
        colour(bed, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float t = fbm(phase + p * 2.2f, 4), k = gradient_noise(phase + p * 9);
            Vec4 c = mix({.2f, .17f, .135f, .25f}, {.27f, .25f, .22f, .3f}, smoothstep(0, .35f, t));
            return mix(c, {.12f, .075f, .045f, .17f}, smoothstep(.05f, .4f, k - t));
        });
        bed.name = "Demolition fines";
        asset.meshes.push_back(std::move(bed));

        auto kind = [&](const char *name, auto build) {
            Prototype p;
            p.name = name;
            Frame f{p.meshes.emplace_back(), load};
            build(f, p);
            return repeat(std::move(p));
        };
        // Angular slab fragments: a jittered block cut by cleavage planes.
        std::array<size_t, 5> chunk;
        for (size_t i = 0; i < chunk.size(); i++)
            chunk[i] = kind("Broken concrete", [&](Frame f, Prototype &p) {
                RockOptions o;
                o.subdivisions = 3;
                o.fracture_planes = 9;
                o.fracture_strength = .5f;
                o.ridge_strength = .05f;
                o.flatten_bottom = .3f;
                o.material = rubble;
                o.part = load;
                f.add(geom_ops::make_displaced_rock(seed.child("chunk", i), {1, .8f, .42f}, o));
                if (i > 1) return;
                CurveSet bar;
                bar.type = CurveSet::CurveType::RoundBSpline;
                bar.material = oxide;
                bar.part = load;
                bar.add_strand({{.5f, .1f, 0}, {.9f, .12f, .02f}, {1.4f, .22f, .1f}, {1.75f, .5f, .3f}}, {.035f, .035f, .035f, .035f});
                bar.add_strand({{.5f, -.3f, 0}, {.9f, -.3f, .02f}, {1.3f, -.42f, .02f}, {1.5f, -.75f, -.1f}}, {.035f, .035f, .035f, .035f});
                p.curves.push_back(std::move(bar));
            });
        auto bricks = kind("Common brick", [&](Frame f, Prototype &) {
            f.box({}, {.2f, .095f, .06f}, brick, .004f);
            f.box({.01f, .004f, .031f}, {.15f, .07f, .007f}, rubble, .003f);
        });
        auto bat = kind("Brick bat", [&](Frame f, Prototype &) {
            f.prism({{-.05f, -.047f}, {.03f, -.047f}, {.062f, -.01f}, {.044f, .02f}, {.02f, .047f}, {-.05f, .047f}}, -.03f, .03f, brick);
        });
        std::array<size_t, 3> stud;
        for (size_t i = 0; i < stud.size(); i++)
            stud[i] = kind("Framing offcut", [&](Frame f, Prototype &) {
                f.step = .045f;
                f.box({}, {1, .089f, .038f}, pine, .003f);
                Vec3 k = phase + Vec3{0, 0, float(i) * 9};
                colour(f.m, [&](Vec3 p, Vec3 n, SurfaceAttrs &) {
                    float g = fbm(k + Vec3{p.x * 1.3f, p.y * 60, p.z * 60}, 3), end = std::abs(n.x) > .8f;
                    float old = smoothstep(.1f, .5f, wear * .6f + fbm(k + p * 3, 2));
                    Vec4 c = mix({.41f, .275f, .145f, .52f}, {.25f, .19f, .13f, .36f}, old);
                    return c * (1 + .5f * g - .2f * end);
                });
            });
        std::array<size_t, 3> board;
        for (size_t i = 0; i < board.size(); i++)
            board[i] = kind("Drywall scrap", [&](Frame f, Prototype &) {
                Rng r(seed.child("board", i));
                std::vector<Vec2> s;
                for (int j = 0; j < 7; j++) {
                    float a = kTwoPi * (float(j) + r.range(-.25f, .25f)) / 7, q = r.range(.72f, 1.f);
                    s.push_back({.5f * q * std::cos(a), .34f * q * std::sin(a)});
                }
                f.prism(s, -.0063f, .0058f, gypsum);
                for (Vec2 &p : s) p *= .994f;
                f.prism(s, .0058f, .0066f, gypsum, .3f);
                f.prism(s, -.0072f, -.0063f, pine, -.4f);
            });
        auto ply = kind("Sheathing offcut", [&](Frame f, Prototype &) {
            f.prism({{-.5f, -.3f}, {.42f, -.3f}, {.5f, -.12f}, {.36f, .3f}, {-.5f, .24f}}, -.006f, .006f, pine, -.3f);
        });
        auto drain = kind("PVC drain", [&](Frame f, Prototype &) {
            f.ring({-.5f, 0, 0}, X, .024f, .028f, 1, pvc, 20);
            f.ring({.4f, 0, 0}, X, .027f, .034f, .1f, pvc, 20);
        });
        auto conduit = kind("Bent conduit", [&](Frame f, Prototype &) {
            f.pipe({{-.7f, 0, 0}, {.1f, 0, 0}, {.45f, .03f, .05f}, {.62f, .06f, .3f}}, .011f, worn, 8, 6);
        });
        auto tube = kind("Copper line", [&](Frame f, Prototype &) {
            f.pipe({{-.5f, 0, 0}, {0, .02f, 0}, {.3f, .1f, .03f}, {.4f, .3f, .02f}}, .008f, copper, 8, 6);
        });
        auto sack = kind("Contractor bag", [&](Frame f, Prototype &) {
            RockOptions o;
            o.subdivisions = 4;
            o.fracture_planes = 0;
            o.ridge_strength = .17f;
            o.material = film;
            o.part = load;
            f.add(geom_ops::make_displaced_rock(seed.child("sack"), {.34f, .27f, .2f}, o));
        });
        std::array<size_t, 3> chip;
        for (size_t i = 0; i < chip.size(); i++)
            chip[i] = kind("Rubble chip", [&](Frame f, Prototype &) {
                RockOptions o;
                o.subdivisions = 1;
                o.fracture_strength = .5f;
                o.material = i == 1 ? brick : rubble;
                o.part = load;
                f.add(geom_ops::make_displaced_rock(seed.child("chip rock", i), {1, .8f, .6f}, o));
            });

        auto scatter = [&](const char *tag, int n, auto place) {
            for (int i = 0; i < int(n * std::min(1.f, fill + .1f)); i++) {
                Rng r(seed.child(tag, uint64_t(i)));
                place(r, i);
            }
        };
        scatter("chunks", 88, [&](Rng &r, int) {
            float s = .07f + .2f * std::pow(r.uniform(), 2.f);
            Mat4 m = rest(r, 2 * s, .12f * s, .35f);
            size_t k = size_t(r.range_int(0, 4));
            asset.instances[chunk[k]].add(m * Mat4::scale(s), tone(r, .7f, 1.3f));
        });
        scatter("bricks", 190, [&](Rng &r, int i) {
            Mat4 m = rest(r, .22f, .02f, .4f);
            asset.instances[i % 3 ? bricks : bat].add(m, tone(r, .65f, 1.3f, .12f));
        });
        scatter("studs", 46, [&](Rng &r, int i) {
            float len = i < 9 ? r.range(1.7f, 2.4f) : r.range(.35f, 1.5f);
            Mat4 m = rest(r, len, r.range(.02f, .09f), .1f);
            asset.instances[stud[size_t(i % 3)]].add(m * Mat4::scale({len, i % 5 ? 1.f : 1.57f, 1}), tone(r, .6f, 1.12f));
        });
        scatter("boards", 22, [&](Rng &r, int i) {
            float s = r.range(.3f, 1.f);
            Mat4 m = rest(r, s, r.range(.02f, .06f), .2f);
            asset.instances[board[size_t(i % 3)]].add(m * Mat4::rotation_x(i % 4 ? 0 : kPi) * Mat4::scale({s, s, 1}), tone(r, .78f, 1.05f));
        });
        scatter("ply", 6, [&](Rng &r, int) {
            float s = r.range(.45f, .9f);
            Mat4 m = rest(r, s, .05f, .14f);
            asset.instances[ply].add(m * Mat4::scale({s, s, 1}), tone(r, .6f, 1.f));
        });
        scatter("pvc", 7, [&](Rng &r, int) {
            float s = r.range(.6f, 1.9f);
            Mat4 m = rest(r, s, .06f, .1f);
            asset.instances[drain].add(m * Mat4::scale({s, 1, 1}), tone(r, .7f, 1.f));
        });
        scatter("conduit", 6, [&](Rng &r, int) {
            Mat4 m = rest(r, 1.4f, .07f, .12f);
            asset.instances[conduit].add(m, tone(r, .6f, 1.f));
        });
        scatter("copper", 5, [&](Rng &r, int) {
            Mat4 m = rest(r, 1.f, .06f, .12f);
            asset.instances[tube].add(m, tone(r, .7f, 1.f));
        });
        scatter("sacks", 4, [&](Rng &r, int) { asset.instances[sack].add(rest(r, .7f, .06f, .2f)); });
        scatter("chips", 2600, [&](Rng &r, int) {
            float s = .008f + .032f * std::pow(r.uniform(), 2.5f);
            Mat4 m = rest(r, s, .3f * s, .5f);
            size_t k = size_t(r.range_int(0, 2));
            asset.instances[chip[k]].add(m * Mat4::scale(s), tone(r, .6f, 1.35f, .1f));
        });

        // Bearing planks spread the roller load, and a little spill marks the last fill.
        for (float u : {-2.86f, 2.55f})
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("plank", uint64_t((u > 0) * 2 + (s > 0))));
                float yaw = r.range(-.08f, .08f), slip = r.range(-.05f, .05f);
                Mat4 m = at(u + slip, s * .93f, -.021f) * Mat4::rotation_z(yaw) * Mat4::scale({.62f, 3.2f, 1.05f});
                InstanceState st = tone(r, .42f, .6f);
                st.part_override = ground;
                asset.instances[stud[0]].add(m, st);
            }
        scatter("spill", 420, [&](Rng &r, int i) {
            float side = r.chance(.62f) ? 1.f : -1.f;
            float x = r.range(-3.2f, 3.2f), y = side * (1.02f + std::abs(r.normal(0, .14f)));
            y = clampf(y, -1.33f, 1.33f);
            float s = .005f + .022f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
            InstanceState st = tone(r, .55f, 1.2f, .1f);
            st.part_override = ground;
            if (i < 5) asset.instances[bat].add(at(x, y, .022f) * Mat4::rotation_z(yaw), st);
            else asset.instances[chip[size_t(i % 3)]].add(at(x, y, .25f * s) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        });
    }

    Vec4 enamel(Vec3 p, Vec3 n, SurfaceAttrs &a) const {
        float broad = fbm(phase + p * 1.7f, 4), fine = fbm(phase + p * 8.5f, 3);
        float run = fbm(phase + Vec3{p.x * 15, p.y * 15, p.z * .9f}, 3);
        float low = std::exp(-3.4f * std::max(0.f, p.z - .24f)), sky = saturate(n.z);
        float corner = saturate(1.4f * a.curvature), seam = 1 - a.ao;
        float high = smoothstep(1.76f, 1.9f, p.z);
        // Water collects on the bottom rail, behind the ribs and under the top tube.
        float toe = 1 - smoothstep(.3f, .75f, p.z), sheet = std::abs(p.y) < 1.15f ? smoothstep(1.2f, 1.8f, p.z) : 0;
        float decay = wear * (.3f + .34f * low + .2f * toe + .4f * corner + .26f * seam + .17f * high + .3f * sky) +
                      (.55f + .25f * toe) * fine + .1f * broad + (.3f + .5f * toe + .3f * sheet) * run;
        float rust = smoothstep(.5f, .58f, decay), halo = smoothstep(.3f, .5f, decay);
        Vec4 base(livery, .75f * livery.z + .06f);
        // Ultraviolet chalks the resin; road film greys the sheltered faces.
        base = mix(base, {.09f, .118f, .137f, .16f}, wear * (.08f + .25f * sky + .25f * std::max(0.f, broad)));
        base = base * (1 + .35f * broad + .45f * run + .12f * fine);
        Vec4 oxideTone = mix({.05f, .022f, .013f, .09f}, {.115f, .044f, .02f, .17f}, saturate(.45f + 1.6f * fine));
        Vec4 c = mix(base, {.085f, .052f, .036f, .14f}, .55f * halo * wear);
        c = mix(c, oxideTone, rust);
        float mud = saturate(1.5f * std::exp(-7 * std::max(0.f, p.z - .16f)) * (1 + 1.2f * fine) + .12f * std::max(0.f, fine)) * (.35f + .5f * wear);
        c = mix(c, {.17f, .137f, .098f, .23f}, saturate(mud));
        a.wear = .4f * rust;
        return c;
    }

    void build() {
        asset.meshes.reserve(12);
        asset.curves.reserve(4);
        Frame shell = group("Painted shell", hull);
        shell.step = .024f;
        Frame inner = group("Scoured liner", hull);
        inner.step = .06f;
        Frame bare = group("Running gear and hardware", under);
        walls(shell, inner);
        inner.sheet({0, 0, deck + .004f}, X * (2 * bodyX), Y * 2.24f, Z, liner);
        Frame keel = shell.as(under);
        keel.step = .05f;
        chassis(keel, bare);
        tailgate(shell, bare, inner);
        hook(shell, bare);
        batter(shell.m);
        batter(inner.m);
        fittings(bare);
        if (fill > .02f) debris();

        CutoutVolume pad;
        pad.half_extents = {3.6f, 1.5f, 1};
        pad.blend_width = 1.6f;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 26;
        hint.slope_deg = .5f;
        hint.relief_amplitude = .09f;
        hint.ground_material = mat_id(B::GravelRoad);
        hint.accent_material = mat_id(B::GravelRoad);
        hint.accent_radius = 3.4f;
        hint.grass_density = .5f;
        hint.preferred_camera_dist = 10;
        hint.preferred_target_z = .95f;

        geom_ops::populate_surface_attrs(asset);
        colour(shell.m, [&](Vec3 p, Vec3 n, SurfaceAttrs &a) { return enamel(p, n, a); });
        colour(inner.m, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float scour = fbm(phase + Vec3{p.x * 1.2f, p.y * 4, p.z * 9}, 4), t = fbm(phase + p * 5, 3);
            Vec4 c = mix({.085f, .037f, .018f, .13f}, {.19f, .085f, .036f, .23f}, saturate(.5f + 1.5f * t));
            return mix(c, {.17f, .16f, .15f, .2f}, smoothstep(.02f, .3f, scour));
        });
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                for (auto &a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 3910 + 7400 * fill;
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
    asset.asset_name = "roll_off_construction_dumpster";
    asset.category = "structure.utility";
    RollOff{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("roll_off_construction_dumpster", "structure.utility",
                    "30-yard hook-lift roll-off container heaped with demolition debris", generate)
