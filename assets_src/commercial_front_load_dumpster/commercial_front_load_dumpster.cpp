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

// Six cubic yards: 72 in wide, 66 in deep, higher at the hinge than at the lip.
constexpr float halfW = .915f, backY = -.84f, frontY = .84f, rearTop = 1.72f, frontTop = 1.27f, floorZ = .2f;
constexpr float apron = .02f;

struct Bins {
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

    PartId body = asset.register_part("Welded steel body", "dumpster.body");
    PartId sleeve = asset.register_part("Fork sleeves", "dumpster.lift_point");
    PartId lidding = asset.register_part("Ribbed plastic lids", "dumpster.lid");
    PartId castors = asset.register_part("Swivel casters", "dumpster.caster");
    PartId marks = asset.register_part("Warning markings", "dumpster.marking");
    PartId bagged = asset.register_part("Bagged refuse and cartons", "debris.refuse");
    PartId slab = asset.register_part("Stained enclosure apron", "ground.concrete");
    PartId stops = asset.register_part("Precast wheel stops", "ground.wheel_stop");
    PartId litter = asset.register_part("Leaves and litter", "ground.litter");
    PartId weeds = asset.register_part("Joint weeds", "vegetation.grass");

    float ajar = clampf(params.get_float("lid_angle", 15), 0, 100);
    MaterialId green = finish(B::StandingSeamSteel, "dumpster_green", {.016f, .058f, .032f}, .11f, .48f, D::CorrugatedMetal, .05f, 40);
    MaterialId navy = finish(B::StandingSeamSteel, "dumpster_blue", {.018f, .05f, .115f}, .13f, .48f, D::CorrugatedMetal, .05f, 40);
    MaterialId liner = finish(B::RustedSteel, "greasy_liner", {.06f, .038f, .026f}, .1f, .6f, D::RustedMetal, .1f, 40, .1f);
    MaterialId oxide = finish(B::RustedSteel, "flaked_oxide", {.085f, .034f, .017f}, .14f, .85f, D::RustedMetal, .2f, 60);
    MaterialId zinc = finish(B::GalvanizedSteel, "caster_zinc", {.29f, .285f, .27f}, .27f, .46f, D::CorrugatedMetal, .05f, 60, .75f);
    MaterialId tyre = finish(B::DarkInterior, "caster_rubber", {.03f, .029f, .028f}, .04f, .8f, D::LimeMortar, .04f, 60);
    // Hail and grit roughen the lids until they lose most of their Fresnel gloss.
    MaterialId polyethylene() {
        auto m = asset.custom_materials.get(finish(B::DarkInterior, "lid_polyethylene", {.012f, .012f, .013f}, .024f, .74f, D::SoilGravel, .02f, 30));
        m.ior = 1.26f;
        return asset.custom_materials.set_material(m);
    }
    MaterialId poly = polyethylene();
    MaterialId film = finish(B::DarkInterior, "bin_liner_film", {.013f, .013f, .015f}, .025f, .27f, D::None, 0, 1, 0, .4f);
    MaterialId clear = finish(B::LimeMortar, "white_bin_liner", {.5f, .5f, .48f}, .55f, .35f, D::None, 0, 1, 0, .2f);
    MaterialId carton = finish(B::WeatheredTimber, "corrugated_carton", {.29f, .185f, .095f}, .42f, .88f, D::LimeMortar, .03f, 30);
    MaterialId white = finish(B::LimeMortar, "stencil_white", {.55f, .54f, .5f}, .6f, .6f, D::None);
    MaterialId yellow = finish(B::LimeMortar, "hazard_yellow", {.56f, .33f, .02f}, .6f, .55f, D::None);
    MaterialId black = finish(B::DarkInterior, "sign_black", {.02f, .02f, .02f}, .03f, .6f, D::None);
    MaterialId paving = finish(B::LimeMortar, "broomed_concrete", {.29f, .277f, .245f}, .32f, .88f, D::LimeMortar, .1f, 90);
    MaterialId joint = finish(B::DarkInterior, "joint_filler", {.045f, .041f, .036f}, .06f, .95f, D::SoilGravel, .1f, 60);
    MaterialId leaf = finish(B::PineDuffLitter, "dry_leaf", {.17f, .092f, .035f}, .36f, .8f, D::None);

    struct Bin {
        Mat4 xf;
        MaterialId paint;
        Vec3 rgb;
        float lift[2];
        std::string code;
        Mesh *mesh = nullptr;
    };
    std::array<Bin, 2> bins{{{at(-1.17f, .03f, apron) * Mat4::rotation_z(.021f), green, {.016f, .058f, .032f}, {ajar, 0}, "6YD 4417", nullptr},
                             {at(1.2f, -.04f, apron) * Mat4::rotation_z(-.038f), navy, {.018f, .05f, .115f}, {0, 1.6f}, "6YD 2086", nullptr}}};

    float roof(float y) const { return lerpf(rearTop, frontTop, saturate((y - backY) / (frontY - backY))); }

    // Side skins bow outward and carry shallow knocks; decals follow the same field.
    float bulge(float side, float y, float z) const {
        float u = saturate((y - backY) / (frontY - backY)), v = saturate((z - floorZ) / (roof(y) - floorZ));
        return std::sin(u * kPi) * std::sin(v * kPi) * (.008f + .014f * gradient_noise(phase + Vec3{side * 8, y * 2.2f, z * 2.2f}));
    }

    void shell(Bin &bin, Frame f, Frame in, Frame bare) {
        const MaterialId p = bin.paint;
        f.xf = in.xf = bare.xf = bin.xf;
        float slope = std::atan2(rearTop - frontTop, frontY - backY), run = std::hypot(rearTop - frontTop, frontY - backY);
        // Trapezoidal side skins with a pressed diagonal stiffener.
        auto skin = [&](Frame s, float x, float out) {
            Mesh m = grid(62, 54, s.step > .05f ? liner : p, body, [&](float u, float v) {
                float y = lerpf(backY, frontY, u);
                float z = lerpf(floorZ, roof(y), v);
                float side = x > 0 ? 1.f : -1.f;
                return Vec3{x + side * bulge(side, y, z), y, z};
            });
            if (out * x < 0)
                for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            s.add(m);
        };
        for (float s : {-1.f, 1.f}) {
            skin(f, s * halfW, 1);
            skin(in, s * (halfW - .006f), -1);
            // Rolled channel around the opening and doubled corner posts.
            f.local(Mat4::translation({s * (halfW + .014f), 0, .5f * (rearTop + frontTop) - .02f}) * Mat4::rotation_x(-slope))
                .box({}, {.055f, run + .03f, .055f}, p, .009f);
            f.box({s * (halfW - .006f), frontY + .004f, .5f * (floorZ + frontTop)}, {.06f, .06f, frontTop - floorZ}, p, .01f);
            f.box({s * (halfW - .006f), backY - .004f, .5f * (floorZ + rearTop)}, {.06f, .06f, rearTop - floorZ}, p, .01f);
            f.box({s * (halfW + .012f), 0, floorZ + .03f}, {.05f, frontY - backY, .06f}, p, .008f);
            for (float y : {-.5f, .5f}) f.box({s * (halfW + .016f), y, .98f}, {.05f, .07f, .5f}, p, .008f);
            // Open rectangular pockets take the truck's forks.
            auto k = f.as(sleeve).offset(s * (halfW + .092f), -.03f, .69f);
            for (float t : {-1.f, 1.f}) {
                k.box({0, 0, t * .087f}, {.15f, 1.42f, .009f}, p, .002f);
                k.box({t * .073f, 0, 0}, {.009f, 1.42f, .17f}, p, .002f);
                k.box({0, t * .71f, .097f}, {.17f, .05f, .016f}, p, .003f);
                k.box({s * .084f, t * .71f, 0}, {.016f, .05f, .2f}, p, .003f);
                k.box({0, t * .71f, -.097f}, {.17f, .05f, .016f}, p, .003f);
            }
        }
        f.sheet({0, frontY, .5f * (floorZ + frontTop)}, X * (2 * halfW), Z * (frontTop - floorZ), Y, p);
        f.sheet({0, backY, .5f * (floorZ + rearTop)}, X * (2 * halfW), Z * (rearTop - floorZ), -Y, p);
        in.sheet({0, frontY - .006f, .5f * (floorZ + frontTop)}, X * (2 * halfW), Z * (frontTop - floorZ), -Y, liner);
        in.sheet({0, backY + .006f, .5f * (floorZ + rearTop)}, X * (2 * halfW), Z * (rearTop - floorZ), Y, liner);
        in.sheet({0, 0, floorZ + .008f}, X * (2 * halfW), Y * (frontY - backY), Z, liner);
        f.box({0, 0, floorZ}, {2 * halfW, frontY - backY, .012f}, p);
        f.box({0, frontY + .016f, frontTop - .028f}, {2 * halfW + .08f, .06f, .06f}, p, .01f);
        f.box({0, backY - .012f, rearTop - .02f}, {2 * halfW + .08f, .06f, .055f}, p, .009f);
        f.box({0, frontY + .02f, .74f}, {2 * halfW - .06f, .045f, .09f}, p, .012f);
        f.box({0, frontY + .02f, floorZ + .035f}, {2 * halfW + .02f, .05f, .07f}, p, .009f);
        for (float x : {-.46f, .46f}) f.box({x, frontY + .014f, .48f}, {.06f, .035f, .46f}, p, .008f);
        for (float s : {-1.f, 1.f}) f.box({s * .62f, 0, floorZ - .03f}, {.09f, 1.6f, .05f}, p, .006f);

        // Lid rod, its welded lugs and the drain plug at the low corner.
        bare.rod({-halfW + .01f, backY - .05f, rearTop + .028f}, {halfW - .01f, backY - .05f, rearTop + .028f}, .0125f, zinc, 14);
        for (float x : {-.86f, -.43f, 0.f, .43f, .86f}) f.box({x, backY - .045f, rearTop + .012f}, {.012f, .06f, .07f}, p, .003f);
        bare.ring({.66f, frontY + .008f, floorZ + .12f}, Y, .03f, .052f, .045f, oxide, 24);
        bare.rod({.66f, frontY + .01f, floorZ + .12f}, {.66f, frontY + .07f, floorZ + .12f}, .031f, zinc, 6);
        // Hasp plate with a hanging padlock eye.
        bare.box({0, frontY + .052f, frontTop - .075f}, {.09f, .008f, .12f}, zinc, .002f);
        bare.pipe({{-.018f, frontY + .06f, frontTop - .1f}, {-.018f, frontY + .1f, frontTop - .1f}, {.018f, frontY + .1f, frontTop - .1f}, {.018f, frontY + .06f, frontTop - .1f}}, .006f, zinc, 8);
    }

    // Rotationally moulded lid: four pressed ribs, a rolled lip and a slight sag.
    void lid(const Bin &bin, int which, Frame f) {
        float side = which ? 1.f : -1.f, open = deg_to_rad(bin.lift[which]);
        float slope = std::atan2(rearTop - frontTop, frontY - backY);
        float len = std::hypot(rearTop - frontTop, frontY - backY) + .1f, w = halfW - .012f;
        Vec3 k = phase + Vec3{side * 5, bin.xf.m[3], 0};
        auto top = [&](float u, float v) {
            float x = (u - .5f) * w, y = v * len;
            float band = std::abs(std::remainder(x, w / 4.4f));
            float rib = smoothstep(.062f, .034f, band);
            rib = 1 - smoothstep(.03f, .058f, band);
            rib *= smoothstep(.05f, .13f, y) * (1 - smoothstep(len - .15f, len - .07f, y));
            float rim = std::max(smoothstep(.47f, .488f, std::abs(u - .5f)), smoothstep(len - .05f, len - .03f, y));
            float sag = -.024f * std::sin(v * kPi) * std::sin(u * kPi) + .011f * gradient_noise(k + Vec3{x * 2.4f, y * 2, 0});
            float curl = .02f * (u - .5f) * (u - .5f) * v * (1 + 8 * bin.lift[which] / 90);
            return Vec3{x, y, .024f + .021f * rib + .012f * rim + sag + curl};
        };
        auto edge = [&](Vec3 p) { return Vec3{p.x, p.y, p.z - .036f}; };
        auto g = f.as(lidding).local(bin.xf * Mat4::translation({side * (.5f * w + .006f), backY - .05f, rearTop + .028f}) * Mat4::rotation_x(open - slope));
        Mesh m = grid(84, 96, poly, lidding, top);
        g.add(m);
        Mesh under = grid(28, 32, poly, lidding, [&](float u, float v) {
            Vec3 p = top(1 - u, v);
            p.z -= .006f;
            return p;
        });
        g.add(under);
        for (int e = 0; e < 4; e++)
            g.add(grid(80, 1, poly, lidding, [&](float u, float v) {
                float s = e & 1 ? 1 - u : u;
                Vec3 p = e < 2 ? top(s, float(e & 1)) : top(float(e & 1), 1 - s);
                return v > .5f ? p : edge(p);
            }));
        for (float x : {-.36f, .36f}) {
            g.ring({x - .045f, 0, 0}, X, .013f, .024f, .09f, poly, 18);
            g.box({x, .035f, .012f}, {.09f, .06f, .018f}, poly, .004f);
        }
        // Moulded pull handle on the front lip.
        g.pipe({{-.09f, len - .01f, .02f}, {-.075f, len + .035f, .016f}, {.075f, len + .035f, .016f}, {.09f, len - .01f, .02f}}, .011f, poly, 10);
    }

    size_t caster() {
        Prototype p;
        p.name = "Swivel caster";
        Frame f{p.meshes.emplace_back(), castors};
        f.rod({-.028f, .035f, .078f}, {.028f, .035f, .078f}, .078f, tyre, 40);
        f.ring({-.031f, .035f, .078f}, X, .012f, .05f, .062f, zinc, 32);
        f.rod({-.052f, .035f, .078f}, {.052f, .035f, .078f}, .011f, zinc, 8);
        for (float s : {-1.f, 1.f})
            f.local(Mat4::translation({s * .041f, .018f, .112f}) * Mat4::rotation_x(.35f)).box({}, {.006f, .058f, .1f}, oxide, .002f);
        f.box({0, 0, .157f}, {.09f, .078f, .007f}, oxide, .002f);
        f.rod({0, 0, .155f}, {0, 0, .172f}, .034f, zinc, 24);
        f.box({0, 0, .176f}, {.13f, .11f, .009f}, oxide, .002f);
        for (float x : {-.05f, .05f})
            for (float y : {-.04f, .04f}) f.rod({x, y, .165f}, {x, y, .173f}, .009f, zinc, 6);
        return repeat(std::move(p));
    }

    void warnings(Frame decal) {
        for (size_t b = 0; b < bins.size(); b++) {
            auto &bin = bins[b];
            auto d = decal.local(bin.xf);
            Seed key = seed.child("stencil", b);
            auto front = d.local(facing({0, frontY + .0006f, 1.02f}, Y));
            lettering(front.offset(-.43f, .09f, 0), "NO PARKING", .06f, white, key.child("a"), .26f * wear);
            lettering(front.offset(-.43f, 0, 0), "IN FRONT", .06f, white, key.child("b"), .3f * wear);
            lettering(front.offset(-.43f, -.075f, 0), "OF CONTAINER", .045f, white, key.child("c"), .3f * wear);
            // Pressure-sensitive caution placard, pictogram bar over two lines.
            auto sign = front.offset(.45f, .015f, .001f);
            sign.box({}, {.4f, .23f, .001f}, yellow);
            sign.box({0, .078f, .0008f}, {.38f, .058f, .001f}, black);
            lettering(sign.offset(0, .078f, .0014f), "CAUTION", .038f, yellow, key.child("d"), .08f * wear);
            lettering(sign.offset(0, .018f, .0008f), "DO NOT PLAY", .032f, black, key.child("e"), .1f * wear);
            lettering(sign.offset(0, -.032f, .0008f), "ON OR AROUND", .032f, black, key.child("f"), .1f * wear);
            lettering(sign.offset(0, -.08f, .0008f), "CONTAINER", .032f, black, key.child("g"), .1f * wear);
            lettering(d.local(facing({.0f, frontY + .0006f, .47f}, Y)), bin.code, .078f, white, key.child("h"), .3f * wear);
            for (float s : {-1.f, 1.f})
            {
                Mesh m;
                lettering(Frame{m, marks, facing({s * halfW, 0, 1.2f}, X * s)}, "6 YARD", .1f, white, key.child("side", s > 0), .25f * wear);
                for (Vec3 &p : m.positions) p.x += s * bulge(s, p.y, p.z);
                d.add(m);
            }
            lettering(d.local(facing({0, backY - .0006f, 1.1f}, -Y)), bin.code, .12f, white, key.child("back"), .3f * wear);
            // Fork strikes and hauling scuffs.
            for (int i = 0; i < int(300 * wear); i++) {
                Rng r(key.child("chip", uint64_t(i)));
                float size = .003f + .024f * std::pow(r.uniform(), 4.f), stretch = r.range(.5f, 2.4f), tint = r.range(-.5f, .5f);
                float t = r.uniform(), v = r.uniform();
                int where = r.range_int(0, 4);
                float s = r.chance(.5f) ? 1.f : -1.f;
                Mat4 face = where == 0 ? facing({s * (halfW + .1735f), lerpf(-.72f, .66f, t), lerpf(.61f, .77f, v)}, X * s)
                          : where == 1 ? facing({lerpf(-.9f, .9f, t), frontY + .0462f, lerpf(1.22f, 1.262f, v)}, Y)
                          : where == 2 ? facing({lerpf(-.85f, .85f, t), frontY + .0427f, lerpf(.71f, .775f, v)}, Y)
                          : where == 3 ? facing({lerpf(-.85f, .85f, t), frontY + .0452f, lerpf(.21f, .265f, v)}, Y)
                                       : facing({lerpf(-.85f, .85f, t), frontY + .0007f, lerpf(.3f, 1.2f, v * v)}, Y);
                flake(d.local(face), r, {size, size * stretch}, oxide, .0007f, tint);
            }
        }
    }

    void refuse() {
        std::array<size_t, 4> sack;
        for (size_t i = 0; i < sack.size(); i++) {
            Prototype p;
            p.name = "Tied refuse sack";
            RockOptions o;
            o.subdivisions = 5;
            o.fracture_planes = 0;
            o.ridge_strength = .1f;
            o.micro_roughness = 0;
            o.material = i == 3 ? clear : film;
            o.part = bagged;
            auto m = geom_ops::make_displaced_rock(seed.child("sack", i), Vec3(1), o);
            Vec3 k = phase * float(i + 1);
            // Creases gather toward the knot.
            for (Vec3 &v : m.positions) {
                Vec3 n = normalize(v);
                float a = std::atan2(n.y, n.x), up = saturate(n.z);
                float pleat = .06f * up * std::sin(a * 11 + 3 * gradient_noise(k + n * 2));
                float crease = .075f * (std::abs(gradient_noise(k + n * 4.2f)) - .2f) + .03f * std::abs(gradient_noise(k + n * 11));
                v = v * (1 + pleat - crease);
                v.z += .42f * std::pow(up, 14.f);
                v = v * Vec3{.31f, .27f, .23f};
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            p.meshes.push_back(std::move(m));
            sack[i] = repeat(std::move(p));
        }
        for (size_t b = 0; b < bins.size(); b++)
            for (int i = 0; i < 26; i++) {
                Rng r(seed.child("bag", b).child(uint64_t(i)));
                float x = r.range(-.52f, .52f), y = r.range(-.46f, .44f), yaw = r.uniform() * kTwoPi;
                float pitch = r.range(-.5f, .5f), s = r.range(.8f, 1.1f), t = r.range(.7f, 1.4f);
                float z = floorZ + .2f + float(i) / 26 * (roof(y) - floorZ - .74f);
                InstanceState st;
                st.tint_scale = Vec3(t);
                asset.instances[sack[i % 6 == 5 ? 3 : size_t(i % 3)]].add(
                    bins[b].xf * at(x, y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::scale(s), st);
            }
        // Flattened cartons keep the raised lid from closing.
        auto c = group("Cartons", bagged);
        c.xf = bins[0].xf;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("carton", uint64_t(i)));
            float yaw = r.range(-.4f, .4f), roll = r.range(-.1f, .12f), len = r.range(.55f, .85f);
            auto k = c.local(at(-.5f + .1f * i, .55f - .06f * i, 1.17f + .075f * i) * Mat4::rotation_z(yaw) * Mat4::rotation_x(.2f + roll));
            k.box({0, .08f, 0}, {.5f, len, .007f}, carton, .001f, r.range(-.3f, .3f));
            k.box({.1f, .03f, .011f}, {.3f, len * .9f, .006f}, carton, .001f, r.range(-.3f, .3f));
        }
    }

    float grease(Vec2 p) const {
        // Leachate runs from each drain corner toward the open edge.
        float stain = 0;
        for (auto &b : bins) {
            Vec3 d = b.xf.transform_point({.66f, frontY + .06f, 0});
            float dy = p.y - d.y, wander = .11f * fbm(phase + Vec3{p.y * 1.7f, d.x, 0}, 3);
            float width = .06f + .12f * saturate(dy);
            float runoff = dy > -.12f ? std::exp(-std::pow((p.x - d.x - wander) / width, 2.f)) : 0;
            Vec2 c{p.x - b.xf.m[3], p.y - b.xf.m[7]};
            float shade = 1 - smoothstep(.55f, 1.15f, std::max(std::abs(c.x), std::abs(c.y)) + .4f * fbm(phase + Vec3{p.x * 2, p.y * 2, 7}, 3));
            stain = std::max({stain, .95f * runoff, .62f * shade});
        }
        return stain;
    }

    void yard() {
        constexpr float hx = 2.75f, hy = 1.95f;
        auto s = group("Broomed concrete apron", slab);
        s.step = .035f;
        // Four saw-cut bays, one corner settled by truck loading.
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                float settle = i + j == 2 ? -.007f : 0;
                Mat4 bay = at((i - .5f) * hx, (j - .5f) * hy, apron - .1f + settle) * Mat4::rotation_x(j ? -.0035f : .001f);
                s.local(bay).box({}, {hx - .012f, hy - .012f, .2f}, paving, .006f);
            }
        s.step = 100;
        s.box({0, 0, apron - .115f}, {2 * hx - .06f, 2 * hy - .06f, .2f}, joint);
        auto w = group("Wheel stops", stops);
        w.step = .04f;
        for (float x : {-1.2f, 1.22f}) {
            Rng r(seed.child("stop", x > 0));
            float yaw = r.range(-.03f, .03f);
            auto k = w.local(at(x, -1.36f, apron) * Mat4::rotation_z(yaw) * Mat4::from_basis(Y, Z, X, {}));
            // The section is drawn across the stop and extruded along it.
            k.prism({{-.08f, -.01f}, {.08f, -.01f}, {.074f, .07f}, {.045f, .118f}, {-.045f, .118f}, {-.074f, .07f}}, -.88f, .88f, paving);
            for (float u : {-.62f, .62f}) {
                k.rod({0, .11f, u}, {0, .1192f, u}, .02f, joint, 16);
                k.rod({0, .112f, u}, {0, .1215f, u}, .011f, oxide, 10);
            }
        }
        Frame spill = group("Leaves and flattened litter", litter);
        std::array<MaterialId, 5> kinds{leaf, leaf, leaf, carton, white};
        for (int i = 0; i < 230; i++) {
            Rng r(seed.child("leaf", uint64_t(i)));
            // Wind banks leaves against the stops and between the casters.
            bool bank = r.chance(.6f);
            float x = r.range(-hx + .08f, hx - .08f), y = bank ? -1.24f + std::abs(r.normal(0, .16f)) : r.range(-hy + .06f, hy - .1f);
            float size = r.range(.012f, .034f), yaw = r.uniform() * kTwoPi, tilt = r.range(-.35f, .35f), t = r.range(-.8f, .7f);
            size_t k = size_t(r.range_int(0, i % 7 ? 2 : 4));
            y = std::min(y, hy - .1f);
            flake(spill.local(at(x, y, apron + .006f) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt)), r, {size * 1.5f, size}, kinds[k], 0, t);
        }
        spill.m.double_sided = true;
        CurveSet blades;
        blades.name = "Weeds in the joints";
        blades.material = mat_id(env.season > .62f || env.season < .12f ? B::DryGrass : B::LiveGrass);
        blades.part = weeds;
        for (int i = 0; i < 46; i++) {
            Rng r(seed.child("weed", uint64_t(i)));
            bool edge = r.chance(.72f), across = r.chance(.5f);
            float u = r.range(-1.f, 1.f), side = r.chance(.5f) ? 1.f : -1.f;
            Vec3 root = edge ? (across ? Vec3{u * hx, side * (hy + .012f), 0} : Vec3{side * (hx + .012f), u * hy, 0})
                             : (across ? Vec3{u * hx, 0, apron - .01f} : Vec3{0, u * hy, apron - .01f});
            int n = r.range_int(7, 24);
            for (int j = 0; j < n; j++) {
                Rng b(seed.child("weed", uint64_t(i)).child("blade", uint64_t(j)));
                Vec2 d = b.disk();
                float h = b.range(.03f, edge ? .15f : .07f), t = b.range(-.7f, .7f);
                Vec3 lean{d.x * h * .8f, d.y * h * .8f, 0}, base = root + Vec3{d.x * .02f, d.y * .012f, 0};
                blades.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * (h * .9f)}, {.0016f, .0013f, .0001f}, t);
            }
        }
        asset.curves.push_back(std::move(blades));

        CutoutVolume pad;
        // Graded wider than the apron so loose stone stays off the drive aisle.
        pad.half_extents = {hx + 3.2f, hy + 3.2f, 1};
        pad.blend_width = 2.5f;
        pad.target_z = -.012f;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 24;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .035f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 7.4f;
        hint.preferred_target_z = .85f;
    }

    Vec4 enamel(const Bin &bin, Vec3 w, Vec3 n, SurfaceAttrs &a) const {
        Vec3 p = bin.xf.inverse_affine().transform_point(w), q = p + Vec3{bin.xf.m[3] * 7, 0, 0};
        float broad = fbm(phase + q * 2.1f, 4), fine = fbm(phase + q * 10, 3);
        float run = fbm(phase + Vec3{q.x * 18, q.y * 18, q.z * 1.1f}, 3);
        float low = std::exp(-5.5f * std::max(0.f, p.z - floorZ)), sky = saturate(n.z);
        float corner = saturate(1.4f * a.curvature), seam = 1 - a.ao;
        float pocket = std::abs(p.x) > halfW + .03f ? .3f : 0;
        float decay = wear * (.27f + .42f * low + .36f * corner + .22f * seam + .22f * sky + pocket) + .6f * fine +
                      .12f * broad + (.32f + .4f * low) * run;
        float rust = smoothstep(.5f, .58f, decay), halo = smoothstep(.32f, .52f, decay);
        Vec4 base(bin.rgb, .05f + .6f * bin.rgb.y + .3f * bin.rgb.z);
        base = mix(base, {.1f, .115f, .105f, .16f}, wear * (.1f + .22f * sky + .3f * std::max(0.f, broad)));
        base = base * (1 + .3f * broad + .4f * run + .12f * fine);
        // Greasy drips below the lip, mostly on the loading face.
        float lip = p.y > frontY - .05f ? smoothstep(.35f, 1.2f, p.z) : .45f * smoothstep(.6f, 1.6f, p.z);
        float drip = smoothstep(.08f, .34f, fbm(phase + Vec3{q.x * 23, q.y * 23, q.z * .35f}, 2)) * lip;
        base = mix(base, {.03f, .025f, .018f, .05f}, .8f * drip * wear);
        Vec4 oxideTone = mix({.045f, .02f, .012f, .08f}, {.115f, .044f, .02f, .17f}, saturate(.45f + 1.6f * fine));
        Vec4 c = mix(mix(base, {.075f, .046f, .032f, .13f}, .5f * halo * wear), oxideTone, rust);
        float dust = saturate(.9f * std::exp(-8 * std::max(0.f, p.z - .2f)) * (1 + fine) + .1f * std::max(0.f, fine)) * (.25f + .4f * wear);
        a.wear = .4f * rust;
        return mix(c, {.14f, .12f, .095f, .19f}, dust);
    }

    void build() {
        asset.meshes.reserve(12);
        Frame in = group("Greasy interior", body);
        in.step = .08f;
        Frame bare = group("Hardware", body);
        size_t wheel = caster();
        std::array<size_t, 2> skins;
        for (size_t b = 0; b < bins.size(); b++) {
            skins[b] = asset.meshes.size();
            Frame f = group(b ? "Blue container" : "Green container", body);
            f.step = .024f;
            shell(bins[b], f, in, bare);
            for (float x : {-.74f, .74f})
                for (float y : {-.68f, .68f}) {
                    Rng r(seed.child("caster", uint64_t(b * 4 + (x > 0) * 2 + (y > 0))));
                    float yaw = r.uniform() * kTwoPi;
                    asset.instances[wheel].add(bins[b].xf * at(x, y, -.003f) * Mat4::rotation_z(yaw));
                }
        }
        Frame lids = group("Plastic lids", lidding);
        size_t lidMesh = asset.meshes.size() - 1;
        for (auto &b : bins)
            for (int i : {0, 1}) lid(b, i, lids);
        warnings(group("Markings and losses", marks));
        refuse();
        size_t apronMesh = asset.meshes.size();
        yard();

        geom_ops::populate_surface_attrs(asset);
        for (size_t b = 0; b < bins.size(); b++)
            colour(asset.meshes[skins[b]], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) { return enamel(bins[b], p, n, a); });
        colour(asset.meshes[lidMesh], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            // Sun-greyed polyethylene with dust lying between the ribs.
            float t = fbm(phase + p * 3, 4), run = fbm(phase + Vec3{p.x * 21, p.y * 1.4f, p.z}, 3);
            float dust = saturate(n.z) * saturate(.32f + 1.1f * t + .7f * run + .5f * (1 - a.ao)) * wear;
            a.drip_factor *= .3f;
            return mix({.012f, .012f, .013f, .024f}, {.085f, .08f, .07f, .1f}, .34f * dust);
        });
        colour(asset.meshes[apronMesh], [&](Vec3 p, Vec3, SurfaceAttrs &a) {
            float t = fbm(phase + p * 1.3f, 5), fine = fbm(phase + p * 12, 3);
            float g = saturate(grease({p.x, p.y}) * (.75f + .9f * fine + .5f * t)) * saturate(.35f + wear);
            float edge = std::min(std::abs(p.x), std::abs(p.y));
            float dirt = std::exp(-edge * 26) + saturate(1.3f * fbm(phase + p * .8f, 3));
            Vec4 c = Vec4{.29f, .277f, .245f, .32f} * (1 + .32f * t + .25f * fine);
            c = mix(c, {.13f, .115f, .09f, .17f}, saturate(.55f * dirt * wear));
            a.color_jitter = 0;
            return mix(c, {.05f, .042f, .032f, .07f}, .86f * g);
        });
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                for (auto &a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 9150;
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
    asset.asset_name = "commercial_front_load_dumpster";
    asset.category = "structure.utility";
    Bins{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("commercial_front_load_dumpster", "structure.utility",
                    "Pair of slant-top six-yard front-load dumpsters on a stained concrete apron", generate)
