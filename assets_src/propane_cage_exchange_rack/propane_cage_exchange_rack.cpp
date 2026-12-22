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

// Cabinet envelope 3.2 by 1.2 by 2.1 m, doors toward +Y, on a retail sidewalk.
constexpr float halfW = 1.6f, halfD = .56f, foot = .11f, eave = 1.93f, walkZ = .02f, tier = .605f;
constexpr float slabX = 2.35f, slabBack = -1.05f, slabFront = 1.45f;

struct Rack {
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

    PartId cage = asset.register_part("Welded cage frame", "cage.frame");
    PartId mesh = asset.register_part("Expanded steel mesh", "cage.mesh");
    PartId doors = asset.register_part("Hinged doors and padlocks", "cage.door");
    PartId canopy = asset.register_part("Drip-edge roof cap", "cage.roof");
    PartId signs = asset.register_part("Hazard signage", "cage.sign");
    PartId tanks = asset.register_part("Twenty-pound cylinders", "tank.propane");
    PartId valves = asset.register_part("Overfill protection valves", "tank.valve");
    PartId posts = asset.register_part("Crash bollards", "structure.bollard");
    PartId slab = asset.register_part("Retail sidewalk", "ground.sidewalk");
    PartId litter = asset.register_part("Leaves and grit", "ground.litter");

    int stock = int(clampf(params.get_float("cylinders", 24), 0, 24));
    MaterialId frame = finish(B::StandingSeamSteel, "cage_powdercoat", {.085f, .125f, .175f}, .2f, .46f, D::CorrugatedMetal, .03f, 45);
    MaterialId strand = finish(B::StandingSeamSteel, "mesh_powdercoat", {.105f, .14f, .185f}, .2f, .5f, D::None);
    MaterialId cap = finish(B::StandingSeamSteel, "roof_cap_enamel", {.4f, .41f, .41f}, .44f, .5f, D::CorrugatedMetal, .04f, 40);
    MaterialId zinc = finish(B::GalvanizedSteel, "hinge_zinc", {.3f, .295f, .28f}, .28f, .44f, D::CorrugatedMetal, .05f, 60, .75f);
    MaterialId oxide = finish(B::RustedSteel, "chipped_oxide", {.085f, .034f, .017f}, .14f, .85f, D::RustedMetal, .2f, 60);
    MaterialId white = finish(B::StandingSeamSteel, "cylinder_enamel", {.55f, .55f, .52f}, .6f, .36f, D::CorrugatedMetal, .012f, 20, 0, .12f);
    MaterialId brass = finish(B::GalvanizedSteel, "valve_brass", {.42f, .27f, .09f}, .6f, .34f, D::CorrugatedMetal, .03f, 60, .85f);
    MaterialId knob = finish(B::DarkInterior, "valve_knob", {.025f, .025f, .026f}, .04f, .5f, D::None);
    MaterialId plug = finish(B::LimeMortar, "outlet_plug", {.42f, .06f, .02f}, .5f, .45f, D::None);
    MaterialId red = finish(B::LimeMortar, "sign_red", {.4f, .018f, .014f}, .5f, .4f, D::None, 0, 1, 0, .15f);
    MaterialId blue = finish(B::LimeMortar, "sign_blue", {.018f, .06f, .2f}, .3f, .4f, D::None, 0, 1, 0, .15f);
    MaterialId yellow = finish(B::LimeMortar, "sign_yellow", {.62f, .37f, .018f}, .64f, .42f, D::None, 0, 1, 0, .15f);
    MaterialId pale = finish(B::LimeMortar, "sign_white", {.6f, .6f, .57f}, .63f, .45f, D::None);
    MaterialId black = finish(B::DarkInterior, "sign_black", {.018f, .018f, .018f}, .03f, .5f, D::None);
    MaterialId safety = finish(B::StandingSeamSteel, "bollard_yellow", {.55f, .31f, .018f}, .6f, .48f, D::CorrugatedMetal, .02f, 30);
    MaterialId paving = finish(B::LimeMortar, "broomed_concrete", {.29f, .277f, .245f}, .32f, .88f, D::LimeMortar, .1f, 90);
    MaterialId joint = finish(B::DarkInterior, "joint_filler", {.045f, .041f, .036f}, .06f, .95f, D::SoilGravel, .1f, 60);
    MaterialId leaf = finish(B::PineDuffLitter, "dry_leaf", {.17f, .092f, .035f}, .36f, .8f, D::None);

    // Slit-and-stretched sheet: rows of bowed strands welded at the bonds.
    static constexpr float tileW = .72f, tileH = .5f;
    size_t expanded() {
        constexpr int nx = 28, ny = 19;
        constexpr float dx = tileW / nx, dz = tileH / ny;
        Mesh m;
        m.name = "Expanded metal tile";
        m.default_material = strand;
        m.default_part = mesh;
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                float s = (i + j) & 1 ? 1.f : -1.f;
                Vec3 a{i * dx - tileW / 2, 0, (j + .5f - .5f * s) * dz - tileH / 2}, b = a + Vec3{dx, 0, s * dz};
                // The strand stands on edge, tilted where the die pulled it.
                Vec3 along = normalize(b - a), wide = normalize(Vec3{0, .5f, .86f} - along * dot(along, {0, .5f, .86f}));
                Vec3 thin = cross(along, wide);
                uint32_t k = uint32_t(m.positions.size());
                for (Vec3 p : {a - along * .001f, b + along * .001f})
                    for (auto [u, v] : {Vec2{-1, -1}, Vec2{1, -1}, Vec2{1, 1}, Vec2{-1, 1}}) {
                        Vec3 d = wide * (u * .00165f) + thin * (v * .0008f);
                        m.positions.push_back(p + d);
                        m.normals.push_back(normalize(thin * v + wide * (.35f * u)));
                        m.uvs.push_back({u, v});
                    }
                for (uint32_t e = 0; e < 4; e++) {
                    uint32_t f = (e + 1) % 4;
                    m.indices.insert(m.indices.end(), {k + e, k + 4 + e, k + f, k + f, k + 4 + e, k + 4 + f});
                }
            }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        Prototype p;
        p.name = "Expanded metal tile";
        p.meshes.push_back(std::move(m));
        return repeat(std::move(p));
    }
    size_t tile = 0;
    // Tile an opening; the panel lies in the frame's XZ plane.
    void fillMesh(const Mat4 &xf, float w, float h) {
        int nx = std::max(1, int(std::round(w / tileW))), nz = std::max(1, int(std::round(h / tileH)));
        Vec3 s{w / nx / tileW, 1, h / nz / tileH};
        for (int j = 0; j < nz; j++)
            for (int i = 0; i < nx; i++)
                asset.instances[tile].add(xf * at((i + .5f) * w / nx - w / 2, 0, (j + .5f) * h / nz - h / 2) * Mat4::scale(s));
    }

    template <class Profile> static Mesh lathe(int around, int up, MaterialId id, PartId part, Profile profile, float a0 = 0, float a1 = kTwoPi) {
        return grid(around, up, id, part, [&](float u, float v) {
            Vec2 p = profile(v);
            float a = lerpf(a0, a1, u);
            return Vec3{p.x * std::cos(a), p.x * std::sin(a), p.y};
        });
    }

    std::array<size_t, 3> cylinder{};
    void cylinders() {
        constexpr float r = .1555f, weld = .195f;
        for (size_t kind = 0; kind < cylinder.size(); kind++) {
            Prototype p;
            p.name = "Twenty-pound propane cylinder";
            Vec3 k = Rng(seed.child("tank", kind)).unit_sphere() * 23;
            // Torispherical heads joined at a proud circumferential weld.
            Mesh body = lathe(72, 64, white, tanks, [&](float v) {
                float t = v * 2 - 1, s = t < 0 ? -1.f : 1.f, q = std::abs(t);
                float wall = .075f, dome = .1f, z, rr;
                if (q < .4f) z = wall * q / .4f, rr = r;
                else {
                    float a = (q - .4f) / .6f * kHalfPi;
                    rr = r * std::pow(std::max(0.f, std::cos(a)), .62f);
                    z = wall + dome * std::sin(a);
                }
                float bead = .0022f * std::exp(-std::pow(t * .19f / .004f, 2.f));
                return Vec2{rr + bead, weld + s * z};
            });
            geom_ops::ensure_attrs(body);
            Frame f{p.meshes.emplace_back(), tanks};
            f.add(body);
            f.ring({0, 0, 0}, Z, .1f, .1035f, .045f, white, 48);
            f.ring({0, 0, 0}, Z, .096f, .1065f, .005f, white, 48);
            // Guard collar, open toward the outlet, with two hand holes and a rolled lip.
            auto wall = [&](float a0, float a1, float z0, float z1) {
                int n = std::max(3, int((a1 - a0) * 12));
                for (float rr : {.108f, .1108f}) {
                    Mesh m = lathe(n, 3, white, tanks, [&](float v) { return Vec2{rr + .004f * v * v, lerpf(z0, z1, v)}; }, a0, a1);
                    if (rr < .11f) {
                        for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
                        for (Vec3 &q : m.normals) q = -q;
                    }
                    f.add(m);
                }
            };
            constexpr float a0 = kHalfPi + .72f, a1 = kHalfPi + kTwoPi - .72f, mid = kHalfPi + kPi;
            wall(a0, a1, .345f, .385f);
            wall(a0, a1, .425f, .455f);
            wall(a0, mid - 1.35f, .385f, .425f);
            wall(mid - .55f, mid + .55f, .385f, .425f);
            wall(mid + 1.35f, a1, .385f, .425f);
            std::vector<Vec3> lip;
            for (int i = 0; i <= 26; i++) {
                float a = lerpf(a0, a1, float(i) / 26);
                lip.push_back({.1135f * std::cos(a), .1135f * std::sin(a), .456f});
            }
            f.pipe(lip, .0042f, white, 8, 2);
            colour(f.m, [&](Vec3 q, Vec3 n, SurfaceAttrs &) {
                float t = fbm(k + q * 9, 4), run = fbm(k + Vec3{q.x * 40, q.y * 40, q.z * 4}, 3);
                Vec4 c = Vec4{.57f, .565f, .53f, .61f} * (1 + .13f * t);
                // Refill plants stack cylinders, so the shoulder and foot ring scuff first.
                float band = std::exp(-std::pow((q.z - .27f) / .02f, 2.f)) + 1.5f * std::exp(-q.z / .014f) + .6f * smoothstep(.44f, .456f, q.z);
                float rust = smoothstep(.52f, .66f, wear * (.35f + .42f * band) + .75f * run + .35f * t);
                c = mix(c, {.27f, .24f, .19f, .3f}, saturate(wear * (.22f + .7f * run + .25f * band - .2f * n.z)));
                return mix(c, {.12f, .048f, .021f, .17f}, rust);
            });
            // Wraparound label printed flat, then bent to the wall.
            Mesh flat;
            Frame d{flat, tanks};
            d.step = .012f;
            MaterialId field = kind == 1 ? red : blue;
            d.box({0, 0, .0003f}, {.3f, .118f, .0004f}, pale);
            d.box({0, .021f, .0007f}, {.29f, .05f, .0004f}, field);
            lettering(d.offset(0, .021f, .0004f), "PROPANE", .032f, pale, seed.child("label", kind), .02f, .19f);
            lettering(d.offset(-.055f, -.02f, .0001f), "FLAMMABLE GAS", .0125f, black, seed.child("label b", kind), 0, .15f);
            lettering(d.offset(-.055f, -.041f, .0001f), "UN 1075", .0125f, black, seed.child("label c", kind), 0, .15f);
            d.local(at(.105f, -.031f, .0004f) * Mat4::rotation_z(kPi / 4)).box({}, {.031f, .031f, .0004f}, red);
            for (size_t i = 0; i < flat.positions.size(); i++) {
                Vec3 q = flat.positions[i], n = flat.normals[i];
                float a = q.x / r, rr = r + .0007f + q.z;
                Vec3 out{-std::sin(a), std::cos(a), 0}, right{-std::cos(a), -std::sin(a), 0};
                flat.positions[i] = out * rr + Z * (q.y + weld + .004f);
                flat.normals[i] = normalize(right * n.x + Z * n.y + out * n.z);
                flat.tangents[i] = right;
            }
            p.meshes.push_back(std::move(flat));
            Frame v{p.meshes.emplace_back(), valves};
            v.rod({0, 0, .36f}, {0, 0, .377f}, .021f, white, 24);
            v.rod({0, 0, .372f}, {0, 0, .392f}, .0165f, brass, 6);
            v.rod({0, 0, .385f}, {0, 0, .424f}, .0125f, brass, 20);
            v.rod({0, 0, .404f}, {0, .044f, .404f}, .0115f, brass, 20);
            v.ring({0, .028f, .404f}, Y, .0115f, .0165f, .021f, brass, 24);
            v.rod({0, .049f, .404f}, {0, .057f, .404f}, .0145f, plug, 20);
            v.rod({-.012f, 0, .398f}, {-.026f, 0, .398f}, .0055f, brass, 8);
            v.rod({0, 0, .424f}, {0, 0, .434f}, .005f, zinc, 8);
            // The tri-lobed knob identifies an overfill-protection valve.
            v.rod({0, 0, .431f}, {0, 0, .445f}, .015f, knob, 24);
            for (int i = 0; i < 3; i++) {
                float a = kTwoPi * i / 3 + .4f;
                v.rod({.0155f * std::cos(a), .0155f * std::sin(a), .431f}, {.0155f * std::cos(a), .0155f * std::sin(a), .445f}, .0095f, knob, 16);
            }
            cylinder[kind] = repeat(std::move(p));
        }
        for (int i = 0; i < stock; i++) {
            Rng r(seed.child("stock", uint64_t(i)));
            int row = i / 8, col = i % 8;
            // Four per door on every shelf, dropped in by hand.
            float x = (col < 4 ? -1.f : 1.f) * .79f + (float(col % 4) - 1.5f) * .366f + r.range(-.012f, .012f);
            float y = .28f + r.range(-.045f, .05f), yaw = r.normal(0, .42f), tone = r.range(.86f, 1.06f);
            size_t kind = size_t(r.chance(.2f) ? 1 : r.range_int(0, 1) * 2);
            InstanceState st;
            st.tint_scale = {tone, tone * .995f, tone * r.range(.93f, 1.f)};
            asset.instances[cylinder[kind]].add(at(x, y, walkZ + foot + .046f + row * tier) * Mat4::rotation_z(yaw), st);
        }
    }

    void structure(Frame f, Frame bare) {
        constexpr float t = .042f, base = walkZ + foot, mid = .5f * (walkZ + eave);
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f}) {
                Vec3 p{x * (halfW - t / 2 - .02f), y * (halfD - t / 2), 0};
                f.box(p + Z * mid, {t, t, eave - walkZ}, frame, .004f);
                bare.box(p + Vec3{x * .02f, y * .012f, walkZ + .005f}, {.13f, .12f, .01f}, zinc, .002f);
                for (float s : {-1.f, 1.f}) {
                    Vec3 b = p + Vec3{x * .02f + s * .045f, y * .042f, walkZ + .008f};
                    bare.rod(b, b + Z * .013f, .013f, zinc, 6);
                    bare.rod(b, b + Z * .03f, .0062f, oxide, 8);
                }
            }
        for (float y : {-1.f, 1.f}) {
            f.box({0, y * (halfD - t / 2), mid}, {t, t, eave - walkZ}, frame, .004f);
            for (float z : {base + .012f, eave - t / 2}) f.box({0, y * (halfD - t / 2), z}, {2 * halfW - .12f, t, t}, frame, .004f);
        }
        for (float x : {-1.f, 1.f})
            for (float z : {base + .012f, eave - t / 2, base + tier + .012f, base + 2 * tier + .012f})
                f.box({x * (halfW - t / 2 - .02f), 0, z}, {t, 2 * halfD - 2 * t, z > eave - .1f || z < base + .1f ? t : .03f}, frame, .003f);
        // Shelf decks: angle rails with flat bars the foot rings sit on.
        for (int k = 0; k < 3; k++) {
            float z = base + .034f + k * tier;
            for (float y : {-halfD + .06f, -.02f, .12f, .44f}) f.box({0, y, z - .012f}, {2 * halfW - .13f, .032f, .024f}, frame, .003f);
            for (int i = 0; i < 38; i++) f.box({-1.5f + i * 3.f / 37, -.04f, z + .003f}, {.024f, .96f, .005f}, frame, .001f);
        }
        // Side and back infill sits behind the posts.
        float h = eave - base - t - .012f, zc = .5f * (eave + base);
        for (float x : {-1.f, 1.f}) fillMesh(at(x * (halfW - .034f), 0, zc) * Mat4::rotation_z(kHalfPi), 2 * halfD - .08f, h);
        for (float x : {-1.f, 1.f}) fillMesh(at(x * .5f * (halfW - .02f), -halfD + .012f, zc), halfW - .06f, h);
    }

    void doorPair(Frame f, Frame bare) {
        constexpr float w = 1.505f, t = .036f, z0 = walkZ + foot + .045f, z1 = eave - .05f, h = z1 - z0;
        for (int s : {-1, 1}) {
            Rng r(seed.child("door", s > 0));
            float hang = r.range(.004f, .016f);
            // Leaves hinge on the outer posts; one never quite closes flush.
            Mat4 leafXf = at(s * (halfW - .03f), halfD + .024f, z0) * Mat4::rotation_z(-s * hang);
            auto d = f.as(doors).local(leafXf);
            auto b = bare.as(doors).local(leafXf);
            float c = -s * w / 2;
            for (float x : {-1.f, 1.f}) d.box({c + x * (w - t) / 2, 0, h / 2}, {t, t, h}, frame, .004f);
            for (float z : {t / 2, h / 2 - .1f, h - t / 2}) d.box({c, 0, z}, {w - t, t, t}, frame, .004f);
            fillMesh(leafXf * at(c, -.004f, .5f * (h / 2 - .1f)), w - 2 * t, h / 2 - .1f - t);
            fillMesh(leafXf * at(c, -.004f, .5f * (h + h / 2 - .1f)), w - 2 * t, h / 2 + .1f - 1.5f * t);
            for (float z : {.12f, h / 2, h - .12f}) {
                b.rod({s * .006f, .012f, z - .045f}, {s * .006f, .012f, z - .001f}, .0115f, zinc, 16);
                b.rod({s * .006f, .012f, z + .001f}, {s * .006f, .012f, z + .045f}, .0115f, zinc, 16);
                b.box({-s * .035f, .0195f, z}, {.06f, .004f, .075f}, zinc, .001f);
            }
            // Slide bolt, staple and a brass-bodied padlock.
            float x = -s * (w - .05f), z = h / 2 - .1f;
            b.box({x, .021f, z}, {.075f, .006f, .11f}, zinc, .001f);
            b.rod({x + s * .06f, .034f, z + .02f}, {x - s * .055f, .034f, z + .02f}, .007f, zinc, 12);
            b.pipe({{x + s * .03f, .034f, z + .02f}, {x + s * .03f, .058f, z + .016f}, {x + s * .03f, .062f, z - .02f}}, .005f, zinc, 8);
            b.pipe({{x - .013f, .04f, z - .045f}, {x - .013f, .04f, z - .012f}, {x, .04f, z + .003f}, {x + .013f, .04f, z - .012f}, {x + .013f, .04f, z - .045f}}, .0036f, zinc, 8, 4);
            b.box({x, .04f, z - .062f}, {.046f, .023f, .04f}, brass, .004f);
            b.rod({x, .04f, z - .0825f}, {x, .04f, z - .081f}, .006f, black, 12);
            b.pipe({{x + s * .09f, .018f, z + .2f}, {x + s * .09f, .055f, z + .2f}, {x + s * .09f, .055f, z + .34f}, {x + s * .09f, .018f, z + .34f}}, .0065f, zinc, 10);
        }
    }

    void roof(Frame f, Frame bare) {
        // Falls to the rear, folded down all round with a shallow oil-can.
        constexpr float hx = halfW, y0 = -.6f, y1 = .6f, zf = 2.1f, zb = 2.045f;
        f.add(grid(110, 44, cap, canopy, [&](float u, float v) {
            float x = lerpf(-hx, hx, u), y = lerpf(y0, y1, v);
            float seam = .006f * (1 - smoothstep(.004f, .012f, std::abs(x)));
            return Vec3{x, y, lerpf(zb, zf, v) + seam + .006f * gradient_noise(phase + Vec3{x * 2.2f, y * 3, 0}) * std::sin(u * kPi) * std::sin(v * kPi)};
        }));
        // Lapped seams and gasketed screws follow the hidden bows.
        for (float x : {-.8f, 0.f, .8f}) f.local(Mat4::translation({x, 0, .5f * (zf + zb) + .004f}) * Mat4::rotation_x(std::atan2(zf - zb, y1 - y0))).box({}, {.034f, 1.19f, .008f}, cap, .002f);
        for (float y : {-.55f, 0.f, .55f})
            for (int i = 0; i < 13; i++) {
                float x = -1.56f + i * .26f, z = lerpf(zb, zf, (y - y0) / (y1 - y0)) + .004f;
                bare.rod({x, y, z}, {x, y, z + .004f}, .011f, zinc, 14);
                bare.rod({x, y, z}, {x, y, z + .01f}, .006f, i % 4 ? zinc : oxide, 6);
            }
        f.sheet({0, y1, .5f * (zf + eave - .01f)}, X * (2 * hx), Z * (zf - eave + .01f), Y, cap);
        f.sheet({0, y0, .5f * (zb + eave - .01f)}, X * (2 * hx), Z * (zb - eave + .01f), -Y, cap);
        for (float s : {-1.f, 1.f})
            f.add(grid(44, 6, cap, canopy, [&](float u, float v) {
                float y = s > 0 ? lerpf(y0, y1, u) : lerpf(y1, y0, u);
                return Vec3{s * hx, y, lerpf(eave - .01f, lerpf(zb, zf, (y - y0) / (y1 - y0)), v)};
            }));
        f.sheet({0, 0, eave - .004f}, X * (2 * hx), Y * (y1 - y0), -Z, cap);
    }

    void signage(Frame f) {
        Seed key = seed.child("sign");
        float loss = .05f * wear;
        // Fascia band over the doors.
        auto top = f.local(facing({0, .6008f, 2.012f}, Y));
        top.box({}, {3.12f, .132f, .0012f}, blue);
        top.box({0, -.058f, .001f}, {3.12f, .013f, .0012f}, yellow);
        lettering(top.offset(-.62f, .01f, .0008f), "PROPANE EXCHANGE", .082f, pale, key.child("a"), loss, .19f);
        lettering(top.offset(.98f, .01f, .0008f), "24 HOURS", .06f, pale, key.child("b"), loss, .17f);
        float y = halfD + .0455f;
        auto plate = [&](float x, float z, float w, float h, MaterialId id) {
            auto p = f.local(facing({x, y, z}, Y));
            p.box({}, {w, h, .0025f}, id, .0005f);
            for (float a : {-1.f, 1.f})
                for (float b : {-1.f, 1.f}) p.rod({a * (w / 2 - .012f), b * (h / 2 - .012f), 0}, {a * (w / 2 - .012f), b * (h / 2 - .012f), .004f}, .0045f, zinc, 8);
            return p.offset(0, 0, .0013f);
        };
        {
            auto p = plate(.86f, 1.36f, .5f, .32f, pale);
            p.box({0, .095f, .0003f}, {.47f, .1f, .0006f}, red);
            lettering(p.offset(0, .095f, .0004f), "DANGER", .068f, pale, key.child("c"), loss, .19f);
            lettering(p.offset(0, .005f, 0), "NO SMOKING", .042f, black, key.child("d"), loss, .17f);
            lettering(p.offset(0, -.06f, 0), "NO OPEN FLAME", .032f, black, key.child("e"), loss);
            lettering(p.offset(0, -.115f, 0), "WITHIN 25 FT", .032f, black, key.child("f"), loss);
        }
        {
            auto p = plate(-.72f, 1.36f, .4f, .32f, yellow);
            p.box({0, .115f, .0003f}, {.38f, .065f, .0006f}, black);
            lettering(p.offset(0, .115f, .0004f), "WARNING", .042f, yellow, key.child("g"), loss, .18f);
            lettering(p.offset(0, .04f, 0), "FLAMMABLE", .036f, black, key.child("h"), loss, .17f);
            lettering(p.offset(0, -.015f, 0), "GAS UNDER", .036f, black, key.child("i"), loss, .17f);
            lettering(p.offset(0, -.07f, 0), "PRESSURE", .036f, black, key.child("j"), loss, .17f);
            lettering(p.offset(0, -.125f, 0), "UN 1075", .028f, black, key.child("k"), loss);
        }
        // Class 2.1 placard hung on its point.
        auto p = f.local(facing({-1.2f, y, 1.36f}, Y));
        auto q = p.local(Mat4::rotation_z(kPi / 4));
        q.box({}, {.2f, .2f, .0025f}, red, .0005f);
        for (float s : {-1.f, 1.f}) {
            q.box({0, s * .088f, .0015f}, {.18f, .004f, .0006f}, pale);
            q.box({s * .088f, 0, .0015f}, {.004f, .18f, .0006f}, pale);
        }
        Mesh flame;
        flame.default_material = pale;
        flame.default_part = signs;
        flame.positions = {{0, .02f, .002f}, {-.022f, 0, .002f}, {.022f, 0, .002f}, {.03f, .03f, .002f}, {.013f, .045f, .002f}, {.006f, .085f, .002f}, {-.012f, .05f, .002f}, {-.03f, .035f, .002f}};
        for (uint32_t i = 1; i < 8; i++) flame.indices.insert(flame.indices.end(), {0u, i, i % 7 + 1});
        p.add(flame);
        p.box({0, -.008f, .002f}, {.055f, .005f, .0006f}, pale);
        lettering(p.offset(0, -.04f, .0014f), "GAS", .028f, pale, key.child("l"), loss, .17f);
        lettering(p.offset(0, -.092f, .0014f), "2", .03f, pale, key.child("m"), loss, .17f);
        // Side placards for the parking bays.
        for (float s : {-1.f, 1.f}) {
            auto e = f.local(facing({s * (halfW - .012f), 0, 1.38f}, X * s));
            e.box({}, {.42f, .28f, .0025f}, pale, .0005f);
            e.box({0, .08f, .0016f}, {.39f, .09f, .0006f}, red);
            lettering(e.offset(0, .08f, .0019f), "DANGER", .058f, pale, key.child("n", s > 0), loss, .19f);
            lettering(e.offset(0, -.01f, .0013f), "NO SMOKING", .036f, black, key.child("o", s > 0), loss, .17f);
            lettering(e.offset(0, -.075f, .0013f), "PROPANE", .044f, black, key.child("p", s > 0), loss, .17f);
        }
    }

    void bollards(Frame f, Frame wrap) {
        for (float x : {-1.86f, 0.f, 1.86f}) {
            Rng r(seed.child("bollard", uint64_t(x * 100 + 400)));
            float lx = r.range(-.022f, .022f), ly = r.range(-.03f, .012f);
            auto b = f.local(at(x, 1.08f, walkZ) * Mat4::rotation_x(ly) * Mat4::rotation_y(lx));
            auto w = wrap.local(at(x, 1.08f, walkZ) * Mat4::rotation_x(ly) * Mat4::rotation_y(lx));
            // Concrete-filled pipe with a trowelled dome.
            b.add(lathe(48, 60, safety, posts, [&](float v) {
                constexpr float rr = .0715f, h = 1.0f;
                if (v < .8f) return Vec2{rr, lerpf(-.12f, h, v / .8f)};
                float a = (v - .8f) / .2f * kHalfPi;
                return Vec2{rr * std::cos(a), h + .036f * std::sin(a)};
            }));
            for (float z : {.72f, .86f}) w.ring({0, 0, z}, Z, .0716f, .0722f, .055f, red, 48);
            w.as(slab).ring({0, 0, -.004f}, Z, .072f, .098f, .008f, joint, 40);
        }
    }

    void site() {
        auto s = group("Broomed sidewalk", slab);
        s.step = .033f;
        float cy = .5f * (slabBack + slabFront), depth = slabFront - slabBack;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("slab", uint64_t(i)));
            float w = 2 * slabX / 3, tilt = r.range(-.0016f, .0016f);
            s.local(at((i - 1) * w, cy + .085f, walkZ - .1f) * Mat4::rotation_x(tilt)).box({}, {w - .009f, depth - .185f, .2f}, paving, .005f);
        }
        s.box({0, slabBack + .08f, walkZ - .1f}, {2 * slabX, .16f, .2f}, paving, .012f);
        s.step = 100;
        s.box({0, cy, walkZ - .112f}, {2 * slabX - .05f, depth - .05f, .2f}, joint);

        auto l = group("Leaves and grit", litter);
        for (int i = 0; i < 90; i++) {
            Rng r(seed.child("leaf", uint64_t(i)));
            bool under = r.chance(.6f);
            float x = r.range(-slabX + .05f, slabX - .05f);
            float y = under ? r.range(-.7f, .62f) : r.range(slabBack + .05f, slabFront - .05f);
            float size = r.range(.008f, .024f), yaw = r.uniform() * kTwoPi, tilt = r.range(-.3f, .3f), t = r.range(-.8f, .7f);
            bool butt = r.chance(.22f);
            auto g = l.local(at(x, y, walkZ + .004f) * Mat4::rotation_z(yaw));
            if (butt) g.rod({0, 0, .001f}, {.024f, 0, .001f}, .0036f, r.chance(.6f) ? pale : leaf, 8);
            else flake(g.local(Mat4::rotation_x(tilt)), r, {size * 1.6f, size}, leaf, 0, t);
        }
        l.m.double_sided = true;

        CutoutVolume pad;
        pad.center = {0, cy, 0};
        pad.half_extents = {slabX + 3, .5f * depth + 3, 1};
        pad.blend_width = 2.5f;
        pad.target_z = -.09f;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 22;
        hint.slope_deg = .4f;
        hint.relief_amplitude = .03f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 6.4f;
        hint.preferred_target_z = 1;
    }

    Vec4 coat(Vec4 base, Vec3 p, Vec3 n, const SurfaceAttrs &a, float loss) const {
        float fine = fbm(phase + p * 14, 3), broad = fbm(phase + p * 2.6f, 4);
        float run = fbm(phase + Vec3{p.x * 24, p.y * 24, p.z * 1.4f}, 3);
        float low = std::exp(-6 * std::max(0.f, p.z - walkZ));
        float decay = wear * (.2f + loss + .4f * low + .3f * saturate(1.4f * a.curvature) + .16f * (1 - a.ao)) + .62f * fine + .1f * broad + .3f * run;
        Vec4 c = mix(base, Vec4{.2f, .21f, .21f, .25f}, wear * (.1f + .2f * saturate(n.z))) * (1 + .16f * broad + .2f * run);
        c = mix(c, {.15f, .125f, .095f, .19f}, saturate(wear * (.8f * low + .35f * run)));
        return mix(c, mix({.045f, .02f, .012f, .08f}, {.12f, .046f, .02f, .17f}, saturate(.45f + 1.6f * fine)), smoothstep(.52f, .6f, decay));
    }

    void build() {
        asset.meshes.reserve(12);
        tile = expanded();
        Frame f = group("Powder-coated frame", cage);
        f.step = .06f;
        Frame bare = group("Hinges, bolts and locks", cage);
        structure(f, bare);
        doorPair(f, bare);
        Frame top = group("Roof cap", canopy);
        top.step = .03f;
        roof(top, bare.as(canopy));
        signage(group("Hazard signage", signs));
        Frame pipes = group("Crash bollards", posts);
        size_t frameMesh = 0, capMesh = 2, postMesh = 4;
        bollards(pipes, bare.as(posts));
        cylinders();
        size_t slabMesh = asset.meshes.size();
        site();

        geom_ops::populate_surface_attrs(asset);
        colour(asset.meshes[frameMesh], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) { return coat({.085f, .125f, .175f, .2f}, p, n, a, 0); });
        colour(asset.meshes[capMesh], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            // Bird lime, dust tide marks and rust at the folded edge.
            Vec4 c = coat({.4f, .41f, .41f, .44f}, p, n, a, -.06f);
            float pond = fbm(phase + p * 2.3f, 5), run = fbm(phase + Vec3{p.x * 17, p.y * 1.3f, 2}, 3), low = saturate(.35f - p.y);
            float tide = 1 - smoothstep(.015f, .07f, std::abs(pond - .08f));
            float screw = length(Vec2{std::remainder(p.x + 1.56f, 1.04f), std::remainder(p.y + .55f, .55f) + .05f});
            float top = saturate(n.z) * wear;
            c = mix(c, {.15f, .13f, .1f, .18f}, top * saturate(.3f + .9f * pond + .9f * run * (.4f + low) + .35f * tide + .3f * low));
            return mix(c, {.17f, .08f, .035f, .2f}, top * .8f * std::exp(-screw * 16));
        });
        colour(asset.meshes[postMesh], [&](Vec3 p, Vec3 n, SurfaceAttrs &a) {
            Vec4 c = coat({.55f, .31f, .018f, .6f}, p, n, a, -.02f);
            // Bumper rub transfers dark rubber at two heights.
            float rub = std::exp(-std::pow((p.z - .5f) / .05f, 2.f)) + std::exp(-std::pow((p.z - .33f) / .03f, 2.f));
            return mix(c, {.05f, .045f, .04f, .07f}, saturate(rub * saturate(n.y) * (.35f + 1.5f * fbm(phase + p * 17, 3))) * wear);
        });
        colour(asset.meshes[slabMesh], [&](Vec3 p, Vec3, SurfaceAttrs &a) {
            float t = fbm(phase + p * 1.6f, 5), fine = fbm(phase + p * 13, 3);
            Vec4 c = Vec4{.29f, .277f, .245f, .32f} * (1 + .3f * t + .24f * fine);
            // Rust bleeds from the base plates; gum and drips mark the approach.
            float bleed = 0;
            for (float x : {-1.f, 1.f})
                for (float y : {-1.f, 1.f}) {
                    Vec2 d{p.x - x * (halfW - .03f), p.y - y * halfD - .1f};
                    bleed = std::max(bleed, std::exp(-length(Vec2{d.x * 9, d.y * 5}) + 1.6f * fine));
                }
            c = mix(c, {.17f, .085f, .04f, .2f}, saturate(.7f * bleed) * wear);
            float gum = worley_noise(phase + Vec3{p.x, p.y, 0} * 2.7f).x;
            c = mix(c, {.07f, .064f, .055f, .1f}, .75f * (1 - smoothstep(.055f, .085f, gum)) * wear);
            float shade = std::max(std::abs(p.x) / 1.62f, std::abs(p.y) / .62f);
            a.color_jitter = 0;
            return mix(c, {.12f, .106f, .085f, .16f}, wear * saturate(.5f * (1 - smoothstep(.85f, 1.1f, shade)) + .9f * t));
        });
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                for (auto &a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 410 + 16.8 * stock + 2900;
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
    asset.asset_name = "propane_cage_exchange_rack";
    asset.category = "structure.utility";
    Rack{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("propane_cage_exchange_rack", "structure.utility",
                    "Lockable retail propane exchange cage with 24 cylinders and crash bollards", generate)
