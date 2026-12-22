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

struct Laydown {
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

    PartId timber = asset.register_part("Timber flanges and lagging", "reel.flange");
    PartId steel = asset.register_part("Steel flanges and hubs", "reel.flange");
    PartId fixings = asset.register_part("Through bolts and straps", "reel.hardware");
    PartId wound = asset.register_part("Jacketed cable", "cable.power");
    PartId marks = asset.register_part("Shipping stencils", "reel.marking");
    PartId chocks = asset.register_part("Chocks and dunnage", "reel.chock");
    PartId ground = asset.register_part("Graded gravel", "ground.gravel");

    MaterialId wood = finish(B::WeatheredTimber, "reel_softwood", {.33f, .235f, .14f}, .44f, .83f, D::WoodGrain, .07f, 30);
    MaterialId enamel = finish(B::StandingSeamSteel, "reel_enamel", {.12f, .13f, .13f}, .16f, .5f, D::CorrugatedMetal, .05f, 45);
    MaterialId zinc = finish(B::GalvanizedSteel, "reel_zinc", {.27f, .265f, .25f}, .26f, .48f, D::CorrugatedMetal, .05f, 60, .7f);
    MaterialId oxide = finish(B::RustedSteel, "bolt_oxide", {.1f, .04f, .019f}, .16f, .84f, D::RustedMetal, .2f, 60);
    MaterialId jacket = finish(B::DarkInterior, "polyethylene_jacket", {.011f, .011f, .012f}, .022f, .6f, D::LimeMortar, .015f, 30);
    MaterialId armour = finish(B::GalvanizedSteel, "interlocked_armour", {.2f, .2f, .195f}, .2f, .42f, D::CorrugatedMetal, .06f, 60, .7f);
    MaterialId copper = finish(B::GalvanizedSteel, "stranded_copper", {.36f, .14f, .07f}, .6f, .36f, D::CorrugatedMetal, .05f, 60, .85f);
    MaterialId shrink = finish(B::LimeMortar, "heat_shrink_cap", {.33f, .03f, .02f}, .45f, .4f, D::None, 0, 1, 0, .2f);
    MaterialId ink = finish(B::DarkInterior, "stencil_ink", {.022f, .021f, .02f}, .04f, .8f, D::None);
    MaterialId white = finish(B::LimeMortar, "stencil_white", {.5f, .49f, .45f}, .55f, .6f, D::None);
    MaterialId hollow = mat_id(B::DarkInterior);
    MaterialId stone = finish(B::LimeMortar, "crushed_stone", {.2f, .186f, .165f}, .24f, .9f, D::LimeMortar, .2f, 70);

    // A reel is drawn around its own axis (z) and then stood up or laid flat.
    struct Reel {
        const char *id;
        float radius, width, drum, cable;
        Mat4 xf;
        bool metal, lagged, flat;
        Vec3 rgb;
        float level;
    };
    static Mat4 stood(float x, float y, float radius, float yaw, float roll) {
        return at(x, y, radius - .012f) * Mat4::rotation_z(yaw) * Mat4::rotation_x(kHalfPi) * Mat4::rotation_z(roll);
    }
    std::array<Reel, 5> reels{{
        {"W-2407", 1.2f, 1.24f, .5f, .031f, stood(-2.12f, -.95f, 1.2f, .52f, .3f), false, false, false, {}, .82f},
        {"S-2018", 1.0f, 1.06f, .42f, .024f, stood(.62f, -1.2f, 1.0f, -.3f, .2f), true, false, false, {.028f, .07f, .1f}, .8f},
        {"W-1816", .9f, 1.0f, .4f, .027f, stood(2.55f, -.62f, .9f, .74f, -.5f), false, true, false, {}, .84f},
        {"W-1609", .8f, .82f, .36f, .021f, at(-.35f, 1.12f, .53f) * Mat4::rotation_z(.4f), false, false, true, {}, .83f},
        {"S-1431", .7f, .78f, .3f, .018f, stood(1.72f, 1.3f, .7f, -.62f, .9f), true, false, false, {.24f, .066f, .02f}, .72f},
    }};

    // Colour a board with streaks running along its own grain direction.
    void grain(Mesh &m, Vec3 along, Seed key, float grime = 0) const {
        Rng r(key);
        Vec3 k = r.unit_sphere() * 41;
        float tone = r.range(.72f, 1.2f), warm = r.range(0.f, 1.f);
        float grey = saturate(wear * r.range(.85f, 1.6f));
        Vec4 fresh = mix({.36f, .235f, .12f, .47f}, {.29f, .165f, .078f, .4f}, warm);
        colour(m, [&](Vec3 p, Vec3, SurfaceAttrs &) {
            float s = dot(p, along);
            Vec3 across = p - along * s;
            float fibre = fbm(k + across * 46 + along * (s * 1.5f), 3), blot = fbm(k + p * 2.6f, 3);
            Vec4 c = mix(fresh, {.175f, .152f, .125f, .27f}, saturate(grey + .9f * blot));
            c = c * (tone * (1 + .85f * fibre));
            // Knots darken an elongated patch of fibres.
            float knot = worley_noise(k + across * 7 + along * (s * 2.4f)).x;
            c = mix(c, {.075f, .045f, .025f, .13f}, .8f * (1 - smoothstep(.1f, .19f, knot)));
            return mix(c, {.13f, .1f, .07f, .18f}, saturate(grime + .5f * blot) * grime);
        });
    }

    // One board of a disc flange: straight sides, ends cut to the circle.
    void stave(Frame f, float radius, float y0, float y1, float z, float thick, float out, Seed key) const {
        auto half = [&](float y) { return std::sqrt(std::max(0.f, radius * radius - y * y)); };
        Rng r(key);
        float cup = r.range(-.003f, .003f), wane = r.range(0.f, .006f);
        int nx = std::max(4, int(2 * radius / .034f)), ny = std::max(2, int((y1 - y0) / .03f));
        auto lay = [&](Mesh m, Vec3 n) {
            if (dot(m.normals[m.normals.size() / 2], n) < 0) {
                for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
                for (Vec3 &v : m.normals) v = -v;
            }
            grain(m, X, key);
            f.add(m);
        };
        lay(grid(nx, ny, wood, timber, [&](float u, float v) {
                float y = lerpf(y0, y1, v), h = half(y) - wane;
                return Vec3{lerpf(-h, h, u), y, z + out * (thick * .5f + cup * (4 * v * (1 - v)))};
            }), Z * out);
        for (float s : {-1.f, 1.f}) {
            lay(grid(6, 2, wood, timber, [&](float u, float v) {
                    float y = lerpf(y0, y1, u);
                    return Vec3{s * (half(y) - wane), y, z + thick * (v - .5f)};
                }), X * s);
            float y = s < 0 ? y0 : y1;
            lay(grid(nx, 1, wood, timber, [&](float u, float v) {
                    float h = half(y) - wane;
                    return Vec3{lerpf(-h, h, u), y, z + thick * (v - .5f)};
                }), Y * s);
        }
    }

    void timberFlange(const Reel &reel, Frame f, Frame bolts, float side, size_t which) {
        constexpr float thick = .038f;
        Seed key = seed.child("flange", which * 2 + (side > 0));
        // Two plies laid crosswise and clenched together.
        for (int ply : {0, 1}) {
            auto g = f.local(Mat4::rotation_z(ply ? kHalfPi : 0));
            int n = int(std::round(2 * reel.radius / .185f));
            float pitch = 2 * reel.radius / n;
            for (int i = 0; i < n; i++) {
                float y0 = -reel.radius + i * pitch + .002f, y1 = y0 + pitch - .004f;
                // Handling breaks a corner off the odd outer board.
                float shy = !ply && Rng(key.child("loss", uint64_t(i))).chance(.16f * wear + .3f * env.wind_damage) ? .035f : 0;
                stave(g, reel.radius - shy, y0, y1, side * (reel.width * .5f - thick * (ply ? 1.5f : .5f)), thick,
                      ply ? -side : side, key.child("board", uint64_t(ply * 40 + i)));
            }
        }
        float face = side * reel.width * .5f;
        Vec3 out = Z * side;
        for (int ring : {0, 1}) {
            int n = ring ? 8 : int(reel.radius * 16);
            float r = ring ? reel.drum * .86f : reel.radius * .9f;
            for (int i = 0; i < n; i++) {
                float a = kTwoPi * (float(i) + .5f * ring) / n;
                Vec3 p{r * std::cos(a), r * std::sin(a), face};
                if (ring) {
                    bolts.rod(p, p + out * .004f, .032f, oxide, 20);
                    bolts.rod(p, p + out * .021f, .0165f, oxide, 6);
                    bolts.rod(p, p + out * .036f, .0088f, zinc, 10);
                } else
                    bolts.rod(p, p + out * .0022f, .0062f, oxide, 8);
            }
        }
        hub(bolts, face, side, .038f + .012f * reel.radius);
    }
    void hub(Frame f, float face, float side, float bore) const {
        Vec3 c = Z * face, out = Z * side;
        f.rod(c, c + out * .0012f, bore, hollow, 28);
        f.ring(c, out, bore, bore + .052f, .0065f, oxide, 36);
        for (int i = 0; i < 4; i++) {
            float a = kTwoPi * (float(i) + .5f) / 4, r = bore + .034f;
            Vec3 p = c + Vec3{r * std::cos(a), r * std::sin(a), side * .005f};
            f.rod(p, p + out * .009f, .009f, zinc, 6);
        }
    }

    // Pressed sheet flange with swaged ribs and a rolled tubular rim.
    void steelFlange(const Reel &reel, Frame f, Frame bolts, float side) {
        float face = side * (reel.width * .5f - .03f), inner = .06f;
        for (float skin : {1.f, -1.f}) {
            Mesh m = grid(150, 26, enamel, steel, [&](float u, float v) {
                float a = kTwoPi * u, r = lerpf(inner, reel.radius - .012f, v);
                float spoke = std::abs(std::remainder(a, kTwoPi / 12)) * r;
                float rib = (1 - smoothstep(.02f, .04f, spoke)) * smoothstep(reel.drum * .95f, reel.drum * 1.12f, r) *
                            (1 - smoothstep(reel.radius * .88f, reel.radius * .95f, r));
                float step = .01f * smoothstep(reel.drum * .82f, reel.drum * .9f, r);
                float buckle = .012f * gradient_noise(phase + Vec3{std::cos(a) * 2, std::sin(a) * 2, reel.radius * 9}) * v * v * wear;
                return Vec3{r * std::cos(a), r * std::sin(a), face + side * (.018f * rib + step + buckle) + side * skin * .002f};
            });
            if ((side * skin) < 0) {
                for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
                geom_ops::compute_normals(m);
            }
            f.add(m);
        }
        Mesh rim = grid(150, 14, enamel, steel, [&](float u, float v) {
            float a = kTwoPi * u, b = kTwoPi * v, r = reel.radius - .024f + .024f * std::cos(b);
            return Vec3{r * std::cos(a), r * std::sin(a), face + .024f * std::sin(b)};
        });
        f.add(rim);
        for (int i = 0; i < 10; i++) {
            float a = kTwoPi * i / 10, r = reel.drum * .74f;
            Vec3 p{r * std::cos(a), r * std::sin(a), face}, out = Z * side;
            bolts.rod(p, p + out * .006f, .024f, zinc, 18);
            bolts.rod(p, p + out * .02f, .0145f, oxide, 6);
        }
        hub(bolts, face, side, .05f);
    }

    // The visible winding: a full layer, with the last pass stopping part way.
    void winding(const Reel &reel, CurveSet &c, Seed key) const {
        Rng r(key);
        float gap = reel.cable * 2.03f, inner = reel.width * .5f - (reel.metal ? .045f : .08f) - reel.cable;
        int turns = int(2 * inner / gap);
        float full = reel.radius * reel.level, stop = r.range(.45f, .7f);
        for (int layer : {0, 1}) {
            float radius = full - (layer ? 0 : reel.cable * 1.74f);
            int count = layer ? int(turns * stop) : turns;
            std::vector<Vec3> pts;
            std::vector<float> rad;
            constexpr int seg = 44;
            float drift = r.uniform() * 40, tint = r.range(-.4f, .2f);
            for (int i = 0; i <= count * seg; i++) {
                float t = float(i) / seg, a = kTwoPi * t;
                // Each turn sits in the groove below, then steps over in a short crossover.
                float lane = std::floor(t) + smoothstep(.82f, 1.f, t - std::floor(t));
                float loose = gradient_noise({drift + t * 2.3f, lane * .4f, float(layer)});
                float z = -inner + (lane + .5f * float(layer)) * gap + .16f * gap * loose;
                float rr = radius + reel.cable * (.12f * loose + .1f * std::sin(a * 2 + drift));
                pts.push_back(reel.xf.transform_point({rr * std::cos(a), rr * std::sin(a), clampf(z, -inner, inner)}));
                rad.push_back(reel.cable);
            }
            c.add_strand(pts, rad, tint);
        }
    }

    // Boards nailed across the flange rims, bound with two steel straps.
    void lagging(const Reel &reel, Frame f, Frame bolts, size_t which) {
        int n = int(kTwoPi * reel.radius / .132f);
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("lag", which * 100 + uint64_t(i)));
            float a = kTwoPi * i / n, proud = r.range(0.f, .006f), skew = r.range(-.008f, .008f), over = r.range(-.014f, .014f);
            if ((i > 6 && i < 11) || r.chance(.05f * wear)) continue;
            Mesh b = block({.026f, .124f, reel.width + .012f}, .003f, .05f, wood, timber);
            grain(b, Z, seed.child("lag grain", which * 100 + uint64_t(i)));
            auto g = f.local(Mat4::rotation_z(a) * at(reel.radius + .013f + proud, 0, over) * Mat4::rotation_x(skew));
            g.add(b);
            auto h = bolts;
            h.xf = g.xf;
            for (float z : {-.5f, .5f})
                for (float y : {-.035f, .035f}) {
                    Vec3 p{.0125f, y, z * (reel.width - .045f)};
                    h.rod(p, p + X * .0024f, .0055f, oxide, 8);
                }
        }
        for (float z : {-.27f, .27f}) bolts.ring({0, 0, z * reel.width - .016f}, Z, reel.radius + .03f, reel.radius + .0318f, .032f, oxide, 120);
    }

    void tail(CurveSet &c, std::vector<Vec3> points, float radius, float tint, Frame f, bool stripped) const {
        // Densify so the loose end keeps the stiffness of a heavy cable.
        std::vector<Vec3> pts;
        for (size_t i = 0; i + 1 < points.size(); i++)
            for (int k = 0; k < 6; k++) {
                Vec3 a = points[i ? i - 1 : 0], b = points[i], d = points[i + 1], e = points[std::min(i + 2, points.size() - 1)];
                float t = float(k) / 6;
                pts.push_back((b * 2 + (d - a) * t + (a * 2 - b * 5 + d * 4 - e) * (t * t) + (b * 3 - a - d * 3 + e) * (t * t * t)) * .5f);
            }
        pts.push_back(points.back());
        c.add_strand(pts, std::vector<float>(pts.size(), radius), tint);
        Vec3 end = pts.back(), dir = normalize(end - pts[pts.size() - 3]);
        if (!stripped) {
            f.rod(end - dir * .07f, end + dir * .02f, radius * 1.13f, shrink, 20);
            return;
        }
        f.rod(end - dir * .01f, end + dir * .07f, radius * .86f, armour, 18);
        Basis b = Basis::from_normal(dir);
        for (int i = 0; i < 3; i++) {
            float a = kTwoPi * i / 3;
            Vec3 o = (b.tangent * std::cos(a) + b.bitangent * std::sin(a)) * radius * .45f;
            f.rod(end + o, end + o + dir * (.15f + .02f * i), radius * .37f, i == 1 ? shrink : jacket, 12);
            f.rod(end + o, end + o + dir * (.2f + .02f * i), radius * .25f, copper, 10);
        }
    }

    void stencils(const Reel &reel, Frame f, size_t which) {
        Seed key = seed.child("ink", which);
        for (float side : {-1.f, 1.f}) {
            float face = side * (reel.width * .5f + (reel.metal ? .001f : .0014f));
            // Letters read upright whichever way the reel last came to rest.
            Vec3 up = reel.flat ? Y : Vec3{reel.xf.m[8], reel.xf.m[9], 0};
            up = normalize(up);
            auto d = f.local(reel.xf * facing({0, 0, face}, Z * side, up));
            float s = reel.radius, r = s * .69f;
            float loss = .16f * wear;
            // Ribbed sheet cannot take a stencil, so steel reels carry a welded plate.
            if (reel.metal) d.offset(0, r, -.003f).box({}, {.6f * s, .19f * s, .005f}, white, .001f);
            lettering(d.offset(0, r, 0), reel.id, .115f * s, ink, key.child("id", side > 0), loss, .17f);
            if (reel.metal) continue;
            lettering(d.offset(0, -r + .07f * s, 0), "3-C 500 KCMIL", .068f * s, ink, key.child("a", side > 0), loss);
            lettering(d.offset(0, -r - .05f * s, 0), "15KV 1640 FT", .068f * s, ink, key.child("b", side > 0), loss);
            auto arrow = d.offset(-.69f * s, .12f * s, 0);
            lettering(arrow, "ROLL", .07f * s, ink, key.child("c", side > 0), loss);
            arrow.box({-.02f * s, -.1f * s, .0004f}, {.2f * s, .018f * s, .0008f}, ink);
            for (float t : {-1.f, 1.f})
                arrow.local(at(.075f * s, (-.1f + t * .028f) * s, .0004f) * Mat4::rotation_z(-t * .75f)).box({}, {.09f * s, .018f * s, .0008f}, ink);
        }
    }

    void supports() {
        auto f = group("Chocks and dunnage", chocks);
        f.step = .05f;
        for (size_t i = 0; i < reels.size(); i++) {
            const Reel &reel = reels[i];
            Vec3 c{reel.xf.m[3], reel.xf.m[7], 0};
            Vec3 axle = normalize(Vec3{reel.xf.m[2], reel.xf.m[6], 0}), travel = cross(Z, axle);
            for (int s : {-1, 1}) {
                Rng r(seed.child("chock", i * 2 + (s > 0)));
                float slide = r.range(-.05f, .05f), yaw = r.range(-.06f, .06f);
                if (reel.flat) {
                    Mesh b = block({1.45f, .1f, .13f}, .004f, .045f, wood, chocks);
                    grain(b, X, seed.child("dunnage", uint64_t(s > 0)), .4f);
                    f.local(at(c.x + slide, c.y, .052f) * Mat4::rotation_z(.25f + yaw) * at(0, s * .37f, 0)).add(b);
                    continue;
                }
                // A sawn wedge under each quarter; its thin edge meets the rim.
                for (float side : {-1.f, 1.f}) {
                    Frame w = f.local(Mat4::from_basis(travel * float(s), Z, cross(travel * float(s), Z), c + axle * (side * (reel.width * .5f - .06f)) + travel * (s * (reel.radius * .3f + slide * .2f))) * Mat4::rotation_y(yaw));
                    Mesh m;
                    Frame local{m, chocks, {}, .045f};
                    local.prism({{0, -.012f}, {.32f, -.012f}, {.32f, .13f}, {.27f, .13f}, {0, .012f}}, -.06f, .06f, wood);
                    grain(m, X, seed.child("wedge", i * 4 + uint64_t(s > 0) * 2 + (side > 0)), .45f);
                    w.add(m);
                }
            }
        }
    }

    void yard() {
        std::array<size_t, 4> gravel;
        for (size_t i = 0; i < gravel.size(); i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_strength = .5f;
            o.material = stone;
            o.part = ground;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), {1, .8f, .62f}, o));
            gravel[i] = repeat(std::move(p));
        }
        for (int i = 0; i < 17000; i++) {
            Rng r(seed.child("grit", uint64_t(i)));
            float x = r.range(-3.5f, 3.5f), y = r.range(-2.5f, 2.5f);
            float s = .006f + .024f * std::pow(r.uniform(), 2.2f), yaw = r.uniform() * kTwoPi, tone = r.range(.45f, 1.35f), warm = r.range(-.08f, .1f);
            // Tyres sweep stone out of two lanes and heap it between them.
            float lane = std::exp(-std::pow((std::abs(y - .15f) - .85f) / .22f, 2.f));
            if (r.chance(.75f * lane) || !r.chance(.62f + fbm(phase + Vec3{x, y, 0}, 3))) continue;
            InstanceState st;
            st.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
            st.nir_scale = tone;
            asset.instances[gravel[size_t(i % 4)]].add(at(x, y, .1f * s) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        }
        CutoutVolume pad;
        pad.half_extents = {3.9f, 2.9f, 1};
        pad.blend_width = 2;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 26;
        hint.slope_deg = .5f;
        hint.relief_amplitude = .07f;
        hint.ground_material = hint.accent_material = mat_id(B::GravelRoad);
        hint.grass_density = .35f;
        hint.preferred_camera_dist = 10;
        hint.preferred_target_z = 1.05f;
    }

    void build() {
        asset.meshes.reserve(12);
        Frame bolts = group("Bolts, hubs and straps", fixings);
        Frame boards = group("Flange boards", timber);
        std::array<CurveSet, 5> coils;
        std::array<size_t, 5> painted{};
        for (size_t i = 0; i < reels.size(); i++) {
            auto &reel = reels[i];
            auto b = bolts;
            b.xf = reel.xf;
            if (reel.metal) painted[i] = asset.meshes.size();
            Frame f = reel.metal ? group("Pressed steel reel", steel) : boards;
            f.xf = reel.xf;
            for (float side : {-1.f, 1.f})
                if (reel.metal) steelFlange(reel, f, b, side);
                else timberFlange(reel, f, b, side, i);
            if (reel.lagged) lagging(reel, f, b, i);
            coils[i].name = "Wound cable";
            coils[i].type = CurveSet::CurveType::RoundBSpline;
            coils[i].material = i == 4 ? armour : jacket;
            coils[i].part = wound;
            winding(reel, coils[i], seed.child("wind", i));
        }
        auto ends = bolts.as(wound);
        ends.xf = {};
        // The big reel pays off from underneath; the flat one spills over its flange.
        {
            const Reel &a = reels[0];
            float r = a.radius * a.level;
            std::vector<Vec3> path;
            for (float t : {.55f, .3f, .08f}) path.push_back(a.xf.transform_point(Mat4::rotation_z(-.3f).transform_point({-r * std::sin(t), -r * std::cos(t), -.12f})));
            Vec3 side = normalize(path[2] - path[0]);
            side.z = 0;
            side = normalize(side);
            Vec3 q = path.back(), bend = cross(Z, side);
            for (auto [d, w, z] : {std::array<float, 3>{.35f, .0f, .22f}, {.7f, .04f, .07f}, {1.05f, .16f, .032f}, {1.35f, .4f, .032f}, {1.45f, .75f, .032f}, {1.25f, 1.02f, .034f}}) {
                Vec3 p = q + side * d + bend * w;
                path.push_back({p.x, p.y, z});
            }
            tail(coils[0], path, a.cable, -.2f, ends, true);
            const Reel &b = reels[3];
            float rb = b.radius * b.level;
            Vec3 o{b.xf.m[3], b.xf.m[7], 0};
            std::vector<Vec3> loop;
            for (auto [ang, rad, z] : {std::array<float, 3>{.2f, rb, .74f}, {.5f, rb + .02f, .76f}, {.8f, .84f, .6f}, {1.05f, .98f, .3f}, {1.3f, 1.06f, .06f}, {1.6f, 1.12f, .021f}, {1.95f, 1.1f, .021f}, {2.3f, 1.13f, .029f}})
                loop.push_back(o + Vec3{rad * std::cos(ang), rad * std::sin(ang), z});
            tail(coils[3], loop, b.cable, .1f, ends, false);
        }
        // A hand-coiled remnant beside the largest reel.
        std::vector<Vec3> hank;
        Rng h(seed.child("hank"));
        float lean = h.uniform() * 9;
        for (int i = 0; i <= 7 * 26; i++) {
            float t = float(i) / 26, a = kTwoPi * t, n = gradient_noise({t * 1.7f, lean, 0});
            float r = .39f + .05f * n + .025f * std::sin(t * 4), lift = .02f + .019f * std::floor(t * .72f) + .012f * std::abs(n);
            hank.push_back({-2.35f + r * std::cos(a), 1.72f + .93f * r * std::sin(a), lift});
        }
        coils[1].add_strand(hank, std::vector<float>(hank.size(), .0185f), .25f);
        for (auto &c : coils) asset.curves.push_back(std::move(c));
        supports();
        Frame ink = group("Shipping stencils", marks);
        for (size_t i = 0; i < reels.size(); i++) stencils(reels[i], ink, i);
        yard();

        geom_ops::populate_surface_attrs(asset);
        for (size_t i = 0; i < reels.size(); i++) {
            const Reel &reel = reels[i];
            if (!reel.metal) continue;
            Mat4 inv = reel.xf.inverse_affine();
            colour(asset.meshes[painted[i]], [&](Vec3 w, Vec3, SurfaceAttrs &a) {
                Vec3 p = inv.transform_point(w);
                float rim = smoothstep(reel.radius - .07f, reel.radius - .01f, length(Vec2{p.x, p.y}));
                float fine = fbm(phase + p * 11, 3), broad = fbm(phase + p * 2.4f, 4);
                float run = fbm(phase + Vec3{w.x * 19, w.y * 19, w.z * 1.2f}, 3);
                float decay = wear * (.3f + .3f * rim + .25f * (1 - a.ao) + .2f * std::exp(-4 * w.z)) + .75f * fine + .16f * broad + .4f * run;
                float rust = smoothstep(.48f, .6f, decay);
                Vec4 c(reel.rgb, .05f + .7f * luminance(reel.rgb) + .4f * reel.rgb.x);
                c = mix(c, {.15f, .15f, .145f, .2f}, wear * (.12f + .3f * std::max(0.f, broad))) * (1 + .3f * broad + .35f * run);
                c = mix(c, mix({.05f, .022f, .013f, .09f}, {.17f, .062f, .024f, .21f}, saturate(.5f + 1.6f * fine)), rust);
                return mix(c, {.17f, .15f, .12f, .21f}, .6f * std::exp(-7 * std::max(0.f, w.z)));
            });
        }
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                for (auto &a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 14600;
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
    asset.asset_name = "stacked_cable_reel_spools";
    asset.category = "structure.utility";
    Laydown{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_cable_reel_spools", "structure.utility",
                    "Utility laydown of timber and steel cable reels on graded gravel", generate)
