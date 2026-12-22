#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using geom_ops::append_mesh;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Poly = std::vector<Vec2>;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Drawing frame of a face: x to the viewer's right, y up, z outward.
Mat4 facing(Vec3 o, Vec3 n, Vec3 up = Z) { return Mat4::from_basis(cross(up, n), up, n, o); }

// Centred rolled section with its corner radius cut as a chamfer.
Poly rect(float w, float h, float c = 0) {
    float x = .5f * w, y = .5f * h;
    if (c <= 0) return {{-x, -y}, {x, -y}, {x, y}, {-x, y}};
    return {{c - x, -y}, {x - c, -y}, {x, c - y}, {x, y - c}, {x - c, y}, {c - x, y}, {-x, y - c}, {-x, c - y}};
}

// Replace the corners of a polyline with short arcs.
Path fillet(const Path &p, float r, int n = 5) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 a = p[i - 1] - p[i], b = p[i + 1] - p[i];
        float d = std::min({r, .48f * length(a), .48f * length(b)});
        Vec3 s = p[i] + normalize(a) * d, e = p[i] + normalize(b) * d;
        for (int k = 0; k <= n; k++) {
            float t = float(k) / n;
            q.push_back(s * ((1 - t) * (1 - t)) + p[i] * (2 * t * (1 - t)) + e * (t * t));
        }
    }
    q.push_back(p.back());
    return q;
}

// Stencil capitals on a 4 x 6 grid. Digit pairs are pen positions, spaces lift the pen.
const char *glyph(char c) {
    static const std::map<char, const char *> pen = {
        {'A', "0004264440 0242"}, {'B', "00063645443303 3342413000"}, {'C', "4536160501103041"},
        {'D', "00063645413000"}, {'E', "46060040 0333"}, {'F', "460600 0333"}, {'G', "4536160501103041 4323"},
        {'H', "0006 4046 0343"}, {'I', "2026"}, {'K', "0006 4602 1340"}, {'L', "060040"}, {'M', "0006234640"},
        {'N', "00064046"}, {'O', "100105163645413010"}, {'P', "00063645443303"}, {'R', "00063645443303 2340"},
        {'S', "453616050413334241301001"}, {'T', "0646 2620"}, {'U', "060110304146"}, {'V', "062046"},
        {'W', "0610243046"}, {'X', "0046 0640"}, {'Y', "0623 4623 2320"}, {'0', "100105163645413010"},
        {'1', "152620"}, {'2', "0516364544000040"}, {'3', "05163645443313 334241301001"}, {'4', "30360242"},
        {'5', "460603334241301001"}, {'6', "4536160501103041423303"}, {'7', "064610"},
        {'8', "13040516364544331302011030414233"}, {'9', "011030414536160504133344"}, {'-', "1333"}, {'.', "2021"}};
    auto it = pen.find(c);
    return it == pen.end() ? "" : it->second;
}

struct Rig {
    Mesh *mesh;
    PartId part;
    MaterialId mat;
    Mat4 frame{};
    float tint = 0;

    Rig in(const Mat4 &f) const { return {mesh, part, mat, frame * f, tint}; }
    Rig in(Vec3 p) const { return in(Mat4::translation(p)); }
    Rig of(MaterialId m) const { return {mesh, part, m, frame, tint}; }
    Rig as(PartId p) const { return {mesh, p, mat, frame, tint}; }
    Rig shade(float t) const { return {mesh, part, mat, frame, t}; }
    void add(const Mesh &m) const { append_mesh(*mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0) const {
        in(c).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part));
    }
    // Convex section swept from a to b, optionally tapering. Stations along
    // the run keep baked occlusion local to the joints of a long member.
    void prism(const Poly &s, Vec3 a, Vec3 b, Vec3 up = Z, float pitch = 1.7f, Vec2 taper = {1, 1}) const {
        Vec3 d = normalize(b - a);
        if (std::abs(dot(d, up)) > .999f) up = std::abs(d.y) < .9f ? Y : X;
        Vec3 r = normalize(cross(up, d)), u = cross(d, r);
        int rows = std::max(1, int(std::ceil(length(b - a) / pitch)));
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto put = [&](Vec2 q, float t, Vec3 n) {
            q = {q.x * lerpf(1, taper.x, t), q.y * lerpf(1, taper.y, t)};
            m.positions.push_back(lerp(a, b, t) + r * q.x + u * q.y);
            m.normals.push_back(n);
            m.uvs.push_back({q.x + q.y, t});
        };
        for (size_t i = 0; i < s.size(); i++) {
            Vec2 p = s[i], q = s[(i + 1) % s.size()], e = q - p;
            Vec3 n = normalize(r * e.y - u * e.x);
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; j++) {
                put(p, float(j) / rows, n);
                put(q, float(j) / rows, n);
                uint32_t c = k + 2 * j;
                if (j < rows) m.indices.insert(m.indices.end(), {c, c + 1, c + 3, c, c + 3, c + 2});
            }
        }
        for (int e = 0; e < 2; e++) {
            uint32_t k = m.positions.size();
            for (Vec2 q : s) put(q, e, d * (e ? 1.f : -1.f));
            for (uint32_t i = 2; i < s.size(); i++)
                m.indices.insert(m.indices.end(), {k, k + (e ? i - 1 : i), k + (e ? i : i - 1)});
        }
        add(m);
    }
    void beam(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        prism(rect(w, h, .08f * std::min(w, h)), a, b, up);
    }
    // Flat plate cut to a convex outline in the XY plane of the frame.
    void plate(const Poly &s, float t) const { prism(s, Z * (-.5f * t), Z * (.5f * t), Y); }
    void cone(Vec3 a, Vec3 b, float r0, float r1, int n = 16) const {
        auto f = Basis::from_normal(b - a);
        float l = length(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r0, r1, l, n, std::max(1, int(l / 2.4f)), mat, part));
    }
    void tube(Vec3 a, Vec3 b, float r, int n = 8) const { cone(a, b, r, r, n); }
    // Round bar or hose along a polyline with a transported frame.
    void pipe(const Path &p, float r, int n = 10) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 side;
        float run = 0;
        for (size_t j = 0; j < p.size(); j++) {
            Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                               (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
            side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
            Vec3 over = cross(d, side);
            if (j) run += length(p[j] - p[j - 1]);
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * i / n;
                Vec3 o = side * std::cos(a) + over * std::sin(a);
                uint32_t k = m.positions.size(), q = k + n + 1;
                m.positions.push_back(p[j] + o * r);
                m.normals.push_back(o);
                m.uvs.push_back({a * r, run});
                if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
            }
        }
        add(m);
    }
    // Turned profile in (radius, height) about Z. Rising runs face outward.
    void turn(const Poly &s, int n = 24, bool smooth = false) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto slope = [&](size_t j) {
            Vec2 d = s[j + 1] - s[j];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        for (size_t j = 0; j + 1 < s.size(); j++) {
            Vec2 low = slope(j), high = low;
            if (smooth && j) low = low + slope(j - 1);
            if (smooth && j + 2 < s.size()) high = high + slope(j + 1);
            for (int e = 0; e < 2; e++)
                for (int i = 0; i <= n; i++) {
                    Vec2 q = s[j + e], w = e ? high : low;
                    float a = kTwoPi * i / n, c = std::cos(a), v = std::sin(a);
                    uint32_t k = m.positions.size(), t = k + n + 1;
                    m.positions.push_back({q.x * c, q.x * v, q.y});
                    m.normals.push_back(normalize(Vec3{w.x * c, w.x * v, w.y}));
                    m.uvs.push_back({a, q.y});
                    if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, t + 1, k, t + 1, t});
                }
        }
        add(m);
    }
    // Trapezoidal sheeting in the XY plane of the frame, flutes along Y, crests at z = 0.
    void sheet(float w, float h, float pitch, float depth, int rows = 2) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        int n = std::max(1, int(std::round(w / pitch)));
        float p = w / n;
        auto fold = [&](float u0, float u1, float d0, float d1) {
            Vec3 nrm = normalize(Vec3{d0 - d1, 0, u1 - u0});
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; j++) {
                float v = h * (float(j) / rows - .5f);
                for (int e = 0; e < 2; e++) {
                    m.positions.push_back({e ? u1 : u0, v, e ? d1 : d0});
                    m.normals.push_back(nrm);
                    m.uvs.push_back({e ? u1 : u0, v});
                }
                uint32_t c = k + 2 * j;
                if (j < rows) m.indices.insert(m.indices.end(), {c, c + 1, c + 3, c, c + 3, c + 2});
            }
        };
        for (int i = 0; i < n; i++) {
            float u = i * p - .5f * w;
            fold(u, u + .13f * p, 0, 0);
            fold(u + .13f * p, u + .37f * p, 0, -depth);
            fold(u + .37f * p, u + .63f * p, -depth, -depth);
            fold(u + .63f * p, u + .87f * p, -depth, 0);
            fold(u + .87f * p, u + p, 0, 0);
        }
        add(m);
    }
    // Painted marking: a one-sided convex outline in the XY plane of the frame.
    void flat(const Poly &s) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (uint32_t i = 0; i < s.size(); i++) {
            m.positions.push_back({s[i].x, s[i].y, 0});
            m.normals.push_back(Z);
            m.uvs.push_back(s[i]);
            if (i > 1) m.indices.insert(m.indices.end(), {0u, i - 1, i});
        }
        add(m);
    }
    // Stencilled lettering centred on the frame origin.
    void print(const std::string &text, float h) const {
        float g = h / 6.9f, w = .9f * g, pen = -.5f * (6.2f * g * text.size() - 2.2f * g);
        for (char c : text) {
            std::string p;
            std::vector<std::string> runs{""};
            for (const char *k = glyph(c); *k; ++k)
                *k == ' ' ? runs.push_back("") : runs.back().push_back(*k);
            for (auto &run : runs)
                for (size_t i = 0; i + 3 < run.size(); i += 2) {
                    Vec2 a{pen + (run[i] - '0') * g, (run[i + 1] - '3') * g};
                    Vec2 b{pen + (run[i + 2] - '0') * g, (run[i + 3] - '3') * g};
                    Vec2 d = (b - a) / std::max(1e-6f, length(b - a)), n{-d.y * .5f * w, d.x * .5f * w};
                    a = a - d * (.42f * w), b = b + d * (.42f * w);
                    flat({a - n, b - n, b + n, a + n});
                }
            pen += 6.2f * g;
        }
    }
    // Tubular guardrail standing on a path, with knee rail and toe board.
    void rail(const Path &p, float h = 1.1f, float gap = 1.6f, float r = .022f) const {
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / gap)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 q = lerp(a, b, float(k) / n);
                tube(q, q + Z * h, r, 6);
            }
            tube(a + Z * h, b + Z * h, r, 6);
            tube(a + Z * (.55f * h), b + Z * (.55f * h), .8f * r, 6);
            if (std::abs(a.z - b.z) < .05f) prism(rect(.008f, .12f), a + Z * .06f, b + Z * .06f);
        }
    }
    // Rust breaking through the paint, with a stain running down the frame's -Y.
    void scab(Rng &r, float size, float run) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        constexpr int n = 13;
        float phase = r.range(0, 99);
        m.positions.push_back({});
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n, c = std::cos(a), s = std::sin(a);
            float q = size * (.62f + .75f * gradient_noise({2.1f * c + phase, 2.1f * s, phase}));
            m.positions.push_back({q * c, q * s * .7f - (s < -.7f ? run * r.uniform() : 0), 0});
            m.indices.insert(m.indices.end(), {0u, uint32_t(i + 1), uint32_t((i + 1) % n + 1)});
        }
        m.normals.assign(m.positions.size(), Z);
        add(m);
    }
};

// Two-pack coating over primed plate. Chalking is folded into the reflectance.
MaterialId paint(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough = .46f, float coat = .12f) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.mat_class = MaterialClass::OpaqueDielectric;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.metallic = 0;
    m.anisotropy = 0;
    m.roughness = rough;
    m.coat_weight = coat;
    m.coat_roughness = .3f;
    m.bump_strength = .03f;
    m.weathering_tint = {.105f, .07f, .046f};
    m.thermal_emissivity = .91f;
    return a.custom_materials.register_material(m);
}

MaterialId metal(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, float metallic) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.metallic = metallic;
    m.weathering_tint = {.12f, .075f, .045f};
    return a.custom_materials.register_material(m);
}

// Dielectric without pattern: rubber, plastics, road paint.
MaterialId plain(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, D detail = D::None) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    m.weathering_tint = {.085f, .074f, .06f};
    return a.custom_materials.register_material(m);
}

// Trafficked paving keeps its pores scoured, so it borrows the aggregate and
// crack field of asphalt instead of the mossy cast-concrete response.
MaterialId pavement(AssetGeometry &a, const char *name, Vec3 rgb, float nir) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.bump_strength = .15f;
    m.roughness = .82f;
    m.weathering_tint = rgb * .38f;
    return a.custom_materials.register_material(m);
}

// Streaks gather on steep plate, chalk and dust on ledges. The renderer turns
// the drip channel into vertical runs in world space.
void weather(AssetGeometry &a, Seed seed, float amount) {
    Vec3 o = Rng(seed).unit_sphere() * 40;
    auto coat = [&](Mesh &m) {
        for (size_t i = 0; i < m.positions.size(); i++) {
            auto &t = m.attrs[i];
            float blotch = fbm(o + m.positions[i] * .43f, 3), steep = 1 - std::abs(m.normals[i].z);
            t.wear = saturate(t.wear + amount * (.24f + .55f * blotch));
            t.drip_factor = saturate(amount * steep * (.62f + 1.1f * blotch));
            t.color_jitter = clampf(t.color_jitter + .3f * blotch, -1, 1);
        }
    };
    for (auto &m : a.meshes) geom_ops::ensure_attrs(m), coat(m);
    for (auto &p : a.prototypes)
        for (auto &m : p.meshes) geom_ops::ensure_attrs(m), coat(m);
}

struct Livery {
    MaterialId skin, ink;
    std::string line, code;
};

// ISO 1AAA dry box: bottom centre at the frame origin, long axis X, doors at +X.
void box40(Rig r, const Livery &v, MaterialId steel, MaterialId dark, float len = 12.192f, float high = 2.896f) {
    constexpr float w = 2.438f;
    float x = .5f * len, y = .5f * w;
    r = r.of(v.skin);
    for (float s : ends) {
        for (float t : ends) {
            r.prism(rect(.13f, .15f), {s * (x - .075f), t * (y - .065f), .1f}, {s * (x - .075f), t * (y - .065f), high - .1f});
            for (float z : {.059f, high - .059f}) {
                Vec3 c{s * (x - .089f), t * (y - .081f), z};
                r.shade(-.25f).box(c, {.178f, .162f, .118f}, .008f);
                r.of(dark).box(c + X * (s * .06f), {.0615f, .07f, .06f});
                r.of(dark).box(c + Y * (t * .05f), {.08f, .0635f, .055f});
                r.of(dark).box(c + Z * (z > 1 ? .03f : -.03f), {.11f, .06f, .0605f});
            }
        }
        r.prism(rect(.06f, .15f), {-x + .1f, s * (y - .035f), .1f}, {x - .1f, s * (y - .035f), .1f});
        r.prism(rect(.06f, .07f), {-x + .1f, s * (y - .035f), high - .05f}, {x - .1f, s * (y - .035f), high - .05f});
        r.prism(rect(.1f, .13f), {s * (x - .06f), -y + .1f, .09f}, {s * (x - .06f), y - .1f, .09f});
        r.prism(rect(.1f, .11f), {s * (x - .06f), -y + .1f, high - .07f}, {s * (x - .06f), y - .1f, high - .07f});
        r.in(facing({0, s * (y - .012f), .5f * high + .03f}, Y * s)).sheet(len - .3f, high - .28f, .278f, .036f, 3);
        // Panel print rides on the crests, clear of the corrugation.
        auto art = r.of(v.ink).in(facing({0, s * (y - .008f), 0}, Y * s));
        art.in(Vec3{-.12f * len, .57f * high, 0}).print(v.line, .72f);
        art.in(Vec3{x - 1.75f, high - .5f, 0}).print(v.code, .19f);
        art.in(Vec3{x - 1.45f, high - .82f, 0}).print("45G1", .16f);
    }
    r.in(facing({-x + .03f, 0, .5f * high}, -X)).sheet(w - .28f, high - .26f, .25f, .045f, 2);
    r.in(Mat4::from_basis(Y, -X, Z, {0, 0, high - .006f})).sheet(w - .1f, len - .24f, 2.4f, .001f, 5);
    r.in(facing({0, 0, high - .004f}, Z, Y)).sheet(len - .5f, w - .3f, .209f, .02f, 2);
    r.of(dark).box({0, 0, .16f}, {len - .25f, w - .14f, .05f});
    for (float u = -x + .6f; u < x - .4f; u += .61f) r.shade(-.3f).box({u, 0, .09f}, {.045f, w - .14f, .12f});
    auto door = r.in(facing({x - .03f, 0, .5f * high + .01f}, X));
    for (float s : ends) {
        door.box({s * .57f, 0, 0}, {1.1f, high - .3f, .045f}, .01f);
        for (float q : {-.93f, -.31f, .31f, .93f}) door.box({s * .57f, q * .38f * high, .03f}, {1.f, .3f, .02f}, .009f);
        for (float q : {.2f, .86f}) {
            float u = s * q;
            door.of(steel).tube({u, -.5f * high + .12f, .068f}, {u, .5f * high - .14f, .068f}, .017f, 8);
            for (float z : {-.4f, -.14f, .14f, .4f}) door.of(steel).box({u, z * high, .06f}, {.1f, .05f, .05f}, .004f);
            door.of(steel).box({u + s * .16f, -.13f * high, .08f}, {.4f, .035f, .016f}, .003f);
        }
        for (float z : {-.38f, -.13f, .13f, .38f}) door.box({s * 1.12f, z * high, .025f}, {.09f, .13f, .06f}, .006f);
    }
    door.of(dark).box({0, 0, .02f}, {.022f, high - .3f, .012f});
    door.of(v.ink).in(Vec3{.52f, .36f * high, .028f}).print(v.code, .1f);
}

std::vector<Livery> liveries(AssetGeometry &a) {
    auto ink = plain(a, "container_ink", {.56f, .55f, .5f}, .58f, .6f);
    auto dark = plain(a, "container_ink_dark", {.03f, .03f, .032f}, .05f, .6f);
    return {{paint(a, "box_oxblood", {.15f, .024f, .017f}, .25f, .56f, .05f), ink, "HARLOW", "HRLU 412093 5"},
            {paint(a, "box_navy", {.014f, .034f, .088f}, .08f, .54f, .05f), ink, "TIDEWAY", "TDWU 730518 2"},
            {paint(a, "box_ochre", {.36f, .125f, .016f}, .42f, .56f, .05f), ink, "HALDEN", "HLDU 266140 8"},
            {paint(a, "box_forest", {.018f, .078f, .043f}, .16f, .56f, .05f), ink, "NORDFELL", "NDFU 905827 1"},
            {paint(a, "box_grey", {.33f, .335f, .33f}, .36f, .58f, .05f), dark, "VESPER", "VSPU 158306 4"},
            {paint(a, "box_teal", {.022f, .13f, .16f}, .18f, .55f, .05f), ink, "PELAGIC", "PLGU 640271 9"}};
}

// Telescopic spreader hanging from its headblock, resting on z = 0 with twistlocks engaged.
void spreader(Rig r, MaterialId frame, MaterialId steel, MaterialId rubber, float len = 12.192f, bool roped = true) {
    r = r.of(frame);
    float x = .5f * len - .089f;
    r.box({0, 0, .42f}, {5.4f, 1.5f, .5f}, .03f);
    r.shade(-.35f).box({0, 0, .46f}, {4.6f, 1.62f, .28f}, .02f);
    for (float s : ends) {
        for (float t : ends) {
            r.prism(rect(.26f, .32f, .02f), {s * 1.1f, t * .48f, .36f}, {s * (x - .1f), t * .48f, .36f});
            r.of(steel).tube({s * 2.7f, t * .2f, .5f}, {s * (x - .3f), t * .2f, .5f}, .045f, 8);
            r.box({s * x, t * 1.12f, .17f}, {.3f, .26f, .3f}, .02f);
            r.of(steel).tube({s * x, t * 1.137f, -.09f}, {s * x, t * 1.137f, .5f}, .032f, 10);
            // Corner flippers folded down around the casting.
            auto g = r.in(Vec3{s * (x + .16f), t * 1.28f, .14f});
            g.prism(rect(.05f, .3f), {}, {s * .03f, t * .02f, -.42f}, X);
            g.of(steel).box({-s * .02f, -t * .05f, .06f}, {.2f, .16f, .14f}, .02f);
        }
        r.prism(rect(.36f, .34f, .03f), {s * x, -1.05f, .33f}, {s * x, 1.05f, .33f});
        r.of(rubber).box({s * (x + .2f), 0, .33f}, {.06f, 1.4f, .16f}, .02f);
        r.of(steel).box({s * 1.9f, 0, .78f}, {.8f, .6f, .28f}, .02f);
    }
    if (!roped) return;
    // Headblock with rope sheaves and the cable basket.
    r.box({0, 0, 1.12f}, {3.9f, .8f, .42f}, .03f);
    for (float s : ends) {
        r.box({s * 1.5f, 0, .84f}, {.24f, .5f, .4f}, .02f);
        for (float t : ends) {
            r.of(steel).tube({s * 1.55f - .06f, t * .52f, 1.5f}, {s * 1.55f + .06f, t * .52f, 1.5f}, .36f, 20);
            r.prism(rect(.05f, .3f), {s * 1.55f - .1f, t * .52f, 1.2f}, {s * 1.55f - .1f, t * .52f, 1.72f}, X);
            r.prism(rect(.05f, .3f), {s * 1.55f + .1f, t * .52f, 1.2f}, {s * 1.55f + .1f, t * .52f, 1.72f}, X);
        }
        r.prism(rect(.16f, .1f), {s * 1.55f, -.6f, 1.36f}, {s * 1.55f, .6f, 1.36f});
    }
    r.of(steel).cone({0, 0, 1.33f}, {0, 0, 1.8f}, .4f, .52f, 18);
}

// Earthmover tyre rolling along X with its axle on Y, centre at (0, 0, r - squash).
// The contact patch is pressed flat on z = 0 and the sidewall bulges above it.
void tyre(Rig p, MaterialId rubber, MaterialId rim, float r, float w, float squash = .045f, int lugs = 26) {
    Mesh m;
    float h = .5f * w, c = r - squash;
    Rig q{&m, p.part, rubber, Mat4::translation({0, 0, c}) * Mat4::rotation_x(-kHalfPi)};
    q.turn({{.52f * r, -.8f * h}, {.62f * r, -.93f * h}, {.8f * r, -h}, {.93f * r, -.95f * h}, {.965f * r, -.8f * h},
            {.975f * r, 0}, {.965f * r, .8f * h}, {.93f * r, .95f * h}, {.8f * r, h}, {.62f * r, .93f * h}, {.52f * r, .8f * h}}, 56, true);
    for (int i = 0; i < lugs; i++)
        for (float s : ends) {
            float a = kTwoPi * (i + (s > 0 ? .5f : 0)) / lugs;
            Vec3 o{std::cos(a), std::sin(a), 0}, t = cross(Z, o);
            Vec3 e = normalize(Z * s + t * .38f);
            q.in(Mat4::from_basis(cross(e, o), e, o, o * (.975f * r) + Z * (s * .47f * h)))
                .box({}, {kTwoPi * r / lugs * .52f, .98f * h, .055f * r}, .008f);
        }
    for (auto &v : m.positions) {
        float low = saturate((.35f * r - v.z) / (.35f * r));
        v.y *= 1 + .09f * low * low;
        v.z = std::max(v.z, -.004f);
    }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    p.add(m);
    auto d = p.of(rim).in(Mat4::translation({0, 0, c}));
    for (float s : ends) {
        auto f = d.in(Mat4::rotation_x(-s * kHalfPi));
        f.turn({{.5f * r, .84f * h}, {.545f * r, .86f * h}, {.55f * r, .8f * h}}, 40);
        f.turn({{.51f * r, .86f * h}, {.49f * r, .84f * h}, {.46f * r, .42f * h}, {.3f * r, .3f * h}, {.27f * r, .5f * h}, {.2f * r, .56f * h}, {0, .56f * h}}, 40);
        // Rising profiles face outward, so the dish is closed by a second pass seen from outside.
        f.turn({{0, .3f * h}, {.3f * r, .3f * h}}, 32);
        for (int i = 0; i < 12; i++) {
            float a = kTwoPi * i / 12;
            Vec3 o{.36f * r * std::cos(a), .36f * r * std::sin(a), .3f * h};
            f.tube(o, o + Z * .05f, .022f, 6);
        }
    }
}

// The stacker faces +X on a concrete bay at z = 0, load carried across the front.
constexpr float axleF = 3.25f, axleR = -2.85f, frontR = .93f, rearR = .8f, padX = 12.f, padY = 10.f;
constexpr Vec3 pivot{-3.95f, 0, 3.42f};

struct Stacker {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    float wear, pitch, extend;

    PartId floor = out.register_part("Concrete hardstand", "ground.pavement");
    PartId marks = out.register_part("Yard markings", "ground.marking");
    PartId body = out.register_part("Chassis and counterweight", "vehicle.chassis");
    PartId hood = out.register_part("Engine hood and cooling", "vehicle.engine");
    PartId wheels = out.register_part("Tyres and rims", "vehicle.wheel");
    PartId cab = out.register_part("Operator cab", "vehicle.cab");
    PartId boom = out.register_part("Telescopic boom", "vehicle.boom");
    PartId rams = out.register_part("Hydraulic cylinders and hoses", "vehicle.hydraulics");
    PartId lift = out.register_part("Top-lift spreader", "vehicle.spreader");
    PartId access = out.register_part("Steps, rails and mirrors", "vehicle.access");
    PartId cargo = out.register_part("ISO container", "cargo.container");

    MaterialId hull{}, trim{}, white{}, grate{}, chrome{}, steel{}, black{}, hose{}, dark{}, rust{}, glass{}, lens{}, amber{}, tail{}, slab{}, seam{}, line{}, scrub{}, oil{};
    std::vector<Livery> boxes{};

    // Boom axis from the rear pivot, with its upward normal.
    Vec3 dir{std::cos(pitch), 0, std::sin(pitch)}, up{-std::sin(pitch), 0, std::cos(pitch)};
    Vec3 along(float s, float h = 0, float y = 0) const { return pivot + dir * s + up * h + Y * y; }

    void materials(const std::string &color) {
        bool yellow = color == "yellow";
        hull = yellow ? paint(out, "stacker_yellow", {.6f, .3f, .014f}, .54f, .36f, .25f) : paint(out, "stacker_red", {.36f, .026f, .016f}, .42f, .36f, .25f);
        trim = yellow ? paint(out, "chassis_charcoal", {.045f, .046f, .048f}, .07f) : paint(out, "spreader_yellow", {.6f, .3f, .014f}, .54f);
        white = paint(out, "cab_white", {.55f, .555f, .54f}, .6f, .36f, .25f);
        grate = metal(out, "galvanised_tread", {.2f, .212f, .22f}, .19f, .56f, .6f);
        chrome = metal(out, "chromed_piston_rod", {.55f, .555f, .56f}, .56f, .12f, 1);
        steel = metal(out, "machined_steel", {.3f, .295f, .285f}, .31f, .36f, .9f);
        black = plain(out, "tyre_rubber", {.021f, .0205f, .02f}, .034f, .84f);
        hose = plain(out, "hydraulic_hose", {.017f, .017f, .018f}, .028f, .5f);
        lens = metal(out, "lamp_lens", {.64f, .65f, .64f}, .6f, .16f, .3f);
        amber = plain(out, "beacon_amber", {.7f, .24f, .01f}, .7f, .25f);
        tail = plain(out, "tail_lamp_red", {.42f, .02f, .012f}, .45f, .25f);
        slab = pavement(out, "hardstand_concrete", {.215f, .2f, .172f}, .25f);
        seam = plain(out, "joint_sealant", {.028f, .027f, .026f}, .04f, .8f);
        line = plain(out, "road_paint", {.52f, .51f, .47f}, .55f, .7f);
        scrub = plain(out, "tyre_scrub", {.115f, .107f, .093f}, .14f, .8f, D::AsphaltPaving);
        oil = plain(out, "oil_stain", {.05f, .044f, .036f}, .07f, .45f, D::AsphaltPaving);
        dark = mat_id(B::DarkInterior), rust = mat_id(B::RustedSteel), glass = mat_id(B::ArchitecturalGlass);
        boxes = liveries(out);
    }

    Rig make(const char *name, PartId part, MaterialId mat, Mat4 f = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_material = mat;
        m.default_part = part;
        return {&m, part, mat, f};
    }
    uint32_t proto(const char *name, PartId part, MaterialId mat, auto build) {
        Prototype p;
        p.name = name;
        p.meshes.emplace_back().name = name;
        build(Rig{&p.meshes[0], part, mat});
        return out.add_prototype(std::move(p));
    }
    void place(uint32_t id, const std::vector<Mat4> &xf) {
        InstanceGroup g;
        g.prototype_index = id;
        for (auto &m : xf) g.add(m, {.instance_id = uint32_t(g.count() + 1)});
        out.instances.push_back(std::move(g));
    }

    void yard() {
        auto r = make("Cast bays", floor, slab);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 4; j++) {
                Rng g(seed.child("bay", i * 4 + j));
                float tone = g.range(-.4f, .35f), lip = g.range(0, .006f);
                r.shade(tone).box({(i - 2) * 4.8f, (j - 1.5f) * 5.f, -.17f - .5f * lip}, {4.782f, 4.982f, .34f}, .008f);
            }
        r.of(seam).box({0, 0, -.2f}, {2 * padX, 2 * padY, .37f});
        auto m = make("Yard paint", marks, line);
        for (float x : {-7.4f, 10.9f}) m.in(Vec3{x, 0, .004f}).flat(rect(.15f, 2 * padY - .2f));
        for (float y = -9.4f; y < 9.5f; y += 1.5f) m.in(Vec3{10.2f, y, .004f}).flat({{-.55f, -.45f}, {-.55f, -.7f}, {.55f, .2f}, {.55f, .45f}});
        // Approach tracks curve in behind the wheels; drive tyres scrub the turn.
        for (float s : {-1.65f, 1.65f})
            for (float k : {-.31f, .31f})
                for (int i = 0; i < 22; i++) {
                    float x = -11.6f + .68f * i, bend = .0085f * (x - 3) * (x - 3);
                    float slope = std::atan(.017f * (x - 3)), y = s + k + bend;
                    if (std::abs(y) > padY - .3f || x > 3.2f) continue;
                    m.of(scrub).in(at(x, y, .0035f) * Mat4::rotation_z(slope)).flat(rect(.7f / std::cos(slope), .36f));
                }
        Rng g(seed.child("oil"));
        for (int i = 0; i < int(9 + 12 * wear); i++) {
            float x = g.range(-5.5f, 3), y = g.range(-1.6f, 1.6f), size = g.range(.05f, .3f);
            m.of(oil).in(Vec3{x, y, .0045f}).scab(g, size, 0);
        }
    }

    void chassis() {
        auto r = make("Frame and counterweight", body, hull);
        // Twin box frames joined by the drive-axle beam and a cast tail.
        for (float s : ends) {
            float y = s * .92f;
            r.in(facing({0, y, 0}, Y * s)).in(s < 0 ? Mat4{} : Mat4::scale({-1, 1, 1})).plate({{-5.f, 1.15f}, {-2.f, 1.02f}, {4.1f, .95f}, {4.25f, 1.3f}, {3.9f, 1.72f}, {.6f, 1.95f}, {-4.3f, 2.05f}, {-5.f, 1.75f}}, .34f);
            // Pivot towers.
            r.in(facing({0, y, 0}, Y * s)).in(s < 0 ? Mat4{} : Mat4::scale({-1, 1, 1})).plate({{-5.f, 1.7f}, {-2.7f, 1.9f}, {-3.55f, 3.62f}, {-3.85f, 3.8f}, {-4.2f, 3.72f}, {-4.55f, 3.1f}}, .16f);
            r.of(steel).tube({pivot.x, s * .6f, pivot.z}, {pivot.x, s * 1.14f, pivot.z}, .15f, 24);
            r.of(trim).tube({pivot.x, s * 1.0f, pivot.z}, {pivot.x, s * 1.06f, pivot.z}, .24f, 24);
        }
        r.box({-4.75f, 0, 1.42f}, {.95f, 3.1f, 1.3f}, .16f);
        r.box({-4.6f, 0, 2.2f}, {.75f, 1.6f, .5f}, .1f);
        r.of(dark).box({-5.2f, 0, .92f}, {.2f, 1.f, .2f}, .02f);
        r.of(steel).tube({-5.25f, 0, .8f}, {-5.25f, 0, 1.05f}, .04f, 10);
        r.of(trim).box({axleF, 0, frontR - .04f}, {.62f, 3.5f, .56f}, .06f);
        r.of(trim).tube({axleF, -.45f, frontR - .04f}, {axleF, .45f, frontR - .04f}, .44f, 28);
        r.of(trim).box({axleR, 0, rearR - .02f}, {.42f, 2.7f, .4f}, .05f);
        r.of(steel).tube({axleR + .25f, -.7f, rearR}, {axleR + .25f, .7f, rearR}, .1f, 14);
        r.box({2.4f, 0, 1.4f}, {1.1f, 1.6f, .5f}, .05f);
        r.box({-.4f, 0, 1.15f}, {4.6f, 1.55f, .2f}, .03f);
        // Hazard chevrons across the tail.
        for (float s : ends)
            for (int k = 0; k < 5; k++) {
                auto f = r.in(facing({-5.229f, s * (.2f + .27f * k), 1.42f}, -X));
                f.of(k % 2 ? trim : dark).flat(s > 0 ? Poly{{-.24f, -.35f}, {.02f, -.35f}, {.15f, .35f}, {-.11f, .35f}} : Poly{{-.02f, -.35f}, {.24f, -.35f}, {.11f, .35f}, {-.15f, .35f}});
            }
        for (float s : ends) {
            r.of(tail).box({-5.23f, s * 1.36f, 1.85f}, {.05f, .22f, .12f}, .02f);
            r.of(amber).box({-5.23f, s * 1.36f, 1.7f}, {.05f, .22f, .1f}, .02f);
        }
        // Fuel and hydraulic tanks between the axles, with service doors.
        for (float s : ends) {
            r.of(trim).box({-.15f, s * 1.5f, 1.22f}, {2.9f, .82f, .92f}, .1f);
            for (float x : {-1.35f, -.15f, 1.05f}) r.of(dark).box({x, s * 1.915f, 1.22f}, {.035f, .02f, .84f});
            r.of(steel).tube({.8f, s * 1.5f, 1.66f}, {.8f, s * 1.5f, 1.76f}, .08f, 16);
            r.of(steel).box({-.75f, s * 1.92f, 1.3f}, {.16f, .02f, .05f}, .005f);
        }
        // Drive tyre guards hug the wheel in facets.
        for (float s : ends)
            for (int i = 0; i < 7; i++) {
                float a = .35f + .36f * i, b = a + .36f, R = 1.09f;
                Vec3 c{axleF, s * 1.62f, frontR - .04f};
                Vec3 p = c + Vec3{R * std::cos(a), 0, R * std::sin(a)}, q = c + Vec3{R * std::cos(b), 0, R * std::sin(b)};
                if (i < 1) continue;
                r.prism(rect(1.42f, .03f), p, q, normalize(p + q - c * 2));
                r.prism(rect(.03f, .1f), p + Y * (s * .7f) - normalize(p - c) * .05f, q + Y * (s * .7f) - normalize(q - c) * .05f, normalize(p + q - c * 2));
            }
        for (float s : ends) r.box({axleR, s * 1.42f, 1.78f}, {1.9f, .78f, .05f}, .01f);
    }

    void running() {
        std::vector<Mat4> drive, steer;
        for (float s : ends) {
            float turn = s > 0 ? kPi : 0;
            for (float y : {1.29f, 1.94f}) drive.push_back(at(axleF, s * y, 0) * Mat4::rotation_z(turn));
            steer.push_back(at(axleR, s * 1.5f, 0) * Mat4::rotation_z(turn - .16f));
        }
        place(proto("18.00-33 drive tyre", wheels, black, [&](Rig p) { tyre(p, black, white, frontR, .52f, .05f, 26); }), drive);
        place(proto("Steer tyre", wheels, black, [&](Rig p) { tyre(p, black, white, rearR, .5f, .05f, 24); }), steer);
        auto r = make("Hub reductions", wheels, trim);
        for (float s : ends) {
            r.tube({axleF, s * 1.9f, frontR - .05f}, {axleF, s * 2.16f, frontR - .05f}, .27f, 26);
            r.of(steel).tube({axleF, s * 2.14f, frontR - .05f}, {axleF, s * 2.2f, frontR - .05f}, .13f, 20);
        }
    }

    void engine() {
        auto r = make("Engine hood", hood, hull);
        r.box({-2.95f, 0, 2.32f}, {2.3f, 1.42f, .72f}, .09f);
        for (float s : ends)
            for (int k = 0; k < 2; k++) {
                auto g = r.in(facing({-3.5f + 1.05f * k, s * .713f, 2.32f}, Y * s));
                g.of(dark).box({}, {.86f, .48f, .012f});
                for (int i = 0; i < 9; i++) g.of(grate).in(at(0, -.21f + .053f * i, .012f) * Mat4::rotation_x(.6f)).box({}, {.86f, .036f, .008f});
            }
        // Cooler pack on the right deck and air cleaner on the left.
        r.of(trim).box({-2.2f, -1.42f, 2.32f}, {1.35f, .72f, 1.0f}, .06f);
        auto c = r.in(facing({-2.2f, -1.785f, 2.32f}, -Y));
        c.of(dark).box({}, {1.16f, .84f, .02f});
        for (int i = 0; i < 24; i++) c.of(grate).box({-.55f + .048f * i, 0, .014f}, {.008f, .84f, .01f});
        r.of(hose).tube({-3.f, 1.38f, 2.25f}, {-1.95f, 1.38f, 2.25f}, .26f, 26);
        r.of(steel).tube({-2.72f, 1.38f, 2.25f}, {-2.69f, 1.38f, 2.25f}, .268f, 26);
        r.of(steel).tube({-2.2f, 1.38f, 2.25f}, {-2.17f, 1.38f, 2.25f}, .268f, 26);
        r.of(hose).cone({-2.f, 1.38f, 2.46f}, {-2.f, 1.38f, 2.84f}, .1f, .1f, 16), r.of(hose).cone({-2.f, 1.38f, 2.84f}, {-2.f, 1.38f, 3.f}, .17f, .12f, 18);
        r.of(rust).pipe(fillet({{-3.3f, -1.2f, 1.9f}, {-3.3f, -1.2f, 3.1f}, {-3.55f, -1.2f, 3.32f}}, .15f), .075f, 14);
        r.of(grate).tube({-3.3f, -1.2f, 2.f}, {-3.3f, -1.2f, 2.9f}, .15f, 20);
    }

    void cockpit() {
        auto r = make("Operator cab", cab, white, at(-.62f, 0, 1.98f));
        constexpr float x0 = -.92f, x1 = .98f, y = .86f, h = 2.0f;
        r.box({0, 0, .06f}, {1.95f, 1.74f, .14f}, .03f);
        r.box({-.02f, 0, h + .05f}, {2.12f, 1.86f, .13f}, .05f);
        r.of(grate).box({-.2f, 0, h + .2f}, {.95f, 1.0f, .2f}, .06f);
        r.box({x0 + .03f, 0, .42f}, {.06f, 1.7f, .62f}, .02f);
        r.of(glass).box({x0 + .02f, 0, 1.34f}, {.012f, 1.6f, 1.2f});
        for (float s : ends) {
            r.beam({x0 + .05f, s * y, .1f}, {x0 + .05f, s * y, h}, .1f, .1f);
            r.beam({x1, s * y, .1f}, {x1 - .2f, s * y, h}, .07f, .07f);
            r.beam({0, s * y, .1f}, {-.03f, s * y, h}, .06f, .06f);
            r.beam({x0, s * y, .62f}, {0, s * y, .62f}, .05f, .06f);
            r.box({x0 * .5f, s * y, .35f}, {-x0, .04f, .52f}, .01f);
            r.of(glass).box({x0 * .5f - .02f, s * y, 1.3f}, {-x0 - .1f, .012f, 1.32f});
            r.of(glass).in(facing({0, s * y, 0}, Y * s)).in(s < 0 ? Mat4{} : Mat4::scale({-1, 1, 1})).plate({{.05f, .14f}, {x1 - .04f, .14f}, {x1 - .22f, h - .04f}, {.02f, h - .04f}}, .012f);
            r.of(steel).tube({-.1f, s * (y + .04f), .8f}, {-.1f, s * (y + .04f), 1.25f}, .014f, 6);
        }
        r.beam({x1, -y, .14f}, {x1, y, .14f}, .08f, .08f);
        r.of(glass).prism(rect(1.66f, .012f), {x1 - .01f, 0, .16f}, {x1 - .2f, 0, h - .02f}, X);
        for (float s : ends) r.of(dark).beam({x1 + .02f, s * .38f, .25f}, {x1 - .08f, s * .1f, 1.15f}, .02f, .025f);
        // Seat, armrest consoles and wheel read through the glass.
        auto in = r.of(dark);
        in.box({-.28f, 0, .55f}, {.52f, .52f, .16f}, .04f), in.box({-.56f, 0, 1.02f}, {.14f, .5f, .84f}, .05f), in.box({-.28f, 0, .3f}, {.3f, .3f, .4f}, .02f);
        for (float s : ends) in.box({-.12f, s * .4f, .76f}, {.5f, .14f, .16f}, .03f);
        in.box({.62f, 0, .45f}, {.24f, .9f, .6f}, .05f);
        in.tube({.55f, 0, .72f}, {.38f, 0, 1.f}, .03f, 8);
        in.in(at(.36f, 0, 1.02f) * Mat4::rotation_y(-.55f)).turn({{.17f, -.012f}, {.2f, -.012f}, {.2f, .012f}, {.17f, .012f}}, 24);
        r.of(amber).cone({-.75f, .62f, h + .11f}, {-.75f, .62f, h + .28f}, .075f, .055f, 16);
        for (float s : ends) {
            r.of(dark).box({x1 - .2f, s * .72f, h + .16f}, {.12f, .24f, .15f}, .02f);
            r.of(lens).box({x1 - .135f, s * .72f, h + .16f}, {.015f, .2f, .11f}, .004f);
        }
    }

    void ladders() {
        auto r = make("Access", access, trim);
        for (float s : ends) {
            // Folded steps between the tanks and the rear wheel, landing beside the cab.
            r.of(grate).box({-.5f, s * 1.32f, 1.76f}, {2.4f, .78f, .04f});
            for (int i = 0; i < 3; i++) r.of(grate).box({1.55f, s * (2.f - .09f * i), .5f + .42f * i}, {.52f, .24f, .035f}, .005f);
            for (float x : {1.28f, 1.82f}) r.prism(rect(.05f, .1f), {x, s * 2.02f, .42f}, {x, s * 1.76f, 1.78f}, X);
            r.rail({{-1.68f, s * 1.68f, 1.78f}, {.68f, s * 1.68f, 1.78f}}, 1.f, 1.2f, .02f);
            r.pipe(fillet({{1.3f, s * 1.72f, 1.78f}, {1.3f, s * 1.72f, 2.72f}, {.95f, s * 1.5f, 2.72f}, {.95f, s * 1.5f, 1.78f}}, .14f), .019f, 8);
            r.of(hose).pipe(fillet({{.42f, s * .92f, 3.5f}, {1.0f, s * 1.5f, 3.62f}, {1.f, s * 1.5f, 3.3f}}, .1f), .016f, 6);
            r.of(hose).box({1.02f, s * 1.5f, 3.12f}, {.07f, .26f, .44f}, .03f);
            r.of(steel).box({.982f, s * 1.5f, 3.12f}, {.006f, .22f, .39f});
            // Headlamps on the guards.
            r.of(hose).box({axleF + .72f, s * 1.62f, 1.84f}, {.16f, .4f, .22f}, .03f);
            for (float t : ends) r.of(lens).tube({axleF + .8f, s * 1.62f + t * .09f, 1.84f}, {axleF + .81f, s * 1.62f + t * .09f, 1.84f}, .075f, 16);
        }
    }

    void arm() {
        auto r = make("Boom", boom, hull);
        constexpr float w = 1.02f, h = 1.12f, root = 7.35f;
        float head = root + extend;
        // Outer section with stiffened mouth, wear pads and lift lugs.
        r.prism(rect(w, h, .06f), along(.35f, .02f), along(root, .02f), Z, .9f);
        r.prism(rect(w * .82f, h * .72f, .05f), along(-.3f), along(.4f, .02f));
        r.of(steel).tube(pivot - Y * .62f, pivot + Y * .62f, .2f, 28);
        for (float s : {.62f, 2.4f, 4.2f, 5.9f}) r.shade(-.15f).prism(rect(w + .05f, h + .05f, .06f), along(s - .04f, .02f), along(s + .04f, .02f));
        r.prism(rect(w + .16f, h + .16f, .06f), along(root - .32f, .02f), along(root, .02f));
        r.of(steel).prism(rect(w + .05f, h + .05f, .04f), along(root - .02f, .02f), along(root + .03f, .02f));
        // Inner section and its polished wear strips.
        r.of(trim).prism(rect(.84f, .92f, .05f), along(root - 1, .02f), along(head, .02f), Z, .9f);
        for (float s : ends) r.of(steel).prism(rect(.012f, .1f), along(root, -.34f, s * .424f), along(head - .3f, -.34f, s * .424f));
        for (float s : ends) {
            r.in(facing(along(6.15f, -.5f, s * .42f), Y * s)).in(Mat4::rotation_z(s < 0 ? pitch : -pitch)).plate({{-.55f, .1f}, {-.25f, -.42f}, {.25f, -.42f}, {.55f, .1f}}, .1f);
            auto t = r.of(white).in(facing(along(4.95f, .05f, s * .518f), Y * s)).in(Mat4::rotation_z(s < 0 ? pitch : -pitch));
            t.print("RS 45", .5f);
        }
        // Gooseneck head reaching down to the rotator.
        Vec3 nose = along(head, .02f), hang{nose.x + .55f, 0, nose.z - .62f};
        for (float s : ends) {
            Vec3 o = Y * (s * .36f);
            r.of(trim).prism(rect(.12f, .8f, .02f), nose - dir * .5f + o, hang + Vec3{-.1f, 0, .3f} + o, Z, 1, {1, .7f});
            r.of(trim).tube(hang + o - Y * .06f + Z * .1f, hang + o + Y * .06f + Z * .1f, .3f, 24);
        }
        r.of(trim).prism(rect(.86f, .94f, .05f), nose - dir * .12f, nose + dir * .02f);
        r.of(steel).tube(hang + Vec3{0, -.5f, .1f}, hang + Vec3{0, .5f, .1f}, .1f, 20);

        auto q = make("Hydraulics", rams, trim);
        // Main lift rams from the front frame to lugs beneath the boom.
        for (float s : ends) {
            Vec3 a{1.72f, s * .92f, 1.62f}, b = along(6.15f, -.78f, s * .62f), d = normalize(b - a);
            float l = length(b - a);
            q.of(hull).tube(a - d * .1f, a + d * (.58f * l), .175f, 28);
            q.tube(a + d * (.56f * l), a + d * (.6f * l), .2f, 28);
            q.of(chrome).tube(a + d * (.58f * l), b, .108f, 24);
            for (Vec3 e : {a, b}) q.of(steel).tube(e - Y * .2f, e + Y * .2f, .15f, 22);
            q.of(hose).pipe(fillet({a + d * .2f + Y * (s * .2f), a + d * (.35f * l) + Y * (s * .23f), a + d * (.56f * l) + Y * (s * .2f)}, .4f), .022f, 8);
            for (float k : {.18f, .36f}) q.of(steel).tube(a + d * (k * l), a + d * (k * l + .05f), .186f, 26);
            // Tilt dampers between the head and the spreader yoke.
            q.of(hose).tube(nose - dir * .9f + Vec3{0, s * .5f, -.42f}, hang + Vec3{-.35f, s * .5f, -.12f}, .06f, 14);
            q.of(chrome).tube(hang + Vec3{-.35f, s * .5f, -.12f}, hang + Vec3{-.05f, s * .5f, -.35f}, .034f, 12);
        }
        // Service hoses follow the boom crown and loop at the telescope mouth.
        for (int i = 0; i < 4; i++) {
            float y = -.2f + .075f * i;
            q.of(hose).pipe({along(.3f, .64f, y), along(root - .3f, .64f, y)}, .024f, 8);
            Path loop;
            for (int k = 0; k <= 14; k++) {
                float t = k / 14.f;
                loop.push_back(along(root - .3f + t * (head - root - .1f), .62f - .08f * t + .34f * std::sin(kPi * t), y));
            }
            q.of(hose).pipe(loop, .024f, 8);
            q.of(hose).pipe(fillet({along(head - .4f, .54f, y), along(head + .3f, .5f, y), hang + Vec3{.42f, y, .1f}, hang + Vec3{.2f, y * 2, -.75f}}, .4f), .022f, 8);
        }
        for (float s = .9f; s < root - .4f; s += 1.05f) q.of(steel).prism(rect(.4f, .05f), along(s, .67f, -.09f), along(s + .06f, .67f, -.09f));

        // Rotator, side-shift carriage and telescopic top spreader.
        float top = hang.z - 1.02f;
        auto g = make("Spreader", lift, trim, at(hang.x, 0, top) * Mat4::rotation_z(kHalfPi + .012f));
        spreader(g, trim, steel, black, 12.192f, false);
        g.of(hull).box({0, 0, .74f}, {1.7f, 1.3f, .2f}, .04f);
        g.of(steel).tube({0, 0, .8f}, {0, 0, .92f}, .52f, 36);
        g.tube({0, 0, .9f}, {0, 0, 1.02f}, .44f, 32);
        for (float s : ends) {
            g.in(facing({s * .22f, 0, 1.08f}, X * s)).plate({{-.36f, -.18f}, {.36f, -.18f}, {.16f, .22f}, {-.16f, .22f}}, .08f);
            g.of(hose).tube({s * .62f, .5f, .92f}, {s * .62f, .85f, .92f}, .1f, 16);
            g.of(chrome).tube({s * .9f, .74f, .66f}, {s * 2.4f, .74f, .66f}, .04f, 10);
            g.of(amber).box({s * 1.6f, -.55f, .74f}, {.1f, .1f, .12f}, .02f);
        }
        box40(make("Carried container", cargo, white, at(hang.x, 0, top - 2.896f) * Mat4::rotation_z(kHalfPi + .012f)), boxes[5], steel, dark);
    }

    void corrosion() {
        auto r = make("Coating breakdown", boom, rust);
        for (int i = 0; i < int(70 * wear); i++) {
            Rng g(seed.child("scab", i));
            float s = g.chance(.5f) ? 1.f : -1.f, u = g.range(.5f, 7), v = g.range(-.42f, .4f), size = g.range(.006f, .028f), run = g.range(0, .1f);
            r.in(facing(along(u, v, s * .5145f), Y * s)).scab(g, size, run);
        }
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "container_reach_stacker";
    out.category = "vehicle.maritime";
    out.meshes.reserve(64); // Rigs keep pointers into this list while they build.
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    Stacker c{out, seed, env, wear, deg_to_rad(clampf(params.get_float("boom_angle", 23), 17, 50)), clampf(params.get_float("extension", 3.1f), 2.6f, 6)};
    c.materials(params.get_string("color", "red"));
    c.yard();
    c.chassis();
    c.running();
    c.engine();
    c.cockpit();
    c.ladders();
    c.arm();
    c.corrosion();
    weather(out, seed.child("weather"), wear);

    CutoutVolume pad;
    pad.half_extents = {padX + 5, padY + 5, 2};
    pad.target_z = -.012f;
    pad.blend_width = 8;
    pad.surface_material = mat_id(B::AsphaltWeathered);
    out.cutouts = {pad};
    auto &h = out.terrain_hint;
    h.patch_radius = 500;
    h.slope_deg = 0;
    h.relief_amplitude = .03f;
    h.ground_material = h.accent_material = mat_id(B::AsphaltWeathered);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 14;
    h.preferred_target_z = 3.2f;
    out.estimated_mass_kg = 7.15e4;
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}

} // namespace

SIERRA_DEFINE_ASSET("container_reach_stacker", "vehicle.maritime",
                    "Heavy container reach stacker carrying a 40 ft ISO box on its telescopic boom", generate)
