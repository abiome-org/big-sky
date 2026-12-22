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

// Parabolic hang between two anchors, denser than a B-spline needs.
Path sag(Vec3 a, Vec3 b, float drop, int n = 10) {
    Path p;
    for (int i = 0; i <= n; i++) {
        float t = float(i) / n;
        p.push_back(lerp(a, b, t) - Z * (4 * drop * t * (1 - t)));
    }
    return p;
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
    // Welded I section with its web along up.
    void iron(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        Vec3 d = normalize(b - a), u = normalize(up - d * dot(up, d));
        float t = std::max(.012f, .06f * h);
        prism(rect(.6f * t, h - 2 * t), a, b, up);
        for (float s : ends) prism(rect(w, t), a + u * (s * .5f * (h - t)), b + u * (s * .5f * (h - t)), up);
    }
    // Plate box girder: overhanging flange edges and transverse diaphragm welds.
    void girder(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z, float bay = 2.9f) const {
        Vec3 d = normalize(b - a), u = normalize(up - d * dot(up, d));
        prism(rect(w, h - .06f), a, b, up);
        for (float s : ends) prism(rect(w + .12f, .035f), a + u * (s * .5f * h), b + u * (s * .5f * h), up);
        float l = length(b - a);
        int n = std::max(1, int(l / bay));
        for (int i = 1; i < n; i++) {
            Vec3 c = lerp(a, b, float(i) / n);
            shade(tint - .3f).prism(rect(w + .022f, h - .07f), c - d * .022f, c + d * .022f, up);
        }
    }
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
    // Grated walkway on edge channels. The mask adds rails to the left (1) or right (2) of travel.
    void walk(Vec3 a, Vec3 b, float w, MaterialId grate, int mask = 3) const {
        Vec3 d = normalize(b - a), l = normalize(cross(Z, d));
        of(grate).prism(rect(w, .035f), a - Z * .02f, b - Z * .02f);
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.05f, .14f), a + o - Z * .06f, b + o - Z * .06f);
            if (mask & (s > 0 ? 1 : 2)) rail({a + o, b + o});
        }
    }
    void stair(Vec3 a, Vec3 b, float w, MaterialId grate, bool rails = true) const {
        Vec3 h = b - a;
        h.z = 0;
        Vec3 d = normalize(h), l = cross(Z, d);
        int n = std::max(2, int(std::round((b.z - a.z) / .2f)));
        for (int i = 1; i < n; i++) of(grate).in(Mat4::from_basis(d, l, Z, lerp(a, b, float(i) / n))).box({}, {.27f, w, .035f});
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.045f, .22f), a + o, b + o);
            if (rails) rail({a + o, b + o}, 1.05f, 1.5f);
        }
    }
    // Switchback stair with end landings. d is the run, o points to the outer lane.
    void flights(Vec3 p, Vec3 d, Vec3 o, float w, float run, float rise, int n, MaterialId grate) const {
        for (int i = 0; i < n; i++) {
            bool back = i % 2;
            Vec3 lane = p + o * (back ? w + .08f : 0) + Z * (i * rise);
            Vec3 s = lane + d * (back ? run : 0), e = lane + d * (back ? 0 : run) + Z * rise;
            stair(s, e, w, grate);
            float dir = back ? -1 : 1;
            Vec3 c = p + o * (.5f * w + .04f) + d * ((back ? 0 : run) + dir * .5f) + Z * ((i + 1) * rise);
            float x = w + .54f;
            of(grate).in(Mat4::from_basis(d, o, cross(d, o), c)).box({}, {1.f, 2 * x, .04f});
            Vec3 u = d * (dir * .5f), v = o * x;
            rail({c - u - v, c + u - v, c + u + v, c - u + v});
        }
    }
    // Rung ladder rising from p. n points away from the wall; hoops start at 2.3 m.
    void ladder(Vec3 p, Vec3 n, float h, bool cage = true) const {
        Vec3 l = cross(Z, n);
        for (float s : ends) prism(rect(.06f, .014f), p + l * (s * .22f), p + l * (s * .22f) + Z * (h + 1), n);
        for (float z = .25f; z < h; z += .3f) tube(p - l * .22f + Z * z, p + l * .22f + Z * z, .011f, 5);
        if (!cage || h < 3.2f) return;
        auto hoop = [&](float a) { return p + l * (.36f * std::cos(a)) + n * (.36f + .36f * std::sin(a)); };
        for (float z = 2.3f; z < h + 1; z += .9f) {
            Path q{p - l * .22f + Z * z};
            for (int i = 8; i >= 0; i--) q.push_back(hoop(-.45f + (kPi + .9f) * i / 8) + Z * z);
            q.push_back(p + l * .22f + Z * z);
            pipe(q, .012f, 4);
        }
        for (int i = 1; i < 6; i++) {
            Vec3 q = hoop(kPi * i / 6);
            tube(q + Z * 2.3f, q + Z * (h + 1), .009f, 4);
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

// Suspended crane cab hanging below z = 0, windscreen toward +Y, sloped floor glazing.
void cabin(Rig r, MaterialId shell, MaterialId dark, MaterialId glass, Vec3 half = {1.05f, 1.35f, 1.15f}) {
    r = r.of(shell);
    float x = half.x, y = half.y, h = 2 * half.z;
    r.box({0, -.05f, -.09f}, {2 * x + .2f, 2 * y + .3f, .18f}, .03f);
    r.box({0, -.35f * y, -h - .06f}, {2 * x, 1.3f * y, .14f}, .02f);
    r.box({0, -y + .04f, -.5f * h}, {2 * x, .09f, h}, .01f);
    r.of(dark).box({0, -y + .1f, -.5f * h}, {2 * x - .1f, .03f, h - .1f});
    for (float s : ends) {
        r.beam({s * x, -y, -.1f}, {s * x, -y, -h}, .1f, .1f);
        r.beam({s * x, y, -.1f}, {s * x, y, -.62f * h}, .08f, .08f);
        r.beam({s * x, y, -.62f * h}, {s * x, .3f * y, -h}, .08f, .08f);
        r.beam({s * x, -.15f * y, -.1f}, {s * x, -.15f * y, -h}, .07f, .07f);
        r.beam({s * x, -y, -.62f * h}, {s * x, y, -.62f * h}, .07f, .07f);
        r.box({s * x, -.57f * y, -.81f * h}, {.05f, .84f * y, .36f * h});
        r.of(glass).box({s * (x - .01f), 0, -.35f * h}, {.012f, 2 * y - .1f, .52f * h});
        r.of(glass).box({s * (x - .01f), .08f * y, -.8f * h}, {.012f, .42f * y, .34f * h});
    }
    r.beam({-x, y, -.62f * h}, {x, y, -.62f * h}, .08f, .08f);
    r.beam({-x, .3f * y, -h}, {x, .3f * y, -h}, .08f, .08f);
    r.of(glass).box({0, y - .01f, -.36f * h}, {2 * x - .1f, .012f, .52f * h});
    r.of(glass).prism(rect(2 * x - .1f, .012f), {0, y, -.62f * h}, {0, .3f * y, -h}, Vec3{0, 1, -1});
    auto seat = r.of(dark);
    seat.box({0, -.25f * y, -.8f * h}, {.5f, .5f, .14f}, .03f);
    seat.box({0, -.44f * y, -.55f * h}, {.48f, .12f, .7f}, .03f);
    seat.box({0, -.25f * y, -.9f * h}, {.2f, .2f, .3f});
    for (float s : ends) seat.box({s * .42f, .02f, -.7f * h}, {.2f, .6f, .16f}, .02f);
}

// Cone fender pair behind a rubbing panel, hung from the cope (z = 0), facing +Y.
void fender(Rig p, MaterialId rust, MaterialId chain) {
    p.box({0, .82f, -1.75f}, {2.1f, .1f, 3.5f}, .04f);
    for (float s : ends)
        for (float z : {-.75f, -2.6f}) {
            p.in(Mat4::translation({s * .5f, 0, z}) * Mat4::rotation_x(-kHalfPi))
                .turn({{.44f, 0}, {.44f, .08f}, {.25f, .3f}, {.33f, .6f}, {.36f, .78f}, {0, .78f}}, 18, true);
            p.of(chain).tube({s * .95f, .02f, z + .5f}, {s * .95f, .78f, z - .1f}, .035f, 6);
        }
    for (float z : {-.6f, -1.75f, -2.9f})
        for (float x : {-.7f, 0.f, .7f}) p.of(rust).tube({x, .86f, z}, {x, .885f, z}, .05f, 8);
}

void bollard(Rig p, MaterialId rust) {
    p.of(rust).box({0, 0, .03f}, {.9f, .8f, .1f}, .02f);
    p.turn({{.3f, .05f}, {.21f, .18f}, {.19f, .42f}, {.27f, .52f}, {.28f, .6f}, {.2f, .68f}, {0, .7f}}, 20, true);
    p.beam({-.48f, .04f, .55f}, {.48f, .04f, .55f}, .2f, .17f);
}

// Quay deck is z = 0. Rails run along X; the boom reaches seaward over +Y.
constexpr float gauge = 10.5f, face = 3.5f, tide = -2.6f, half = 19, legX = 4.4f;
constexpr float deckZ = 8.6f, ring = 9.35f, rootZ = 11.35f, beltY = -14.2f;
constexpr Vec3 mast{0, -5.2f, 0};

struct Loader {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    float wear, slew, luff, reach, chute;

    PartId quay = out.register_part("Quay wall and apron", "infrastructure.quay");
    PartId rails = out.register_part("Travel rails", "infrastructure.rail");
    PartId berth = out.register_part("Fenders and bollards", "infrastructure.mooring");
    PartId marks = out.register_part("Apron markings", "ground.marking");
    PartId gear = out.register_part("Travel bogies", "loader.bogie");
    PartId portal = out.register_part("Portal gantry", "loader.structure");
    PartId tower = out.register_part("Slewing superstructure", "loader.structure");
    PartId boom = out.register_part("Boom gallery", "loader.boom");
    PartId clad = out.register_part("Conveyor cladding", "loader.cladding");
    PartId belt = out.register_part("Conveyor belts and idlers", "conveyor.belt");
    PartId trestle = out.register_part("Wharf conveyor and tripper", "conveyor.structure");
    PartId spout = out.register_part("Telescopic chute and dust hood", "loader.chute");
    PartId cab = out.register_part("Operator cabin", "loader.cab");
    PartId access = out.register_part("Walkways and stairs", "loader.access");
    PartId ropes = out.register_part("Pendant and luffing ropes", "loader.rope");
    PartId ore = out.register_part("Bulk cargo", "cargo.bulk");

    MaterialId hull{}, white{}, yellow{}, red{}, grate{}, sheet{}, steel{}, rope{}, black{}, dark{}, rust{}, glass{}, lens{}, apron{}, cope{}, asphalt{}, line{}, amber{}, bulk{}, dust{}, fabric{};

    // The superstructure frame slews about the mast; the boom frame also luffs.
    Mat4 slewing{}, luffing{};

    void materials(const std::string &color, const std::string &cargo) {
        if (color == "green") hull = paint(out, "loader_green", {.028f, .125f, .07f}, .2f);
        else if (color == "yellow") hull = paint(out, "loader_yellow", {.56f, .28f, .016f}, .5f);
        else hull = paint(out, "loader_blue", {.017f, .1f, .21f}, .15f);
        white = paint(out, "cladding_white", {.5f, .505f, .48f}, .56f);
        yellow = paint(out, "safety_yellow", {.6f, .32f, .018f}, .56f);
        red = paint(out, "aviation_red", {.4f, .035f, .02f}, .42f);
        grate = metal(out, "galvanised_grating", {.2f, .212f, .22f}, .19f, .56f, .6f);
        sheet = metal(out, "weathered_zincalume", {.33f, .345f, .35f}, .27f, .47f, .7f);
        steel = metal(out, "polished_running_steel", {.33f, .32f, .31f}, .33f, .3f, .92f);
        rope = metal(out, "greased_wire_rope", {.05f, .048f, .045f}, .06f, .5f, .5f);
        black = plain(out, "conveyor_rubber", {.022f, .0215f, .021f}, .034f, .74f);
        lens = metal(out, "floodlight_lens", {.62f, .63f, .62f}, .6f, .2f, .4f);
        fabric = plain(out, "dust_skirt_fabric", {.12f, .105f, .085f}, .2f, .85f);
        apron = pavement(out, "quay_apron_concrete", {.225f, .208f, .178f}, .26f);
        cope = pavement(out, "marine_caisson_concrete", {.19f, .178f, .15f}, .22f);
        line = plain(out, "road_paint", {.52f, .51f, .47f}, .55f, .7f);
        amber = plain(out, "edge_paint", {.52f, .3f, .03f}, .5f, .7f);
        Vec3 tone = cargo == "coal" ? Vec3{.022f, .021f, .021f} : cargo == "grain" ? Vec3{.44f, .29f, .1f} : Vec3{.21f, .075f, .034f};
        float nir = cargo == "coal" ? .035f : cargo == "grain" ? .52f : .27f;
        auto m = out.custom_materials.get(mat_id(B::GravelRoad));
        m.name = "bulk_cargo";
        m.reflectance = Spectrum12::from_rgb_and_nir(tone, nir);
        m.weathering_tint = tone * .8f;
        bulk = out.custom_materials.register_material(m);
        dust = pavement(out, "cargo_spillage", lerp(tone, Vec3{.2f, .185f, .16f}, .5f), lerpf(nir, .25f, .5f));
        dark = mat_id(B::DarkInterior), rust = mat_id(B::RustedSteel), glass = mat_id(B::ArchitecturalGlass), asphalt = mat_id(B::AsphaltWeathered);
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

    // Rounded, wind-drawn outline of a thin dust deposit.
    static Poly puddle(Rng &g, float size) {
        float phase = g.range(0, 99), slim = g.range(.35f, .75f);
        Poly p;
        for (int i = 0; i < 30; i++) {
            float a = kTwoPi * i / 30, c = std::cos(a), s = std::sin(a);
            float r = size * (.75f + .4f * fbm(Vec3{1.3f * c + phase, 1.3f * s, phase}, 3));
            p.push_back({r * c, r * s * slim});
        }
        return p;
    }

    void wharf() {
        auto r = make("Caisson quay", quay, cope);
        for (int i = 0; i < 4; i++) {
            float w = .5f * half, x = -half + w * (i + .5f);
            Rng g(seed.child("caisson", i));
            float a = g.range(-.35f, .3f), b = g.range(-.3f, .25f), c = g.range(-.3f, .25f);
            r.shade(a).box({x, face - 1.75f, -3.4f}, {w - .03f, 3.5f, 6.7f}, .03f);
            r.of(apron).shade(b).box({x, face - 7, -.3f}, {w - .025f, 7.f, .6f}, .012f);
            r.of(apron).shade(c).box({x, face - 13.75f, -.3f}, {w - .025f, 6.48f, .6f}, .012f);
        }
        r.of(amber).as(marks).box({0, face - .16f, .08f}, {2 * half, .26f, .17f}, .02f);
        for (float y : {0.f, -gauge}) {
            r.of(dark).box({0, y, .002f}, {2 * half, .3f, .012f});
            r.as(rails).of(rust).box({0, y, -.04f}, {2 * half, .19f, .1f}, .004f);
            r.as(rails).of(steel).box({0, y, .012f}, {2 * half, .09f, .055f}, .006f);
        }
        for (float s : ends)
            for (float y : {0.f, -gauge}) {
                // Buffer stops close the runway.
                auto b = r.as(rails).of(yellow).in(Vec3{s * (half - .7f), y, 0});
                b.beam({0, 0, 0}, {0, 0, 1.1f}, .35f, .35f);
                b.beam({s * .6f, 0, .02f}, {0, 0, .95f}, .22f, .22f);
                b.of(black).tube({-s * .16f, 0, .95f}, {-s * .5f, 0, .95f}, .13f, 14);
            }
        place(proto("Panel fender", berth, black, [&](Rig p) { fender(p, rust, rope); }), {at(-14.2f, face, 0), at(-4.7f, face, 0), at(4.8f, face, 0), at(14.3f, face, 0)});
        place(proto("Tee bollard", berth, amber, [&](Rig p) { bollard(p, rust); }), {at(-9.5f, 2.5f, 0), at(0, 2.5f, 0), at(9.5f, 2.5f, 0)});
        // Spillage settles under the belts and is swept toward the rails.
        auto m = make("Spillage", ore, dust);
        for (int i = 0; i < 190; i++) {
            Rng g(seed.child("spill", i));
            bool under = g.chance(.8f);
            float x = g.range(-half + 1, half - 1), y = under ? g.normal(beltY + .3f, 1.1f) : g.normal(-5, 2.6f), size = g.range(.1f, under ? 1.1f : .42f);
            float turn = g.range(-.35f, .35f);
            y = clampf(y, -16.4f, 2.f), size = std::min(size, std::min(half - std::abs(x), 16.9f + y) * .8f);
            m.in(at(x, y, .003f + .00003f * i) * Mat4::rotation_z(turn)).flat(puddle(g, size));
        }
        for (int i = 0; i < 12; i++) {
            Rng g(seed.child("heap", i));
            float x = g.range(-half + 1.5f, half - 1.5f), y = g.range(-.9f, .75f), s = g.range(.35f, 1.f), w = s * g.range(.5f, .8f);
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 0;
            o.ridge_strength = .3f;
            o.micro_roughness = .1f;
            o.material = bulk;
            o.part = ore;
            m.in(Vec3{x, beltY + y, -.03f}).add(geom_ops::make_displaced_rock(seed.child("mound", i), {s, w, .26f * w}, o));
        }
        auto p = make("Apron paint", marks, line);
        for (float x = -half + .6f; x < half - .5f; x += 2.4f)
            for (float y : {1.35f, -1.3f, -gauge + 1.3f}) p.in(Vec3{x + .7f, y, .012f}).flat(rect(1.5f, .1f));
    }

    // Troughed belt on three-roll idlers in a frame running along +X.
    void conveyor(Rig r, float l, float w, float load, bool rollers = true) {
        float a = .23f * w, b = .5f * w, lift = .17f * w;
        auto strip = [&](Vec3 p, Vec3 q, Vec3 n) { r.of(black).as(belt).prism(rect(length(q - p), .02f), lerp(p, q, .5f), lerp(p, q, .5f) + X * l, n, 2.2f); };
        strip({0, -a, 0}, {0, a, 0}, Z);
        strip({0, a, 0}, {0, b, lift}, normalize(Vec3{0, -lift, b - a}));
        strip({0, -b, lift}, {0, -a, 0}, normalize(Vec3{0, lift, b - a}));
        r.of(black).as(belt).box({.5f * l, 0, -.34f}, {l, w * .9f, .02f});
        if (load > 0) {
            // Surcharged load with a lumpy crown.
            Mesh m;
            m.default_material = bulk;
            m.default_part = ore;
            int n = std::max(2, int(l / .22f));
            constexpr int k = 8;
            Vec3 phase = Rng(seed.child("load", uint64_t(l * 100))).unit_sphere() * 20;
            for (int i = 0; i <= n; i++)
                for (int j = 0; j <= k; j++) {
                    float x = l * i / n, v = 2.f * j / k - 1, y = v * w * .39f;
                    float bed = std::max(0.f, (std::abs(y) - a) / (b - a)) * lift + .008f;
                    float crown = load * w * .2f * (1 - v * v) * (1 + .5f * gradient_noise(phase + Vec3{x * 2.1f, y * 3, 0})) + .04f * gradient_noise(phase + Vec3{x * 9, y * 9, 3});
                    m.positions.push_back({x, y, bed + std::max(0.f, crown)});
                    uint32_t q = i * (k + 1) + j;
                    if (i < n && j < k) m.indices.insert(m.indices.end(), {q, q + k + 1, q + k + 2, q, q + k + 2, q + 1});
                }
            geom_ops::compute_normals(m);
            r.add(m);
        }
        if (!rollers) return;
        for (float x = .5f; x < l; x += 1.25f) {
            auto i = r.of(steel).as(belt);
            i.tube({x, -a, -.075f}, {x, a, -.075f}, .06f, 10);
            for (float s : ends) {
                i.tube({x, s * a, -.075f}, {x, s * b, lift - .075f}, .06f, 10);
                r.prism(rect(.06f, .05f), {x, s * (b + .1f), lift - .04f}, {x, s * (b + .1f), -.2f}, X);
            }
            r.prism(rect(.08f, .06f), {x, -b - .12f, -.2f}, {x, b + .12f, -.2f});
        }
    }

    // Open box truss along +X with Warren sides, W wide and H deep, floor at z = 0.
    void truss(Rig r, float l, float W, float H, int bays, float c = .14f) {
        float d = l / bays;
        for (float s : ends) {
            float y = s * .5f * W;
            for (float z : {0.f, H}) r.beam({0, y, z}, {l, y, z}, c, c * 1.15f);
            for (int i = 0; i <= bays; i++) r.beam({i * d, y, 0}, {i * d, y, H}, .7f * c, .7f * c, X);
            for (int i = 0; i < bays; i++) r.beam({(i + (i % 2)) * d, y, 0}, {(i + 1 - (i % 2)) * d, y, H}, .55f * c, .55f * c, Y);
            for (int i = 0; i <= bays; i++)
                for (float z : {.02f, H - .02f}) r.in(facing({i * d, y + s * .52f * c, z}, Y * s)).plate({{-.24f, -.12f}, {.24f, -.12f}, {.16f, .14f}, {-.16f, .14f}}, .012f);
        }
        for (int i = 0; i <= bays; i++)
            for (float z : {0.f, H}) r.beam({i * d, -.5f * W, z}, {i * d, .5f * W, z}, .7f * c, .7f * c);
        for (int i = 0; i < bays; i++) {
            float s = i % 2 ? 1.f : -1.f;
            r.beam({i * d, -s * .5f * W, 0}, {(i + 1) * d, s * .5f * W, 0}, .45f * c, .45f * c);
        }
    }

    void feeder() {
        // Shore belt on short trestles, then the tripper that lifts it to the gantry.
        auto r = make("Wharf conveyor", trestle, hull);
        constexpr float z = 2.2f, w = 1.4f;
        for (float s : ends) r.iron({-half + .3f, beltY + s * .98f, z - .32f}, {half - .3f, beltY + s * .98f, z - .32f}, .16f, .34f);
        for (float x = -half + .8f; x < half; x += 3.45f) {
            for (float s : ends) {
                r.iron({x, beltY + s * 1.25f, .06f}, {x, beltY + s * .95f, z - .5f}, .18f, .18f, X);
                r.of(apron).box({x, beltY + s * 1.25f, .05f}, {.55f, .55f, .3f}, .03f);
            }
            r.iron({x, beltY - 1.05f, z - .55f}, {x, beltY + 1.05f, z - .55f}, .14f, .18f);
            r.beam({x, beltY - 1.2f, .35f}, {x, beltY + 1.f, z - .65f}, .06f, .06f);
        }
        conveyor(r.in(Vec3{-half + .3f, beltY, z}), half + 4.2f, w, 0);
        conveyor(r.in(Vec3{12.6f, beltY, z}), half - 12.9f, w, .85f);
        auto a = make("Belt walkway", access, yellow);
        a.walk({-half + .4f, beltY - 1.6f, z - .35f}, {half - .4f, beltY - 1.6f, z - .35f}, .75f, grate, 2);
        for (float x = -half + .8f; x < half; x += 3.45f) a.of(hull).beam({x, beltY - 1.05f, z - .6f}, {x, beltY - 1.95f, z - .46f}, .07f, .09f);

        auto t = make("Tripper", trestle, hull);
        Vec3 lo{13.f, beltY, z + .12f}, hi{.3f, beltY, 11.f};
        Vec3 d = normalize(hi - lo), u = normalize(Z - d * d.z), v = cross(u, d);
        auto ramp = t.in(Mat4::from_basis(d, v, u, lo));
        float l = length(hi - lo);
        conveyor(ramp.in(Vec3{0, 0, .12f}), l, w, .85f);
        truss(ramp.in(Vec3{0, 0, -.75f}), l, 2.1f, .72f, 9, .12f);
        // Tripper legs ride on their own wheels over the shore belt.
        for (float x : {10.4f, 7.f, 1.6f}) {
            float top = lerpf(lo.z, hi.z, (lo.x - x) / (lo.x - hi.x)) - .75f;
            for (float s : ends) {
                t.beam({x, beltY + s * 1.75f, .75f}, {x, beltY + s * 1.1f, top}, .2f, .24f, X);
                t.of(steel).tube({x - .35f, beltY + s * 1.75f - .06f, .33f}, {x - .35f, beltY + s * 1.75f + .06f, .33f}, .3f, 20);
                t.of(steel).tube({x + .35f, beltY + s * 1.75f - .06f, .33f}, {x + .35f, beltY + s * 1.75f + .06f, .33f}, .3f, 20);
                t.box({x, beltY + s * 1.75f, .6f}, {1.2f, .3f, .32f}, .03f);
            }
            if (top > 4.5f)
                for (float s : ends) t.beam({x, beltY + s * 1.68f, 1.4f}, {x, beltY - s * 1.12f, top - .1f}, .1f, .1f, X);
            t.beam({x, beltY - 1.3f, top}, {x, beltY + 1.3f, top}, .18f, .22f);
        }
        for (float s : ends) t.beam({10.4f, beltY + s * 1.6f, 1.55f}, {7.f, beltY + s * 1.2f, 5.f}, .1f, .12f), t.beam({7.f, beltY + s * 1.6f, 1.9f}, {1.6f, beltY + s * 1.15f, 8.8f}, .12f, .14f);
        auto w2 = make("Tripper stairs", access, yellow);
        Vec3 o = v * -1.5f;
        w2.walk(lo + o + d * .4f, hi + o, .7f, grate, 2);
        for (float k = .6f; k < l; k += .42f) w2.of(grate).box(lo + o + d * k + Z * .02f, {.05f, .62f, .03f});
        // Discharge head: drum, hood and transfer chute onto the cross belt.
        t.of(steel).tube({.1f, beltY - .75f, 11.05f}, {.1f, beltY + .75f, 11.05f}, .42f, 28);
        auto h = t.of(sheet).as(clad);
        h.box({-.25f, beltY, 11.75f}, {2.f, 1.9f, .9f}, .08f);
        h.prism(rect(1.5f, 1.5f, .1f), {-.55f, beltY, 11.4f}, {-.35f, beltY + 1.1f, 9.75f}, X, 1, {.62f, .62f});
        t.of(yellow).box({.1f, beltY - 1.3f, 11.05f}, {.7f, .9f, .6f}, .06f);
        t.of(black).tube({.1f, beltY - 1.75f, 11.05f}, {.1f, beltY - 2.5f, 11.05f}, .24f, 20);
        t.of(grate).box({.1f, beltY - 1.8f, 10.5f}, {1.3f, 1.8f, .06f});
        // Cross belt gallery feeding the slew centre.
        auto g = make("Cross gallery", trestle, hull);
        Vec3 p{-.35f, beltY - .4f, 9.05f}, q{0, mast.y - .4f, 10.75f}, e = normalize(q - p), n = normalize(Z - e * e.z);
        auto c = g.in(Mat4::from_basis(e, cross(n, e), n, p));
        float m = length(q - p);
        conveyor(c.in(Vec3{0, 0, .45f}), m, 1.2f, .7f, false);
        truss(c, m, 1.75f, 1.75f, 6, .11f);
        for (float s : ends) c.of(sheet).as(clad).in(facing({.5f * m, s * .95f, 1.15f}, Y * s)).sheet(m, 1.2f, .2f, .03f, 3);
        c.of(sheet).as(clad).in(Vec3{.5f * m, 0, 1.92f}).sheet(m + .2f, 2.1f, .2f, .03f, 2);
        for (float s : ends) g.beam({s * 1.4f, beltY + 2.7f, deckZ - .6f}, {s * .7f, beltY + 1.4f, 9.1f}, .16f, .16f);
    }

    uint32_t bogie() {
        return proto("Four wheel bogie", gear, hull, [&](Rig p) {
            p.box({0, 0, 1.75f}, {.95f, .9f, .4f}, .04f);
            p.prism(rect(.5f, .52f, .04f), {-1.3f, 0, 1.42f}, {1.3f, 0, 1.42f});
            for (float t : ends) {
                auto b = p.in(Vec3{t * 1.0f, 0, 0});
                for (float y : ends) {
                    b.in(facing({0, y * .24f, .66f}, Y * y)).plate({{-.8f, -.26f}, {.8f, -.26f}, {.8f, .1f}, {.3f, .5f}, {-.3f, .5f}, {-.8f, .1f}}, .04f);
                    b.of(steel).tube({0, y * .22f, 1.08f}, {0, y * .36f, 1.08f}, .08f, 12);
                }
                for (float u : ends) {
                    auto w = b.in(at(u * .42f, 0, .398f) * Mat4::rotation_x(-kHalfPi));
                    w.of(steel).turn({{0, -.08f}, {.36f, -.08f}, {.36f, .08f}, {0, .08f}}, 24);
                    for (float f : ends) w.of(rust).turn({{0, f * .095f - .015f}, {.41f, f * .095f - .015f}, {.4f, f * .095f + .015f}, {0, f * .095f + .015f}}, 24);
                    for (float y : ends) w.of(rust).tube({0, 0, y * .26f}, {0, 0, y * .31f}, .13f, 12);
                }
                if (t > 0) b.of(yellow).box({0, .55f, .68f}, {.36f, .42f, .36f}, .03f), b.of(black).tube({0, .74f, .68f}, {0, 1.08f, .68f}, .15f, 14);
            }
        });
    }

    void gantry() {
        auto r = make("Portal gantry", portal, hull);
        std::vector<Mat4> feet;
        for (float y : {0.f, -gauge}) {
            r.girder({-legX - .9f, y, 2.4f}, {legX + .9f, y, 2.4f}, .85f, .95f, Z, 1.8f);
            for (float s : ends) {
                feet.push_back(at(s * legX, y, 0) * Mat4::rotation_z(y < 0 ? 0 : kPi));
                Vec3 foot{s * legX, y, 2.85f}, top{s * 2.9f, y + (y < 0 ? 1.4f : -1.4f), deckZ - .5f};
                r.prism(rect(.85f, .95f, .03f), foot, top, X, 1.6f, {1.1f, 1.08f});
                for (float k : {.33f, .7f}) {
                    Vec3 c = lerp(foot, top, k), d = normalize(top - foot);
                    r.shade(-.3f).prism(rect(.92f, 1.02f), c - d * .025f, c + d * .025f, X);
                }
                r.of(yellow).box({s * (legX + 2.45f), y, .82f}, {.35f, .42f, .36f}, .03f);
                r.of(black).tube({s * (legX + 2.6f), y, .82f}, {s * (legX + 2.95f), y, .82f}, .15f, 14);
                r.beam({s * (legX + .8f), y, 2.f}, {s * (legX + 2.4f), y, .9f}, .16f, .2f);
                for (int k = 0; k < 4; k++) r.of(k % 2 ? dark : yellow).as(marks).in(facing({s * legX * .9f, y + (y < 0 ? -.43f : .43f), 2.12f + .16f * k}, Y * (y < 0 ? -1.f : 1.f))).flat(rect(.9f, .16f));
            }
            r.girder({-3.4f, y + (y < 0 ? 1.4f : -1.4f), deckZ - .1f}, {3.4f, y + (y < 0 ? 1.4f : -1.4f), deckZ - .1f}, .8f, 1.05f, Z, 1.8f);
        }
        place(bogie(), feet);
        for (float s : ends) {
            r.girder({s * 2.9f, -1.f, deckZ - .1f}, {s * 2.9f, -gauge + 1.f, deckZ - .1f}, .75f, 1.05f, Z, 1.9f);
            r.beam({s * (legX - .05f), -.4f, 3.2f}, {s * (legX - .05f), -gauge + .4f, 3.2f}, .38f, .5f);
            // Side frame bracing from sill level to the portal corners.
            r.tube({s * (legX - .15f), -gauge * .5f, 3.4f}, {s * 3.05f, -1.75f, deckZ - .75f}, .15f, 14);
            r.tube({s * (legX - .15f), -gauge * .5f, 3.4f}, {s * 3.05f, -gauge + 1.75f, deckZ - .75f}, .15f, 14);
        }
        // Slew bearing with its bolt circle.
        r.in(Vec3{mast.x, mast.y, 0}).cone({0, 0, deckZ + .3f}, {0, 0, ring - .1f}, 2.15f, 1.95f, 48);
        r.of(steel).tube({mast.x, mast.y, ring - .1f}, {mast.x, mast.y, ring + .06f}, 2.02f, 56);
        for (int i = 0; i < 40; i++) {
            float a = kTwoPi * i / 40;
            Vec3 c{mast.x + 2.08f * std::cos(a), mast.y + 2.08f * std::sin(a), ring - .16f};
            r.of(steel).tube(c, c + Z * .12f, .035f, 6);
        }
        auto a = make("Portal decks", access, yellow);
        a.of(grate).box({0, -gauge * .5f, deckZ + .45f}, {7.4f, gauge - 1.2f, .05f});
        float x = 3.7f, y0 = -gauge + .6f, y1 = -.6f, z = deckZ + .48f;
        a.rail({{x, y0 + 1.1f, z}, {x, y1, z}, {-x, y1, z}, {-x, y0, z}, {-1.3f, y0, z}});
        a.rail({{1.3f, y0, z}, {x, y0, z}});
        a.flights({legX + .7f, -8.5f, .15f}, Y, X, .75f, 2.9f, (z - .15f) / 3, 3, grate);
        for (float y : {-9.45f, -4.6f}) a.of(hull).prism(rect(.1f, .1f), {legX + 1.95f, y, 0}, {legX + 1.95f, y, z + 1});
        a.of(grate).box({x + .45f, -5.1f, z - .02f}, {.95f, 1.1f, .05f});
        // Cable reel and switchroom on the landside sill.
        auto reel = make("Cable reel", gear, yellow, facing({-1.9f, -gauge + .75f, 4.6f}, Y));
        for (float q : ends) {
            Path hoop;
            for (int i = 0; i <= 32; i++) hoop.push_back({1.35f * std::cos(kTwoPi * i / 32), 1.35f * std::sin(kTwoPi * i / 32), q * .12f});
            reel.pipe(hoop, .035f, 6);
            for (int i = 0; i < 10; i++) {
                Vec3 d{std::cos(kTwoPi * i / 10), std::sin(kTwoPi * i / 10), 0};
                reel.tube(d * .2f + Z * (q * .12f), d * 1.35f + Z * (q * .12f), .022f, 6);
            }
        }
        reel.of(black).turn({{0, -.09f}, {1.02f, -.09f}, {1.02f, .09f}, {0, .09f}}, 36);
        r.of(white).box({1.6f, -gauge + .1f, 3.85f}, {2.7f, 1.f, 1.9f}, .04f);
        for (int i = 0; i < 3; i++) r.of(white).shade(-.25f).box({.75f + .85f * i, -gauge - .41f, 3.85f}, {.76f, .03f, 1.7f}, .008f);
    }

    void superstructure() {
        auto r = make("Slewing tower", tower, hull, slewing);
        // Frame origin: slew axis at quay level, +Y along the boom.
        r.box({0, .2f, ring + .42f}, {3.6f, 4.8f, .75f}, .04f);
        Vec3 top{0, -1.1f, 19.6f};
        for (float s : ends) {
            r.prism(rect(.52f, .62f, .02f), {s * 1.75f, .9f, ring + .7f}, {s * .75f, top.y + .25f, top.z}, X, 1.8f, {.75f, .75f});
            r.prism(rect(.44f, .5f, .02f), {s * 1.75f, -2.2f, ring + .7f}, {s * .75f, top.y - .25f, top.z}, X, 1.8f, {.8f, .8f});
            for (float k : {.36f, .68f}) {
                Vec3 a = lerp(Vec3{s * 1.75f, .9f, ring + .7f}, Vec3{s * .75f, top.y + .25f, top.z}, k), b = lerp(Vec3{s * 1.75f, -2.2f, ring + .7f}, Vec3{s * .75f, top.y - .25f, top.z}, k);
                r.beam(a, b, .2f, .24f);
                r.beam(a, {-a.x, a.y, a.z}, .2f, .24f);
                r.beam(b, {-b.x, b.y, b.z}, .2f, .24f);
            }
            r.in(facing({s * 1.45f, 1.55f, rootZ - .15f}, X * s)).plate({{-.6f, -1.3f}, {.6f, -1.3f}, {.3f, .35f}, {-.3f, .35f}}, .1f);
            // Counterweight arm behind the mast.
            r.girder({s * 1.35f, -1.8f, ring + 1.1f}, {s * 1.15f, -7.6f, ring + 1.9f}, .4f, .75f, Z, 1.6f);
            r.prism(rect(.09f, .26f), {s * .8f, top.y - .2f, top.z - .1f}, {s * 1.15f, -7.f, ring + 2.35f});
        }
        r.box({0, top.y, top.z + .1f}, {1.9f, .95f, .5f}, .04f);
        for (float x : {-.45f, -.15f, .15f, .45f})
            for (float y : {.25f, -.35f}) r.of(steel).tube({x - .04f, top.y + y, top.z + .55f}, {x + .04f, top.y + y, top.z + .55f}, .34f, 22);
        for (int i = 0; i < 4; i++) {
            Rng g(seed.child("ballast", i));
            r.of(cope).shade(g.range(-.3f, .3f)).box({0, -7.35f - .02f * i, ring + 1.05f + .56f * i}, {3.3f, 1.5f, .54f}, .05f);
        }
        // Luffing winch house on the arm.
        auto h = make("Winch house", tower, white, slewing);
        h.box({0, -4.5f, ring + 2.85f}, {2.5f, 3.1f, 1.9f}, .05f);
        for (float s : ends) {
            h.in(facing({s * 1.255f, -4.5f, ring + 2.85f}, X * s)).sheet(3.f, 1.8f, .2f, .02f, 2);
            h.of(dark).box({s * 1.27f, -5.2f, ring + 3.2f}, {.03f, .8f, .5f});
            for (int k = -3; k <= 3; k++) h.of(grate).in(at(s * 1.3f, -5.2f, ring + 3.2f + .07f * k) * Mat4::rotation_y(s * .7f)).box({}, {.07f, .8f, .01f});
        }
        h.of(hull).box({0, -4.5f, ring + 3.84f}, {2.7f, 3.3f, .08f}, .02f);
        h.of(grate).box({.5f, -4.9f, ring + 4.08f}, {.9f, .9f, .4f}, .04f);
        // Central transfer hopper above the boom tail.
        auto f = make("Transfer hopper", clad, sheet, slewing);
        f.prism(rect(2.f, 2.1f, .08f), {0, .1f, 13.05f}, {0, .1f, 11.95f}, Y, 1, {.62f, .62f});
        f.box({0, .1f, 13.1f}, {2.1f, 2.2f, .16f}, .03f);
        f.prism(rect(1.24f, 1.3f, .06f), {0, .1f, 11.95f}, {0, .35f, 11.55f}, Y);
        auto a = make("Tower access", access, yellow, slewing);
        a.ladder({1.62f, -.65f, ring + .8f}, X, top.z - ring - 1.6f);
        a.of(grate).box({0, top.y - .1f, top.z - .22f}, {3.5f, 2.5f, .05f});
        a.rail({{-1.75f, top.y - 1.35f, top.z - .19f}, {1.75f, top.y - 1.35f, top.z - .19f}, {1.75f, top.y + 1.15f, top.z - .19f}, {-1.75f, top.y + 1.15f, top.z - .19f}, {-1.75f, top.y - 1.35f, top.z - .19f}}, 1.05f, 1.2f);
        a.of(grate).box({0, -4.6f, ring + 1.72f}, {4.f, 5.2f, .05f});
        for (float s : ends) a.rail({{s * 2.f, -2.f, ring + 1.75f}, {s * 2.f, -7.2f, ring + 1.75f}});
        a.of(red).tube({0, top.y, top.z + .3f}, {0, top.y, top.z + 1.5f}, .03f, 6);
        a.of(red).cone({0, top.y, top.z + 1.45f}, {0, top.y, top.z + 1.68f}, .1f, .08f, 12);
    }

    void gallery() {
        // Boom frame: +X along the belt from the luffing hinge, z up through the truss.
        auto r = make("Boom truss", boom, hull, luffing);
        constexpr float W = 2.3f, H = 2.15f, tail = 1.7f;
        float l = reach + tail;
        int bays = std::max(6, int(std::round(l / 1.55f)));
        auto t = r.in(Vec3{-tail, 0, -.35f});
        truss(t, l, W, H, bays, .16f);
        for (float s : ends) r.of(steel).tube({0, s * 1.2f, 0}, {0, s * 1.62f, 0}, .16f, 20);
        conveyor(t.in(Vec3{.2f, -.15f, .7f}), l - .4f, 1.15f, .8f);
        // Weather hood: sheeted above the belt line, truss left open beneath.
        auto c = make("Boom cladding", clad, white, luffing).in(Vec3{-tail, 0, -.35f});
        float mid = .5f * l + .5f;
        for (float s : ends) {
            c.in(facing({mid, s * (.5f * W + .1f), 1.52f}, Y * s)).sheet(l - 1, 1.18f, .22f, .035f, 3);
            c.in(Mat4::translation({mid, s * .32f * W, H + .27f}) * Mat4::rotation_x(-s * .23f)).sheet(l - .8f, .74f * W, .22f, .035f, 2);
            c.of(hull).box({mid, s * (.5f * W + .13f), 2.12f}, {l - .9f, .06f, .12f}, .01f);
        }
        c.of(hull).box({mid, 0, H + .55f}, {l - .8f, .36f, .05f}, .01f);
        for (float x = 2.4f; x < l - 1; x += 3.1f) {
            c.of(grate).box({x, -.5f * W - .13f, 1.5f}, {.8f, .04f, .6f}, .008f);
            c.of(steel).box({x + .3f, -.5f * W - .16f, 1.5f}, {.05f, .03f, .14f});
        }
        c.of(red).in(facing({l - 2.6f, .5f * W + .108f, 1.52f}, Y)).box({}, {1.1f, 1.2f, .03f});
        c.of(red).in(facing({l - 2.6f, -.5f * W - .108f, 1.52f}, -Y)).box({}, {1.1f, 1.2f, .03f});
        for (float s : ends) c.of(hull).in(facing({mid - 1, s * (.5f * W + .112f), 1.5f}, Y * s)).print("SL 2", .92f);
        auto a = make("Boom walkway", access, yellow, luffing);
        for (float s : ends) {
            a.walk({-tail + .3f, s * (.5f * W + .58f), -.33f}, {reach - .2f, s * (.5f * W + .58f), -.33f}, .7f, grate, s > 0 ? 1 : 2);
            for (int i = 0; i <= bays; i++) a.of(hull).beam({-tail + l * i / bays, s * .5f * W, -.7f}, {-tail + l * i / bays, s * (.5f * W + .9f), -.42f}, .06f, .08f);
        }
        a.walk({reach + .35f, 1.95f, -.33f}, {reach + .35f, -1.95f, -.33f}, .9f, grate, 1);
        // Pendant lugs on the top chord.
        for (float k : {.52f, .9f})
            for (float s : ends) r.in(facing({reach * k, s * .5f * W, H - .2f}, Y * s)).plate({{-.35f, -.1f}, {.35f, -.1f}, {.13f, .5f}, {-.13f, .5f}}, .08f);
        // Head drum, drive and hood.
        r.of(steel).tube({reach, -.72f, .42f}, {reach, .42f, .42f}, .36f, 28);
        r.of(yellow).box({reach - .1f, -1.55f, .35f}, {.6f, .5f, .5f}, .05f);
        r.of(black).tube({reach - .35f, -1.6f, .35f}, {reach - 1.15f, -1.6f, .35f}, .2f, 18);
        r.of(sheet).as(clad).box({reach + .25f, -.1f, .75f}, {1.7f, 1.8f, 1.5f}, .1f);
        std::vector<Mat4> lamps;
        for (float x : {reach * .3f, reach * .62f, reach - .6f})
            for (float s : ends) lamps.push_back(luffing * at(x, s * 1.85f, -.5f));
        place(proto("Floodlight", access, grate, [&](Rig p) {
                  p.box({0, 0, -.06f}, {.08f, .08f, .16f});
                  p.box({0, 0, -.2f}, {.5f, .4f, .16f}, .03f);
                  p.of(lens).box({0, 0, -.285f}, {.42f, .32f, .02f});
              }), lamps);

        CurveSet w;
        w.name = "Pendant and luffing ropes";
        w.type = CurveSet::CurveType::RoundBSpline;
        w.material = rope;
        w.part = ropes;
        auto wire = [&](Vec3 p, Vec3 q, float rad, float drop) {
            auto path = sag(p, q, drop, 10);
            w.add_strand(path, std::vector<float>(path.size(), rad));
        };
        for (float s : ends) {
            Vec3 head = slewing.transform_point({s * .6f, -.95f, 19.75f});
            for (float k : {.52f, .9f})
                for (float e : {-.07f, .07f}) wire(head + Z * e, luffing.transform_point({reach * k + e, s * .5f * W, H + .2f}), .032f, .12f);
            for (float x : {.15f, .45f}) wire(slewing.transform_point({s * x, -1.45f, 20.3f}), slewing.transform_point({s * x, -3.6f, ring + 3.9f}), .018f, .05f);
        }
        out.curves.push_back(std::move(w));
    }

    void discharge() {
        // The chute hangs plumb whatever the luff angle.
        Vec3 head = luffing.transform_point({reach + .4f, -.1f, -.05f});
        auto r = make("Telescopic chute", spout, sheet, Mat4::translation(head) * Mat4::rotation_z(slew));
        r.of(hull).prism(rect(1.5f, 1.5f, .1f), {0, 0, .4f}, {0, 0, -.65f}, Y, 1, {.72f, .72f});
        r.of(hull).tube({0, 0, -.6f}, {0, 0, -.8f}, .66f, 32);
        constexpr int stages = 5;
        float span = head.z - chute - .8f - 1.4f, each = span / stages;
        for (int i = 0; i < stages; i++) {
            float rad = .55f - .028f * i, z = -.75f - each * i;
            r.shade(i % 2 ? -.2f : .1f).tube({0, 0, z}, {0, 0, z - each - .12f}, rad, 32);
            r.of(hull).tube({0, 0, z - each - .02f}, {0, 0, z - each + .1f}, rad + .05f, 32);
            for (int k = 0; k < 3; k++) {
                float a = kTwoPi * k / 3 + .4f;
                Vec3 c{(rad + .07f) * std::cos(a), (rad + .07f) * std::sin(a), z - each + .04f};
                r.of(hull).box(c, {.12f, .12f, .16f}, .02f);
            }
        }
        // Dust hood: conical shroud, extraction duct and hanging fabric skirt.
        float z = chute - head.z + 1.4f;
        r.of(yellow).in(Vec3{0, 0, z}).cone({0, 0, -.62f}, {0, 0, .1f}, 1.25f, .55f, 36);
        r.of(yellow).tube({0, 0, z - .72f}, {0, 0, z - .6f}, 1.29f, 36);
        for (int i = 0; i < 40; i++) {
            float a = kTwoPi * i / 40;
            Rng g(seed.child("skirt", i));
            float sway = g.range(-.05f, .05f), drop = g.range(.6f, .72f);
            Vec3 o{std::cos(a), std::sin(a), 0}, t{-std::sin(a), std::cos(a), 0};
            r.of(fabric).shade(g.range(-.4f, .4f)).prism(rect(.215f, .012f), o * 1.25f + Z * (z - .68f), o * (1.27f + sway) + t * sway + Z * (z - .7f - drop), o);
        }
        r.of(bulk).as(ore).cone({0, 0, z - 1.75f}, {0, 0, z - .6f}, .34f, .4f, 16);
        r.of(grate).pipe(fillet({{.9f, 0, z - .3f}, {1.05f, 0, z + .8f}, {1.02f, 0, -.6f}, {.7f, .4f, .35f}}, .5f), .15f, 14);
        CurveSet w;
        w.name = "Chute hoist ropes";
        w.type = CurveSet::CurveType::RoundBSpline;
        w.material = rope;
        w.part = ropes;
        for (int k = 0; k < 3; k++) {
            float a = kTwoPi * k / 3 + .4f;
            Path p = sag({.72f * std::cos(a), .72f * std::sin(a), -.6f}, {.72f * std::cos(a), .72f * std::sin(a), z}, 0, 3);
            for (auto &v : p) v = r.frame.transform_point(v);
            w.add_strand(p, std::vector<float>(p.size(), .014f));
        }
        out.curves.push_back(std::move(w));

        // Cabin slung under the outer boom on the sunward side, facing the hatch.
        auto c = make("Operator cabin", cab, white);
        Mat4 seat = Mat4::translation(luffing.transform_point({reach - 3.f, 2.15f, -.85f})) * Mat4::rotation_z(slew);
        auto k = c.in(seat);
        for (float x : ends)
            for (float y : ends) k.of(hull).beam({x * .75f, y * .8f, .7f}, {x * .75f, y * .8f, 0}, .1f, .1f);
        k.of(hull).beam({-.9f, -.8f, .55f}, {1.75f, -.8f, .55f}, .14f, .18f), k.of(hull).beam({-.9f, .8f, .55f}, {1.75f, .8f, .55f}, .14f, .18f);
        cabin(k, white, dark, glass, {.95f, 1.2f, 1.08f});
        k.of(grate).box({0, -.3f, .16f}, {.8f, .9f, .3f}, .04f);
    }

    void corrosion() {
        auto r = make("Coating breakdown", portal, rust);
        for (int i = 0; i < int(120 * wear); i++) {
            Rng g(seed.child("scab", i));
            float s = g.chance(.5f) ? 1.f : -1.f, e = g.chance(.5f) ? 1.f : -1.f, size = g.range(.012f, .05f), run = g.range(.05f, .4f);
            float y = g.chance(.5f) ? 0.f : -gauge, u = g.range(-.45f, .35f);
            if (g.chance(.5f)) {
                float x = g.range(-legX - .8f, legX + .8f);
                r.in(facing({x, y + e * .432f, 2.4f + u * .8f}, Y * e)).scab(g, size, run * .5f);
            } else {
                float at = g.range(-gauge + 1.6f, -1.6f);
                r.in(facing({s * 2.9f + e * .382f, at, deckZ - .1f + u}, X * e)).scab(g, size, run);
            }
        }
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "bulk_port_ship_loader";
    out.category = "structure.maritime";
    out.meshes.reserve(64); // Rigs keep pointers into this list while they build.
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    Loader c{out, seed, env, wear, deg_to_rad(clampf(params.get_float("slew", -14), -60, 60)), deg_to_rad(clampf(params.get_float("luff", 5), -8, 16)),
             clampf(params.get_float("reach", 17.4f), 12, 26), clampf(params.get_float("chute_z", 1.7f), -.6f, 6)};
    c.slewing = Mat4::translation(mast) * Mat4::rotation_z(c.slew);
    c.luffing = c.slewing * at(0, 1.55f, rootZ) * Mat4::rotation_z(kHalfPi) * Mat4::rotation_y(-c.luff);
    c.materials(params.get_string("color", "blue"), params.get_string("cargo", "ore"));
    c.wharf();
    c.feeder();
    c.gantry();
    c.superstructure();
    c.gallery();
    c.discharge();
    c.corrosion();
    weather(out, seed.child("weather"), wear);

    // A finger pier: graded hardstand between two dredged basins. The bounds
    // fall on terrain grid rows so the shoreline stays straight past the asset.
    CutoutVolume yard;
    yard.center = {0, -30, 0};
    yard.half_extents = {1500, 40, 2};
    yard.target_z = -.03f;
    yard.blend_width = 0;
    yard.surface_material = c.asphalt;
    out.cutouts.push_back(yard);
    for (float edge : {3.2f, -66.8f}) {
        CutoutVolume basin;
        basin.kind = CutoutVolume::Kind::ChannelTrough;
        basin.center = {0, edge + std::copysign(1500.f, edge), 0};
        basin.half_extents = {1500, 1500, 4};
        basin.target_z = tide;
        basin.blend_width = 0;
        basin.surface_material = mat_id(B::ShallowWater);
        out.cutouts.push_back(basin);
    }
    auto &h = out.terrain_hint;
    h.patch_radius = 1350;
    h.slope_deg = 0;
    h.relief_amplitude = 0;
    h.ground_material = h.accent_material = mat_id(B::ShallowWater);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 30;
    h.preferred_target_z = 9;
    out.estimated_mass_kg = 3.6e5;
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}

} // namespace

SIERRA_DEFINE_ASSET("bulk_port_ship_loader", "structure.maritime",
                    "Rail-mounted slewing and luffing bulk ship loader with tripper feed and telescopic dust-hooded chute", generate)
