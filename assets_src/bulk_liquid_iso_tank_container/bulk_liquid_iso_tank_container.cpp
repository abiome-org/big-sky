#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using geom_ops::append_mesh;
using Poly = std::vector<Vec2>;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Drawing frame of a vertical face: x to the viewer's right, y up, z outward.
Mat4 elevation(Vec3 o, Vec3 n) { return Mat4::from_basis(cross(Z, n), Z, n, o); }

Poly rect(float x0, float y0, float x1, float y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }

// Rolled hollow section, centred, with its corner radius cut as a chamfer.
Poly tubing(float w, float h, float c) {
    float x = .5f * w, y = .5f * h;
    return {{c - x, -y}, {x - c, -y}, {x, c - y}, {x, y - c}, {x - c, y}, {c - x, y}, {-x, y - c}, {-x, c - y}};
}

Poly half_plane(const Poly &p, Vec2 n, float d) {
    Poly q;
    for (size_t i = 0; i < p.size(); i++) {
        Vec2 a = p[i], b = p[(i + 1) % p.size()];
        float s = dot(a, n) - d, t = dot(b, n) - d;
        // Snap points on the cut so rounding cannot add a second vertex there.
        if (std::abs(s) < 1e-6f) s = 0;
        if (std::abs(t) < 1e-6f) t = 0;
        if (s <= 0) q.push_back(a);
        if ((s < 0 && t > 0) || (s > 0 && t < 0)) q.push_back(a + (b - a) * (s / (s - t)));
    }
    return q;
}

// Stencil capitals on a 4 x 6 grid. Each pair of digits is a pen position,
// a space lifts the pen, a tilde rounds the corners and a caret rounds them more.
const char *glyph(char c) {
    static const std::map<char, const char *> pen = {
        {'A', "002640 1232"}, {'B', "0006 ~06464303 ~03434000"}, {'C', "~454606004041"}, {'D', "0006 ^06464000"},
        {'E', "46060040 0333"}, {'F', "460600 0333"}, {'G', "~45460600404323"}, {'H', "0006 4046 0343"},
        {'I', "2026"}, {'J', "~46400001"}, {'K', "0006 4602 1340"}, {'L', "060040"}, {'M', "0006234640"},
        {'N', "00064046"}, {'O', "~200006464020"}, {'P', "0006 ~06464303"}, {'Q', "~200006464020 2240"},
        {'R', "0006 ~06464303 2340"}, {'S', "~4546060343400001"}, {'T', "0646 2620"}, {'U', "~06004046"},
        {'V', "062046"}, {'W', "0610243046"}, {'X', "0046 0640"}, {'Y', "0623 4623 2320"}, {'Z', "06460040"},
        {'0', "~200006464020"}, {'1', "152620"}, {'2', "~05064643030040"}, {'3', "~050646400001 1343"},
        {'4', "30360242"}, {'5', "460603 ~0343400001"}, {'6', "~45460600404303"}, {'7', "064610"},
        {'8', "~200006464020 0343"}, {'9', "~01004046060343"}, {'-', "1333"}, {'/', "0046"}, {'.', "2021"}};
    auto it = pen.find(c);
    return it == pen.end() ? "" : it->second;
}

// Constant-width stroke with mitred joints, split into convex pieces.
void stroke(std::vector<Poly> &out, const Poly &p, float w) {
    bool loop = length(p.front() - p.back()) < 1e-4f;
    std::vector<std::array<Vec2, 2>> side;
    for (size_t i = 0; i < p.size(); i++) {
        auto dir = [&](size_t a) { Vec2 d = p[a + 1] - p[a]; return d / std::max(1e-6f, length(d)); };
        size_t last = p.size() - 2;
        Vec2 a = i ? dir(i - 1) : loop ? dir(last) : dir(0), b = i <= last ? dir(i) : loop ? dir(0) : dir(last);
        Vec2 n{-a.y - b.y, a.x + b.x};
        n = n / std::max(1e-5f, length(n));
        float k = .5f * w / std::max(.34f, n.x * -a.y + n.y * a.x);
        side.push_back({p[i] - n * k, p[i] + n * k});
    }
    for (size_t i = 0; i + 1 < p.size(); i++) out.push_back({side[i][0], side[i + 1][0], side[i + 1][1], side[i][1]});
}

float text_width(const std::string &s, float h) { return h * (.932f * s.size() - .27f); }

std::vector<Poly> text(const std::string &s, Vec2 o, float h, float weight = .14f) {
    std::vector<Poly> out;
    float g = h * (1 - weight) / 6, pen = o.x + .5f * weight * h;
    for (char c : s) {
        float round = 0;
        Poly path;
        auto flush = [&] {
            Poly q;
            for (size_t i = 0; i < path.size(); i++) {
                if (round == 0 || i == 0 || i + 1 == path.size()) {
                    q.push_back(path[i]);
                    continue;
                }
                Vec2 a = path[i - 1] - path[i], b = path[i + 1] - path[i];
                float r = std::min({round * g, .5f * length(a), .5f * length(b)});
                Vec2 s0 = path[i] + a * (r / length(a)), s1 = path[i] + b * (r / length(b));
                for (int k = 0; k <= 4; k++) {
                    float t = k / 4.f;
                    q.push_back(s0 * ((1 - t) * (1 - t)) + path[i] * (2 * t * (1 - t)) + s1 * (t * t));
                }
            }
            Poly clean;
            for (Vec2 v : q)
                if (clean.empty() || length(v - clean.back()) > 1e-5f) clean.push_back(v);
            if (clean.size() > 1) stroke(out, clean, weight * h);
            path.clear();
            round = 0;
        };
        for (const char *k = glyph(c); *k;) {
            if (*k == ' ') flush(), ++k;
            else if (*k == '~' || *k == '^') round = *k++ == '~' ? 1.25f : 2.6f;
            else path.push_back({pen + (k[0] - '0') * g, o.y + .5f * weight * h + (k[1] - '0') * g}), k += 2;
        }
        flush();
        pen += .932f * h;
    }
    return out;
}

// Folded sheet seen in elevation. Creases run up the frame, so printed
// matter can be cut along them and laid exactly on each facet.
struct Sheet {
    struct Fold { float u0, u1, d0, d1; };
    std::vector<Fold> folds;
    Mat4 frame;
    std::function<float(float, float)> dent;

    Vec3 point(const Fold &f, float u, float v, float lift = 0) const {
        Vec3 n = normalize(Vec3{f.d0 - f.d1, 0, f.u1 - f.u0});
        float d = lerpf(f.d0, f.d1, (u - f.u0) / (f.u1 - f.u0)) + (dent ? dent(u, v) : 0);
        return frame.transform_point(Vec3{u, v, d} + n * lift);
    }
    static Sheet flat(const Mat4 &frame, float lo, float hi, float d = 0) { return {{{lo, hi, d, d}}, frame, {}}; }
    static Sheet trapezoid(const Mat4 &frame, float lo, float hi, float crest, float slope, float trough, float depth) {
        Sheet s{{}, frame, {}};
        float pitch = crest + 2 * slope + trough;
        int n = std::max(1, int((hi - lo - crest) / pitch));
        float u = lo, edge = .5f * (hi - lo - n * pitch + crest);
        auto fold = [&](float w, float a, float b) { s.folds.push_back({u, u + w, a, b}), u += w; };
        for (int i = 0; i < n; i++) {
            fold(i ? crest : edge, 0, 0);
            fold(slope, 0, -depth);
            fold(trough, -depth, -depth);
            fold(slope, -depth, 0);
        }
        fold(edge, 0, 0);
        return s;
    }
};

struct Rig {
    Mesh &mesh;
    MaterialId mat;
    PartId part;
    Mat4 frame{};
    float coarse = 1; // Stretches every sampling interval on distant copies.

    Rig in(const Mat4 &f) const { return {mesh, mat, part, frame * f, coarse}; }
    Rig of(MaterialId m) const { return {mesh, m, part, frame, coarse}; }
    Rig as(PartId p) const { return {mesh, mat, p, frame, coarse}; }
    void add(const Mesh &m, float tint = 0) const { append_mesh(mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0, float tint = 0) const {
        in(Mat4::translation(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(Vec3 a, Vec3 b, float r0, float r1, int n = 16, int rows = 1) const {
        auto f = Basis::from_normal(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r0, r1, length(b - a), n, rows, mat, part));
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 10, float pitch = .3f) const {
        drum(a, b, r, r, n, std::max(1, int(length(b - a) / (coarse * pitch))));
    }
    // Convex section swept from a to b. Stations along the run carry weathering.
    void bar(const Poly &s, Vec3 a, Vec3 b, Vec3 up = Z, float pitch = .12f, float tint = 0) const {
        Vec3 d = normalize(b - a), r = normalize(cross(up, d)), u = cross(d, r);
        int rows = std::max(1, int(std::ceil(length(b - a) / (coarse * pitch))));
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto put = [&](Vec2 q, float t, Vec3 n) {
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
        add(m, tint);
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
                uint32_t k = m.positions.size(), up = k + n + 1;
                m.positions.push_back(p[j] + o * r);
                m.normals.push_back(o);
                m.uvs.push_back({a * r, run});
                if (i < n && j + 1 < p.size())
                    m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
            }
        }
        add(m);
    }
    // Turned profile in (radius, height). Runs going up face outward.
    void turn(const Poly &s, int n, bool smooth = false, float from = 0, float to = kTwoPi) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto slope = [&](size_t j) { Vec2 d = s[j + 1] - s[j]; return Vec2{d.y, -d.x} / std::max(1e-9f, length(d)); };
        for (size_t j = 0; j + 1 < s.size(); j++) {
            Vec2 low = slope(j), high = low;
            if (smooth && j) low += slope(j - 1);
            if (smooth && j + 2 < s.size()) high += slope(j + 1);
            for (int e = 0; e < 2; e++)
                for (int i = 0; i <= n; i++) {
                    Vec2 q = s[j + e], w = e ? high : low;
                    float a = lerpf(from, to, float(i) / n), c = std::cos(a), v = std::sin(a);
                    uint32_t k = m.positions.size(), up = k + n + 1;
                    m.positions.push_back({q.x * c, q.x * v, q.y});
                    m.normals.push_back(normalize(Vec3{w.x * c, w.x * v, w.y}));
                    m.uvs.push_back({a, q.y});
                    if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
                }
        }
        add(m);
    }
    void skin(const Sheet &s, float v0, float v1, float du, float dv) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        du *= coarse, dv *= coarse;
        int rows = std::max(1, int(std::ceil((v1 - v0) / dv)));
        for (auto &f : s.folds) {
            int n = std::max(1, int(std::ceil((f.u1 - f.u0) / du)));
            uint32_t base = m.positions.size();
            for (int j = 0; j <= rows; j++)
                for (int i = 0; i <= n; i++) {
                    float u = lerpf(f.u0, f.u1, float(i) / n), v = lerpf(v0, v1, float(j) / rows);
                    m.positions.push_back(s.point(f, u, v));
                    m.uvs.push_back({u, v});
                    uint32_t k = base + j * (n + 1) + i, up = k + n + 1;
                    if (i < n && j < rows) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
                }
        }
        geom_ops::compute_normals(m);
        add(m);
    }
    // Paint, tape and film laid on a sheet. Bands limit how far a facet of
    // the print can stray from a dented panel, and carry its wear.
    void print(const Sheet &s, const std::vector<Poly> &art, float lift = .002f, float band = .06f) const {
        band *= coarse;
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (auto &shape : art) {
            Vec2 lo = shape[0], hi = lo;
            for (Vec2 p : shape) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
            }
            for (auto &f : s.folds) {
                if (f.u1 <= lo.x || f.u0 >= hi.x) continue;
                Poly strip = half_plane(half_plane(shape, {1, 0}, f.u1), {-1, 0}, -f.u0);
                int nu = std::max(1, int(std::ceil((f.u1 - f.u0) / band)));
                for (int c = 0; c < nu; c++) {
                    float a = lerpf(f.u0, f.u1, float(c) / nu), b = lerpf(f.u0, f.u1, float(c + 1) / nu);
                    if (b <= lo.x || a >= hi.x) continue;
                    Poly column = half_plane(half_plane(strip, {1, 0}, b), {-1, 0}, -a);
                    for (float v = std::floor(lo.y / band) * band; v < hi.y; v += band) {
                        Poly q = half_plane(half_plane(column, {0, 1}, v + band), {0, -1}, -v);
                        float area = 0;
                        for (size_t i = 0; i < q.size(); i++) area += q[i].x * q[(i + 1) % q.size()].y - q[i].y * q[(i + 1) % q.size()].x;
                        if (q.size() < 3 || area < 2e-7f) continue; // Rounding slivers along the cuts.
                        uint32_t k = m.positions.size();
                        for (Vec2 p : q) {
                            m.positions.push_back(s.point(f, p.x, p.y, lift));
                            m.uvs.push_back(p);
                        }
                        for (uint32_t i = 2; i < q.size(); i++) m.indices.insert(m.indices.end(), {k, k + i - 1, k + i});
                    }
                }
            }
        }
        if (m.empty()) return;
        geom_ops::compute_normals(m);
        add(m);
    }
};

// Pigment and how it fails in service.
struct Coat {
    Vec3 rgb;
    float nir;
    float rust = 0, dirt = 0, fade = 0;
    float runs = 1; // Weight of rust-stained rainwater below the scabs.
    float chip = 0; // Loss down to the substrate, starting from edges.
    Vec3 under{.2f, .19f, .165f};
};

struct Yard {
    AssetGeometry &out;
    Seed seed;
    EnvState env;
    float wear = saturate(.6f * env.weathering + .4f * env.age);
    Vec3 shift = Rng(seed.child("stain")).unit_sphere() * 47;
    std::map<MaterialId, Coat> coats;
    std::deque<Mesh> shop; // Rigs hold references while assemblies are in progress.
    std::map<std::string, uint32_t> stock;
    std::vector<InstanceGroup> placed;
    PartId stone = out.register_part("Loose aggregate", "ground.gravel");
    PartId weed = out.register_part("Volunteer grasses", "vegetation.grass");

    Yard(AssetGeometry &a, Seed s, const EnvState &e) : out(a), seed(s), env(e) {}

    MaterialId finish(const std::string &name, Coat c, float rough, float metal = 0, float gloss = 0,
                      B base = B::GalvanizedSteel) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.rgb, c.nir);
        m.roughness = rough;
        if (base == B::GalvanizedSteel) {
            m.metallic = metal;
            m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
            m.anisotropy = metal > .5f ? .3f : 0;
            m.coat_weight = gloss * (1 - .7f * wear);
            m.coat_roughness = .24f;
            m.thermal_emissivity = metal > .5f ? .3f : .9f;
            // Road film on black rubber and enamel stays close to black.
            m.weathering_tint = metal > .5f ? Vec3{.14f, .115f, .09f} : luminance(c.rgb) < .04f ? Vec3{.045f, .041f, .036f} : Vec3{.1f, .078f, .06f};
        }
        auto id = out.custom_materials.register_material(m);
        coats[id] = c;
        return id;
    }
    // Broom-finished paving. Lime mortar relief stands in for scoured paste
    // because the cast concrete finish grows moss on every horizontal face.
    MaterialId paste(const char *name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::CastConcrete));
        m.name = name;
        m.micro_detail = MicroDetailType::LimeMortar;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = .84f;
        m.bump_strength = .15f;
        m.bump_scale = 95;
        m.weathering_tint = {.115f, .1f, .082f};
        auto id = out.custom_materials.register_material(m);
        coats[id] = {rgb, nir};
        return id;
    }

    Rig group(const char *name, MaterialId mat, PartId part) {
        auto &m = shop.emplace_back();
        m.name = name;
        return {m, mat, part};
    }
    void place(uint32_t id, const Mat4 &xf, const InstanceState &st = {}) {
        if (placed.size() <= id) placed.resize(id + 1);
        placed[id].prototype_index = id;
        placed[id].add(xf, st);
    }
    template <class F> uint32_t item(const std::string &key, F make) {
        auto it = stock.find(key);
        if (it != stock.end()) return it->second;
        Prototype p;
        p.name = key;
        p.meshes.emplace_back().name = key;
        make(p);
        uint32_t id = out.add_prototype(std::move(p));
        stock[key] = id;
        return id;
    }

    Vec4 shade(const Coat &c, Vec3 p, Vec3 n, const SurfaceAttrs &a) const {
        Vec3 q = p + shift, rgb = c.rgb;
        float nir = c.nir, up = saturate(n.z), wall = 1 - std::abs(n.z);
        float broad = fbm(q * .83f, 3);
        float run = gradient_noise(q * Vec3{6.1f, 6.1f, .43f}) + .55f * gradient_noise(q * Vec3{17, 17, .9f});
        if (c.fade > 0) {
            float chalk = c.fade * wear * saturate(.3f + .55f * up + .8f * broad);
            rgb = lerp(rgb, Vec3(.6f * luminance(rgb) + .07f), .34f * chalk);
            nir = lerpf(nir, .36f, .3f * chalk);
        }
        if (c.chip > 0) {
            float flake = fbm(q * 5.1f, 4) + .3f * gradient_noise(q * 27) + .3f * saturate(a.curvature);
            float bare = smoothstep(.0f, .06f, flake - .52f + .46f * wear * c.chip);
            rgb = lerp(rgb, c.under, .93f * bare);
            nir = lerpf(nir, 1.12f * luminance(c.under), .93f * bare);
        }
        if (c.dirt > 0) {
            float splash = std::exp(-std::max(0.f, p.z) / .24f) * wall;
            float film = c.dirt * wear * saturate(.5f * wall * smoothstep(-.1f, .55f, run) + .55f * splash +
                                                  .5f * (1 - a.ao) + .5f * up * smoothstep(-.2f, .4f, broad));
            rgb = lerp(rgb, {.083f, .066f, .049f}, film);
            nir = lerpf(nir, .13f, film);
        }
        if (c.rust > 0) {
            float grain = fbm(q * 6.7f, 4), speck = fbm(q * 21, 3);
            float seat = .24f * saturate(a.curvature) + .13f * (1 - a.ao) + .16f * std::exp(-std::max(0.f, p.z) / .2f) +
                         .12f * up;
            float level = grain + .52f * broad + .3f * speck + seat - .61f + .42f * wear * c.rust;
            float scab = smoothstep(.0f, .075f, level), halo = smoothstep(-.11f, .02f, level);
            float tail = c.runs * wall * wear * c.rust * smoothstep(.08f, .5f, run + .55f * broad);
            // Neighbouring boxes and spreader arms drag along the outer ribs.
            float drag = gradient_noise(q * Vec3{.55f, .55f, 15}) + .4f * gradient_noise(q * Vec3{2.3f, 2.3f, 31});
            float scuff = wall * wear * c.rust * smoothstep(.0f, .16f, a.curvature) * smoothstep(.24f, .46f, drag + .3f * broad);
            rgb = lerp(rgb, rgb * .5f + Vec3{.13f, .1f, .085f}, .75f * scuff);
            Vec3 iron = lerp({.128f, .053f, .025f}, {.043f, .023f, .016f}, smoothstep(-.12f, .24f, speck + .4f * grain));
            rgb = lerp(rgb, rgb * .2f + Vec3{.118f, .05f, .021f}, saturate(.6f * halo * wear + .42f * tail));
            rgb = lerp(rgb, iron, .94f * scab);
            nir = lerpf(nir, .2f, std::max(scab, .4f * tail));
        }
        return Vec4(rgb, nir);
    }
    // Resolve every coating at the vertices once occlusion and edges are known.
    void season(Mesh &m) const {
        if (!m.vertex_albedo.empty()) return;
        m.vertex_albedo.assign(m.positions.size(), Vec4(.2f, .2f, .2f, .2f));
        std::vector<bool> done(m.positions.size());
        for (size_t f = 0; f < m.triangle_count(); f++) {
            MaterialId id = m.face_materials.empty() ? m.default_material : m.face_materials[f];
            auto it = coats.find(id);
            auto &stock = out.custom_materials.get(id).reflectance;
            Coat c = it != coats.end() ? it->second : Coat{stock.to_linear_srgb(), stock.nir_850nm()};
            for (int k = 0; k < 3; k++) {
                uint32_t v = m.indices[3 * f + k];
                if (done[v]) continue;
                done[v] = true;
                m.vertex_albedo[v] = shade(c, m.positions[v], m.normals[v], m.attrs[v]);
            }
        }
    }

    // Slab cast in bays, with sawn joints and an arrissed edge below grade.
    // The callback paints traffic and spills over the bare paste.
    template <class F>
    void slab(MaterialId mat, PartId part, Vec2 lo, Vec2 hi, float step, float depth, const char *name, F stain) {
        Mesh m;
        m.name = name;
        m.default_material = mat;
        m.default_part = part;
        int nx = std::ceil((hi.x - lo.x) / step), ny = std::ceil((hi.y - lo.y) / step), w = nx + 3;
        Coat c = coats.at(mat);
        for (int j = -1; j <= ny + 1; j++)
            for (int i = -1; i <= nx + 1; i++) {
                bool skirt = i < 0 || j < 0 || i > nx || j > ny;
                Vec3 p{lerpf(lo.x, hi.x, saturate(float(i) / nx)), lerpf(lo.y, hi.y, saturate(float(j) / ny)), 0};
                float rim = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
                float chip = smoothstep(.02f, 0, rim) * (.004f + .022f * saturate(.2f + fbm(p * 3.1f + shift, 3)));
                p.z = skirt ? -depth : -chip;
                Vec4 tone = Vec4(c.rgb, c.nir) * (1 + .42f * fbm(p * .7f + shift, 5) + .2f * gradient_noise(p * 5 + shift));
                SurfaceAttrs a;
                a.moisture = .75f * env.moisture * smoothstep(.12f, .42f, fbm(p * .45f + shift * 1.7f, 3) + .3f * env.moisture);
                stain(p, tone, a);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                m.vertex_albedo.push_back(tone);
                m.attrs.push_back(a);
                uint32_t k = m.positions.size() - 1;
                if (i <= nx && j <= ny) m.indices.insert(m.indices.end(), {k, k + 1, k + w + 1, k, k + w + 1, k + w});
            }
        geom_ops::compute_normals(m);
        shop.push_back(std::move(m));
    }

    // Broken edge of the hardstanding: spilled stone and weeds rooted in it.
    void verge(Vec2 lo, Vec2 hi, float z, float density = 1) {
        for (int i = 0; i < 4; i++) {
            item("Aggregate " + std::to_string(i), [&](Prototype &p) {
                RockOptions o;
                o.subdivisions = 1;
                o.part = stone;
                o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
                p.meshes[0] = geom_ops::make_displaced_rock(seed.child("aggregate", i), Vec3(1), o);
            });
            item("Tuft " + std::to_string(i), [&](Prototype &p) {
                p.meshes.clear();
                p.curves.resize(2);
                for (int k = 0; k < 2; k++) {
                    p.curves[k].part = weed;
                    p.curves[k].material = mat_id(k ? B::LiveGrass : B::DryGrass);
                }
                float green = saturate(.1f + .5f * env.moisture + .45f * std::sin(kPi * env.season));
                for (int b = 0; b < 46; b++) {
                    Rng r(seed.child("tuft", i).child(b));
                    Vec2 d = r.disk();
                    float h = r.range(.09f, .34f), w = r.range(.0013f, .003f), tone = r.range(-.8f, .7f);
                    bool live = r.chance(green);
                    Vec3 lean{d.x, d.y, 0}, root = lean * .05f - Z * .02f, tip = root + (lean * .7f + Z) * h;
                    p.curves[live].add_strand({root, root + lean * (.18f * h) + Z * (.55f * h), tip}, {w, .8f * w, .0002f}, tone);
                }
            });
        }
        float per = 2 * (hi.x - lo.x + hi.y - lo.y);
        for (int i = 0; i < int(per * 95 * density); i++) {
            Rng r(seed.child("verge", i));
            float s = r.uniform() * per, off = std::min(.62f, std::abs(r.normal(0, .26f))) - .05f, w = hi.x - lo.x, h = hi.y - lo.y;
            Vec3 p = s < w           ? Vec3{lo.x + s, lo.y - off, 0}
                     : s < 2 * w     ? Vec3{lo.x + s - w, hi.y + off, 0}
                     : s < 2 * w + h ? Vec3{lo.x - off, lo.y + s - 2 * w, 0}
                                     : Vec3{hi.x + off, lo.y + s - 2 * w - h, 0};
            bool grass = r.chance(.035f) && off > .015f;
            float patch = gradient_noise(p * 1.1f + shift), yaw = r.uniform() * kTwoPi, keep = r.uniform();
            float size = grass ? r.range(.35f, 1.1f) : .006f + .03f * std::pow(r.uniform(), 3.f);
            float tone = r.range(.55f, 1.1f);
            int kind = r.range_int(0, 3);
            if (keep > .55f + patch || (grass && env.burn_severity > .5f)) continue;
            p.z = off < 0 ? .3f * size : z;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            place(stock.at((grass ? "Tuft " : "Aggregate ") + std::to_string(kind)),
                  Mat4::translation(p) * Mat4::rotation_z(yaw) *
                      Mat4::scale(grass ? Vec3(size) : Vec3{size, .8f * size, .55f * size}), st);
        }
    }

    void grade(Vec2 lo, Vec2 hi, float z, MaterialId ground) {
        CutoutVolume pad;
        pad.center = {(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, 0};
        pad.half_extents = {(hi.x - lo.x) * .5f, (hi.y - lo.y) * .5f, 1};
        pad.target_z = z;
        pad.blend_width = 3;
        pad.surface_material = ground;
        out.cutouts.push_back(pad);
    }

    void finalize() {
        for (auto &m : shop)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        for (auto &g : placed)
            if (g.count()) out.instances.push_back(std::move(g));
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .6f;
        geom_ops::populate_surface_attrs(out, bake);
        auto pack = [&](Mesh &m) {
            season(m);
            m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit(), m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
        };
        for (auto &m : out.meshes) pack(m);
        for (auto &p : out.prototypes)
            for (auto &m : p.meshes) pack(m);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

// ISO 1161 corner fitting, 178 x 162 x 118 mm, with an oval aperture in each
// face. The chamfered shell keeps its edges and loses its flat faces.
void casting(const Rig &a, Vec3 c, MaterialId hollow) {
    constexpr Vec3 h{.081f, .089f, .059f};
    Mesh body = geom_ops::make_beveled_box(h, .007f, a.mat, a.part), shell = body;
    shell.indices.clear();
    shell.face_materials.clear();
    shell.face_parts.clear();
    for (size_t f = 0; f < body.triangle_count(); f++) {
        auto *t = &body.indices[3 * f];
        Vec3 n = abs_v(normalize(cross(body.positions[t[1]] - body.positions[t[0]], body.positions[t[2]] - body.positions[t[0]])));
        if (max_component(n) < .999f) shell.indices.insert(shell.indices.end(), {t[0], t[1], t[2]});
    }
    Rig r = a.in(Mat4::translation(c));
    r.add(shell);
    for (int axis = 0; axis < 3; axis++)
        for (float s : ends) {
            Vec3 n = (axis == 0 ? X : axis == 1 ? Y : Z) * s;
            Mat4 f = axis == 2 ? Mat4::from_basis(Y, X * -s, n, n * h.z) : elevation(n * h[axis], n);
            Vec2 e = axis == 0 ? Vec2{h.y, h.z} : axis == 1 ? Vec2{h.x, h.z} : Vec2{h.y, h.x};
            Vec2 o = axis == 2 ? Vec2{.062f, .0318f} : axis == 0 ? Vec2{.0395f, .0255f} : Vec2{.0315f, .0255f};
            e = e - Vec2(.007f);
            Mesh face, core;
            face.default_part = core.default_part = a.part;
            face.default_material = a.mat;
            core.default_material = hollow;
            constexpr int n8 = 10, count = 4 * n8;
            auto edge = [&](int i, float k) {
                int side = i / n8 % 4;
                float t = 2.f * (i % n8) / n8 - 1;
                Vec2 q = side == 0 ? Vec2{t, -1} : side == 1 ? Vec2{1, t} : side == 2 ? Vec2{-t, 1} : Vec2{-1, -t};
                if (k == 0) return Vec2{q.x * e.x, q.y * e.y};
                float m = std::pow(std::pow(std::abs(q.x), 3.4f) + std::pow(std::abs(q.y), 3.4f), -1 / 3.4f);
                return Vec2{q.x * m * o.x, q.y * m * o.y};
            };
            for (int i = 0; i <= count; i++) {
                Vec2 p = edge(i, 0), q = edge(i, 1);
                face.positions.insert(face.positions.end(), {{p.x, p.y, 0}, {q.x, q.y, 0}, {q.x, q.y, 0}, {q.x, q.y, -.028f}});
                core.positions.push_back({1.02f * q.x, 1.02f * q.y, -.0275f});
                if (i == count) break;
                uint32_t k = 4 * i;
                for (uint32_t b : {k, k + 2}) face.indices.insert(face.indices.end(), {b, b + 4, b + 5, b, b + 5, b + 1});
                if (i > 1) core.indices.insert(core.indices.end(), {0u, uint32_t(i - 1), uint32_t(i)});
            }
            geom_ops::compute_normals(face);
            r.in(f).add(face);
            r.in(f).add(core);
        }
}

// Check digit of an ISO 6346 owner code and serial number.
int check_digit(const std::string &code) {
    int sum = 0;
    for (size_t i = 0; i < code.size(); i++) {
        int v = code[i] - '0';
        if (code[i] >= 'A') {
            v = 10;
            for (char c = 'A'; c < code[i]; c++) v += v % 11 == 10 ? 2 : 1;
        }
        sum += v << i;
    }
    return sum % 11 % 10;
}

// Twenty foot portable tank to ISO 1496-3, discharge end at +Y.
struct TankContainer {
    static constexpr float L = 6.058f, W = 2.438f, H = 2.591f, R = 1.1f, axis = 1.335f, shell = 2.42f;
    Yard &yard;
    AssetGeometry &out;
    float wear;
    PartId barrel, frame, walk, hatch, valve, ladder, marks, pad;
    MaterialId skin, paint, alloy, bright, hollow, rubber, white, black, orange, red, brass, ink;
    std::string operator_name;

    TankContainer(Yard &y, const AssetParams &p) : yard(y), out(y.out), wear(y.wear) {
        auto part = [&](const char *n, const char *c) { return out.register_part(n, c); };
        barrel = part("Insulated stainless barrel", "container.tank");
        frame = part("ISO frame and corner castings", "container.frame");
        walk = part("Perforated top walkway", "container.walkway");
        hatch = part("Manlid spill box and relief valve", "container.manlid");
        valve = part("Bottom discharge assembly", "container.valve");
        ladder = part("Rear access ladder", "container.ladder");
        marks = part("Placards and identification", "container.marking");
        pad = part("Cast concrete hardstanding", "ground.concrete_pad");
        const std::map<std::string, Coat> liveries = {
            {"blue", {{.012f, .047f, .15f}, .1f, .85f, .7f, .35f, .2f}}, {"red", {{.17f, .019f, .013f}, .32f, .9f, .7f, .35f, .2f}},
            {"green", {{.014f, .07f, .038f}, .16f, .85f, .7f, .35f, .2f}}, {"white", {{.46f, .455f, .43f}, .48f, .85f, 1, .2f, .3f}},
            {"grey", {{.12f, .125f, .125f}, .15f, .85f, .7f, .3f, .3f}}};
        auto it = liveries.find(p.get_string("color", "blue"));
        paint = y.finish("frame_enamel", it == liveries.end() ? liveries.at("blue") : it->second, .44f, 0, .2f);
        auto steel = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        steel.name = "brushed_304_cladding";
        steel.reflectance = Spectrum12::from_rgb_and_nir({.53f, .525f, .505f}, .6f);
        steel.metallic = .93f;
        steel.roughness = .27f + .1f * wear;
        steel.anisotropy = .5f;
        steel.bump_strength = .012f;
        steel.bump_scale = 40;
        steel.micro_detail = MicroDetailType::WaterRipple;
        steel.weathering_tint = {.2f, .18f, .15f};
        steel.thermal_emissivity = .22f;
        steel.density_kg_m3 = 7930;
        skin = out.custom_materials.register_material(steel);
        alloy = y.finish("mill_aluminium", {{.42f, .425f, .425f}, .44f, 0, .7f}, .42f, .85f);
        bright = y.finish("polished_316", {{.5f, .495f, .475f}, .57f, 0, .45f}, .22f, .93f);
        hollow = y.finish("casting_cavity", {{.016f, .012f, .01f}, .02f}, .9f);
        rubber = y.finish("ptfe_gasket_black", {{.02f, .02f, .02f}, .03f, 0, .4f}, .7f);
        white = y.finish("placard_white", {{.62f, .615f, .59f}, .6f, 0, .6f}, .4f, 0, .2f);
        black = y.finish("marking_black", {{.02f, .02f, .021f}, .03f}, .5f);
        orange = y.finish("un_panel_orange", {{.62f, .15f, .008f}, .6f, 0, .5f, .4f}, .4f, 0, .2f);
        red = y.finish("class_three_red", {{.5f, .024f, .016f}, .55f, 0, .5f, .4f}, .4f, 0, .2f);
        brass = y.finish("valve_brass", {{.42f, .29f, .11f}, .5f, 0, .5f}, .36f, .85f);
        ink = y.finish("barrel_blue_vinyl", {{.013f, .043f, .12f}, .09f, 0, .3f, .5f, 1, .35f, {.42f, .41f, .39f}}, .42f, 0, .2f);
        operator_name = p.get_string("operator", "HALDEN BULK");
        for (char &c : operator_name) c = char(std::toupper(static_cast<unsigned char>(c)));
        operator_name.resize(std::min<size_t>(operator_name.size(), 14));
    }

    // Height of the barrel crown below a point off the centreline.
    static float crown(float x) { return axis + std::sqrt(R * R - x * x); }

    void vessel() {
        // Cladding rolled in five strakes. Oil-canning between the bands is
        // what breaks up the reflection of the yard on a real insulated tank.
        Mesh m;
        m.name = "Insulation cladding";
        m.default_material = skin;
        m.default_part = barrel;
        constexpr int around = 144;
        std::vector<float> run;
        for (int i = 0; i <= 5; i++) {
            float y = lerpf(-shell, shell, i / 5.f);
            for (float d : {-.036f, -.03f, -.012f, 0.f, .012f, .03f, .036f})
                if (std::abs(y + d) <= shell + 1e-4f) run.push_back(y + d);
            if (i < 5) for (int k = 1; k < 15; k++) run.push_back(y + .036f + (2 * shell / 5 - .072f) * k / 15);
        }
        Vec3 shift = yard.shift;
        for (size_t j = 0; j < run.size(); j++)
            for (int i = 0; i <= around; i++) {
                float a = kTwoPi * (i % around) / around, y = run[j], u = (y + shell) / (2 * shell / 5);
                float seam = std::abs(u - std::round(u)) * 2 * shell / 5, edge = smoothstep(.04f, .3f, seam);
                float bead = .0055f * smoothstep(.034f, .026f, seam) - .003f * smoothstep(.009f, .0f, seam);
                Vec3 n{std::sin(a), 0, std::cos(a)}, q = n * 2.1f + Y * y + shift;
                float can = .0045f * edge * gradient_noise(q * Vec3{.9f, 1.5f, .9f}) + .0011f * gradient_noise(q * 3.7f);
                Vec3 p = n * (R + bead + can) + Vec3{0, y, axis};
                m.positions.push_back(p);
                m.uvs.push_back({a, y});
                // Rain scale below the belt, dust above it, and dried product
                // that ran from the spill box drains.
                float side = std::abs(n.x), low = saturate(-n.z), top = saturate(n.z);
                float streak = gradient_noise(Vec3{y * 8.5f, 0, a * .35f} + shift) + .5f * gradient_noise(Vec3{y * 23, 1, a * .8f} + shift);
                float mist = fbm(q * 1.4f, 4);
                float film = wear * saturate(.32f * smoothstep(-.05f, .5f, streak) * side + .5f * low * (.6f + mist) + .38f * smoothstep(.55f, 1, top) * (.6f + mist) + .5f * std::exp(-seam / .03f) * (.35f + streak));
                float spill = std::exp(-std::pow((y - (n.x > 0 ? .16f : -.22f) - .05f * std::sin(a * 5)) / (.11f + .05f * side), 2.f)) * smoothstep(.97f, .8f, top) * saturate(.62f + 1.3f * streak + .6f * mist);
                Vec3 c = lerp(Vec3{.53f, .525f, .505f} * (1 + .1f * mist), {.2f, .178f, .145f}, .72f * film);
                c = lerp(c, {.115f, .078f, .045f}, .78f * wear * spill);
                m.vertex_albedo.push_back(Vec4(c, lerpf(.6f, .2f, saturate(film + .7f * spill))));
                SurfaceAttrs s;
                s.wear = .5f * film + .6f * wear * spill;
                m.attrs.push_back(s);
                uint32_t k = j * (around + 1) + i;
                if (i < around && j + 1 < run.size()) m.indices.insert(m.indices.end(), {k, k + around + 1, k + around + 2, k, k + around + 2, k + 1});
            }
        geom_ops::compute_normals(m);
        for (size_t j = 0; j < run.size(); j++) {
            Vec3 &a = m.normals[j * (around + 1)], &b = m.normals[j * (around + 1) + around];
            a = b = normalize(a + b);
        }
        yard.shop.push_back(std::move(m));

        Rig r = yard.group("Heads and skirts", bright, barrel);
        for (float s : ends) {
            Rig h = r.in(Mat4::translation({0, s * shell, axis}) * Mat4::rotation_x(s > 0 ? -kHalfPi : kHalfPi));
            Poly dish;
            for (int i = 0; i <= 14; i++) {
                float t = i / 14.f * kHalfPi;
                dish.push_back({(R + .001f) * std::pow(std::cos(t), .62f), .37f * std::sin(t)});
            }
            dish.back().x = 0;
            h.turn(dish, 96, true);
            // Knuckle band, then the skirt that ties the vessel to the frame.
            h.turn({{R + .001f, -.03f}, {R + .008f, -.026f}, {R + .008f, .03f}, {R - .004f, .036f}}, 96);
            // The discharge end is cut away below for the outlet box.
            float cut = s > 0 ? .56f : 0;
            h.of(paint).as(frame).turn({{.88f, .56f}, {.88f, .16f}, {.92f, .16f}, {.92f, .56f}, {.88f, .56f}}, 72, false, kHalfPi + cut, kHalfPi + kTwoPi - cut);
            for (int i = 0; i < 12; i++) {
                float a = kTwoPi * (i + .5f) / 12;
                h.bar(rect(-.012f, -.0012f, .012f, .0012f), Vec3{.95f * std::cos(a), .95f * std::sin(a), .215f}, Vec3{1.07f * std::cos(a), 1.07f * std::sin(a), .1f}, Vec3{std::cos(a), std::sin(a), 1}, .1f);
            }
        }
        // Pop rivets along the lap low on both flanks.
        uint32_t rivet = yard.item("Pop rivet", [&](Prototype &p) {
            Rig{p.meshes[0], bright, barrel}.turn({{.006f, 0}, {.005f, .0022f}, {0, .003f}}, 8, true);
        });
        for (float s : ends)
            for (float y = -shell + .06f; y < shell; y += .085f) {
                Vec3 n = normalize(Vec3{s * .86f, 0, -.51f});
                Basis f = Basis::from_normal(n);
                yard.place(rivet, Mat4::from_basis(f.tangent, f.bitangent, f.normal, n * (R + .003f) + Vec3{0, y, axis}));
            }
    }

    void structure() {
        Rig r = yard.group("ISO frame", paint, frame);
        r.coarse = .42f; // Resolve scabs along the narrow members.
        constexpr float px = .5f * W - .081f, py = .5f * L - .089f;
        for (float x : ends)
            for (float y : ends) {
                for (float z : {.059f, H - .059f}) casting(r, {x * px, y * py, z}, hollow);
                r.bar(tubing(.132f, .132f, .014f), {x * px, y * py, .112f}, {x * px, y * py, H - .112f}, Y, .07f);
            }
        for (float y : ends) {
            for (float z : {.085f, H - .07f}) r.bar(tubing(.12f, z < 1 ? .15f : .11f, .013f), {-px + .07f, y * py, z}, {px - .07f, y * py, z}, Z, .08f);
            // Corner diagonals carry racking load round the skirt, with
            // gussets welded into the angle behind them.
            for (float x : ends)
                for (float e : ends) {
                    float cz = e > 0 ? H - .11f : .15f;
                    Vec3 a{x * (px - .05f), y * py, cz - e * .66f}, b{x * (px - .7f), y * py, cz - e * .01f};
                    r.bar(tubing(.085f, .085f, .009f), a, b, Y, .07f);
                    Vec3 g{x * (px - .066f), y * (py - .01f), cz};
                    Poly tri = x * e * y > 0 ? Poly{{0, 0}, {.2f, 0}, {0, .2f}} : Poly{{0, 0}, {0, .2f}, {.2f, 0}};
                    Mesh web;
                    web.default_material = paint;
                    web.default_part = frame;
                    web.double_sided = true;
                    for (Vec2 q : tri) web.positions.push_back(g + Vec3{-x * q.x, 0, -e * q.y});
                    web.indices = {0, 1, 2};
                    geom_ops::compute_normals(web);
                    r.add(web);
                }
        }
        // Side rails with intermediate saddles and tie struts to the barrel.
        for (float x : ends) {
            r.bar(tubing(.085f, .12f, .011f), {x * (px + .032f), -py + .07f, .09f}, {x * (px + .032f), py - .07f, .09f}, Z, .08f);
            r.bar(tubing(.06f, .07f, .008f), {x * (px + .044f), -py + .07f, H - .05f}, {x * (px + .044f), py - .07f, H - .05f}, Z, .08f);
            for (float y : {-1.45f, 1.45f}) {
                r.bar(tubing(.09f, .07f, .008f), {x * px, y, .13f}, {x * .62f, y, axis - std::sqrt(R * R - .62f * .62f) - .01f}, Y, .08f);
                r.box({x * .6f, y, axis - std::sqrt(R * R - .36f) - .012f}, {.3f, .16f, .02f}, .003f);
            }
            for (float y : ends) r.bar(tubing(.07f, .07f, .008f), {x * (px + .03f), y * (py - .78f), .13f}, {x * px, y * (py - .05f), .92f}, X, .07f);
        }
        for (float y : {-1.45f, 1.45f}) r.bar(tubing(.1f, .09f, .009f), {-px, y, .085f}, {px, y, .085f}, Z, .08f);
    }

    // Two aluminium planks flank the spill box and join at the ladder head.
    void catwalk() {
        constexpr float deck = 2.545f, pitch = .0445f;
        uint32_t tile = yard.item("Perforated plank", [&](Prototype &p) {
            Mesh m;
            m.default_material = alloy;
            m.default_part = walk;
            for (int i = 0; i < 9; i++)
                for (int j = 0; j < 6; j++) {
                    Vec3 c{(i - 4) * pitch, (j - 2.5f) * pitch, 0};
                    bool large = (i + j) % 2;
                    float r = large ? .0145f : .0075f;
                    uint32_t k = m.positions.size();
                    for (int a = 0; a <= 12; a++) {
                        float t = kTwoPi * a / 12, x = std::cos(t), y = std::sin(t), e = .5f * pitch / std::max(std::abs(x), std::abs(y));
                        m.positions.push_back(c + Vec3{x * e, y * e, 0});
                        m.positions.push_back(c + Vec3{x * r * 1.25f, y * r * 1.25f, 0});
                        m.positions.push_back(c + Vec3{x * r, y * r, large ? -.004f : .0035f});
                        if (a < 12)
                            for (uint32_t b : {0u, 1u}) m.indices.insert(m.indices.end(), {k + 3 * a + b, k + 3 * a + b + 3, k + 3 * a + b + 4, k + 3 * a + b, k + 3 * a + b + 4, k + 3 * a + b + 1});
                    }
                }
            geom_ops::compute_normals(m);
            p.meshes[0] = std::move(m);
        });
        Rig r = yard.group("Walkway framing", alloy, walk);
        auto plank = [&](Vec3 a, Vec3 b) {
            Vec3 d = normalize(b - a), n{-d.y, d.x, 0};
            float len = length(b - a);
            int count = std::max(1, int(std::round(len / (6 * pitch))));
            float stretch = len / count / (6 * pitch);
            for (int i = 0; i < count; i++) {
                float tone = .9f + .2f * hash_float(uint32_t(i + 100 * (a.x + 2)));
                InstanceState st;
                st.tint_scale = Vec3(tone);
                yard.place(tile, Mat4::from_basis(-n, d, Z, lerp(a, b, (i + .5f) / count)) * Mat4::scale({1, stretch, 1}), st);
            }
            for (float s : ends) r.bar(rect(-.003f, -.036f, .003f, .003f), a + n * (s * 4.5f * pitch), b + n * (s * 4.5f * pitch), Z, .1f);
        };
        for (float s : ends) {
            float x = s * .56f;
            plank({x, -2.72f, deck}, {x, 2.72f, deck});
            for (float y = -2.3f; y < 2.5f; y += .92f) {
                for (float e : ends) {
                    float q = x + e * .17f;
                    r.bar(rect(-.02f, -.004f, .02f, .004f), {q, y, crown(q) + .004f}, {q, y, deck - .03f}, Y, .1f);
                }
                r.bar(rect(-.02f, -.004f, .02f, .004f), {x - .2f, y, deck - .034f}, {x + .2f, y, deck - .034f}, Z, .1f);
            }
        }
        for (float y : {-2.5f, 2.5f}) plank({-.36f, y, deck}, {.36f, y, deck});
    }

    void manway() {
        Rig r = yard.group("Spill box", bright, hatch);
        constexpr float hx = .33f, y0 = -.82f, y1 = .82f, rim = 2.575f;
        for (float s : ends) {
            r.bar(rect(-.0025f, -.115f, .0025f, .115f), {s * hx, y0, rim - .115f}, {s * hx, y1, rim - .115f}, Z, .08f);
            r.bar(rect(-.0025f, -.1f, .0025f, .1f), {-hx, s * y1, rim - .1f}, {hx, s * y1, rim - .1f}, Z, .08f);
            r.bar(rect(-.014f, -.002f, .014f, .002f), {s * hx, y0, rim}, {s * hx, y1, rim}, Z, .1f);
            r.bar(rect(-.014f, -.002f, .014f, .002f), {-hx, s * y1, rim}, {hx, s * y1, rim}, Z, .1f);
            // Drain hoses run from the box corners to below the belt.
            Path hose{{s * .31f, .16f * s, 2.42f}};
            for (int i = 0; i <= 14; i++) {
                float a = .33f + 1.75f * i / 14;
                hose.push_back({s * (R + .022f) * std::sin(a), s * (.16f + .03f * std::sin(a * 3)), axis + (R + .022f) * std::cos(a)});
            }
            r.of(rubber).pipe(hose, .013f, 8);
        }
        // Manlid: neck, compression ring, dished cover and eight swing bolts.
        Rig lid = r.in(at(0, -.2f, 0));
        lid.turn({{.25f, 2.4f}, {.25f, 2.475f}, {.285f, 2.478f}, {.285f, 2.494f}, {.25f, 2.496f}}, 48);
        lid.of(rubber).turn({{.262f, 2.494f}, {.262f, 2.503f}, {.2f, 2.503f}}, 48);
        lid.turn({{.255f, 2.503f}, {.255f, 2.52f}, {.235f, 2.526f}, {.2f, 2.527f}, {.13f, 2.541f}, {.05f, 2.549f}, {0, 2.55f}}, 48, true);
        for (int i = 0; i < 8; i++) {
            float a = kTwoPi * (i + .5f) / 8, c = std::cos(a), s = std::sin(a);
            Vec3 o{.278f * c, .278f * s, 0}, t{-s, c, 0};
            for (float e : ends) lid.box(o + t * (.014f * e) + Z * 2.512f, {.012f, .012f, .045f}, .002f);
            lid.rod(o + Z * 2.47f, o + Z * 2.563f, .008f, 8);
            lid.of(brass).drum(o + Z * 2.53f, o + Z * 2.548f, .017f, .015f, 6);
            for (float e : ends) lid.of(brass).rod(o + Z * 2.54f, o + t * (.045f * e) + Z * 2.556f, .006f, 6);
        }
        lid.rod({-.09f, .295f, 2.525f}, {.09f, .295f, 2.525f}, .012f, 10);
        for (float e : ends) lid.box({.055f * e, .265f, 2.525f}, {.022f, .08f, .018f}, .004f);
        lid.pipe({{-.06f, -.12f, 2.535f}, {-.06f, -.12f, 2.565f}, {.06f, -.12f, 2.565f}, {.06f, -.12f, 2.535f}}, .007f, 8);

        // Spring relief valve on a studded pad, with flame gauze under its hood.
        auto pad_eye = [&](float x, float y, float radius, int bolts) {
            Rig f = r.in(at(x, y, 0));
            float z = crown(x);
            f.turn({{radius, z - .02f}, {radius, z + .022f}, {0, z + .022f}}, 32);
            for (int i = 0; i < bolts; i++) {
                float a = kTwoPi * i / bolts;
                Vec3 o{.8f * radius * std::cos(a), .8f * radius * std::sin(a), z + .02f};
                f.rod(o, o + Z * .02f, .0055f, 8);
                f.drum(o, o + Z * .011f, .01f, .01f, 6);
            }
            return f;
        };
        Rig srv = pad_eye(.12f, .36f, .092f, 8);
        srv.turn({{.056f, 2.44f}, {.056f, 2.478f}, {.074f, 2.484f}, {.074f, 2.5f}}, 28);
        srv.of(brass).turn({{.06f, 2.5f}, {.06f, 2.545f}}, 28);
        srv.turn({{.0f, 2.545f}, {.082f, 2.542f}, {.084f, 2.552f}, {.05f, 2.572f}, {.0f, 2.578f}}, 28, true);
        for (int i = 0; i < 6; i++) srv.rod({.069f * std::cos(i * 1.047f), .069f * std::sin(i * 1.047f), 2.49f}, {.069f * std::cos(i * 1.047f), .069f * std::sin(i * 1.047f), 2.546f}, .004f, 6);
        // Airline ball valve with gauge, and a blanked top discharge flange.
        Rig air = pad_eye(-.15f, .34f, .07f, 6);
        air.of(brass).rod({0, 0, 2.43f}, {0, 0, 2.53f}, .021f, 14);
        air.of(brass).box({0, 0, 2.485f}, {.055f, .055f, .05f}, .01f);
        air.of(red).box({.055f, .0f, 2.515f}, {.13f, .018f, .006f}, .002f);
        air.of(brass).drum({0, 0, 2.53f}, {0, 0, 2.556f}, .028f, .026f, 8);
        air.rod({0, 0, 2.46f}, {-.05f, .07f, 2.47f}, .008f, 8);
        air.of(black).drum({-.05f, .07f, 2.47f}, {-.05f, .07f, 2.5f}, .034f, .034f, 24);
        air.of(white).drum({-.05f, .07f, 2.5f}, {-.05f, .07f, 2.502f}, .03f, .03f, 24);
        Rig blank = pad_eye(-.02f, .62f, .1f, 8);
        blank.turn({{.096f, 2.455f}, {.096f, 2.475f}, {0, 2.475f}}, 32);
    }

    void discharge() {
        // Sump under the discharge end, elbowed into a guarded outlet box.
        Rig r = yard.group("Discharge valve box", bright, valve);
        constexpr float y = 2.62f, z = .36f;
        r.pipe({{0, 2.05f, .32f}, {0, 2.2f, .26f}, {0, 2.32f, .3f}, {0, 2.45f, z}, {0, 2.6f, z}}, .05f, 20);
        for (float s : ends) r.box({s * .27f, y + .1f, z + .02f}, {.005f, .5f, .42f}, .001f);
        r.box({0, y + .1f, z + .23f}, {.545f, .5f, .005f}, .001f);
        r.box({0, y - .15f, z + .02f}, {.54f, .005f, .42f}, .001f);
        // The spray door is pinned open above the outlet.
        r.in(at(0, y + .35f, z + .23f) * Mat4::rotation_x(.5f)).box({0, .12f, .004f}, {.54f, .25f, .004f}, .001f);
        for (float s : ends) r.rod({s * .2f, y + .33f, z + .232f}, {s * .12f, y + .33f, z + .232f}, .008f, 8);
        auto flange = [&](float at_y, float radius) {
            r.drum({0, at_y, z}, {0, at_y + .02f, z}, radius, radius, 32);
            for (int i = 0; i < 8; i++) {
                float a = kTwoPi * (i + .5f) / 8;
                Vec3 o{.8f * radius * std::cos(a), at_y, z + .8f * radius * std::sin(a)};
                r.rod(o - Y * .012f, o + Y * .034f, .006f, 8);
                for (float e : {-.01f, .021f}) r.drum(o + Y * e, o + Y * (e + .01f), .011f, .011f, 6);
            }
        };
        flange(y, .1f);
        flange(y + .024f, .1f);
        r.drum({0, y + .044f, z}, {0, y + .115f, z}, .078f, .078f, 32);
        flange(y + .115f, .1f);
        // Lever, neck, threaded cap and its keeper chain.
        r.rod({0, y + .08f, z}, {0, y + .08f, z + .13f}, .012f, 10);
        r.of(red).bar(tubing(.028f, .009f, .002f), {-.02f, y + .08f, z + .13f}, {.2f, y + .1f, z + .145f}, Z, .06f);
        r.drum({0, y + .135f, z}, {0, y + .2f, z}, .043f, .043f, 28);
        r.of(brass).drum({0, y + .19f, z}, {0, y + .235f, z}, .056f, .053f, 28);
        for (int i = 0; i < 4; i++) {
            float a = kHalfPi * i + .4f;
            r.of(brass).box({.058f * std::cos(a), y + .212f, z + .058f * std::sin(a)}, {.018f, .036f, .018f}, .003f);
        }
        r.pipe({{.05f, y + .22f, z - .02f}, {.1f, y + .24f, z - .12f}, {.17f, y + .2f, z - .14f}, {.235f, y + .16f, z - .04f}, {.265f, y + .16f, z + .04f}}, .0035f, 6);
        // Emergency close cable led to the ladder stile.
        r.of(black).pipe({{-.1f, y - .1f, z + .1f}, {-.45f, y + .1f, z + .06f}, {-.8f, 2.92f, .52f}, {-1.05f, 2.93f, .9f}}, .006f, 6);
        // Steam heating connections beside it.
        for (float x : {.46f, .6f}) {
            r.pipe({{x, 2.3f, .42f}, {x, 2.62f, .34f}, {x, 2.86f, .34f}}, .021f, 12);
            r.of(brass).drum({x, 2.85f, .34f}, {x, 2.9f, .34f}, .031f, .029f, 6);
        }
        // Dial thermometer in the head and a document tube on the skirt.
        Rig dial = r.in(elevation({.02f, 2.745f, 1.5f}, Y));
        dial.drum({0, 0, -.1f}, {0, 0, .045f}, .068f, .068f, 32);
        dial.of(white).drum({0, 0, .045f}, {0, 0, .047f}, .06f, .06f, 32);
        dial.of(black).box({.012f, .014f, .0485f}, {.006f, .05f, .002f});
        r.of(white).as(marks).rod({-.42f, 3.0f, .24f}, {-.12f, 3.0f, .24f}, .045f, 20);
        for (float x : {-.43f, -.12f}) r.of(black).rod({x, 3.0f, .24f}, {x + .02f, 3.0f, .24f}, .049f, 20);
    }

    void climb() {
        Rig r = yard.group("Access ladder", alloy, ladder);
        // Hung on the discharge face, left clear of the outlet box.
        constexpr float y = 3.0f, c = -.72f, half = .19f;
        for (float s : ends) {
            r.bar(tubing(.045f, .022f, .004f), {c + s * half, y, .18f}, {c + s * half, y, H - .03f}, Y, .09f);
            for (float z : {.2f, H - .12f}) r.of(paint).box({c + s * half, y - .025f, z}, {.06f, .05f, .07f}, .006f);
        }
        for (int i = 0; i < 8; i++) {
            float z = .36f + i * .28f;
            r.bar(tubing(.032f, .032f, .005f), {c - half, y, z}, {c + half, y, z}, Z, .05f);
            for (int k = 0; k < 12; k++) r.box({c - half + .035f + k * .0282f, y, z + .017f}, {.006f, .03f, .004f});
        }
        // Folding grab rail lies along the walkway in transit.
        r.pipe({{-.79f, 2.75f, 2.555f}, {-.79f, 2.6f, 2.572f}, {-.79f, -.2f, 2.572f}, {-.79f, -.35f, 2.555f}}, .014f, 10);
    }

    // Vinyl wrapped to the flank of the barrel, reading along its axis.
    Sheet flank(float s, float lift) const {
        Sheet w{{}, elevation({s * R, 0, axis}, X * s) * Mat4::from_basis(Y, -X, Z, {}), {}};
        constexpr int n = 40;
        for (int i = 0; i < n; i++) {
            float a = lerpf(-.8f, .8f, float(i) / n), b = lerpf(-.8f, .8f, float(i + 1) / n);
            w.folds.push_back({R * std::sin(a), R * std::sin(b), R * std::cos(a) - R + lift, R * std::cos(b) - R + lift});
        }
        return w;
    }
    static std::vector<Poly> turned(std::vector<Poly> art) {
        for (auto &p : art)
            for (auto &q : p) q = {q.y, -q.x};
        return art;
    }
    static std::vector<Poly> moved(std::vector<Poly> art, Vec2 d) {
        for (auto &p : art)
            for (auto &q : p) q += d;
        return art;
    }

    // Class 3 diamond and orange panel, 300 mm square, on any surface.
    template <class Print> void placard(Print print, Vec2 c) const {
        auto diamond = [](float r) { return std::vector<Poly>{{{0, -r}, {r, 0}, {0, r}, {-r, 0}}}; };
        print(white, moved(diamond(.212f), c), 0);
        print(red, moved(diamond(.2f), c), 1);
        print(black, moved({{{-.05f, .03f}, {-.034f, .005f}, {.034f, .005f}, {.05f, .034f}, {.026f, .07f}, {-.012f, .115f}, {-.02f, .07f}}, rect(-.06f, -.012f, .06f, -.002f)}, c), 2);
        print(black, text("3", {c.x - .026f, c.y - .145f}, .072f, .17f), 2);
    }

    void placards() {
        int serial = Rng(yard.seed.child("serial")).range_int(200000, 899999);
        std::string number = "HLDU " + std::to_string(serial), digit = std::to_string(check_digit("HLDU" + std::to_string(serial)));
        Rig r = yard.group("Markings", ink, marks);
        auto identify = [&](const Sheet &s, MaterialId mat, Vec2 o, float h, bool turn, float lift) {
            std::vector<Poly> art = text(number, o, h);
            Vec2 c{o.x + text_width(number, h) + .42f * h, o.y}, a = c - Vec2(.17f * h), b = c + Vec2{.83f * h, 1.17f * h};
            for (auto &p : text(digit, c, h)) art.push_back(p);
            stroke(art, {{.5f * (a.x + b.x), a.y}, a, {a.x, b.y}, b, {b.x, a.y}, {.5f * (a.x + b.x), a.y}}, .07f * h);
            r.of(mat).print(s, turn ? turned(art) : art, lift);
        };
        for (float s : ends) {
            Sheet w = flank(s, .009f);
            float size = std::min(.34f, 2.6f / (.932f * operator_name.size() - .27f));
            r.print(w, turned(text(operator_name, {-.5f * text_width(operator_name, size), .16f}, size, .19f)), .001f);
            r.print(w, turned({rect(-1.35f, .06f, 1.35f, .1f)}), .001f);
            float x = s > 0 ? 2.32f : 2.34f;
            float left = x - text_width(number, .1f) - .16f;
            identify(w, black, {left, .5f}, .1f, true, .001f);
            r.of(black).print(w, turned(text("22T6", {left, .35f}, .1f)), .001f);
            const char *notes[] = {"M.G.W.   36.000 KG", "TARE      3.650 KG", "CAP.    25.000 L"};
            for (int i = 0; i < 3; i++) r.of(black).print(w, turned(text(notes[i], {-2.3f, .52f - .085f * i}, .05f)), .001f);
            placard([&](MaterialId m, const std::vector<Poly> &art, int layer) { r.of(m).print(w, turned(art), .001f + .0009f * layer); }, {-2.05f, -.12f});
            r.of(black).print(w, turned({rect(-1.72f, -.24f, -1.3f, .02f)}), .001f);
            r.of(orange).print(w, turned({rect(-1.71f, -.105f, -1.31f, .01f), rect(-1.71f, -.23f, -1.31f, -.115f)}), .0019f);
            r.of(black).print(w, turned(text("33", {-1.565f, -.09f}, .085f, .17f)), .0028f);
            r.of(black).print(w, turned(text("1170", {-1.655f, -.215f}, .085f, .17f)), .0028f);
        }
        // Flat carriers bolted to the end frames.
        for (float s : ends) {
            Rig e = r.in(elevation({s > 0 ? .55f : 0, s * 3.012f, 1.32f}, Y * s));
            e.of(alloy).box({0, 0, 0}, {.46f, .46f, .004f}, .001f);
            for (float x : ends) e.of(paint).as(frame).bar(tubing(.03f, .03f, .004f), {x * .17f, -.23f, -.02f}, {x * .17f, -1.2f, -.02f}, Z, .1f);
            Rig p = e;
            Sheet flat = Sheet::flat({}, -.3f, .3f);
            placard([&](MaterialId m, const std::vector<Poly> &art, int layer) { p.of(m).print(flat, art, .003f + .0009f * layer, .2f); }, {});
        }
        Sheet header = Sheet::flat(elevation({0, 3.0f, 0}, Y), -1, 1);
        identify(header, white, {-.35f, H - .105f}, .068f, false, .0012f);
        // Statutory data plate, etched stainless on the lower diagonal.
        Rig d = r.in(elevation({-.18f, 3.006f, .115f}, Y));
        d.of(bright).box({}, {.24f, .13f, .004f}, .001f);
        for (int i = 0; i < 6; i++) d.of(black).box({-.015f, .045f - .018f * i, .0026f}, {.18f * (.55f + .45f * hash_float(i + 71)), .004f, .0006f});
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "bulk_liquid_iso_tank_container";
    out.category = "structure.logistics";
    Yard yard(out, seed, env);
    TankContainer tank(yard, params);
    tank.vessel();
    tank.structure();
    tank.catwalk();
    tank.manway();
    tank.discharge();
    tank.climb();
    tank.placards();

    constexpr float hx = 2.15f, hy = 4.1f;
    float wear = yard.wear;
    Vec3 shift = yard.shift;
    MaterialId paste = yard.paste("yard_concrete", {.235f, .221f, .192f}, .265f);
    yard.slab(paste, tank.pad, {-hx, -hy}, {hx, hy}, .05f, .4f, "Hardstanding", [&](Vec3 &p, Vec4 &c, SurfaceAttrs &a) {
        float grit = gradient_noise(p * 9 + shift), broad = fbm(p * 1.2f + shift, 4);
        float dx = std::abs(p.x) - 1.219f, dy = std::abs(p.y) - 3.029f, d = std::max(dx, dy);
        float corner = length(Vec2{std::abs(p.x) - 1.14f, std::abs(p.y) - 2.94f});
        float bleed = std::exp(-corner / .24f) * (.7f + .8f * grit) + .45f * std::exp(-std::abs(dx + .05f) / .09f) * smoothstep(.1f, -.1f, dy) * smoothstep(-.2f, .4f, broad);
        // Product and washwater trail off from the outlet toward the edge.
        float reach = p.y - 2.75f, fan = std::abs(p.x - .1f * std::sin(2 * p.y)) - .16f - .22f * std::max(0.f, reach);
        float drip = smoothstep(.12f, -.12f, fan + .3f * fbm(p * 3.1f + shift, 3)) * smoothstep(-.35f, .1f, reach);
        float tyre = std::exp(-std::pow((std::abs(p.x + .04f * std::sin(p.y)) - 1.72f) / .13f, 2.f)) * smoothstep(-.35f, .3f, broad + .6f * grit);
        c = c * (1 - .45f * wear * tyre) * (1 - .6f * wear * drip) * (1 - (d < 0 ? .3f : .14f * std::exp(-d / .3f)) * wear);
        float t = saturate(.6f * wear * bleed);
        c = Vec4(lerp(c.xyz(), {.13f, .066f, .033f}, t), lerpf(c.w, .2f, t));
        if (std::min(std::abs(p.y), std::abs(std::abs(p.y) - .66f * hy)) < .026f) c = c * .42f, p.z -= .012f;
        a.moisture = std::max(a.moisture, .55f * wear * drip);
        a.wear = .15f * wear;
    });
    yard.verge({-hx, -hy}, {hx, hy}, -.05f);
    yard.grade({-hx, -hy}, {hx, hy}, -.05f, mat_id(B::AsphaltWeathered));
    auto &t = out.terrain_hint;
    t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
    t.accent_radius = 7;
    t.patch_radius = 24;
    t.slope_deg = .5f;
    t.relief_amplitude = .06f;
    t.grass_density = .07f;
    t.preferred_camera_dist = 10;
    t.preferred_target_z = 1.35f;
    out.estimated_mass_kg = 3650 + 4 * hx * hy * .2 * 2380;
    yard.finalize();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("bulk_liquid_iso_tank_container", "structure.logistics",
                    "Twenty foot stainless bulk liquid tank in a painted ISO frame with catwalk, manlid spill box, ladder and discharge valve",
                    generate_asset)
