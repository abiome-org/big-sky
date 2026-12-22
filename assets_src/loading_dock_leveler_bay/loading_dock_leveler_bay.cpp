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

struct Dock {
    static constexpr float deck = 1.22f, face = -1, back = -6.8f, X0 = 9, roof = 7.1f, top = 7.75f;
    static constexpr float half = 1.3f, head = 4.02f; // Clear opening half width and lintel level.
    Yard &yard;
    const AssetParams &params;
    AssetGeometry &out;
    float wear;
    int open;
    std::array<float, 3> bays{-5.4f, -1, 3.4f}; // Across the elevation, viewer's left to right.
    float entry = 7.35f;
    Mat4 front = elevation(Y * face, Y);

    PartId walls, trims, roofing, doors, seals, bumpers, leveler, guides, posts, lights, stairs, plant, inside, apron, marks;
    MaterialId panel, band, sealant, steel, zinc, white, dark, vinyl, rubber, yellow, curb, mill, floor, membrane, glass;
    MaterialId board, red, green, cream, timber, opal;

    Dock(Yard &y, const AssetParams &p) : yard(y), params(p), out(y.out), wear(y.wear), open(int(p.get_float("open_bay", 2)) - 1) {
        auto part = [&](const char *n, const char *c) { return out.register_part(n, c); };
        walls = part("Tilt-up concrete panels", "building.wall");
        trims = part("Copings, jambs and leaders", "building.framing");
        roofing = part("Membrane roof", "building.roof");
        doors = part("Ribbed sectional doors", "building.door");
        seals = part("Foam dock shelters", "building.dock_shelter");
        bumpers = part("Laminated rubber bumpers", "building.dock_bumper");
        leveler = part("Hydraulic leveler plates", "building.dock_leveler");
        guides = part("Wheel guide curbs", "infrastructure.curb");
        posts = part("Safety bollards", "infrastructure.barrier");
        lights = part("Dock signals and floodlights", "infrastructure.signal");
        stairs = part("Access stair", "building.stair");
        plant = part("Rooftop plant", "building.hvac");
        inside = part("Warehouse interior", "building.interior");
        apron = part("Truck apron", "ground.asphalt");
        marks = part("Bay lines and numbers", "ground.marking");
        auto coated = [&](const char *name, Coat c) {
            MaterialId id = y.paste(name, c.rgb, c.nir);
            y.coats[id] = c;
            return id;
        };
        Vec3 wall = clamp({p.get_float("wall_r", .37f), p.get_float("wall_g", .355f), p.get_float("wall_b", .315f)}, .02f, .7f);
        panel = coated("painted_tiltup", {wall, 1.08f * luminance(wall), 0, 1.25f, .2f, 1, .5f, {.23f, .215f, .185f}});
        Vec3 accent = clamp({p.get_float("accent_r", .019f), p.get_float("accent_g", .06f), p.get_float("accent_b", .125f)}, .01f, .7f);
        band = coated("accent_band", {accent, .16f, 0, .9f, .8f, 1, .16f, {.22f, .205f, .18f}});
        curb = coated("guide_curb_yellow", {{.52f, .27f, .02f}, .53f, 0, 1.1f, .4f, 1, 1.25f, {.19f, .178f, .152f}});
        floor = coated("deck_slab", {{.2f, .19f, .165f}, .22f, 0, .5f});
        sealant = y.finish("panel_joint", {{.06f, .056f, .05f}, .08f}, .85f);
        steel = y.finish("mill_plate", {{.105f, .1f, .096f}, .15f, .5f, .5f}, .5f, .55f);
        mill = y.finish("dock_grey_enamel", {{.075f, .08f, .083f}, .11f, .9f, .8f, .5f}, .5f);
        zinc = y.finish("galvanized_trim", {{.31f, .32f, .33f}, .26f, .2f, .6f}, .43f, .75f);
        white = y.finish("door_enamel", {{.46f, .455f, .43f}, .48f, .35f, 1, .2f}, .42f, 0, .15f);
        dark = y.finish("unlit_void", {{.012f, .011f, .01f}, .014f}, .95f);
        vinyl = y.finish("shelter_vinyl", {{.024f, .024f, .025f}, .034f, 0, .3f, .3f}, .58f);
        rubber = y.finish("tyre_ply_rubber", {{.022f, .021f, .02f}, .03f, 0, .7f}, .85f);
        yellow = y.finish("safety_yellow", {{.58f, .3f, .018f}, .55f, .55f, .9f, .5f, 1, .75f, {.12f, .115f, .1f}}, .46f, 0, .15f);
        auto roofMat = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        roofMat.name = "tpo_dock_roof";
        roofMat.micro_detail = MicroDetailType::MembraneRoof;
        roofMat.reflectance = Spectrum12::from_rgb_and_nir({.44f, .435f, .41f}, .46f);
        roofMat.roughness = .7f;
        roofMat.bump_strength = .06f;
        roofMat.bump_scale = 12;
        membrane = out.custom_materials.register_material(roofMat);
        y.coats[membrane] = {{.44f, .435f, .41f}, .46f, 0, .9f};
        board = y.finish("sign_enamel", {{.55f, .545f, .52f}, .55f, 0, .8f}, .4f, 0, .2f);
        red = y.finish("signal_red", {{.44f, .018f, .012f}, .5f}, .22f, 0, .7f);
        green = y.finish("signal_green", {{.016f, .23f, .07f}, .2f}, .22f, 0, .7f);
        cream = y.finish("plant_enamel", {{.4f, .385f, .335f}, .43f, .5f, .9f, .3f}, .46f);
        opal = y.finish("acrylic_dome", {{.5f, .52f, .51f}, .5f, 0, .8f}, .25f, 0, .6f);
        timber = mat_id(B::WeatheredTimber);
        glass = y.finish("vision_lite", {{.02f, .024f, .026f}, .03f, 0, .3f}, .08f, 0, .8f);
    }

    // Cast panels with chamfered rustications. Cells narrower than a joint
    // are set back and caulked.
    void elevate(const Rig &r, std::vector<float> xs, std::vector<float> ys, const std::vector<std::array<float, 4>> &holes, float pitch) {
        for (auto &h : holes) xs.insert(xs.end(), {h[0], h[1]}), ys.insert(ys.end(), {h[2], h[3]});
        for (auto *v : {&xs, &ys}) {
            std::sort(v->begin(), v->end());
            v->erase(std::unique(v->begin(), v->end()), v->end());
        }
        for (size_t j = 0; j + 1 < ys.size(); j++)
            for (size_t i = 0; i + 1 < xs.size(); i++) {
                float x = .5f * (xs[i] + xs[i + 1]), y = .5f * (ys[j] + ys[j + 1]);
                bool gap = std::min(xs[i + 1] - xs[i], ys[j + 1] - ys[j]) < .035f, hole = false;
                for (auto &h : holes) hole |= x > h[0] && x < h[1] && y > h[2] && y < h[3];
                if (hole) continue;
                bool stripe = y > 5.5f && y < 6.4f;
                r.of(gap ? sealant : stripe ? band : panel).skin(Sheet::flat({}, xs[i], xs[i + 1], gap ? -.018f : 0), ys[j], ys[j + 1], stripe ? .6f * pitch : pitch, stripe ? .6f * pitch : pitch);
            }
    }

    void envelope() {
        Rig r = yard.group("Tilt-up envelope", panel, walls);
        const std::vector<float> rows{-.5f, 1.5f, 4.6f, 4.625f, 5.5f, 5.525f, 6.4f, 6.425f, top};
        std::vector<std::array<float, 4>> holes;
        for (float b : bays) holes.push_back({b - half, b + half, deck, head});
        holes.push_back({entry - .5f, entry + .5f, deck, deck + 2.15f});
        std::vector<float> joints{-X0, X0};
        for (float x : {-3.2f, 1.2f, 5.6f}) joints.insert(joints.end(), {x - .011f, x + .011f});
        elevate(r.in(front), joints, rows, holes, .13f);
        elevate(r.in(elevation(Y * back, -Y)), {-X0, -3.011f, -2.989f, 2.989f, 3.011f, X0}, rows, {}, .2f);
        for (float s : ends) {
            float mid = .5f * (face + back), w = .5f * (face - back);
            elevate(r.in(elevation({s * X0, mid, 0}, X * s)), {-w, w}, rows, {}, .2f);
        }
        Rig t = yard.group("Metal trims", zinc, trims);
        // Coping lapped every three metres, over a parapet with a lined back.
        auto cope = [&](Vec3 a, Vec3 b) {
            int n = std::max(1, int(std::round(length(b - a) / 3)));
            for (int i = 0; i < n; i++) t.bar(rect(-.17f, -.05f, .17f, .012f), lerp(a, b, (i + .0015f) / n), lerp(a, b, (i + .9985f) / n), Z, .15f, .3f * hash_float(i + 3) - .15f);
        };
        cope({-X0 - .03f, face - .12f, top}, {X0 + .03f, face - .12f, top});
        cope({-X0 - .03f, back + .12f, top}, {X0 + .03f, back + .12f, top});
        for (float s : ends) cope({s * (X0 - .12f), back + .29f, top}, {s * (X0 - .12f), face - .29f, top});
        Rig m = yard.group("Roof field", membrane, roofing);
        Sheet field = Sheet::flat(Mat4::translation(Z * roof), -X0 + .2f, X0 - .2f);
        field.dent = [snow = yard.env.snow_load](float u, float v) { return .012f * gradient_noise({u * .5f, v * .6f, 3}) + .09f * snow; };
        m.skin(field, back + .2f, face - .2f, .22f, .22f);
        for (float s : ends) {
            m.skin(Sheet::flat(elevation({s * (X0 - .21f), 0, 0}, X * -s), s > 0 ? -face + .2f : back + .2f, s > 0 ? -back - .2f : face - .2f), roof - .02f, top, .4f, .2f);
            float y = s > 0 ? face - .21f : back + .21f;
            m.skin(Sheet::flat(elevation({0, y, 0}, Y * -s), -X0 + .2f, X0 - .2f), roof - .02f, top, .4f, .2f);
        }
        // Scuppers feed square leaders with straps; one pair on each long face.
        for (Mat4 f : {front, elevation(Y * back, -Y)})
            for (float x : {-8.35f, 8.55f}) {
                Rig d = t.in(f);
                d.box({x, 6.98f, .11f}, {.34f, .3f, .22f}, .02f);
                d.of(dark).box({x, 7.17f, .02f}, {.24f, .1f, .05f});
                d.bar(tubing(.1f, .085f, .008f), {x, 6.85f, .075f}, {x, .28f, .075f}, X, .16f);
                d.bar(tubing(.1f, .085f, .008f), {x, .3f, .075f}, {x, .12f, .2f}, X, .1f);
                for (float y = 1.1f; y < 6.8f; y += 1.75f) d.box({x, y, .06f}, {.2f, .035f, .115f}, .003f);
            }
    }

    void opening(int k) {
        float x = bays[k];
        bool up = k == open;
        Rig r = yard.group("Dock position", mill, trims).in(front * at(x, 0, 0));
        // Steel jamb angles and the cast reveal behind them.
        for (float s : ends) {
            r.of(panel).as(walls).bar(rect(-.005f, -.12f, .005f, .12f), {s * half, deck, -.12f}, {s * half, head, -.12f}, Z, .2f);
            r.bar(rect(-.045f, -.004f, .045f, .004f), {s * (half + .035f), deck, .004f}, {s * (half + .035f), head, .004f}, Z, .16f);
        }
        r.of(panel).as(walls).box({0, head, -.12f}, {2 * half, .01f, .24f});

        // Insulated door: pressed ribs, tongue joints and one vision section.
        Rig d = r.of(white).as(doors);
        Sheet ribs{{}, Mat4::from_basis(Y, -X, Z, {0, 0, -.17f}), {}};
        float v = up ? head - .46f : deck + .012f;
        auto fold = [&](float w, float a, float b) { ribs.folds.push_back({v, v + w, a, b}), v += w; };
        while (v < head - .05f) {
            fold(.008f, -.016f, 0);
            for (int i = 0; i < 6; i++) fold(.058f, 0, 0), fold(.007f, 0, -.007f), fold(.018f, -.007f, -.007f), fold(.007f, -.007f, 0);
            fold(.008f, 0, -.016f);
        }
        ribs.dent = [k, wear = wear](float u, float w) { return -.02f * wear * std::max(0.f, gradient_noise({u * 1.9f, w * 1.6f, k * 7.f}) - .22f); };
        d.skin(ribs, -half + .012f, half - .012f, .06f, .1f);
        if (up) {
            r.of(rubber).box({0, head - .465f, -.17f}, {2 * half - .03f, .05f, .05f}, .01f);
        } else {
            r.of(rubber).box({0, deck + .02f, -.17f}, {2 * half - .03f, .045f, .055f}, .01f);
            for (float w : {-.55f, .55f}) {
                r.of(mill).as(doors).box({w, deck + 1.44f, -.162f}, {.68f, .3f, .03f}, .008f);
                r.of(glass).as(doors).box({w, deck + 1.44f, -.147f}, {.6f, .22f, .006f});
            }
            r.of(zinc).as(doors).box({.0f, deck + .3f, -.155f}, {.2f, .045f, .03f}, .006f);
            for (float s : ends) r.of(zinc).as(doors).box({s * .9f, deck + .75f, -.16f}, {.11f, .06f, .02f}, .004f);
        }

        // Foam pads under pleated vinyl, with guide stripes for the driver.
        Rig pad = r.of(vinyl).as(seals), tape = r.of(yellow).as(seals);
        for (float s : ends) {
            Rng g(yard.seed.child("pad", 2 * k + (s > 0)));
            float a = s * (half + .02f), b = s * (half + .36f), lo = deck + .06f, hi = head + .12f, reach = .42f;
            Poly cut{{std::min(a, b), 0}, {std::max(a, b), 0}, {s > 0 ? b : a - .05f * s, reach}, {s > 0 ? a - .05f * s : b, reach}};
            for (int i = 0; i < 8; i++) {
                float y0 = lerpf(lo, hi, i / 8.f), y1 = lerpf(lo, hi, (i + 1) / 8.f), swell = g.range(-.008f, .008f);
                Poly q = cut;
                for (Vec2 &p : q) p.y += p.y > .1f ? swell : 0;
                // Swept downward, the section reads x across and y outward.
                pad.bar(q, {0, y1 - .004f, 0}, {0, y0 + .004f, 0}, Z, .08f, g.range(-.4f, .4f));
            }
            float m = .5f * (a - .05f * s + b);
            tape.bar(rect(-.05f, -.002f, .05f, .002f), {m, lo + .05f, reach + .012f}, {m, hi - .1f, reach + .012f}, Z, .08f);
        }
        pad.bar(tubing(.43f, .46f, .04f), {-half - .4f, head + .3f, .215f}, {half + .4f, head + .3f, .215f}, Y, .12f);
        for (float s : ends) pad.box({s * .55f, head + .3f, .434f}, {.02f, .4f, .012f}, .004f);
        r.of(zinc).as(seals).bar(rect(-.24f, -.004f, .24f, .004f), {-half - .42f, head + .55f, .215f}, {half + .42f, head + .55f, .215f}, Y, .2f);
        std::string number = std::to_string(k + 1);
        r.of(board).as(marks).box({0, 5.02f, .012f}, {.62f, .62f, .018f}, .004f);
        r.of(band).as(marks).print(Sheet::flat({}, -.3f, .3f, .022f), text(number, {-.12f, 4.82f}, .4f, .2f));

        // Bumpers: tyre plies on through rods between two angle irons.
        for (float s : ends) {
            Vec3 c{s * 1.135f, .93f, .075f};
            for (int i = 0; i < 11; i++) {
                float w = (i - 5) * .0225f, wobble = .008f * hash_float(i + 40 * k + (s > 0) * 13);
                r.of(rubber).as(bumpers).box(c + Vec3{w, 0, wobble}, {.0195f, .5f, .13f + 2 * wobble}, .004f, .5f * hash_float(i * 7 + k));
            }
            for (float e : ends) {
                r.of(mill).as(bumpers).box(c + Vec3{e * .14f, 0, -.02f}, {.012f, .52f, .1f}, .002f);
                r.of(mill).as(bumpers).box(c + Vec3{e * .165f, 0, -.068f}, {.06f, .52f, .01f}, .002f);
            }
            for (float y : {-.16f, .16f}) {
                r.of(zinc).as(bumpers).rod(c + Vec3{-.165f, y, 0}, c + Vec3{.165f, y, 0}, .009f, 8);
                for (float e : ends) r.of(zinc).as(bumpers).rod(c + Vec3{e * .146f, y, 0}, c + Vec3{e * .162f, y, 0}, .018f, 6);
            }
        }

        // Leveler pit curb angle, then the plate: stored with its lip hanging
        // in the keepers, or resting out over the bumpers on the open bay.
        Rig l = r.of(steel).as(leveler);
        l.of(dark).box({0, .94f, .003f}, {1.9f, .54f, .008f});
        for (float s : ends) l.bar(rect(-.03f, -.004f, .03f, .004f), {s * .98f, .66f, .01f}, {s * .98f, deck, .01f}, Z, .1f);
        l.bar(rect(-.03f, -.004f, .03f, .004f), {-.98f, .655f, .01f}, {.98f, .655f, .01f}, Z, .1f);
        l.of(yellow).bar(rect(-.035f, -.004f, .035f, .004f), {-1.28f, deck - .03f, .012f}, {1.28f, deck - .03f, .012f}, Z, .06f);
        uint32_t tread = yard.item("Raised lozenge tread", [&](Prototype &p) {
            Mesh &m = p.meshes[0];
            m.default_material = steel;
            m.default_part = leveler;
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 10; j++) {
                    Vec3 c{(i + .5f) * .028f, (j + .5f) * .028f, 0};
                    float a = (i + j) % 2 ? .785f : -.785f;
                    Vec3 u{std::cos(a), std::sin(a), 0}, w{-u.y, u.x, 0};
                    for (int e = 0; e < 4; e++) {
                        std::array<Vec3, 4> o{u * .0155f, w * .0048f, u * -.0155f, w * -.0048f};
                        uint32_t n = m.positions.size();
                        m.positions.insert(m.positions.end(), {c + o[e], c + o[(e + 1) % 4], c + Z * .0021f});
                        m.indices.insert(m.indices.end(), {n, n + 1, n + 2});
                    }
                }
            geom_ops::compute_normals(m);
        });
        auto plate = [&](const Mat4 &f, float w, float h) {
            l.in(f).box({0, .5f * h, -.007f}, {w, h, .014f}, .002f);
            int nx = int(w / .28f), ny = int(h / .28f);
            float px = w / nx, py = h / ny;
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++) yard.place(tread, l.frame * f * at(i * px - .5f * w, j * py, .0002f) * Mat4::scale({px / .28f, py / .28f, 1}));
        };
        if (up) {
            // Deck behind the lintel line, then a hinged lip falling to the bed.
            Mat4 flat = Mat4::from_basis(X, -Z, Y, {0, deck + .012f, .02f});
            plate(flat, 1.83f, 2.24f);
            float fall = .09f;
            Mat4 lip = Mat4::from_basis(-X, Vec3{0, -std::sin(fall), std::cos(fall)}, Vec3{0, std::cos(fall), std::sin(fall)}, {0, deck + .01f, .035f});
            plate(lip, 1.83f, .42f);
            l.rod({-.9f, deck + .002f, .028f}, {.9f, deck + .002f, .028f}, .012f, 10);
            for (float s : ends) l.of(yellow).bar(rect(-.028f, -.001f, .028f, .001f), {s * .885f, deck + .016f, .02f}, {s * .885f, deck + .016f, -2.2f}, Y, .08f);
        } else {
            Mat4 lip = Mat4::from_basis(X, Y, Z, {0, deck - .455f, .042f});
            plate(lip, 1.83f, .42f);
            l.rod({-.9f, deck - .026f, .034f}, {.9f, deck - .026f, .034f}, .013f, 10);
            for (float s : ends) l.of(mill).box({s * .55f, deck - .47f, .045f}, {.09f, .05f, .06f}, .006f);
        }

        // Signal head with hooded lenses, conduit and a mirrored notice.
        Rig sig = r.of(mill).as(lights).in(at(half + .72f, 2.75f, 0));
        sig.box({0, 0, .06f}, {.2f, .42f, .12f}, .014f);
        for (int i = 0; i < 2; i++) {
            float y = i ? -.095f : .095f;
            sig.of(i ? green : red).drum({0, y, .118f}, {0, y, .13f}, .066f, .05f, 24);
            sig.in(at(0, y, .12f)).of(rubber).turn({{.075f, .0f}, {.075f, .1f}, {.071f, .1f}, {.071f, .0f}}, 20, false, -.25f, kPi + .25f);
        }
        sig.of(zinc).as(trims).pipe({{0, .21f, .03f}, {0, 1.9f, .03f}}, .0125f, 8);
        sig.of(board).box({0, -.46f, .006f}, {.42f, .3f, .006f}, .002f);
        Sheet notice = Sheet::flat({}, -.21f, .21f, .0095f);
        sig.of(rubber).print(notice, text("ENTER", {-.12f, -.43f}, .055f, .17f), .001f);
        sig.of(rubber).print(notice, text("ON GREEN", {-.185f, -.51f}, .05f, .17f), .001f);
        sig.of(red).print(notice, {rect(-.19f, -.585f, .19f, -.545f)}, .001f);
        // Floodlight on a short arm.
        Rig lamp = r.of(mill).as(lights).in(at(0, 5.72f, 0));
        lamp.box({0, 0, .02f}, {.16f, .16f, .04f}, .01f);
        lamp.pipe({{0, 0, .03f}, {0, .05f, .2f}, {0, .03f, .34f}}, .018f, 8);
        lamp.in(at(0, -.02f, .4f) * Mat4::rotation_x(-.35f)).box({}, {.34f, .07f, .24f}, .02f);
        lamp.of(board).in(at(0, -.02f, .4f) * Mat4::rotation_x(-.35f)).box({0, -.037f, 0}, {.28f, .006f, .18f});

        // Flared curbs that square a trailer up to the seal.
        Rig c = yard.group("Wheel guides", curb, guides).in(front * at(x, 0, 0));
        for (float s : ends) {
            Poly sec{{-.13f, -.3f}, {.13f, -.3f}, {.1f, .2f}, {.07f, .23f}, {-.07f, .23f}, {-.1f, .2f}};
            std::array<Vec3, 3> run{Vec3{s * 1.52f, 0, .55f}, Vec3{s * 1.52f, 0, 2.5f}, Vec3{s * 1.78f, 0, 3.4f}};
            for (int i = 0; i < 2; i++) c.bar(sec, run[i], run[i + 1], Y, .05f);
        }
    }

    void bollard(float x, float z) {
        Rig b = yard.group("Bollard", yellow, posts).in(at(-x, face + z, 0));
        Rng r(yard.seed.child("bollard", int(x * 10 + 200)));
        float a = r.uniform() * kTwoPi, tilt = r.range(0, .035f) * (.4f + wear);
        Rig p = b.in(Mat4::rotation_axis({std::cos(a), std::sin(a), 0}, tilt));
        p.drum({0, 0, -.3f}, {0, 0, 1.06f}, .084f, .084f, 28, 30);
        p.turn({{.084f, 1.06f}, {.078f, 1.09f}, {.055f, 1.118f}, {.025f, 1.13f}, {0, 1.134f}}, 28, true);
        for (float h : {.52f, .8f}) p.of(rubber).drum({0, 0, h}, {0, 0, h + .11f}, .0855f, .0855f, 28);
        b.of(floor).drum({0, 0, -.2f}, {0, 0, .018f}, .2f, .19f, 28);
    }

    void access() {
        Rig r = yard.group("Personnel door and stair", mill, trims).in(front * at(entry, 0, 0));
        for (float s : ends) r.box({s * .49f, deck + 1.07f, -.05f}, {.06f, 2.14f, .13f}, .006f);
        r.box({0, deck + 2.12f, -.05f}, {1.04f, .06f, .13f}, .006f);
        Rig d = r.of(band).as(doors);
        d.bar(tubing(.92f, .045f, .004f), {0, deck + .02f, -.07f}, {0, deck + 2.09f, -.07f}, Z, .08f);
        d.of(glass).box({-.24f, deck + 1.5f, -.045f}, {.13f, .6f, .008f});
        d.of(zinc).box({.34f, deck + 1.0f, -.042f}, {.06f, .22f, .01f}, .003f);
        d.of(zinc).pipe({{.34f, deck + 1.02f, -.04f}, {.34f, deck + 1.02f, .02f}, {.24f, deck + 1.02f, .025f}}, .009f, 8);
        d.of(zinc).box({0, deck + .15f, -.045f}, {.84f, .24f, .003f});
        r.as(lights).box({0, deck + 2.5f, .07f}, {.26f, .16f, .14f}, .025f);
        r.of(board).as(lights).box({0, deck + 2.43f, .08f}, {.2f, .03f, .1f}, .006f);
        // Bar grating on channel stringers, seven risers to the apron.
        Rig s = r.of(zinc).as(stairs);
        auto grate = [&](Vec3 c, float w, float g) {
            for (float e : ends) s.box(c + Z * (e * .5f * g), {w, .035f, .006f}), s.box(c + X * (e * .5f * w), {.006f, .035f, g});
            for (float x = -.5f * w + .04f; x < .5f * w; x += .04f) s.box(c + X * x, {.005f, .03f, g});
            for (float z = -.5f * g + .1f; z < .5f * g; z += .1f) s.box(c + Vec3{0, .012f, z}, {w, .006f, .006f});
        };
        grate({0, deck - .02f, .62f}, 1.2f, 1.2f);
        const float going = .275f, rise = deck / 7;
        for (int i = 1; i < 7; i++) {
            grate({0, deck - .02f - i * rise, 1.22f + (i - .5f) * going}, 1.14f, .26f);
            s.of(yellow).box({0, deck - .012f - i * rise, 1.22f + i * going}, {1.14f, .024f, .03f}, .003f);
        }
        Rig y = r.of(yellow).as(stairs);
        float foot = 1.22f + 6.6f * going;
        for (float e : ends) {
            float x = e * .61f;
            y.bar(tubing(.012f, .2f, .003f), {x, deck - .07f, .02f}, {x, deck - .07f, 1.25f}, Y, .12f);
            y.bar(tubing(.012f, .22f, .003f), {x, deck - .1f, 1.22f}, {x, .02f, foot}, Y, .12f);
            for (float z : {.08f, 1.18f}) y.bar(tubing(.07f, .07f, .008f), {x, -.1f, z}, {x, deck - .05f, z}, Z, .12f);
            for (float h : {.55f, 1.05f}) {
                Path p{{x, deck + h, .06f}, {x, deck + h, 1.2f}, {x, .1f + h, foot - .05f}};
                if (h > 1) p.push_back({x, .1f, foot + .02f});
                y.pipe(p, .021f, 10);
            }
            for (float z : {.08f, 1.18f}) y.rod({x, deck - .1f, z}, {x, deck + 1.05f, z}, .021f, 10, .1f);
            float z = 1.22f + 3.2f * going, h = deck - 3.2f * rise;
            y.rod({x, h - .1f, z}, {x, h + 1.0f, z}, .021f, 10, .1f);
        }
    }

    void rooftop() {
        Rig r = yard.group("Rooftop plant", zinc, plant).in(at(-3.4f, .5f * (face + back) - .1f, roof));
        Rig w = r.of(cream);
        r.box({0, 0, .15f}, {2.5f, 1.45f, .3f}, .01f);
        w.box({0, 0, .92f}, {2.6f, 1.55f, 1.2f}, .02f);
        for (float s : ends) {
            r.of(dark).box({.62f, s * .776f, .9f}, {1.1f, .01f, .9f});
            for (int i = 0; i < 22; i++) r.box({.62f, s * .785f, .48f + i * .04f}, {1.1f, .012f, .008f});
            for (float x : {-.95f, -.25f}) w.box({x, s * .779f, .92f}, {.62f, .012f, 1.05f}, .004f);
        }
        for (float x : {.3f, .95f}) {
            Rig f = r.in(at(x, 0, 1.52f));
            f.of(dark).drum({0, 0, 0}, {0, 0, .012f}, .285f, .285f, 32);
            for (int k = 0; k < 4; k++) f.of(mill).in(Mat4::rotation_z(k * kHalfPi + x) * at(.15f, 0, .02f) * Mat4::rotation_x(.35f)).box({}, {.25f, .12f, .004f});
            for (int k = 1; k <= 5; k++) f.turn({{.06f * k - .004f, .05f}, {.06f * k, .054f}, {.06f * k + .004f, .05f}, {.06f * k, .046f}, {.06f * k - .004f, .05f}}, 32);
            for (int k = 0; k < 6; k++) f.rod({}, Vec3{.3f * std::cos(k * 1.047f), .3f * std::sin(k * 1.047f), .05f}, .003f, 5);
        }
        w.in(at(-1.3f, 0, .85f)).bar({{-.45f, -.3f}, {.45f, -.3f}, {.45f, .3f}, {-.45f, .3f}}, {0, 0, 0}, {-.32f, 0, -.12f}, Z, .1f);
        // Gas line carried on timber sleepers.
        Rig g = r.of(yellow);
        Path line{{1.3f, .45f, .35f}, {1.6f, .45f, .35f}, {1.6f, .45f, .12f}, {4.9f, .45f, .12f}, {4.9f, 1.9f, .12f}};
        g.pipe(line, .022f, 8);
        for (float x = 2; x < 4.8f; x += .9f) r.of(timber).box({x, .45f, .05f}, {.1f, .28f, .09f}, .006f);
        // Curbed skylights and a spun aluminium exhaust.
        for (float x : {5.2f, 9.2f}) {
            Rig k = r.in(at(x, -.3f, 0));
            k.box({0, 0, .15f}, {1.3f, 2.5f, .3f}, .01f);
            Mesh dome;
            dome.default_material = opal;
            dome.default_part = plant;
            for (int j = 0; j <= 16; j++)
                for (int i = 0; i <= 10; i++) {
                    float u = i / 5.f - 1, v = j / 8.f - 1;
                    dome.positions.push_back({.6f * u, 1.2f * v, .31f + .2f * std::sqrt(std::max(0.f, (1 - u * u) * (1 - v * v)))});
                    uint32_t q = j * 11 + i;
                    if (i < 10 && j < 16) dome.indices.insert(dome.indices.end(), {q, q + 1, q + 12, q, q + 12, q + 11});
                }
            geom_ops::compute_normals(dome);
            k.add(dome);
        }
        Rig e = r.in(at(2.9f, -.9f, 0));
        e.box({0, 0, .14f}, {.62f, .62f, .28f}, .01f);
        e.turn({{.3f, .28f}, {.36f, .42f}, {.44f, .46f}, {.46f, .52f}, {.4f, .62f}, {.24f, .72f}, {.2f, .84f}, {.0f, .88f}}, 32, true);
    }

    void interior() {
        Rig r = yard.group("Warehouse interior", floor, inside);
        r.skin(Sheet::flat(Mat4::translation(Z * deck), -X0 + .1f, X0 - .1f), back + .1f, face, .3f, .3f);
        r.of(panel).skin(Sheet::flat(elevation({0, back + .22f, 0}, Y), -X0 + .1f, X0 - .1f), deck, roof - .1f, .5f, .5f);
        r.of(dark).box({0, .5f * (face + back), roof - .08f}, {2 * X0 - .2f, face - back - .2f, .02f});
        // Staged freight in the gloom behind the open bay.
        if (open < 0 || open > 2) return;
        MaterialId card = yard.finish("staged_cartons", {{.22f, .135f, .068f}, .4f, 0, .3f}, .82f);
        for (int s = 0; s < 2; s++)
            for (int z = 0; z < 4; z++)
                for (int i = 0; i < 4; i++) {
                    Rng g(yard.seed.child("stage", s * 40 + z * 5 + i));
                    float yaw = g.range(-.03f, .03f), tint = g.range(-.4f, .4f);
                    Vec3 c{-bays[open] + (s ? -.75f : .85f) + (i % 2 - .5f) * .54f, back + 1.3f + .5f * s + (i / 2 - .5f) * .48f, deck + .15f + .2f + z * .4f};
                    r.of(card).in(Mat4::translation(c) * Mat4::rotation_z(yaw)).box({}, {.53f, .47f, .395f}, .006f, tint);
                }
        for (int s = 0; s < 2; s++) r.of(timber).box({-bays[open] + (s ? -.75f : .85f), back + 1.3f + .5f * s, deck + .075f}, {1.2f, 1, .14f}, .004f);
    }

    void yardworks() {
        auto m = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = "apron_asphalt";
        MaterialId tar = out.custom_materials.register_material(m);
        yard.coats[tar] = {{.057f, .056f, .053f}, .078f};
        Vec3 shift = yard.shift;
        Vec2 lo{-X0 - .3f, face}, hi{X0 + .3f, 8.6f};
        yard.slab(tar, apron, lo, hi, .075f, .4f, "Truck apron", [&](Vec3 &p, Vec4 &c, SurfaceAttrs &a) {
            float grit = gradient_noise(p * 8 + shift), broad = fbm(p * .8f + shift, 4), v = p.y - face;
            float polish = 0, oil = 0, scrub = 0;
            for (float b : bays) {
                float x = p.x + b;
                for (float s : ends) {
                    // Dual tyres run in on the same two lines every time.
                    float t = std::abs(x - s * (1.02f + .015f * std::max(0.f, v - 3) * std::sin(b + p.y * .4f)));
                    polish = std::max(polish, std::exp(-std::pow(t / .3f, 4.f)));
                    scrub = std::max(scrub, std::exp(-std::pow((t - .15f) / .085f, 2.f)) * smoothstep(-.25f, .35f, gradient_noise({x * 2, p.y * .5f, b}) + .3f * grit));
                }
                // Refrigerant and hub drips gather under the parked trailer.
                float pool = fbm(Vec3{x * 1.3f, p.y * .8f, b} + shift, 4);
                oil = std::max(oil, smoothstep(.02f, .2f, pool + .26f - .27f * std::abs(x) + .06f * grit) * smoothstep(8.5f, 6, v) * smoothstep(.3f, 1.6f, v));
            }
            float patch = smoothstep(.34f, .4f, fbm(p * .33f + shift * 3, 2));
            c = c * (1 + .22f * polish) * (1 - .8f * wear * scrub) * (1 - 1.05f * wear * oil) * (1 - .22f * patch);
            // Dust and grit settle against the wall and curbs, out of the traffic.
            float dust = wear * saturate(std::exp(-v / .35f) * .8f + .3f * smoothstep(.1f, .5f, broad) * (1 - polish));
            c = Vec4(lerp(c.xyz(), {.16f, .137f, .105f}, .6f * dust), lerpf(c.w, .2f, .6f * dust));
            a.moisture = std::max(a.moisture, .22f * wear * oil);
            a.wear = .1f * wear;
        });
        // Trench drain in its concrete surround.
        Rig d = yard.group("Trench drain", floor, apron);
        for (float y : {.42f, .82f}) d.bar(rect(-.09f, -.2f, .09f, .006f), {-X0 + .2f, face + 3.6f + y, 0}, {X0 - .2f, face + 3.6f + y, 0}, Z, .12f);
        d.of(dark).box({0, face + 4.22f, -.03f}, {2 * X0 - .4f, .23f, .03f});
        uint32_t cover = yard.item("Drain grate", [&](Prototype &p) {
            Rig g{p.meshes[0], steel, apron};
            for (float s : ends) g.box({0, s * .105f, -.008f}, {.495f, .02f, .026f}, .002f);
            for (int i = 0; i < 13; i++) g.box({-.228f + .038f * i, 0, -.008f}, {.016f, .2f, .024f}, .002f);
        });
        for (int i = 0; i < 35; i++) yard.place(cover, at(-8.55f + .5f * i, face + 4.22f, .002f));

        // Stall lines and numerals, scuffed through where trailers cross.
        auto paint = out.custom_materials.get(mat_id(B::AsphaltWeathered));
        paint.name = "stall_paint";
        paint.bump_strength = .12f;
        paint.roughness = .66f;
        MaterialId line = out.custom_materials.register_material(paint);
        Rig r = yard.group("Stall markings", line, marks);
        Sheet ground = Sheet::flat({}, -X0, X0);
        std::vector<Poly> art;
        for (float x : {-7.6f, -3.2f, 1.2f, 5.6f}) {
            art.push_back(rect(-x - .06f, face + 4.6f, -x + .06f, 8.4f));
            art.push_back(rect(-x - .06f, face + .9f, -x + .06f, face + 3.85f));
        }
        for (size_t k = 0; k < 3; k++)
            for (auto q : text(std::to_string(k + 1), {bays[k] - .32f, -8}, 1, .17f)) {
                for (Vec2 &v : q) v = v * -1.f;
                art.push_back(q);
            }
        r.print(ground, art, .003f, .08f);
        for (Vec3 p : r.mesh.positions) {
            float flake = fbm(p * 5.1f + shift, 4) + .35f * gradient_noise(p * 29 + shift);
            float gone = smoothstep(.2f, -.1f, flake + .4f - .4f * wear);
            r.mesh.vertex_albedo.push_back(Vec4(lerp({.46f, .455f, .43f}, {.06f, .058f, .055f}, gone), lerpf(.47f, .08f, gone)));
        }
        // Loose chocks left by the guides.
        for (int i = 0; i < 4; i++) {
            Rng g(yard.seed.child("chock", i));
            float yaw = g.range(-.5f, .5f), off = g.range(.5f, 1.4f);
            Rig c = yard.group("Wheel chock", rubber, guides).in(at(-bays[i % 3] + (i % 2 ? 1.f : -1.f) * 1.9f, face + off, 0) * Mat4::rotation_z(yaw));
            c.bar({{-.13f, 0}, {.12f, 0}, {.1f, .06f}, {-.05f, .19f}, {-.1f, .19f}}, {0, -.1f, 0}, {0, .1f, 0}, Z, .1f);
            c.of(zinc).pipe({{-.12f, 0, .1f}, {-.2f, .02f, .02f}, {-.3f, .1f, .012f}, {-.36f, .26f, .012f}, {-.3f, .42f, .012f}}, .007f, 6);
        }
        yard.verge({lo.x, back}, {hi.x, hi.y}, -.05f, .6f);
        yard.grade({lo.x, back}, {hi.x, hi.y}, -.05f, mat_id(B::AsphaltWeathered));
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "loading_dock_leveler_bay";
    out.category = "structure.logistics";
    Yard yard(out, seed, env);
    Dock dock(yard, params);
    dock.envelope();
    for (int k = 0; k < 3; k++) dock.opening(k);
    for (float x : {-7.6f, -3.2f, 1.2f, 5.75f}) dock.bollard(x, .62f);
    dock.bollard(8.6f, 1.5f);
    dock.access();
    dock.rooftop();
    dock.interior();
    dock.yardworks();
    auto &t = out.terrain_hint;
    t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
    t.accent_radius = 14;
    t.patch_radius = 44;
    t.slope_deg = .4f;
    t.relief_amplitude = .07f;
    t.grass_density = .04f;
    t.preferred_camera_dist = 26;
    t.preferred_target_z = 2.6f;
    out.estimated_mass_kg = 182000;
    yard.finalize();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("loading_dock_leveler_bay", "structure.logistics",
                    "Three-bay warehouse loading dock with foam shelters, sectional doors, hydraulic levelers, wheel guides and an oil-stained truck apron",
                    generate_asset)
