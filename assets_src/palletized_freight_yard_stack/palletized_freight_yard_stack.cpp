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

// A pallet load is authored on its deck centre, 1.219 m along X.
struct Freight {
    static constexpr float PX = 1.219f, PY = 1.016f, PZ = .141f;
    Yard &yard;
    AssetGeometry &out;
    PartId wood, carton, film, brick, strap, drum, tote, cage, label, slab;
    MaterialId timber, dark, zinc, poly, black, blue, red, white, paper, wrap, milky, band, hdpe, liquid, board, clay, board_edge;

    explicit Freight(Yard &y) : yard(y), out(y.out) {
        auto part = [&](const char *n, const char *c) { return out.register_part(n, c); };
        wood = part("Four-way timber pallets", "logistics.pallet");
        carton = part("Corrugated cartons", "logistics.carton");
        film = part("Stretch film", "logistics.wrap");
        brick = part("Banded clay brick", "logistics.brick_pack");
        strap = part("Steel and polyester strapping", "logistics.strap");
        drum = part("Tight-head steel drums", "logistics.drum");
        tote = part("HDPE tote bottles", "logistics.ibc");
        cage = part("Tubular tote cages", "logistics.ibc_cage");
        label = part("Labels and stencils", "logistics.marking");
        slab = part("Laydown slab", "ground.concrete_pad");
        auto stock = [&](const char *name, B base, Vec3 rgb, float nir, float rough, float bump, float scale) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            return out.custom_materials.register_material(m);
        };
        timber = stock("pallet_softwood", B::WeatheredTimber, {.245f, .178f, .112f}, .4f, .84f, .17f, 46);
        yard.coats[timber] = {{.245f, .178f, .112f}, .4f, 0, .8f, .7f};
        board = stock("kraft_linerboard", B::LimeMortar, {.265f, .16f, .078f}, .47f, .84f, .03f, 60);
        yard.coats[board] = {{.265f, .16f, .078f}, .47f, 0, .35f};
        board_edge = stock("board_seam", B::LimeMortar, {.115f, .066f, .031f}, .26f, .9f, .03f, 60);
        clay = stock("wirecut_clay", B::WeatheredRedBrick, {.215f, .073f, .04f}, .29f, .86f, .2f, 60);
        dark = y.finish("load_void", {{.014f, .012f, .01f}, .018f}, .95f);
        zinc = y.finish("cage_galvanizing", {{.35f, .36f, .37f}, .28f, .22f, .5f}, .38f, .82f);
        poly = y.finish("moulded_black_poly", {{.022f, .022f, .023f}, .03f, 0, .8f, .3f}, .6f);
        black = y.finish("drum_black", {{.018f, .018f, .019f}, .028f, .7f, .8f, .5f}, .38f, 0, .35f);
        blue = y.finish("drum_blue", {{.012f, .058f, .2f}, .12f, .75f, .8f, .5f}, .36f, 0, .4f);
        red = y.finish("drum_red", {{.27f, .02f, .013f}, .42f, .75f, .8f, .5f}, .38f, 0, .35f);
        white = y.finish("drum_white", {{.52f, .515f, .49f}, .53f, .75f, .9f, .2f}, .38f, 0, .35f);
        paper = y.finish("label_stock", {{.62f, .615f, .59f}, .62f, 0, .4f}, .5f, 0, .2f);
        band = y.finish("strapping", {{.03f, .032f, .036f}, .05f, .55f, .3f}, .34f, .3f, .2f);

        auto sheet = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        sheet.name = "stretch_film";
        sheet.reflectance = Spectrum12(.05f);
        sheet.transmittance = Spectrum12(.86f);
        sheet.roughness = .13f;
        sheet.ior = 1.51f;
        sheet.density_kg_m3 = 920;
        wrap = out.custom_materials.register_material(sheet);
        auto blow = out.custom_materials.get(mat_id(B::LiveGrass));
        blow.name = "natural_hdpe";
        blow.micro_detail = MicroDetailType::None;
        blow.reflectance = Spectrum12::from_rgb_and_nir({.47f, .485f, .46f}, .5f);
        blow.transmittance = Spectrum12::from_rgb_and_nir({.33f, .345f, .32f}, .4f);
        blow.roughness = .36f;
        blow.ior = 1.5f;
        blow.coat_weight = .25f;
        blow.weathering_tint = {.3f, .28f, .22f};
        blow.density_kg_m3 = 950;
        hdpe = out.custom_materials.register_material(blow);
        yard.coats[hdpe] = {{.47f, .485f, .46f}, .5f, 0, .25f};
        // Multi-layer wrap hazes as the plies cling and stretch.
        auto haze = blow;
        haze.name = "clouded_stretch_film";
        haze.reflectance = Spectrum12(.06f);
        haze.transmittance = Spectrum12(.83f);
        haze.roughness = .2f;
        haze.coat_weight = .7f;
        haze.coat_roughness = .1f;
        haze.density_kg_m3 = 920;
        milky = out.custom_materials.register_material(haze);
        // Bottle wall wetted from inside: darker and tinted by the contents.
        blow.name = "hdpe_below_fill";
        blow.reflectance = Spectrum12::from_rgb_and_nir({.335f, .35f, .315f}, .24f);
        blow.transmittance = Spectrum12::from_rgb_and_nir({.13f, .145f, .12f}, .08f);
        liquid = out.custom_materials.register_material(blow);
        yard.coats[liquid] = {{.335f, .35f, .315f}, .24f, 0, .3f};
    }

    // GMA block of three notched stringers with seven top and five bottom boards.
    uint32_t pallet(int kind) {
        return yard.item("GMA pallet " + std::to_string(kind), [&](Prototype &p) {
            Rig r{p.meshes[0], timber, wood};
            Rng g(yard.seed.child("pallet", kind));
            for (int i = 0; i < 3; i++) {
                float y = (i - 1) * .482f, tone = g.range(-.35f, .3f);
                r.bar(rect(-.019f, -.019f, .019f, .026f), {-.5f * PX, y, .089f}, {.5f * PX, y, .089f}, Z, .1f, tone);
                float x = -.5f * PX;
                for (float w : {.152f, .457f, .152f}) {
                    r.bar(rect(-.019f, -.024f, .019f, .025f), {x, y, .045f}, {x + w, y, .045f}, Z, .1f, tone);
                    x += w + .229f;
                }
            }
            auto boards = [&](int n, float z, float wide, float inner) {
                for (int i = 0; i < n; i++) {
                    float w = i == 0 || i == n - 1 ? wide : inner, u = float(i) / (n - 1) * 2 - 1;
                    float x = u * (.5f * PX - .5f * wide), skew = g.range(-.006f, .006f), tone = g.range(-.75f, .65f), lift = g.range(-.0012f, .0012f);
                    float a = -.5f * PY + g.range(-.004f, .004f), b = .5f * PY + g.range(-.004f, .004f);
                    r.bar(tubing(w, .016f, .002f), {x - skew, a, z + lift}, {x + skew, b, z + lift}, Z, .1f, tone);
                    for (float y : {-.482f, 0.f, .482f})
                        for (float e : ends) r.of(band).drum({x + e * .3f * w, y, z + .0082f}, {x + e * .3f * w, y, z + .0092f}, .0042f, .0042f, 6);
                }
            };
            boards(7, .1328f, .14f, .089f);
            boards(5, .0085f, .14f, .089f);
        });
    }

    // Tape, flute shadow and transit print on each case, five tiers deep.
    uint32_t cartons(int kind) {
        return yard.item("Wrapped cartons " + std::to_string(kind), [&](Prototype &p) {
            Rig r{p.meshes[0], board, carton};
            Rng g(yard.seed.child("cases", kind));
            const std::array<std::array<int, 3>, 3> plan{{{3, 2, 4}, {2, 2, 3}, {4, 3, 5}}};
            auto [nx, ny, nz] = plan[kind];
            float W = 1.17f, D = .97f, H = kind == 2 ? 1.15f : 1.22f, w = W / nx, d = D / ny, h = H / nz;
            MaterialId tape = paper;
            for (int k = 0; k < nz; k++)
                for (int j = 0; j < ny; j++)
                    for (int i = 0; i < nx; i++) {
                        float jx = g.range(-.004f, .004f), jy = g.range(-.004f, .004f), yaw = g.range(-.008f, .008f), tint = g.range(-.45f, .4f);
                        if (k && k < nz - 1 && i && i < nx - 1 && j && j < ny - 1) continue;
                        Vec3 c{(i + .5f) * w - .5f * W + jx, (j + .5f) * d - .5f * D + jy, PZ + (k + .5f) * h};
                        Rig b = r.in(Mat4::translation(c) * Mat4::rotation_z(yaw));
                        b.box({}, {w - .006f, d - .006f, h - .004f}, .006f, tint);
                        if (k == nz - 1) {
                            b.of(board_edge).box({0, 0, .5f * h - .0018f}, {w - .02f, .004f, .0012f});
                            b.of(tape).box({0, 0, .5f * h - .0012f}, {w - .008f, .05f, .0012f});
                        }
                        for (int f = 0; f < 4; f++) {
                            bool lengthwise = f % 2 == 0;
                            if ((f == 0 && j < ny - 1) || (f == 2 && j) || (f == 1 && i < nx - 1) || (f == 3 && i)) continue;
                            Vec3 n = f == 0 ? Y : f == 1 ? X : f == 2 ? -Y : -X;
                            float half = lengthwise ? .5f * d : .5f * w, span = lengthwise ? w : d;
                            Rig e = b.in(elevation(n * (half - .0024f), n));
                            Sheet s = Sheet::flat({}, -.5f * span, .5f * span);
                            Rig ink = e.of(board_edge).as(label);
                            if (kind == 1) {
                                // Double-wall bulk cases: big stencil and arrows.
                                ink.print(s, text("BX" + std::to_string(40 + kind), {-.4f * span, -.02f}, .085f, .16f), .0008f, .2f);
                                for (float x : {.2f, .31f}) ink.print(s, {{{x * span, .01f}, {x * span + .045f, .01f}, {x * span + .0225f, .055f}}, rect(x * span + .015f, -.05f, x * span + .03f, .01f)}, .0008f, .2f);
                            } else {
                                ink.print(s, {rect(-.4f * span, .24f * h, -.05f * span, .29f * h), rect(-.4f * span, .16f * h, -.16f * span, .19f * h)}, .0008f, .2f);
                            }
                            if (!lengthwise || kind != 1) e.of(tape).as(carton).print(s, {rect(-.024f, .5f * h - .06f, .024f, .5f * h - .006f), rect(-.024f, -.5f * h + .006f, .024f, -.5f * h + .06f)}, .0006f, .2f);
                            bool tag = (i + j + k + f + kind) % 3 == 0;
                            if (tag) e.of(paper).as(label).print(s, {rect(.08f * span, -.36f * h, .38f * span, -.02f * h)}, .0008f, .2f);
                            if (tag) for (int q = 0; q < 9; q++) {
                                float x = (.1f + .028f * q) * span;
                                ink.print(s, {rect(x, -.31f * h, x + (.006f + .011f * hash_float(q + 5 * i)) * span, -.12f * h)}, .0014f, .3f);
                            }
                        }
                    }
            // Film pulled round the stack: hoop ridges from the wrapper's
            // spiral, tented corners and a loose rope at the foot.
            Mesh m;
            m.name = "Stretch film";
            m.default_material = kind == 2 ? milky : wrap;
            m.default_part = film;
            constexpr int around = 96, tall = 46;
            Vec3 o = g.unit_sphere() * 23;
            for (int j = 0; j <= tall; j++)
                for (int i = 0; i <= around; i++) {
                    float t = 4.f * (i % around) / around, u = t - std::floor(t), v = float(j) / tall;
                    int side = int(t);
                    float hx = .5f * W + .004f, hy = .5f * D + .004f, s = 2 * u - 1;
                    Vec3 q = side == 0 ? Vec3{s * hx, -hy, 0} : side == 1 ? Vec3{hx, s * hy, 0} : side == 2 ? Vec3{-s * hx, hy, 0} : Vec3{-hx, -s * hy, 0};
                    Vec3 n = normalize(q / Vec3{hx, hy, 1});
                    float pull = std::abs(gradient_noise(Vec3{t * 1.6f, v * 21 + t * .7f, 0} + o)) + .5f * std::abs(gradient_noise(Vec3{t * 5, v * 44 + t * 2, 3} + o));
                    q = q + n * (.0035f + .0125f * pull + .004f * std::exp(-v * 18));
                    q.z = PZ - .045f + v * (H + .043f);
                    m.positions.push_back(q);
                    uint32_t k = j * (around + 1) + i;
                    if (i < around && j < tall) m.indices.insert(m.indices.end(), {k, k + 1, k + around + 2, k, k + around + 2, k + around + 1});
                }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
        });
    }

    // Kiln pack of 9 x 4 headers per course, laid with fork voids and banded.
    void bricks(const Mat4 &xf, int kind) {
        constexpr float L = .194f, W = .092f, H = .057f;
        std::array<uint32_t, 4> unit;
        for (int i = 0; i < 4; i++)
            unit[i] = yard.item("Extruded brick " + std::to_string(i), [&](Prototype &p) {
                Rig r{p.meshes[0], clay, brick};
                r.box({}, {L, W, H}, .0022f);
                Vec3 o = Rng(yard.seed.child("kiln", i)).unit_sphere() * 9;
                for (auto &a : p.meshes[0].attrs) a.wear = .1f;
                for (size_t k = 0; k < p.meshes[0].positions.size(); k++) p.meshes[0].attrs[k].color_jitter = gradient_noise(p.meshes[0].positions[k] * 21 + o);
            });
        Rng g(yard.seed.child("pack", kind));
        Vec3 batch{g.range(.86f, 1.12f), 1, 1};
        batch.y = batch.z = g.range(.84f, 1.14f);
        for (int k = 0; k < 13; k++)
            for (int j = 0; j < 10; j++)
                for (int i = 0; i < 6; i++) {
                    float jx = g.range(-.0022f, .0022f), jy = g.range(-.0022f, .0022f), yaw = g.range(-.008f, .008f), tone = g.range(.72f, 1.18f);
                    int v = g.range_int(0, 3);
                    bool skin = i == 0 || i == 5 || j == 0 || j == 9 || k == 12;
                    bool fork = k == 3 && (j == 2 || j == 7);
                    if (!skin || fork) continue;
                    InstanceState st;
                    st.tint_scale = batch * tone;
                    st.nir_scale = tone;
                    yard.place(unit[v], xf * at((i - 2.5f) * .1955f + jx, (j - 4.5f) * .0945f + jy, PZ + (k + .5f) * .0582f) * Mat4::rotation_z(yaw), st);
                }
        uint32_t ties = yard.item("Brick bands", [&](Prototype &p) {
            Rig r{p.meshes[0], band, strap};
            float hx = 3 * .1955f + .002f, hy = 5 * .0945f + .002f, z0 = PZ, z1 = PZ + 13 * .0582f + .002f;
            r.of(dark).box({0, 0, PZ + .36f}, {2 * hx - .24f, 2 * hy - .24f, .68f});
            for (float x : {-.39f, 0.f, .39f}) hoop(r, {x - .008f, x + .008f}, hy, z0, z1, false);
            for (float y : {-.236f, .236f}) hoop(r, {y - .008f, y + .008f}, hx, z0, z1, true);
        });
        yard.place(ties, xf);
    }

    // Tensioned flat strap over the top and down both sides, with a crimp.
    void hoop(const Rig &r, Vec2 w, float half, float z0, float z1, bool along) const {
        float m = .5f * (w.x + w.y), b = w.y - w.x;
        Rig q = along ? r.in(Mat4::rotation_z(-kHalfPi)) : r;
        for (float s : ends) q.box({m, s * half, .5f * (z0 + z1)}, {b, .0014f, z1 - z0});
        q.box({m, 0, z1}, {b, 2 * half, .0014f});
        q.of(zinc).box({m, .18f * half, z1 + .0016f}, {b * 1.25f, .042f, .0028f}, .001f);
    }

    uint32_t drums(int kind) {
        const std::array<MaterialId, 3> skin{blue, black, red}, lid{blue, white, black};
        return yard.item("Drum " + std::to_string(kind), [&](Prototype &p) {
            Rig r{p.meshes[0], skin[kind], drum};
            // Body with two swaged hoops, corrugations and rolled chimes.
            Poly s;
            constexpr float R = .2875f, H = .876f;
            s.push_back({R - .004f, .012f});
            for (int i = 0; i <= 90; i++) {
                float z = .02f + (H - .04f) * i / 90;
                float bead = .0085f * (std::exp(-std::pow((z - .295f) / .0105f, 2.f)) + std::exp(-std::pow((z - .58f) / .0105f, 2.f)));
                float ripple = z > .655f && z < .8f ? .0016f * std::sin((z - .655f) / .145f * 5 * kTwoPi) : 0;
                s.push_back({R + bead + ripple, z});
            }
            s.push_back({R - .004f, H - .012f});
            Mesh &m = p.meshes[0];
            r.turn(s, 56, true);
            // Panel knocks, kept clear of the stiff chimes.
            Vec3 o = Rng(yard.seed.child("drum", kind)).unit_sphere() * 17;
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 &q = m.positions[i];
                float dent = std::max(0.f, gradient_noise(q * 3.4f + o) - .24f) * smoothstep(.03f, .12f, std::min(q.z, H - q.z));
                q = q - m.normals[i] * (.05f * dent);
            }
            geom_ops::compute_normals(m);
            for (float z : {.0f, H}) r.turn({{R - .005f, z - (z > 0 ? .02f : 0)}, {R + .005f, z - (z > 0 ? .018f : -.002f)}, {R + .007f, z - (z > 0 ? .008f : -.01f)}, {R + .001f, z + (z > 0 ? .0f : .02f)}, {R - .007f, z - (z > 0 ? .006f : -.016f)}, {R - .009f, z - (z > 0 ? .021f : 0)}}, 56, true);
            Rig top = r.of(lid[kind]);
            top.turn({{R - .006f, H - .02f}, {R - .03f, H - .022f}, {R - .036f, H - .017f}, {.1f, H - .015f}, {0, H - .014f}}, 48, true);
            top.of(zinc).drum({.2f, 0, H - .018f}, {.2f, 0, H + .001f}, .036f, .034f, 20);
            top.of(zinc).drum({-.21f, 0, H - .018f}, {-.21f, 0, H - .002f}, .02f, .019f, 16);
            top.of(zinc).box({.2f, 0, H + .002f}, {.05f, .009f, .006f}, .001f);
            // Curved shipping label.
            Mesh tag;
            tag.default_material = paper;
            tag.default_part = label;
            for (int j = 0; j < 2; j++)
                for (int i = 0; i <= 10; i++) {
                    float a = 1.25f + .062f * i;
                    tag.positions.push_back({(R + .0016f) * std::cos(a), (R + .0016f) * std::sin(a), .37f + .15f * j});
                    if (i < 10 && !j) tag.indices.insert(tag.indices.end(), {uint32_t(i), uint32_t(i + 1), uint32_t(i + 12), uint32_t(i), uint32_t(i + 12), uint32_t(i + 11)});
                }
            geom_ops::compute_normals(tag);
            r.add(tag);
            Mat4 f = elevation(Vec3{std::cos(1.56f), std::sin(1.56f), 0} * (R + .0024f) + Z * .445f, normalize(Vec3{std::cos(1.56f), std::sin(1.56f), 0}));
            r.of(red).as(label).in(f).print(Sheet::flat({}, -.1f, .1f), {{{0, -.035f}, {.035f, 0}, {0, .035f}, {-.035f, 0}}}, .001f, .3f);
        });
    }

    void drum_load(const Mat4 &xf, int kind, int salt) {
        Rng g(yard.seed.child("drums", salt));
        for (int i = 0; i < 4; i++) {
            float jx = g.range(-.008f, .008f), jy = g.range(-.006f, .006f), turn = g.uniform() * kTwoPi, tone = g.range(.86f, 1.1f);
            int k = g.chance(.14f) ? (kind + 1) % 3 : kind;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            yard.place(drums(k), xf * at((i % 2 - .5f) * .598f + jx, (i / 2 - .5f) * .592f + jy, PZ) * Mat4::rotation_z(turn), st);
        }
        uint32_t belt = yard.item("Drum belt", [&](Prototype &p) {
            Rig r{p.meshes[0], band, strap};
            Path loop;
            for (int c = 0; c < 4; c++)
                for (int i = 0; i <= 8; i++) {
                    float a = c * kHalfPi + kHalfPi * i / 8, sx = c == 0 || c == 3 ? 1 : -1, sy = c < 2 ? 1 : -1;
                    loop.push_back({sx * .299f + .2905f * std::cos(a), sy * .296f + .2905f * std::sin(a), 0});
                }
            loop.push_back(loop.front());
            for (float z : {.44f, .735f})
                for (size_t i = 0; i + 1 < loop.size(); i++) r.bar(rect(-.0008f, -.0095f, .0008f, .0095f), loop[i] + Z * (PZ + z), loop[i + 1] + Z * (PZ + z), Z, 1);
        });
        yard.place(belt, xf);
    }

    // 1000 litre composite tote: blown bottle, tube cage, steel pallet.
    uint32_t ibc(int kind) {
        return yard.item("IBC tote " + std::to_string(kind), [&](Prototype &p) {
            constexpr float LX = 1.2f, LY = 1, base = .155f, top = 1.145f;
            float fill = kind ? .42f : .87f;
            p.meshes.reserve(2); // Both rigs below hold references.
            Rig r{p.meshes[0], zinc, cage};
            // Pallet: formed deck on nine feet and three skids.
            r.box({0, 0, base - .012f}, {LX, LY, .02f}, .003f);
            for (float x : {-.53f, 0.f, .53f})
                for (float y : {-.43f, 0.f, .43f}) r.of(poly).box({x, y, .073f}, {.13f, .13f, .118f}, .012f);
            for (float y : {-.43f, 0.f, .43f}) r.bar(tubing(.1f, .016f, .003f), {-.5f * LX, y, .009f}, {.5f * LX, y, .009f}, Z, .15f);
            // Bottle section is a rounded rectangle, bellied between hoops.
            Rig b{p.meshes.emplace_back(), hdpe, tote};
            p.meshes.back().name = "Blow-moulded bottle";
            constexpr int around = 72;
            const int rows = 40;
            Mesh m;
            m.default_material = hdpe;
            m.default_part = tote;
            for (int j = 0; j <= rows; j++)
                for (int i = 0; i <= around; i++) {
                    float v = float(j) / rows, a = kTwoPi * (i % around) / around, c = std::cos(a), s = std::sin(a);
                    float shoulder = std::pow(std::min(1.f, std::min(v, 1 - v) / .085f), .45f);
                    float e = 9, k = std::pow(std::pow(std::abs(c), e) + std::pow(std::abs(s), e), -1 / e);
                    float ribs = .006f * std::sin(v * kTwoPi * 5), inset = .13f * (1 - shoulder);
                    m.positions.push_back({c * k * (.565f - inset + ribs), s * k * (.465f - inset + ribs), base + .004f + v * (top - base - .03f)});
                    uint32_t q = j * (around + 1) + i;
                    if (i < around && j < rows) m.indices.insert(m.indices.end(), {q, q + 1, q + around + 2, q, q + around + 2, q + around + 1});
                }
            uint32_t centre = m.positions.size();
            m.positions.push_back({0, 0, top - .02f});
            for (uint32_t i = 0; i < around; i++) m.indices.insert(m.indices.end(), {rows * (around + 1u) + i, rows * (around + 1u) + i + 1, centre});
            m.face_materials.assign(m.triangle_count(), hdpe);
            for (size_t f = 0; f < m.triangle_count(); f++) {
                float z = (m.positions[m.indices[3 * f]].z + m.positions[m.indices[3 * f + 1]].z + m.positions[m.indices[3 * f + 2]].z) / 3;
                if (z < base + fill * (top - base)) m.face_materials[f] = liquid;
            }
            geom_ops::compute_normals(m);
            // Split shading vertices where the contents begin.
            Mesh wet = m, dry = m;
            for (Mesh *q : {&wet, &dry}) {
                q->indices.clear();
                for (size_t f = 0; f < m.triangle_count(); f++)
                    if ((m.face_materials[f] == liquid) == (q == &wet)) q->indices.insert(q->indices.end(), {m.indices[3 * f], m.indices[3 * f + 1], m.indices[3 * f + 2]});
                q->face_materials.clear();
                q->default_material = q == &wet ? liquid : hdpe;
                b.add(*q);
            }
            // Screw cap on a raised neck.
            Rig cap = r.of(poly).as(tote);
            b.turn({{.12f, top - .03f}, {.105f, top - .005f}, {.095f, top + .012f}}, 32, true);
            cap.drum({0, 0, top + .004f}, {0, 0, top + .036f}, .1f, .098f, 32);
            for (int i = 0; i < 12; i++) cap.box({.1f * std::cos(i * .5236f), .1f * std::sin(i * .5236f), top + .02f}, {.012f, .012f, .03f}, .003f);
            cap.of(red).drum({0, 0, top + .036f}, {0, 0, top + .048f}, .032f, .03f, 16);
            // Welded cage: uprights inside, hoops outside, a flattened crossing.
            constexpr float hx = .592f, hy = .492f, tube = .0085f;
            for (int k = 0; k < 6; k++) {
                float z = lerpf(base + .02f, top - .015f, k / 5.f), c = .06f;
                Path loop;
                for (int q = 0; q < 4; q++)
                    for (int i = 0; i <= 4; i++) {
                        float a = q * kHalfPi + kHalfPi * i / 4, sx = q == 0 || q == 3 ? 1 : -1, sy = q < 2 ? 1 : -1;
                        loop.push_back({sx * (hx - c) + c * std::cos(a), sy * (hy - c) + c * std::sin(a), z});
                    }
                loop.push_back(loop.front());
                r.pipe(loop, k == 5 ? .0115f : tube, 8);
            }
            auto upright = [&](float x, float y) { r.rod({x, y, base - .01f}, {x, y, top - .015f}, tube, 8, .12f); };
            for (int i = 0; i < 8; i++)
                for (float s : ends) upright((i - 3.5f) * .145f, s * (hy - .014f));
            for (int i = 0; i < 6; i++)
                for (float s : ends) upright(s * (hx - .014f), (i - 2.5f) * .155f);
            for (float x : {-.29f, .29f}) r.pipe({{x, -hy, top - .015f}, {x, -hy + .03f, top + .014f}, {x, hy - .03f, top + .014f}, {x, hy, top - .015f}}, .0115f, 8);
            // Data plate and hazard label on the front lattice.
            Rig f = r.in(elevation(Y * (hy + .012f), Y));
            f.box({0, .72f, -.001f}, {.4f, .3f, .002f});
            f.of(paper).as(label).box({-.07f, .72f, .001f}, {.22f, .24f, .001f});
            Sheet s = Sheet::flat({}, -.3f, .3f);
            Rig ink = f.of(poly).as(label);
            for (int i = 0; i < 6; i++) ink.print(s, {rect(-.165f, .8f - .03f * i, -.165f + .17f * (.5f + .5f * hash_float(i + 60)), .81f - .03f * i)}, .0022f, .4f);
            ink.of(kind ? red : blue).print(s, {{{.115f, .67f}, {.165f, .72f}, {.115f, .77f}, {.065f, .72f}}}, .0022f, .4f);
            // Butterfly valve in the front skirt with a dust cap.
            Rig v = f.of(poly).as(tote).in(at(0, base + .065f, 0));
            v.rod({0, 0, -.12f}, {0, 0, .045f}, .038f, 20);
            v.rod({0, 0, .045f}, {0, 0, .075f}, .046f, 20);
            v.of(red).rod({0, 0, .075f}, {0, 0, .09f}, .042f, 20);
            v.of(red).box({.0f, .058f, .02f}, {.13f, .012f, .022f}, .003f);
            v.rod({0, .02f, .02f}, {0, .06f, .02f}, .013f, 10);
        });
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "palletized_freight_yard_stack";
    out.category = "structure.logistics";
    Yard yard(out, seed, env);
    Freight load(yard);
    constexpr float hx = 4, hy = 3;
    enum Kind { Carton, Brick, Drum, Tote };
    struct Bay { Kind kind; int variant, high; };
    // Rows run along X; heavy and low loads stand on the sunny side.
    const std::array<Bay, 12> plan{{
        {Tote, 0, 2}, {Carton, 0, 2}, {Drum, 0, 2}, {Carton, 1, 1},
        {Carton, 2, 2}, {Brick, 0, 1}, {Tote, 1, 1}, {Drum, 2, 2},
        {Brick, 1, 1}, {Tote, 0, 1}, {Drum, 1, 1}, {Carton, 0, 2},
    }};
    float loose = clampf(params.get_float("jitter", 1), 0, 3) * (1 + env.wind_damage);
    float mass = 0;
    std::array<Vec2, 12> spot;
    for (int i = 0; i < 12; i++) {
        const Bay &b = plan[i];
        Rng r(seed.child("bay", i));
        float dx = r.normal(0, .035f) * loose, dy = r.normal(0, .035f) * loose, yaw = r.normal(0, .03f) * loose;
        spot[i] = {(1.5f - i % 4) * 1.72f + dx, (1 - i / 4) * 1.62f + dy};
        const std::array<float, 4> heights{load.PZ + (b.variant == 2 ? 1.156f : 1.226f), load.PZ + .762f, load.PZ + .877f, 1.161f};
        for (int k = 0; k < b.high; k++) {
            float sx = k * r.normal(0, .014f), sy = k * r.normal(0, .014f), turn = k * r.normal(0, .012f), tone = r.range(.72f, 1.12f);
            int stock = r.range_int(0, 2);
            Mat4 xf = at(spot[i].x + sx, spot[i].y + sy, k * heights[b.kind]) * Mat4::rotation_z(yaw + turn);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            if (b.kind != Tote) yard.place(load.pallet(stock), xf, st);
            st.tint_scale = Vec3(r.range(.92f, 1.06f));
            if (b.kind == Carton) yard.place(load.cartons(b.variant), xf, st), mass += 420;
            if (b.kind == Brick) load.bricks(xf, i), mass += 1380;
            if (b.kind == Drum) load.drum_load(xf, b.variant, i * 2 + k), mass += 790;
            if (b.kind == Tote) yard.place(load.ibc(b.variant), xf, st), mass += b.variant ? 510 : 960;
        }
    }

    float wear = yard.wear;
    Vec3 shift = yard.shift;
    MaterialId paste = yard.paste("laydown_concrete", {.225f, .212f, .184f}, .255f);
    yard.slab(paste, load.slab, {-hx, -hy}, {hx, hy}, .05f, .4f, "Laydown slab", [&](Vec3 &p, Vec4 &c, SurfaceAttrs &a) {
        float grit = gradient_noise(p * 9 + shift), broad = fbm(p * 1.1f + shift, 4), under = 0, drip = 0;
        for (int i = 0; i < 12; i++) {
            Vec2 d{std::abs(p.x - spot[i].x) - .61f, std::abs(p.y - spot[i].y) - .51f};
            float e = std::max(d.x, d.y);
            under = std::max(under, smoothstep(.06f, -.06f, e));
            if (plan[i].kind == Drum || plan[i].kind == Tote)
                drip = std::max(drip, smoothstep(.12f, .42f, .45f + 1.1f * fbm(p * 2.6f + shift, 3) - 1.3f * std::max(0.f, e)) * smoothstep(-.3f, .02f, e));
        }
        // Lift truck tyres turn in the two aisles.
        float tyre = 0;
        for (float y : {-.92f, -.62f, .7f, .98f}) tyre = std::max(tyre, std::exp(-std::pow((p.y - y - .09f * std::sin(1.4f * p.x + y)) / .07f, 2.f)));
        tyre *= smoothstep(-.3f, .3f, broad + .5f * grit);
        float dust = smoothstep(.0f, .4f, fbm(p * 2.2f + shift * 2, 4)) * (1 - under);
        c = c * (1 - .3f * under * wear) * (1 - .5f * wear * tyre) * (1 - .62f * wear * drip);
        c = Vec4(lerp(c.xyz(), {.17f, .105f, .07f}, .35f * wear * dust * smoothstep(.5f, -1.5f, p.y) * (p.x > 0 ? 1.f : .3f)), c.w);
        float joint = std::min(std::abs(p.x), std::abs(p.y));
        if (joint < .026f) c = c * .45f, p.z -= .01f;
        a.moisture = std::max(a.moisture, .35f * wear * drip);
        a.wear = .15f * wear;
    });
    // Spalled brick, offcuts and a dropped band round the feet of the stacks.
    for (int i = 0; i < 26; i++) {
        Rng r(seed.child("spall", i));
        const Vec2 &c = spot[i % 2 ? 5 : 8];
        float a = r.uniform() * kTwoPi, d = r.range(.72f, 1.02f), size = r.range(.1f, .42f), yaw = r.uniform() * kTwoPi, tone = r.range(.7f, 1.1f);
        InstanceState st;
        st.tint_scale = Vec3(tone);
        yard.place(yard.stock.at("Extruded brick " + std::to_string(i % 4)), at(c.x + d * std::cos(a), c.y + .8f * d * std::sin(a), .02f * size) * Mat4::rotation_z(yaw) * Mat4::rotation_x(.4f) * Mat4::scale({.4f * size, size, size}), st);
    }
    yard.verge({-hx, -hy}, {hx, hy}, -.05f, 1.1f);
    yard.grade({-hx, -hy}, {hx, hy}, -.05f, mat_id(B::AsphaltWeathered));
    auto &t = out.terrain_hint;
    t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
    t.accent_radius = 7;
    t.patch_radius = 24;
    t.slope_deg = .5f;
    t.relief_amplitude = .06f;
    t.grass_density = .08f;
    t.preferred_camera_dist = 11;
    t.preferred_target_z = 1.1f;
    out.estimated_mass_kg = mass + 4 * hx * hy * .2 * 2380;
    yard.finalize();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("palletized_freight_yard_stack", "structure.logistics",
                    "Laydown slab with eighteen pallet loads of wrapped cartons, banded brick, steel drums and caged HDPE totes",
                    generate_asset)
