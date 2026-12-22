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

struct Livery {
    std::string key;
    Coat paint;
    Vec3 ink;
    std::string line, owner;
};

// Scrubbed-down shipping line palettes. Reflectances are linear and include
// the slight chalking of a repainted box in its second service life.
const std::array<Livery, 5> liveries = {{
    {"oxblood", {{.128f, .019f, .014f}, .26f, 1, .8f, .9f}, {.6f, .57f, .5f}, "SIERRA LINE", "BSKU"},
    {"navy", {{.011f, .026f, .072f}, .07f, .9f, .8f, .9f}, {.62f, .61f, .57f}, "TIDEWAY", "TDWU"},
    {"forest", {{.014f, .059f, .032f}, .15f, .95f, .8f, .9f}, {.6f, .57f, .42f}, "NORDFELL", "NDFU"},
    {"ochre", {{.33f, .132f, .014f}, .4f, 1, .9f, .8f}, {.035f, .034f, .036f}, "HALDEN", "HLDU"},
    {"grey", {{.2f, .206f, .2f}, .235f, 1.1f, 1, .5f}, {.05f, .075f, .13f}, "PORTMERE", "PMRU"},
}};

// Dry freight container built to ISO 668, doors at +Y, resting on z = 0.
struct Container {
    static constexpr float W = 2.438f, H = 2.591f;
    Yard &yard;
    PartId shell, frame, doors, gear, marks;
    MaterialId epdm, zinc, hollow, plate;
    std::string number, digit, type;

    explicit Container(Yard &y) : yard(y) {
        shell = y.out.register_part("Corrugated shell panels", "container.panel");
        frame = y.out.register_part("Corner posts, rails and castings", "container.frame");
        doors = y.out.register_part("Double swing doors", "container.door");
        gear = y.out.register_part("Locking bars, cams and hinges", "container.hardware");
        marks = y.out.register_part("Identification marks and plates", "container.marking");
        epdm = y.finish("door_gasket_epdm", {{.021f, .02f, .019f}, .034f, 0, .35f}, .78f);
        zinc = y.finish("lockrod_zinc", {{.3f, .31f, .315f}, .25f, .75f, .7f}, .45f, .72f);
        hollow = y.finish("casting_cavity", {{.016f, .012f, .01f}, .02f}, .9f);
        plate = y.finish("approval_plate", {{.5f, .5f, .49f}, .48f, 0, .6f}, .36f, .6f);
    }

    static std::array<Vec3, 8> corners(float half) {
        std::array<Vec3, 8> c;
        for (int i = 0; i < 8; i++)
            c[i] = {(i & 1 ? 1 : -1) * (.5f * W - .081f), (i & 2 ? 1 : -1) * (half - .089f), i & 4 ? H - .059f : .059f};
        return c;
    }
    // The door sheet is developed vertically, so its lettering is laid on its side.
    static std::vector<Poly> turned(std::vector<Poly> art) {
        for (auto &p : art)
            for (auto &q : p) q = {q.y, -q.x};
        return art;
    }
    // Owner code, serial and boxed check digit, set out from the left.
    void identify(const Rig &pen, const Sheet &s, Vec2 o, float h, bool door = false) const {
        std::vector<Poly> art = text(number, o, h);
        Vec2 c{o.x + text_width(number, h) + .42f * h, o.y}, a = c - Vec2(.17f * h), b = c + Vec2{.83f * h, 1.17f * h};
        for (auto &p : text(digit, c, h)) art.push_back(p);
        stroke(art, {{.5f * (a.x + b.x), a.y}, a, {a.x, b.y}, b, {b.x, a.y}, {.5f * (a.x + b.x), a.y}}, .07f * h);
        pen.print(s, door ? turned(art) : art);
    }

    // Fittings are left out for copies that instance the shared set.
    void build(Mesh &mesh, const Livery &l, bool forty, Seed key, float coarse = 1, bool fittings = true) {
        constexpr float du = .035f, dv = .032f;
        Rng r(key);
        float L = forty ? 12.192f : 6.058f, half = .5f * L;
        Vec3 tone = l.paint.rgb * r.range(.84f, 1.14f);
        Coat paint = l.paint;
        paint.rgb = tone;
        paint.rust *= r.range(.86f, 1.12f);
        std::string id = l.key + std::to_string(key.value % 100000);
        MaterialId skin = yard.finish("corten_" + id, paint, .5f, 0, .1f);
        Coat dark = paint;
        dark.rgb = tone * .88f;
        dark.rust *= 1.22f;
        MaterialId rails = yard.finish("frame_" + id, dark, .53f, 0, .08f);
        MaterialId ink = yard.finish("ink_" + id, {l.ink, luminance(l.ink) * 1.02f, .95f * paint.rust, .8f, .5f}, .55f);
        Rig body{mesh, skin, shell, {}, coarse}, steel{mesh, rails, frame, {}, coarse}, print{mesh, ink, marks, {}, coarse};
        int serial = r.range_int(200000, 989999);
        number = l.owner + " " + std::to_string(serial);
        digit = std::to_string(check_digit(l.owner + std::to_string(serial)));
        type = forty ? "42G1" : "22G1";
        // Forklift and spreader knocks, broad enough to read as sprung panel.
        Vec3 shake = r.unit_sphere() * 31;
        auto dents = [&](float amount, float face) {
            return [=, wear = yard.wear](float u, float v) {
                float knock = std::max(0.f, gradient_noise(Vec3{u * 1.3f, v * 1.7f, face} + shake) - .2f);
                return -amount * (.25f + .75f * wear) * (knock * 2.2f + .12f * gradient_noise(Vec3{u, v, face} * 4.f + shake));
            };
        };

        if (fittings)
            for (Vec3 c : corners(half)) casting(steel, c, hollow);
        for (float x : ends) {
            float px = x * (.5f * W - .003f);
            // Corner posts, pressed at the front and a heavy channel at the doors.
            steel.bar(tubing(.1f, .11f, .012f), {px - x * .05f, half - .058f, .11f}, {px - x * .05f, half - .058f, H - .11f}, Y, .08f);
            steel.bar(tubing(.078f, .094f, .01f), {px - x * .04f, -half + .052f, .11f}, {px - x * .04f, -half + .052f, H - .11f}, Y, .08f);
            steel.bar(tubing(.06f, .062f, .006f), {px - x * .03f, -half + .17f, H - .042f}, {px - x * .03f, half - .17f, H - .042f}, Z, .11f);
            // Bottom rail, broken by the fork pockets of a twenty.
            auto rail = [&](float a, float b) {
                steel.bar(rect(-.017f, -.08f, .017f, .08f), {px - x * .017f, a, .097f}, {px - x * .017f, b, .097f}, Z, .1f);
                steel.bar(rect(-.04f, -.004f, .04f, .004f), {px - x * .04f, a, .021f}, {px - x * .04f, b, .021f}, Z, .1f);
            };
            float end = half - .17f;
            if (forty) rail(-end, end);
            else {
                rail(-end, -1.205f), rail(-.845f, .845f), rail(1.205f, end);
                for (float y : ends) {
                    steel.bar(rect(-.017f, -.02f, .017f, .02f), {px - x * .017f, y * 1.025f - .18f, .157f}, {px - x * .017f, y * 1.025f + .18f, .157f}, Z, .09f);
                    steel.of(hollow).box({px - x * .16f, y * 1.025f, .077f}, {.26f, .36f, .118f});
                }
            }
        }
        for (float y = -half + .3f; y < half - .2f; y += .305f)
            steel.box({0, y, .088f}, {W - .09f, .045f, .122f});
        steel.box({0, 0, .162f}, {W - .1f, L - .2f, .022f});

        // Long walls: 1.6 mm sheet, 36 mm deep, seam welded into both rails.
        for (float x : ends) {
            Mat4 f = elevation(X * (x * (.5f * W - .008f)), X * x);
            Sheet wall = Sheet::trapezoid(f, -half + .09f, half - .1f, .072f, .068f, .07f, .036f);
            wall.dent = dents(.022f, x * 3);
            body.skin(wall, .175f, H - .07f, du, dv);
            float right = half - .33f - (text_width(number, .11f) + .15f);
            identify(print, wall, {right, 2.16f}, .11f);
            print.print(wall, text(type, {right, 1.98f}, .11f));
            float size = forty ? .86f : .46f, span = text_width(l.line, size), edge = forty ? -.55f : -.5f;
            float start = edge - .5f * span + (forty ? 0 : -.1f);
            print.print(wall, text(l.line, {start, forty ? .95f : 1.12f}, size, .19f));
            // Cast vents under the top rail.
            for (float y : ends) {
                Rig v = body.of(rails).in(f * at(y * (half - .72f), 2.35f, 0));
                v.box({0, 0, .001f}, {.24f, .1f, .024f}, .008f);
                for (int i = 0; i < 6; i++) v.of(hollow).box({-.085f + .034f * i, -.004f, .014f}, {.014f, .062f, .002f});
            }
            // Tack-welded lashing rings low on the rail.
            for (int i = 0; i < (forty ? 8 : 4); i++) {
                float y = lerpf(-half + 1, half - 1, i / (forty ? 7.f : 3.f));
                steel.box({x * (.5f * W - .003f), y, .183f}, {.012f, .07f, .014f}, .003f);
            }
        }

        // Die-stamped roof, cambered to shed water toward the rails.
        Mat4 up = Mat4::from_basis(Y, -X, Z, Z * (H - .012f));
        Sheet roof = Sheet::trapezoid(up, -half + .13f, half - .13f, .091f, .0135f, .091f, .02f * (1 - .85f * yard.env.snow_load));
        roof.folds.front().u0 = -half + .1f, roof.folds.back().u1 = half - .1f;
        auto knocks = dents(.02f, 11);
        roof.dent = [=, snow = yard.env.snow_load](float u, float v) {
            float w = 1 - std::pow(std::abs(v) / 1.17f, 2.f);
            return .007f * w + w * knocks(u, v) + .05f * snow * w;
        };
        body.skin(roof, -1.165f, 1.165f, du * 3, 2.2f * dv);
        for (float y : ends) steel.of(skin).box({0, y * (half - .19f), H - .0105f}, {W - .34f, .22f, .006f}, .002f);
        identify(print, roof, {half - 3.75f, -.15f}, .3f);

        // Blind end, deeper section.
        {
            Mat4 f = elevation(Y * (-half + .012f), -Y);
            Sheet end = Sheet::trapezoid(f, -.5f * W + .085f, .5f * W - .085f, .11f, .018f, .104f, .0457f);
            end.dent = dents(.02f, 7);
            body.skin(end, .13f, H - .1f, 1.4f * du, 1.4f * dv);
            float w = text_width(number, .1f);
            identify(print, end, {.98f - w - .14f, 2.17f}, .1f);
            print.print(end, text(type, {.98f - w - .14f, 2.02f}, .1f));
            steel.bar(tubing(.07f, .12f, .008f), {-1.06f, -half + .05f, H - .075f}, {1.06f, -half + .05f, H - .075f});
            steel.bar(tubing(.07f, .13f, .008f), {-1.06f, -half + .05f, .084f}, {1.06f, -half + .05f, .084f});
        }
        Rig rear = body.as(doors).in(elevation(Y * half, Y));
        doorway(rear, rails, ink, forty, l);
        if (fittings) lockrods(rear.of(zinc).as(gear), r);
    }

    void doorway(const Rig &a, MaterialId rails, MaterialId ink, bool forty, const Livery &l) {
        Rig steel = a.of(rails).as(frame), rubber = a.of(epdm);
        // Header with its rain gutter, and the sill.
        steel.bar(tubing(.1f, .115f, .008f), {-1.06f, H - .072f, -.058f}, {1.06f, H - .072f, -.058f}, Y, .09f);
        steel.bar(rect(-.02f, -.003f, .02f, .003f), {-1.05f, H - .012f, -.004f}, {1.05f, H - .012f, -.004f}, Y, .09f);
        steel.bar(tubing(.1f, .124f, .008f), {-1.06f, .078f, -.058f}, {1.06f, .078f, -.058f}, Y, .09f);
        rubber.box({0, 1.3f, -.105f}, {2.28f, 2.4f, .01f});
        constexpr float lo = .152f, hi = H - .138f, edge = 1.1f;
        for (float s : ends) {
            float in = s * .012f;
            for (float x : {in + s * .034f, s * (edge - .034f)})
                a.bar(tubing(.068f, .046f, .005f), {x, lo, -.064f}, {x, hi, -.064f}, Z, .07f);
            for (float y : {lo + .045f, hi - .045f})
                a.bar(tubing(.046f, .09f, .005f), {in, y, -.064f}, {s * edge, y, -.064f}, Y, .07f);
            // Leaf panel with three pressed horizontal swages. The sheet is
            // developed up the door, so lettering turns through a right angle.
            Sheet leaf{{}, Mat4::from_basis(Y, -X, Z, {0, 0, -.05f}), {}};
            float v = lo + .08f;
            auto fold = [&](float w, float p, float q) { leaf.folds.push_back({v, v + w, p, q}), v += w; };
            fold(.235f, 0, 0);
            for (int i = 0; i < 3; i++) {
                fold(.045f, 0, -.032f), fold(.19f, -.032f, -.032f), fold(.045f, -.032f, 0);
                fold(i < 2 ? .37f : hi - .08f - v, 0, 0);
            }
            float x0 = std::min(in, s * edge) + .06f, x1 = std::max(in, s * edge) - .06f;
            a.skin(leaf, -x1, -x0, .06f, .06f);
            Rig pen = a.of(ink).as(marks);
            auto write = [&](const std::string &t, float x, float y, float h, float w = .14f) { pen.print(leaf, turned(text(t, {x, y}, h, w)), .0022f); };
            if (s > 0) {
                identify(pen, leaf, {x0 + .03f, 2.225f}, .076f, true);
                write(type, x0 + .03f, 2.075f, .085f);
                const std::array<const char *, 5> rows =
                    forty ? std::array{"MAX.GROSS  30.480 KG", "           67.200 LB", "TARE        3.740 KG", "NET        26.740 KG", "CU.CAP.  67.7 CU.M"}
                          : std::array{"MAX.GROSS  30.480 KG", "           67.200 LB", "TARE        2.230 KG", "NET        28.250 KG", "CU.CAP.  33.2 CU.M"};
                for (int i = 0; i < 5; i++) write(rows[i], x0 + .04f, 1.7f - .064f * i - (i > 1 ? .014f : 0), .042f, .15f);
            } else {
                float h = std::min(.15f, .93f / (.932f * l.line.size() - .27f));
                write(l.line, x0 + .035f, 2.12f, h, .19f);
                // Riveted approval plates above the lower swage.
                Rig tin = a.of(plate).as(marks);
                for (int k = 0; k < 2; k++) {
                    Vec3 c{x0 + .19f + .3f * k, .94f, -.046f};
                    tin.box(c, {k ? .16f : .2f, .15f, .003f}, .001f);
                    for (int i = 0; i < 6; i++)
                        pen.box(c + Vec3{-.01f, .05f - .018f * i, .002f}, {(k ? .11f : .15f) * (.6f + .4f * hash_float(i + 9 * k)), .005f, .0006f});
                }
            }
            // Extruded seal: compression lip round the leaf and an astragal.
            for (float x : {in - s * .004f, s * (edge + .009f)}) rubber.bar(tubing(.034f, .022f, .005f), {x, lo - .008f, -.05f}, {x, hi + .008f, -.05f}, Z, .2f);
            for (float y : {lo - .008f, hi + .008f}) rubber.bar(tubing(.022f, .026f, .005f), {in, y, -.05f}, {s * (edge + .02f), y, -.05f}, Y, .2f);
            // Drop-forged hinges with a through pin.
            for (float y : {.37f, .98f, 1.6f, 2.2f}) {
                steel.box({s * (edge - .035f), y, -.037f}, {.17f, .062f, .011f}, .003f);
                steel.box({s * (edge + .062f), y, -.012f}, {.05f, .1f, .026f}, .004f);
                steel.rod({s * (edge + .046f), y - .062f, -.022f}, {s * (edge + .046f), y + .062f, -.022f}, .013f, 12);
                for (float e : {.0f, .06f}) steel.rod({s * (edge - .1f + e), y, -.04f}, {s * (edge - .1f + e), y, -.026f}, .009f, 6);
            }
            // Welded keepers behind which the lockrod cams bite.
            for (float x : {s * .285f, s * .83f})
                for (float y : {.095f, H - .09f}) {
                    float d = y < 1 ? 1.f : -1.f;
                    for (float e : ends) steel.box({x + s * .03f + e * .052f, y - d * .004f, -.023f}, {.017f, .08f, .032f}, .004f);
                    steel.box({x + s * .03f, y - d * .043f, -.027f}, {.12f, .014f, .024f}, .003f);
                }
        }
    }

    void lockrods(const Rig &hard, Rng &r) {
        for (float s : ends)
            for (int k = 0; k < 2; k++) lockrod(hard, s, s * (k ? .83f : .285f), k, r);
    }
    // Galvanised bar with forged end cams, turned by a hinged handle.
    void lockrod(const Rig &hard, float s, float x, int which, Rng &r) {
        constexpr float z = -.019f;
        hard.rod({x, .06f, z}, {x, H - .055f, z}, .0168f, 14, .06f);
        for (float y : {.095f, H - .09f}) {
            float d = y < 1 ? 1.f : -1.f;
            hard.box({x, y, z + .002f}, {.052f, .062f, .036f}, .008f);
            hard.box({x + s * .032f, y - d * .006f, z - .004f}, {.05f, .034f, .026f}, .007f);
        }
        float grip = which ? 1.27f : 1.04f;
        for (float y : {.33f, .86f, grip + .3f, 2.27f}) {
            hard.box({x, y, -.041f}, {.128f, .056f, .006f}, .0015f);
            hard.box({x, y, z - .004f}, {.05f, .042f, .044f}, .009f);
            for (float e : ends) hard.rod({x + e * .046f, y, -.04f}, {x + e * .046f, y, -.03f}, .0085f, 6);
        }
        // The handle folds flat against the leaf and drops into its catch.
        float dir = which ? -s : s, sag = r.range(-.012f, .004f);
        hard.box({x, grip, z}, {.05f, .07f, .046f}, .009f);
        hard.rod({x + dir * .03f, grip - .035f, z + .004f}, {x + dir * .03f, grip + .035f, z + .004f}, .009f, 8);
        Path lever{{x + dir * .03f, grip, z + .006f}, {x + dir * .12f, grip - .004f, z + .008f}, {x + dir * .36f, grip + sag, z + .006f}, {x + dir * .47f, grip + sag - .012f, z + .004f}};
        for (size_t i = 0; i + 1 < lever.size(); i++) hard.bar(tubing(.011f, .032f, .004f), lever[i], lever[i + 1], Y, .06f);
        Vec3 hook{x + dir * .39f, grip + sag, -.03f};
        hard.box(hook + Vec3{0, -.004f, -.01f}, {.075f, .115f, .006f}, .0015f);
        hard.box(hook + Vec3{0, -.027f, .012f}, {.045f, .012f, .044f}, .003f);
        hard.box(hook + Vec3{0, .034f, .014f}, {.052f, .034f, .012f}, .003f);
        hard.rod(hook + Vec3{0, .034f, .02f}, hook + Vec3{0, .034f, .028f}, .009f, 8);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "stacked_container_bay";
    out.category = "structure.logistics";
    Yard yard(out, seed, env);
    Container box(yard);
    PartId lock = out.register_part("Twist-locks between tiers", "container.twistlock");
    PartId apron = out.register_part("Terminal apron", "ground.concrete_pad");
    PartId paint = out.register_part("Slot lines and stencils", "ground.marking");
    float jitter = clampf(params.get_float("jitter", 1), 0, 3) * (1 + 1.4f * env.wind_damage);
    constexpr float tier = Container::H + .028f, pitch = 2.95f, L = 6.096f;

    // Slot, row offset from the bay centre, tier, livery and door direction.
    struct Slot { int row; float y; int tier; bool forty; int livery; bool about; };
    const std::array<Slot, 9> plan = {{
        {-1, 3.066f, 0, false, 4, false}, {-1, -3.066f, 0, false, 2, true},
        {-1, 3.066f, 1, false, 3, false}, {-1, -3.066f, 1, false, 1, true},
        {0, 0, 0, true, 0, false}, {0, 0, 1, true, 4, true}, {0, 0, 2, true, 1, false},
        {1, 0, 0, true, 3, false}, {1, 0, 1, true, 0, false},
    }};
    uint32_t cone = yard.item("Semi-automatic twist-lock", [&](Prototype &p) {
        Rig r{p.meshes[0], box.zinc, lock};
        r.box({0, 0, .014f}, {.15f, .165f, .028f}, .004f);
        for (float s : ends) r.in(s > 0 ? Mat4{} : at(0, 0, .028f) * Mat4::rotation_x(kPi)).drum({0, 0, .028f}, {0, 0, .058f}, .029f, .02f, 14);
        r.rod({.07f, 0, .014f}, {.17f, .012f, .012f}, .008f, 8);
        r.box({.178f, .012f, .012f}, {.03f, .034f, .012f}, .004f);
    });
    std::array<uint32_t, 2> rods;
    for (int i = 0; i < 2; i++)
        rods[i] = yard.item("Lockrod set " + std::to_string(i), [&](Prototype &p) {
            Rng r(seed.child("rods", i));
            box.lockrods({p.meshes[0], box.zinc, box.gear, {}, 2}, r);
        });
    std::array<Vec3, 3> lean{};
    for (size_t i = 0; i < plan.size(); i++) {
        const Slot &s = plan[i];
        Rng r(seed.child("slot", i));
        float dx = r.normal(0, .024f) * jitter, dy = r.normal(0, .035f) * jitter, yaw = r.normal(0, .0021f) * jitter;
        // Upper tiers inherit the drift of the box they are locked to.
        Vec3 &under = lean[s.row + 1];
        float follow = s.tier ? .45f : 1;
        Vec3 drift = (s.tier ? under : Vec3{}) + Vec3{dx, dy, yaw} * follow;
        if (s.tier == 0 && s.forty) under = drift;
        Mat4 xf = Mat4::translation({s.row * pitch + drift.x, s.y + drift.y, s.tier * tier}) * Mat4::rotation_z(drift.z + (s.about ? kPi : 0));
        Prototype p;
        p.name = std::string(s.forty ? "Forty" : "Twenty") + " foot container " + std::to_string(i);
        p.meshes.emplace_back().name = p.name;
        // The far side of a packed row only shows through the lashing gap.
        box.build(p.meshes[0], liveries[s.livery], s.forty, seed.child("box", i), 3.8f, false);
        uint32_t id = out.add_prototype(std::move(p));
        InstanceState st;
        st.tint_scale = Vec3(r.range(.93f, 1.06f));
        yard.place(id, xf, st);
        float half = s.forty ? L : 3.029f;
        const Livery &l = liveries[s.livery];
        uint32_t fitting = yard.item("Corner casting " + l.key, [&](Prototype &q) {
            Coat c = l.paint;
            c.rust *= 1.3f, c.rgb = c.rgb * .85f;
            casting(Rig{q.meshes[0], yard.finish("casting_" + l.key, c, .55f), box.frame}, {}, box.hollow);
        });
        for (Vec3 c : Container::corners(half)) yard.place(fitting, xf * Mat4::translation(c), st);
        yard.place(rods[r.range_int(0, 1)], xf * elevation(Y * half, Y));
        if (!s.tier) continue;
        for (float x : ends)
            for (float y : ends) {
                float turn = x > 0 ? 0 : kPi;
                yard.place(cone, xf * at(x * 1.138f, y * (half - .089f), -.028f) * Mat4::rotation_z(turn));
            }
    }

    // Apron poured in 4.4 m lanes, worn by the reach stacker's front tyres.
    float hx = 6.4f, hy = 9.6f, wear = yard.wear;
    Vec3 shift = yard.shift;
    MaterialId paste = yard.paste("terminal_concrete", {.215f, .203f, .178f}, .245f);
    auto turf = [&](Vec3 p) {
        float grit = gradient_noise(p * 7 + shift);
        float mark = 0;
        for (float x : {-4.7f, -2.6f, 1.1f, 3.6f, 5.3f}) {
            float bend = x + .5f * std::sin(.34f * p.y + x) * smoothstep(6.2f, 9.6f, std::abs(p.y));
            mark = std::max(mark, std::exp(-std::pow((p.x - bend) / .24f, 2.f)) * (.5f + .6f * hash_float(uint32_t(int(x * 10 + 90)))));
        }
        return saturate(mark * smoothstep(-.4f, .3f, fbm(p * Vec3{.9f, .25f, 1} + shift, 3) + .4f * grit));
    };
    yard.slab(paste, apron, {-hx, -hy}, {hx, hy}, .11f, .45f, "Apron", [&](Vec3 &p, Vec4 &c, SurfaceAttrs &a) {
        float grit = gradient_noise(p * 9 + shift), bleed = 0, shade = 0;
        for (int row = -1; row <= 1; row++) {
            float x = std::abs(p.x - row * pitch);
            shade = std::max(shade, smoothstep(1.45f, 1.05f, x) * smoothstep(6.35f, 5.9f, std::abs(p.y)));
            for (float y : {0.12f, 6.0f})
                bleed = std::max(bleed, std::exp(-length(Vec2{x - 1.14f, std::abs(p.y) - y}) / .21f) * (.55f + .7f * grit));
        }
        float oil = smoothstep(.26f, .42f, fbm(p * 1.4f + shift * 2, 3));
        Vec2 cell{std::floor((p.x + hx) / 4.267f), std::floor((p.y + hy) / 4.8f)};
        float pour = hash_float(uint32_t(cell.x * 7 + cell.y * 31 + 5)) - .5f;
        c = c * (1 + .16f * pour) * (1 - .42f * wear * turf(p)) * (1 - .4f * wear * oil) * (1 - .34f * wear * shade);
        float t = saturate(.55f * wear * bleed);
        c = Vec4(lerp(c.xyz(), {.12f, .06f, .031f}, t), lerpf(c.w, .2f, t));
        float jx = std::abs(p.x + hx - 4.267f * std::round((p.x + hx) / 4.267f)), jy = std::abs(p.y + hy - 4.8f * std::round((p.y + hy) / 4.8f));
        if (std::min(jx, jy) < .043f && std::abs(p.x) < hx - .2f && std::abs(p.y) < hy - .2f) c = c * .5f;
        a.wear = .15f * wear;
    });

    // Slot lines, tier limits and row numbers in worn thermoplastic.
    auto line = [&](const char *name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::CastConcrete));
        m.name = name;
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_strength = .1f;
        m.bump_scale = 80;
        m.roughness = .62f;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        return out.custom_materials.register_material(m);
    };
    MaterialId yellow = line("yard_line_yellow", {.56f, .315f, .035f}, .55f), white = line("yard_line_white", {.56f, .555f, .52f}, .55f);
    Sheet ground = Sheet::flat(Mat4{}, -hx, hx);
    auto stripe = [&](MaterialId mat, const std::vector<Poly> &art) {
        Rig r = yard.group("Apron markings", mat, paint);
        r.print(ground, art, .003f, .1f);
        Mesh &m = r.mesh;
        Vec3 fresh = out.custom_materials.get(mat).reflectance.to_linear_srgb();
        for (Vec3 p : m.positions) {
            // Paint flakes to the paste between traffic scrubs.
            float flake = fbm(p * 5.3f + shift, 4) + .35f * gradient_noise(p * 31 + shift);
            float gone = saturate(smoothstep(.2f, -.12f, flake + .3f - .36f * wear) + .55f * turf(p));
            Vec3 c = lerp(fresh * .82f, {.165f, .155f, .134f}, gone);
            m.vertex_albedo.push_back(Vec4(c, lerpf(.5f, .21f, gone)));
        }
    };
    std::vector<Poly> gold, pale;
    for (int e = 0; e < 4; e++) {
        float x = (e - 1.5f) * pitch;
        gold.push_back(rect(x - .055f, -6.7f, x + .055f, 6.7f));
    }
    for (float s : ends) {
        gold.push_back(rect(-1.5f * pitch - .055f, s * 6.7f - .055f, 1.5f * pitch + .055f, s * 6.7f + .055f));
        // Keep-clear hatching along the crane lane.
        float y0 = s * 8.35f - .42f, y1 = y0 + .84f;
        for (float x = -hx + .1f; x < hx - .9f; x += .8f) gold.push_back({{x, y0}, {x + .3f, y0}, {x + .84f, y1}, {x + .54f, y1}});
        for (float y : {y0 - .12f, y1 + .05f}) gold.push_back(rect(-hx + .1f, y, hx - .1f, y + .07f));
    }
    for (int row = 0; row < 3; row++) {
        std::string name = "B0" + std::to_string(row + 4);
        for (auto &q : text(name, {(row - 1) * pitch - .5f * text_width(name, .62f), -7.6f}, .62f, .16f)) pale.push_back(q);
        // Numbers at the near end face an operator driving in from +Y.
        for (auto &q : text(name, {-(row - 1) * pitch - .5f * text_width(name, .62f), -7.6f}, .62f, .16f)) {
            Poly turned;
            for (Vec2 v : q) turned.push_back(v * -1.f);
            pale.push_back(turned);
        }
    }
    stripe(yellow, gold);
    stripe(white, pale);

    yard.verge({-hx, -hy}, {hx, hy}, -.06f, .8f);
    yard.grade({-hx, -hy}, {hx, hy}, -.06f, mat_id(B::AsphaltWeathered));
    auto &t = out.terrain_hint;
    t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
    t.accent_radius = 13;
    t.patch_radius = 42;
    t.slope_deg = .5f;
    t.relief_amplitude = .07f;
    t.grass_density = .05f;
    t.preferred_camera_dist = 25;
    t.preferred_target_z = 3.4f;
    out.estimated_mass_kg = 5 * 3740. + 4 * 2230. + 4 * hx * hy * .25 * 2380;
    yard.finalize();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_container_bay", "structure.logistics",
                    "Terminal yard block of nine twenty and forty foot containers stacked two and three high on a striped concrete apron",
                    generate_asset)
