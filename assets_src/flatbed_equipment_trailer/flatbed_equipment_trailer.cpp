#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
using Path = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }
// Catmull-Rom through evenly spaced control values, t in [0, 1].
template <class V> V spline(const std::vector<V> &p, float t) {
    int n = int(p.size()) - 1;
    float x = clampf(t, 0, 1) * n;
    int i = std::min(int(x), n - 1);
    float f = x - i;
    V a = p[std::max(i - 1, 0)], b = p[i], c = p[i + 1], d = p[std::min(i + 2, n)];
    return b + ((c - a) + ((a * 2 - b * 5 + c * 4 - d) + ((b - c) * 3 + d - a) * f) * f) * (.5f * f);
}
// Replace every interior corner with a tangent arc, as a tube bender would.
Path bend(const Path &p, float radius) {
    Path out{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 a = normalize(p[i - 1] - p[i]), b = normalize(p[i + 1] - p[i]);
        float half = .5f * std::acos(clampf(dot(a, b), -1, 1)), turn = kPi - 2 * half;
        if (turn < .02f) {
            out.push_back(p[i]);
            continue;
        }
        float reach =
            std::min({radius / std::tan(half), .48f * length(p[i - 1] - p[i]), .48f * length(p[i + 1] - p[i])});
        float r = reach * std::tan(half);
        Vec3 center = p[i] + normalize(a + b) * (r / std::sin(half));
        Vec3 u = p[i] + a * reach - center, v = p[i] + b * reach - center;
        int n = std::max(2, int(std::ceil(turn / .22f)));
        for (int k = 0; k <= n; k++) {
            float t = float(k) / n;
            out.push_back(center + (u * std::sin((1 - t) * turn) + v * std::sin(t * turn)) / std::sin(turn));
        }
    }
    out.push_back(p.back());
    return out;
}
Outline circle(float r, int n) {
    Outline o;
    for (int i = 0; i < n; i++) o.push_back(Vec2{std::cos(kTwoPi * i / n), std::sin(kTwoPi * i / n)} * r);
    return o;
}
// Rounded hollow-section outline.
Outline rect(float w, float h, float r) {
    Outline o;
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 3; k++) {
            float t = kHalfPi * (i + k * .5f);
            float sx = i == 0 || i == 3 ? 1 : -1, sy = i < 2 ? 1 : -1;
            o.push_back({sx * (w * .5f - r) + r * std::cos(t), sy * (h * .5f - r) + r * std::sin(t)});
        }
    return o;
}
// Welded grid. With angle u and height v the normal follows du x dv.
template <class F>
Mesh grid(int nu, int nv, Mat mat, PartId part, F f, bool loopU = false, bool loopV = false) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    uint32_t cu = nu + !loopU, cv = nv + !loopV;
    m.positions.reserve(cu * cv);
    m.indices.reserve(6 * nu * nv);
    for (uint32_t j = 0; j < cv; j++)
        for (uint32_t i = 0; i < cu; i++) {
            float u = float(i) / nu, v = float(j) / nv;
            m.positions.push_back(f(u, v));
            m.uvs.push_back({u, v});
        }
    for (uint32_t j = 0; j < uint32_t(nv); j++)
        for (uint32_t i = 0; i < uint32_t(nu); i++) {
            uint32_t i1 = (i + 1) % cu, j1 = (j + 1) % cv;
            uint32_t a = j * cu + i, b = j * cu + i1, c = j1 * cu + i1, d = j1 * cu + i;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    return m;
}
void face_from(Mesh &m, Vec3 core) {
    float facing = 0;
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]],
             c = m.positions[m.indices[i + 2]];
        facing += dot(cross(b - a, c - a), (a + b + c) / 3 - core);
    }
    if (facing >= 0) return;
    for (size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
}

struct Part {
    Mesh *mesh;
    PartId part;
    Mat4 frame{};

    Part local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Part mirror(float side) const { return local(Mat4::scale({1, side, 1})); }
    Part as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh &m, const Mat4 &xf = {}) const { geom_ops::append_mesh(*mesh, m, frame * xf); }

    // Rounded block on a welded lattice, so wide faces keep interior
    // vertices for the occlusion bake and `shape` can sculpt the form.
    template <class F>
    void block(Vec3 center, Vec3 size, float r, Mat mat, int arc, float spacing, F shape) const {
        Vec3 h = size * .5f;
        r = std::min(r, .98f * std::min({h.x, h.y, h.z}));
        std::array<std::vector<float>, 3> s;
        for (int k = 0; k < 3; k++) {
            float inner = h[k] - r;
            for (int i = arc; i > 0; i--) s[k].push_back(-inner - r * std::tan(kPi * .25f * i / arc));
            int n = std::max(1, int(std::ceil(2 * inner / spacing)));
            for (int i = 0; i <= n; i++) s[k].push_back(inner * (2.f * i / n - 1));
            for (int i = 1; i <= arc; i++) s[k].push_back(inner + r * std::tan(kPi * .25f * i / arc));
        }
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        std::array<int, 3> n{int(s[0].size()), int(s[1].size()), int(s[2].size())};
        std::vector<uint32_t> ids(size_t(n[0]) * n[1] * n[2], ~0u);
        auto vertex = [&](std::array<int, 3> i) {
            uint32_t &id = ids[(size_t(i[2]) * n[1] + i[1]) * n[0] + i[0]];
            if (id == ~0u) {
                Vec3 q{s[0][i[0]], s[1][i[1]], s[2][i[2]]}, base;
                for (int k = 0; k < 3; k++) base[k] = clampf(q[k], r - h[k], h[k] - r);
                id = m.positions.size();
                m.positions.push_back(center + shape(base + normalize(q - base) * r));
            }
            return id;
        };
        for (int k = 0; k < 3; k++)
            for (int end : {0, 1}) {
                int a = (k + 1) % 3, b = (k + 2) % 3;
                for (int i = 0; i + 1 < n[a]; i++)
                    for (int j = 0; j + 1 < n[b]; j++) {
                        std::array<uint32_t, 4> q;
                        for (int c = 0; c < 4; c++) {
                            std::array<int, 3> l{};
                            l[k] = end ? n[k] - 1 : 0;
                            l[a] = i + (c == 1 || c == 2);
                            l[b] = j + (c > 1);
                            q[c] = vertex(l);
                        }
                        if (!end) std::swap(q[1], q[3]);
                        m.indices.insert(m.indices.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
                    }
            }
        add(m);
    }
    void box(Vec3 center, Vec3 size, Mat mat, float bevel = .004f) const {
        block(center, size, bevel, mat, 1, .16f, [](Vec3 p) { return p; });
    }
    void soft(Vec3 center, Vec3 size, float r, Mat mat) const {
        block(center, size, r, mat, 4, .12f, [](Vec3 p) { return p; });
    }
    // Rectangular bar from p to q; `up` fixes the direction of its height.
    void bar(Vec3 p, Vec3 q, float w, float h, Mat mat, Vec3 up = Z, float bevel = .004f) const {
        Vec3 dir = normalize(q - p), side = normalize(cross(up, dir));
        local(Mat4::from_basis(dir, side, cross(dir, side), (p + q) * .5f))
            .box({}, {length(q - p), w, h}, mat, bevel);
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 14, float taper = 1) const {
        auto b = Basis::from_normal(q - p);
        int rows = std::max(1, int(length(q - p) / .25f));
        add(geom_ops::make_cylinder(r, r * taper, length(q - p), n, rows, mat, part),
            Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    // Surface patch facing away from `core`.
    template <class F>
    void patch(int nu, int nv, Mat mat, F f, Vec3 core, bool loopU = false, bool loopV = false) const {
        Mesh m = grid(nu, nv, mat, part, f, loopU, loopV);
        face_from(m, core);
        add(m);
    }
    // Pressed sheet with real gauge and a closed rim.
    template <class F> void sheet(int nu, int nv, Mat mat, F f, Vec3 core, float gauge, Mat inside) const {
        Mesh m = grid(nu, nv, mat, part, f);
        face_from(m, core);
        geom_ops::compute_normals(m);
        Mesh back = m;
        back.default_material = inside;
        Vec3 middle{};
        for (size_t i = 0; i < m.positions.size(); i++) {
            back.positions[i] = m.positions[i] - m.normals[i] * gauge;
            middle += m.positions[i] / float(m.positions.size());
        }
        back.normals.clear();
        for (size_t i = 0; i < back.indices.size(); i += 3) std::swap(back.indices[i + 1], back.indices[i + 2]);
        for (int e = 0; e < 4; e++) {
            int n = e < 2 ? nu : nv;
            patch(
                n, 1, mat,
                [&](float u, float v) {
                    int k = std::lround(u * n);
                    size_t id = e == 0   ? k
                                : e == 1 ? size_t(nv) * (nu + 1) + k
                                         : size_t(k) * (nu + 1) + (e == 3 ? nu : 0);
                    return v > .5f ? back.positions[id] : m.positions[id];
                },
                middle);
        }
        add(m);
        add(back);
    }
    // Constant section along a polyline using a rotation-minimizing frame.
    void sweep(const Path &path, const Outline &ring, Mat mat, Vec3 up = Z, bool loop = false) const {
        size_t n = path.size(), k = ring.size();
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 last, side;
        std::vector<Vec3> dirs(n);
        for (size_t j = 0; j < n; j++) {
            Vec3 in = j ? normalize(path[j] - path[j - 1]) : loop ? normalize(path[0] - path[n - 1]) : Vec3{};
            Vec3 out = j + 1 < n ? normalize(path[j + 1] - path[j])
                       : loop    ? normalize(path[0] - path[j])
                                 : Vec3{};
            Vec3 dir = dirs[j] = normalize(in + out);
            if (!j)
                side = normalize(cross(std::abs(dot(up, dir)) > .99f ? X : up, dir));
            else {
                Vec3 axis = cross(last, dir);
                float s = length(axis);
                if (s > 1e-6f)
                    side = Mat4::rotation_axis(axis, std::atan2(s, dot(last, dir))).transform_vector(side);
                side = normalize(side - dir * dot(side, dir));
            }
            last = dir;
            Vec3 top = cross(dir, side);
            for (Vec2 r : ring) m.positions.push_back(path[j] + side * r.x + top * r.y);
        }
        for (size_t j = 0; j + !loop < n; j++)
            for (size_t i = 0; i < k; i++) {
                uint32_t a = j * k + i, b = j * k + (i + 1) % k, d = ((j + 1) % n) * k + i,
                         c = ((j + 1) % n) * k + (i + 1) % k;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        if (!loop)
            for (size_t j : {size_t(0), n - 1}) {
                uint32_t base = m.positions.size();
                for (size_t i = 0; i < k; i++) m.positions.push_back(m.positions[j * k + i]);
                for (uint32_t i = 2; i < k; i++) {
                    if (j)
                        m.indices.insert(m.indices.end(), {base, base + i - 1, base + i});
                    else
                        m.indices.insert(m.indices.end(), {base, base + i, base + i - 1});
                }
            }
        add(m);
    }
    void pipe(const Path &corners, float fillet, float r, Mat mat, int n = 12) const {
        sweep(bend(corners, fillet), circle(r, n), mat);
    }
    void ring(Vec3 center, Vec3 axis, float radius, float r, Mat mat, int n = 40, int k = 10) const {
        Basis b = Basis::from_normal(axis);
        patch(
            n, k, mat,
            [&](float u, float v) {
                Vec3 d = b.tangent * std::cos(kTwoPi * u) + b.bitangent * std::sin(kTwoPi * u);
                return center + d * (radius + r * std::cos(kTwoPi * v)) + b.normal * (r * std::sin(kTwoPi * v));
            },
            center, true, true);
    }
    // Revolve (radius, axial) stations about `axis`. A rising profile faces
    // outward. Corners are broken by `edge` so each land keeps its shading.
    void lathe(Vec3 base, Vec3 axis, const Outline &raw, Mat mat, int n = 32, float edge = .0015f) const {
        Outline p{raw.front()};
        for (size_t i = 1; i + 1 < raw.size(); i++) {
            Vec2 a = raw[i - 1] - raw[i], b = raw[i + 1] - raw[i];
            float la = length(a), lb = length(b);
            if (edge <= 0 || dot(a, b) / (la * lb) < -.93f) {
                p.push_back(raw[i]);
                continue;
            }
            p.push_back(raw[i] + a * std::min(edge / la, .45f));
            p.push_back(raw[i] + b * std::min(edge / lb, .45f));
        }
        p.push_back(raw.back());
        Basis b = Basis::from_normal(axis);
        add(grid(
            n, int(p.size()) - 1, mat, part,
            [&](float u, float v) {
                Vec2 q = p[std::lround(v * (p.size() - 1))];
                return base + (b.tangent * std::cos(kTwoPi * u) + b.bitangent * std::sin(kTwoPi * u)) * q.x +
                       b.normal * q.y;
            },
            true));
    }
    // Stroke numerals and capitals on a 4 x 6 lattice, drawn in local XY.
    void text(const std::string &s, float height, Mat mat, float weight = .15f, float depth = .0012f) const {
        static const std::array<std::pair<char, const char *>, 36> glyphs{
            {{'0', "0646 4640 4000 0006"},
             {'1', "2620 0626"},
             {'2', "0646 4643 4303 0300 0040"},
             {'3', "0646 4640 4000 0343"},
             {'4', "0603 0343 4640"},
             {'5', "4606 0603 0343 4340 4000"},
             {'6', "4606 0600 0040 4043 4303"},
             {'7', "0646 4620"},
             {'8', "0646 4640 4000 0006 0343"},
             {'9', "4303 0306 0646 4640 4000"},
             {'A', "0026 2640 1232"},
             {'B', "0006 0636 3603 0343 4340 4000"},
             {'C', "4606 0600 0040"},
             {'D', "0006 0626 2643 4320 2000"},
             {'E', "4606 0600 0040 0333"},
             {'F', "4606 0600 0333"},
             {'G', "4606 0600 0040 4043 4323"},
             {'H', "0006 4046 0343"},
             {'I', "2026"},
             {'J', "4640 4000 0002"},
             {'K', "0006 0246 0340"},
             {'L', "0600 0040"},
             {'M', "0006 0623 2346 4640"},
             {'N', "0006 0640 4046"},
             {'O', "0646 4640 4000 0006"},
             {'P', "0006 0646 4643 4303"},
             {'Q', "0646 4640 4000 0006 2240"},
             {'R', "0006 0646 4643 4303 2340"},
             {'S', "4606 0603 0343 4340 4000"},
             {'T', "0646 2620"},
             {'U', "0600 0040 4046"},
             {'V', "0620 2046"},
             {'W', "0610 1023 2330 3046"},
             {'X', "0046 0640"},
             {'Y', "0623 4623 2320"},
             {'Z', "0646 4600 0040"}}};
        float cell = height / 6, x = -.5f * (s.size() * 6.2f - 2.2f) * cell;
        for (char c : s) {
            for (auto &[key, strokes] : glyphs) {
                if (key != c) continue;
                for (const char *q = strokes;; q += 5) {
                    Vec3 a{x + (q[0] - '0') * cell, (q[1] - '0' - 3) * cell, 0};
                    Vec3 b{x + (q[2] - '0') * cell, (q[3] - '0' - 3) * cell, 0};
                    Vec3 e = normalize(b - a) * (height * weight * .5f);
                    bar(a - e, b + e, height * weight, depth, mat, Z, 0.0002f);
                    if (!q[4]) break;
                }
            }
            x += 6.2f * cell;
        }
    }
};
struct Scene {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.35f * env.age + .65f * env.weathering), wet = saturate(env.moisture),
          burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);

    Part group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        return {&m, part};
    }
    // Compact spec for coatings and polymers. Grain is the fine relief
    // frequency in cycles per metre; zero leaves the surface featureless.
    struct Finish {
        const char *name;
        Vec3 rgb;
        float nir, rough;
        float metal = 0, coat = 0, grain = 420, relief = .02f;
        Vec3 dirt{.105f, .082f, .058f};
        float soil = .45f;
        float density = 1400;
        float combustible = .1f;
    };
    Mat finish(const Finish &f) {
        auto m = asset.custom_materials.get(mat_id(B::DarkInterior));
        m.name = asset.asset_name + "_" + f.name;
        m.micro_detail = f.grain > 0 ? D::CorrugatedMetal : D::None;
        Vec3 c = lerp(f.rgb, {.018f, .015f, .013f}, .9f * burn);
        m.reflectance = Spectrum12::from_rgb_and_nir(c, lerpf(f.nir, .03f, .9f * burn));
        m.weathering_tint = lerp(f.rgb * .8f, f.dirt, f.soil);
        m.roughness = clampf(f.rough + .1f * (wear - .55f) * (1 - f.metal) + .4f * burn, .05f, 1);
        m.roughness_variation = .07f;
        m.metallic = f.metal * (1 - .8f * burn);
        m.coat_weight = f.coat * (1 - .35f * wear) * (1 - burn);
        m.coat_roughness = .07f + .12f * wear;
        m.bump_scale = f.grain;
        m.bump_strength = f.relief;
        m.moisture_darkening = .16f;
        m.thermal_emissivity = f.metal > .5f ? .35f : .92f;
        m.density_kg_m3 = f.metal > .2f ? 7850 : f.density;
        m.combustibility = f.metal > .2f ? 0 : f.combustible;
        return asset.custom_materials.register_material(m);
    }
    Mat galvanized(const char *name, float tone, float rough) {
        auto m = asset.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = asset.asset_name + "_" + name;
        m.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.39f, .405f, .415f} * tone, .36f * tone);
        m.roughness = rough + .1f * wear;
        m.metallic = .72f;
        m.bump_scale = 46;
        m.bump_strength = .045f;
        m.weathering_tint = {.23f, .2f, .17f};
        return asset.custom_materials.register_material(m);
    }
    Mat rusted(const char *name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::RustedSteel));
        m.name = asset.asset_name + "_" + name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = 60;
        m.bump_strength = .12f;
        return asset.custom_materials.register_material(m);
    }
    std::vector<InstanceGroup> fasteners{};
    // One hex-head prototype per finish, head along local +Z, unit = across flats.
    int fastener(Mat mat, PartId part) {
        Prototype p;
        p.name = "Hex head and washer";
        Mesh &m = p.meshes.emplace_back();
        Part a{&m, part};
        a.lathe({}, Z, {{.62f, -.3f}, {.62f, .1f}, {.0f, .1f}}, mat, 14, .03f);
        a.lathe({}, Z, {{.56f, .1f}, {.56f, .4f}, {.42f, .5f}, {0, .5f}}, mat, 6, .03f);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        fasteners.push_back(std::move(g));
        return int(fasteners.size()) - 1;
    }
    void bolt(int kind, const Part &a, Vec3 p, Vec3 n, float size) {
        Basis b = Basis::from_normal(n);
        float yaw = .37f * float(fasteners[kind].count());
        fasteners[kind].add(a.frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p) *
                            Mat4::rotation_z(yaw) * Mat4::scale(size));
    }
    struct Tire {
        float radius, rim, width, axle;
        float shoulder = .9f, crown = .02f; // Tread half-width fraction and drop at its edge
        // Casing deflection: flat patch on the ground and a matching sidewall bulge.
        Vec3 load(float t, float y, float r) const {
            Vec3 p{r * std::sin(t), y, r * std::cos(t)};
            p.y *= 1 + .05f * bell((p.z + axle) / (.35f * (radius - rim)));
            p.z = std::max(-axle, p.z);
            return p;
        }
        float tread(float y) const { return radius - crown * std::pow(std::abs(2 * y / width), 3.f); }
    };
    void casing(const Part &a, const Tire &t, Mat side, Mat tread, float depth, int n = 96) {
        float w = t.width * .5f, wall = t.radius - t.rim;
        auto spin = [&](const Outline &p, Mat mat) {
            a.add(grid(
                n, int(p.size()) - 1, mat, a.part,
                [&](float u, float v) {
                    Vec2 q = p[std::lround(v * (p.size() - 1))];
                    return t.load(-kTwoPi * u, q.x, q.y);
                },
                true));
        };
        Outline floor;
        for (int i = 0; i <= 8; i++) {
            float y = w * t.shoulder * (i / 4.f - 1);
            floor.push_back({y, t.tread(y) - depth});
        }
        spin(floor, tread);
        for (float s : sides) {
            Outline p{{s * w * t.shoulder, t.tread(w * t.shoulder) - depth},
                      {s * w * .97f, t.radius - depth - .11f * wall},
                      {s * w * 1.0f, t.radius - .3f * wall},
                      {s * w * 1.03f, t.radius - .48f * wall},
                      {s * w * 1.035f, t.radius - .49f * wall},
                      {s * w * 1.035f, t.radius - .53f * wall},
                      {s * w * 1.02f, t.radius - .54f * wall},
                      {s * w * .99f, t.radius - .72f * wall},
                      {s * w * .95f, t.radius - .85f * wall},
                      {s * w * .95f, t.radius - .9f * wall},
                      {s * w * .91f, t.rim + .004f},
                      {s * w * .84f, t.rim - .006f}};
            if (s < 0) std::reverse(p.begin(), p.end());
            spin(p, side);
        }
    }
    // Molded lug over a (angle, y) quad, `sink` below the crown at its base.
    template <class F> void lug(const Part &a, const Tire &t, Mat mat, F corner, float height, int nu, int nv) {
        auto point = [&](float u, float v, float h) {
            Vec2 q = corner(u, v);
            return t.load(q.x, q.y, t.tread(q.y) - height + h);
        };
        Vec3 core = point(.5f, .5f, -height);
        a.patch(
            nu, nv, mat,
            [&](float u, float v) {
                float e = std::max(std::abs(2 * u - 1), std::abs(2 * v - 1));
                return point(.04f + .92f * u, .04f + .92f * v, height * (1 - .12f * std::pow(e, 8.f)));
            },
            core);
        for (float k : {0.f, 1.f}) {
            float in = k > 0 ? .96f : .04f;
            a.patch(
                nu, 1, mat,
                [&](float u, float v) {
                    return point(lerpf(u, .04f + .92f * u, v), lerpf(k, in, v), height * .88f * v);
                },
                core);
            a.patch(
                nv, 1, mat,
                [&](float u, float v) {
                    return point(lerpf(k, in, v), lerpf(u, .04f + .92f * u, v), height * .88f * v);
                },
                core);
        }
    }
    // Highway-rib trailer wheel on a white-spoke style steel disc, hub toward +Y.
    uint32_t roadWheel(const Tire &t, Mat side, Mat tread, Mat disc, Mat hub, Mat nut, PartId rubberPart,
                       PartId rimPart) {
        Prototype p;
        p.name = "Wheel";
        Mesh &m = p.meshes.emplace_back();
        Part a{&m, rubberPart};
        casing(a, t, side, side, .009f, 96);
        float w = t.width * .5f;
        const int pitches = 60;
        for (int rib = -2; rib <= 2; rib++)
            for (int i = 0; i < pitches; i++) {
                float y0 = w * .355f * rib, half = w * .15f, pitch = kTwoPi / pitches;
                lug(
                    a, t, tread,
                    [&](float u, float v) {
                        float y = y0 + half * (2 * v - 1);
                        // Zigzag groove walls with fine shoulder sipes.
                        float zig = .22f * std::abs(2 * v - 1) * (rib % 2 ? -1 : 1);
                        return Vec2{pitch * (i + u * (std::abs(rib) == 2 ? .86f : .95f) + zig), y};
                    },
                    .009f, 2, 2);
            }
        for (float s : sides)
            for (int i = 0; i < 64; i++) {
                if (i % 16 > 9) continue;
                a.patch(2, 1, side,
                        [&](float u, float v) {
                            float r = lerpf(t.rim, t.radius, .56f + .13f * v);
                            return t.load(kTwoPi * (i + .55f * u) / 64,
                                          s * w * (1.02f + .006f * std::sin(kPi * u)), r);
                        },
                        {});
            }
        Part r = a.as(rimPart);
        float R = t.rim, out = w * .88f;
        r.lathe({}, Y,
                {{R - .008f, -out},
                 {R + .01f, -out},
                 {R + .01f, -out + .01f},
                 {R - .004f, -out + .022f},
                 {R - .004f, out - .022f},
                 {R + .01f, out - .01f},
                 {R + .01f, out},
                 {R - .002f, out + .001f},
                 {R - .012f, out - .012f},
                 {R - .016f, out - .05f},
                 {R * .86f, out - .066f},
                 {R * .74f, out - .044f},
                 {R * .5f, out - .036f},
                 {R * .46f, out - .052f},
                 {R * .3f, out - .052f}},
                disc, 60);
        // Hand holes read as shadowed slots round the dish.
        Mat hole = asset.custom_materials.find_by_name(asset.asset_name + "_cavity");
        for (int i = 0; i < 8; i++) {
            float k = kTwoPi * (i + .5f) / 8;
            Vec3 d{std::sin(k), 0, std::cos(k)}, e{std::cos(k), 0, -std::sin(k)};
            r.patch(
                20, 1, hole,
                [&](float u, float v) {
                    float c = kTwoPi * u;
                    return d * (R * .81f + v * .017f * std::cos(c)) + e * (v * .026f * std::sin(c)) +
                           Y * (out - .0525f);
                },
                {}, true);
        }
        r.lathe({}, Y,
                {{R * .34f, out - .056f},
                 {R * .33f, out - .018f},
                 {R * .25f, out - .006f},
                 {R * .24f, out + .012f},
                 {R * .2f, out + .02f},
                 {0, out + .022f}},
                hub, 32);
        for (int i = 0; i < 6; i++) {
            float k = kTwoPi * i / 6;
            r.lathe({R * .61f * std::sin(k), out - .042f, R * .61f * std::cos(k)}, Y,
                    {{.013f, 0}, {.013f, .014f}, {.009f, .024f}, {0, .026f}}, nut, 6);
        }
        return asset.add_prototype(std::move(p));
    }
    void spring(const Part &a, Vec3 p, Vec3 q, float radius, float wire, int turns, Mat mat) {
        Basis b = Basis::from_normal(q - p);
        Path path;
        int n = turns * 14;
        for (int i = 0; i <= n; i++) {
            float t = float(i) / n, k = kTwoPi * turns * t;
            path.push_back(lerp(p, q, t) + (b.tangent * std::cos(k) + b.bitangent * std::sin(k)) * radius);
        }
        a.sweep(path, circle(wire, 7), mat);
    }
    // Welded links threaded along a curve, alternate links turned a quarter.
    void chain(const Part &a, const std::vector<Vec3> &control, float pitch, float wire, Mat mat) {
        Prototype p;
        p.name = "Chain link";
        Mesh &m = p.meshes.emplace_back();
        Part l{&m, a.part};
        Path loop;
        float half = pitch * .5f, r = pitch * .42f;
        for (int i = 0; i < 20; i++) {
            float t = kTwoPi * (i + .5f) / 20;
            loop.push_back({r * std::cos(t), 0, r * std::sin(t) + (std::sin(t) > 0 ? half : -half) * .72f});
        }
        l.sweep(loop, circle(wire, 7), mat, Y, true);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        std::vector<Vec3> fine;
        for (int i = 0; i <= 200; i++) fine.push_back(spline(control, i / 200.f));
        float along = 0, next = 0;
        for (size_t i = 1; i < fine.size(); i++) {
            Vec3 d = fine[i] - fine[i - 1];
            float len = length(d);
            while (next <= along + len) {
                Basis b = Basis::from_normal(d);
                Vec3 side = normalize(cross(std::abs(b.normal.z) > .9f ? X : Z, b.normal));
                g.add(a.frame *
                      Mat4::from_basis(side, cross(b.normal, side), b.normal,
                                       fine[i - 1] + d * ((next - along) / len)) *
                      Mat4::rotation_z((g.count() % 2 ? kHalfPi : 0) + .35f));
                next += pitch * 1.35f;
            }
            along += len;
        }
        asset.instances.push_back(std::move(g));
    }
    // Ball coupler: channel throat, latch collar, over-centre lever and pin. +X forward.
    void coupler(const Part &a, Vec3 p, Mat body, Mat bright) {
        Part c = a.local(at(p));
        c.block({-.14f, 0, 0}, {.34f, .09f, .075f}, .012f, body, 3, .04f, [](Vec3 q) {
            q.y *= 1 + .22f * smoothstep(.02f, .16f, q.x);
            return q;
        });
        c.block({.075f, 0, .01f}, {.15f, .125f, .1f}, .048f, body, 5, .04f, [](Vec3 q) { return q; });
        c.add(geom_ops::make_hollow_cylinder(.034f, .052f, .05f, 28, 1, body, a.part), at({.08f, 0, -.062f}));
        c.rod({-.03f, 0, .02f}, {-.03f, 0, .1f}, .012f, bright);
        c.bar({-.05f, 0, .085f}, {-.2f, 0, .062f}, .03f, .012f, bright);
        c.soft({-.04f, 0, .082f}, {.06f, .04f, .035f}, .01f, bright);
        c.rod({-.09f, -.06f, .055f}, {-.09f, .06f, .055f}, .005f, bright, 10);
        for (float x : {-.26f, -.19f})
            for (float s : sides) c.rod({x, s * .044f, 0}, {x, s * .058f, 0}, .012f, bright, 6);
    }
    // Drop-leg jack standing on a square foot plate at ground level.
    void jack(const Part &a, Vec3 p, float height, float r, Mat tube, Mat bright, Mat grip) {
        Part j = a.local(at(p));
        j.box({0, 0, .006f}, {.17f, .17f, .012f}, tube, .003f);
        j.rod({0, 0, .01f}, {0, 0, .05f}, r * 1.05f, tube, 20);
        j.rod({0, 0, .04f}, {0, 0, height * .6f}, r * .78f, bright, 20);
        j.rod({0, 0, height * .38f}, {0, 0, height}, r, tube, 24);
        j.lathe({0, 0, height - .005f}, Z, {{r * 1.2f, 0}, {r * 1.2f, .035f}, {r * .5f, .05f}, {0, .05f}}, tube,
                24);
        j.pipe({{0, 0, height + .01f},
                {0, r + .035f, height + .012f},
                {0, r + .06f, height + .012f},
                {.13f, r + .06f, height + .06f},
                {.13f, r + .07f, height + .06f},
                {.13f, r + .14f, height + .06f}},
               .012f, .007f, bright, 10);
        j.rod({.13f, r + .075f, height + .06f}, {.13f, r + .165f, height + .06f}, .014f, grip, 14);
    }
    // Terrain-matched ground sheet. `tint` returns linear RGB + NIR, `relief`
    // the height, `damp` the moisture. Its rim dips under the graded terrain.
    template <class Tint, class Relief, class Damp>
    void apron(const char *name, PartId part, Vec2 lo, Vec2 hi, float step, Mat mat, Tint tint, Relief relief,
               Damp damp) {
        Part a = group(name, part);
        int nx = int((hi.x - lo.x) / step), ny = int((hi.y - lo.y) / step);
        Mesh m = grid(nx, ny, mat, part, [&](float u, float v) {
            Vec3 p{lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v), 0};
            p.z = relief(p);
            return p;
        });
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            m.vertex_albedo.push_back(tint(p));
            m.attrs[i].moisture = damp(p);
            m.attrs[i].height_above_ground = 0;
            m.attrs[i].color_jitter = .5f * gradient_noise(p * 2.4f) + .35f * gradient_noise(p * 9);
        }
        geom_ops::compute_tangents(m);
        *a.mesh = std::move(m);
        a.mesh->name = name;
    }
    // Loose crushed stone in four shapes, denser where `density` is high.
    template <class F>
    void stones(PartId part, Vec2 lo, Vec2 hi, int tries, float smallest, float largest, Mat mat, F density,
                float ground) {
        std::array<InstanceGroup, 4> groups;
        Vec3 shift = Rng(seed.child("stone-field")).unit_sphere() * 23;
        for (int i = 0; i < tries; i++) {
            Rng rng(seed.child("stone", i));
            float x = rng.range(lo.x, hi.x), y = rng.range(lo.y, hi.y), size = rng.uniform();
            size = smallest + (largest - smallest) * size * size * size;
            float yaw = rng.range(0, kTwoPi), roll = rng.range(-.5f, .5f), keep = rng.uniform();
            float flat = rng.range(.45f, .8f), tone = rng.range(.55f, 1.2f), warm = rng.range(-.06f, .06f);
            int kind = rng.range_int(0, 3);
            Vec3 p{x, y, 0};
            if (keep > density(p) * (.7f + .8f * gradient_noise(p * 1.7f + shift))) continue;
            InstanceState state;
            state.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
            groups[kind].add(at({x, y, ground + size * flat * .02f}) * Mat4::rotation_z(yaw) *
                                 Mat4::rotation_x(roll) * Mat4::scale({size, size * .8f, size * flat}),
                             state);
        }
        for (int i = 0; i < 4; i++) {
            if (!groups[i].count()) continue;
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 14;
            o.fracture_strength = .5f;
            o.material = mat;
            o.part = part;
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone-shape", i), Vec3(1), o));
            groups[i].prototype_index = asset.add_prototype(std::move(p));
            asset.instances.push_back(std::move(groups[i]));
        }
    }
    template <class F> void tufts(PartId part, Vec2 lo, Vec2 hi, int tries, float height, F density) {
        CurveSet green, straw;
        green.material = mat_id(B::LiveGrass);
        straw.material = mat_id(B::DryGrass);
        green.part = straw.part = part;
        // Summer growth cures to straw in autumn and stays down over winter.
        float live = saturate(1.15f - 2.1f * std::abs(env.season - .42f)) * (1 - burn);
        for (int i = 0; i < tries; i++) {
            Seed clump = seed.child("tuft", i);
            Rng rng(clump);
            float x = rng.range(lo.x, hi.x), y = rng.range(lo.y, hi.y), keep = rng.uniform();
            float size = height * rng.range(.4f, 1.1f);
            int blades = rng.range_int(9, 24);
            if (keep > density(Vec3{x, y, 0})) continue;
            for (int j = 0; j < blades; j++) {
                Rng b(clump.child("blade", j));
                Vec2 d = b.disk();
                float h = size * b.range(.45f, 1), r = b.range(.0008f, .002f), tone = b.range(-.7f, .7f);
                float pick = b.uniform();
                Vec3 lean = Vec3{d.x + .15f, d.y, 0} * (h * .65f), base{x + d.x * .04f, y + d.y * .04f, -.015f};
                (pick < live ? green : straw)
                    .add_strand({base, base + lean * .25f + Z * (h * .6f), base + lean + Z * h},
                                {r, r * .75f, .0001f}, tone);
            }
        }
        for (auto *c : {&green, &straw})
            if (!c->empty()) asset.curves.push_back(std::move(*c));
    }
    // Road film concentrates low and in crevices; every surface keeps some
    // tonal drift. `bottom` is where splash is heaviest.
    void settle(float splash, PartId groundPart) {
        geom_ops::populate_surface_attrs(asset);
        Vec3 shift = Rng(seed.child("film")).unit_sphere() * 19;
        auto film = [&](Mesh &m, float lift) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto &a = m.attrs[i];
                float z = a.height_above_ground = std::max(0.f, p.z + lift);
                float mottle = gradient_noise(p * 5 + shift) + .5f * gradient_noise(p * 21 + shift);
                float mud = std::exp(-z / splash) * saturate(.55f + .9f * mottle);
                float ledge = .35f * smoothstep(.55f, .95f, m.normals[i].z) * (1 - .6f * wet);
                a.wear = saturate(wear * (.08f + .8f * mud + ledge + .3f * (1 - a.ao)));
                a.color_jitter = clampf(a.color_jitter + .22f * mottle * (.4f + wear), -1, 1);
                a.moisture = .3f * wet * mud;
            }
        };
        for (auto &m : asset.meshes) {
            if (m.default_part != groundPart) {
                film(m, 0);
                continue;
            }
            // Terrain vertices carry no baked occlusion, so the sheet must match.
            for (auto &a : m.attrs) a.ao = a.sky_exposure = 1, a.drip_factor = a.curvature = 0;
        }
        for (auto &p : asset.prototypes) {
            if (p.name == "Crushed stone") continue;
            for (auto &m : p.meshes) film(m, p.name == "Wheel" ? -geom_ops::compute_mesh_bounds(m).min.z : .5f);
        }
    }
    // Local +X points toward the coupler. Stations in metres.
    static constexpr float kDeck = .62f, kRearEnd = -3.12f, kFrontEnd = 2.34f, kHalf = .985f;
    static constexpr float kAxle = .347f, kTrack = 1.115f;
    static constexpr std::array<float, 2> kAxles{-.36f, -1.22f};
    PartId frame = asset.register_part("Welded channel frame", "vehicle.frame");
    PartId deck = asset.register_part("Treated plank deck", "vehicle.cargo_deck");
    PartId fender = asset.register_part("Diamond plate fenders", "vehicle.fender");
    PartId ramp = asset.register_part("Fold-up loading ramps", "vehicle.ramp");
    PartId tongue = asset.register_part("A-frame tongue and coupler", "vehicle.hitch");
    PartId lamp = asset.register_part("Marker lamps and reflectors", "vehicle.lamp");
    PartId tyre = asset.register_part("Trailer tires", "vehicle.tire");
    PartId wheel = asset.register_part("Steel wheels", "vehicle.wheel");
    PartId ground = asset.register_part("Compacted gravel yard", "ground.gravel");
    PartId grass = asset.register_part("Yard weeds", "vegetation.grass");

    Vec3 coat() const {
        auto name = params.get_string("paint", "black");
        if (name == "red") return {.26f, .014f, .010f};
        if (name == "yellow") return {.52f, .27f, .012f};
        if (name == "grey") return {.12f, .125f, .13f};
        return {.019f, .0195f, .021f};
    }
    Mat dark = finish({.name = "cavity", .rgb = {.006f, .006f, .006f}, .nir = .01f, .rough = .95f, .grain = 0});
    Mat paint = finish({.name = "frame_enamel",
                        .rgb = coat(),
                        .nir = .05f + .8f * coat().x,
                        .rough = .4f,
                        .metal = .06f,
                        .coat = .35f,
                        .grain = 190,
                        .relief = .04f,
                        .dirt = {.15f, .118f, .082f},
                        .soil = .5f,
                        .density = 7800});
    Mat chipped = rusted("rubbed_edge_steel", {.115f, .062f, .036f}, .17f);
    Mat plate = finish({.name = "diamond_plate_enamel",
                        .rgb = coat() * 1.15f,
                        .nir = .06f + .8f * coat().x,
                        .rough = .38f,
                        .metal = .14f,
                        .coat = .3f,
                        .grain = 150,
                        .relief = .04f,
                        .dirt = {.15f, .118f, .082f},
                        .soil = .5f,
                        .density = 7800});
    Mat bare = finish({.name = "worn_tread_steel",
                       .rgb = {.21f, .20f, .19f},
                       .nir = .26f,
                       .rough = .36f,
                       .metal = .7f,
                       .grain = 160,
                       .relief = .04f,
                       .dirt = {.14f, .08f, .05f}});
    Mat zinc = galvanized("zinc_plate", .9f, .33f);
    Mat chainSteel = galvanized("chain_zinc", .62f, .42f);
    Mat rubber = finish({.name = "tire_compound",
                         .rgb = {.017f, .0168f, .0165f},
                         .nir = .035f,
                         .rough = .85f,
                         .grain = 244,
                         .relief = .1f,
                         .dirt = {.075f, .062f, .048f},
                         .combustible = .6f});
    Mat treadMat = finish({.name = "road_worn_tread",
                           .rgb = {.029f, .0285f, .028f},
                           .nir = .05f,
                           .rough = .88f,
                           .grain = 200,
                           .relief = .1f,
                           .dirt = {.11f, .092f, .07f},
                           .combustible = .6f});
    Mat disc = finish({.name = "white_wheel_enamel",
                       .rgb = {.55f, .55f, .53f},
                       .nir = .58f,
                       .rough = .38f,
                       .coat = .35f,
                       .grain = 200,
                       .dirt = {.19f, .15f, .105f},
                       .soil = .6f});
    Mat ruby = finish(
        {.name = "ruby_lens", .rgb = {.34f, .008f, .008f}, .nir = .4f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat amber = finish(
        {.name = "amber_lens", .rgb = {.6f, .15f, .006f}, .nir = .5f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat white = finish({.name = "retroreflective_white",
                        .rgb = {.60f, .60f, .58f},
                        .nir = .62f,
                        .rough = .35f,
                        .coat = .4f,
                        .grain = 0});
    Mat vinyl = finish({.name = "black_vinyl",
                        .rgb = {.016f, .016f, .017f},
                        .nir = .06f,
                        .rough = .5f,
                        .grain = 300,
                        .relief = .05f});
    int hex = fastener(zinc, frame);

    // Treated pine with grain drawn out along the board. Relief and colour
    // come from the same rings and drying checks, at 4 mm across the width.
    void planks() {
        Mat wood = finish({.name = "treated_plank",
                           .rgb = {.13f, .115f, .09f},
                           .nir = .24f,
                           .rough = .84f,
                           .grain = 330,
                           .relief = .07f,
                           .dirt = {.125f, .102f, .076f},
                           .density = 540,
                           .combustible = .69f});
        Part a = group("Plank deck", deck);
        const int boards = 10, across = 50, n = 110;
        const float x0 = kRearEnd + .27f, x1 = kFrontEnd - .045f, pitch = 2 * (kHalf - .012f) / boards;
        const float silver = saturate(.25f + .7f * wear);
        for (int i = 0; i < boards; i++) {
            Rng rng(seed.child("plank", i));
            float tone = rng.range(-.28f, .24f), cup = rng.range(-.0025f, .0035f),
                  lift = rng.range(-.0015f, .002f);
            float w = pitch - rng.range(.006f, .010f), end = rng.range(0, .012f), heart = rng.range(-.6f, .6f);
            Vec3 shift = rng.unit_sphere() * 40;
            float y0 = -kHalf + .012f + pitch * (i + .5f);
            Mesh m;
            m.default_material = wood;
            m.default_part = deck;
            for (int j = 0; j <= n; j++)
                for (int c = 0; c <= across; c++) {
                    // Side faces drop from the outer columns.
                    int k = std::clamp(c - 1, 0, across - 2);
                    bool side = c == 0 || c == across;
                    float t = float(j) / n, x = lerpf(x0 + end, x1, t), q = float(k) / (across - 2) - .5f;
                    float y = y0 + q * w;
                    float wander = .012f * gradient_noise(Vec3{x * .8f, q * 1.5f, 1} + shift);
                    Vec2 cell = worley_noise(Vec3{x * 1.25f, y * 6, 4} + shift);
                    float knot = 1 - smoothstep(.06f, .15f, cell.x), swirl = .016f * bell(cell.x / .3f);
                    // Flat-sawn arches widen away from the heart of the board.
                    float g = (q - .25f * heart) * w + wander + swirl;
                    float rings = std::sin(520 * std::abs(g) / (1 + 7 * std::abs(g)) + 1.1f * x +
                                           3 * gradient_noise(Vec3{x * .7f, 0, 2} + shift));
                    float fiber = gradient_noise(Vec3{x * 3.1f, (y + wander) * 210, 3} + shift);
                    float check =
                        smoothstep(.34f, .46f, gradient_noise(Vec3{x * 1.1f, (y + wander) * 74, 5} + shift));
                    float traffic = bell((std::abs(y) - .62f) / .17f);
                    float arris = std::pow(std::abs(2 * q), 18.f);
                    float top = kDeck + lift + .0022f * gradient_noise({x * 1.3f, i * 3.1f, 0}) +
                                cup * (4 * q * q - .5f) - .004f * arris - .0022f * check + .0005f * rings -
                                .003f * traffic * (.6f + .4f * gradient_noise({x * 2, y, 3}));
                    m.positions.push_back({x, y, side ? kDeck - .04f : top});
                    Vec3 fresh = lerp(Vec3{.215f, .165f, .083f}, {.14f, .097f, .045f}, .5f + .5f * rings);
                    Vec3 grey = lerp(Vec3{.205f, .19f, .163f}, {.135f, .122f, .10f}, .5f + .5f * rings);
                    float bleach = saturate(silver + .35f * gradient_noise(Vec3{x * .9f, y * 2, 9} + shift) -
                                            .35f * traffic);
                    float spill = smoothstep(.22f, .42f, fbm(Vec3{x, y, 0} * 1.5f + Vec3{4, 1, 0}, 4));
                    Vec3 col = lerp(fresh, grey, bleach) *
                               ((1 + tone) * (1 + .34f * fiber) * (1 - .5f * spill) * (1 - .22f * traffic));
                    col = lerp(col, {.03f, .024f, .017f}, .8f * std::max(check, .8f * arris));
                    col = lerp(col, {.05f, .031f, .017f}, .8f * knot);
                    col = lerp(col, {.016f, .014f, .013f}, .92f * burn);
                    m.vertex_albedo.push_back({col.x, col.y, col.z, lerpf(1.5f * col.x + .05f, .03f, burn)});
                    if (j < n && c < across) {
                        uint32_t s = m.positions.size() - 1, r = across + 1;
                        m.indices.insert(m.indices.end(), {s, s + r, s + r + 1, s, s + r + 1, s + 1});
                    }
                }
            for (int j : {0, n}) {
                uint32_t base = m.positions.size();
                for (int c = 0; c <= across; c++)
                    for (float drop : {0.f, .036f}) {
                        Vec3 p = m.positions[j * (across + 1) + c];
                        m.positions.push_back(p - Z * std::min(drop, p.z - kDeck + .04f));
                        float k = .8f + .3f * gradient_noise(p * 160);
                        m.vertex_albedo.push_back(Vec4{.12f * k, .092f * k, .055f * k, .21f});
                    }
                for (uint32_t c = 0; c < uint32_t(across); c++) {
                    uint32_t s = base + 2 * c;
                    if (j)
                        m.indices.insert(m.indices.end(), {s, s + 1, s + 3, s, s + 3, s + 2});
                    else
                        m.indices.insert(m.indices.end(), {s, s + 3, s + 1, s, s + 2, s + 3});
                }
            }
            face_from(m, {(x0 + x1) / 2, y0, kDeck - .2f});
            a.add(m);
            for (int j = 0; j < 9; j++) {
                float x = kRearEnd + .45f + j * .62f;
                for (float s : sides) bolt(hex, a, {x, y0 + s * .055f, kDeck - .003f + lift}, Z, .009f);
            }
        }
    }

    void channel(const Part &a, Vec3 p, Vec3 q, Vec3 open, float height, float flange, Mat mat) {
        Vec3 dir = normalize(q - p);
        const float t = .009f;
        a.bar(p, q, t, height, mat);
        for (float s : sides) {
            Vec3 o = open * (flange * .5f) + cross(dir, normalize(cross(Z, dir))) * (s * (height - t) * .5f);
            a.bar(p + o, q + o, flange, t, mat);
        }
    }

    void chassis() {
        Part a = group("Channel frame and rub rails", frame);
        const float zc = kDeck - .075f;
        for (float s : sides) {
            channel(a, {kRearEnd, s * kHalf, zc}, {kFrontEnd, s * kHalf, zc}, Y * -s, .152f, .05f, paint);
            // The rub rail stands off on stake pockets either side of the fender.
            for (Vec2 run : {Vec2{kRearEnd + .02f, -1.96f}, Vec2{.36f, kFrontEnd - .02f}}) {
                a.bar({run.x, s * (kHalf + .058f), kDeck - .038f}, {run.y, s * (kHalf + .058f), kDeck - .038f},
                      .0085f, .064f, paint);
                a.bar({run.x + .01f, s * (kHalf + .0585f), kDeck - .0045f},
                      {run.y - .01f, s * (kHalf + .0585f), kDeck - .0045f}, .0088f, .004f, chipped, Z, .001f);
                int n = int((run.y - run.x) / .48f);
                for (int i = 0; i <= n; i++) {
                    float x = lerpf(run.x + .05f, run.y - .05f, float(i) / n);
                    Part p = a.local(at({x, s * (kHalf + .029f), kDeck - .045f}));
                    for (float d : sides) p.box({d * .037f, 0, 0}, {.007f, .053f, .09f}, paint, .0015f);
                    p.box({0, s * .024f, 0}, {.074f, .006f, .09f}, paint, .0015f);
                    p.box({0, -s * .0245f, 0}, {.074f, .006f, .09f}, dark, .001f);
                }
            }
            // Fender backing gussets keep the wheels clear of the rail.
            for (float x : {.24f, -.79f, -1.82f})
                a.box({x, s * (kHalf + .11f), kDeck - .02f}, {.05f, .22f, .06f}, paint);
        }
        for (float x : {kRearEnd, kFrontEnd})
            channel(a, {x, -kHalf, zc}, {x, kHalf, zc}, X * (x < 0 ? 1.f : -1.f), .152f, .05f, paint);
        for (int i = 0; i < 13; i++) {
            float x = kRearEnd + .36f + i * .405f;
            channel(a, {x, -kHalf + .01f, kDeck - .085f}, {x, kHalf - .01f, kDeck - .085f}, X, .076f, .038f,
                    paint);
        }
        // Dovetail approach plate and headboard stop.
        a.box({kRearEnd + .135f, 0, kDeck - .005f}, {.255f, 2 * kHalf - .02f, .01f}, plate, .002f);
        lozenges(a, {kRearEnd + .015f, -.95f, kDeck}, {.24f, 0, 0}, {0, 1.9f, 0}, 6, 48);
        a.bar({kFrontEnd - .02f, -kHalf, kDeck + .035f}, {kFrontEnd - .02f, kHalf, kDeck + .035f}, .05f, .075f,
              paint);
        // Recessed tie-down rings.
        for (float x : {-2.72f, -.75f, .7f, 2.1f})
            for (float s : sides) {
                Part r = a.local(at({x, s * .84f, kDeck + .004f}));
                r.box({}, {.11f, .11f, .006f}, paint, .002f);
                r.soft({0, 0, .008f}, {.075f, .024f, .02f}, .008f, zinc);
                r.sweep(bend({{0, -.036f, .012f},
                              {.052f, -.036f, .009f},
                              {.052f, .036f, .009f},
                              {0, .036f, .012f},
                              {0, -.036f, .012f}},
                             .022f),
                        circle(.0065f, 9), zinc);
                for (float d : sides)
                    for (float e : sides) bolt(hex, r, {d * .043f, e * .043f, .003f}, Z, .01f);
            }
        axles(a);
    }

    void axles(const Part &a) {
        for (float x : kAxles) {
            a.sweep({{x, -kTrack + .1f, kAxle}, {x, kTrack - .1f, kAxle}}, rect(.075f, .075f, .012f), paint);
            for (float s : sides) {
                a.rod({x, s * (kTrack - .14f), kAxle}, {x, s * (kTrack - .1f), kAxle}, .13f, paint, 36);
                // Four-leaf slipper spring clamped over the tube.
                for (int l = 0; l < 4; l++) {
                    float half = .345f - .07f * l;
                    a.sheet(
                        20, 1, chipped,
                        [&](float u, float v) {
                            float d = (2 * u - 1) * half;
                            return Vec3{x + d, s * .83f + (v - .5f) * .045f,
                                        kAxle + .075f + .055f * sq(d / .345f) - .0085f * l};
                        },
                        {x, s * .83f, -5}, .007f, chipped);
                }
                a.box({x, s * .83f, kAxle + .088f}, {.1f, .07f, .012f}, paint);
                for (float d : sides)
                    for (float e : sides) {
                        a.rod({x + d * .036f, s * .83f + e * .032f, kAxle - .06f},
                              {x + d * .036f, s * .83f + e * .032f, kAxle + .115f}, .006f, zinc, 8);
                        bolt(hex, a, {x + d * .036f, s * .83f + e * .032f, kAxle + .094f}, Z, .014f);
                    }
            }
        }
        float mid = (kAxles[0] + kAxles[1]) / 2;
        for (float s : sides) {
            for (float x : {mid, kAxles[0] + .41f, kAxles[1] - .41f})
                a.box({x, s * .83f, kDeck - .175f}, {.075f, .06f, .12f}, paint, .006f);
            a.bar({mid - .09f, s * .83f, kAxle + .115f}, {mid + .09f, s * .83f, kAxle + .115f}, .05f, .05f,
                  chipped);
            a.rod({mid, s * .79f, kAxle + .125f}, {mid, s * .87f, kAxle + .125f}, .016f, zinc);
        }
    }

    // Raised four-way tread pattern on a flat plate spanned by u and v.
    InstanceGroup studs{};
    void lozenges(const Part &a, Vec3 o, Vec3 u, Vec3 v, int nu, int nv) {
        Vec3 n = normalize(cross(u, v)), x = normalize(u), y = cross(n, x);
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nv; j++) {
                Vec3 p = o + u * ((i + .5f) / nu) + v * ((j + .5f) / nv);
                studs.add(a.frame * Mat4::from_basis(x, y, n, p) *
                          Mat4::rotation_z((i + j) % 2 ? .785f : -.785f));
            }
    }

    void fenders() {
        Part a = group("Tandem fenders", fender);
        const float top = .79f, y0 = kHalf + .012f, y1 = kHalf + .275f;
        const Path run{{.40f, 0, .43f}, {.17f, 0, top}, {-1.75f, 0, top}, {-1.98f, 0, .43f}};
        Path line = bend(run, .1f);
        std::vector<float> arc{0};
        for (size_t i = 1; i < line.size(); i++) arc.push_back(arc.back() + length(line[i] - line[i - 1]));
        auto along = [&](float u) {
            float d = u * arc.back();
            size_t i = std::upper_bound(arc.begin(), arc.end(), d) - arc.begin();
            i = std::clamp<size_t>(i, 1, arc.size() - 1);
            return lerp(line[i - 1], line[i], (d - arc[i - 1]) / (arc[i] - arc[i - 1]));
        };
        for (float s : sides) {
            Part f = a.mirror(s);
            f.sheet(
                90, 5, plate, [&](float u, float v) { return along(u) + Y * lerpf(y0, y1, v); },
                {-.79f, 1.1f, .2f}, .004f, plate);
            f.sheet(
                90, 2, plate,
                [&](float u, float v) {
                    Vec3 p = along(u), c{clampf(p.x, -1.4f, -.18f), 0, .4f};
                    return p + normalize(c - p) * (.055f * v) + Y * (y1 + .001f);
                },
                {-.79f, 0, .4f}, .004f, plate);
            lozenges(f, {.12f, y0 + .012f, top + .0005f}, {-1.82f, 0, 0}, {0, y1 - y0 - .024f, 0}, 50, 7);
            Vec3 down = normalize(run[0] - run[1]), back = normalize(run[3] - run[2]);
            lozenges(f, run[1] + down * .075f + Vec3{.0008f, y0 + .012f, 0}, {0, y1 - y0 - .024f, 0},
                     down * .33f, 7, 9);
            lozenges(f, run[2] + back * .075f + Vec3{-.0008f, y0 + .012f, 0}, back * .33f,
                     {0, y1 - y0 - .024f, 0}, 9, 7);
            f.box({.41f, (y0 + y1) / 2, .40f}, {.008f, y1 - y0, .1f}, vinyl, .003f);
            f.box({-1.99f, (y0 + y1) / 2, .37f}, {.008f, y1 - y0, .17f}, vinyl, .003f);
            Part l = f.as(lamp);
            l.soft({.23f, y1 + .012f, .735f}, {.06f, .022f, .026f}, .008f, amber);
            l.soft({-1.81f, y1 + .012f, .735f}, {.06f, .022f, .026f}, .008f, ruby);
            // Step bracket ahead of the wheel well.
            f.box({.47f, (y0 + y1) / 2 - .02f, .44f}, {.13f, .2f, .02f}, plate, .003f);
        }
    }

    void ramps() {
        Part a = group("Ladder ramps and assist springs", ramp);
        float fold = deg_to_rad(clampf(params.get_float("ramp_angle_deg", 84), 0, 90));
        const float length_ = 1.42f, w = .44f;
        a.rod({kRearEnd - .055f, -kHalf + .02f, kDeck - .05f}, {kRearEnd - .055f, kHalf - .02f, kDeck - .05f},
              .0165f, zinc, 16);
        for (int i = 0; i < 6; i++)
            a.box({kRearEnd - .035f, -.93f + i * .372f, kDeck - .05f}, {.07f, .016f, .07f}, paint, .004f);
        for (float s : sides) {
            // Ramp frame lies along local -X from the hinge before folding.
            Part r = a.local(at({kRearEnd - .055f, s * .63f, kDeck - .05f}) * Mat4::rotation_y(fold));
            for (float d : sides) {
                r.bar({0, d * w * .5f, .03f}, {-length_, d * w * .5f, .03f}, .008f, .065f, paint);
                r.bar({0, d * (w * .5f - .028f), .0f}, {-length_, d * (w * .5f - .028f), .0f}, .056f, .008f,
                      paint);
            }
            int rungs = 9;
            for (int i = 0; i < rungs; i++) {
                float x = -.07f - i * (length_ - .1f) / (rungs - 1);
                // Angle rungs, point up, tops polished by tracks.
                for (float d : sides) {
                    Part q = r.local(at({x, 0, .042f}) * Mat4::rotation_y(d * .785f));
                    q.box({d * .021f, 0, 0}, {.046f, w - .012f, .007f}, paint, .0015f);
                }
                r.box({x, 0, .046f}, {.008f, w - .05f, .0055f}, bare, .001f);
            }
            r.box({-length_ - .035f, 0, .012f}, {.09f, w, .008f}, plate, .002f);
            for (float d : sides) {
                r.bar({-.02f, d * .1f, -.012f}, {-length_ + .05f, d * .1f, -.012f}, .03f, .006f, paint);
                r.add(geom_ops::make_hollow_cylinder(.018f, .029f, .055f, 20, 1, paint, ramp),
                      at({0, d * w * .5f - .0275f, 0}) * Mat4::rotation_x(-kHalfPi));
            }
            // Lift-assist torsion coils round the hinge bar.
            for (float d : sides) {
                Vec3 p{kRearEnd - .055f, s * .63f + d * .045f, kDeck - .05f};
                spring(a, p, p + Y * (d * .1f), .031f, .0055f, 8, bare);
                a.rod(p + Vec3{-.031f, d * .1f, 0}, p + Vec3{-.03f, d * .1f, .2f}, .0055f, bare, 8);
            }
            // Prop leg and spring latch pin.
            r.bar({-length_ * .55f, 0, -.02f}, {-length_ * .55f + .3f, 0, -.028f}, .04f, .03f, paint);
            a.pipe({{kRearEnd + .02f, s * .92f, kDeck},
                    {kRearEnd, s * .92f, kDeck + .42f},
                    {kRearEnd - .1f, s * .88f, kDeck + .44f}},
                   .03f, .011f, zinc);
            a.ring({kRearEnd + .006f, s * .92f, kDeck + .43f}, Y, .02f, .0045f, zinc, 20, 8);
        }
        // Tail lamps recessed in the rear channel, reflective tape between.
        Part l = a.as(lamp);
        for (float s : sides) {
            Vec3 c{kRearEnd - .006f, s * .835f, kDeck - .10f};
            l.block(c, {.02f, .17f, .062f}, .0095f, vinyl, 3, .03f, [](Vec3 p) { return p; });
            l.block(c - X * .008f, {.02f, .145f, .046f}, .0095f, ruby, 3, .03f, [](Vec3 p) { return p; });
        }
        for (int i = -1; i <= 1; i++)
            l.soft({kRearEnd - .009f, i * .13f, kDeck - .10f}, {.016f, .06f, .024f}, .006f, ruby);
        Part plate = l.local(at({kRearEnd - .012f, .42f, kDeck - .18f}) * Mat4::rotation_z(-kHalfPi) *
                             Mat4::rotation_x(kHalfPi));
        plate.box({}, {.30f, .15f, .004f}, white, .001f);
        Rng rng(seed.child("plate"));
        std::string tag;
        for (int i = 0; i < 6; i++) tag += char((i < 2 ? 'A' : '0') + rng.range_int(0, i < 2 ? 25 : 9));
        plate.local(at({0, -.004f, .0025f})).text(tag, .046f, dark, .16f);
    }

    void drawbar() {
        Part a = group("Tongue, jack and safety chains", tongue);
        const float z = kDeck - .115f, nose = 3.78f;
        for (float s : sides)
            channel(a, {kFrontEnd - .75f, s * .80f, z}, {nose, s * .075f, z}, Y * -s, .127f, .045f, paint);
        a.box({nose - .1f, 0, z + .01f}, {.34f, .17f, .13f}, paint, .008f);
        channel(a, {2.86f, -.4f, z}, {2.86f, .4f, z}, X, .1f, .04f, paint);
        coupler(a, {4.06f, 0, z + .02f}, paint, zinc);
        for (float x : {3.88f, 3.80f})
            for (float s : sides) bolt(hex, a, {x, s * .049f, z + .02f}, Y * s, .02f);
        jack(a, {3.28f, 0, 0}, .86f, .032f, zinc, zinc, vinyl);
        a.box({3.28f, 0, z + .05f}, {.12f, .30f, .014f}, paint, .003f);
        // Steel tool tray filling the A-frame.
        Part t = a.as(frame);
        t.box({2.62f, 0, z + .03f}, {.34f, .82f, .012f}, plate, .002f);
        t.box({2.62f, 0, z + .20f}, {.33f, .80f, .30f}, plate, .012f);
        t.block({2.62f, 0, z + .365f}, {.36f, .84f, .035f}, .01f, plate, 2, .1f, [](Vec3 p) {
            p.z += .012f * (1 - sq(p.x / .18f));
            return p;
        });
        lozenges(t, {2.47f, -.38f, z + .394f}, {.30f, 0, 0}, {0, .76f, 0}, 8, 20);
        for (float s : sides) {
            t.box({2.795f, s * .24f, z + .32f}, {.014f, .05f, .08f}, zinc, .004f);
            t.pipe({{2.80f, s * .24f - .018f, z + .29f},
                    {2.815f, s * .24f - .018f, z + .27f},
                    {2.815f, s * .24f + .018f, z + .27f},
                    {2.80f, s * .24f + .018f, z + .29f}},
                   .008f, .003f, zinc, 8);
        }
        // Chains drape from the nose plate and are hooked back on themselves.
        for (float s : sides)
            chain(a,
                  {{nose - .05f, s * .09f, z - .06f},
                   {nose + .05f, s * .13f, z - .22f},
                   {nose + .12f, s * .14f, z - .38f},
                   {nose + .02f, s * .15f, z - .455f},
                   {nose - .14f, s * .19f, z - .47f},
                   {nose - .26f, s * .16f, z - .478f},
                   {nose - .34f, s * .23f, z - .478f}},
                  .034f, .0048f, chainSteel);
        for (float s : sides) {
            Vec3 e{nose - .39f, s * .25f, .034f};
            a.pipe({e + X * .05f, e, e + Vec3{-.05f, 0, 0}, e + Vec3{-.08f, .02f, 0}, e + Vec3{-.06f, .045f, 0},
                    e + Vec3{-.02f, .038f, 0}},
                   .02f, .0075f, zinc, 9);
        }
        CurveSet wire;
        wire.name = "Wiring harness and breakaway lanyard";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = vinyl;
        wire.part = tongue;
        std::vector<Vec3> loom{{2.4f, .3f, z},          {2.9f, .36f, z + .05f},  {3.4f, .2f, z + .072f},
                               {3.7f, .08f, z + .085f}, {3.86f, .09f, z + .10f}, {3.93f, .16f, z - .05f},
                               {3.90f, .2f, z - .22f},  {3.80f, .18f, z - .30f}, {3.70f, .13f, z - .2f}};
        wire.add_strand(loom, std::vector<float>(loom.size(), .0065f));
        std::vector<Vec3> lanyard{{3.7f, -.09f, z + .08f},
                                  {3.82f, -.13f, z + .02f},
                                  {3.96f, -.12f, z - .12f},
                                  {4.05f, -.05f, z - .05f},
                                  {4.08f, 0, z + .08f}};
        wire.add_strand(lanyard, std::vector<float>(lanyard.size(), .0025f));
        asset.curves.push_back(std::move(wire));
        Part plug = a.local(at({3.70f, .13f, z - .2f}) * Mat4::rotation_y(-.5f));
        plug.lathe({}, Z,
                   {{.008f, -.02f}, {.017f, 0}, {.023f, .015f}, {.023f, .06f}, {.02f, .062f}, {0, .062f}},
                   vinyl, 20);
        a.soft({3.62f, -.075f, z + .09f}, {.09f, .05f, .06f}, .01f, vinyl);
        for (float s : sides)
            a.as(lamp).soft({kFrontEnd - .06f, s * (kHalf + .012f), kDeck - .10f}, {.06f, .02f, .026f}, .008f,
                            amber);
        // Conspicuity tape on both side rails.
        Part tape = a.as(lamp);
        for (float s : sides)
            for (int i = 0; i < 16; i++) {
                float x = i < 5 ? kRearEnd + .1f + i * .2f : .52f + (i - 5) * .165f;
                tape.box({x, s * (kHalf + .0055f), kDeck - .118f}, {i < 5 ? .19f : .155f, .002f, .036f},
                         i % 2 ? white : ruby, .0005f);
            }
    }

    void yard() {
        CutoutVolume pad;
        pad.half_extents = {4.6f, 1.7f, .1f};
        pad.target_z = -.012f;
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto &h = asset.terrain_hint;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 6;
        h.slope_deg = .6f;
        h.relief_amplitude = .1f;
        h.grass_density = .12f;
        h.preferred_target_z = .7f;
        h.preferred_camera_dist = 9;
        const auto &rock = asset.custom_materials.get(pad.surface_material);
        Vec3 rgb = rock.reflectance.to_linear_srgb();
        Vec4 base{rgb.x, rgb.y, rgb.z, rock.reflectance.nir_850nm()};
        Vec3 shift = Rng(seed.child("yard")).unit_sphere() * 13;
        const Vec2 lo{-3.75f, -1.6f}, hi{4.5f, 1.6f};
        apron(
            "Compacted gravel", ground, lo, hi, .03f, pad.surface_material,
            [&](Vec3 p) {
                float n = fbm(p * 1.6f + shift, 4), lane = bell((std::abs(p.y) - kTrack) / .15f);
                float k = 1 + .22f * n - .12f * lane;
                return Vec4{base.x * k, base.y * k, base.z * k * (1 - .05f * n), base.w * k};
            },
            [&](Vec3 p) {
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}) +
                             .22f * gradient_noise(p * 1.8f + shift);
                float lane = bell((std::abs(p.y) - kTrack) / .13f);
                float z = .009f * fbm(p * 4 + shift, 3) + .004f * gradient_noise(p * 24) - .006f * lane;
                for (float x : kAxles) z = lerpf(z, 0, bell((p.x - x) / .12f) * lane);
                z = lerpf(z, 0, bell(length(Vec2{p.x - 3.28f, p.y}) / .15f));
                return lerpf(-.06f, z, smoothstep(0, .55f, edge));
            },
            [&](Vec3 p) { return .3f * wet * bell((std::abs(p.y) - kTrack) / .2f); });
        stones(
            ground, lo, hi, 11000, .004f, .024f, mat_id(B::GravelRoad),
            [&](Vec3 p) {
                float rim =
                    std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}) + .3f * gradient_noise(p * 1.3f);
                return (.85f - .5f * bell((std::abs(p.y) - kTrack) / .12f)) * smoothstep(0, .8f, rim);
            },
            0);
        tufts(grass, lo, hi, 420, .16f, [&](Vec3 p) {
            return .8f * smoothstep(.12f, .5f, gradient_noise(p * .8f + shift) + .15f * (std::abs(p.y) < .8f));
        });
    }

    void build() {
        planks();
        chassis();
        fenders();
        ramps();
        drawbar();
        uint32_t rim = roadWheel({.3555f, .1905f, .215f, kAxle, .9f, .008f}, rubber, treadMat, disc, paint,
                                 zinc, tyre, wheel);
        InstanceGroup wheels;
        wheels.prototype_index = rim;
        for (float x : kAxles)
            for (float s : sides) wheels.add(at({x, s * kTrack, kAxle}) * Mat4::rotation_z(s < 0 ? kPi : 0));
        asset.instances.push_back(std::move(wheels));
        Prototype stud;
        stud.name = "Raised tread lozenge";
        Mesh &m = stud.meshes.emplace_back();
        Part{&m, fender}.patch(
            8, 2, bare,
            [](float u, float v) {
                float k = kTwoPi * u, r = v < .4f ? 1 : v < .8f ? .8f : 0;
                return Vec3{.0135f * r * std::cos(k), .0042f * r * std::sin(k), v < .4f ? 0 : .0019f};
            },
            {0, 0, -1}, true);
        studs.prototype_index = asset.add_prototype(std::move(stud));
        asset.instances.push_back(std::move(studs));
        yard();
        for (auto &g : fasteners) asset.instances.push_back(std::move(g));
        settle(.3f, ground);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 1240;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "flatbed_equipment_trailer";
    asset.category = "vehicle.trailer";
    asset.meshes.reserve(32);
    Scene{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "flatbed_equipment_trailer", "vehicle.trailer",
    "Tandem-axle flatbed equipment trailer with treated plank deck, diamond plate fenders and fold-up ramps",
    generate)
