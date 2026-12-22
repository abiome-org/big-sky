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
    Mat glazing(const char *name, Vec3 through, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "_" + name;
        m.transmittance = Spectrum12::from_rgb_and_nir(through * (1 - .7f * burn), nir * (1 - .7f * burn));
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
    // Local +X points at the bow and the coupler. Stations in metres.
    static constexpr float kStern = -2.62f, kLength = 5.55f, kBeam = 1.17f, kKeel = .56f, kSole = .93f;
    static constexpr float kAxle = .322f, kTrack = 1.12f;
    static constexpr std::array<float, 2> kAxles{-.62f, -1.42f};
    PartId hull = asset.register_part("Moulded hull", "watercraft.hull");
    PartId deck = asset.register_part("Deck and cockpit liner", "watercraft.deck");
    PartId screen = asset.register_part("Curved windshield", "watercraft.glass");
    PartId seat = asset.register_part("Upholstery", "watercraft.seat");
    PartId motor = asset.register_part("Outboard motor", "watercraft.engine");
    PartId fitting = asset.register_part("Stainless deck hardware", "watercraft.fitting");
    PartId frame = asset.register_part("Galvanized trailer frame", "vehicle.frame");
    PartId bunk = asset.register_part("Carpeted bunks", "vehicle.cargo");
    PartId winch = asset.register_part("Winch stand", "vehicle.hitch");
    PartId lamp = asset.register_part("Trailer lamps", "vehicle.lamp");
    PartId tyre = asset.register_part("Trailer tires", "vehicle.tire");
    PartId wheel = asset.register_part("Galvanized wheels", "vehicle.wheel");
    PartId ground = asset.register_part("Storage lot asphalt", "ground.asphalt");

    Vec3 coat() const {
        auto name = params.get_string("hull_color", "navy");
        if (name == "red") return {.26f, .010f, .012f};
        if (name == "teal") return {.008f, .13f, .14f};
        if (name == "black") return {.012f, .012f, .014f};
        return {.006f, .016f, .062f};
    }
    Mat dark = finish({.name = "cavity", .rgb = {.006f, .006f, .006f}, .nir = .01f, .rough = .95f, .grain = 0});
    Mat gel = finish({.name = "white_gelcoat",
                      .rgb = {.63f, .63f, .605f},
                      .nir = .64f,
                      .rough = .24f,
                      .coat = .7f,
                      .grain = 800,
                      .relief = .004f,
                      .dirt = {.36f, .33f, .27f},
                      .soil = .5f,
                      .density = 1650,
                      .combustible = .3f});
    Mat accent = finish({.name = "coloured_gelcoat",
                         .rgb = coat(),
                         .nir = .05f + .8f * coat().x,
                         .rough = .2f,
                         .coat = .85f,
                         .grain = 800,
                         .relief = .004f,
                         .dirt = {.10f, .098f, .09f},
                         .soil = .35f,
                         .density = 1650,
                         .combustible = .3f});
    Mat stripe = finish({.name = "silver_pinstripe",
                         .rgb = {.42f, .43f, .45f},
                         .nir = .48f,
                         .rough = .25f,
                         .metal = .5f,
                         .coat = .5f,
                         .grain = 0});
    Mat liner = finish({.name = "nonskid_liner",
                        .rgb = {.50f, .49f, .455f},
                        .nir = .56f,
                        .rough = .58f,
                        .coat = .08f,
                        .grain = 190,
                        .relief = .14f,
                        .dirt = {.27f, .24f, .19f},
                        .soil = .6f,
                        .density = 1650});
    Mat sole = finish({.name = "foam_decking",
                       .rgb = {.115f, .10f, .085f},
                       .nir = .2f,
                       .rough = .86f,
                       .grain = 260,
                       .relief = .1f,
                       .combustible = .5f});
    Mat vinylWhite = finish({.name = "white_marine_vinyl",
                             .rgb = {.56f, .555f, .525f},
                             .nir = .62f,
                             .rough = .47f,
                             .coat = .1f,
                             .grain = 340,
                             .relief = .05f,
                             .dirt = {.34f, .30f, .24f},
                             .soil = .4f,
                             .combustible = .5f});
    Mat vinylBlue = finish({.name = "coloured_marine_vinyl",
                            .rgb = coat() * 1.3f + Vec3(.006f),
                            .nir = .16f,
                            .rough = .46f,
                            .coat = .1f,
                            .grain = 340,
                            .relief = .05f,
                            .soil = .25f,
                            .combustible = .5f});
    Mat vinyl = finish({.name = "black_vinyl",
                        .rgb = {.015f, .015f, .016f},
                        .nir = .05f,
                        .rough = .48f,
                        .grain = 300,
                        .relief = .05f});
    Mat stainless = finish({.name = "polished_stainless",
                            .rgb = {.54f, .545f, .55f},
                            .nir = .58f,
                            .rough = .13f,
                            .metal = .96f,
                            .grain = 0,
                            .soil = .1f});
    Mat anodized = finish({.name = "anodized_frame",
                           .rgb = {.40f, .405f, .41f},
                           .nir = .46f,
                           .rough = .28f,
                           .metal = .85f,
                           .grain = 0,
                           .soil = .15f});
    Mat cowl = finish({.name = "cowling_enamel",
                       .rgb = {.013f, .0135f, .015f},
                       .nir = .035f,
                       .rough = .2f,
                       .metal = .15f,
                       .coat = .8f,
                       .grain = 0,
                       .dirt = {.09f, .085f, .075f},
                       .soil = .35f});
    Mat leg = finish({.name = "lower_unit_enamel",
                      .rgb = {.020f, .021f, .023f},
                      .nir = .04f,
                      .rough = .32f,
                      .metal = .2f,
                      .coat = .5f,
                      .grain = 200,
                      .relief = .02f,
                      .dirt = {.12f, .115f, .10f},
                      .soil = .4f});
    Mat zinc = galvanized("hot_dip_zinc", 1.05f, .36f);
    Mat bright = galvanized("zinc_plate", 1.2f, .27f);
    Mat chainSteel = galvanized("chain_zinc", .62f, .42f);
    Mat carpet = finish({.name = "bunk_carpet",
                         .rgb = {.028f, .029f, .031f},
                         .nir = .09f,
                         .rough = .97f,
                         .grain = 520,
                         .relief = .28f,
                         .dirt = {.09f, .08f, .066f},
                         .combustible = .8f});
    Mat pvc = finish({.name = "guide_post_pvc",
                      .rgb = {.58f, .58f, .55f},
                      .nir = .6f,
                      .rough = .42f,
                      .coat = .1f,
                      .grain = 0,
                      .dirt = {.36f, .33f, .27f}});
    Mat rubber = finish({.name = "tire_compound",
                         .rgb = {.017f, .0168f, .0165f},
                         .nir = .035f,
                         .rough = .85f,
                         .grain = 244,
                         .relief = .1f,
                         .dirt = {.055f, .05f, .044f},
                         .combustible = .6f});
    Mat treadMat = finish({.name = "road_worn_tread",
                           .rgb = {.029f, .0285f, .028f},
                           .nir = .05f,
                           .rough = .88f,
                           .grain = 200,
                           .relief = .1f,
                           .dirt = {.08f, .073f, .064f},
                           .combustible = .6f});
    Mat ruby = finish(
        {.name = "ruby_lens", .rgb = {.34f, .008f, .008f}, .nir = .4f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat amber = finish(
        {.name = "amber_lens", .rgb = {.6f, .15f, .006f}, .nir = .5f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat strap = finish({.name = "winch_webbing",
                        .rgb = {.44f, .22f, .010f},
                        .nir = .5f,
                        .rough = .82f,
                        .grain = 600,
                        .relief = .1f,
                        .combustible = .7f});
    Mat glass = glazing("smoked_acrylic", {.33f, .37f, .39f}, .42f);
    int hex = fastener(bright, frame);

    // --- Hull form. t runs transom (0) to stem (1), port side is +Y. ---
    static float full(float t, float from, float power) {
        float k = saturate((t - from) / (1 - from));
        return 1 - std::pow(k, power);
    }
    static float beam(float t) {
        return kBeam * (.955f + .045f * std::sin(kPi * std::min(1.f, t * 1.25f))) *
               std::pow(full(t, .30f, 2.5f), .82f);
    }
    static float chine(float t) { return .985f * std::pow(full(t, .16f, 1.95f), 1.05f); }
    static float sheer(float t) { return 1.42f + .05f * t + .27f * t * t; }
    static float keel(float t) {
        return kKeel + (sheer(1) - .10f - kKeel) * std::pow(saturate((t - .50f) / .50f), 2.9f);
    }
    static float chineZ(float t) {
        float dead = lerpf(.36f, 1.02f, std::pow(saturate((t - .1f) / .9f), 1.5f));
        return std::min(keel(t) + chine(t) * dead, sheer(t) - .16f * full(t, .5f, 3) - .02f);
    }
    // v: 0 keel, .5 chine, .54 outer chine, 1 sheer.
    Vec3 section(float t, float v) const {
        float x = kStern + kLength * t, k = keel(t), c = chine(t), cz = chineZ(t), b = beam(t), s = sheer(t);
        // The stem rakes forward above the forefoot.
        float rake = .16f * smoothstep(.70f, 1.f, t);
        if (v <= .5f) {
            float q = v / .5f, y = c * q, z = lerpf(k, cz, q) - .016f * std::sin(kPi * q) * (1 - t);
            float fade = 1 - smoothstep(.72f, .93f, t);
            // Lifting strakes: flat underside, sharp outer edge.
            for (float at_ : {.36f, .68f}) {
                float d = (q - at_) * c;
                if (d > -.05f && d < 0) z -= .020f * (1 + d / .05f) * fade;
                if (d >= 0 && d < .008f) z -= .020f * (1 - d / .008f) * fade;
            }
            return {x + rake * (z - k) / .9f, y, z};
        }
        float lip = .035f * (1 - smoothstep(.75f, .97f, t));
        if (v <= .54f) return {x + rake * (cz - k) / .9f, c + lip * (v - .5f) / .04f, cz - .004f};
        float q = (v - .54f) / .46f, z = lerpf(cz, s, q);
        float flare = lerpf(.10f, -.16f, smoothstep(.25f, .85f, t)); // convex aft, hollow in the bow
        float y = lerpf(c + lip, b, q) + flare * std::sin(kPi * q) * std::min(1.f, (b + .1f) * 1.1f) * .75f;
        return {x + rake * (z - k) / .9f, std::max(y, 0.f), z};
    }
    Vec3 rail(float t) const { return section(t, 1); }
    // Half-breadth available to the interior mouldings at a given height.
    float inside(float x, float z) const {
        float t = clampf((x - kStern) / kLength, 0, 1);
        Vec3 last = section(t, 0);
        for (int i = 1; i <= 48; i++) {
            Vec3 p = section(t, i / 48.f);
            if (p.z >= z && p.z > last.z)
                return std::max(0.f, lerpf(last.y, p.y, saturate((z - last.z) / (p.z - last.z))) - .03f);
            last = p;
        }
        return std::max(0.f, last.y - .03f);
    }
    // The bow well steps up as the forefoot rises.
    float floorZ(float x) const { return std::max(kSole, keel(clampf((x - kStern) / kLength, 0, 1)) + .24f); }
    // Coloured topside panel with a rising sweep toward the bow.
    static float sweepLow(float t) { return .60f + .10f * smoothstep(.2f, .95f, t); }
    static float sweepHigh(float t) {
        return .845f - .10f * smoothstep(.10f, .55f, t) * (1 - smoothstep(.55f, 1.f, t)) + .05f * t;
    }
    float station(float u) const { return 1 - std::pow(1 - u, 1.35f); }

    void shell() {
        Part a = group("Deep-V hull", hull);
        const int n = 132;
        const Vec3 core{0, 0, 1.15f};
        for (float s : sides) {
            Part f = a.mirror(s);
            auto band = [&](int rows, Mat mat, auto lo, auto hi) {
                f.patch(
                    n, rows, mat,
                    [&](float u, float v) {
                        float t = station(u);
                        return section(t, lerpf(lo(t), hi(t), v));
                    },
                    core);
            };
            auto c = [](float v) { return [v](float) { return v; }; };
            band(56, gel, c(0), c(.5f));
            band(2, gel, c(.5f), c(.54f));
            band(4, gel, c(.54f), sweepLow);
            band(16, accent, sweepLow, sweepHigh);
            band(2, stripe, sweepHigh, [](float t) { return sweepHigh(t) + .018f; });
            band(
                2, gel, [](float t) { return sweepHigh(t) + .018f; },
                [](float t) { return sweepHigh(t) + .034f; });
            band(
                1, accent, [](float t) { return sweepHigh(t) + .034f; },
                [](float t) { return sweepHigh(t) + .046f; });
            band(8, gel, [](float t) { return sweepHigh(t) + .046f; }, c(1));
            // Transom with a knuckle at the chine.
            f.patch(
                14, 40, gel,
                [&](float u, float v) {
                    Vec3 p = section(0, v);
                    return Vec3{p.x - .02f * bell((v - .8f) / .5f), p.y * u,
                                u < 1 ? lerpf(section(0, v).z, p.z, u) : p.z};
                },
                core);
            // Rub rail: black extrusion with a stainless insert.
            Path rub, insert;
            for (int i = 0; i <= 110; i++) {
                Vec3 p = rail(station(i / 110.f));
                Vec3 q = rail(std::min(1.f, station(i / 110.f) + .01f)),
                     r = rail(std::max(0.f, station(i / 110.f) - .01f));
                Vec3 out = normalize(cross(Vec3{q.x - r.x, q.y - r.y, 0}, Z)) * -1.f;
                if (out.y < 0 && p.y > .1f) out = out * -1.f;
                rub.push_back(p + Vec3{0, .006f, -.012f});
                insert.push_back(p + out * .024f + Vec3{0, .004f, -.012f});
            }
            f.sweep(rub, rect(.048f, .05f, .014f), vinyl);
            f.sweep(insert, circle(.0085f, 8), stainless);
            f.as(fitting).rod(section(0, .62f) + Vec3{-.03f, -.16f, 0}, section(0, .62f) + Vec3{0, -.16f, 0},
                              .021f, stainless, 20);
            // Trim tab hinged below the transom.
            Vec3 tab = section(0, .34f);
            f.as(fitting)
                .local(at(tab + Vec3{-.10f, -.05f, -.004f}) * Mat4::rotation_x(.36f))
                .box({}, {.22f, .27f, .006f}, stainless, .001f);
            f.as(fitting).rod(tab + Vec3{-.12f, -.05f, .01f}, tab + Vec3{-.02f, -.05f, .2f}, .012f, vinyl);
        }
        // Keel guard and bow eye.
        Part b = a.as(fitting);
        Vec3 e = section(.9f, .0f) + Vec3{.02f, 0, .0f};
        b.pipe({e + Vec3{-.02f, -.022f, .03f}, e + Vec3{.055f, -.022f, .012f}, e + Vec3{.055f, .022f, .012f},
                e + Vec3{-.02f, .022f, .03f}},
               .02f, .0075f, stainless, 10);
        // Registration on both bows, following the flare.
        Rng rng(seed.child("registration"));
        std::string tag = params.get_string("registration", "");
        if (tag.empty()) {
            const char *letters = "ABCDEFGHJKLMNPRSTUVWXYZ";
            for (int i = 0; i < 4; i++) tag += char('0' + rng.range_int(0, 9));
            tag += ' ';
            for (int i = 0; i < 2; i++) tag += letters[rng.range_int(0, 22)];
        }
        for (float s : sides) {
            const float t = .70f, v = .915f;
            Vec3 p = section(t, v), du = section(t + .05f, v) - section(t - .05f, v),
                 dv = section(t, v + .04f) - section(t, v - .04f);
            Vec3 along = normalize(du), n0 = normalize(cross(dv, du));
            if (n0.y < 0) n0 = n0 * -1.f;
            p.y *= s, along.y *= s, n0.y *= s;
            along = along * -s; // Reads left to right from either side.
            Vec3 up = cross(n0, along);
            a.local(Mat4::from_basis(along, up, n0, p + n0 * .004f)).text(tag, .078f, accent, .19f, .006f);
        }
    }

    // Deck opening: one coaming line round cockpit and bow well.
    // Loop parameter q: transom centreline (0) to stem (1).
    Vec3 outer(float q) const {
        if (q < .14f) {
            Vec3 p = rail(0);
            return {p.x, p.y * q / .14f, p.z};
        }
        return rail((q - .14f) / .86f);
    }
    Vec3 inner(float q) const {
        const float aft = kStern + .46f, fore = kStern + kLength * .90f;
        if (q < .14f) {
            float k = q / .14f;
            return {aft + .10f * std::pow(k, 6.f), (rail(0).y - .24f) * k, sheer(0) + .035f};
        }
        float t = (q - .14f) / .86f;
        float x = lerpf(aft + .10f, fore, t), hullT = clampf((x - kStern) / kLength, 0, 1);
        float side = std::max(0.f, beam(hullT) - .20f);
        float nose = std::sqrt(std::max(0.f, 1 - std::pow(t, 9.f)));
        return {x, std::max(0.f, side * nose), sheer(hullT) + .035f};
    }
    void topsides() {
        Part a = group("Deck moulding and liner", deck);
        const Vec3 below{0, 0, 0};
        for (float s : sides) {
            Part f = a.mirror(s);
            f.patch(
                150, 14, gel,
                [&](float u, float v) {
                    Vec3 o = outer(u), i = inner(u);
                    Vec3 p = lerp(o, i, v);
                    float round = std::sqrt(std::max(0.f, 1 - sq(1 - std::min(1.f, v * 5))));
                    p.z = lerpf(o.z, i.z, round) + .012f * std::sin(kPi * v);
                    return p;
                },
                below);
            // Rolled coaming edge, liner wall and toe kick.
            f.patch(150, 14, gel,
                    [&](float u, float v) {
                        Vec3 p = inner(u);
                        Vec3 in = normalize(Vec3{clampf(p.x, -1.4f, 1.6f) - p.x, -p.y, 0} + X * 1e-5f);
                        float t = std::min(1.f, v * 4) * kHalfPi, drop = std::max(0.f, v - .25f) / .75f;
                        p += in * (.022f * std::sin(t) + .05f * drop);
                        p.z += -.022f * (1 - std::cos(t)) - drop * (p.z - .022f - floorZ(p.x));
                        p.y = std::min(p.y, inside(p.x, p.z));
                        return p;
                    },
                    {0, 5, 1});
            f.patch(
                150, 6, sole,
                [&](float u, float v) {
                    Vec3 p = inner(u);
                    float x = lerpf(p.x, clampf(p.x, -1.9f, 1.9f), v), z = floorZ(x) + .004f;
                    return Vec3{x, std::min(p.y, inside(x, z)) * (1 - v), z};
                },
                below);
            // Moulded cockpit side pocket and grab rail.
            Part h = f.as(fitting);
            for (float x : {-1.35f, 1.5f}) {
                float t = (x - kStern) / kLength;
                Vec3 p{x, beam(t) - .105f, sheer(t) + .043f};
                h.pipe({p - X * .15f, p + Vec3{-.13f, 0, .045f}, p + Vec3{.13f, 0, .045f}, p + X * .15f}, .03f,
                       .011f, stainless, 12);
            }
            // Pull-up cleats and rod holders.
            for (float t : {.06f, .52f, .86f}) {
                Vec3 p = rail(t);
                p = {p.x, p.y - .085f - .04f * (t > .8f), sheer(t) + .042f};
                h.soft(p, {.05f, .032f, .022f}, .008f, stainless);
                h.block(p + Z * .024f, {.17f, .022f, .016f}, .0078f, stainless, 3, .03f, [](Vec3 q) {
                    q.z += .010f * sq(q.x / .085f);
                    q.y *= 1 - .4f * sq(q.x / .085f);
                    return q;
                });
            }
            for (float x : {-1.95f, -.8f}) {
                float t = (x - kStern) / kLength;
                h.local(at({x, beam(t) - .10f, sheer(t) + .040f}) * Mat4::rotation_x(.3f))
                    .lathe({}, Z, {{.036f, 0}, {.036f, .005f}, {.026f, .008f}, {.022f, .004f}, {.021f, -.05f}},
                           stainless, 24);
                h.rod({x, beam(t) - .10f, sheer(t) + .036f}, {x, beam(t) - .10f, sheer(t) + .041f}, .021f, dark,
                      20);
            }
            // Bow rail on three stanchions.
            Path bow;
            for (int i = 0; i <= 26; i++) {
                float t = lerpf(.66f, .975f, i / 26.f);
                Vec3 p = rail(t);
                float lift = .15f * std::sin(kHalfPi * std::min(1.f, i / 5.f)) * std::min(1.f, (26 - i) / 4.f);
                bow.push_back({p.x - .02f, std::max(.045f, p.y - .075f), sheer(t) + .04f + lift});
            }
            h.sweep(bow, circle(.0115f, 12), stainless);
            for (int i : {7, 14, 20})
                h.rod(bow[i], {bow[i].x - .01f, bow[i].y, bow[i].z - .15f}, .0095f, stainless);
            // Swim platforms flank the splash well.
            f.block({kStern - .15f, .70f, 1.0f}, {.36f, .62f, .09f}, .035f, gel, 5, .05f, [](Vec3 p) {
                p.y -= .10f * sq(saturate(-p.x / .18f)) * (p.y > 0 ? 1.f : 0.f);
                return p;
            });
            f.box({kStern - .16f, .69f, 1.046f}, {.27f, .47f, .006f}, sole, .002f);
        }
        // Helm and passenger consoles with a moulded dash brow.
        for (float s : sides) {
            Part f = a.mirror(s);
            f.block({.36f, .60f, 1.21f}, {.62f, .60f, .60f}, .07f, liner, 5, .05f, [&](Vec3 p) {
                float up = (p.z + .3f) / .6f;
                p.x += (p.x < 0 ? .16f : -.02f) * up;
                p.y = std::min(p.y, inside(p.x + .36f, p.z + 1.21f) - .60f);
                return p;
            });
            f.block({.46f, .60f, 1.52f}, {.60f, .64f, .09f}, .035f, gel, 4, .05f, [](Vec3 p) {
                p.z += .05f * bell((p.x + .12f) / .16f) - .10f * saturate((p.x - .05f) / .3f);
                return p;
            });
        }
        // Splash well around the engine bracket.
        a.box({kStern + .17f, 0, 1.40f}, {.30f, .60f, .10f}, dark, .01f);
        a.box({kStern + .17f, 0, 1.452f}, {.29f, .58f, .006f}, liner, .002f);

        Part d = a.as(fitting).local(at({.20f, -.60f, 1.50f}) * Mat4::rotation_y(-1.02f));
        // Instrument face: six gauges and a multifunction display.
        d.box({0, 0, 0}, {.20f, .46f, .012f}, vinyl, .004f);
        d.box({.01f, 0, .009f}, {.13f, .17f, .006f}, dark, .002f);
        for (float s : sides)
            for (float x : {-.045f, .045f})
                d.lathe({x, s * .155f, .006f}, Z,
                        {{.037f, 0}, {.037f, .007f}, {.031f, .008f}, {.030f, .003f}, {0, .003f}},
                        s > 0 ? stainless : anodized, 24);
        Vec3 hub{.02f, -.60f, 1.40f};
        Vec3 axis = normalize(Vec3{-1, 0, .42f});
        Basis w = Basis::from_normal(axis);
        d = a.as(fitting);
        d.rod(hub - axis * .16f, hub, .022f, vinyl);
        d.ring(hub, axis, .165f, .013f, vinyl, 48, 10);
        for (int i = 0; i < 3; i++) {
            Vec3 e = w.tangent * std::cos(kTwoPi * i / 3 + .5f) + w.bitangent * std::sin(kTwoPi * i / 3 + .5f);
            d.bar(hub - axis * .012f, hub + e * .16f, .022f, .006f, stainless, axis);
        }
        d.lathe(hub - axis * .02f, axis, {{.034f, 0}, {.034f, .014f}, {.02f, .024f}, {0, .026f}}, vinyl, 20);
        // Binnacle throttle on the gunwale side.
        d.soft({-.05f, -.93f, 1.35f}, {.13f, .06f, .10f}, .02f, vinyl);
        d.rod({-.05f, -.90f, 1.38f}, {-.10f, -.885f, 1.52f}, .008f, stainless);
        d.rod({-.10f, -.93f, 1.52f}, {-.10f, -.85f, 1.52f}, .015f, vinyl);
        // Navigation light and horn at the stem.
        d.block({kStern + kLength * .955f, 0, sheer(.95f) + .058f}, {.11f, .055f, .035f}, .015f, stainless, 4,
                .03f, [](Vec3 p) { return p; });
        d.rod({kStern + .22f, .80f, 1.46f}, {kStern + .22f, .80f, 2.12f}, .009f, stainless);
        d.lathe({kStern + .22f, .80f, 2.10f}, Z,
                {{.016f, 0}, {.018f, .01f}, {.018f, .045f}, {.02f, .047f}, {.02f, .055f}, {0, .06f}}, pvc, 18);
    }

    void windshield() {
        Part a = group("Wraparound windshield", screen);
        // Plan sweeps from the cockpit side forward round the dash.
        auto foot = [](float u) {
            float k = std::abs(2 * u - 1), side = u < .5f ? -1 : 1;
            float x = lerpf(1.02f, -.42f, std::pow(k, 2.4f)), y = side * (1.0f - std::pow(1 - k, 2.1f));
            float t = clampf((x - kStern) / kLength, 0, 1);
            return Vec3{x, y * std::min(.985f, beam(t) - .10f), sheer(t) + .045f + .055f * sq(1 - k)};
        };
        auto pane = [&](float u, float v) {
            Vec3 p = foot(u);
            float k = std::abs(2 * u - 1), h = .44f * (1 - .30f * std::pow(k, 5.f));
            Vec3 in = Vec3{-.72f * (1 - .5f * k), -.20f * p.y, 0};
            return p + (in * v + Z * (v + .06f * std::sin(kPi * v))) * h;
        };
        const float gap = .115f;
        // Two wing panes and a hinged walk-through centre light.
        const std::array<Vec2, 3> spans{Vec2{.0f, .5f - gap}, Vec2{.5f - gap, .5f + gap}, Vec2{.5f + gap, 1.f}};
        for (Vec2 r : spans) {
            a.patch(44, 12, glass,
                    [&](float u, float v) { return pane(lerpf(r.x + .003f, r.y - .003f, u), v); },
                    {-.3f, 0, 1.4f});
            Path loop;
            for (int i = 0; i < 44; i++) loop.push_back(pane(lerpf(r.x + .002f, r.y - .002f, i / 44.f), 0));
            for (int i = 0; i < 12; i++) loop.push_back(pane(r.y - .002f, i / 12.f));
            for (int i = 0; i < 44; i++) loop.push_back(pane(lerpf(r.y - .002f, r.x + .002f, i / 44.f), 1));
            for (int i = 0; i < 12; i++) loop.push_back(pane(r.x + .002f, 1 - i / 12.f));
            a.as(fitting).sweep(loop, circle(.0125f, 9), anodized, Z, true);
        }
        for (float s : sides) {
            for (float u : {.5f + s * .23f, .5f + s * .36f}) {
                Path post;
                for (int i = 0; i <= 8; i++) post.push_back(pane(u, i / 8.f));
                a.as(fitting).sweep(post, circle(.0075f, 8), anodized);
                Vec3 p = pane(u, .98f), q = foot(u) + Vec3{-.50f, -.02f * s, .0f};
                q.z = std::max(q.z - .02f, 1.46f);
                a.as(fitting).rod(p, q, .008f, stainless);
            }
        }
    }

    // Cushion: piped, crowned and channel-stitched.
    void cushion(const Part &a, Vec3 c, Vec3 size, Mat face, Mat piping, int channels) {
        a.block(c, size, std::min(.045f, size.z * .45f), face, 5, .028f, [&](Vec3 p) {
            float ex = 1 - sq(2 * p.x / size.x), ey = 1 - sq(2 * p.y / size.y);
            if (p.z > 0) {
                p.z += .014f * std::sqrt(std::max(0.f, ex * ey));
                for (int i = 1; i < channels; i++)
                    p.z -= .008f * bell((p.x / size.x + .5f - float(i) / channels) * size.x / .009f);
            }
            return p;
        });
        float hx = size.x * .5f - .012f, hy = size.y * .5f - .012f, z = c.z + size.z * .5f - .028f;
        Path loop;
        for (Vec2 k : {Vec2{-1, -1}, Vec2{1, -1}, Vec2{1, 1}, Vec2{-1, 1}})
            for (int i = 0; i < 6; i++) {
                float t =
                    kHalfPi * (i / 5.f) + (k.x < 0 ? (k.y < 0 ? kPi : kHalfPi) : (k.y < 0 ? 1.5f * kPi : 0));
                loop.push_back({c.x + k.x * (hx - .035f) + .046f * std::cos(t),
                                c.y + k.y * (hy - .035f) + .046f * std::sin(t), z});
            }
        a.sweep(loop, circle(.0055f, 7), piping, Z, true);
    }
    void upholstery() {
        Part a = group("Helm chairs and lounges", seat);
        for (float s : sides) {
            Part f = a.local(at({-.62f, s * .60f, kSole}));
            f.as(fitting).lathe({0, 0, 0}, Z,
                                {{.15f, 0},
                                 {.15f, .012f},
                                 {.05f, .022f},
                                 {.036f, .03f},
                                 {.036f, .30f},
                                 {.12f, .31f},
                                 {.12f, .325f}},
                                anodized, 32);
            cushion(f, {.02f, 0, .39f}, {.52f, .54f, .15f}, vinylWhite, vinylBlue, 3);
            Part b = f.local(at({-.25f, 0, .40f}) * Mat4::rotation_y(-.16f));
            b.block({0, 0, .28f}, {.13f, .54f, .54f}, .055f, vinylWhite, 6, .028f, [](Vec3 p) {
                float up = (p.z + .27f) / .54f, wing = std::pow(std::abs(p.y) / .27f, 3.f);
                p.y *= 1 - .22f * std::pow(up, 3.f);
                if (p.x > 0) {
                    p.x += .07f * wing * (1 - .4f * up);
                    for (float k : {.32f, .5f, .68f}) p.x -= .008f * bell((up - k) / .014f) * (1 - wing);
                }
                return p;
            });
            b.block({.068f, 0, .30f}, {.05f, .30f, .40f}, .022f, vinylBlue, 5, .028f, [](Vec3 p) {
                for (float k : {-.09f, 0.f, .09f}) p.x -= .007f * bell((p.z - k) / .008f);
                return p;
            });
            for (float d : sides) f.soft({-.02f, d * .30f, .53f}, {.32f, .065f, .06f}, .025f, vinylBlue);
        }
        // Full-width stern bench.
        a.soft({-1.80f, 0, kSole + .15f}, {.52f, 1.62f, .30f}, .02f, liner);
        for (int i = -1; i <= 1; i++) {
            cushion(a, {-1.79f, i * .54f, kSole + .37f}, {.54f, .53f, .13f}, vinylWhite, vinylBlue, 3);
            Part b = a.local(at({-2.05f, i * .54f, kSole + .40f}) * Mat4::rotation_y(-.12f));
            b.block({0, 0, .13f}, {.12f, .53f, .28f}, .045f, i ? vinylWhite : vinylBlue, 5, .03f, [](Vec3 p) {
                if (p.x > 0) p.x += .014f * std::cos(p.y * 5.5f) - .007f * bell((p.z - .02f) / .009f);
                return p;
            });
        }
        // Bow lounges follow the liner into the stem.
        for (float s : sides) {
            Part f = a.mirror(s);
            auto lounge = [&](float z0, float z1, float inset, Mat mat, float crown) {
                const int nu = 48;
                auto edge = [&](float u, float v, float z) {
                    float x = lerpf(.86f, 2.20f, u);
                    float t = (x - kStern) / kLength,
                          out = std::max(.03f, std::min(beam(t) - .275f, inside(x, z)) - inset);
                    float in = std::max(0.f, lerpf(.30f, .02f, smoothstep(.45f, .9f, u)) + inset);
                    return Vec3{x, lerpf(out, std::min(in, out - .03f), v), 0};
                };
                f.patch(nu, 16, mat,
                        [&](float u, float v) {
                            float e = std::max(std::abs(2 * u - 1), std::abs(2 * v - 1));
                            Vec3 p = edge(u, v, z1);
                            p.z = z1 - crown * std::pow(e, 9.f) + .3f * crown * (1 - e * e);
                            for (float k : {.25f, .5f, .75f}) p.z -= .3f * crown * bell((u - k) / .012f);
                            return p;
                        },
                        {1.5f, .5f, 0});
                for (float v : {0.f, 1.f})
                    f.patch(nu, 4, mat,
                            [&](float u, float k) {
                                float x = edge(u, 0, z1).x, low = std::max(z0, floorZ(x)),
                                      z = lerpf(std::min(low, z1 - crown), z1 - crown, k);
                                Vec3 p = edge(u, v, z);
                                p.z = z;
                                return p;
                            },
                            {1.5f, .45f, z0});
                f.patch(12, 4, mat,
                        [&](float v, float k) {
                            float z = lerpf(z0, z1 - crown, k);
                            Vec3 p = edge(0, v, z);
                            p.z = z;
                            return p;
                        },
                        {2, .5f, z0});
                Path pipe;
                for (int i = 0; i <= 40; i++) {
                    Vec3 p = edge(.02f + .96f * i / 40.f, .985f, z1);
                    pipe.push_back(p + Z * (z1 - crown * .9f));
                }
                f.sweep(pipe, circle(.0055f, 7), vinylBlue);
            };
            lounge(kSole, kSole + .24f, .012f, liner, .004f);
            lounge(kSole + .245f, kSole + .37f, 0, vinylWhite, .028f);
            // Backrest pad against the console.
            Part b = f.local(at({.80f, .50f, kSole + .37f}) * Mat4::rotation_y(-.22f));
            b.block({.03f, 0, .15f}, {.11f, .40f, .32f}, .045f, vinylBlue, 5, .03f, [](Vec3 p) {
                if (p.x > 0) p.x += .012f * (1 - sq(p.y / .20f));
                return p;
            });
        }
    }

    void outboard() {
        Part a = group("Tilted outboard", motor);
        // Mounted on the transom tilt tube, local -Z down the leg, -X aft.
        float tilt = deg_to_rad(clampf(params.get_float("motor_tilt_deg", 38), 0, 65));
        Vec3 pivot{kStern - .13f, 0, 1.38f};
        for (float s : sides) {
            a.box({kStern - .055f, s * .115f, 1.27f}, {.05f, .05f, .42f}, leg, .01f);
            a.block({kStern - .10f, s * .115f, 1.32f}, {.14f, .035f, .20f}, .016f, leg, 3, .05f,
                    [](Vec3 p) { return p; });
            for (float z : {1.13f, 1.37f}) bolt(hex, a, {kStern, s * .115f, z}, X, .024f);
        }
        a.rod(pivot - Y * .15f, pivot + Y * .15f, .024f, stainless, 20);
        a.rod({kStern - .07f, 0, 1.10f}, pivot + Vec3{-.10f, 0, -.20f}, .022f, stainless, 16);
        Part m = a.local(at(pivot) * Mat4::rotation_y(tilt));
        m.block({-.075f, 0, -.09f}, {.10f, .17f, .34f}, .03f, leg, 4, .05f, [](Vec3 p) { return p; });
        // Cowling: chamfered shoulders, forward rake, aft air intake.
        m.block({-.25f, 0, .38f}, {.58f, .39f, .50f}, .12f, cowl, 8, .025f, [](Vec3 p) {
            float up = (p.z + .25f) / .5f, aft = saturate(-p.x / .29f);
            p.x += .07f * up - .04f * sq(up) * (p.x < 0 ? 1.f : .4f);
            p.y *= 1 - .20f * sq(up) - .24f * sq(saturate(p.x / .29f)) - .10f * sq(aft);
            p.y *= 1 - .20f * smoothstep(.35f, -.05f, up);
            if (p.z > 0) p.z -= .10f * sq(saturate(p.x / .29f)) + .035f * sq(aft);
            // Character line and recessed flank panel.
            float side = smoothstep(.10f, .15f, std::abs(p.y));
            p.y -= std::copysign(.010f * bell((up - .46f - .10f * aft) / .035f) * side, p.y);
            return p;
        });
        m.block({-.255f, 0, .135f}, {.55f, .355f, .035f}, .017f, vinyl, 4, .05f, [](Vec3 p) {
            p.y *= 1 - .22f * sq(saturate(p.x / .27f));
            return p;
        });
        for (float s : sides) {
            m.box({-.47f, s * .085f, .55f}, {.07f, .06f, .035f}, dark, .008f);
            Part t = m.local(at({-.26f, s * .1965f, .40f}) * Mat4::rotation_z(s > 0 ? kPi : 0) *
                             Mat4::rotation_x(kHalfPi - .16f));
            t.text(params.get_string("motor_power", "150"), .085f, stripe, .18f, .012f);
            m.sheet(
                24, 2, stripe,
                [&](float u, float v) {
                    float x = lerpf(-.44f, .0f, u);
                    return Vec3{x,
                                s * (.1885f - .035f * sq(saturate((x + .2f) / .25f)) -
                                     .008f * sq(saturate((-.3f - x) / .2f))),
                                .275f + .035f * u + .012f * v};
                },
                {-.2f, 0, .3f}, .003f, stripe);
        }
        // Mid section tapers into the leg.
        m.patch(
            36, 24, leg,
            [&](float u, float v) {
                float k = kTwoPi * u, z = lerpf(.12f, -.62f, v);
                float lx = lerpf(.235f, .135f, smoothstep(0, .35f, v)),
                      ly = lerpf(.155f, .052f, smoothstep(0, .45f, v));
                float c = std::cos(k), s = std::sin(k);
                return Vec3{-.215f + .02f * v + lx * std::copysign(std::pow(std::abs(c), .8f), c),
                            ly * std::copysign(std::pow(std::abs(s), .8f), s), z};
            },
            {-.2f, 0, -.25f}, true);
        // Anti-ventilation plate, splash plate.
        m.block({-.30f, 0, -.60f}, {.52f, .22f, .014f}, .006f, leg, 2, .04f, [](Vec3 p) {
            p.y *= 1 - .55f * sq(saturate(p.x / .26f)) + .06f * saturate(-p.x / .2f);
            return p;
        });
        m.block({-.24f, 0, -.47f}, {.34f, .15f, .010f}, .004f, leg, 2, .04f, [](Vec3 p) {
            p.y *= 1 - .6f * sq(saturate(p.x / .17f));
            return p;
        });
        // Strut foil, torpedo and skeg.
        auto foil = [&](float x0, float x1, float y, float z0, float z1, float sweepAft) {
            m.patch(
                36, 10, leg,
                [&](float u, float v) {
                    float k = kTwoPi * u, c = .5f - .5f * std::cos(k),
                          chord = lerpf(x1 - x0, (x1 - x0) * (sweepAft > 0 ? .45f : 1), v);
                    float lead = x1 - sweepAft * v;
                    float th = y * (1 - .55f * v * (sweepAft > 0)) * 2.6f *
                               (std::sqrt(c) * .55f - c * .55f * c * .98f);
                    return Vec3{lead - chord * c, std::sin(k) > 0 ? th : -th, lerpf(z0, z1, v)};
                },
                {(x0 + x1) / 2, 0, (z0 + z1) / 2}, true);
        };
        foil(-.40f, -.07f, .05f, -.59f, -.80f, 0);
        foil(-.40f, -.10f, .022f, -.84f, -1.04f, .19f);
        m.lathe({.03f, 0, -.80f}, -X,
                {{0, 0},
                 {.024f, .02f},
                 {.043f, .06f},
                 {.056f, .13f},
                 {.060f, .22f},
                 {.058f, .32f},
                 {.052f, .39f},
                 {.049f, .40f},
                 {.030f, .40f}},
                leg, 36, .003f);
        // Three-blade propeller with raked, cupped blades.
        const Vec3 hub{-.385f, 0, -.80f};
        m.lathe(hub, -X, {{.047f, 0}, {.050f, .02f}, {.047f, .13f}, {.040f, .135f}, {.038f, .05f}}, stainless,
                32, .002f);
        m.rod(hub, hub - X * .11f, .014f, stainless, 16);
        for (int b = 0; b < 3; b++) {
            Part p = m.local(at(hub - X * .065f) * Mat4::rotation_x(kTwoPi * b / 3 + .4f));
            p.sheet(
                18, 18, stainless,
                [](float u, float v) {
                    float r = lerpf(.042f, .178f, v), q = 2 * u - 1;
                    float chord = (.052f + .055f * std::sin(kPi * std::pow(v, .8f))) *
                                      std::sqrt(std::max(.0f, 1 - std::pow(v, 7.f))) +
                                  .001f;
                    float skew = .035f * v * v, pitch = std::atan2(.26f, kTwoPi * r * .62f);
                    float s = q * chord + skew;
                    float ang = s * std::cos(pitch) / r;
                    return Vec3{-.045f * v + s * std::sin(pitch) - .010f * sq(saturate(q)), r * std::sin(ang),
                                r * std::cos(ang)};
                },
                {1, 0, .1f}, .0035f, stainless);
        }
        CurveSet rig;
        rig.name = "Engine rigging";
        rig.type = CurveSet::CurveType::RoundBSpline;
        rig.material = vinyl;
        rig.part = motor;
        for (int i = 0; i < 3; i++) {
            float y = .10f + .028f * i;
            std::vector<Vec3> path{{kStern + .30f, y + .08f, 1.44f},
                                   {kStern + .20f, y + .07f, 1.50f},
                                   {kStern + .06f, y + .02f, 1.56f + .02f * i}};
            for (Vec3 p : {Vec3{.06f, y - .02f, .22f}, Vec3{-.02f, y - .05f, .20f}})
                path.push_back(m.frame.transform_point(p));
            rig.add_strand(path, std::vector<float>(path.size(), .010f - .002f * i));
        }
        asset.curves.push_back(std::move(rig));
    }

    void trailer() {
        Part a = group("Galvanized boat trailer", frame);
        const float z = .43f;
        Outline rail = rect(.055f, .105f, .008f), cross = rect(.055f, .08f, .008f);
        for (float s : sides) {
            a.sweep(bend({{-2.62f, s * .80f, z}, {1.05f, s * .80f, z}, {2.72f, s * .075f, z}}, .5f), rail,
                    zinc);
            // End caps, reflector tape and lamp brackets.
            a.box({-2.625f, s * .80f, z}, {.008f, .058f, .108f}, zinc, .002f);
        }
        a.sweep({{1.9f, 0, z}, {3.42f, 0, z}}, rect(.09f, .11f, .010f), zinc);
        a.box({2.62f, 0, z + .062f}, {.42f, .26f, .010f}, zinc, .002f);
        // Dropped cross-members follow the deadrise.
        for (float x : {-2.35f, -1.02f, .55f, 1.35f}) {
            float half = x > 1 ? .66f : .80f, drop = x > 1 ? .02f : .065f;
            a.sweep(bend({{x, -half, z + .04f},
                          {x, -half * .35f, z + .04f - drop},
                          {x, 0, z + .02f - drop},
                          {x, half * .35f, z + .04f - drop},
                          {x, half, z + .04f}},
                         .1f),
                    cross, zinc);
            // Keel roller.
            float k = keel((x - kStern) / kLength);
            a.as(bunk).lathe({x, -.05f, k - .034f}, Y,
                             {{.010f, 0},
                              {.034f, 0},
                              {.036f, .014f},
                              {.028f, .05f},
                              {.036f, .086f},
                              {.034f, .1f},
                              {.010f, .1f}},
                             vinyl, 24);
            for (float s : sides) a.box({x, s * .06f, k - .05f}, {.05f, .006f, .10f}, zinc, .002f);
        }
        for (float s : sides) {
            // Main bunk: carpeted timber pitched to the hull bottom.
            Part f = a.mirror(s);
            Path p;
            for (int i = 0; i <= 16; i++) {
                float x = lerpf(-2.55f, .85f, i / 16.f), t = (x - kStern) / kLength, y = .54f;
                float c = chine(t), q = y / c,
                      zz = lerpf(keel(t), chineZ(t), q) - .016f * std::sin(kPi * q) * (1 - t);
                p.push_back({x, y, zz - .036f});
            }
            Part b = f.as(bunk);
            const float slope = .36f;
            Outline board;
            for (Vec2 q : rect(.13f, .055f, .012f))
                board.push_back({q.x * std::cos(slope) + q.y * std::sin(slope),
                                 -q.x * std::sin(slope) + q.y * std::cos(slope)});
            b.sweep(p, board, carpet);
            for (int i : {1, 7, 14}) {
                Vec3 q = p[i];
                f.bar({q.x, q.y, z}, {q.x, q.y, q.z - .015f}, .05f, .008f, zinc, X);
                f.box({q.x, q.y, z - .02f}, {.06f, .05f, .05f}, zinc, .004f);
                bolt(hex, f, {q.x + .03f, q.y, z - .02f}, X, .017f);
            }
        }
        // Tandem torsion axles, hubs, fenders.
        for (float x : kAxles)
            a.sweep({{x, -.96f, kAxle + .02f}, {x, .96f, kAxle + .02f}}, rect(.07f, .07f, .010f), zinc);
        for (float s : sides) {
            Part f = a.mirror(s);
            for (float x : kAxles) {
                f.box({x, .86f, kAxle + .05f}, {.22f, .10f, .07f}, zinc, .006f);
                f.bar({x, .955f, kAxle + .02f}, {x, 1.0f, kAxle}, .06f, .09f, zinc);
                f.rod({x, .985f, kAxle}, {x, 1.02f, kAxle}, .115f, zinc, 32);
                f.block({x + .10f, .995f, kAxle + .03f}, {.06f, .05f, .12f}, .015f, vinyl, 3, .05f,
                        [](Vec3 p) { return p; });
            }
            const float top = .735f;
            Path run = bend({{.0f, 0, .40f}, {-.22f, 0, top}, {-1.82f, 0, top}, {-2.04f, 0, .40f}}, .20f);
            std::vector<float> arc{0};
            for (size_t i = 1; i < run.size(); i++) arc.push_back(arc.back() + length(run[i] - run[i - 1]));
            auto along = [&](float u) {
                float d = u * arc.back();
                size_t i = std::clamp<size_t>(std::upper_bound(arc.begin(), arc.end(), d) - arc.begin(), 1,
                                              arc.size() - 1);
                return lerp(run[i - 1], run[i], (d - arc[i - 1]) / (arc[i] - arc[i - 1]));
            };
            f.sheet(
                84, 10, zinc,
                [&](float u, float v) {
                    Vec3 p = along(u), c{clampf(p.x, -1.42f, -.62f), 0, .36f};
                    float roll = std::pow(v, 7.f);
                    return p + Y * lerpf(1.0f, 1.245f, std::pow(v, .8f)) + normalize(c - p) * (.05f * roll) +
                           normalize(p - c) * (.012f * bell((v - .55f) / .08f));
                },
                {-1.02f, 1.1f, .2f}, .003f, zinc);
            for (float x : {-.10f, -1.02f, -1.94f})
                f.box({x, .92f, x < -.5f && x > -1.5f ? .70f : .47f}, {.05f, .22f, .035f}, zinc, .003f);
            f.box({.03f, 1.12f, .43f}, {.14f, .22f, .012f}, zinc, .003f);
            Part l = f.as(lamp);
            l.soft({-.13f, 1.252f, .60f}, {.055f, .018f, .03f}, .007f, amber);
            l.soft({-1.91f, 1.252f, .60f}, {.055f, .018f, .03f}, .007f, ruby);
            l.block({-2.70f, .80f, z + .02f}, {.10f, .20f, .10f}, .016f, vinyl, 3, .05f,
                    [](Vec3 p) { return p; });
            l.block({-2.745f, .80f, z + .02f}, {.03f, .18f, .082f}, .012f, ruby, 3, .04f,
                    [](Vec3 p) { return p; });
            // Tall guide posts, PVC sleeves and submersible top lamps.
            f.sweep(bend({{-2.28f, .82f, z - .02f}, {-2.28f, 1.30f, z - .02f}, {-2.28f, 1.30f, 1.72f}}, .07f),
                    circle(.021f, 14), zinc);
            f.rod({-2.28f, 1.30f, .72f}, {-2.28f, 1.30f, 1.74f}, .030f, pvc, 24);
            l.soft({-2.28f, 1.30f, 1.775f}, {.07f, .055f, .075f}, .02f, ruby);
            f.box({-2.28f, .80f, z - .02f}, {.09f, .075f, .13f}, zinc, .004f);
            for (int i = 0; i < 7; i++)
                l.box({-2.3f + i * .2f + (i > 1) * 1.98f, .8285f, z}, {.17f, .002f, .036f}, i % 2 ? pvc : ruby,
                      .0005f);
        }
        Part plate = a.as(lamp).local(at({-2.66f, .44f, z + .04f}) * Mat4::rotation_z(-kHalfPi) *
                                      Mat4::rotation_x(kHalfPi));
        plate.box({}, {.30f, .15f, .004f}, pvc, .001f);
        Rng rng(seed.child("plate"));
        std::string tag;
        for (int i = 0; i < 6; i++) tag += char((i < 2 ? 'A' : '0') + rng.range_int(0, i < 2 ? 25 : 9));
        plate.local(at({0, -.004f, .0025f})).text(tag, .046f, accent, .16f);

        // Winch stand reaches the bow eye; strap, ratchet drum, bow stop.
        Part w = a.as(winch);
        Vec3 eye = section(.9f, 0) + Vec3{.065f, 0, .012f};
        const float sx = eye.x + .42f, sz = eye.z - .02f;
        w.sweep({{sx + .10f, 0, z + .04f}, {sx - .02f, 0, sz + .05f}}, rect(.075f, .075f, .009f), zinc, X);
        w.bar({sx + .42f, 0, z + .05f}, {sx + .05f, 0, lerpf(z, sz, .55f)}, .05f, .05f, zinc);
        w.box({sx + .10f, 0, z + .065f}, {.24f, .15f, .012f}, zinc, .002f);
        for (float s : sides) {
            w.box({sx - .04f, s * .062f, sz + .10f}, {.17f, .006f, .15f}, bright, .003f);
            w.bar({sx - .04f, s * .045f, sz - .03f}, {eye.x + .10f, s * .045f, sz - .10f}, .008f, .05f, zinc);
        }
        w.rod({sx - .04f, -.06f, sz + .10f}, {sx - .04f, .06f, sz + .10f}, .048f, strap, 28);
        w.rod({sx - .04f, .062f, sz + .10f}, {sx - .04f, .078f, sz + .10f}, .068f, bright, 40);
        w.pipe({{sx, .075f, sz + .13f},
                {sx, .115f, sz + .13f},
                {sx + .13f, .12f, sz + .02f},
                {sx + .13f, .22f, sz + .02f}},
               .012f, .008f, bright, 10);
        w.rod({sx + .13f, .14f, sz + .02f}, {sx + .13f, .235f, sz + .02f}, .015f, vinyl, 16);
        Vec3 from{sx - .055f, 0, sz + .147f};
        w.sheet(
            16, 1, strap,
            [&](float u, float v) {
                return lerp(from, eye + X * .05f, u) + Y * ((v - .5f) * .05f) - Z * (.012f * std::sin(kPi * u));
            },
            {sx, 0, 0}, .003f, strap);
        w.pipe({eye + X * .06f, eye + Vec3{.02f, 0, -.012f}, eye + Vec3{-.012f, 0, .006f},
                eye + Vec3{.005f, 0, .024f}},
               .012f, .0065f, bright, 9);
        // V-block snubs the stem below the eye.
        Vec3 stop = section(.885f, 0) + Vec3{.055f, 0, -.055f};
        w.lathe(
            stop - Y * .06f, Y,
            {{.012f, 0}, {.042f, 0}, {.046f, .02f}, {.026f, .06f}, {.046f, .10f}, {.042f, .12f}, {.012f, .12f}},
            vinyl, 26);
        for (float s : sides)
            w.bar({sx, s * .07f, stop.z - .03f}, {stop.x, s * .07f, stop.z}, .008f, .05f, zinc);

        coupler(a, {3.66f, 0, z + .01f}, zinc, bright);
        // Swivel jack on a dolly wheel.
        Part j = a.local(at({3.05f, .115f, 0}));
        j.box({0, -.045f, z}, {.13f, .02f, .15f}, bright, .003f);
        j.rod({0, 0, .16f}, {0, 0, .48f}, .022f, bright, 20);
        j.rod({0, 0, .30f}, {0, 0, .86f}, .029f, zinc, 24);
        j.lathe({0, 0, .855f}, Z, {{.036f, 0}, {.036f, .03f}, {.012f, .045f}, {0, .045f}}, zinc, 24);
        j.pipe({{0, 0, .87f}, {.0f, .06f, .87f}, {.13f, .065f, .82f}, {.13f, .13f, .82f}}, .012f, .007f, bright,
               10);
        j.rod({.13f, .09f, .82f}, {.13f, .17f, .82f}, .014f, vinyl, 16);
        for (float s : sides) j.box({0, s * .038f, .13f}, {.045f, .005f, .16f}, bright, .002f);
        j.lathe({0, -.026f, .087f}, Y,
                {{.012f, 0},
                 {.07f, 0},
                 {.086f, .008f},
                 {.088f, .02f},
                 {.088f, .032f},
                 {.086f, .044f},
                 {.07f, .052f},
                 {.012f, .052f}},
                vinyl, 36);
        j.rod({0, -.046f, .087f}, {0, .046f, .087f}, .01f, bright);
        for (float s : sides)
            chain(a,
                  {{3.40f, s * .06f, z - .05f},
                   {3.50f, s * .09f, z - .20f},
                   {3.54f, s * .10f, z - .32f},
                   {3.47f, s * .13f, z - .405f},
                   {3.34f, s * .15f, z - .412f},
                   {3.22f, s * .10f, z - .412f}},
                  .03f, .0043f, chainSteel);
        CurveSet wire;
        wire.name = "Trailer loom";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = vinyl;
        wire.part = frame;
        std::vector<Vec3> loom{{2.4f, -.05f, z + .06f}, {3.1f, -.05f, z + .062f}, {3.48f, -.055f, z + .07f},
                               {3.60f, -.10f, z},       {3.58f, -.13f, z - .16f}, {3.48f, -.11f, z - .22f},
                               {3.40f, -.09f, z - .12f}};
        wire.add_strand(loom, std::vector<float>(loom.size(), .006f));
        asset.curves.push_back(std::move(wire));
    }

    void lot() {
        CutoutVolume pad;
        pad.half_extents = {7, 7, .1f};
        pad.target_z = -.003f;
        asset.cutouts.push_back(pad);
        auto &h = asset.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::AsphaltWeathered);
        h.slope_deg = h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = 1.15f;
        h.preferred_camera_dist = 9;
        const auto &tar = asset.custom_materials.get(h.ground_material);
        Vec3 rgb = tar.reflectance.to_linear_srgb();
        Vec4 base{rgb.x, rgb.y, rgb.z, tar.reflectance.nir_850nm()};
        Vec3 shift = Rng(seed.child("lot")).unit_sphere() * 13;
        const Vec2 lo{-3.55f, -1.95f}, hi{3.95f, 1.95f};
        apron(
            "Asphalt bay", ground, lo, hi, .03f, h.ground_material,
            [&](Vec3 p) {
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}),
                      in = smoothstep(0, .5f, edge);
                float n = fbm(p * 2.1f + shift, 4);
                // Bilge water has dried in a tongue below the drain plug.
                float drain = smoothstep(.35f, .7f,
                                         bell((p.y - .1f * n) / (.16f + .10f * saturate(-2.2f - p.x))) *
                                                 smoothstep(-1.9f, -2.5f, p.x) +
                                             .4f * n);
                float grease =
                    smoothstep(.45f, .75f, bell(length(Vec2{p.x - 3.05f, p.y - .1f}) / .22f) + .4f * n);
                float k = 1 + in * (.10f * n - .30f * drain - .35f * grease);
                Vec3 c = base.xyz() * k;
                // Faded bay stripes carry aggregate wear and tire scuffs.
                for (float s : sides) {
                    float d = std::abs(p.y - s * 1.74f) - .05f;
                    float chip =
                        smoothstep(-.32f, .12f, gradient_noise(p * 31 + shift) + .8f * n + .30f - .25f * wear);
                    float line = (1 - smoothstep(-.012f, .012f, d)) * chip * smoothstep(0, .02f, edge);
                    c = lerp(c, {.36f, .355f, .33f}, .82f * line);
                    k = lerpf(k, .37f / base.w, .82f * line);
                }
                return Vec4{c.x, c.y, c.z, base.w * k};
            },
            [&](Vec3) { return .0f; },
            [&](Vec3 p) { return .5f * bell(p.y / .12f) * smoothstep(-2.3f, -2.7f, p.x); });
        stones(ground, lo, hi, 900, .002f, .008f, mat_id(B::GravelRoad), [](Vec3) { return .4f; }, 0);
    }

    void build() {
        shell();
        topsides();
        windshield();
        upholstery();
        outboard();
        trailer();
        InstanceGroup wheels;
        wheels.prototype_index = roadWheel({.330f, .178f, .20f, kAxle, .9f, .008f}, rubber, treadMat, zinc,
                                           bright, bright, tyre, wheel);
        for (float x : kAxles)
            for (float s : sides) wheels.add(at({x, s * kTrack, kAxle}) * Mat4::rotation_z(s < 0 ? kPi : 0));
        asset.instances.push_back(std::move(wheels));
        lot();
        for (auto &g : fasteners) asset.instances.push_back(std::move(g));
        settle(.22f, ground);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 1780;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "boat_on_road_trailer";
    asset.category = "vehicle.trailer";
    asset.meshes.reserve(32);
    Scene{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "boat_on_road_trailer", "vehicle.trailer",
    "Deep-V fiberglass bowrider with curved windshield and tilted outboard on a galvanized tandem trailer",
    generate)
