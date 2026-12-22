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
    // Local +X points toward the coupler; the mast stands ahead of the enclosure.
    static constexpr float kAxleX = -.28f, kAxle = .325f, kTrack = .72f, kMast = 1.02f;
    static constexpr float kBack = -1.20f, kNose = .80f, kHalf = .56f, kSill = .50f, kEave = 1.50f;
    PartId bodywork = asset.register_part("Generator enclosure", "vehicle.body");
    PartId frame = asset.register_part("Trailer frame and outriggers", "vehicle.frame");
    PartId mast = asset.register_part("Telescoping mast", "structure.mast");
    PartId flood = asset.register_part("LED floodlights", "structure.luminaire");
    PartId cable = asset.register_part("Coiled supply cable", "structure.cable");
    PartId panel = asset.register_part("Control panel and fittings", "vehicle.trim");
    PartId lamp = asset.register_part("Tail lamps and reflectors", "vehicle.lamp");
    PartId tyre = asset.register_part("Trailer tires", "vehicle.tire");
    PartId wheel = asset.register_part("Steel wheels", "vehicle.wheel");
    PartId ground = asset.register_part("Graded jobsite fill", "ground.gravel");
    PartId grass = asset.register_part("Site weeds", "vegetation.grass");

    Vec3 coat() const {
        auto name = params.get_string("paint", "yellow");
        if (name == "white") return {.60f, .60f, .57f};
        if (name == "orange") return {.50f, .10f, .006f};
        return {.60f, .315f, .010f};
    }
    Mat dark = finish({.name = "cavity", .rgb = {.006f, .006f, .006f}, .nir = .01f, .rough = .95f, .grain = 0});
    Mat paint = finish({.name = "enclosure_powder_coat",
                        .rgb = coat(),
                        .nir = .6f,
                        .rough = .36f,
                        .metal = .03f,
                        .coat = .4f,
                        .grain = 260,
                        .relief = .03f,
                        .dirt = {.21f, .16f, .105f},
                        .soil = .4f,
                        .density = 7800});
    Mat black = finish({.name = "chassis_enamel",
                        .rgb = {.018f, .018f, .019f},
                        .nir = .045f,
                        .rough = .44f,
                        .metal = .08f,
                        .coat = .25f,
                        .grain = 200,
                        .relief = .04f,
                        .dirt = {.16f, .125f, .085f},
                        .soil = .5f,
                        .density = 7800});
    Mat zinc = galvanized("hot_dip_zinc", .95f, .36f);
    Mat bright = galvanized("zinc_plate", 1.15f, .27f);
    Mat chainSteel = galvanized("chain_zinc", .62f, .42f);
    Mat alloy = finish({.name = "die_cast_housing",
                        .rgb = {.11f, .112f, .115f},
                        .nir = .17f,
                        .rough = .45f,
                        .metal = .3f,
                        .coat = .1f,
                        .grain = 240,
                        .relief = .04f});
    Mat vinyl = finish({.name = "black_vinyl",
                        .rgb = {.016f, .016f, .017f},
                        .nir = .06f,
                        .rough = .5f,
                        .grain = 300,
                        .relief = .05f});
    Mat rubber = finish({.name = "tire_compound",
                         .rgb = {.017f, .0168f, .0165f},
                         .nir = .035f,
                         .rough = .85f,
                         .grain = 244,
                         .relief = .1f,
                         .dirt = {.075f, .06f, .044f},
                         .combustible = .6f});
    Mat treadMat = finish({.name = "worn_tread",
                           .rgb = {.029f, .0285f, .028f},
                           .nir = .05f,
                           .rough = .88f,
                           .grain = 200,
                           .relief = .1f,
                           .dirt = {.115f, .09f, .065f},
                           .combustible = .6f});
    Mat disc = finish({.name = "white_wheel_enamel",
                       .rgb = {.54f, .54f, .52f},
                       .nir = .57f,
                       .rough = .38f,
                       .coat = .35f,
                       .grain = 200,
                       .dirt = {.20f, .155f, .105f},
                       .soil = .6f});
    Mat ruby = finish(
        {.name = "ruby_lens", .rgb = {.34f, .008f, .008f}, .nir = .4f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat amber = finish(
        {.name = "amber_lens", .rgb = {.6f, .15f, .006f}, .nir = .5f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat chip = finish({.name = "phosphor_emitter",
                       .rgb = {.62f, .53f, .14f},
                       .nir = .6f,
                       .rough = .35f,
                       .coat = .6f,
                       .grain = 0});
    Mat silver = finish({.name = "reflector_cup",
                         .rgb = {.66f, .67f, .68f},
                         .nir = .7f,
                         .rough = .16f,
                         .metal = .85f,
                         .grain = 0});
    Mat white = finish({.name = "white_vinyl_film",
                        .rgb = {.62f, .62f, .60f},
                        .nir = .64f,
                        .rough = .38f,
                        .coat = .25f,
                        .grain = 0});
    Mat red = finish({.name = "red_enamel",
                      .rgb = {.40f, .012f, .010f},
                      .nir = .46f,
                      .rough = .35f,
                      .coat = .4f,
                      .grain = 0});
    Mat lens = glazing("lamp_window", {.90f, .92f, .92f}, .9f);
    int hex = fastener(bright, frame);

    // Pressed blade louvre bank set in a recessed opening.
    void louvres(const Part &a, Vec3 c, float width, float height, int count) {
        a.box(c - Y * .012f, {width + .01f, .012f, height + .01f}, dark, .001f);
        for (int i = 0; i < count; i++) {
            float z = height * ((i + .5f) / count - .5f);
            a.sheet(
                8, 6, paint,
                [&](float u, float v) {
                    float side = std::pow(std::abs(2 * u - 1), 10.f);
                    return c + Vec3{(u - .5f) * width, .020f * std::sin(kHalfPi * v) * (1 - side) - .003f,
                                    z + height / count * (.44f - .84f * v)};
                },
                c + Vec3{0, -.2f, z + .05f}, .0018f, dark);
        }
    }
    // Door skin with a folded reveal, hinges and flush latches.
    void door(const Part &a, float x0, float x1, float z0, float z1) {
        const float y = kHalf + .003f, w = x1 - x0, h = z1 - z0;
        Vec3 c{(x0 + x1) / 2, y, (z0 + z1) / 2};
        a.box(c - Y * .009f, {w + .012f, .02f, h + .012f}, dark, .001f);
        a.block(c, {w, .022f, h}, .006f, paint, 2, .09f, [&](Vec3 p) {
            if (p.y > 0)
                p.y += .004f *
                       smoothstep(.0f, .02f,
                                  std::min(.5f * w - .04f - std::abs(p.x), .5f * h - .04f - std::abs(p.z)));
            return p;
        });
        for (float z : {z0 + .1f, z1 - .1f}) {
            a.rod({x0 - .008f, y + .012f, z - .045f}, {x0 - .008f, y + .012f, z + .045f}, .009f, black);
            a.box({x0 + .025f, y + .0125f, z}, {.06f, .005f, .07f}, black, .001f);
            for (float d : sides) bolt(hex, a, {x0 + .035f, y + .014f, z + d * .02f}, Y, .009f);
        }
        a.soft({x1 - .06f, y + .013f, c.z}, {.06f, .012f, .11f}, .005f, black);
        a.soft({x1 - .06f, y + .021f, c.z}, {.03f, .012f, .085f}, .005f, bright);
        a.rod({x1 - .06f, y + .018f, c.z - .035f}, {x1 - .06f, y + .029f, c.z - .035f}, .008f, bright);
    }

    void enclosure() {
        Part a = group("Acoustic enclosure", bodywork);
        const float mid = (kBack + kNose) / 2, len = kNose - kBack;
        a.block({mid, 0, (kSill + kEave) / 2}, {len, 2 * kHalf, kEave - kSill}, .022f, paint, 3, .1f,
                [](Vec3 p) { return p; });
        // Crowned lid overhangs the walls and sheds water both ways.
        a.block({mid, 0, kEave + .035f}, {len + .05f, 2 * kHalf + .05f, .07f}, .03f, paint, 4, .06f,
                [&](Vec3 p) {
                    if (p.z > 0)
                        p.z += .055f * (1 - sq(p.y / (kHalf + .025f))) *
                               (1 - std::pow(std::abs(p.x) / (len * .5f + .025f), 6.f));
                    return p;
                });
        a.box({mid, 0, kEave - .001f}, {len + .012f, 2 * kHalf + .012f, .008f}, dark, .001f);
        for (float s : sides) {
            Part f = s > 0 ? a : a.local(at({2 * mid, 0, 0}) * Mat4::rotation_z(kPi));
            door(f, kBack + .06f, -.27f, kSill + .05f, kEave - .05f);
            door(f, -.24f, .43f, kSill + .05f, kEave - .05f);
            louvres(f, {-.73f, kHalf + .020f, 1.17f}, .54f, .42f, 11);
            louvres(f, {.06f, kHalf + .020f, .78f}, .38f, .26f, 7);
            // Fixed front bay carries the outlets and controls.
            f.box({.615f, kHalf + .005f, 1.0f}, {.30f, .012f, .84f}, paint, .004f);
        }
        // Control door with meter, breakers, key and emergency stop.
        Part p = a.as(panel);
        p.box({.615f, kHalf + .012f, 1.18f}, {.24f, .012f, .34f}, black, .004f);
        p.box({.575f, kHalf + .019f, 1.28f}, {.10f, .004f, .06f}, dark, .001f);
        p.box({.575f, kHalf + .0215f, 1.28f}, {.085f, .002f, .044f}, lens, .0005f);
        for (int i = 0; i < 4; i++) {
            p.box({.53f + i * .045f, kHalf + .021f, 1.17f}, {.026f, .010f, .055f}, vinyl, .002f);
            p.box({.53f + i * .045f, kHalf + .029f, 1.18f}, {.012f, .012f, .016f}, white, .002f);
        }
        p.rod({.69f, kHalf + .014f, 1.28f}, {.69f, kHalf + .024f, 1.28f}, .022f, amber, 24);
        p.lathe({.69f, kHalf + .022f, 1.28f}, Y,
                {{.011f, 0}, {.011f, .012f}, {.019f, .016f}, {.019f, .026f}, {.012f, .031f}, {0, .032f}}, red,
                24);
        for (int i = 0; i < 2; i++) {
            Vec3 c{.555f + .12f * i, kHalf + .012f, .82f};
            p.box(c, {.10f, .02f, .12f}, black, .004f);
            p.local(at(c + Vec3{0, .022f, .015f}) * Mat4::rotation_x(.35f))
                .soft({}, {.075f, .012f, .085f}, .005f, vinyl);
        }
        p.lathe({.56f, kHalf + .01f, .66f}, Y,
                {{.022f, 0}, {.022f, .012f}, {.014f, .014f}, {.013f, .026f}, {0, .027f}}, bright, 20);
        // Radiator grille at the rear, rolled wire guard over the core.
        Part r = a.local(at({kBack, 0, 0}) * Mat4::rotation_z(kPi * .5f));
        r.box({0, .006f, 1.04f}, {.84f, .012f, .70f}, dark, .003f);
        r.sweep(bend({{-.43f, .012f, .68f},
                      {.43f, .012f, .68f},
                      {.43f, .012f, 1.40f},
                      {-.43f, .012f, 1.40f},
                      {-.43f, .012f, .68f}},
                     .03f),
                rect(.03f, .024f, .006f), paint, Y);
        for (int i = 0; i < 26; i++)
            r.rod({-.41f, .014f, .70f + i * .0268f}, {.41f, .014f, .70f + i * .0268f}, .003f, black, 6);
        for (int i = 0; i < 5; i++)
            r.rod({-.32f + i * .16f, .017f, .69f}, {-.32f + i * .16f, .017f, 1.39f}, .004f, black, 6);
        // Roof: lifting bail, exhaust stub with rain flap and filler cap.
        a.as(frame).pipe({{mid - .02f, -.12f, kEave + .08f},
                          {mid - .02f, -.10f, kEave + .22f},
                          {mid - .02f, .10f, kEave + .22f},
                          {mid - .02f, .12f, kEave + .08f}},
                         .06f, .014f, bright, 14);
        a.as(frame).box({mid - .02f, 0, kEave + .122f}, {.12f, .34f, .012f}, black, .003f);
        Mat burnt = finish({.name = "exhaust_steel",
                            .rgb = {.12f, .085f, .06f},
                            .nir = .17f,
                            .rough = .6f,
                            .metal = .5f,
                            .grain = 130,
                            .relief = .06f,
                            .dirt = {.1f, .05f, .03f}});
        Vec3 stack{-.92f, .30f, kEave + .08f};
        p.lathe(stack, Z,
                {{.062f, 0}, {.06f, .012f}, {.036f, .014f}, {.036f, .19f}, {.032f, .19f}, {.032f, .06f}}, burnt,
                28);
        p.local(at(stack + Vec3{-.036f, 0, .195f}) * Mat4::rotation_y(-.62f))
            .lathe({.04f, 0, 0}, Z, {{0, 0}, {.043f, 0}, {.043f, .004f}, {0, .004f}}, burnt, 28);
        p.lathe({.42f, -.30f, kEave + .075f}, Z,
                {{.055f, 0}, {.055f, .016f}, {.045f, .018f}, {.045f, .045f}, {.04f, .05f}, {0, .051f}}, vinyl,
                32);
        // Legend and safety film.
        Part text = a.as(panel);
        for (float s : sides) {
            Part f = s > 0 ? text : text.local(at({2 * mid, 0, 0}) * Mat4::rotation_z(kPi));
            f.local(at({.09f, kHalf + .0205f, 1.20f}) * Mat4::rotation_z(kPi) * Mat4::rotation_x(kHalfPi))
                .text(params.get_string("fleet_number", "LT 14"), .12f, black, .2f);
            for (int i = 0; i < 12; i++)
                f.box({kBack + .13f + i * .145f, kHalf + .004f, kSill + .022f}, {.137f, .010f, .028f},
                      i % 2 ? white : ruby, .0006f);
        }
    }

    void running() {
        Part a = group("Frame, fenders and outriggers", frame);
        const float z = kSill - .055f;
        Outline rail = rect(.06f, .10f, .008f);
        for (float s : sides) {
            a.sweep({{kBack - .03f, s * .47f, z}, {1.10f, s * .47f, z}}, rail, black);
            a.sweep({{1.0f, s * .455f, z}, {2.02f, s * .06f, z}}, rail, black);
        }
        for (float x : {kBack - .03f, -.55f, .1f, .74f, 1.10f})
            a.sweep({{x, -.50f, z}, {x, .50f, z}}, rail, black);
        a.box({(kBack + kNose) / 2, 0, kSill - .008f}, {kNose - kBack, 2 * kHalf, .014f}, black, .003f);
        // Fuel tank slung between the rails.
        a.soft({.22f, 0, .345f}, {.62f, .74f, .2f}, .04f, vinyl);
        a.sweep({{kAxleX, -kTrack + .09f, kAxle}, {kAxleX, kTrack - .09f, kAxle}}, rect(.07f, .07f, .012f),
                black);
        for (float s : sides) {
            a.box({kAxleX, s * .47f, kAxle + .07f}, {.2f, .07f, .09f}, black, .008f);
            Part f = a.mirror(s);
            const float r = .405f;
            auto arch = [&](float u, float y, float grow) {
                float t = lerpf(-1.36f, 1.36f, u);
                Vec3 p{std::sin(t), 0, std::cos(t)};
                float k = std::pow(std::pow(std::abs(p.x), 3.2f) + std::pow(std::abs(p.z), 3.2f), -1 / 3.2f);
                return Vec3{kAxleX + (r + grow) * p.x * k, y, kAxle + (r + grow) * p.z * k};
            };
            f.sheet(
                56, 6, black,
                [&](float u, float v) {
                    return arch(u, lerpf(kHalf + .015f, .845f, v), -.012f * std::pow(v, 8.f));
                },
                {kAxleX, .7f, kAxle}, .004f, black);
            f.sheet(
                56, 2, black, [&](float u, float v) { return arch(u, .846f, -.012f - .035f * v); },
                {kAxleX, 0, kAxle}, .004f, black);
            for (float x : {kAxleX - .28f, kAxleX + .28f})
                f.box({x, .56f, kAxle + r - .02f}, {.05f, .16f, .008f}, black, .002f);
            Part l = f.as(lamp);
            l.soft({kAxleX + .33f, .855f, .66f}, {.05f, .016f, .03f}, .006f, amber);
            Vec3 t{kBack - .066f, .43f, z};
            l.block(t, {.022f, .15f, .062f}, .0105f, vinyl, 3, .03f, [](Vec3 p) { return p; });
            l.block(t - X * .008f, {.022f, .13f, .046f}, .0105f, ruby, 3, .03f, [](Vec3 p) { return p; });
        }
        // Slide-out stabilizers, pinned, each with a crank jack and pad.
        float reach = clampf(params.get_float("outrigger_reach", 1.04f), .7f, 1.4f);
        for (float x : {kBack + .10f, 1.10f})
            for (float s : sides) {
                float y = s * reach, h = z - .115f;
                a.sweep({{x + .065f, s * .16f, h}, {x + .065f, s * .56f, h}}, rect(.075f, .075f, .008f), black);
                a.sweep({{x + .065f, s * .30f, h}, {x + .065f, y, h}}, rect(.058f, .058f, .006f), bright);
                a.rod({x + .065f, s * .51f, h - .055f}, {x + .065f, s * .51f, h + .062f}, .007f, bright);
                a.ring({x + .065f, s * .51f, h + .078f}, X, .017f, .004f, bright, 20, 8);
                a.box({x + .065f, y, h}, {.09f, .075f, .1f}, black, .006f);
                jack(a, {x + .065f, y + s * .065f, 0}, .60f, .029f, black, bright, vinyl);
            }
        // Coupler, tongue jack, chains, folded document tube.
        a.box({1.98f, 0, z}, {.2f, .16f, .10f}, black, .006f);
        coupler(a, {2.26f, 0, z + .005f}, black, bright);
        jack(a, {1.72f, 0, 0}, .74f, .029f, black, bright, vinyl);
        a.box({1.72f, 0, z + .01f}, {.10f, .24f, .012f}, black, .003f);
        for (float s : sides)
            chain(a,
                  {{2.0f, s * .08f, z - .04f},
                   {2.1f, s * .11f, z - .2f},
                   {2.09f, s * .14f, z - .35f},
                   {1.98f, s * .18f, z - .41f},
                   {1.86f, s * .2f, z - .418f},
                   {1.78f, s * .27f, z - .418f}},
                  .03f, .0042f, chainSteel);
        a.rod({1.25f, .33f, z + .075f}, {1.55f, .22f, z + .075f}, .035f, vinyl, 20);
    }

    static constexpr int kStages = 5;
    void tower() {
        Part a = group("Galvanized mast stages", mast);
        // Overall height sets how far each square section draws out.
        float top = clampf(params.get_float("mast_height", 6.18f), 3.0f, 8.5f);
        const float base = kSill - .1f, tube = 1.62f;
        const std::array<float, kStages> width{.150f, .126f, .102f, .080f, .060f};
        float draw = (top - base - tube) / (kStages - 1);
        a.as(frame).box({kMast, 0, kSill - .04f}, {.30f, .92f, .02f}, black, .004f);
        for (float s : sides) {
            a.as(frame).bar({kMast - .03f, s * .40f, kSill - .03f}, {kMast - .02f, s * .085f, 1.22f}, .045f,
                            .045f, black, X, .006f);
            a.as(frame).box({kMast, s * .085f, 1.26f}, {.18f, .014f, .16f}, black, .004f);
        }
        a.as(frame).box({kNose + .075f, 0, 1.30f}, {.15f, .10f, .05f}, black, .005f);
        for (int i = 0; i < kStages; i++) {
            float z0 = base + draw * i, z1 = z0 + tube, w = width[i];
            Path p;
            for (int k = 0; k <= 8; k++) p.push_back({kMast, 0, lerpf(z0, z1, k / 8.f)});
            a.sweep(p, rect(w, w, .009f), zinc, X);
            if (i + 1 == kStages) break;
            // Welded collar, wear pads, locking pin and rope sheave per stage.
            for (float dz : {.012f, .085f}) {
                for (float s : sides) {
                    a.box({kMast + s * (w * .5f + .005f), 0, z1 - dz}, {.012f, w + .022f, .022f}, zinc, .002f);
                    a.box({kMast, s * (w * .5f + .005f), z1 - dz}, {w + .022f, .012f, .022f}, zinc, .002f);
                }
            }
            for (float s : sides)
                a.box({kMast, s * (width[i + 1] * .5f + .004f), z1 + .004f}, {.05f, .008f, .022f}, vinyl,
                      .001f);
            for (float s : sides) bolt(hex, a, {kMast + s * .03f, w * .5f + .010f, z1 - .05f}, Y, .014f);
            a.box({kMast + w * .5f + .035f, 0, z1 - .04f}, {.06f, .008f, .09f}, zinc, .002f);
            a.box({kMast + w * .5f + .035f, .034f, z1 - .04f}, {.06f, .008f, .09f}, zinc, .002f);
            a.lathe({kMast + w * .5f + .045f, .008f, z1 - .02f}, Y,
                    {{.008f, 0},
                     {.034f, 0},
                     {.034f, .003f},
                     {.024f, .006f},
                     {.024f, .012f},
                     {.034f, .015f},
                     {.034f, .018f},
                     {.008f, .018f}},
                    bright, 26);
        }
        for (int i = 0; i < 2; i++)
            a.rod({kMast - .02f, -.115f, 1.0f + .5f * i}, {kMast - .02f, .125f, 1.0f + .5f * i}, .009f, bright);
        // Hand winch: drum, cheeks, gear cover, crank.
        Part w = a.as(panel).local(at({kMast + .15f, 0, 1.02f}));
        w.box({-.065f, 0, 0}, {.012f, .16f, .2f}, black, .003f);
        for (float s : sides) w.box({0, s * .055f, 0}, {.13f, .006f, .15f}, bright, .003f);
        w.rod({0, -.052f, 0}, {0, .052f, 0}, .032f, bright, 24);
        for (int i = 0; i < 13; i++) w.ring({0, -.045f + i * .0075f, 0}, Y, .036f, .0032f, chainSteel, 26, 6);
        w.rod({0, .058f, 0}, {0, .07f, 0}, .058f, bright, 36);
        w.rod({.0f, .058f, -.05f}, {.0f, .11f, -.05f}, .009f, bright);
        w.bar({0, .11f, -.05f}, {.13f, .115f, -.16f}, .022f, .007f, bright, Y);
        w.rod({.13f, .115f, -.16f}, {.13f, .20f, -.16f}, .014f, vinyl, 16);

        CurveSet rope;
        rope.name = "Hoist rope";
        rope.type = CurveSet::CurveType::RoundBSpline;
        rope.material = chainSteel;
        rope.part = mast;
        for (int i = 0; i + 1 < kStages; i++) {
            float z0 = i ? base + draw * i + .05f : 1.03f, z1 = base + draw * i + tube - .02f,
                  x = kMast + width[i] * .5f + .071f;
            rope.add_strand({{i ? x - .012f : kMast + .186f, .017f, z0},
                             {x, .017f, lerpf(z0, z1, .3f)},
                             {x, .017f, lerpf(z0, z1, .7f)},
                             {x, .017f, z1}},
                            {.0032f, .0032f, .0032f, .0032f});
        }
        asset.curves.push_back(std::move(rope));

        // Retractile cord. Its helix opens toward the top, where it carries
        // its own weight, and closes up on the coils stacked at the base.
        CurveSet cord;
        cord.name = "Coiled power cable";
        cord.type = CurveSet::CurveType::RoundBSpline;
        cord.material = vinyl;
        cord.part = cable;
        const int turns = 74, per = 14;
        std::vector<Vec3> path{
            {kNose - .02f, -.20f, 1.12f}, {kNose + .06f, -.21f, 1.10f}, {kMast - .12f, -.19f, 1.14f}};
        Vec3 shift = Rng(seed.child("cord")).unit_sphere() * 9;
        for (int i = 0; i <= turns * per; i++) {
            float t = float(i) / (turns * per), k = kTwoPi * i / per;
            float z = lerpf(1.24f, top - .16f, lerpf(t, sq(t), .55f));
            float r = lerpf(.135f, .092f, smoothstep(.0f, .8f, t)),
                  sag = .012f * gradient_noise(Vec3{z * 2, 0, 0} + shift);
            path.push_back(
                {kMast + r * std::cos(k) + sag, r * std::sin(k) + .6f * sag, z + .006f * std::cos(k)});
        }
        path.push_back({kMast + .05f, -.05f, top - .06f});
        path.push_back({kMast + .02f, -.03f, top + .06f});
        cord.add_strand(path, std::vector<float>(path.size(), .0072f));
        asset.curves.push_back(std::move(cord));

        lights(top);
    }

    void lights(float top) {
        Part a = group("Crossbar and LED fixtures", flood);
        const float half = .92f, z = top + .05f;
        Part b = a.local(at({kMast, 0, z}) * Mat4::rotation_z(deg_to_rad(params.get_float("head_yaw_deg", 0))));
        b.as(mast).box({0, 0, -.03f}, {.13f, .13f, .012f}, zinc, .002f);
        b.as(mast).box({0, 0, .0f}, {.09f, .16f, .075f}, zinc, .004f);
        b.as(mast).sweep({{0, -half, 0}, {0, half, 0}}, rect(.055f, .055f, .006f), zinc);
        for (float s : sides) b.as(mast).box({0, s * (half + .001f), 0}, {.056f, .004f, .056f}, vinyl, .001f);
        b.soft({-.0f, 0, .085f}, {.13f, .19f, .09f}, .012f, alloy);
        float down = deg_to_rad(clampf(params.get_float("lamp_tilt_deg", 38), 0, 90));
        const std::array<float, 4> aim{-.42f, -.13f, .13f, .42f};
        for (int i = 0; i < 4; i++) {
            float y = (i - 1.5f) * .50f, tilt = down + .05f * gradient_noise({i * 1.7f, 2, 1});
            // Trunnion yoke bolted through the bar; the head swings inside it.
            Part y0 = b.local(at({0, y, .03f}) * Mat4::rotation_z(aim[i]));
            y0.rod({0, 0, -.045f}, {0, 0, .03f}, .012f, bright);
            y0.box({0, 0, .012f}, {.045f, .43f, .008f}, bright, .002f);
            for (float s : sides) y0.box({.0f, s * .213f, .105f}, {.045f, .007f, .20f}, bright, .002f);
            Part h = y0.local(at({0, 0, .17f}) * Mat4::rotation_y(tilt));
            for (float s : sides) {
                h.rod({0, s * .197f, 0}, {0, s * .235f, 0}, .018f, vinyl, 20);
                h.ring({0, s * .232f, 0}, Y, .022f, .006f, vinyl, 20, 8);
            }
            // Finned casting; +X is the beam axis.
            h.block({.012f, 0, 0}, {.05f, .39f, .30f}, .014f, alloy, 3, .06f, [](Vec3 p) { return p; });
            for (int k = 0; k < 17; k++)
                h.box({-.034f, -.176f + k * .022f, 0}, {.052f, .0035f, .26f}, alloy, .001f);
            h.box({-.05f, 0, 0}, {.05f, .13f, .11f}, alloy, .008f);
            h.box({.0375f, 0, 0}, {.004f, .355f, .265f}, silver, .001f);
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 8; c++) {
                    Vec3 p{.0395f, -.154f + c * .044f, -.108f + r * .0432f};
                    h.lathe(p, X, {{.005f, 0}, {.013f, .003f}, {.0185f, .013f}, {.0195f, .013f}, {.0195f, .0f}},
                            silver, 14, 0);
                    h.box(p + X * .001f, {.002f, .010f, .010f}, chip, .0004f);
                }
            h.patch(6, 5, lens,
                    [](float u, float v) { return Vec3{.0565f, (u - .5f) * .356f, (v - .5f) * .266f}; }, {});
            for (float s : sides) {
                h.box({.045f, s * .187f, 0}, {.03f, .016f, .296f}, alloy, .004f);
                h.box({.045f, 0, s * .141f}, {.03f, .39f, .014f}, alloy, .004f);
            }
            h.sheet(
                12, 3, alloy,
                [](float u, float v) { return Vec3{.055f + .075f * v, (u - .5f) * .39f, .149f + .012f * v}; },
                {0, 0, 0}, .002f, dark);
            CurveSet pig;
            pig.name = "Fixture pigtail";
            pig.type = CurveSet::CurveType::RoundBSpline;
            pig.material = vinyl;
            pig.part = cable;
            Mat4 w = h.frame, v = b.frame;
            float inner = y > 0 ? -1.f : 1.f;
            pig.add_strand({w.transform_point({-.07f, 0, -.02f}),
                            w.transform_point({-.13f, .02f * inner, -.06f}),
                            v.transform_point({-.09f, y + .1f * inner, .0f}),
                            v.transform_point({-.05f, y + .22f * inner, -.045f}),
                            v.transform_point({-.05f, .10f * -inner, .05f}),
                            v.transform_point({-.03f, .06f * -inner, .08f})},
                           {.006f, .006f, .006f, .006f, .006f, .006f});
            asset.curves.push_back(std::move(pig));
        }
    }

    void site() {
        CutoutVolume pad;
        pad.half_extents = {2.8f, 1.8f, .1f};
        pad.target_z = -.012f;
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto &h = asset.terrain_hint;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 3.4f;
        h.slope_deg = .8f;
        h.relief_amplitude = .14f;
        h.grass_density = .1f;
        h.preferred_target_z = 1.0f;
        h.preferred_camera_dist = 9;
        const auto &rock = asset.custom_materials.get(pad.surface_material);
        Vec3 rgb = rock.reflectance.to_linear_srgb();
        Vec4 base{rgb.x, rgb.y, rgb.z, rock.reflectance.nir_850nm()};
        const Vec3 mud{.14f, .112f, .08f};
        Vec3 shift = Rng(seed.child("site")).unit_sphere() * 13;
        const Vec2 lo{-1.95f, -1.6f}, hi{2.75f, 1.6f};
        auto lane = [&](Vec3 p) { return bell((std::abs(p.y) - kTrack) / .12f); };
        apron(
            "Graded fill", ground, lo, hi, .024f, pad.surface_material,
            [&](Vec3 p) {
                float n = fbm(p * 1.7f + shift, 4),
                      edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}),
                      dirt = saturate(.45f + 1.2f * n + .3f * lane(p)) * smoothstep(0, .8f, edge + .4f * n),
                      k = 1 + .2f * n;
                Vec3 c = lerp(base.xyz(), mud, dirt) * k;
                return Vec4{c.x, c.y, c.z, lerpf(base.w, .18f, dirt) * k};
            },
            [&](Vec3 p) {
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}) +
                             .22f * gradient_noise(p * 1.9f + shift);
                float phase = p.x / .055f, print = smoothstep(.15f, .3f, std::abs(phase - std::round(phase)));
                float z = .010f * fbm(p * 4 + shift, 3) + .004f * gradient_noise(p * 24) -
                          lane(p) * (.010f - .005f * print) +
                          .008f * bell((std::abs(std::abs(p.y) - kTrack) - .15f) / .035f);
                z = lerpf(z, 0, bell((p.x - kAxleX) / .13f) * lane(p));
                for (float x : {kBack + .165f, 1.165f})
                    z = lerpf(z, 0, bell(length(Vec2{p.x - x, std::abs(p.y) - 1.105f}) / .16f));
                z = lerpf(z, 0, bell(length(Vec2{p.x - 1.72f, p.y}) / .15f));
                return lerpf(-.06f, z, smoothstep(0, .55f, edge));
            },
            [&](Vec3 p) { return (.08f + .4f * wet) * lane(p); });
        stones(
            ground, lo, hi, 7500, .004f, .024f, mat_id(B::GravelRoad),
            [&](Vec3 p) {
                float rim =
                    std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}) + .3f * gradient_noise(p * 1.3f);
                return (.75f - .5f * lane(p)) * smoothstep(0, .8f, rim);
            },
            0);
        tufts(grass, lo, hi, 190, .15f,
              [&](Vec3 p) { return .8f * smoothstep(.15f, .5f, gradient_noise(p * .9f + shift)); });
    }

    void build() {
        enclosure();
        running();
        tower();
        InstanceGroup wheels;
        wheels.prototype_index = roadWheel({.333f, .165f, .19f, kAxle, .9f, .008f}, rubber, treadMat, disc,
                                           black, bright, tyre, wheel);
        for (float s : sides) wheels.add(at({kAxleX, s * kTrack, kAxle}) * Mat4::rotation_z(s < 0 ? kPi : 0));
        asset.instances.push_back(std::move(wheels));
        site();
        for (auto &g : fasteners) asset.instances.push_back(std::move(g));
        settle(.3f, ground);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 880;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "portable_light_tower_trailer";
    asset.category = "vehicle.construction";
    asset.meshes.reserve(32);
    Scene{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "portable_light_tower_trailer", "vehicle.construction",
    "Towable diesel light tower with louvred generator enclosure, outrigger jacks and raised LED mast",
    generate)
