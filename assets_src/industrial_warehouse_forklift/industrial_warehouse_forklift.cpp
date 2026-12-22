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
    // Local +X points along the forks. Stations in metres.
    static constexpr float kDrive = .66f, kSteer = -.92f, kMast = 1.03f;
    static constexpr float kDriveR = .355f, kSteerR = .285f;
    PartId bodywork = asset.register_part("Painted frame and engine hood", "vehicle.body");
    PartId counter = asset.register_part("Cast iron counterweight", "vehicle.body");
    PartId guard = asset.register_part("Overhead guard", "vehicle.rops");
    PartId mast = asset.register_part("Two stage lifting mast", "vehicle.mast");
    PartId forks = asset.register_part("Fork carriage", "vehicle.forks");
    PartId cab = asset.register_part("Operator station", "vehicle.interior");
    PartId fuel = asset.register_part("LPG cylinder and cradle", "vehicle.fuel_tank");
    PartId lamp = asset.register_part("Lamps and beacon", "vehicle.lamp");
    PartId tyre = asset.register_part("Solid rubber tires", "vehicle.tire");
    PartId wheel = asset.register_part("Disc wheels", "vehicle.wheel");
    PartId ground = asset.register_part("Stained yard slab", "ground.concrete");

    Vec3 coat() const {
        auto name = params.get_string("paint", "orange");
        if (name == "yellow") return {.60f, .30f, .012f};
        if (name == "red") return {.34f, .018f, .012f};
        if (name == "green") return {.03f, .17f, .07f};
        return {.50f, .098f, .005f};
    }
    Mat paint = finish({.name = "enamel",
                        .rgb = coat(),
                        .nir = .52f,
                        .rough = .34f,
                        .metal = .04f,
                        .coat = .55f,
                        .grain = 260,
                        .relief = .03f,
                        .soil = .3f,
                        .density = 7600});
    Mat iron = finish({.name = "enamelled_casting",
                       .rgb = coat() * .94f,
                       .nir = .5f,
                       .rough = .42f,
                       .metal = .04f,
                       .coat = .4f,
                       .grain = 380,
                       .relief = .03f,
                       .soil = .3f,
                       .density = 7200});
    Mat black = finish({.name = "black_enamel",
                        .rgb = {.016f, .016f, .017f},
                        .nir = .04f,
                        .rough = .42f,
                        .metal = .1f,
                        .coat = .3f,
                        .relief = .03f,
                        .density = 7800});
    Mat charcoal = finish({.name = "charcoal_moulding",
                           .rgb = {.034f, .035f, .037f},
                           .nir = .06f,
                           .rough = .62f,
                           .grain = 500,
                           .relief = .05f});
    Mat vinyl = finish({.name = "seat_vinyl",
                        .rgb = {.017f, .017f, .018f},
                        .nir = .07f,
                        .rough = .54f,
                        .coat = .08f,
                        .grain = 330,
                        .relief = .08f,
                        .soil = .25f,
                        .combustible = .5f});
    Mat dark = finish({.name = "cavity", .rgb = {.006f, .006f, .006f}, .nir = .01f, .rough = .95f, .grain = 0});
    Mat steel = finish({.name = "machined_steel",
                        .rgb = {.31f, .305f, .3f},
                        .nir = .38f,
                        .rough = .33f,
                        .metal = .85f,
                        .grain = 300,
                        .relief = .03f,
                        .dirt = {.11f, .075f, .05f}});
    Mat worn = finish({.name = "scuffed_fork_steel",
                       .rgb = {.17f, .155f, .145f},
                       .nir = .2f,
                       .rough = .47f,
                       .metal = .6f,
                       .grain = 120,
                       .relief = .07f,
                       .dirt = {.13f, .06f, .03f}});
    Mat chrome = finish({.name = "chromed_ram",
                         .rgb = {.58f, .59f, .6f},
                         .nir = .6f,
                         .rough = .12f,
                         .metal = .97f,
                         .grain = 0,
                         .soil = .15f});
    Mat greased = finish({.name = "greased_channel",
                          .rgb = {.045f, .04f, .036f},
                          .nir = .06f,
                          .rough = .3f,
                          .metal = .45f,
                          .coat = .35f,
                          .grain = 140,
                          .relief = .05f});
    Mat silver = finish({.name = "cylinder_aluminium_paint",
                         .rgb = {.43f, .435f, .44f},
                         .nir = .47f,
                         .rough = .4f,
                         .metal = .4f,
                         .coat = .15f,
                         .grain = 220,
                         .relief = .025f});
    Mat rimPaint = finish({.name = "wheel_enamel",
                           .rgb = {.44f, .43f, .4f},
                           .nir = .46f,
                           .rough = .45f,
                           .coat = .25f,
                           .grain = 200});
    Mat rubber = finish({.name = "solid_rubber",
                         .rgb = {.02f, .0195f, .019f},
                         .nir = .04f,
                         .rough = .84f,
                         .grain = 244,
                         .relief = .1f,
                         .dirt = {.05f, .045f, .038f},
                         .combustible = .6f});
    Mat scrubbed = finish({.name = "scrubbed_tread",
                           .rgb = {.036f, .035f, .034f},
                           .nir = .055f,
                           .rough = .9f,
                           .grain = 200,
                           .relief = .12f,
                           .dirt = {.08f, .07f, .058f},
                           .combustible = .6f});
    Mat amber = finish(
        {.name = "amber_lens", .rgb = {.62f, .16f, .006f}, .nir = .5f, .rough = .16f, .coat = .8f, .grain = 0});
    Mat ruby = finish(
        {.name = "ruby_lens", .rgb = {.34f, .008f, .008f}, .nir = .4f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat led = finish({.name = "lamp_reflector",
                      .rgb = {.72f, .74f, .76f},
                      .nir = .75f,
                      .rough = .2f,
                      .coat = .8f,
                      .grain = 0});
    Mat decal = finish({.name = "white_vinyl_film",
                        .rgb = {.66f, .66f, .63f},
                        .nir = .68f,
                        .rough = .4f,
                        .coat = .2f,
                        .grain = 0});
    int hex = fastener(steel, bodywork), blackHex = fastener(black, guard);

    // Plan outline of the counterweight from the +Y front edge round the tail.
    Vec2 plan(float s) const {
        const float front = -.605f, tail = -1.33f, half = .575f, r = .25f;
        float side = front - (tail + r), arc = kHalfPi * r, back = half - r, total = side + arc + back;
        float d = (s < .5f ? s : 1 - s) * 2 * total, sign = s < .5f ? 1 : -1;
        Vec2 p;
        if (d < side)
            p = {front - d, half};
        else if (d < side + arc) {
            float t = (d - side) / r;
            p = {tail + r - r * std::sin(t), half - r + r * std::cos(t)};
        } else
            p = {tail - .035f * sq((d - side - arc) / back) * (2 - (d - side - arc) / back),
                 back - (d - side - arc)};
        return {p.x, p.y * sign};
    }
    void counterweight() {
        Part a = group("Counterweight casting", counter);
        const float top = 1.035f;
        auto skin = [&](float s, float v, float grow) {
            Vec2 p = plan(s);
            float dx = std::abs(p.x - kSteer);
            float arch = dx < .345f ? kSteerR + std::sqrt(sq(.345f) - sq(dx)) : 0;
            float low = std::max(.235f, arch);
            // The deck of the casting falls gently to the tail.
            float crown = top - .12f * sq(saturate((-.75f - p.x) / .6f));
            float inset, z, round = .085f;
            if (v < .55f) {
                float t = v / .55f;
                z = lerpf(low, crown - round, t);
                inset = -.012f * std::sin(kPi * t) + .011f * bell((z - .66f) / .03f);
            } else if (v < .75f) {
                float t = (v - .55f) / .2f * kHalfPi;
                inset = round * (1 - std::cos(t));
                z = crown - round * (1 - std::sin(t));
            } else {
                inset = round + (v - .75f) / .25f * .52f;
                z = crown;
            }
            float shrink = std::max(0.f, (.575f - inset + grow) / .575f);
            float cx = -.80f;
            float x = p.x > cx ? p.x : cx + (p.x - cx) * (1 - (inset - grow) / .56f);
            return Vec3{x, p.y * shrink, z + .018f * smoothstep(.75f, 1.f, v)};
        };
        a.patch(220, 56, iron, [&](float u, float v) { return skin(u, v, 0); }, {-.85f, 0, .65f});
        a.patch(220, 2, iron,
                [&](float u, float v) {
                    Vec3 p = skin(u, 0, 0), q = skin(u, 0, -.12f);
                    return Vec3{lerpf(p.x, q.x, v), lerpf(p.y, q.y, v), p.z};
                },
                {-.85f, 0, 2});
        // Dark wheel houses and inner frame behind the casting lip.
        a.box({-.93f, 0, .64f}, {.6f, .92f, .44f}, dark, .03f);
        a.box({-.92f, 0, .5f}, {.7f, .5f, .52f}, black, .02f);
        // Radiator outlet: cast surround, black core and sloping louvres.
        a.box({-1.363f, 0, .66f}, {.05f, .56f, .3f}, dark, .012f);
        for (int i = 0; i < 7; i++) {
            Part l = a.local(at({-1.388f, 0, .545f + i * .038f}) * Mat4::rotation_y(-.6f));
            l.box({}, {.034f, .535f, .009f}, iron, .003f);
        }
        a.sweep(bend({{-1.387f, -.28f, .5f},
                      {-1.387f, .28f, .5f},
                      {-1.387f, .28f, .82f},
                      {-1.387f, -.28f, .82f},
                      {-1.387f, -.28f, .5f}},
                     .04f),
                rect(.026f, .022f, .007f), iron, X);
        // Tow pin pocket with drop pin.
        a.box({-1.366f, 0, .37f}, {.07f, .16f, .12f}, dark, .01f);
        for (float z : {.315f, .425f}) a.soft({-1.387f, 0, z}, {.07f, .2f, .032f}, .012f, iron);
        a.rod({-1.395f, 0, .29f}, {-1.395f, 0, .475f}, .014f, steel);
        a.ring({-1.395f, 0, .497f}, Y, .022f, .005f, steel, 20, 8);
        // Hazard chevrons on the corners.
        for (int i = -13; i <= 13; i++) {
            if (std::abs(i) < 4) continue;
            a.patch(2, 2, i % 2 ? decal : ruby,
                    [&](float u, float v) {
                        float s = .5f + (i + u - .5f + (i < 0 ? -.9f : .9f) * (v - .5f)) * .0135f;
                        Vec3 p = skin(s, .02f + .13f * v, .003f);
                        return p;
                    },
                    {-.9f, 0, .4f});
        }
        for (float s : sides) {
            Part l = a.as(lamp);
            Vec3 c{-1.29f, s * .43f, .80f};
            Part f = l.local(at(c) * Mat4::rotation_z(s * -.5f));
            f.soft({0, 0, 0}, {.05f, .13f, .075f}, .014f, charcoal);
            f.soft({-.02f, s * .025f, 0}, {.03f, .06f, .055f}, .01f, ruby);
            f.soft({-.02f, s * -.032f, 0}, {.03f, .045f, .055f}, .01f, amber);
        }
        for (float s : sides) {
            Part side = a.local(at({-.93f, s * .5905f, .80f}) * Mat4::rotation_z(s > 0 ? kPi : 0) *
                                Mat4::rotation_x(kHalfPi));
            side.text(params.get_string("fleet_number", "25"), .115f, black, .2f);
        }
    }

    void cylinder() {
        Part a = group("LPG cylinder on swing cradle", fuel);
        const float x = -.98f, z = 1.235f, r = .152f;
        a.lathe({x, -.36f, z}, Y,
                {{0, .02f},
                 {.06f, .022f},
                 {.105f, .036f},
                 {.137f, .068f},
                 {r, .12f},
                 {r, .355f},
                 {r + .003f, .357f},
                 {r + .003f, .37f},
                 {r, .372f},
                 {r, .6f},
                 {.137f, .652f},
                 {.105f, .684f},
                 {.06f, .698f},
                 {0, .7f}},
                silver, 48);
        // Foot ring and slotted valve guard.
        a.add(geom_ops::make_hollow_cylinder(.108f, .113f, .075f, 40, 1, silver, fuel),
              at({x, -.41f, z}) * Mat4::rotation_x(-kHalfPi));
        a.patch(40, 3, silver,
                [&](float u, float v) {
                    float t = kTwoPi * (.12f + .76f * u);
                    return Vec3{x + .1f * std::sin(t), .31f + .13f * v, z + .1f * std::cos(t)};
                },
                {x, .38f, z});
        a.ring({x, .44f, z}, Y, .1f, .006f, silver, 40, 8);
        Mat brass = finish({.name = "brass_valve",
                            .rgb = {.48f, .31f, .09f},
                            .nir = .6f,
                            .rough = .32f,
                            .metal = .85f,
                            .grain = 0});
        a.rod({x, .33f, z}, {x, .42f, z}, .017f, brass);
        a.rod({x, .385f, z}, {x + .07f, .385f, z}, .013f, brass);
        a.ring({x, .425f, z}, Y, .024f, .007f,
               finish({.name = "valve_wheel", .rgb = {.12f, .17f, .2f}, .nir = .3f, .rough = .4f, .grain = 0}),
               24, 8);
        a.pipe({{x + .07f, .385f, z},
                {x + .16f, .40f, z},
                {x + .2f, .41f, z - .1f},
                {x + .22f, .36f, z - .19f},
                {x + .27f, .3f, z - .2f}},
               .05f, .0085f, vinyl, 10);
        // Cradle saddles, base frame, over-centre straps.
        for (float y : {-.17f, .17f}) {
            a.sheet(
                26, 2, black,
                [&](float u, float v) {
                    float t = kPi * (.68f + .64f * u);
                    return Vec3{x + (r + .004f) * std::sin(t), y + .06f * (v - .5f),
                                z + (r + .004f) * std::cos(t)};
                },
                {x, y, z + 1}, .006f, black);
            a.box({x, y, 1.062f}, {.3f, .055f, .035f}, black);
            a.sheet(
                44, 2, steel,
                [&](float u, float v) {
                    float t = kPi * (-.7f + 1.4f * u);
                    return Vec3{x + (r + .006f) * std::sin(t), y + .04f * (v - .5f),
                                z + (r + .006f) * std::cos(t)};
                },
                {x, y, z}, .003f, steel);
            a.box({x - .152f, y, z + .02f}, {.022f, .05f, .09f}, steel, .004f);
            a.rod({x - .165f, y - .03f, z + .05f}, {x - .165f, y + .03f, z + .05f}, .006f, steel);
            a.pipe({{x - .165f, y - .02f, z + .05f},
                    {x - .172f, y - .02f, z - .055f},
                    {x - .172f, y + .02f, z - .055f},
                    {x - .165f, y + .02f, z + .05f}},
                   .012f, .004f, steel, 8);
        }
        for (float dx : {-.11f, .11f}) a.bar({x + dx, -.26f, 1.05f}, {x + dx, .26f, 1.05f}, .035f, .03f, black);
        a.rod({x + .13f, -.27f, 1.03f}, {x + .13f, -.27f, 1.12f}, .014f, steel);
        Part t = a.local(at({x + .02f, -.03f, z + r + .001f}) * Mat4::rotation_z(kHalfPi));
        t.text("LPG", .075f, black, .19f);
    }

    void chassis() {
        Part a = group("Frame, hood and fenders", bodywork);
        // Main side frames with an open entry step at each side.
        for (float s : sides) {
            Part f = a.mirror(s);
            f.soft({-.22f, .515f, .47f}, {.62f, .085f, .26f}, .025f, paint);
            f.soft({.1f, .5f, .33f}, {.78f, .1f, .035f}, .012f, black);
            f.box({.1f, .535f, .351f}, {.44f, .05f, .008f}, charcoal, .002f);
            for (int i = 0; i < 9; i++)
                f.box({-.08f + i * .045f, .53f, .356f}, {.014f, .055f, .008f}, charcoal, .002f);
            f.box({-.15f, .53f, .285f}, {.55f, .05f, .09f}, black, .01f);
            // Pressed drive wheel fender wrapping forward of the step.
            f.sheet(
                34, 8, paint,
                [&](float u, float v) {
                    float t = lerpf(-1.42f, .95f, u), r = kDriveR + .058f;
                    float roll = .03f * sq(sq(v));
                    return Vec3{kDrive + (r - roll) * std::sin(t), lerpf(.30f, .625f, v),
                                kDriveR + (r - roll) * std::cos(t)};
                },
                {kDrive, .45f, kDriveR}, .005f, black);
            f.sheet(
                34, 2, paint,
                [&](float u, float v) {
                    float t = lerpf(-1.42f, .95f, u), r = kDriveR + .058f - .03f - .03f * v;
                    return Vec3{kDrive + r * std::sin(t), .626f - .004f * v, kDriveR + r * std::cos(t)};
                },
                {kDrive, 0, kDriveR}, .004f, black);
            for (int i = 0; i < 3; i++) bolt(hex, f, {-.42f + i * .2f, .558f, .56f}, Y, .011f);
        }
        a.box({.0f, 0, .42f}, {1.32f, .74f, .3f}, black, .02f);
        a.box({-.1f, 0, .27f}, {.9f, .5f, .1f}, dark, .02f);
        a.rod({kDrive, -.47f, kDriveR}, {kDrive, .47f, kDriveR}, .085f, black, 24);
        a.box({kDrive, 0, kDriveR}, {.3f, .34f, .32f}, greased, .05f);
        a.rod({kSteer, -.42f, kSteerR}, {kSteer, .42f, kSteerR}, .045f, black, 16);
        a.box({kSteer, 0, kSteerR}, {.17f, .62f, .11f}, black, .02f);
        // Operator floor and ribbed mat.
        Part c = a.as(cab);
        c.box({.36f, 0, .6f}, {.68f, 1.0f, .03f}, black);
        for (int i = 0; i < 24; i++) c.box({.05f + i * .024f, 0, .618f}, {.012f, .94f, .008f}, charcoal, .003f);
        // Hood: pressed steel lid with a waist crease and side vents.
        a.block({-.33f, 0, .82f}, {.68f, 1.0f, .46f}, .055f, paint, 4, .05f, [](Vec3 p) {
            float up = saturate((p.z + .23f) / .46f);
            p.y *= 1 - .06f * up * up;
            p.x += .03f * up * smoothstep(0, .3f, p.x);
            if (std::abs(p.y) > .4f) p.y -= std::copysign(.008f * bell((p.z - .07f) / .012f), p.y);
            return p;
        });
        for (float s : sides) {
            Part f = a.mirror(s);
            for (int i = 0; i < 7; i++) {
                Part l = f.local(at({-.52f + i * .036f, .497f, .72f}) * Mat4::rotation_z(.5f));
                l.box({}, {.022f, .008f, .12f}, dark, .003f);
            }
            f.box({-.08f, .487f, .94f}, {.09f, .018f, .024f}, black, .006f);
        }
        a.box({-.33f, 0, .596f}, {.7f, 1.01f, .012f}, dark, .003f);
        // Front cowl, sloping dash and kick panel.
        a.block({.80f, 0, .84f}, {.13f, .86f, .5f}, .035f, paint, 3, .07f, [](Vec3 p) {
            p.x -= .08f * smoothstep(-.05f, .25f, p.z);
            return p;
        });
        c.block({.70f, 0, 1.09f}, {.17f, .80f, .09f}, .03f, charcoal, 3, .06f, [](Vec3 p) {
            p.z -= .28f * p.x;
            return p;
        });
        Part hud = c.local(at({.665f, -.22f, 1.155f}) * Mat4::rotation_y(-.7f));
        hud.soft({}, {.13f, .19f, .035f}, .012f, charcoal);
        hud.box({0, 0, .0185f}, {.09f, .145f, .003f}, dark, .001f);
        // Exhaust stub at the tail of the frame.
        a.pipe({{-.55f, -.36f, .3f}, {-1.05f, -.36f, .24f}, {-1.3f, -.36f, .25f}}, .1f, .026f, steel, 14);
    }

    void station() {
        Part a = group("Seat, steering and controls", cab);
        Part s = a.local(at({-.30f, 0, 1.05f}));
        s.soft({0, 0, .035f}, {.44f, .40f, .055f}, .015f, charcoal);
        for (int i = 0; i < 4; i++)
            s.box({.0f, 0, .068f + i * .009f}, {.36f - .012f * (i % 2), .34f - .012f * (i % 2), .008f}, dark,
                  .003f);
        s.block({.01f, 0, .145f}, {.48f, .48f, .1f}, .042f, vinyl, 5, .03f, [](Vec3 p) {
            float edge = std::pow(std::abs(p.y) / .24f, 3.f);
            if (p.z > 0) p.z += .035f * edge - .018f * bell(p.y / .12f) - .02f * smoothstep(.1f, .24f, p.x);
            if (p.z > 0)
                p.z -= .006f * bell((std::abs(p.y) - .15f) / .008f) +
                       .005f * bell((p.x - .02f) / .007f) * (std::abs(p.y) < .15f);
            return p;
        });
        Part b = s.local(at({-.235f, 0, .17f}) * Mat4::rotation_y(-.2f));
        b.block({0, 0, .22f}, {.11f, .46f, .47f}, .045f, vinyl, 5, .03f, [](Vec3 p) {
            float up = (p.z + .235f) / .47f;
            p.y *= 1 - .2f * sq(up);
            float edge = std::pow(std::abs(p.y) / .23f, 2.6f);
            if (p.x > 0)
                p.x += .04f * edge - .018f * bell((up - .75f) / .28f) -
                       .006f * bell((std::abs(p.y) - .13f) / .008f);
            for (float k : {.3f, .55f, .78f})
                if (p.x > 0 && std::abs(p.y) < .13f) p.x -= .006f * bell((up - k) / .016f);
            return p;
        });
        b.soft({-.055f, 0, .2f}, {.035f, .36f, .36f}, .015f, charcoal);
        for (float k : sides) {
            s.pipe({{-.2f, k * .245f, .1f},
                    {-.19f, k * .262f, .22f},
                    {.05f, k * .262f, .25f},
                    {.1f, k * .25f, .16f}},
                   .05f, .012f, black);
            s.rod({-.16f, k * .24f, .09f}, {-.12f, k * .24f, .16f}, .022f, charcoal);
        }
        Mat webbing = finish({.name = "seat_belt", .rgb = {.36f, .10f, .015f}, .nir = .42f, .rough = .8f});
        s.box({-.12f, .1f, .188f}, {.05f, .24f, .003f}, webbing, .001f);
        s.box({-.12f, -.04f, .192f}, {.055f, .05f, .012f}, black, .003f);
        // Tilted column, rim with three spokes and a spinner knob.
        Vec3 foot{.68f, 0, .85f}, top{.36f, 0, 1.30f};
        Vec3 axis = normalize(top - foot);
        a.rod(foot, top - axis * .02f, .023f, charcoal, 18);
        a.rod(foot, lerp(foot, top, .75f), .043f, charcoal, 20, .85f);
        a.ring(top, axis, .165f, .0135f, vinyl, 56, 12);
        a.lathe(top - axis * .035f, axis, {{.03f, 0}, {.043f, .02f}, {.036f, .04f}, {0, .044f}}, charcoal, 24);
        Basis w = Basis::from_normal(axis);
        for (int i = 0; i < 3; i++) {
            Vec3 d = w.tangent * std::cos(kTwoPi * i / 3 + .3f) + w.bitangent * std::sin(kTwoPi * i / 3 + .3f);
            a.bar(top - axis * .02f, top + d * .162f, .022f, .007f, black, axis);
        }
        Vec3 knob = top + (w.tangent * .55f + w.bitangent * .83f) * .165f;
        a.rod(knob, knob + axis * .035f, .008f, steel);
        a.lathe(knob + axis * .03f, axis, {{.012f, 0}, {.021f, .012f}, {.02f, .03f}, {.0f, .038f}}, vinyl, 20);
        // Hydraulic levers and hand brake, pedals.
        for (int i = 0; i < 3; i++) {
            Vec3 p{.655f - .008f * i, -.27f - .055f * i, 1.11f};
            a.lathe(p, Z, {{.026f, 0}, {.02f, .016f}, {.013f, .03f}, {.0f, .034f}}, vinyl, 16);
            Vec3 q = p + Vec3{-.06f, .0f, .16f};
            a.rod(p, q, .006f, chrome, 8);
            a.lathe(q - Z * .01f, Z, {{.008f, 0}, {.017f, .018f}, {.016f, .034f}, {.0f, .044f}}, vinyl, 16);
        }
        a.rod({.67f, .3f, 1.1f}, {.55f, .3f, 1.25f}, .009f, black);
        a.rod({.58f, .3f, 1.21f}, {.545f, .3f, 1.256f}, .015f, ruby);
        for (float y : {-.26f, -.02f, .18f}) {
            a.rod({.73f, y, .8f}, {.62f, y, .72f}, .009f, black);
            a.local(at({.615f, y, .715f}) * Mat4::rotation_y(.75f))
                .box({}, {.012f, .08f, .1f}, charcoal, .004f);
        }
    }

    void cage() {
        Part a = group("Tubular overhead guard", guard);
        Outline leg = rect(.055f, .07f, .014f);
        const float top = 2.235f;
        for (float s : sides) {
            a.sweep(bend({{.80f, s * .46f, .62f},
                          {.755f, s * .46f, 1.12f},
                          {.43f, s * .46f, top},
                          {-.58f, s * .46f, top + .03f},
                          {-.72f, s * .46f, 1.62f},
                          {-.74f, s * .45f, .98f}},
                         .11f),
                    leg, black, X);
            a.box({-.74f, s * .45f, 1.03f}, {.13f, .11f, .014f}, black);
            for (float dx : sides) bolt(blackHex, a, {-.74f + dx * .048f, s * .485f, 1.036f}, Z, .014f);
            a.rod({.68f, s * .5f, 1.35f}, {.545f, s * .5f, 1.82f}, .012f, black);
            a.rod({.68f, s * .5f, 1.35f}, {.69f, s * .47f, 1.32f}, .012f, black);
            a.rod({.545f, s * .5f, 1.82f}, {.55f, s * .47f, 1.84f}, .012f, black);
        }
        for (float x : {.41f, -.57f})
            a.bar({x, -.46f, x > 0 ? top : top + .03f}, {x, .46f, x > 0 ? top : top + .03f}, .05f, .05f, black,
                  Z, .01f);
        a.bar({-.745f, -.44f, 1.5f}, {-.745f, .44f, 1.5f}, .035f, .035f, black, Z, .008f);
        // Falling-object bars, set on edge and welded between the rails.
        for (int i = 0; i < 9; i++) {
            float x = .30f - i * .093f, z = lerpf(top, top + .03f, (.41f - x) / .98f);
            a.bar({x, -.45f, z}, {x, .45f, z}, .014f, .05f, black, normalize(Vec3{.25f, 0, 1}));
        }
        // Rear strobe on a stalk, head lamps on swivel brackets, mirror.
        Part l = a.as(lamp);
        l.rod({-.50f, .32f, top + .05f}, {-.50f, .32f, top + .085f}, .03f, charcoal, 20);
        l.lathe({-.50f, .32f, top + .08f}, Z,
                {{.042f, 0}, {.044f, .012f}, {.038f, .014f}, {.036f, .055f}, {.026f, .07f}, {0, .075f}}, amber,
                28);
        for (float s : sides) {
            Vec3 c{.525f, s * .39f, top - .085f};
            l.bar({.43f, s * .39f, top - .02f}, c + Vec3{-.02f, 0, .045f}, .03f, .006f, black);
            Part h = l.local(at(c) * Mat4::rotation_y(.22f));
            h.soft({0, 0, 0}, {.06f, .115f, .09f}, .018f, charcoal);
            h.box({.03f, 0, 0}, {.006f, .096f, .072f}, dark, .002f);
            for (int i = 0; i < 6; i++)
                h.lathe({.031f, (i % 3 - 1) * .031f, (i / 3 - .5f) * .032f}, X,
                        {{.0135f, 0}, {.0135f, .003f}, {0, .005f}}, led, 14);
            for (int i = -2; i <= 2; i++) h.box({-.032f, i * .02f, 0}, {.018f, .004f, .075f}, charcoal, .001f);
        }
        a.pipe({{.47f, .46f, 2.1f}, {.52f, .56f, 2.09f}, {.52f, .575f, 2.03f}}, .03f, .007f, black, 8);
        a.block({.52f, .58f, 1.98f}, {.03f, .13f, .17f}, .012f, charcoal, 3, .05f, [](Vec3 p) { return p; });
        a.box({.503f, .58f, 1.98f}, {.004f, .112f, .15f}, chrome, .001f);
    }

    void tower() {
        float lift = clampf(params.get_float("fork_height", .09f), .05f, 1.4f),
              tilt = deg_to_rad(clampf(params.get_float("mast_tilt_deg", 2.5f), -5, 10));
        Part base = group("Mast channels, rams and chains", mast);
        Part a = base.local(at({kDrive + .12f, 0, kDriveR}) * Mat4::rotation_y(-tilt) *
                            at({-(kDrive + .12f), 0, -kDriveR}));
        // Free lift: the inner stage extends once the carriage tops out.
        float stage = std::max(0.f, lift - .9f);
        auto channel = [&](float x, float y, float z0, float z1, float s, float depth, float flange, Mat mat) {
            float t = .013f, mid = (z0 + z1) / 2, h = z1 - z0;
            a.box({x, y + s * (flange - t) / 2, mid}, {depth, t, h}, mat, .003f);
            for (float e : sides) a.box({x + e * (depth - t) / 2, y, mid}, {t, flange, h}, mat, .003f);
        };
        for (float s : sides) {
            channel(kMast, s * .335f, .10f, 2.14f, s, .125f, .06f, black);
            channel(kMast + .005f, s * .275f, .13f + stage, 2.17f + stage, s, .10f, .045f, greased);
            // Lift ram beside each channel, rod run out to the inner stage.
            a.rod({kMast - .095f, s * .27f, .16f}, {kMast - .095f, s * .27f, 1.55f}, .031f, black, 20);
            a.lathe({kMast - .095f, s * .27f, 1.53f}, Z,
                    {{.031f, 0}, {.036f, .003f}, {.036f, .045f}, {.018f, .05f}}, steel, 20);
            a.rod({kMast - .095f, s * .27f, 1.55f}, {kMast - .095f, s * .27f, 2.1f + stage}, .017f, chrome, 16);
            a.box({kMast - .05f, s * .27f, 2.1f + stage}, {.13f, .07f, .03f}, black);
            // Tilt ram from the cowl to a clevis on the outer channel.
            Vec3 p{.72f, s * .39f, .66f}, q{kMast - .07f, s * .38f, .82f};
            a.rod(p, lerp(p, q, .62f), .034f, black, 18);
            a.rod(p, q, .017f, chrome, 14);
            a.box(q, {.07f, .045f, .07f}, black, .012f);
            a.rod(q - Y * .035f, q + Y * .035f, .014f, steel);
            a.box({kDrive + .16f, s * .30f, kDriveR}, {.2f, .07f, .17f}, black, .02f);
            for (float z : {.45f, .9f, 1.4f, 1.9f})
                a.box({kMast - .06f, s * .372f, z}, {.03f, .022f, .06f}, black);
        }
        for (float z : {.19f, 1.02f, 2.08f})
            a.bar({kMast - .065f, -.36f, z}, {kMast - .065f, .36f, z}, .022f, .11f, black);
        for (float z : {.25f, 2.13f})
            a.bar({kMast, -.26f, z + stage}, {kMast, .26f, z + stage}, .045f, .06f, greased);
        // Leaf chains run over crosshead sheaves. The free fall anchors aft.
        Prototype proto;
        proto.name = "Leaf chain pitch";
        Mesh &cm = proto.meshes.emplace_back();
        Part link{&cm, mast};
        for (int i = -3; i <= 3; i++) {
            float half = .0095f, off = i % 2 ? .0095f : -.0095f;
            link.patch(
                16, 1, greased,
                [&](float u, float v) {
                    float t = kTwoPi * u;
                    float zc = std::cos(t) > 0 ? half : -half;
                    return Vec3{.0075f * std::sin(t), i * .0045f + (v - .5f) * .0034f,
                                off + zc + .0075f * std::cos(t)};
                },
                {0, i * .0045f, off}, true);
            for (float s : sides)
                link.patch(
                    16, 1, greased,
                    [&](float u, float v) {
                        float t = kTwoPi * u;
                        float zc = std::cos(t) > 0 ? half : -half;
                        return Vec3{.0075f * v * std::sin(t), i * .0045f + s * .0017f,
                                    off + v * (zc + .0075f * std::cos(t))};
                    },
                    {0, i * .0045f, off}, true);
        }
        link.rod({0, -.019f, 0}, {0, .019f, 0}, .0035f, steel, 8);
        InstanceGroup chain;
        chain.prototype_index = asset.add_prototype(std::move(proto));
        const float sheaveR = .048f, sheaveZ = 2.07f + stage, cx = kMast - .005f;
        for (float s : sides) {
            float y = s * .13f;
            a.lathe({cx, y - .024f, sheaveZ}, Y,
                    {{.014f, 0},
                     {sheaveR + .012f, 0},
                     {sheaveR + .012f, .005f},
                     {sheaveR - .008f, .008f},
                     {sheaveR - .008f, .04f},
                     {sheaveR + .012f, .043f},
                     {sheaveR + .012f, .048f},
                     {.014f, .048f}},
                    steel, 32);
            for (int k = 0;; k++) {
                float d = k * .019f, x, z, turn = 0;
                float front = sheaveZ - (lift + .62f), wrap = kPi * sheaveR;
                if (d < front)
                    x = cx + sheaveR, z = sheaveZ - front + d;
                else if (d < front + wrap) {
                    float t = (d - front) / sheaveR;
                    x = cx + sheaveR * std::cos(t), z = sheaveZ + sheaveR * std::sin(t), turn = -t;
                } else {
                    x = cx - sheaveR, z = sheaveZ - (d - front - wrap);
                    if (z < 1.05f) break;
                }
                chain.add(a.frame * at({x, y, z}) * Mat4::rotation_y(turn));
            }
            a.rod({cx + sheaveR, y, lift + .55f}, {cx + sheaveR, y, lift + .63f}, .008f, steel, 10);
        }
        a.rod({cx, -.2f, sheaveZ}, {cx, .2f, sheaveZ}, .014f, steel);
        // Hoses looped from the crosshead to the side-shift manifold.
        for (int i = 0; i < 2; i++) {
            float y = .035f + .024f * i;
            a.pipe({{cx + .03f, y, lift + .55f},
                    {cx + .05f, y, sheaveZ - .06f},
                    {cx, y, sheaveZ + .05f},
                    {cx - .045f, y, sheaveZ - .06f},
                    {cx - .045f, y, .95f},
                    {cx - .1f, y, .7f}},
                   .045f, .0095f, vinyl, 10);
        }

        Part c = a.as(forks).local(at({0, 0, lift}));
        const float fx = kMast + .115f;
        for (float z : {.10f, .53f}) {
            c.box({fx, 0, z}, {.032f, 1.04f, .095f}, black, .006f);
            // Hooked rail with fork locking notches.
            c.box({fx + .012f, 0, z + (z > .3f ? .055f : -.055f)}, {.018f, 1.04f, .02f}, worn, .003f);
            if (z > .3f)
                for (int i = -6; i <= 6; i++)
                    c.box({fx + .012f, i * .076f, z + .0655f}, {.0186f, .012f, .003f}, dark, .001f);
        }
        for (float s : sides) {
            c.box({fx - .045f, s * .2f, .32f}, {.07f, .026f, .56f}, black, .006f);
            for (float z : {.12f, .52f})
                c.rod({kMast + .005f, s * .2f, z}, {kMast + .005f, s * .262f, z}, .042f, steel, 24);
            c.box({fx, s * .45f, .32f}, {.024f, .04f, .4f}, black, .006f);
        }
        // Load backrest.
        c.box({fx + .004f, 0, 1.2f}, {.03f, 1.02f, .045f}, black, .008f);
        for (int i = 0; i < 8; i++) {
            float y = -.49f + i * .14f;
            c.box({fx + .004f, y, .88f}, {.022f, .032f, .62f}, black, .005f);
        }
        // Forged forks: heel bend, long taper and rounded toe.
        float spread = clampf(params.get_float("fork_spread", .27f), .15f, .44f);
        for (float s : sides) {
            Part f = c.local(at({fx + .028f, s * spread, 0}));
            const float reach = 1.02f;
            f.patch(
                48, 64, worn,
                [&](float u, float v) {
                    // Section walks down the shank, round the heel and along the blade.
                    float d = v * (.56f + .06f + reach), thick, wide = .1f;
                    Vec3 p, n;
                    if (d < .52f) {
                        p = {.02f, 0, .585f - d};
                        n = X;
                        thick = .04f;
                    } else if (d < .62f) {
                        float t = (d - .52f) / .1f * kHalfPi;
                        p = {.02f + .065f * (1 - std::cos(t)), 0, .065f - .065f * std::sin(t)};
                        n = {std::cos(t), 0, std::sin(t)};
                        thick = .042f;
                    } else {
                        float t = (d - .62f) / reach;
                        thick = lerpf(.041f, .011f, std::pow(t, 1.15f));
                        p = {.085f + (reach - .02f) * t, 0, -(.0205f - thick * .5f)};
                        n = Z;
                        float toe = saturate((t - .9f) / .1f);
                        wide *= std::sqrt(std::max(.02f, 1 - .82f * sq(toe)));
                    }
                    float a1 = kTwoPi * u, cy = std::cos(a1), ch = std::sin(a1);
                    auto flat = [](float q) { return std::copysign(std::pow(std::abs(q), .16f), q); };
                    return p + Y * (flat(cy) * wide * .5f) + n * (flat(ch) * thick * .5f);
                },
                {.3f, 0, .2f}, true);
            f.box({.085f + reach - .021f, 0, -.015f}, {.004f, .036f, .009f}, worn, .001f);
            f.box({.02f, 0, .5855f}, {.038f, .096f, .004f}, worn, .001f);
            f.soft({-.005f, 0, .578f}, {.05f, .1f, .03f}, .006f, worn);
            f.rod({.014f, 0, .59f}, {.014f, 0, .635f}, .011f, steel);
            f.box({.014f, 0, .637f}, {.05f, .018f, .012f}, steel);
        }
        asset.instances.push_back(std::move(chain));
        Part plate = a.local(at({kMast - .08f, 0, 1.02f}));
        plate.box({}, {.006f, .2f, .07f}, decal, .001f);
    }

    void wheels() {
        for (bool drive : {true, false}) {
            Prototype p;
            p.name = "Wheel";
            Mesh &m = p.meshes.emplace_back();
            Part a{&m, tyre};
            Tire t = drive ? Tire{kDriveR + .006f, .2f, .225f, kDriveR, .93f, .012f}
                           : Tire{kSteerR + .005f, .14f, .17f, kSteerR, .93f, .01f};
            casing(a, t, rubber, scrubbed, .017f, 84);
            int count = drive ? 20 : 18;
            float w = t.width * .5f;
            for (int i = 0; i < count; i++)
                for (float s : sides) {
                    float phase = kTwoPi * (i + (s > 0 ? .5f : 0)) / count, pitch = kTwoPi / count;
                    lug(
                        a, t, scrubbed,
                        [&](float u, float v) {
                            // Shoulder block narrows into a hooked centre bar.
                            float y = s * w * lerpf(.07f, .95f, v);
                            float width = lerpf(.44f, .74f, smoothstep(.2f, .7f, v));
                            return Vec2{phase + pitch * ((u - .5f) * width + .42f * (1 - v) * (1 - v)), y};
                        },
                        .017f, 3, 6);
                }
            Part r = a.as(wheel);
            float rim = t.rim, out = w * .9f;
            r.lathe({}, Y,
                    {{rim - .006f, -out},
                     {rim + .012f, -out},
                     {rim + .012f, -out + .012f},
                     {rim, -out + .02f},
                     {rim, out - .02f},
                     {rim + .012f, out - .012f},
                     {rim + .012f, out},
                     {rim - .004f, out},
                     {rim - .012f, out - .01f},
                     {rim - .02f, out - .05f},
                     {rim * .8f, out - .062f},
                     {rim * .72f, out - .04f},
                     {rim * .5f, out - .034f},
                     {rim * .48f, out - .045f},
                     {0, out - .045f}},
                    rimPaint, 56);
            r.lathe({}, Y,
                    {{rim * .44f, out - .05f},
                     {rim * .42f, out - .012f},
                     {rim * .3f, out + .004f},
                     {rim * .26f, out + .012f},
                     {0, out + .014f}},
                    drive ? black : charcoal, 32);
            int studs = drive ? 8 : 5;
            Part s{&m, wheel};
            for (int i = 0; i < studs; i++) {
                float k = kTwoPi * i / studs;
                Vec3 c{rim * .6f * std::sin(k), out - .037f, rim * .6f * std::cos(k)};
                s.lathe(c, Y,
                        {{.017f, 0},
                         {.017f, .004f},
                         {.0125f, .005f},
                         {.0125f, .017f},
                         {.006f, .018f},
                         {.006f, .026f},
                         {0, .026f}},
                        steel, 6);
            }
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(p));
            float turn = drive ? 0 : deg_to_rad(clampf(params.get_float("steer_deg", 14), -60, 60));
            for (float s : sides)
                g.add(at({drive ? kDrive : kSteer, s * (drive ? .498f : .455f), drive ? kDriveR : kSteerR}) *
                      Mat4::rotation_z(turn + (s < 0 ? kPi : 0)));
            asset.instances.push_back(std::move(g));
        }
    }

    void yard() {
        CutoutVolume pad;
        pad.half_extents = {7, 7, .1f};
        pad.target_z = -.016f;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(pad);
        auto &h = asset.terrain_hint;
        h.ground_material = h.accent_material = pad.surface_material;
        h.slope_deg = h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = 1.05f;
        h.preferred_camera_dist = 6;

        auto cement = asset.custom_materials.get(mat_id(B::LimeMortar));
        cement.name = "industrial_warehouse_forklift_trowelled_slab";
        const Vec4 base{.215f, .203f, .18f, .25f};
        cement.reflectance = Spectrum12::from_rgb_and_nir(base.xyz(), base.w);
        cement.bump_scale = 95;
        cement.bump_strength = .09f;
        cement.roughness = .8f;
        cement.weathering_tint = {.13f, .12f, .102f};
        cement.density_kg_m3 = 2350;
        Mat slab = asset.custom_materials.register_material(cement);
        Vec3 shift = Rng(seed.child("spill")).unit_sphere() * 11;
        const Vec2 lo{-1.95f, -1.3f}, hi{2.75f, 1.3f};
        // A tooled joint splits the pour; its arrises have chipped.
        auto joint = [&](Vec3 p) {
            float d = std::abs(p.x - .24f + .004f * gradient_noise(p * 14));
            return 1 - smoothstep(.006f, .016f + .02f * saturate(gradient_noise(p * 6 + shift)), d);
        };
        auto rim = [&](Vec3 p) { return std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}); };
        apron(
            "Oil-stained slab", ground, lo, hi, .02f, slab,
            [&](Vec3 p) {
                float n = fbm(p * 2.6f + shift, 4), fine = gradient_noise(p * 17 + shift);
                float drip = smoothstep(.3f, .85f,
                                        bell(length(Vec2{p.x + .25f, p.y * 1.1f - .04f}) / .45f) + .6f * n +
                                            .12f * fine);
                float old = smoothstep(.55f, .8f, bell(length(Vec2{p.x + 1.45f, p.y - .75f}) / .3f) + .5f * n);
                float leak = smoothstep(.4f, .66f, bell(length(Vec2{p.x - 1.3f, p.y - .62f}) / .2f) + .45f * n);
                float skid = 0;
                // Drive tires scrub black arcs whenever the truck pivots.
                for (float r : {.42f, .57f, .97f, 1.12f}) {
                    float d =
                        std::abs(length(Vec2{p.x - kDrive + .3f * (r > .9f), p.y - .35f * (r > .9f)}) - r) /
                        .042f;
                    skid = std::max(skid, bell(d) * smoothstep(.05f, .5f, .3f + n + .4f * fine));
                }
                for (float s : sides) {
                    float d = (std::abs(p.y - s * .5f - .06f * p.x * p.x * .3f) - .09f) / .03f;
                    skid = std::max(skid,
                                    .6f * (1 - smoothstep(-1, 1, d)) * smoothstep(-.2f, .4f, n + .3f * fine));
                }
                float grime = .3f * (1 - smoothstep(0, .16f, rim(p) + .1f * n));
                float k = (1 + .3f * n) * (1 - .75f * joint(p)) * (p.x > .24f ? 1.05f : .97f) *
                          (1 - saturate(.68f * drip + .42f * old + .78f * leak + .66f * skid + grime));
                return Vec4{base.x * k, base.y * k * (1 - .04f * drip),
                            base.z * k * (1 - .1f * drip - .12f * old), base.w * k};
            },
            [&](Vec3 p) {
                float edge = smoothstep(.0f, .016f + .02f * saturate(gradient_noise(p * 9 + shift)), rim(p));
                return -.05f * (1 - edge) - .007f * joint(p);
            },
            [&](Vec3 p) { return .35f * bell(length(Vec2{p.x - 1.3f, p.y - .62f}) / .16f); });
        stones(ground, lo, hi, 420, .003f, .012f, mat_id(B::GravelRoad), [](Vec3) { return .3f; }, 0);
    }

    void build() {
        counterweight();
        cylinder();
        chassis();
        station();
        cage();
        tower();
        wheels();
        yard();
        for (auto &g : fasteners) asset.instances.push_back(std::move(g));
        settle(.32f, ground);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 3900;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "industrial_warehouse_forklift";
    asset.category = "vehicle.industrial";
    asset.meshes.reserve(32);
    Scene{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("industrial_warehouse_forklift", "vehicle.industrial",
                    "LPG counterbalance forklift with two-stage chain mast, overhead guard and forged forks",
                    generate)
