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
    // Local +X points forward. Stations in metres.
    static constexpr float kFront = .66f, kRear = -.64f, kAxle = .318f;
    PartId bodywork = asset.register_part("Moulded fenders and cowl", "vehicle.body");
    PartId frame = asset.register_part("Tubular frame and skid plate", "vehicle.frame");
    PartId engine = asset.register_part("Engine and driveline", "vehicle.engine");
    PartId seat = asset.register_part("Saddle", "vehicle.seat");
    PartId rack = asset.register_part("Cargo racks and brush guard", "vehicle.cargo");
    PartId control = asset.register_part("Handlebar and controls", "vehicle.interior");
    PartId exhaust = asset.register_part("Muffler", "vehicle.exhaust");
    PartId link = asset.register_part("Suspension", "vehicle.suspension");
    PartId lamp = asset.register_part("Head and tail lamps", "vehicle.lamp");
    PartId tyre = asset.register_part("Mud terrain tires", "vehicle.tire");
    PartId wheel = asset.register_part("Stamped wheels", "vehicle.wheel");
    PartId ground = asset.register_part("Rutted dirt track", "ground.soil");
    PartId grass = asset.register_part("Verge grass", "vegetation.grass");

    Vec3 coat() const {
        auto name = params.get_string("paint", "olive");
        if (name == "red") return {.30f, .012f, .010f};
        if (name == "tan") return {.27f, .19f, .105f};
        if (name == "blue") return {.02f, .07f, .24f};
        return {.072f, .082f, .032f};
    }
    Mat shellMat = finish({.name = "moulded_colour",
                           .rgb = coat(),
                           .nir = .30f,
                           .rough = .47f,
                           .coat = .16f,
                           .grain = 300,
                           .relief = .035f,
                           .dirt = {.16f, .115f, .072f},
                           .soil = .5f,
                           .density = 960,
                           .combustible = .5f});
    Mat black = finish({.name = "satin_powder_coat",
                        .rgb = {.015f, .015f, .016f},
                        .nir = .04f,
                        .rough = .46f,
                        .metal = .1f,
                        .coat = .2f,
                        .relief = .04f,
                        .dirt = {.14f, .1f, .065f},
                        .density = 7800});
    Mat plastic = finish({.name = "textured_polyethylene",
                          .rgb = {.021f, .021f, .022f},
                          .nir = .05f,
                          .rough = .68f,
                          .grain = 460,
                          .relief = .07f,
                          .dirt = {.15f, .11f, .07f},
                          .density = 960,
                          .combustible = .5f});
    Mat vinyl = finish({.name = "saddle_vinyl",
                        .rgb = {.018f, .018f, .019f},
                        .nir = .08f,
                        .rough = .52f,
                        .coat = .08f,
                        .grain = 340,
                        .relief = .09f,
                        .soil = .25f,
                        .combustible = .5f});
    Mat dark = finish({.name = "cavity", .rgb = {.006f, .006f, .006f}, .nir = .01f, .rough = .95f, .grain = 0});
    Mat cast = finish({.name = "sand_cast_alloy",
                       .rgb = {.24f, .24f, .235f},
                       .nir = .33f,
                       .rough = .52f,
                       .metal = .6f,
                       .grain = 260,
                       .relief = .08f,
                       .dirt = {.12f, .09f, .06f}});
    Mat steel = finish({.name = "zinc_steel",
                        .rgb = {.36f, .355f, .34f},
                        .nir = .42f,
                        .rough = .32f,
                        .metal = .85f,
                        .grain = 0,
                        .dirt = {.12f, .08f, .05f}});
    Mat stainless = finish({.name = "heat_tinted_stainless",
                            .rgb = {.34f, .30f, .25f},
                            .nir = .42f,
                            .rough = .27f,
                            .metal = .92f,
                            .grain = 200,
                            .relief = .02f,
                            .dirt = {.12f, .08f, .05f}});
    Mat coil = finish({.name = "spring_enamel",
                       .rgb = {.33f, .014f, .010f},
                       .nir = .4f,
                       .rough = .36f,
                       .coat = .4f,
                       .grain = 0});
    Mat rubber = finish({.name = "tire_compound",
                         .rgb = {.017f, .0165f, .016f},
                         .nir = .035f,
                         .rough = .86f,
                         .grain = 244,
                         .relief = .1f,
                         .dirt = {.075f, .055f, .036f},
                         .combustible = .6f});
    Mat tread = finish({.name = "scuffed_lugs",
                        .rgb = {.028f, .026f, .024f},
                        .nir = .05f,
                        .rough = .9f,
                        .grain = 200,
                        .relief = .12f,
                        .dirt = {.15f, .108f, .066f},
                        .soil = .7f,
                        .combustible = .6f});
    Mat reflector = finish({.name = "lamp_reflector",
                            .rgb = {.68f, .69f, .7f},
                            .nir = .72f,
                            .rough = .12f,
                            .metal = .9f,
                            .grain = 0});
    Mat ruby = finish(
        {.name = "ruby_lens", .rgb = {.34f, .008f, .008f}, .nir = .4f, .rough = .18f, .coat = .8f, .grain = 0});
    Mat amber = finish({.name = "amber_reflector",
                        .rgb = {.6f, .15f, .006f},
                        .nir = .5f,
                        .rough = .2f,
                        .coat = .8f,
                        .grain = 0});
    Mat lens = glazing("polycarbonate_lens", {.86f, .88f, .88f}, .85f);
    int hex = fastener(steel, frame);

    // Moulded guard: `ridge` runs beside the hood, `lip` over the tire shoulder.
    void fender(const Part &f, const Path &ridge, const Path &lip, float hub) {
        auto skin = [&](float u, float v) {
            Vec3 p = lerp(spline(ridge, u), spline(lip, u), v);
            p.z += .036f * std::sin(kPi * std::pow(v, .8f));
            // A pressed shoulder line and rolled edges stiffen the sheet.
            p.z += .012f * smoothstep(.42f, .50f, v) * (1 - smoothstep(.62f, .9f, v)) * smoothstep(0, .12f, u) *
                   smoothstep(0, .12f, 1 - u);
            float roll = std::pow(v, 14.f);
            p.z -= .034f * roll;
            p.y -= .004f * roll;
            float ends = std::pow(std::abs(2 * u - 1), 26.f);
            p.z -= .016f * ends;
            return p;
        };
        f.sheet(64, 34, shellMat, skin, {hub, .3f, kAxle}, .0045f, plastic);
        // Black flare riveted along the outer edge.
        f.sheet(
            64, 6, plastic,
            [&](float u, float v) {
                Vec3 p = skin(.02f + .96f * u, 1), n = normalize(Vec3{p.x - hub, 0, p.z - kAxle});
                return p + Y * (-.012f + .038f * v) - n * (.012f * v * v - .006f);
            },
            {hub, .3f, kAxle}, .005f, plastic);
        for (int i = 1; i < 8; i++) {
            Vec3 p = skin(i / 8.f, .955f);
            bolt(hex, f, p, normalize(Vec3{p.x - hub, .1f, p.z - kAxle}), .009f);
        }
        // Inner splash shield.
        f.patch(40, 4, plastic,
                [&](float u, float v) {
                    Vec3 p = spline(ridge, u);
                    return Vec3{lerpf(p.x, hub, .12f * v), p.y + .02f, lerpf(p.z - .01f, .5f, v)};
                },
                {hub, 1, .5f});
    }
    void shells() {
        Part a = group("Fenders, cowl and tank cover", bodywork);
        for (float s : sides) {
            Part f = a.mirror(s);
            fender(f,
                   {{.22f, .17f, .50f},
                    {.29f, .17f, .70f},
                    {.42f, .17f, .86f},
                    {.62f, .18f, .935f},
                    {.82f, .19f, .925f},
                    {.98f, .20f, .84f},
                    {1.05f, .21f, .72f}},
                   {{.20f, .52f, .43f},
                    {.265f, .545f, .60f},
                    {.41f, .565f, .735f},
                    {.62f, .572f, .79f},
                    {.83f, .565f, .765f},
                    {.99f, .54f, .67f},
                    {1.06f, .51f, .56f}},
                   kFront);
            fender(f,
                   {{-.20f, .19f, .52f},
                    {-.27f, .19f, .70f},
                    {-.40f, .19f, .835f},
                    {-.60f, .20f, .89f},
                    {-.80f, .20f, .89f},
                    {-.96f, .20f, .845f},
                    {-1.05f, .20f, .75f}},
                   {{-.19f, .53f, .43f},
                    {-.255f, .55f, .60f},
                    {-.40f, .575f, .735f},
                    {-.60f, .585f, .785f},
                    {-.81f, .58f, .765f},
                    {-.97f, .56f, .69f},
                    {-1.05f, .53f, .59f}},
                   kRear);
            // Footwell pan with raised grip teeth and drain slots.
            Part p = f.as(frame);
            p.sheet(
                24, 12, plastic,
                [](float u, float v) {
                    float x = lerpf(-.235f, .245f, u), up = std::pow(std::abs(2 * u - 1), 6.f);
                    return Vec3{x, lerpf(.16f, .535f, v), .36f + .075f * up + .02f * std::pow(v, 12.f)};
                },
                {0, .3f, -1}, .005f, plastic);
            for (int i = 0; i < 6; i++) {
                p.box({-.14f + i * .056f, .40f, .368f}, {.012f, .2f, .013f}, steel, .003f);
                for (int j = 0; j < 7; j++)
                    p.box({-.14f + i * .056f, .32f + j * .028f, .377f}, {.012f, .008f, .009f}, steel, .002f);
                p.box({-.112f + i * .056f, .25f, .3665f}, {.024f, .06f, .002f}, dark, .0008f);
            }
            p.pipe({{.23f, .5f, .37f}, {.1f, .535f, .335f}, {-.12f, .535f, .335f}, {-.24f, .5f, .37f}}, .08f,
                   .014f, black);
        }
        // Nose and hood: falls to a snub grille between the lamps.
        a.block({.73f, 0, .87f}, {.60f, .44f, .22f}, .06f, shellMat, 5, .035f, [](Vec3 p) {
            float fwd = (p.x + .3f) / .6f;
            if (p.z > 0)
                p.z += .005f - .075f * sq(fwd) + .03f * bell(p.y / .09f) -
                       .012f * bell((std::abs(p.y) - .115f) / .012f);
            p.y *= 1 + .1f * bell((fwd - .75f) / .3f) - .16f * sq(1 - fwd);
            if (p.z < 0) p.x -= .07f * smoothstep(.75f, 1.f, fwd);
            return p;
        });
        a.box({1.012f, 0, .80f}, {.03f, .2f, .13f}, dark, .01f);
        for (int i = 0; i < 6; i++) a.box({1.026f, 0, .75f + i * .021f}, {.016f, .19f, .006f}, plastic, .002f);
        // Tank cover flows between the rider's knees into the saddle nose.
        a.block({.22f, 0, .85f}, {.52f, .36f, .30f}, .085f, shellMat, 6, .03f, [](Vec3 p) {
            float t = (p.x + .26f) / .52f;
            p.y *= 1 - .24f * smoothstep(.6f, -.05f, t);
            p.y *= 1 - .22f * smoothstep(.02f, -.15f, p.z);
            if (p.z > 0) p.z += .055f * bell((t - .56f) / .36f) - .035f * sq(1 - t);
            return p;
        });
        a.lathe({.2f, 0, 1.03f}, normalize(Vec3{-.05f, 0, 1}),
                {{.05f, 0}, {.05f, .012f}, {.042f, .02f}, {.042f, .036f}, {.036f, .042f}, {0, .043f}}, plastic,
                36);
        for (float s : sides) {
            Part f = a.mirror(s);
            f.sheet(
                20, 10, plastic,
                [](float u, float v) {
                    float x = lerpf(-.04f, .41f, u) + .05f * v * (1 - 2 * u);
                    return Vec3{x, .172f - .035f * sq(v) - .035f * sq(1 - u) + .012f * std::sin(kPi * v),
                                lerpf(.79f + .02f * u, .56f + .09f * sq(u), v)};
                },
                {.2f, 0, .7f}, .006f, plastic);
            // Airbox side cover closes the gap below the saddle.
            f.sheet(
                24, 12, shellMat,
                [](float u, float v) {
                    float x = lerpf(-.42f, -.01f, u);
                    return Vec3{x, .165f - .045f * u - .03f * sq(v) + .014f * std::sin(kPi * v),
                                lerpf(.845f - .02f * u, .64f + .05f * sq(u), v)};
                },
                {-.2f, 0, .7f}, .006f, plastic);
            for (int i = 0; i < 5; i++)
                f.box({-.30f + i * .03f, .163f - .0033f * i, .75f}, {.012f, .006f, .07f}, dark, .003f);
            f.box({.93f, .245f, .66f}, {.05f, .02f, .03f}, amber, .006f);
        }
        a.block({-.83f, 0, .815f}, {.42f, .42f, .1f}, .03f, plastic, 3, .06f, [](Vec3 p) { return p; });

        Part b = group("Stitched saddle", seat);
        b.block({-.40f, 0, .90f}, {.80f, .34f, .16f}, .06f, vinyl, 6, .02f, [](Vec3 p) {
            float t = (.4f - p.x) / .8f; // 0 at the tank, 1 at the tail
            p.y *= lerpf(.56f, 1.06f, smoothstep(.0f, .55f, t));
            float dish = .05f * bell((t - .42f) / .24f);
            if (p.z > -.02f) {
                p.z += .035f * (1 - smoothstep(0, .3f, t)) - dish + .035f * smoothstep(.62f, .95f, t);
                p.z -= .035f * std::pow(std::abs(p.y) / .17f, 3.f);
                for (float k : {.35f, .43f, .51f, .59f})
                    p.z -= .0055f * bell((t - k - .1f * std::abs(p.y)) / .007f);
            }
            // Piped seam where the top panel meets the skirt.
            float seam = bell((p.z - .018f) / .006f);
            p.y += std::copysign(.004f * seam, p.y);
            return p;
        });
    }

    void chassis() {
        Part a = group("Frame, bash plate and engine", frame);
        for (float s : sides) {
            a.pipe({{.98f, s * .12f, .62f},
                    {.92f, s * .13f, .30f},
                    {.4f, s * .15f, .235f},
                    {-.45f, s * .15f, .235f},
                    {-.86f, s * .13f, .36f},
                    {-.94f, s * .13f, .76f},
                    {-.5f, s * .13f, .80f},
                    {.05f, s * .12f, .73f},
                    {.5f, s * .12f, .80f},
                    {.96f, s * .12f, .78f}},
                   .09f, .0165f, black);
            a.pipe({{.36f, s * .15f, .24f}, {.42f, s * .13f, .78f}}, .05f, .0145f, black);
            a.pipe({{-.36f, s * .15f, .24f}, {-.44f, s * .13f, .8f}}, .05f, .0145f, black);
        }
        a.sheet(
            40, 10, black,
            [](float u, float v) {
                float x = lerpf(-.62f, .98f, u);
                return Vec3{x, (v - .5f) * .36f,
                            .212f + .19f * std::pow(saturate((x - .55f) / .43f), 1.6f) +
                                .02f * std::pow(std::abs(2 * v - 1), 5.f)};
            },
            {.2f, 0, 1}, .006f, black);
        for (float x : {.9f, .42f, -.42f, -.88f})
            a.rod({x, -.15f, x > .8f ? .31f : .25f + (x < -.8f) * .12f},
                  {x, .15f, x > .8f ? .31f : .25f + (x < -.8f) * .12f}, .014f, black);

        Part e = a.as(engine);
        e.block({-.02f, 0, .40f}, {.42f, .27f, .26f}, .05f, cast, 4, .05f, [](Vec3 p) { return p; });
        for (float s : sides) {
            e.lathe({.08f, s * .13f, .39f}, Y * s,
                    {{.115f, 0}, {.115f, .03f}, {.1f, .045f}, {.055f, .05f}, {.05f, .043f}, {0, .043f}}, cast,
                    40);
            e.lathe({-.16f, s * .13f, .41f}, Y * s, {{.09f, 0}, {.09f, .03f}, {.075f, .042f}, {0, .044f}},
                    s > 0 ? plastic : cast, 36);
            for (int i = 0; i < 6; i++)
                bolt(hex, e,
                     {.08f + .104f * std::cos(i * kPi / 3), s * .162f, .39f + .104f * std::sin(i * kPi / 3)},
                     Y * s, .01f);
        }
        // Finned barrel leans forward under the tank.
        Part b = e.local(at({.03f, 0, .5f}) * Mat4::rotation_y(.16f));
        b.rod({}, Z * .2f, .062f, cast, 24);
        for (int i = 0; i < 9; i++) b.soft({0, 0, .02f + i * .017f}, {.19f, .2f, .0055f}, .0025f, cast);
        b.soft({0, 0, .2f}, {.17f, .17f, .06f}, .018f, cast);
        e.soft({-.18f, 0, .60f}, {.18f, .2f, .15f}, .04f, plastic);
        e.rod({-.02f, 0, .60f}, {-.12f, 0, .61f}, .035f, plastic, 20);
        // Driveline to both diffs.
        for (float x : {kFront, kRear}) {
            e.block({x, 0, .335f}, {.18f, .17f, .17f}, .055f, cast, 5, .05f, [](Vec3 p) { return p; });
            e.rod({x * .3f, .04f, .33f}, {x, .02f, .335f}, .016f, steel);
        }
        e.box({.9f, 0, .60f}, {.05f, .34f, .28f}, dark, .01f);
        for (int i = 0; i < 16; i++) e.box({.928f, 0, .475f + i * .0165f}, {.006f, .32f, .004f}, cast, .001f);

        // Winch and roller fairlead under the nose.
        Part w = a.as(rack);
        w.rod({1.03f, -.1f, .43f}, {1.03f, .1f, .43f}, .038f, black, 24);
        w.soft({1.03f, .14f, .43f}, {.1f, .09f, .1f}, .025f, black);
        w.soft({1.03f, -.14f, .43f}, {.1f, .08f, .1f}, .025f, black);
        for (int i = 0; i < 14; i++) w.ring({1.03f, -.084f + i * .0129f, .43f}, Y, .041f, .0065f, steel, 28, 6);
        w.box({1.105f, 0, .43f}, {.008f, .25f, .085f}, black);
        for (float z : {.405f, .455f}) w.rod({1.12f, -.085f, z}, {1.12f, .085f, z}, .009f, steel);
        for (float s : sides) w.rod({1.12f, s * .092f, .392f}, {1.12f, s * .092f, .468f}, .009f, steel);
        w.pipe({{1.07f, 0, .43f}, {1.15f, .01f, .43f}, {1.165f, .02f, .40f}, {1.15f, .06f, .395f}}, .02f, .005f,
               steel, 8);
        w.ring({1.152f, .075f, .385f}, X, .02f, .007f, coil, 22, 8);
    }

    void suspension() {
        Part a = group("Control arms, dampers and half shafts", link);
        for (bool front : {true, false})
            for (float s : sides) {
                float hub = front ? kFront : kRear, end = front ? .375f : .335f;
                Part f = a.mirror(s);
                for (float z : {.27f, .42f}) {
                    float reach = z > .3f ? end - .015f : end;
                    Vec3 knuckle{hub, reach, z > .3f ? .385f : .255f};
                    f.pipe({{hub + .17f, .14f, z}, {hub + .07f, reach - .05f, knuckle.z}, knuckle}, .05f,
                           .0125f, black);
                    f.pipe({{hub - .17f, .14f, z}, {hub - .07f, reach - .05f, knuckle.z}, knuckle}, .05f,
                           .0125f, black);
                    f.lathe(knuckle - Z * .02f, Z, {{.02f, 0}, {.022f, .015f}, {.02f, .035f}, {.0f, .042f}},
                            steel, 18);
                    f.rod({hub - .19f, .14f, z}, {hub + .19f, .14f, z}, .016f, black);
                }
                f.soft({hub, end + .022f, kAxle}, {.07f, .045f, .17f}, .015f, cast);
                f.rod({hub, .08f, .335f}, {hub, end + .02f, kAxle}, .0125f, steel);
                // Pleated boots.
                for (float y0 : {.10f, end - .075f}) {
                    Outline pleats{{.012f, 0}};
                    for (int i = 0; i < 6; i++) {
                        pleats.push_back({.040f - .0035f * i, .004f + i * .011f});
                        pleats.push_back({.030f - .0032f * i, .0095f + i * .011f});
                    }
                    pleats.push_back({.012f, .075f});
                    f.lathe({hub, y0, .332f}, Y, pleats, plastic, 22, 0);
                }
                Vec3 lo{hub + .035f, end - .1f, .30f}, hi{hub + .02f * (front ? -1 : 1), .165f, .77f};
                Vec3 d = normalize(hi - lo);
                f.rod(lo, hi, .009f, steel, 12);
                f.rod(lo, lo + d * .2f, .022f, black, 18);
                f.rod(hi - d * .11f, hi, .021f, black, 18);
                f.lathe(lo + d * .06f, d, {{.022f, 0}, {.042f, 0}, {.042f, .007f}, {.022f, .008f}}, black, 24);
                spring(f, lo + d * .067f, hi - d * .035f, .035f, .0052f, 9, coil);
                f.lathe(hi - d * .035f, d, {{.02f, 0}, {.042f, 0}, {.042f, .008f}, {.02f, .012f}}, black, 24);
                f.rod(lo - X * .025f, lo + X * .025f, .013f, steel);
                f.rod(hi - X * .025f, hi + X * .025f, .013f, steel);
                f.rod({hub, end + .02f, kAxle}, {hub, end + .07f, kAxle}, .045f, cast, 24);
                f.rod({hub, end + .035f, kAxle}, {hub, end + .04f, kAxle}, .095f, steel, 36);
            }
        for (float s : sides) a.pipe({{.56f, s * .1f, .36f}, {.57f, s * .36f, .335f}}, .02f, .0085f, steel);
        // Muffler hangs beside the tail frame under a perforated heat shield.
        Part m = a.as(exhaust);
        Vec3 p{-.44f, .235f, .56f}, q{-.99f, .235f, .655f}, d = normalize(q - p);
        m.pipe({{.14f, .03f, .6f}, {.2f, .12f, .56f}, {.12f, .2f, .5f}, {-.25f, .215f, .5f}, p}, .06f, .019f,
               stainless, 16);
        m.lathe(p, d,
                {{.02f, -.02f},
                 {.055f, .045f},
                 {.067f, .06f},
                 {.069f, .062f},
                 {.069f, .074f},
                 {.067f, .076f},
                 {.067f, .47f},
                 {.069f, .472f},
                 {.069f, .484f},
                 {.06f, .5f},
                 {.03f, .515f},
                 {.022f, .515f},
                 {.022f, .56f},
                 {.017f, .56f},
                 {.017f, .5f}},
                stainless, 40);
        Vec3 outward = normalize(Y - d * dot(Y, d)), over = cross(d, outward);
        m.sheet(
            22, 20, black,
            [&](float u, float v) {
                float t = (u - .5f) * 2.6f;
                return p + d * lerpf(.1f, .42f, v) + (outward * std::cos(t) + over * std::sin(t)) * .077f;
            },
            p + d * .25f, .002f, black);
        for (int i = 0; i < 9; i++)
            for (int j = -2; j <= 2; j++) {
                float t = j * .34f;
                Vec3 n = outward * std::cos(t) + over * std::sin(t);
                m.rod(p + d * (.135f + i * .031f) + n * .0765f, p + d * (.135f + i * .031f) + n * .0777f, .006f,
                      dark, 10);
            }
    }

    void racks() {
        Part a = group("Tubular racks and brush guard", rack);
        auto carrier = [&](float x0, float x1, float w0, float w1, float z, float lift) {
            // Raised perimeter hoop with a lower grid of welded bars.
            Path hoop{{x0, -w0, z + lift}, {x1, -w1, z + lift}, {x1, w1, z + lift}, {x0, w0, z + lift}};
            Path loop;
            for (int i = 0; i < 4; i++) {
                Vec3 p = hoop[i], b = normalize(hoop[(i + 3) % 4] - p), c = normalize(hoop[(i + 1) % 4] - p);
                for (int k = 0; k <= 6; k++) {
                    float t = k / 6.f;
                    loop.push_back(p + b * (.08f * sq(1 - t)) + c * (.08f * sq(t)));
                }
            }
            a.sweep(loop, circle(.0125f, 12), black, Z, true);
            for (int i = 0; i < 9; i++) {
                float t = (i + .5f) / 9 * 2 - 1, y0 = t * w0 * .96f, y1 = t * w1 * .96f;
                a.pipe({{x0 + .004f, y0, z + lift - .004f},
                        {lerpf(x0, x1, .1f), lerpf(y0, y1, .1f), z},
                        {lerpf(x0, x1, .9f), lerpf(y0, y1, .9f), z},
                        {x1 - (x1 > x0 ? .004f : -.004f), y1, z + lift - .004f}},
                       .03f, .0068f, black, 8);
            }
            for (float t : {.24f, .76f}) {
                float x = lerpf(x0, x1, t), w = lerpf(w0, w1, t);
                a.rod({x, -w * .99f, z - .012f}, {x, w * .99f, z - .012f}, .01f, black);
                for (float s : sides)
                    a.pipe({{x, s * .24f, z - .012f}, {x, s * .235f, .84f}}, .02f, .011f, black);
            }
        };
        carrier(.52f, 1.02f, .36f, .40f, 1.012f, .035f);
        carrier(-.56f, -1.09f, .40f, .43f, 1.0f, .035f);
        // Brush guard: outer hoop, inner uprights and expanded mesh.
        a.pipe({{.93f, -.24f, .34f},
                {1.115f, -.27f, .37f},
                {1.16f, -.31f, .60f},
                {1.115f, -.29f, .895f},
                {1.11f, .29f, .895f},
                {1.16f, .31f, .60f},
                {1.115f, .27f, .37f},
                {.93f, .24f, .34f}},
               .085f, .016f, black, 14);
        a.pipe({{1.158f, -.31f, .60f}, {1.17f, 0, .60f}, {1.158f, .31f, .60f}}, .3f, .013f, black);
        for (float s : sides) {
            a.pipe({{1.11f, s * .105f, .895f},
                    {1.165f, s * .115f, .6f},
                    {1.12f, s * .12f, .385f},
                    {.96f, s * .12f, .36f}},
                   .1f, .012f, black);
            a.rod({1.11f, s * .22f, .89f}, {1.01f, s * .22f, 1.01f}, .01f, black);
        }
        for (int i = -7; i <= 7; i++)
            for (float k : sides) {
                float y = i * .014f;
                a.rod({1.166f, y - k * .02f * (std::abs(i) < 7), .61f},
                      {1.13f, y + k * .02f * (std::abs(i) < 7), .80f}, .0016f, black, 5);
            }
        // Coiled strap on the rear rack.
        Mat webbing = finish({.name = "ratchet_webbing",
                              .rgb = {.42f, .16f, .012f},
                              .nir = .5f,
                              .rough = .82f,
                              .grain = 600,
                              .relief = .1f,
                              .combustible = .7f});
        for (int i = 0; i < 5; i++) {
            float r = .052f + .0062f * i;
            a.add(geom_ops::make_hollow_cylinder(r, r + .003f, .05f, 40, 1, webbing, rack),
                  at({-.93f, -.2f, 1.008f}));
        }
        a.sheet(
            30, 1, webbing,
            [](float u, float v) {
                return Vec3{-.93f + .08f + .20f * u, -.2f - .07f + .1f * u + .02f * std::sin(6 * u) + .05f * v,
                            1.011f + .006f * std::sin(11 * u) + .004f};
            },
            {-.8f, -.2f, 0}, .002f, webbing);
    }

    void optics() {
        Part a = group("Lamps", lamp);
        for (float s : sides) {
            Vec3 c{1.0f, s * .205f, .80f};
            Part h = a.local(at(c) * Mat4::rotation_z(s * .3f) * Mat4::rotation_y(.12f));
            h.block({-.03f, 0, 0}, {.11f, .15f, .12f}, .04f, plastic, 5, .04f, [&](Vec3 p) { return p; });
            h.lathe({.018f, 0, 0}, X,
                    {{.02f, -.008f}, {.045f, .006f}, {.052f, .016f}, {.055f, .016f}, {.055f, .008f}}, reflector,
                    32);
            h.lathe({.018f, 0, 0}, X, {{.013f, -.01f}, {.012f, .01f}, {.0f, .014f}}, reflector, 16);
            h.lathe({.018f, 0, 0}, X, {{.053f, .014f}, {.045f, .024f}, {.025f, .031f}, {0, .033f}}, lens, 32);
            Part t = a.local(at({-1.045f, s * .16f, .80f}));
            t.soft({0, 0, 0}, {.04f, .13f, .055f}, .014f, plastic);
            t.soft({-.012f, 0, 0}, {.03f, .115f, .042f}, .012f, ruby);
        }
        a.box({-1.05f, 0, .69f}, {.008f, .18f, .11f}, plastic, .002f);
        a.as(frame).box({-.98f, 0, .33f}, {.16f, .05f, .05f}, black);
        a.as(frame).rod({-1.04f, 0, .355f}, {-1.04f, 0, .37f}, .02f, steel);
        a.as(frame).lathe({-1.04f, 0, .37f}, Z,
                          {{.012f, 0},
                           {.012f, .015f},
                           {.022f, .03f},
                           {.025f, .04f},
                           {.022f, .052f},
                           {.012f, .062f},
                           {0, .064f}},
                          steel, 24);
    }

    void steering() {
        Part a = group("Handlebar, levers and pod", control);
        float turn = deg_to_rad(clampf(params.get_float("steer_deg", 9), -35, 35));
        a.rod({.40f, 0, .72f}, {.285f, 0, 1.10f}, .017f, black);
        Part h = a.local(at({.285f, 0, 1.10f}) * Mat4::rotation_z(turn));
        for (float s : sides) h.soft({.0f, s * .045f, .022f}, {.05f, .032f, .06f}, .01f, cast);
        h.pipe({{-.13f, -.42f, .115f},
                {-.04f, -.21f, .135f},
                {.005f, -.09f, .045f},
                {.005f, .09f, .045f},
                {-.04f, .21f, .135f},
                {-.13f, .42f, .115f}},
               .07f, .0112f, black, 14);
        for (float s : sides) {
            Vec3 p{-.093f, s * .335f, .123f}, q{-.137f, s * .435f, .1135f};
            Vec3 d = normalize(q - p);
            Outline g{{.011f, 0}, {.022f, .002f}, {.022f, .008f}, {.0165f, .01f}};
            for (int i = 0; i < 8; i++) g.push_back({.0155f + .0012f * (i % 2), .014f + i * .0115f});
            g.push_back({.017f, .108f});
            g.push_back({.011f, .112f});
            g.push_back({0, .112f});
            h.lathe(p, d, g, vinyl, 20, .001f);
            h.soft(p - d * .03f, {.035f, .04f, .04f}, .01f, plastic);
            Vec3 r = p - d * .035f;
            h.pipe({r + X * .015f, r + X * .055f + d * .03f, q + X * .05f}, .025f, .0055f, steel, 10);
            // Wind and brush deflector.
            h.sheet(
                22, 12, shellMat,
                [&](float u, float v) {
                    float y = s * lerpf(.285f, .465f, u);
                    return Vec3{.005f - .10f * sq(u) - .016f * sq(2 * v - 1), y,
                                .125f + (.024f + .018f * std::sin(kPi * u)) * (2 * v - 1)};
                },
                {-.6f, s * .35f, .12f}, .004f, plastic);
            h.pipe({r, {-.02f, s * .30f, .125f}, {.0f, s * .32f, .125f}}, .02f, .006f, black, 8);
            CurveSet cable;
            cable.name = "Control cables";
            cable.type = CurveSet::CurveType::RoundBSpline;
            cable.material = vinyl;
            cable.part = control;
            for (int i = 0; i < 2; i++) {
                std::vector<Vec3> path{r + Z * (.008f * i),
                                       {.06f, s * (.16f + .03f * i), .17f},
                                       {.11f, s * (.07f + .02f * i), .08f},
                                       {.13f, s * .05f, -.12f},
                                       {.12f, s * .05f, -.3f}};
                for (auto &v : path) v = h.frame.transform_point(v);
                cable.add_strand(path, std::vector<float>(path.size(), .0035f));
            }
            asset.curves.push_back(std::move(cable));
        }
        h.block({.045f, 0, .095f}, {.12f, .15f, .06f}, .024f, plastic, 4, .04f, [](Vec3 p) {
            p.z -= .35f * p.x;
            return p;
        });
        h.local(at({.03f, 0, .1295f}) * Mat4::rotation_y(.337f))
            .lathe({}, Z, {{.045f, 0}, {.045f, .004f}, {.040f, .005f}, {.039f, .002f}, {0, .002f}}, dark, 32);
        h.local(at({.03f, 0, .1335f}) * Mat4::rotation_y(.337f))
            .lathe({}, Z, {{.039f, 0}, {0, .001f}}, lens, 32);
    }

    void wheels() {
        for (bool front : {true, false}) {
            Prototype p;
            p.name = "Wheel";
            Mesh &m = p.meshes.emplace_back();
            Part a{&m, tyre};
            Tire t{.327f, .155f, front ? .225f : .28f, kAxle, .92f, .022f};
            const float depth = .021f;
            casing(a, t, rubber, rubber, depth, 96);
            float w = t.width * .5f, pitch = kTwoPi / 17;
            for (int i = 0; i < 17; i++)
                for (float s : sides) {
                    float phase = pitch * (i + (s > 0 ? .5f : 0));
                    // Angled centre bar, then a shoulder block that wraps the sidewall.
                    lug(
                        a, t, tread,
                        [&](float u, float v) {
                            float y = s * w * lerpf(-.06f, .5f, v);
                            return Vec2{phase + pitch * ((u - .5f) * .36f - .30f * v), y};
                        },
                        depth, 2, 4);
                    lug(
                        a, t, tread,
                        [&](float u, float v) {
                            float y = s * w * lerpf(.56f, .99f, v);
                            return Vec2{phase + pitch * (.30f + (u - .5f) * lerpf(.40f, .52f, v) - .06f * v),
                                        y};
                        },
                        depth, 2, 3);
                    a.patch(3, 4, tread,
                            [&](float u, float v) {
                                float rise = .009f * (1 - .8f * v) * (1 - std::pow(std::abs(2 * u - 1), 6.f));
                                return t.load(phase + pitch * (.24f + (u - .5f) * lerpf(.52f, .38f, v)),
                                              s * (w * (1.0f + .02f * v) + rise), t.radius - .018f - .055f * v);
                            },
                            {});
                }
            Part r = a.as(wheel);
            float R = t.rim, out = w * .86f;
            r.lathe({}, Y,
                    {{R - .008f, -out},
                     {R + .008f, -out},
                     {R + .008f, -out + .01f},
                     {R - .01f, -out + .03f},
                     {R - .01f, out - .03f},
                     {R + .008f, out - .01f},
                     {R + .008f, out},
                     {R - .004f, out + .002f},
                     {R - .014f, out - .01f},
                     {R - .02f, out - .05f},
                     {R * .74f, out - .06f},
                     {R * .6f, out - .035f},
                     {R * .4f, out - .03f},
                     {R * .36f, out - .045f},
                     {0, out - .045f}},
                    black, 56);
            // Machined spoke faces between dark windows.
            for (int i = 0; i < 6; i++) {
                Part k = r.local(Mat4::rotation_y(kTwoPi * i / 6 + .2f));
                k.patch(10, 6, dark,
                        [&](float u, float v) {
                            float c = (u - .5f) * .62f * (1 - .15f * v), d = R * lerpf(.56f, .82f, v);
                            return Vec3{d * std::sin(c), out - .0305f - .022f * smoothstep(.1f, .7f, v),
                                        d * std::cos(c)};
                        },
                        {0, -1, 0});
                k.bar({R * .30f * std::sin(.52f), out - .026f, R * .30f * std::cos(.52f)},
                      {R * .87f * std::sin(.52f), out - .044f, R * .87f * std::cos(.52f)}, .026f, .014f, cast,
                      Y, .004f);
            }
            for (int i = 0; i < 4; i++) {
                float k = kTwoPi * (i + .5f) / 4;
                r.lathe({R * .37f * std::sin(k), out - .03f, R * .37f * std::cos(k)}, Y,
                        {{.011f, 0}, {.011f, .012f}, {.007f, .02f}, {0, .021f}}, steel, 6);
            }
            r.lathe({}, Y, {{.035f, out - .046f}, {.034f, out - .018f}, {.026f, out - .008f}, {0, out - .006f}},
                    plastic, 24);
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(p));
            float turn = front ? deg_to_rad(clampf(params.get_float("steer_deg", 9), -35, 35)) : 0;
            for (float s : sides)
                g.add(at({front ? kFront : kRear, s * (front ? .478f : .45f), kAxle}) *
                      Mat4::rotation_z(turn + (s < 0 ? kPi : 0)));
            asset.instances.push_back(std::move(g));
        }
    }

    void track() {
        CutoutVolume pad;
        pad.half_extents = {1.2f, .75f, .1f};
        pad.target_z = -.012f;
        pad.blend_width = 2.2f;
        pad.surface_material = mat_id(B::SierraSoil);
        asset.cutouts.push_back(pad);
        auto &h = asset.terrain_hint;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.slope_deg = 1.2f;
        h.relief_amplitude = .16f;
        h.grass_density = 1.3f;
        h.accent_radius = 4;
        h.preferred_target_z = .62f;
        h.preferred_camera_dist = 4;
        const auto &soil = asset.custom_materials.get(pad.surface_material);
        Vec3 rgb = soil.reflectance.to_linear_srgb();
        Vec4 base{rgb.x, rgb.y, rgb.z, soil.reflectance.nir_850nm()};
        Vec3 shift = Rng(seed.child("rut")).unit_sphere() * 13;
        const Vec2 lo{-1.75f, -1.0f}, hi{1.75f, 1.0f};
        auto rut = [&](Vec3 p) {
            float wander = .025f * gradient_noise(Vec3{p.x * 1.3f, 0, 0} + shift);
            float d = std::abs(std::abs(p.y) - .46f - wander);
            float ends = smoothstep(.02f, .5f, hi.x - std::abs(p.x) + .25f * gradient_noise(p * 3 + shift));
            return ends * (1 - smoothstep(.09f, .17f, d + .03f * gradient_noise(p * 7 + shift)));
        };
        apron(
            "Rutted dirt", ground, lo, hi, .0135f, pad.surface_material,
            [&](Vec3 p) {
                float n = fbm(p * 3 + shift, 4), r = rut(p);
                float k = 1 + .3f * n - .27f * r - .1f * wet;
                return Vec4{base.x * k, base.y * k, base.z * k, base.w * k};
            },
            [&](Vec3 p) {
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y}) +
                             .16f * gradient_noise(p * 2.3f + shift);
                float r = rut(p), side = std::abs(p.y) - .46f;
                // Lug prints: staggered chevrons pressed into the damp rut.
                float phase = (p.x + .35f * std::abs(side) + (side > 0 ? .06f : 0)) / .12f;
                float print = smoothstep(.12f, .3f, std::abs(phase - std::round(phase))) * r;
                float berm = bell((std::abs(side) - .16f) / .04f) * smoothstep(.05f, .5f, hi.x - std::abs(p.x));
                float z = -.012f * r + .010f * print + .013f * berm + .010f * fbm(p * 5 + shift, 3) +
                          .004f * gradient_noise(p * 40);
                float under = 0;
                for (float x : {kFront, kRear}) under = std::max(under, bell((p.x - x) / .1f) * r);
                z = lerpf(z, -.001f, under);
                return lerpf(-.05f, z, smoothstep(0, .42f, edge));
            },
            [&](Vec3 p) { return (.12f + .5f * wet) * rut(p); });
        stones(
            ground, lo, hi, 900, .004f, .026f, mat_id(B::SierraGranite),
            [&](Vec3 p) { return .5f - .4f * rut(p); }, 0);
        tufts(grass, lo, hi, 260, .15f, [&](Vec3 p) {
            return .75f * smoothstep(.62f, .92f, std::abs(p.y)) +
                   .3f * bell(p.y / .16f) * smoothstep(.9f, 1.5f, std::abs(p.x));
        });
    }

    void build() {
        shells();
        chassis();
        suspension();
        racks();
        optics();
        steering();
        wheels();
        track();
        for (auto &g : fasteners) asset.instances.push_back(std::move(g));
        settle(.36f, ground);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 335;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "utility_atv_quad";
    asset.category = "vehicle.utility";
    asset.meshes.reserve(32);
    Scene{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "utility_atv_quad", "vehicle.utility",
    "Four-wheel-drive utility quad with moulded fenders, tubular racks, brush guard and lugged tires", generate)
