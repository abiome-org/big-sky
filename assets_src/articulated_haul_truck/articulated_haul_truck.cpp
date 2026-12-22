#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Outline = std::vector<Vec2>;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec2 unit(Vec2 v) { return v / std::max(1e-9f, length(v)); }
Vec2 rightOf(Vec2 v) { return {v.y, -v.x}; }
float turn(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
float bell(float x) { return std::exp(-x * x); }

// Local +Z along n, local +X as close to `along` as possible.
Mat4 facing(Vec3 p, Vec3 n, Vec3 along) {
    n = normalize(n);
    Vec3 t = along - n * dot(along, n);
    t = length_sq(t) > 1e-8f ? normalize(t) : Basis::from_normal(n).tangent;
    return Mat4::from_basis(t, cross(n, t), n, p);
}

Outline fillet(const Outline& in, float radius, int steps = 4) {
    Outline out;
    for (size_t i = 0, n = in.size(); i < n; i++) {
        Vec2 p = in[i], a = in[(i + n - 1) % n] - p, b = in[(i + 1) % n] - p;
        float la = length(a), lb = length(b);
        a = unit(a), b = unit(b);
        float half = .5f * std::acos(clampf(dot(a, b), -1, 1));
        if (half > 1.54f) {
            out.push_back(p);
            continue;
        }
        float reach = std::min({radius / std::tan(half), .48f * la, .48f * lb});
        Vec2 c = p + unit(a + b) * (reach / std::cos(half));
        Vec2 u = p + a * reach - c, v = p + b * reach - c;
        float sweep = std::atan2(turn(u, v), dot(u, v));
        for (int k = 0; k <= steps; k++) {
            float t = sweep * k / steps, s = std::sin(t), q = std::cos(t);
            out.push_back(c + Vec2{u.x * q - u.y * s, u.x * s + u.y * q});
        }
    }
    return out;
}

std::vector<uint32_t> triangulate(const Outline& p) {
    std::vector<uint32_t> left(p.size()), out;
    for (uint32_t i = 0; i < p.size(); i++) left[i] = i;
    while (left.size() > 2) {
        size_t n = left.size(), best = 0;
        float score = -2;
        for (size_t i = 0; i < n; i++) {
            Vec2 a = p[left[(i + n - 1) % n]], b = p[left[i]], c = p[left[(i + 1) % n]];
            float area = turn(b - a, c - b);
            if (area < -1e-9f) continue;
            bool ear = true;
            for (size_t j = 2; ear && j + 1 < n; j++) {
                Vec2 q = p[left[(i + j) % n]];
                ear = turn(b - a, q - a) < 1e-9f || turn(c - b, q - b) < 1e-9f || turn(a - c, q - c) < 1e-9f;
            }
            // Clip the bluntest ear first so caps avoid needle triangles.
            float quality = area / (dot(b - a, b - a) + dot(c - b, c - b) + dot(a - c, a - c) + 1e-9f);
            if (ear && quality > score) score = quality, best = i;
        }
        size_t i = best;
        out.insert(out.end(), {left[(i + n - 1) % n], left[i], left[(i + 1) % n]});
        left.erase(left.begin() + i);
    }
    return out;
}

// Rounded polyline: straight pipe runs joined by tangent bends.
Path bends(const Path& in, float radius, int steps = 5) {
    Path out{in.front()};
    for (size_t i = 1; i + 1 < in.size(); i++) {
        Vec3 p = in[i], a = in[i - 1] - p, b = in[i + 1] - p;
        float reach = std::min({radius, .48f * length(a), .48f * length(b)});
        a = p + normalize(a) * reach, b = p + normalize(b) * reach;
        for (int k = 0; k <= steps; k++) {
            float t = float(k) / steps;
            out.push_back(lerp(lerp(a, p, t), lerp(p, b, t), t));
        }
    }
    out.push_back(in.back());
    return out;
}

// Merge vertices that agree in position, normal and finish.
void fuse(Mesh& m) {
    std::unordered_map<std::string, uint32_t> seen;
    std::vector<uint32_t> remap(m.positions.size(), ~0u);
    uint32_t count = 0;
    for (size_t i = 0; i < m.indices.size(); i++) {
        uint32_t v = m.indices[i];
        Vec3 p = m.positions[v], n = m.normals[v];
        std::array<int32_t, 7> key{int32_t(std::lround(p.x * 2e5f)), int32_t(std::lround(p.y * 2e5f)), int32_t(std::lround(p.z * 2e5f)),
                                   int32_t(std::lround(n.x * 60)), int32_t(std::lround(n.y * 60)), int32_t(std::lround(n.z * 60)),
                                   int32_t(m.face_materials[i / 3])};
        auto [it, fresh] = seen.try_emplace(std::string(reinterpret_cast<const char*>(key.data()), sizeof key), count);
        if (fresh) remap[count++] = v;
        m.indices[i] = it->second;
    }
    auto pack = [&](auto& list) {
        auto old = list;
        list.resize(count);
        for (uint32_t i = 0; i < count; i++) list[i] = old[remap[i]];
    };
    pack(m.positions), pack(m.normals), pack(m.tangents), pack(m.uvs), pack(m.attrs);
}

// Split long edges until none exceeds `limit`. The decision depends only on the
// edge, so neighbouring triangles stay watertight. Weathering is stored per vertex.
// Edges bordered only by slivers, such as bevel strips, tolerate longer spans.
void refine(Mesh& m, float limit) {
    geom_ops::ensure_attrs(m);
    fuse(m);
    for (int pass = 0; pass < 8; pass++) {
        std::unordered_map<uint64_t, uint32_t> cuts;
        std::unordered_map<uint64_t, float> span;
        auto key = [](uint32_t a, uint32_t b) { return uint64_t(std::min(a, b)) << 32 | std::max(a, b); };
        for (size_t f = 0; f < m.triangle_count(); f++) {
            const uint32_t* v = &m.indices[3 * f];
            Vec3 p = m.positions[v[0]], q = m.positions[v[1]], r = m.positions[v[2]];
            float base = std::max({length(q - p), length(r - q), length(p - r), 1e-9f});
            float height = length(cross(q - p, r - p)) / base;
            for (int k = 0; k < 3; k++) {
                float& h = span[key(v[k], v[(k + 1) % 3])];
                h = std::max(h, height);
            }
        }
        auto cut = [&](uint32_t a, uint32_t b) -> uint32_t {
            float allow = limit * (span[key(a, b)] < .022f ? 3.5f : 1);
            if (length_sq(m.positions[a] - m.positions[b]) <= allow * allow) return ~0u;
            auto [it, fresh] = cuts.try_emplace(key(a, b), m.positions.size());
            if (fresh) {
                m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
                m.normals.push_back(normalize(m.normals[a] + m.normals[b]));
                m.tangents.push_back(normalize(m.tangents[a] + m.tangents[b]));
                m.uvs.push_back((m.uvs[a] + m.uvs[b]) * .5f);
                m.attrs.push_back(m.attrs[a]);
            }
            return it->second;
        };
        std::vector<uint32_t> tris;
        std::vector<Mat> mats;
        std::vector<PartId> parts;
        for (size_t f = 0; f < m.triangle_count(); f++) {
            std::array<uint32_t, 3> v{m.indices[3 * f], m.indices[3 * f + 1], m.indices[3 * f + 2]}, e{};
            for (int k = 0; k < 3; k++) e[k] = cut(v[k], v[(k + 1) % 3]);
            auto add = [&](uint32_t a, uint32_t b, uint32_t c) {
                tris.insert(tris.end(), {a, b, c});
                mats.push_back(m.face_materials[f]);
                parts.push_back(m.face_parts[f]);
            };
            int split = (e[0] != ~0u) + (e[1] != ~0u) + (e[2] != ~0u);
            if (!split) add(v[0], v[1], v[2]);
            if (split == 3) {
                for (int k = 0; k < 3; k++) add(v[k], e[k], e[(k + 2) % 3]);
                add(e[0], e[1], e[2]);
            }
            for (int k = 0; k < 3 && split && split < 3; k++) {
                uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
                if (split == 1 && e[k] != ~0u) add(a, e[k], c), add(e[k], b, c);
                if (split == 2 && e[k] == ~0u) {
                    uint32_t p = e[(k + 1) % 3], q = e[(k + 2) % 3];
                    add(p, c, q), add(a, b, p), add(a, p, q);
                }
            }
        }
        m.indices = std::move(tris);
        m.face_materials = std::move(mats);
        m.face_parts = std::move(parts);
        if (cuts.empty()) break;
    }
}

struct Fasteners {
    std::vector<Mat4> steel, painted;
};

struct Assembly {
    Mesh& mesh;
    CurveSet& hoses;
    Fasteners& bolts;
    PartId part;
    Mat4 frame{};

    Assembly local(Mat4 xf) const { return {mesh, hoses, bolts, part, frame * xf}; }
    Assembly mirrored(float s) const { return local(Mat4::scale({1, s, 1})); }
    Assembly as(PartId id) const { return {mesh, hoses, bolts, id, frame}; }
    void add(const Mesh& m) const { geom_ops::append_mesh(mesh, m, frame); }

    // Folded plate of the given thickness following a polyline in (x, z).
    static Outline strip(const Outline& line, float thick) {
        Outline out = line;
        for (size_t i = line.size(); i-- > 0;) {
            Vec2 d = unit(line[std::min(i + 1, line.size() - 1)] - line[i ? i - 1 : 0]);
            out.push_back(line[i] + rightOf(d) * thick);
        }
        return out;
    }
    // Plate outline with a full-radius eye at p tapering to the edge a-b.
    static Outline lug(Vec2 p, float r, Vec2 a, Vec2 b) {
        Outline o{a, b};
        Vec2 back = unit((a + b) * .5f - p);
        float base = std::atan2(-back.y, -back.x), dir = turn(b - a, p - b) > 0 ? 1 : -1;
        for (int i = 0; i <= 12; i++) {
            float t = base + dir * (float(i) / 12 - .5f) * 3.5f;
            o.push_back(p + Vec2{std::cos(t), std::sin(t)} * r);
        }
        return o;
    }
    // Straight lever with an eye at each end.
    static Outline lever(Vec2 p, Vec2 q, float r) {
        Vec2 e = unit(q - p), m = rightOf(e);
        Outline o;
        for (int end = 0; end < 2; end++)
            for (int j = 0; j <= 8; j++) {
                float t = kPi * j / 8, s = end ? -1 : 1;
                o.push_back((end ? p : q) + (m * std::cos(t) + e * std::sin(t)) * (r * s));
            }
        return o;
    }
    // Interpolating curve through (x, z) stations.
    static Outline spline(const Outline& p, int steps = 5) {
        Outline out;
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec2 a = p[i ? i - 1 : 0], b = p[i], c = p[i + 1], d = p[std::min(i + 2, p.size() - 1)];
            for (int k = 0; k < steps; k++) {
                float t = float(k) / steps;
                out.push_back((b * 2 + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * (t * t) + (b * 3 - a - c * 3 + d) * (t * t * t)) * .5f);
            }
        }
        out.push_back(p.back());
        return out;
    }

    // Extrude an outline along local Z. Edge radii are stepped arcs whose normals
    // stay continuous; outline corners sharper than 40 degrees keep a hard edge.
    void prism(Outline p, float lo, float hi, Mat mat, float bevel = .006f, int steps = 2) const {
        if (lo > hi) std::swap(lo, hi);
        float area = 0;
        size_t n = p.size();
        for (size_t i = 0; i < n; i++) area += turn(p[i], p[(i + 1) % n]);
        if (area < 0) std::reverse(p.begin(), p.end());
        bevel = std::min(bevel, .49f * (hi - lo));
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto inset = [&](size_t i, float d) {
            Vec2 a = rightOf(unit(p[i] - p[(i + n - 1) % n])), b = rightOf(unit(p[(i + 1) % n] - p[i]));
            return p[i] - (a + b) * (d / std::max(.35f, 1 + dot(a, b)));
        };
        struct Ring {
            float z, in, out, up;
        };
        std::vector<Ring> rings;
        steps = bevel > 0 ? steps : 0;
        for (int end = 0; end < 2; end++)
            for (int k = 0; k <= steps; k++) {
                float t = steps ? kHalfPi * (end ? k : steps - k) / steps : 0, s = end ? 1 : -1;
                float c = std::cos(t), q = std::sin(t);
                rings.push_back({(end ? hi : lo) - s * bevel * (1 - q), bevel * (1 - c), c, s * q});
            }
        for (size_t i = 0; i < n; i++) {
            size_t j = (i + 1) % n;
            Vec2 edge = rightOf(unit(p[j] - p[i]));
            Vec2 before = rightOf(unit(p[i] - p[(i + n - 1) % n])), after = rightOf(unit(p[(j + 1) % n] - p[j]));
            Vec2 na = dot(edge, before) > .76f ? unit(edge + before) : edge;
            Vec2 nb = dot(edge, after) > .76f ? unit(edge + after) : edge;
            uint32_t base = m.positions.size();
            float run = length(p[j] - p[i]);
            for (size_t r = 0; r < rings.size(); r++) {
                auto q = rings[r];
                Vec2 a = inset(i, q.in), b = inset(j, q.in);
                m.positions.insert(m.positions.end(), {{a.x, a.y, q.z}, {b.x, b.y, q.z}});
                m.normals.insert(m.normals.end(), {normalize(Vec3{na.x * q.out, na.y * q.out, q.up}),
                                                   normalize(Vec3{nb.x * q.out, nb.y * q.out, q.up})});
                m.uvs.insert(m.uvs.end(), {{0, q.z}, {run, q.z}});
                if (!r) continue;
                uint32_t v = base + 2 * r;
                m.indices.insert(m.indices.end(), {v - 2, v - 1, v + 1, v - 2, v + 1, v});
            }
        }
        Outline rim(n);
        for (size_t i = 0; i < n; i++) rim[i] = inset(i, bevel);
        auto tris = triangulate(rim);
        for (float s : sides) {
            uint32_t base = m.positions.size();
            for (Vec2 q : rim) {
                m.positions.push_back({q.x, q.y, s < 0 ? lo : hi});
                m.normals.push_back(Z * s);
                m.uvs.push_back(q);
            }
            for (size_t i = 0; i < tris.size(); i += 3) {
                uint32_t a = tris[i], b = tris[i + 1], c = tris[i + 2];
                if (s < 0) std::swap(b, c);
                m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
            }
        }
        add(m);
    }
    // Outlines in (x, z), (x, y) and (y, z).
    void plate(const Outline& p, float y0, float y1, Mat mat, float bevel = .006f, int steps = 2) const {
        local(Mat4::from_basis(X, Z, Y, {})).prism(p, y0, y1, mat, bevel, steps);
    }
    void slab(const Outline& p, float z0, float z1, Mat mat, float bevel = .006f, int steps = 2) const {
        prism(p, z0, z1, mat, bevel, steps);
    }
    void frontal(const Outline& p, float x0, float x1, Mat mat, float bevel = .006f, int steps = 2) const {
        local(Mat4::from_basis(Y, Z, X, {})).prism(p, x0, x1, mat, bevel, steps);
    }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .005f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    // Soft-cornered block for castings, cushions and moulded covers.
    void pad(Vec3 p, Vec3 size, float radius, Mat mat) const {
        Vec3 h = size * .5f;
        radius = std::min({radius, .9f * h.x, .9f * h.y});
        local(at(p)).prism(fillet({{-h.x, -h.y}, {h.x, -h.y}, {h.x, h.y}, {-h.x, h.y}}, radius, 4), -h.z, h.z, mat,
                           std::min(radius, .9f * h.z), 3);
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 14, float tip = -1) const {
        auto b = Basis::from_normal(normalize(q - p));
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                m.uvs.push_back({float(i) / cols, float(j) / rows});
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        add(m);
    }
    void pipe(const Path& corners, float r, Mat mat, float bend = .08f, int n = 10) const {
        Path p = bends(corners, bend);
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        Vec3 axis{};
        for (size_t i = 0; i < p.size(); i++) {
            Vec3 dir = normalize(p[std::min(i + 1, p.size() - 1)] - p[i ? i - 1 : 0]);
            axis = i ? normalize(axis - dir * dot(axis, dir)) : Basis::from_normal(dir).tangent;
            Vec3 other = cross(dir, axis);
            for (int k = 0; k <= n; k++) {
                float t = kTwoPi * (k % n) / n;
                Vec3 d = axis * std::cos(t) + other * std::sin(t);
                m.positions.push_back(p[i] + d * r);
                m.normals.push_back(d);
                m.uvs.push_back({float(k) / n, float(i)});
                if (!i || k == n) continue;
                uint32_t v = m.positions.size() - 1, u = v - n - 1;
                m.indices.insert(m.indices.end(), {u, u + 1, v + 1, u, v + 1, v});
            }
        }
        add(m);
    }
    // Solid of revolution about local Y through (y, radius) stations.
    void turned(const Outline& profile, Mat mat, int n = 48) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (size_t j = 0; j + 1 < profile.size(); j++) {
            Vec2 a = profile[j], b = profile[j + 1], d = unit(b - a);
            uint32_t base = m.positions.size();
            for (int i = 0; i <= n; i++) {
                float t = kTwoPi * (i % n) / n;
                Vec3 r{std::sin(t), 0, std::cos(t)};
                m.positions.insert(m.positions.end(), {r * a.y + Y * a.x, r * b.y + Y * b.x});
                Vec3 normal = normalize(r * d.x - Y * d.y);
                m.normals.insert(m.normals.end(), {normal, normal});
                m.uvs.insert(m.uvs.end(), {{float(i) / n, 0}, {float(i) / n, 1}});
                if (i == n) continue;
                uint32_t v = base + 2 * i;
                m.indices.insert(m.indices.end(), {v, v + 2, v + 3, v, v + 3, v + 1});
            }
        }
        add(m);
    }
    void bolt(Vec3 p, Vec3 n, float size = .022f, bool painted = true) const {
        auto& list = painted ? bolts.painted : bolts.steel;
        float spin = hash_float(uint32_t(list.size())) * 2;
        list.push_back(frame * facing(p, n, {.3f, .8f, .5f}) * Mat4::rotation_z(spin) * Mat4::scale(size));
    }
    void boltRing(Vec3 p, Vec3 n, float radius, int count, float size = .022f, bool painted = true) const {
        auto f = facing(p, n, {.3f, .8f, .5f});
        for (int i = 0; i < count; i++) {
            float t = kTwoPi * i / count;
            bolt(f.transform_point({radius * std::cos(t), radius * std::sin(t), 0}), n, size, painted);
        }
    }
    void weld(Vec3 p, Vec3 q, Mat mat, float r = .007f) const { rod(p, q, r, mat, 6); }
    void hose(const Path& p, float r) const {
        Path fine;
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec3 a = p[i ? i - 1 : 0], b = p[i], c = p[i + 1], d = p[std::min(i + 2, p.size() - 1)];
            for (int k = 0; k < 7; k++) {
                float t = k / 7.f;
                fine.push_back(frame.transform_point(
                    (b * 2 + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * (t * t) + (b * 3 - a - c * 3 + d) * (t * t * t)) *
                    .5f));
            }
        }
        fine.push_back(frame.transform_point(p.back()));
        hoses.add_strand(fine, std::vector<float>(fine.size(), r), .3f * std::sin(41 * p.front().x + 17 * p.front().z));
    }
    // Louvred opening in the local XY plane, facing +Z.
    void louvre(float w, float h, int slats, Mat frameMat, Mat slat, Mat dark, float depth = .035f) const {
        box({0, 0, -depth}, {w, h, .006f}, dark, 0);
        float rim = .022f;
        for (float s : sides) {
            box({s * (w - rim) * .5f, 0, -.4f * depth}, {rim, h, depth * 1.2f}, frameMat, .004f);
            box({0, s * (h - rim) * .5f, -.4f * depth}, {w, rim, depth * 1.2f}, frameMat, .004f);
        }
        for (int i = 0; i < slats; i++) {
            float y = (float(i) + .5f) / slats * (h - 2 * rim) - h * .5f + rim;
            local(at({0, y, -.38f * depth}) * Mat4::rotation_x(.72f))
                .box({}, {w - 2 * rim, .86f * (h - 2 * rim) / slats, .004f}, slat, .0015f);
        }
    }
    // Cylinder from the barrel clevis p to the rod eye q. Pins run along `across`.
    void ram(Vec3 p, Vec3 q, float bore, float extended, Mat barrel, Mat chrome, Mat steel, Vec3 across = Y) const {
        Vec3 d = normalize(q - p), side = normalize(across - d * dot(across, d)), up = cross(side, d);
        float len = length(q - p), split = len * (1 - extended), r = bore * .56f;
        rod(p + d * bore * .6f, p + d * split, bore, barrel, 28);
        rod(p + d * (split - .05f), p + d * (split + .035f), bore * 1.1f, barrel, 28);
        rod(p + d * (split + .035f), p + d * (split + .055f), bore * .8f, steel, 24);
        rod(p + d * split, q - d * bore * .7f, r, chrome, 28);
        rod(p + d * bore * .55f, p + d * bore * .95f, bore * 1.07f, barrel, 28);
        for (Vec3 e : {p, q}) {
            rod(e - side * bore * .8f, e + side * bore * .8f, bore * .92f, e.x == p.x && e.z == p.z ? barrel : steel, 24);
            rod(e - side * bore * 1.25f, e + side * bore * 1.25f, bore * .5f, steel, 18);
        }
        for (int i = 0; i < 6; i++) {
            float t = kTwoPi * (i + .5f) / 6;
            bolt(p + d * (split + .035f) + (side * std::cos(t) + up * std::sin(t)) * bore * .94f, d, bore * .16f, false);
        }
        // Hard line feeding the rod-end port.
        Vec3 a = p + d * bore * 1.9f + up * bore * 1.18f, b = p + d * (split - .02f) + up * bore * 1.18f;
        pipe({a - up * bore * .35f, a, b, b - up * bore * .35f}, bore * .13f, steel, bore * .3f, 8);
        for (float t : {.3f, .72f}) {
            Vec3 c = lerp(p, p + d * split, t);
            rod(c - d * .014f, c + d * .014f, bore * 1.045f, steel, 28);
            box(c + up * bore * 1.18f, Vec3(bore * .34f), steel, .003f);
        }
    }
    void pin(Vec3 p, Vec3 axis, float r, float half, Mat boss, Mat steel) const {
        axis = normalize(axis);
        for (float s : sides) {
            rod(p + axis * s * (half - .025f), p + axis * s * half, r * 1.55f, boss, 28);
            rod(p + axis * s * half, p + axis * s * (half + .018f), r, steel, 24);
            Vec3 lock = p + axis * s * (half + .012f) + Basis::from_normal(axis).tangent * r * 1.15f;
            box(lock, {r * .8f, .016f, r * .8f}, steel, .003f);
            bolt(lock + axis * s * .008f, axis * s, .014f, false);
        }
    }
    void lamp(Vec3 p, Vec3 dir, float size, Mat shell, Mat reflector, Mat lens) const {
        auto a = local(facing(p, dir, std::abs(dir.z) > .9f ? X : cross(Z, dir)));
        a.pad({0, 0, -.035f}, {size * 1.25f, size, .07f}, .018f, shell);
        a.box({0, 0, .003f}, {size * 1.06f, size * .8f, .008f}, reflector, .002f);
        a.box({0, 0, .010f}, {size * 1.1f, size * .84f, .002f}, lens, 0);
        for (float s : sides) a.box({s * size * .28f, 0, .008f}, {.006f, size * .78f, .008f}, shell, 0);
        a.rod({0, -size * .7f, -.04f}, {0, -size * .45f, -.04f}, .012f, shell, 10);
    }
    void beacon(Vec3 p, Mat shell, Mat amber) const {
        auto a = local(at(p) * Mat4::rotation_x(kHalfPi));
        a.turned({{0, .062f}, {.03f, .062f}, {.034f, .055f}}, shell, 24);
        a.turned({{.034f, .054f}, {.1f, .05f}, {.125f, .038f}, {.134f, .018f}, {.135f, 0}}, amber, 24);
    }
    void mirror(Vec3 root, Vec3 head, Mat arm, Mat glass) const {
        pipe({root, {root.x, head.y, root.z + .02f}, head + Z * .17f}, .013f, arm, .05f, 8);
        pad(head, {.07f, .2f, .34f}, .03f, arm);
        box(head - X * .037f, {.003f, .17f, .3f}, glass, 0);
    }
    void grating(Vec3 p, float lx, float ly, Mat mat, float pitch = .035f) const {
        for (float s : sides) {
            box(p + Y * (s * ly * .5f), {lx, .006f, .034f}, mat, .001f);
            box(p + X * (s * lx * .5f), {.006f, ly, .034f}, mat, .001f);
        }
        for (float x = -lx * .5f + pitch; x < lx * .5f - .01f; x += pitch)
            box(p + X * x + Z * .004f, {.005f, ly, .024f}, mat, 0);
        for (float y = -ly * .5f + .09f; y < ly * .5f - .03f; y += .09f)
            box(p + Y * y + Z * .008f, {lx, .005f, .012f}, mat, 0);
    }
    // Stencilled fleet number in the local XY plane.
    void stencil(const std::string& text, float height, Mat ink) const {
        static const std::unordered_map<char, std::vector<Outline>> font{
            {'0', {{{0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 6}, {3, 7}, {1, 7}, {0, 6}, {0, 1}}}},
            {'1', {{{1, 6}, {2, 7}, {2, 0}}}},
            {'2', {{{0, 6}, {1, 7}, {3, 7}, {4, 6}, {4, 4.5}, {0, 0}, {4, 0}}}},
            {'3', {{{0, 6}, {1, 7}, {3, 7}, {4, 6}, {4, 4.5}, {3, 3.7}, {1.5, 3.7}}, {{3, 3.7}, {4, 2.8}, {4, 1}, {3, 0}, {1, 0}, {0, 1}}}},
            {'4', {{{3, 0}, {3, 7}, {0, 2.4}, {4.2, 2.4}}}},
            {'6', {{{4, 6}, {3, 7}, {1, 7}, {0, 6}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 3}, {3, 4}, {0, 4}}}},
            {'7', {{{0, 7}, {4, 7}, {1.4, 0}}}},
            {'8', {{{1, 3.7}, {0, 4.6}, {0, 6}, {1, 7}, {3, 7}, {4, 6}, {4, 4.6}, {3, 3.7}, {1, 3.7}, {0, 2.8}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 2.8}, {3, 3.7}}}},
            {'A', {{{0, 0}, {2, 7}, {4, 0}}, {{.8, 2.2}, {3.2, 2.2}}}},
            {'D', {{{0, 0}, {0, 7}, {2.6, 7}, {4, 5.6}, {4, 1.4}, {2.6, 0}, {0, 0}}}},
            {'E', {{{4, 7}, {0, 7}, {0, 0}, {4, 0}}, {{0, 3.6}, {3.2, 3.6}}}},
            {'G', {{{4, 6}, {3, 7}, {1, 7}, {0, 6}, {0, 1}, {1, 0}, {3, 0}, {4, 1}, {4, 3.2}, {2.2, 3.2}}}},
            {'L', {{{0, 7}, {0, 0}, {3.6, 0}}}},
            {'X', {{{0, 0}, {4, 7}}, {{0, 7}, {4, 0}}}}};
        float k = height / 7, x = -(text.size() * 5.6f - 1.6f) * .5f;
        for (char c : text) {
            if (auto it = font.find(c); it != font.end())
                for (auto& line : it->second)
                    for (size_t i = 1; i < line.size(); i++) {
                        Vec2 a = line[i - 1], b = line[i], d = unit(b - a) * .55f, s = rightOf(d);
                        a = a - d * .75f, b = b + d * .75f;
                        Outline q{a + s, b + s, b - s, a - s};
                        for (Vec2& v : q) v = (v + Vec2{x, -3.5f}) * k;
                        prism(q, 0, .0016f + .0001f * i, ink, 0);
                    }
            x += 5.6f;
        }
    }
};

struct Machine {
    static Vec3 v3(Vec2 p, float y = 0) { return {p.x, y, p.y}; }

    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.35f * env.age + .65f * env.weathering), wet = saturate(env.moisture),
          burn = saturate(env.burn_severity), snow = saturate(env.snow_load);

    // How dust, abrasion and soot act on each finish.
    struct Response {
        float dust = 1, chip = 0;
    };
    std::vector<Response> response{};
    std::vector<float> detail{}; // Refinement length per mesh; zero leaves it alone.
    std::function<float(Vec3)> scour{}; // Bare metal polished by digging, 0 to 1
    CurveSet hoses = tubing();
    Fasteners bolts{};

    static CurveSet tubing() {
        CurveSet set;
        set.name = "Flexible hydraulic hoses";
        set.type = CurveSet::CurveType::RoundBSpline;
        return set;
    }

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal, float coat, Response r) {
        auto m = asset.custom_materials.get(metal > 0 ? mat_id(B::GalvanizedSteel) : mat_id(B::DarkInterior));
        m.name = name;
        // Fine metal grain also carries the hand-sized tonal variation of aged coatings.
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 95;
        m.bump_strength = .012f;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = lerp(rgb, soil, .5f);
        m.roughness = rough;
        m.roughness_variation = .08f;
        m.moisture_darkening = .16f;
        m.metallic = metal * (1 - burn);
        m.anisotropy = 0;
        m.coat_weight = coat * (1 - .5f * wear) * (1 - burn);
        m.coat_roughness = .2f + .2f * wear;
        m.density_kg_m3 = metal > 0 ? 7850 : 1400;
        m.thermal_emissivity = metal > .7f ? .35f : .92f;
        Mat id = asset.custom_materials.register_material(m);
        response.resize(id + 1);
        response[id] = r;
        return id;
    }
    Mat clear(const char* name, float tint) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.84f, .93f, .91f} * tint * (1 - .7f * burn), .52f * tint);
        Mat id = asset.custom_materials.register_material(m);
        response.resize(id + 1);
        response[id] = {0, 0};
        return id;
    }
    Vec3 livery() const {
        auto name = params.get_string("color", "yellow");
        if (name == "orange") return {.56f, .135f, .018f};
        if (name == "green") return {.035f, .16f, .042f};
        if (name == "white") return {.62f, .62f, .59f};
        return {.60f, .265f, .008f};
    }

    Vec3 soil = Vec3{.205f, .148f, .096f} * (1 - .52f * wet);
    Mat paint = finish("machine_enamel", livery(), .60f, .46f, 0, .36f, {1, 1});
    Mat dark = finish("charcoal_enamel", {.021f, .022f, .023f}, .04f, .5f, 0, .25f, {1, 1});
    Mat plastic = finish("moulded_polymer", {.014f, .014f, .015f}, .035f, .62f, 0, 0, {.8f, 0});
    Mat black = finish("shadow_gap", {.004f, .004f, .004f}, .006f, .95f, 0, 0, {.25f, 0});
    Mat iron = finish("abraded_steel", {.30f, .285f, .265f}, .33f, .38f, .82f, 0, {.8f, 0});
    Mat scoured = finish("soil_polished_steel", {.27f, .25f, .225f}, .3f, .52f, .5f, 0, {.8f, 0});
    Mat cast = finish("oxidised_casting", {.082f, .058f, .042f}, .13f, .68f, .35f, 0, {1.1f, 0});
    Mat chrome = finish("hard_chrome", {.62f, .635f, .65f}, .66f, .13f, .97f, 0, {.12f, 0});
    Mat zinc = finish("zinc_plate", {.34f, .335f, .31f}, .36f, .42f, .7f, 0, {.7f, 0});
    Mat rubber = finish("hose_rubber", {.017f, .016f, .016f}, .04f, .7f, 0, 0, {.6f, 0});
    Mat white = finish("vinyl_white", {.61f, .61f, .58f}, .62f, .45f, 0, .2f, {.8f, 0});
    Mat red = finish("reflector_red", {.36f, .012f, .010f}, .4f, .3f, 0, .6f, {.6f, 0});
    Mat amber = finish("beacon_amber", {.62f, .19f, .012f}, .5f, .24f, 0, .7f, {.35f, 0});
    Mat fabric = finish("seat_vinyl", {.035f, .034f, .034f}, .15f, .72f, 0, 0, {.6f, 0});
    Mat caked = finish("caked_soil", soil, .25f, .93f, 0, 0, {0, 0});
    Mat glass = clear("tinted_cab_glass", .82f);
    Mat lens = clear("lamp_lens", .98f);

    PartId body = asset.register_part("Painted bodywork", "vehicle.body");
    PartId frame = asset.register_part("Structural frame", "vehicle.chassis");
    PartId cabin = asset.register_part("Operator station", "vehicle.interior");
    PartId glazing = asset.register_part("Cab glazing", "vehicle.glass");
    PartId tool = asset.register_part("Work equipment", "vehicle.implement");
    PartId hydraulics = asset.register_part("Hydraulic cylinders and lines", "vehicle.hydraulics");
    PartId running = asset.register_part("Running gear", "vehicle.wheel");
    PartId access = asset.register_part("Steps, rails and lighting", "vehicle.trim");
    PartId ground = asset.register_part("Compacted work surface", "ground.gravel");

    Assembly group(const char* name, PartId part, float refineTo = .11f) {
        asset.meshes.reserve(48); // Assemblies keep references to their mesh.
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        detail.push_back(refineTo);
        return {m, hoses, bolts, part};
    }

    // --- Operator station ---------------------------------------------------
    // Floor and roof corners run front-left, rear-left, rear-right, front-right.
    struct Cab {
        std::array<Vec3, 4> lo, hi;
        std::array<float, 4> belt{.08f, .3f, .3f, .08f}; // Solid height: left, rear, right, front
        float door = .62f;                                // Door share of each side, from the front
        float overhang = .07f, roof = .13f;
        bool wheel = false;                               // Steering wheel instead of joysticks only
        Mat shell = 0;
    };

    // Planar panel with a rounded opening. Corners start lower-left seen from outside.
    void panel(Assembly a, std::array<Vec3, 4> c, float border, Mat shell, Mat infill, float radius = .07f) {
        Vec3 o = c[0], u = normalize(c[1] - c[0]), n = normalize(cross(u, c[3] - c[0])), v = cross(n, u);
        auto f = a.local(Mat4::from_basis(u, v, n, o));
        Outline outer, inner;
        for (Vec3 p : c) outer.push_back({dot(p - o, u), dot(p - o, v)});
        for (int i = 0; i < 4; i++) {
            Vec2 p = outer[i], e = unit(p - outer[(i + 3) % 4]), g = unit(outer[(i + 1) % 4] - p);
            Vec2 l = rightOf(e), r = rightOf(g);
            inner.push_back(p - (l + r) * (border / (1 + dot(l, r))));
        }
        constexpr int steps = 6;
        Outline hole = fillet(inner, radius, steps), rim;
        for (int i = 0; i < 4; i++) {
            Vec2 e = unit(outer[i] - outer[(i + 3) % 4]), g = unit(outer[(i + 1) % 4] - outer[i]);
            Vec2 p = outer[i];
            Vec2 in = p + e * dot(hole[i * (steps + 1)] - p, e), out = p + g * dot(hole[i * (steps + 1) + steps] - p, g);
            for (int k = 0; k <= steps; k++) {
                float t = 2.f * k / steps;
                rim.push_back(t < 1 ? in + (p - in) * t : p + (out - p) * (t - 1));
            }
        }
        int count = rim.size();
        auto ring = [&](Mat mat, const Outline& p, float zp, const Outline& q, float zq) {
            f.patch(count, 1, mat, [&](float s, float t) {
                int i = int(std::lround(s * count)) % count;
                Vec2 w = t < .5f ? p[i] : q[i];
                return Vec3{w.x, w.y, t < .5f ? zp : zq};
            });
        };
        auto shrink = [&](float d) {
            Outline s = hole;
            for (int i = 0; i < count; i++) {
                Vec2 e = unit(hole[(i + 1) % count] - hole[(i + count - 1) % count]);
                s[i] = hole[i] - rightOf(e) * d;
            }
            return s;
        };
        Outline seal = shrink(.014f);
        ring(shell, rim, 0, hole, .004f);
        ring(shell, hole, .004f, hole, -.006f);
        ring(rubber, hole, -.004f, seal, -.008f);
        ring(plastic, seal, -.02f, rim, -.045f);
        auto tris = triangulate(seal);
        Mesh m;
        m.default_material = infill;
        m.default_part = infill == glass ? glazing : a.part;
        for (Vec2 q : seal) m.positions.push_back({q.x, q.y, -.01f});
        m.indices = tris;
        f.add(m);
    }

    void operatorStation(const Cab& c) {
        auto a = group("Operator cab shell", body, .07f), in = group("Seat, console and controls", cabin, 0);
        auto face = [&](int k, float u, float v) {
            int j = (k + 1) % 4;
            return lerp(lerp(c.lo[k], c.lo[j], u), lerp(c.hi[k], c.hi[j], u), v);
        };
        auto bay = [&](int k, float u0, float u1, float v0, float v1, Mat fill) {
            panel(a, {face(k, u0, v0), face(k, u1, v0), face(k, u1, v1), face(k, u0, v1)},
                  fill == glass ? .045f : .028f, c.shell, fill, fill == glass ? .07f : .03f);
        };
        for (int k = 0; k < 4; k++) {
            float b = c.belt[k];
            // Side bays split at the door pillar; the left side leads with the door.
            std::vector<float> cuts{0, 1};
            if (k == 0) cuts = {0, c.door, 1};
            if (k == 2) cuts = {0, 1 - c.door, 1};
            for (size_t i = 1; i < cuts.size(); i++) {
                if (b > 0) bay(k, cuts[i - 1], cuts[i], 0, b, c.shell);
                bay(k, cuts[i - 1], cuts[i], b, 1, glass);
            }
            a.rod(c.lo[k], c.hi[k], .036f, c.shell, 14);
            a.rod(c.lo[k], c.lo[(k + 1) % 4], .03f, dark, 12);
        }
        // Moulded roof with drip edge, vents and a rounded crown.
        Outline plan;
        Vec3 mid = (c.hi[0] + c.hi[1] + c.hi[2] + c.hi[3]) * .25f;
        for (Vec3 p : c.hi) plan.push_back({p.x + std::copysign(c.overhang, p.x - mid.x), p.y + std::copysign(c.overhang, p.y - mid.y)});
        plan = fillet(plan, .13f, 6);
        a.slab(plan, mid.z - .015f, mid.z + c.roof, c.shell, .05f, 4);
        Vec3 span = c.hi[0] - c.hi[2];
        a.pad({mid.x - .08f * span.x, mid.y, mid.z + c.roof}, {span.x * .62f, span.y * .66f, .05f}, .024f, c.shell);
        a.local(at({mid.x - .14f * span.x, mid.y, mid.z + c.roof + .027f}))
            .louvre(span.x * .3f, span.y * .42f, 9, plastic, plastic, black, .02f);
        in.box(mid - Z * .035f, {span.x * .92f, span.y * .92f, .03f}, plastic, .01f);

        Vec3 base = (c.lo[0] + c.lo[1] + c.lo[2] + c.lo[3]) * .25f, size = c.lo[0] - c.lo[2];
        float floor = base.z + .02f;
        in.box({base.x, base.y, floor - .03f}, {size.x * .97f, size.y * .97f, .07f}, plastic);
        float sx = base.x - .16f * size.x, sy = base.y;
        in.pad({sx, sy, floor + .14f}, {.42f, .42f, .24f}, .05f, plastic);
        in.pad({sx, sy, floor + .37f}, {.5f, .5f, .13f}, .06f, fabric);
        auto back = in.local(at({sx - .25f, sy, floor + .43f}) * Mat4::rotation_y(-.16f));
        back.pad({0, 0, .31f}, {.12f, .47f, .6f}, .05f, fabric);
        back.pad({0, 0, .69f}, {.09f, .27f, .17f}, .04f, fabric);
        for (float s : sides) {
            back.pad({.035f, s * .2f, .3f}, {.1f, .08f, .5f}, .035f, fabric);
            in.pad({sx + .06f, sy + s * .34f, floor + .42f}, {.5f, .15f, .19f}, .04f, plastic);
            in.pad({sx - .08f, sy + s * .32f, floor + .58f}, {.3f, .09f, .05f}, .02f, fabric);
            Vec3 j{sx + .25f, sy + s * .34f, floor + .52f};
            in.rod(j, j + Vec3{.015f, 0, .1f}, .014f, plastic, 10);
            in.pad(j + Vec3{.02f, 0, .15f}, {.045f, .045f, .11f}, .02f, plastic);
            in.pad({base.x + .3f * size.x, sy + s * .11f, floor + .06f}, {.16f, .11f, .03f}, .01f, iron);
        }
        Vec3 screen{base.x + .37f * size.x, base.y - .36f * size.y, floor + .78f};
        in.rod({screen.x, screen.y, floor}, screen, .018f, plastic, 10);
        in.pad(screen, {.05f, .25f, .19f}, .02f, plastic);
        if (c.wheel) {
            Vec3 hub{sx + .56f, sy, floor + .74f};
            in.pad({hub.x + .17f, sy, floor + .36f}, {.2f, .3f, .72f}, .05f, plastic);
            auto w = in.local(at(hub) * Mat4::rotation_y(-.6f));
            Path rim;
            for (int i = 0; i <= 28; i++) rim.push_back({.2f * std::cos(kTwoPi * i / 28), .2f * std::sin(kTwoPi * i / 28), 0});
            w.pipe(rim, .015f, plastic, .001f, 8);
            for (int i = 0; i < 3; i++) w.rod({}, {.2f * std::cos(2.094f * i), .2f * std::sin(2.094f * i), 0}, .011f, plastic, 8);
            w.pad({0, 0, .01f}, {.1f, .1f, .05f}, .03f, plastic);
        }
        // Grab handle, latch, hinges and wiper give the door its working hardware.
        auto t = a.as(access);
        Vec3 out = normalize(cross(c.lo[1] - c.lo[0], Z)) * -1.f;
        if (out.y < 0) out = -out;
        Vec3 g0 = face(0, c.door + .05f, .34f), g1 = face(0, c.door + .05f, .72f);
        t.pipe({g0, g0 + out * .07f, g1 + out * .07f, g1}, .013f, dark, .03f, 8);
        t.pad(face(0, c.door - .05f, .4f) + out * .015f, {.12f, .035f, .055f}, .014f, plastic);
        for (float v : {.2f, .84f}) t.box(face(0, .02f, v) + out * .02f, {.07f, .04f, .1f}, dark, .008f);
        Vec3 f = normalize(cross(c.lo[0] - c.lo[3], c.hi[3] - c.lo[3]));
        if (f.x < 0) f = -f;
        Vec3 pivot = face(3, .5f, c.belt[3] + .02f) + f * .02f, blade0 = face(3, .24f, .3f) + f * .012f,
             blade1 = face(3, .34f, .74f) + f * .012f;
        t.rod(pivot, lerp(blade0, blade1, .5f) + f * .012f, .007f, plastic, 6);
        t.rod(blade0, blade1, .009f, plastic, 6);
    }

    // --- Pneumatic earthmover tyre and rim -----------------------------------
    struct Tire {
        float radius, width, rim;
        int lugs;         // Per side
        float tread;      // Lug height
        float lug;        // Lug width as a fraction of the pitch
        float skew;       // Circumferential sweep from centre to shoulder, metres
        float reach;      // Drop of the shoulder lug down the sidewall
        float sink = .012f;
    };

    uint32_t wheel(const Tire& t) {
        Mat side = finish("tyre_sidewall", {.021f, .020f, .0195f}, .045f, .82f, 0, 0, {.72f, 0});
        Mat crown = finish("tyre_lug_face", {.030f, .029f, .028f}, .055f, .78f, 0, 0, {.42f, 0});
        Prototype proto;
        proto.name = "Earthmover wheel";
        Assembly a{proto.meshes.emplace_back(), hoses, bolts, running};
        float w = t.width * .5f, base = t.radius - t.tread, axle = t.radius - t.sink;
        Outline section{{0, base}, {.5f * w, base - .004f}, {.8f * w, base - .018f}, {.93f * w, base - .05f},
                        {.985f * w, base - .12f}, {1.0f * w, (base + t.rim) * .5f}, {.975f * w, t.rim + .1f},
                        {.9f * w, t.rim + .035f}, {.84f * w, t.rim + .01f}};
        auto profile = [&](float s) {
            float k = clampf(s, 0, 1) * (section.size() - 1);
            int i = std::min(int(k), int(section.size()) - 2);
            Vec2 p0 = section[std::max(0, i - 1)], p1 = section[i], p2 = section[i + 1],
                 p3 = section[std::min(i + 2, int(section.size()) - 1)];
            float u = k - i;
            return (p1 * 2 + (p2 - p0) * u + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * (u * u) +
                    (p1 * 3 - p0 - p2 * 3 + p3) * (u * u * u)) * .5f;
        };
        // The contact patch flattens and the lower sidewall bulges under load.
        auto loaded = [&](float angle, float y, float r) {
            Vec3 p{r * std::sin(angle), y, r * std::cos(angle)};
            p.y *= 1 + .06f * bell((p.z + axle * .86f) / (.2f * axle));
            p.z = std::max(p.z, -axle);
            return p;
        };
        for (float s : sides)
            a.patch(112, 26, side, [&](float u, float v) {
                Vec2 p = profile(v);
                return loaded(u * kTwoPi * -s, s * p.x, p.y);
            });
        // Moulded sidewall ribs and lettering band.
        for (float s : sides) {
            for (float k : {.60f, .66f, .80f, .84f})
                a.patch(96, 2, side, [&](float u, float v) {
                    Vec2 p = profile(k + .012f * (v - .5f));
                    return loaded(u * kTwoPi * -s, s * (p.x + .007f * std::sin(kPi * v)), p.y);
                });
            for (int i = 0; i < 40; i++) {
                if (i % 20 > 11) continue;
                a.patch(4, 3, side, [&](float u, float v) {
                    Vec2 p = profile(.70f + .06f * v);
                    float bump = .006f * std::min({1.f, 6 * u * (1 - u), 6 * v * (1 - v)});
                    return loaded(-s * (i + .82f * u) * kTwoPi / 40, s * (p.x + bump), p.y);
                });
            }
        }
        float pitch = kTwoPi / t.lugs;
        int rows = 9;
        float stop = .28f + t.reach;
        for (float s : sides)
            for (int i = 0; i < t.lugs; i++) {
                float start = pitch * (i + (s > 0 ? .5f : 0));
                // Cross-section columns: base, chamfer, crown, chamfer, base.
                auto lug = [&](float u, float v) {
                    constexpr float across[]{-.60f, -.5f, -.44f, .44f, .5f, .60f}, rise[]{-.1f, .9f, 1, 1, .9f, -.1f};
                    int c = int(std::lround(u * 5));
                    float k = lerpf(-.03f, stop, std::min(1.f, v)), slope = v * v;
                    Vec2 p = profile(std::max(0.f, k)), q = profile(std::max(0.f, k) + .01f);
                    Vec2 n = unit(Vec2{-(q.y - p.y), q.x - p.x});
                    if (n.y < 0 && k < .3f) n = {0, 1};
                    float h = t.tread * rise[c] * (1 - .35f * smoothstep(.3f, .6f, k)) ;
                    float y = p.x + (k < 0 ? k * w * 4 : 0);
                    float angle = start + t.skew * slope / t.radius + across[c] * t.lug * pitch * (1 + .16f * slope);
                    return loaded(angle, s * (y + n.x * h), p.y + n.y * h);
                };
                a.patch(1, rows, side, [&](float u, float v) { return lug(u * .2f, v); }, s > 0);
                a.patch(3, rows, crown, [&](float u, float v) { return lug(.2f + u * .6f, v); }, s > 0);
                a.patch(1, rows, side, [&](float u, float v) { return lug(.8f + u * .2f, v); }, s > 0);
                for (float end : {0.f, 1.f}) {
                    Mesh cap;
                    cap.default_material = side;
                    cap.default_part = running;
                    for (int c = 0; c < 6; c++) cap.positions.push_back(lug(c / 5.f, end));
                    cap.indices = {0, 1, 4, 0, 4, 5, 1, 2, 3, 1, 3, 4};
                    a.add(cap);
                }
            }
        // Three-piece rim: flange, lock ring, dished disc and planetary hub.
        float r = t.rim, face = .12f * w;
        a.turned({{.84f * w, r + .012f}, {.9f * w, r + .03f}, {.93f * w, r + .03f}, {.94f * w, r + .012f}, {.9f * w, r - .004f},
                  {.86f * w, r - .012f}, {.84f * w, r - .03f}, {face + .05f, r - .045f}, {face, r - .075f}, {face - .012f, r - .12f},
                  {face - .012f, r * .56f}}, paint, 72);
        a.turned({{.875f * w, r - .004f}, {.89f * w, r - .001f}, {.89f * w, r - .012f}}, iron, 72);
        a.turned({{-.9f * w, r - .06f}, {-.93f * w, r + .012f}, {-.9f * w, r + .03f}, {-.84f * w, r + .012f}}, paint, 48);
        a.turned({{face - .03f, .2f}, {-.9f * w, r - .06f}}, dark, 48);
        float hub = r * .6f, nose = face + .46f * w;
        a.turned({{face - .012f, hub}, {face + .02f, hub}, {face + .026f, hub * .97f}, {face + .026f, hub * .72f}, {nose - .05f, hub * .66f},
                  {nose - .02f, hub * .62f}, {nose - .006f, hub * .55f}, {nose, hub * .3f}, {nose, 0}}, paint, 56);
        Fasteners studs;
        Assembly n{a.mesh, hoses, studs, running};
        n.boltRing(Y * (face + .026f), Y, hub * .85f, 20, .03f, false);
        n.boltRing(Y * (nose - .003f), Y, hub * .42f, 8, .017f, false);
        for (auto& xf : studs.steel) {
            auto s = a.local(xf);
            s.rod({}, Z * .22f, .95f, zinc, 12), s.rod(Z * .22f, Z * 1.15f, .8f, zinc, 6), s.rod({}, Z * 1.7f, .42f, zinc, 8);
        }
        a.rod(Vec3{.72f * r, face + .01f, 0}, Vec3{.8f * r, face + .09f, 0}, .008f, zinc, 8);
        return asset.add_prototype(std::move(proto));
    }

    // --- Crawler track -------------------------------------------------------

    // --- Ground contact ------------------------------------------------------
    template <class F> void workSurface(Vec2 lo, Vec2 hi, F relief) {
        auto& hint = asset.terrain_hint;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = hint.ground_material;
        hint.accent_radius = 9; // Widens the grass and pebble scatter past the pad.
        hint.slope_deg = 1.2f;
        hint.relief_amplitude = .22f;
        hint.grass_density = .5f;
        hint.patch_radius = 30;
        CutoutVolume pad;
        pad.center = {(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, 0};
        pad.half_extents = {(hi.x - lo.x) * .5f + .8f, (hi.y - lo.y) * .5f + .8f, .2f};
        pad.target_z = -.03f;
        pad.blend_width = 5;
        pad.surface_material = hint.ground_material;
        asset.cutouts.push_back(pad);

        lo.y -= .35f, hi.y += .35f; // Room for the graded margin to feather out
        Vec3 offset = Rng(seed.child("ground")).unit_sphere() * 23;
        auto a = group("Rutted gravel and compacted fines", ground, 0);
        int nx = int((hi.x - lo.x) / .05f), ny = int((hi.y - lo.y) / .05f);
        auto edge = [&](Vec3 p) {
            float d = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
            return smoothstep(0, .85f, d + .5f * gradient_noise(p * .9f + offset) + .14f * gradient_noise(p * 3.1f + offset) - .12f);
        };
        auto height = [&](float x, float y) {
            Vec3 p{x, y, 0};
            float lumps = .016f * fbm(p * 1.7f + offset, 4) + .008f * gradient_noise(p * 11 + offset);
            // Tracks were partly graded out, so ruts die away before the patch margin.
            float worn = smoothstep(.1f, 1.1f, std::min(x - lo.x, hi.x - x) + .5f * gradient_noise(p * 1.9f + offset));
            return lerpf(-.052f, lumps * .8f - .006f + relief(x, y) * worn, edge(p));
        };
        a.patch(nx, ny, hint.ground_material, [&](float u, float v) {
            float x = lerpf(lo.x, hi.x, u), y = lerpf(lo.y, hi.y, v);
            return Vec3{x, y, height(x, y)};
        });
        // Dried crust is paler than the compacted, traffic-darkened wheel lines.
        for (size_t i = 0; i < a.mesh.positions.size(); i++) {
            Vec3 p = a.mesh.positions[i];
            a.mesh.attrs[i].color_jitter = clampf(.55f * gradient_noise(p * 1.4f + offset) + .4f * gradient_noise(p * 9) + 9 * relief(p.x, p.y), -1, 1) * edge(p);
        }
        std::array<InstanceGroup, 4> stones;
        for (int i = 0; i < 4; i++) {
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.material = i < 2 ? mat_id(B::GravelRoad) : mat_id(B::SierraSoil);
            o.part = ground;
            Prototype p;
            p.name = i < 2 ? "Crushed stone" : "Soil clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i].prototype_index = asset.add_prototype(std::move(p));
        }
        int count = int((hi.x - lo.x) * (hi.y - lo.y) * 42);
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("scatter", i));
            float u = rng.uniform(), v = rng.uniform(), pick = rng.uniform(), k = rng.uniform();
            Vec3 p{lerpf(lo.x + .1f, hi.x - .1f, u), lerpf(lo.y + .1f, hi.y - .1f, v), 0};
            if (edge(p) < .3f) continue;
            float size = .006f + .042f * std::pow(k, 4.f);
            float yaw = rng.range(0, kTwoPi), flat = rng.range(.45f, .85f), tone = rng.range(.55f, 1.25f);
            p.z = height(p.x, p.y) + size * .15f;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.moisture = .3f * wet;
            stones[pick < .72f ? i % 2 : 2 + i % 2].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * flat}), st);
        }
        for (auto& g : stones)
            if (g.count()) asset.instances.push_back(std::move(g));
    }

    // --- Weathering ------------------------------------------------------------
    // Recolour a refined mesh from its baked exposure: dust settles on ledges and
    // in crevices, splash fades with height, edges chip and runoff leaves streaks.
    void weather(Mesh& m, bool prototype, Vec3 offset) {
        std::vector<Mat> owner(m.positions.size());
        for (size_t f = 0; f < m.triangle_count(); f++)
            for (int k = 0; k < 3; k++) owner[m.indices[3 * f + k]] = m.face_materials[f];
        std::vector<float> cover(m.positions.size()), polish(m.positions.size());
        m.vertex_albedo.resize(m.positions.size());
        Vec3 bare{.12f, .085f, .062f}, grease{.018f, .015f, .013f};
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i] + offset, n = m.normals[i];
            auto& a = m.attrs[i];
            auto r = owner[i] < response.size() ? response[owner[i]] : Response{0, 0};
            auto& mat = asset.custom_materials.get(owner[i]);
            Vec3 rgb = mat.reflectance.to_linear_srgb();
            float nir = mat.reflectance.nir_850nm(), h = std::max(0.f, m.positions[i].z);
            float coarse = fbm(p * 1.9f, 4), fine = fbm(p * 11, 3), crevice = 1 - a.ao;
            float dust;
            if (prototype) {
                h = 1;
                dust = wear * (.16f + .95f * crevice + .5f * coarse + .55f * fine);
            } else {
                float low = std::exp(-h * 1.25f), up = smoothstep(.35f, .95f, n.z);
                dust = wear * (.03f + .72f * low + .3f * up * a.sky_exposure + .5f * crevice * (.25f + std::exp(-h * .6f)) +
                               (.22f + .6f * low) * (coarse + .7f * fine));
                float run = smoothstep(.12f, .5f, gradient_noise(p * Vec3{13, 13, .9f}) + .2f * fine);
                dust += wear * .2f * run * a.drip_factor * (1 - std::abs(n.z));
            }
            dust = saturate(dust) * r.dust * (1 - .35f * wet);
            if (r.chip > 0) {
                // Sun-faded enamel, oily seams, then bare steel along proud edges.
                rgb = lerp(rgb, Vec3(luminance(rgb)) * .4f + rgb * .7f, .14f * wear * a.sky_exposure);
                rgb = lerp(rgb, grease, .55f * wear * smoothstep(.55f, .95f, crevice + .3f * coarse));
                float chip = smoothstep(.34f, .5f, fine * 1.5f + 1.2f * std::max(0.f, a.curvature) + .22f * std::exp(-h) - .17f);
                rgb = lerp(rgb, bare, .75f * wear * chip * r.chip);
            }
            if (scour && !prototype && r.chip > 0) {
                float t = scour(m.positions[i]);
                t = polish[i] = smoothstep(.35f, .65f, t + .5f * coarse + .35f * fine - .1f);
                rgb = lerp(rgb, Vec3{.27f, .25f, .225f} * (1 + .5f * fine), t);
                nir = lerpf(nir, .3f, t);
                dust *= 1 - .6f * t;
            }
            Vec3 loam = soil * (1 + .28f * coarse + .3f * fine);
            rgb = lerp(rgb, loam, .9f * dust);
            nir = lerpf(nir, .25f * (1 - .4f * wet), .9f * dust);
            rgb = lerp(rgb, Vec3{.022f, .018f, .015f} * (1.2f + coarse), burn * .92f);
            nir = lerpf(nir, .04f, burn * .92f);
            if (snow > 0 && !prototype) {
                float cap = saturate(1.7f * snow * smoothstep(.25f, .8f, n.z) * a.sky_exposure * (1 + .7f * coarse));
                rgb = lerp(rgb, {.82f, .85f, .89f}, cap);
                nir = lerpf(nir, .72f, cap);
                dust = std::max(dust, cap);
            }
            cover[i] = dust;
            m.vertex_albedo[i] = {clamp(rgb, 0, 1), saturate(nir)};
            a.wear = .15f * wear;
            a.color_jitter = .25f * coarse;
            a.moisture = .25f * wet * dust;
        }
        // Heavy deposits kill the gloss of whatever they cover.
        for (size_t f = 0; f < m.triangle_count(); f++) {
            float t = (cover[m.indices[3 * f]] + cover[m.indices[3 * f + 1]] + cover[m.indices[3 * f + 2]]) / 3;
            Mat id = m.face_materials[f];
            float shine = polish[m.indices[3 * f]] + polish[m.indices[3 * f + 1]] + polish[m.indices[3 * f + 2]];
            if (shine > 1.5f) m.face_materials[f] = scoured;
            if (t > .42f && id < response.size() && response[id].dust > 0) m.face_materials[f] = caked;
        }
    }

    // Thrown mud: low irregular domes stuck to exposed faces near the ground.
    void spatter(float reach, float density) {
        auto a = group("Thrown mud", body, 0);
        Mesh out;
        out.default_material = caked;
        out.default_part = body;
        for (size_t s = 0; s + 1 < asset.meshes.size(); s++) {
            const Mesh& m = asset.meshes[s];
            if (detail[s] <= 0) continue;
            for (size_t f = 0; f < m.triangle_count(); f++) {
                Vec3 p = m.positions[m.indices[3 * f]], q = m.positions[m.indices[3 * f + 1]], r = m.positions[m.indices[3 * f + 2]];
                Mat id = m.face_materials[f];
                Vec3 n = cross(q - p, r - p);
                float area = .5f * length(n), h = (p.z + q.z + r.z) / 3;
                if (area < 1e-6f || h > reach * 2.5f || (id != caked && response[id].dust < .7f)) continue;
                Rng rng(seed.child("mud", s * 1000003 + f));
                float expected = area * density * wear * std::exp(-h / reach) * m.attrs[m.indices[3 * f]].ao;
                if (!rng.chance(expected)) continue;
                n = normalize(n);
                float u = rng.uniform(), v = rng.uniform();
                if (u + v > 1) u = 1 - u, v = 1 - v;
                float k = rng.uniform(), size = .004f + .02f * k * k * k, tall = rng.range(1, 1.9f), spin = rng.range(0, kTwoPi);
                auto b = facing(p + (q - p) * u + (r - p) * v, n, Z);
                uint32_t base = out.positions.size();
                out.positions.push_back(b.transform_point({0, 0, size * .22f}));
                for (int i = 0; i < 7; i++) {
                    float t = kTwoPi * i / 7 + spin, w = size * rng.range(.6f, 1.2f);
                    out.positions.push_back(b.transform_point({w * std::cos(t) * tall, w * std::sin(t), -.0004f}));
                    out.indices.insert(out.indices.end(), {base, base + 1 + i, base + 1 + (i + 1) % 7});
                }
            }
        }
        a.add(out);
    }

    void complete(double mass) {
        for (bool painted : {false, true}) {
            auto& list = painted ? bolts.painted : bolts.steel;
            if (list.empty()) continue;
            Prototype p;
            p.name = painted ? "Painted hex bolt" : "Plated hex bolt";
            CurveSet none;
            Fasteners unused;
            Assembly a{p.meshes.emplace_back(), none, unused, frame};
            Mat mat = painted ? dark : zinc;
            a.rod({}, Z * .16f, .98f, mat, 12);
            a.rod(Z * .16f, Z * .72f, .8f, mat, 6);
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(p));
            for (auto& xf : list) g.add(xf);
            asset.instances.push_back(std::move(g));
        }
        if (!hoses.empty()) {
            hoses.material = rubber;
            hoses.part = hydraulics;
            asset.curves.push_back(std::move(hoses));
        }
        for (size_t i = 0; i < asset.meshes.size(); i++) {
            if (detail[i] > 0) refine(asset.meshes[i], detail[i]);
        }
        geom_ops::populate_surface_attrs(asset, {.ao_samples = 40, .ao_radius = .9f});
        Vec3 offset = Rng(seed.child("weather")).unit_sphere() * 19;
        for (size_t i = 0; i < asset.meshes.size(); i++)
            if (asset.meshes[i].face_parts.empty() || asset.meshes[i].face_parts[0] != ground) weather(asset.meshes[i], false, offset);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                if (m.face_parts.size() && m.face_parts[0] == running) weather(m, true, offset);
        spatter(.55f, 260);
        float scale = clampf(params.get_float("scale", 1), .25f, 4);
        for (auto& m : asset.meshes)
            for (Vec3& p : m.positions) p *= scale;
        for (auto& c : asset.curves)
            for (Vec4& v : c.vertices) v = v * scale;
        for (auto& g : asset.instances)
            for (auto& xf : g.transforms) xf = Mat4::scale(scale) * xf;
        for (auto& c : asset.cutouts) c.center *= scale, c.half_extents *= scale;
        auto trim = [](auto& meshes) {
            for (auto& m : meshes) {
                // Every finish is isotropic and untextured, so frames and charts are dead weight.
                m.tangents = {}, m.uvs = {};
                m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.vertex_albedo.shrink_to_fit();
                m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
            }
        };
        trim(asset.meshes);
        asset.meshes.shrink_to_fit();
        for (auto& p : asset.prototypes) trim(p.meshes);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass * scale * scale * scale;
    }
};

// 40 t class 6x6 articulated dump truck with a heaped rock load. +X faces the
// hood; the tractor unit is steered about the hitch at `hitch`.
struct HaulTruck : Machine {
    static constexpr float radius = .935f, sink = .02f, axle = radius - sink, gauge = 1.31f;
    static constexpr float front = 3.42f, mid = -1.72f, rear = -3.68f, hitch = .82f;
    float steer = deg_to_rad(clampf(params.get_float("steer_deg", 6), -40, 40));
    float load = saturate(params.get_float("load", 1));
    Mat4 bend = at({hitch, 0, 0}) * Mat4::rotation_z(steer) * at({-hitch, 0, 0});

    void fender(Assembly a, float x, float y0, float y1, float from, float to, float r) const {
        Outline arc;
        for (int i = 0; i <= 16; i++) {
            float t = deg_to_rad(lerpf(from, to, i / 16.f));
            arc.push_back({x + r * std::cos(t), axle + r * std::sin(t)});
        }
        a.plate(a.strip(arc, .035f), y0, y1, plastic, .012f, 2);
    }

    void wheels() {
        uint32_t id = wheel({radius, .75f, .34f, 21, .045f, .64f, .13f, .12f, sink});
        InstanceGroup g;
        g.prototype_index = id;
        auto a = group("Axles, bogie beams and drivelines", running, .13f);
        for (float x : {front, mid, rear}) {
            auto unitFrame = x > hitch ? bend : Mat4{};
            for (float s : sides) g.add(unitFrame * at({x, s * gauge, axle}) * Mat4::rotation_z(s < 0 ? kPi : 0));
            auto f = a.local(unitFrame * at({x, 0, axle}));
            f.turned({{-.98f, 0}, {-.98f, .24f}, {-.84f, .24f}, {-.78f, .15f}, {-.34f, .17f}, {-.22f, .29f}, {.22f, .29f}, {.34f, .17f}, {.78f, .15f}, {.84f, .24f}, {.98f, .24f}, {.98f, 0}}, dark, 32);
            f.rod({.62f, 0, .05f}, {-.62f, 0, .05f}, .12f, dark, 20);
            for (float s : sides) {
                // Suspension struts between axle and frame rails.
                f.rod({.1f, s * .58f, .1f}, {.1f, s * .58f, .3f}, .075f, chrome, 20);
                f.rod({.1f, s * .58f, .28f}, {.1f, s * .58f, .56f}, .1f, dark, 24);
            }
        }
        asset.instances.push_back(std::move(g));
        for (float s : sides) {
            auto m = a.mirrored(s);
            float c = (mid + rear) * .5f;
            m.plate(fillet({{rear - .2f, axle - .02f}, {rear + .2f, axle - .05f}, {c, axle + .02f}, {mid - .2f, axle - .05f}, {mid + .2f, axle - .02f}, {mid + .15f, axle + .2f}, {c + .25f, axle + .42f}, {c - .25f, axle + .42f}, {rear - .15f, axle + .2f}}, .08f), .56f, .72f, dark, .02f);
            m.rod({c, .4f, axle + .26f}, {c, .78f, axle + .26f}, .13f, dark, 28);
            m.boltRing({c, .78f, axle + .26f}, Y, .09f, 8, .016f, false);
            // Rear mud flaps hang from the body tail.
            m.plate({{rear - 1.16f, .52f}, {rear - 1.14f, .52f}, {rear - 1.10f, 1.44f}, {rear - 1.12f, 1.44f}}, .98f, 1.62f, rubber, .003f, 1);
            m.box({rear - 1.09f, 1.03f, 1.43f}, {.09f, 1.26f, .08f}, dark, .008f);
            m.as(access).box({rear - 1.15f, 1.38f, 1.43f}, {.05f, .24f, .1f}, red, .012f);
            m.as(access).box({rear - 1.15f, 1.16f, 1.43f}, {.05f, .12f, .1f}, amber, .012f);
        }
        a.rod({mid + .6f, 0, 1.0f}, {hitch - .3f, 0, 1.08f}, .065f, cast, 20);
    }

    void tractor() {
        auto a = group("Tractor frame, hood and fenders", body).local(bend);
        auto f = a.as(frame), t = a.as(access);
        for (float s : sides) f.plate(fillet({{1.25f, .98f}, {2.6f, .98f}, {3.0f, 1.14f}, {4.1f, 1.14f}, {4.9f, .98f}, {4.9f, 1.42f}, {1.25f, 1.42f}}, .05f), s * .40f, s * .48f, dark, .012f);
        f.box({2.1f, 0, 1.18f}, {1.7f, .8f, .4f}, black, .02f);
        f.box({3.9f, 0, 1.36f}, {1.9f, .8f, .3f}, black, .02f);
        // Sloped one-piece hood hinged at the nose.
        Outline hood{{2.86f, 1.52f}, {4.78f, 1.40f}, {5.0f, 1.52f}, {4.98f, 1.92f}, {4.72f, 2.16f}, {2.86f, 2.58f}};
        a.plate(fillet(hood, .12f, 6), -.80f, .80f, paint, .13f, 5);
        a.plate(fillet({{3.0f, 2.52f}, {4.35f, 2.21f}, {4.4f, 2.26f}, {4.3f, 2.31f}, {3.05f, 2.60f}}, .03f), -.36f, .36f, paint, .025f, 3);
        auto grille = a.local(facing({5.005f, 0, 1.70f}, {1, 0, .05f}, Y));
        grille.louvre(1.16f, .36f, 8, dark, plastic, black, .035f);
        a.local(facing({4.868f, 0, 2.045f}, {.68f, 0, .74f}, Y)).stencil("A40", .1f, dark);
        for (float s : sides) {
            auto m = a.mirrored(s), r = t.mirrored(s);
            m.local(facing({3.35f, .806f, 2.06f}, Y, -X)).louvre(.7f, .4f, 8, dark, plastic, black, .025f);
            for (float x : {2.98f, 4.3f}) r.pad({x, .812f, 1.72f}, {.05f, .024f, .11f}, .01f, plastic);
            a.local(facing({4.12f, s * .8015f, 1.93f}, Y * s, Vec3{-1, 0, .16f} * s)).stencil("A40", .17f, dark);
            // Squared fenders with a flat deck over the tyre and a front splash panel.
            fender(m, front, .80f, 1.70f, 12, 128, 1.09f);
            m.box({front + .1f, .84f, 1.72f}, {1.3f, .1f, .5f}, dark, .02f);
            m.slab(fillet({{4.42f, .42f}, {5.0f, .42f}, {5.22f, .5f}, {5.18f, 1.2f}, {4.92f, 1.66f}, {4.42f, 1.66f}}, .07f, 5), .86f, 1.40f, paint, .06f, 4);
            m.box({5.08f, .98f, 1.12f}, {.26f, .5f, .3f}, black, .03f);
            r.lamp({5.235f, .84f, 1.14f}, {1, .12f, 0}, .17f, dark, chrome, lens);
            r.lamp({5.232f, 1.09f, 1.14f}, {1, .12f, 0}, .17f, dark, chrome, lens);
            r.box({5.03f, 1.42f, 1.16f}, {.07f, .1f, .13f}, amber, .015f);
            // Stepped entry behind the front wheel, then the cab deck and its rail.
            for (float z : {.62f, .95f, 1.28f}) r.grating({2.02f, 1.42f - .05f * (z - .62f), z}, .46f, .22f, dark, .04f);
            for (float x : {1.78f, 2.26f}) r.plate(fillet({{x - .02f, .56f}, {x + .02f, .56f}, {x + .02f, 1.66f}, {x - .02f, 1.66f}}, .008f), 1.33f, 1.47f, dark, .004f);
            m.slab(fillet({{1.2f, .7f}, {2.62f, .7f}, {2.62f, 1.52f}, {1.2f, 1.52f}}, .05f), 1.62f, 1.68f, dark, .012f);
            r.grating({1.95f, 1.22f, 1.69f}, 1.3f, .5f, dark);
            r.pipe({{2.3f, 1.49f, 1.68f}, {2.3f, 1.49f, 2.62f}, {2.12f, 1.3f, 2.74f}, {2.12f, .98f, 2.74f}}, .018f, dark, .1f);
            r.pipe({{1.74f, 1.49f, 1.68f}, {1.74f, 1.49f, 2.58f}, {1.24f, 1.49f, 2.58f}, {1.24f, 1.49f, 1.68f}}, .018f, dark, .1f);
            r.pipe({{1.74f, 1.49f, 2.14f}, {1.24f, 1.49f, 2.14f}}, .015f, dark);
            r.mirror({2.68f, .93f, 2.92f}, {3.02f, 1.52f, 2.86f}, dark, chrome);
            m.slab(fillet({{1.18f, .56f}, {1.72f, .56f}, {1.72f, 1.42f}, {1.18f, 1.42f}}, .1f, 6), .82f, 1.58f, s > 0 ? paint : dark, .05f, 4);
            r.pad({1.44f, 1.425f, 1.42f}, {.12f, .024f, .05f}, .01f, plastic);
        }
        a.frontal(fillet({{-.9f, .84f}, {.9f, .84f}, {.9f, 1.38f}, {-.9f, 1.38f}}, .05f), 4.96f, 5.16f, dark, .03f, 3);
        for (float s : sides) {
            a.plate(a.lug({5.24f, .98f}, .075f, {5.1f, .88f}, {5.1f, 1.1f}), s * .5f - .025f, s * .5f + .025f, cast, .01f);
            a.rod({5.24f, s * .5f - .03f, .98f}, {5.24f, s * .5f + .03f, .98f}, .035f, black, 16);
        }
        // Vertical stack and pre-cleaner behind the cab.
        auto up = Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1});
        t.local(at({1.36f, -1.12f, 1.68f}) * up).turned({{0, .15f}, {.04f, .15f}, {.06f, .13f}, {.9f, .13f}, {.96f, .09f}, {.97f, .07f}}, dark, 32);
        t.pipe({{1.36f, -1.12f, 2.6f}, {1.36f, -1.12f, 3.3f}, {1.26f, -1.18f, 3.46f}}, .066f, cast, .12f, 20);
        t.local(at({1.38f, 1.12f, 1.68f}) * up).turned({{0, .16f}, {.55f, .16f}, {.6f, .08f}, {.78f, .08f}, {.8f, .15f}, {.94f, .16f}, {.98f, .13f}, {.99f, 0}}, plastic, 32);
    }

    void cab() {
        size_t first = asset.meshes.size();
        Cab c;
        c.lo = {Vec3{2.86f, .93f, 1.70f}, {1.52f, .93f, 1.70f}, {1.52f, -.93f, 1.70f}, {2.86f, -.93f, 1.70f}};
        c.hi = {Vec3{2.58f, .82f, 3.34f}, {1.58f, .82f, 3.34f}, {1.58f, -.82f, 3.34f}, {2.58f, -.82f, 3.34f}};
        c.belt = {.36f, .42f, .36f, .54f};
        c.door = .68f;
        c.overhang = .09f;
        c.roof = .15f;
        c.wheel = true;
        c.shell = paint;
        operatorStation(c);
        auto a = group("Cab lights and beacon", access);
        for (float s : sides) a.lamp({2.7f, s * .6f, 3.44f}, {1, 0, -.2f}, .13f, dark, chrome, lens);
        a.beacon({1.72f, .56f, 3.485f}, dark, amber);
        a.rod({1.66f, -.6f, 3.47f}, {1.6f, -.6f, 3.95f}, .004f, plastic, 6);
        // The station is built square to the machine, then swung with the tractor.
        for (size_t i = first; i < asset.meshes.size(); i++) {
            Mesh turned;
            geom_ops::append_mesh(turned, asset.meshes[i], bend);
            turned.name = asset.meshes[i].name;
            asset.meshes[i] = std::move(turned);
        }
    }

    void joint() {
        auto a = group("Oscillating hitch", frame).local(bend), b = group("Rear frame", frame);
        auto yoke = [](float base, float half, float r) {
            Outline o{{base, half}, {base, -half}};
            float dir = base < hitch ? 0 : kPi;
            for (int i = 0; i <= 10; i++) {
                float q = dir - kHalfPi + kPi * i / 10;
                o.push_back({hitch + r * std::cos(q), r * std::sin(q)});
            }
            return o;
        };
        for (float z : {.86f, 1.5f}) {
            a.slab(yoke(1.35f, .4f, .2f), z - .045f, z + .045f, dark, .01f);
            b.slab(yoke(.42f, .3f, .2f), z + (z > 1 ? -.12f : .05f), z + (z > 1 ? -.05f : .12f), dark, .01f);
            a.rod({hitch, 0, z - .16f}, {hitch, 0, z + .1f}, .085f, iron, 28);
            a.boltRing({hitch, 0, z + .1f}, Z, .055f, 6, .013f, false);
        }
        // Roll bearing: the body can twist about X independently of the cab.
        b.local(at({0, 0, 1.17f}) * Mat4::rotation_z(-kHalfPi)).turned({{-.25f, .26f}, {-.2f, .36f}, {.1f, .36f}, {.11f, .42f}, {.2f, .42f}, {.22f, .38f}, {.34f, .37f}, {.42f, .30f}, {.43f, .0f}}, dark, 48);
        b.boltRing({.2f, 0, 1.17f}, X, .395f, 18, .018f);
        for (float s : sides) b.plate(fillet({{-.1f, .98f}, {-4.55f, 1.12f}, {-4.72f, 1.2f}, {-4.72f, 1.48f}, {-.1f, 1.48f}}, .05f), s * .36f, s * .46f, dark, .012f);
        for (float x : {-.5f, -1.3f, -2.7f, -4.4f}) b.box({x, 0, 1.3f}, {.2f, .76f, .24f}, dark, .02f);
        auto h = group("Steering and hoist hydraulics", hydraulics);
        for (float s : sides) {
            Vec3 p{-.12f, s * .62f, 1.2f}, q = bend.transform_point({1.42f, s * .5f, 1.2f});
            b.box({-.12f, s * .52f, 1.2f}, {.2f, .22f, .16f}, dark, .02f);
            h.ram(p, q, .065f, .42f, paint, chrome, iron, Z);
            h.ram({-.62f, s * .60f, 1.12f}, {-.96f, s * .60f, 1.62f}, .085f, .2f, paint, chrome, iron);
            h.hose({p + Vec3{.14f, 0, .09f}, {.1f, s * .5f, 1.42f}, {.42f, s * .36f, 1.5f}, bend.transform_point({1.0f, s * .32f, 1.5f}), bend.transform_point({1.32f, s * .3f, 1.4f})}, .019f);
        }
        for (int i = 0; i < 4; i++) {
            float y = -.14f + i * .09f;
            h.hose({{-.05f, y, 1.56f}, {.25f, y * 1.4f, 1.66f + .02f * i}, {.62f, y * 1.7f, 1.7f}, bend.transform_point({1.05f, y * 1.3f, 1.64f}), bend.transform_point({1.35f, y, 1.5f})}, .021f);
        }
    }

    // Body half-section at station x: floor edge, wheel relief, flare, rail (y, z).
    static std::array<Vec2, 4> section(float x) {
        float tail = smoothstep(-4.0f, -5.5f, x), nose = smoothstep(-.7f, .1f, x);
        float floor = 1.62f + .10f * nose + .62f * tail;
        float flare = std::max(2.02f, floor + .18f), rail = 3.06f + .08f * nose - .16f * tail;
        return {Vec2{.84f + .08f * tail, floor}, {.88f + .10f * tail, flare - .04f}, {1.46f - .04f * tail, flare + .22f}, {1.60f - .06f * tail, rail}};
    }
    void dumpBody() {
        auto a = group("Rock body", tool, .10f);
        constexpr float nose = .10f, tail = -5.46f, gauge = .035f;
        // Folded plate skins: one patch per flat keeps the brake lines crisp.
        for (int skin = 0; skin < 2; skin++) {
            auto edge = [&](float x, int k, float s) {
                Vec2 p = section(x)[k];
                if (skin) p = p + Vec2{k ? -gauge : -.01f, k == 3 ? 0 : gauge};
                return Vec3{x, s * p.x, p.y};
            };
            for (int k = -1; k < 3; k++)
                for (float s : sides) {
                    if (k < 0 && s < 0) continue;
                    a.patch(44, 4, paint, [&](float u, float v) {
                        float x = lerpf(nose, tail, u);
                        return k < 0 ? lerp(edge(x, 0, -1), edge(x, 0, 1), v) : lerp(edge(x, k, s), edge(x, k + 1, s), v);
                    });
                }
        }
        auto outline = [&](float x, float grow) {
            auto q = section(x);
            Outline o;
            for (int i = 0; i < 4; i++) o.push_back({q[i].x + (i ? grow : .3f * grow), q[i].y - (i < 3 ? grow : 0)});
            for (int i = 4; i-- > 0;) o.push_back({-o[i].x, o[i].y});
            return o;
        };
        a.frontal(outline(nose, .02f), nose, nose + .05f, paint, .01f);
        for (float y : {-1.1f, -.55f, 0.f, .55f, 1.1f}) a.box({nose + .1f, y, 2.62f}, {.12f, .11f, .9f}, paint, .015f);
        a.box({nose + .09f, 0, 2.16f}, {.12f, 2.3f, .12f}, paint, .02f);
        // Canopy guards the rear of the cab from spilled rock.
        a.plate({{nose - .02f, 3.10f}, {nose + .06f, 3.10f}, {nose + .5f, 3.33f}, {nose + .48f, 3.37f}}, -1.5f, 1.5f, paint, .008f);
        for (float y : {-1.2f, -.4f, .4f, 1.2f}) a.plate({{nose + .05f, 2.95f}, {nose + .05f, 3.11f}, {nose + .42f, 3.30f}}, y - .012f, y + .012f, paint, .003f, 1);
        // Hat-section ribs wrap the shell; the top rail and floor bolsters tie them.
        for (float x : {-.42f, -1.08f, -1.74f, -2.40f, -3.06f, -3.72f, -4.38f, -5.0f}) {
            auto q = section(x);
            for (float s : sides) {
                Outline rib{q[0], q[1], q[2], q[3], {q[3].x + .075f, q[3].y}, {q[2].x + .085f, q[2].y - .03f}, {q[1].x + .06f, q[1].y - .085f}, {q[0].x + .05f, q[0].y - .08f}, {q[0].x - .1f, q[0].y - .08f}};
                for (Vec2& p : rib) p.x *= s;
                a.frontal(rib, x - .055f, x + .055f, paint, .012f);
            }
            a.box({x, 0, q[0].y - .045f}, {.12f, 1.5f, .08f}, paint, .01f);
        }
        for (float s : sides) {
            Path rail, keel;
            for (int i = 0; i <= 12; i++) {
                float x = lerpf(nose + .03f, tail, i / 12.f);
                auto q = section(x);
                rail.push_back({x, s * (q[3].x + .02f), q[3].y + .01f});
                keel.push_back({x, s * (q[2].x + .035f), q[2].y});
            }
            a.pipe(rail, .062f, paint, .05f, 12);
            a.pipe(keel, .035f, paint, .05f, 10);
            a.local(facing({-2.07f, s * 1.5400f, 2.70f}, {0, s * 1.f, -.17f}, X * -s)).stencil("A40", .20f, dark);
            a.as(frame).plate(a.lug({-4.55f, 1.42f}, .11f, {-4.75f, 1.62f}, {-4.3f, 1.62f}), s * .5f, s * .56f, dark);
            a.as(frame).pin({-4.55f, s * .5f, 1.42f}, Y, .055f, .12f, dark, iron);
        }
        auto lip = outline(tail, .02f);
        for (size_t k = 0; k < lip.size(); k++) {
            if (k == 3) continue; // Open top between the two rails
            Vec2 e0 = lip[k], e1 = lip[(k + 1) % lip.size()];
            Vec3 p{tail, e0.x, e0.y}, q{tail, e1.x, e1.y};
            a.rod(p, q, .034f, cast, 12);
            a.rod(p - X * .001f, p + X * .035f, .034f, cast, 12);
        }
    }

    float heap(float x, float y, Vec3 offset) const {
        float along = smoothstep(.1f, -1.3f, x) * smoothstep(-5.5f, -3.6f, x), across = 1 - .92f * std::pow(std::abs(y) / 1.55f, 2.2f);
        float base = lerpf(2.34f, 2.72f, smoothstep(-5.36f, -4.1f, x));
        return base + load * (.78f * along * across + .13f * smoothstep(-5.45f, -4.6f, x) * fbm(Vec3{x, y, 0} * 1.3f + offset, 3)) - 1.0f * (1 - load);
    }
    // Clear half-width between the side plates at height z.
    static float reach(float x, float z) {
        auto q = section(x);
        int k = z < q[2].y ? 1 : 2;
        return lerpf(q[k].x, q[k + 1].x, saturate((z - q[k].y) / (q[k + 1].y - q[k].y))) - .04f;
    }
    void payload() {
        if (load <= 0) return;
        Vec3 offset = Rng(seed.child("heap")).unit_sphere() * 21;
        auto stone = asset.custom_materials.get(mat_id(B::SierraGranite));
        stone.name = "blasted_quarry_rock";
        // Fresh breakage has no lichen, so use the mineral grit without biological growth.
        stone.micro_detail = MicroDetailType::SoilGravel;
        stone.bump_scale = 34;
        stone.reflectance = Spectrum12::from_rgb_and_nir(lerp(Vec3{.180f, .163f, .138f}, {.03f, .027f, .025f}, .6f * burn), .22f);
        stone.weathering_tint = soil;
        Mat rock = asset.custom_materials.register_material(stone);
        PartId cargo = asset.register_part("Quarry rock load", "vehicle.cargo");
        auto a = group("Rock fines between boulders", cargo, 0);
        a.patch(90, 52, rock, [&](float u, float v) {
            float x = lerpf(.06f, -5.38f, u), y = (2 * v - 1) * 1.53f;
            float z = heap(x, y, offset) - .07f + .05f * gradient_noise(Vec3{x, y, 0} * 9 + offset);
            return Vec3{x, y * reach(x, z) / 1.53f, z};
        });
        std::array<InstanceGroup, 7> groups;
        for (int i = 0; i < 7; i++) {
            Seed key = seed.child("boulder", i);
            Rng rng(key);
            float w = rng.range(.66f, .95f), h = rng.range(.55f, .85f);
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 24;
            o.fracture_strength = .62f;
            o.ridge_strength = .02f;
            o.micro_roughness = .02f;
            o.flatten_bottom = 0;
            o.material = rock;
            o.part = cargo;
            Prototype p;
            p.name = "Blasted rock";
            p.meshes.push_back(geom_ops::make_displaced_rock(key.child("shape"), {1, w, h}, o));
            groups[i].prototype_index = asset.add_prototype(std::move(p));
        }
        // Large pieces first; smaller spalls fill what is left of the surface.
        struct Grade {
            float spacing, lo, hi, bury;
        };
        int layer = 0;
        for (Grade q : {Grade{.40f, .19f, .33f, .18f}, Grade{.19f, .09f, .16f, .05f}, Grade{.10f, .035f, .075f, 0.f}}) {
            Seed key = seed.child("grade", layer++);
            auto points = geom_ops::poisson_disk(key, {-5.3f, -1.5f}, {-.02f, 1.5f}, q.spacing);
            for (size_t i = 0; i < points.size(); i++) {
                Vec2 p = points[i];
                Rng rng(key.child("piece", i));
                float size = rng.range(q.lo, q.hi), tone = rng.range(.62f, 1.22f), warm = rng.range(-.07f, .07f), roll = rng.range(-.7f, .7f), yaw = rng.range(0, kTwoPi), lift = rng.range(-.25f, .4f);
                int pick = rng.range_int(0, 6);
                if (std::abs(p.y) + size * .95f > reach(p.x, heap(p.x, p.y, offset)) || p.x + size > .02f || p.x - size < -5.36f) continue;
                InstanceState st;
                st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
                st.moisture = .35f * wet;
                st.snow = .8f * snow;
                Vec3 at0{p.x, p.y, heap(p.x, p.y, offset) + size * lift - q.bury * size};
                groups[pick].add(at(at0) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale(size), st);
            }
        }
        for (auto& g : groups) asset.instances.push_back(std::move(g));
    }

    void build() {
        wheels();
        tractor();
        cab();
        joint();
        dumpBody();
        payload();
        Mat4 inverse = bend.inverse_affine();
        workSurface({-5.95f, -2.3f}, {5.75f, 2.7f}, [&](float x, float y) {
            Vec3 q = x > hitch ? inverse.transform_point({x, y, 0}) : Vec3{x, y, 0};
            float side = std::abs(std::abs(q.y) - gauge), z = 0;
            float rut = (1 - smoothstep(.32f, .42f, side)) * smoothstep(4.2f, 3.6f, q.x);
            float lugs = smoothstep(-.1f, .3f, std::sin(kTwoPi * (x / .28f + (q.y > 0 ? 1 : -1) * .6f * side)));
            z -= rut * (.020f + .020f * lugs);
            return z + .034f * bell((side - .48f) / .1f) * smoothstep(4.3f, 3.7f, q.x);
        });
        asset.terrain_hint.preferred_camera_dist = 14;
        asset.terrain_hint.preferred_target_z = 1.75f;
        complete(33800 + 39000 * load);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "articulated_haul_truck";
    out.category = "vehicle.construction";
    HaulTruck{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("articulated_haul_truck", "vehicle.construction",
                    "40 t 6x6 articulated dump truck with oscillating hitch, ribbed rock body and heaped quarry load",
                    generate_asset)
