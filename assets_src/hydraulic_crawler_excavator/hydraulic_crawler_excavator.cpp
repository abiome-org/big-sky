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

    // --- Crawler track -------------------------------------------------------
    struct Wheel {
        float x, z, r;
    };
    struct Belt {
        std::vector<Vec3> p; // x, z and arc length
        // Convex belt around the wheels, listed counterclockwise in (x, z).
        Belt(const std::vector<Wheel>& w, float sag) {
            size_t n = w.size();
            std::vector<Vec2> normal(n);
            for (size_t i = 0; i < n; i++) {
                auto a = w[i], b = w[(i + 1) % n];
                Vec2 d{b.x - a.x, b.z - a.z};
                float len = length(d), k = (a.r - b.r) / len;
                d = d / len;
                normal[i] = d * k + rightOf(d) * std::sqrt(1 - k * k);
            }
            auto push = [&](Vec2 q) {
                float s = p.empty() ? 0 : p.back().z + length(q - Vec2{p.back().x, p.back().y});
                p.push_back({q.x, q.y, s});
            };
            for (size_t i = 0; i < n; i++) {
                Vec2 in = normal[(i + n - 1) % n], out = normal[i], c{w[i].x, w[i].z};
                float sweep = std::atan2(turn(in, out), dot(in, out));
                if (sweep < 0) sweep += kTwoPi;
                for (int k = 0; k <= 24; k++) {
                    float t = sweep * k / 24, s = std::sin(t), q = std::cos(t);
                    push(c + Vec2{in.x * q - in.y * s, in.x * s + in.y * q} * w[i].r);
                }
                Vec2 a = c + out * w[i].r, b = Vec2{w[(i + 1) % n].x, w[(i + 1) % n].z} + out * w[(i + 1) % n].r;
                for (int k = 1; k < 24; k++) {
                    float t = k / 24.f;
                    push(a + (b - a) * t - Vec2{0, out.y > .5f ? sag * 4 * t * (1 - t) : 0});
                }
            }
            push({p.front().x, p.front().y});
        }
        float length_along() const { return p.back().z; }
        Vec2 operator()(float s) const {
            s = std::fmod(s + length_along(), length_along());
            auto it = std::upper_bound(p.begin() + 1, p.end() - 1, s, [](float v, Vec3 q) { return v < q.z; });
            Vec3 a = it[-1], b = *it;
            float t = b.z > a.z ? (s - a.z) / (b.z - a.z) : 0;
            return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t)};
        }
    };

    // One link of chain with its shoe. +X runs along the belt, +Z faces outward.
    uint32_t shoe(float pitch, float width, float lift, std::vector<Vec2> grousers) {
        Prototype proto;
        proto.name = "Track shoe and link";
        Assembly a{proto.meshes.emplace_back(), hoses, bolts, running};
        float h = pitch * .5f, t = .014f;
        // Rolled plate: the trailing lip tucks under its neighbour.
        Outline section{{-h - .012f, lift - .012f}, {-h + .02f, lift}, {h + .012f, lift}, {h + .012f, lift + t}, {-h + .02f, lift + t}, {-h - .012f, lift + t - .012f}};
        a.plate(section, -width * .5f, width * .5f, cast, .003f, 1);
        for (Vec2 g : grousers) {
            float x = g.x * pitch;
            a.plate({{x - .013f, lift + t - .002f}, {x + .015f, lift + t - .002f}, {x + .008f, lift + t + g.y}, {x - .006f, lift + t + g.y}},
                    -width * .5f + .004f, width * .5f - .004f, iron, .003f, 1);
        }
        for (float s : sides) {
            float y = s * .098f;
            Outline link = fillet({{-h - .03f, -.045f}, {-h * .2f, -.052f}, {h + .03f, -.045f}, {h + .03f, .03f}, {h * .55f, lift - .002f}, {-h * .55f, lift - .002f}, {-h - .03f, .03f}}, .028f, 3);
            a.plate(link, y - .019f, y + .019f, cast, .004f, 1);
            a.box({0, y, -.05f}, {pitch * .96f, .046f, .012f}, iron, .003f);
            a.rod({h, y - s * .03f, 0}, {h, y + s * .034f, 0}, .024f, iron, 12);
            for (float k : sides) {
                Vec3 b{k * .042f, y + s * .035f, lift + t};
                a.rod(b, b + Z * .016f, .015f, iron, 6);
            }
        }
        a.rod({h, -.08f, 0}, {h, .08f, 0}, .031f, iron, 14);
        return asset.add_prototype(std::move(proto));
    }
    void lay(const Belt& belt, uint32_t proto, float y, float pitch) {
        InstanceGroup g;
        g.prototype_index = proto;
        int n = int(std::lround(belt.length_along() / pitch));
        float step = belt.length_along() / n;
        for (int i = 0; i < n; i++) {
            // Chord between pins, exactly as rigid links ride a sprocket.
            Vec2 a = belt(i * step), b = belt((i + 1) * step), d = unit(b - a), m = (a + b) * .5f, out = rightOf(d);
            Rng rng(seed.child(y > 0 ? "left shoe" : "right shoe", i));
            InstanceState st;
            float tone = rng.range(.84f, 1.12f);
            st.tint_scale = Vec3(tone);
            Vec3 run{d.x, 0, d.y}, away{out.x, 0, out.y};
            g.add(Mat4::from_basis(run, cross(away, run), away, {m.x, y, m.y}) *
                      Mat4::scale({step / pitch, 1, 1}), st);
        }
        asset.instances.push_back(std::move(g));
    }
    void sprocket(Assembly a, float r, int teeth) {
        Outline ring;
        for (int i = 0; i < teeth; i++)
            for (int k = 0; k < 8; k++) {
                float t = kTwoPi * (i + k / 8.f) / teeth, u = std::abs(k / 8.f - .5f) * 2;
                float q = r - .012f + .052f * (1 - smoothstep(.12f, .62f, u));
                ring.push_back({q * std::cos(t), q * std::sin(t)});
            }
        a.plate(ring, -.038f, .038f, iron, .008f, 2);
    }
    void roller(Assembly a, float r, float width, float flange) {
        float w = width * .5f;
        a.turned({{-w - .03f, 0}, {-w - .03f, r * .55f}, {-w, r * .6f}, {-w, r + flange}, {-w + .024f, r + flange}, {-w + .036f, r}, {-.05f, r}, {-.045f, r * .8f},
                  {.045f, r * .8f}, {.05f, r}, {w - .036f, r}, {w - .024f, r + flange}, {w, r + flange}, {w, r * .6f}, {w + .03f, r * .55f}, {w + .03f, 0}}, iron, 32);
    }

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

// 30 t crawler excavator parked with the bucket curled onto the ground. +X is
// the digging direction and the cab sits on the left (+Y).
struct Excavator : Machine {
    static constexpr float pitch = .216f, gauge = 1.3f;
    // Boom foot, boom nose, bucket hinge, linkage knee and bucket link pin in (x, z).
    Vec2 foot{.55f, 1.70f}, nose{6.15f, 2.65f}, hinge{4.1f, 1.15f}, link{4.48f, .80f};

    void undercarriage() {
        uint32_t link = shoe(pitch, .6f, .045f, {{-.3f, .026f}, {.02f, .022f}, {.34f, .022f}});
        float low = .079f;
        Wheel rear{-1.97f, low + .42f, .42f}, front{1.98f, low + .40f, .40f};
        Belt belt({rear, front}, .035f);
        for (float s : sides) {
            lay(belt, link, s * gauge, pitch);
            auto a = group("Track frame and rollers", running, .1f).mirrored(s);
            auto w = [&](Wheel k) { return a.local(at({k.x, gauge, k.z})); };
            sprocket(w(rear), rear.r - .01f, 21);
            auto drive = w(rear);
            drive.turned({{-.16f, .27f}, {.05f, .3f}, {.07f, .29f}, {.07f, .25f}, {.2f, .235f}, {.225f, .21f}, {.23f, .1f}, {.23f, 0}}, dark, 48);
            drive.boltRing(Y * .07f, Y, .27f, 20, .016f);
            drive.boltRing(Y * .228f, Y, .16f, 8, .012f);
            auto idler = w(front);
            float r = front.r - .056f;
            idler.turned({{-.1f, 0}, {-.1f, .09f}, {-.06f, .1f}, {-.05f, r - .06f}, {-.1f, r - .03f}, {-.1f, r}, {-.045f, r}, {-.04f, r + .024f},
                          {.04f, r + .024f}, {.045f, r}, {.1f, r}, {.1f, r - .03f}, {.05f, r - .06f}, {.06f, .1f}, {.1f, .09f}, {.1f, 0}}, cast, 48);
            idler.turned({{.045f, r + .0015f}, {.1f, r + .0015f}, {.1015f, r - .012f}}, iron, 48);
            // Roller frame: sloped top sheds spoil, yoke slides in the front slot.
            a.frontal(fillet({{gauge - .19f, .33f}, {gauge + .19f, .33f}, {gauge + .19f, .56f}, {gauge + .07f, .72f}, {gauge - .19f, .72f}}, .02f, 3),
                      -1.62f, 1.42f, dark, .012f);
            a.plate(fillet({{1.3f, .36f}, {2.08f, .40f}, {2.12f, .56f}, {1.3f, .66f}}, .05f), gauge + .115f, gauge + .15f, dark);
            a.plate(fillet({{1.3f, .36f}, {2.08f, .40f}, {2.12f, .56f}, {1.3f, .66f}}, .05f), gauge - .15f, gauge - .115f, dark);
            a.rod({front.x, gauge - .16f, front.z}, {front.x, gauge + .175f, front.z}, .055f, cast, 20);
            a.plate(fillet({{-1.55f, .3f}, {-1.55f, .74f}, {-1.86f, .82f}, {-2.02f, .76f}, {-2.02f, .24f}, {-1.86f, .2f}}, .08f), gauge - .19f, gauge - .13f, dark);
            for (int i = 0; i < 8; i++) {
                float x = -1.42f + i * .41f;
                roller(a.local(at({x, gauge, low + .056f + .1f})), .1f, .25f, .02f);
                for (float k : sides) {
                    a.box({x, gauge + k * .16f, .27f}, {.13f, .06f, .13f}, cast, .012f);
                    a.bolt({x - .035f, gauge + k * .191f, .28f}, Y * k, .014f, false);
                    a.bolt({x + .035f, gauge + k * .191f, .28f}, Y * k, .014f, false);
                }
            }
            for (float x : {-.62f, .72f}) {
                roller(a.local(at({x, gauge, low + .82f - .056f - .078f})), .075f, .2f, .016f);
                a.box({x, gauge - .1f, .72f}, {.1f, .05f, .16f}, dark);
            }
            for (float x : {-.7f, .3f, 1.05f}) {
                a.plate(fillet({{x - .17f, .1f + low}, {x + .17f, .1f + low}, {x + .14f, .34f}, {x - .14f, .34f}}, .03f), gauge + .15f, gauge + .172f, dark);
                a.bolt({x, gauge + .172f, .3f}, Y, .014f, false);
            }
            // X-frame legs run from the slew ring casting to the roller frame.
            for (float k : sides) {
                auto leg = a.local(facing({k * .42f, .45f, .66f}, normalize(Vec3{k * .55f, .82f, -.12f}), Z));
                leg.prism(fillet({{-.16f, -.21f}, {.16f, -.21f}, {.16f, .21f}, {-.16f, .21f}}, .05f), 0, .95f, dark, .01f);
            }
            a.pipe({{-1.9f, gauge - .2f, .66f}, {-1.5f, gauge - .26f, .8f}, {-.7f, .7f, .84f}, {-.3f, .35f, .88f}}, .022f, rubber, .12f, 8);
        }
        auto a = group("Car body and slew ring", frame);
        a.slab(fillet({{-.95f, -.62f}, {.95f, -.62f}, {.95f, .62f}, {-.95f, .62f}}, .25f), .46f, .93f, dark, .03f, 3);
        auto ring = a.local(at({0, 0, .9f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1}));
        ring.turned({{0, .74f}, {.05f, .74f}, {.055f, .68f}, {.075f, .68f}, {.08f, .72f}, {.235f, .72f}}, cast, 72);
        a.boltRing({0, 0, .952f}, Z, .71f, 30, .015f, false);
    }

    void upperStructure() {
        auto a = group("Slewing platform and counterweight", body);
        auto arc = [](float r, float half, float front) {
            Outline o;
            float t0 = std::asin(half / r);
            for (int i = 0; i <= 20; i++) {
                float t = kPi - t0 + 2 * t0 * i / 20;
                o.push_back({r * std::cos(t), r * std::sin(t)});
            }
            o.push_back({front, -half}), o.push_back({front, half});
            return o;
        };
        a.as(frame).slab(fillet({{-2.7f, -1.42f}, {1.3f, -1.42f}, {1.52f, -1.2f}, {1.52f, 1.2f}, {1.42f, 1.46f}, {-2.7f, 1.46f}}, .05f), 1.12f, 1.27f, dark, .015f);
        // Cast tail follows the swing circle.
        a.slab(fillet(arc(3.2f, 1.5f, -2.56f), .1f, 5), 1.10f, 2.17f, dark, .075f, 4);
        a.slab(fillet(arc(3.212f, 1.32f, -2.8f), .06f, 4), 1.62f, 1.76f, paint, .012f);
        for (float s : sides) {
            a.as(access).pipe({{-2.86f, s * .72f, 2.16f}, {-2.86f, s * .72f, 2.25f}, {-2.86f, s * .52f, 2.25f}, {-2.86f, s * .52f, 2.16f}}, .022f, iron, .04f);
            a.as(access).box({-2.965f, s * 1.13f, 1.42f}, {.12f, .16f, .09f}, red, .012f);
        }
        a.local(facing({-3.2005f, 0, 1.94f}, -X, -Y)).stencil("X30", .2f, white);

        // Engine enclosure: gasketed doors stand proud of the dark inner frame.
        float left = 1.47f, right = -1.43f;
        a.box({-1.46f, .02f, 1.72f}, {2.2f, 2.84f, .9f}, black, .01f);
        for (float s : sides) {
            float y = s > 0 ? left : -right;
            auto f = a.mirrored(s);
            struct Door {
                float x0, x1;
                int slats;
            };
            for (Door d : {Door{-2.53f, -1.86f, 13}, Door{-1.85f, -1.12f, s > 0 ? 0 : 11}, Door{-1.11f, -.42f, 0}}) {
                float mid = (d.x0 + d.x1) * .5f, w = d.x1 - d.x0 - .012f;
                f.plate(fillet({{d.x0 + .006f, 1.285f}, {d.x1 - .006f, 1.285f}, {d.x1 - .006f, 2.13f}, {d.x0 + .006f, 2.13f}}, .035f), y - .045f, y, paint, .012f, 3);
                if (d.slats) f.local(facing({mid, y + .008f, 1.71f}, Y, -X)).louvre(w * .74f, .58f, d.slats, plastic, plastic, black);
                else f.plate(fillet({{mid - w * .36f, 1.42f}, {mid + w * .36f, 1.42f}, {mid + w * .36f, 1.98f}, {mid - w * .36f, 1.98f}}, .05f), y - .01f, y + .008f, paint, .008f, 3);
                f.as(access).pad({d.x0 + .09f, y + .012f, 2.05f}, {.1f, .024f, .05f}, .01f, plastic);
                for (float z : {1.4f, 2.02f}) f.as(access).rod({d.x1 - .012f, y + .004f, z - .05f}, {d.x1 - .012f, y + .004f, z + .05f}, .011f, dark, 10);
            }
        }
        // Stepped hood over the engine with a raised cooling cover.
        a.slab(fillet({{-2.55f, right}, {-.4f, right}, {-.4f, left}, {-2.55f, left}}, .06f), 2.135f, 2.2f, paint, .03f, 3);
        a.slab(fillet({{-2.46f, -.78f}, {-1.02f, -.78f}, {-1.02f, .98f}, {-2.46f, .98f}}, .09f), 2.18f, 2.42f, paint, .055f, 4);
        a.local(at({-2.02f, .1f, 2.425f})).louvre(.6f, 1.3f, 12, dark, plastic, black, .022f);
        a.local(at({-1.3f, .1f, 2.425f})).louvre(.34f, .9f, 7, dark, plastic, black, .022f);
        for (float x : {-2.4f, -1.62f, -1.08f})
            for (float y : {-.7f, .9f}) a.bolt({x, y, 2.42f}, Z, .014f);
        a.slab(fillet({{-1.0f, -1.36f}, {-.46f, -1.36f}, {-.46f, 1.36f}, {-1.0f, 1.36f}}, .02f), 2.2f, 2.207f, plastic, .002f);
        a.slab(fillet({{-2.42f, -1.36f}, {-1.05f, -1.36f}, {-1.05f, -.86f}, {-2.42f, -.86f}}, .02f), 2.2f, 2.207f, plastic, .002f);
        a.pipe({{-1.62f, -1.0f, 2.2f}, {-1.62f, -1.0f, 2.7f}, {-1.74f, -1.0f, 2.84f}}, .062f, cast, .1f, 20);
        a.local(at({-1.62f, -1.0f, 2.21f}) * Mat4::rotation_x(kHalfPi)).turned({{0, .1f}, {.03f, .1f}, {.04f, .07f}}, dark, 24);
        a.local(at({-2.2f, -1.12f, 2.2f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .06f}, {.1f, .06f}, {.11f, .12f}, {.2f, .13f}, {.24f, .1f}, {.25f, 0}}, plastic, 28);

        // Right side: fuel tank, stepped tool box and valve cover.
        a.box({.16f, -1.03f, 1.7f}, {1.0f, .68f, .84f}, black, .01f);
        a.slab(fillet({{-.4f, -1.43f}, {.72f, -1.43f}, {.72f, -.62f}, {-.4f, -.62f}}, .1f, 6), 1.285f, 2.2f, paint, .05f, 4);
        a.slab(fillet({{.74f, -1.43f}, {1.47f, -1.43f}, {1.47f, -.62f}, {.74f, -.62f}}, .1f, 6), 1.285f, 1.78f, paint, .04f, 4);
        a.plate(fillet({{.84f, 1.36f}, {1.37f, 1.36f}, {1.37f, 1.7f}, {.84f, 1.7f}}, .05f), -1.442f, -1.4f, paint, .008f, 3);
        a.as(access).pad({1.1f, -1.445f, 1.64f}, {.12f, .02f, .05f}, .009f, plastic);
        a.as(access).grating({1.1f, -1.03f, 1.8f}, .6f, .62f, dark);
        a.as(access).grating({1.56f, -1.03f, 1.42f}, .2f, .5f, dark);
        a.local(at({.1f, -1.0f, 2.19f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .075f}, {.05f, .075f}, {.055f, .06f}, {.055f, 0}}, dark, 24);
        a.local(at({-.08f, -1.445f, 1.75f})).box({}, {.02f, .012f, .5f}, lens, 0);

        auto rail = a.as(access);
        rail.pipe({{1.42f, -1.38f, 1.78f}, {1.42f, -1.38f, 2.62f}, {.6f, -1.38f, 3.05f}, {-2.38f, -1.38f, 3.05f}, {-2.38f, -1.38f, 2.2f}}, .019f, dark, .12f);
        rail.pipe({{1.42f, -1.38f, 2.3f}, {.62f, -1.38f, 2.66f}, {-2.38f, -1.38f, 2.66f}}, .016f, dark, .1f);
        for (float x : {.55f, -.45f, -1.45f}) rail.rod({x, -1.38f, 2.2f}, {x, -1.38f, 3.05f}, .017f, dark, 10);
        rail.pipe({{1.42f, -.72f, 1.78f}, {1.42f, -.72f, 2.62f}, {.62f, -.72f, 3.05f}, {.62f, -.72f, 2.2f}}, .017f, dark, .12f);
        rail.pipe({{-2.38f, -1.38f, 3.05f}, {-2.38f, 1.36f, 3.05f}, {-2.38f, 1.36f, 2.2f}}, .019f, dark, .12f);
        for (float y : {-.5f, .45f}) rail.rod({-2.38f, y, 2.2f + (y > -.78f ? .2f : 0)}, {-2.38f, y, 3.05f}, .017f, dark, 10);
        rail.pipe({{-2.38f, -1.38f, 2.66f}, {-2.38f, 1.36f, 2.66f}}, .016f, dark);
        rail.mirror({1.42f, -1.38f, 2.5f}, {1.55f, -1.58f, 2.66f}, dark, chrome);
        rail.lamp({1.5f, -.98f, 1.66f}, X, .13f, dark, chrome, lens);
        rail.beacon({-.6f, 1.1f, 2.2f}, dark, amber);
        // Left entry: kick plate and step below the cab door.
        rail.grating({.95f, 1.52f, 1.16f}, .7f, .2f, dark);
        rail.box({.95f, 1.5f, .98f}, {.42f, .05f, .03f}, dark);
        for (float x : {.76f, 1.14f}) rail.rod({x, 1.5f, .98f}, {x, 1.5f, 1.2f}, .014f, dark, 8);
    }

    void cab() {
        Cab c;
        c.lo = {Vec3{1.66f, 1.47f, 1.34f}, {-.2f, 1.47f, 1.34f}, {-.2f, .53f, 1.34f}, {1.66f, .53f, 1.34f}};
        c.hi = {Vec3{1.4f, 1.43f, 3.08f}, {-.17f, 1.43f, 3.08f}, {-.17f, .57f, 3.08f}, {1.4f, .57f, 3.08f}};
        c.belt = {.3f, .38f, .38f, .16f};
        c.shell = dark;
        c.overhang = .05f;
        operatorStation(c);
        auto a = group("Cab guards and lights", access);
        for (float y : {.72f, 1.28f}) a.lamp({1.43f, y, 3.29f}, {1, 0, -.12f}, .13f, dark, chrome, lens);
        a.mirror({1.6f, 1.47f, 2.35f}, {1.74f, 1.68f, 2.5f}, dark, chrome);
        a.pipe({{1.68f, 1.5f, 1.55f}, {1.76f, 1.55f, 1.6f}, {1.58f, 1.52f, 2.5f}, {1.5f, 1.47f, 2.52f}}, .014f, dark, .05f);
        a.rod({-.1f, .7f, 3.2f}, {-.12f, .7f, 3.62f}, .004f, plastic, 6);
    }

    // Boom centreline and depth at s in [0, 1], foot to nose.
    Vec2 spine(float s) const {
        static constexpr std::array<Vec2, 6> c{Vec2{.55f, 1.70f}, {1.62f, 2.36f}, {2.72f, 2.74f}, {3.92f, 2.82f}, {5.1f, 2.76f}, {6.15f, 2.65f}};
        float k = clampf(s, 0, 1) * 5;
        int i = std::min(4, int(k));
        Vec2 a = c[std::max(0, i - 1)], b = c[i], d = c[i + 1], e = c[std::min(5, i + 2)];
        float t = k - i;
        return (b * 2 + (d - a) * t + (a * 2 - b * 5 + d * 4 - e) * (t * t) + (b * 3 - a - d * 3 + e) * (t * t * t)) * .5f;
    }
    float depth(float s) const {
        return s < .42f ? lerpf(.34f, .82f, smoothstep(-.02f, .42f, s)) : lerpf(.82f, .32f, std::pow((s - .42f) / .58f, 1.15f));
    }
    Vec2 boom(float s, float side) const {
        Vec2 d = unit(spine(std::min(1.f, s + .01f)) - spine(std::max(0.f, s - .01f)));
        return spine(s) - rightOf(d) * (side * .5f * depth(s));
    }

    void frontLinkage() {
        auto a = group("Boom, stick and bucket", tool, .1f), h = group("Work hydraulics", hydraulics, .1f);
        float half = .235f;
        // Box-section boom: webs set in from the flange plates, welded all round.
        Outline web, top, bottom;
        for (int i = 0; i <= 30; i++) {
            float s = .015f + .915f * i / 30;
            top.push_back(boom(s, 1)), bottom.push_back(boom(s, -1));
        }
        web = bottom;
        web.insert(web.end(), top.rbegin(), top.rend());
        a.plate(web, -half, half, paint, .004f, 1);
        a.plate(a.strip(top, .022f), -half - .026f, half + .026f, paint, .004f, 1);
        Outline under(bottom.rbegin(), bottom.rend());
        a.plate(a.strip(under, .022f), -half - .026f, half + .026f, paint, .004f, 1);
        for (float s : sides)
            for (size_t i = 1; i < top.size(); i++) {
                a.weld(v3(top[i - 1] - Vec2{0, .024f}, s * half), v3(top[i] - Vec2{0, .024f}, s * half), paint, .009f);
                a.weld(v3(bottom[i - 1] + Vec2{0, .024f}, s * half), v3(bottom[i] + Vec2{0, .024f}, s * half), paint, .009f);
            }
        for (float s : sides) {
            a.plate(a.lug(nose, .185f, boom(.80f, 1), boom(.80f, -1)), s * .205f, s * .262f, paint, .008f);
            a.plate(a.lug(foot, .2f, boom(.12f, -1), boom(.12f, 1)), s * .22f, s * .29f, paint, .008f);
        }
        a.rod(v3(foot, -.36f), v3(foot, .36f), .13f, cast, 28);
        Vec2 lift = spine(.44f) - Vec2{.02f, .02f};
        a.pin(v3(lift), Y, .07f, .5f, dark, iron);
        a.rod(v3(lift, -.3f), v3(lift, .3f), .16f, paint, 32);

        // Platform brackets carrying the boom foot and lift cylinders.
        auto f = a.as(frame);
        for (float s : sides) {
            f.plate(a.lug(foot, .19f, {.05f, 1.26f}, {1.02f, 1.26f}), s * .31f, s * .36f, dark, .008f);
            f.plate(a.lug({1.42f, 1.42f}, .11f, {1.18f, 1.26f}, {1.56f, 1.26f}), s * .30f, s * .335f, dark);
            f.plate(a.lug({1.42f, 1.42f}, .11f, {1.18f, 1.26f}, {1.56f, 1.26f}), s * .465f, s * .50f, dark);
            h.ram({1.42f, s * .40f, 1.42f}, v3(lift, s * .40f), .082f, .40f, paint, chrome, iron);
        }
        f.pin(v3(foot), Y, .065f, .37f, dark, iron);

        // Stick frame: +X toward the bucket, +Y out of the page, +Z on the cylinder side.
        Vec2 d = unit(hinge - nose), n{-d.y, d.x};
        float reach = length(hinge - nose);
        auto st = a.local(Mat4::from_basis(v3(d), cross(v3(n), v3(d)), v3(n), v3(nose)));
        auto hs = h.local(st.frame);
        Outline arm = fillet({{-.86f, .16f}, {-.8f, .38f}, {-.6f, .40f}, {.25f, .27f}, {reach - .55f, .13f}, {reach + .02f, .11f},
                              {reach + .02f, -.11f}, {reach - .5f, -.15f}, {.45f, -.28f}, {.02f, -.22f}, {-.2f, -.1f}}, .09f, 4);
        st.plate(arm, -.165f, .165f, paint, .006f);
        for (float s : sides) {
            st.plate(fillet({{-.12f, -.2f}, {.42f, -.27f}, {.55f, .1f}, {-.02f, .24f}, {-.22f, .1f}}, .1f), s * .16f, s * .182f, paint);
            st.weld({.5f, s * .166f, .235f}, {reach - .55f, s * .166f, .125f}, paint);
            st.weld({.5f, s * .166f, -.265f}, {reach - .5f, s * .166f, -.14f}, paint);
        }
        st.pin({}, Y, .07f, .275f, dark, iron);
        st.rod({reach, -.21f, 0}, {reach, .21f, 0}, .115f, paint, 28);
        Vec3 tail{-.70f, 0, .27f}, crowd{.18f, 0, .47f}, idle{reach - .5f, 0, .02f}, knee{reach - .42f, 0, .46f};
        for (float s : sides) st.plate(fillet({{-.02f, .2f}, {.42f, .2f}, {.24f, .56f}, {.12f, .56f}}, .05f), s * .1f, s * .13f, paint);
        // Stick ram lies along the boom; bucket ram drives the knee linkage.
        Vec3 bracket = v3(boom(.40f, 1) + Vec2{-.02f, .13f});
        for (float s : sides) {
            Vec2 b{bracket.x, bracket.z};
            a.plate(a.lug(b, .1f, boom(.47f, 1) - Vec2{0, .01f}, boom(.33f, 1) - Vec2{0, .01f}), s * .1f, s * .135f, paint);
        }
        h.ram(bracket, st.frame.transform_point(tail), .088f, .46f, paint, chrome, iron);
        hs.ram(crowd, knee, .075f, .42f, paint, chrome, iron);
        Vec2 k = nose + d * knee.x + n * knee.z, i = nose + d * idle.x + n * idle.z;
        for (float s : sides) {
            a.plate(a.lever(i, k, .085f), s * .19f, s * .235f, dark, .008f);
            a.plate(a.lever(k, link, .085f), s * .10f, s * .155f, dark, .008f);
        }
        a.pin(v3(k), Y, .05f, .25f, dark, iron);
        a.pin(v3(i), Y, .05f, .25f, dark, iron);
        bucket(group("Digging bucket", tool, .06f));

        // Hard lines on the boom back, flexible loops across each pin joint.
        for (int j = 0; j < 4; j++) {
            float y = -.2f + (j < 2 ? j * .05f : .3f + (j - 2) * .05f);
            Path run;
            for (int q = 0; q <= 14; q++) run.push_back(v3(boom(.1f + .72f * q / 14, 1) + Vec2{0, .035f}, y));
            h.pipe(run, .013f, dark, .05f, 8);
            Vec3 e = run.back(), b = run.front(), p1 = st.frame.transform_point({-.25f, y * .7f, .42f}), p2 = st.frame.transform_point({.3f, y * .6f, .33f});
            h.hose({e, e + Vec3{.35f, 0, .05f}, e + Vec3{.8f, 0, .2f + .03f * j}, p1 + Vec3{.12f, 0, .1f}, p2}, .017f);
            h.hose({b, b + Vec3{-.18f, 0, .02f}, {.12f, y, 2.12f + .02f * j}, {-.18f, y * 1.1f, 1.95f}, {-.42f, y, 1.75f}}, .019f);
        }
        for (float q : {.22f, .36f, .56f, .7f}) h.box(v3(boom(q, 1) + Vec2{0, .035f}), {.05f, .5f, .035f}, dark, .006f);
        for (float s : sides) {
            Vec3 port = lerp(Vec3{1.42f, s * .4f, 1.42f}, v3(lift, s * .4f), .12f) + Z * .1f;
            h.hose({port, port + Vec3{-.12f, -s * .02f, .12f}, {1.12f, s * .33f, 1.62f}, {.9f, s * .27f, 1.35f}}, .018f);
            hs.hose({{.32f, s * .05f, .56f}, {.1f, s * .12f, .62f}, {-.1f, s * .16f, .5f}, {.05f, s * .175f, .3f}}, .015f);
            a.local(facing(v3(spine(.62f), s * (half + .001f)), Y * s, X * -s) * Mat4::rotation_z(s * .03f)).stencil("X30", .24f, dark);
            a.as(access).lamp(v3(boom(.3f, 1), s * .33f) - Z * .12f, {1, 0, .1f}, .11f, dark, chrome, lens);
        }
    }

    void bucket(Assembly a) {
        float half = .66f;
        Outline shell = a.spline({{3.72f, .985f}, {4.0f, .97f}, {4.25f, .90f}, {4.47f, .74f}, {4.6f, .52f}, {4.6f, .33f}, {4.5f, .16f}, {4.3f, .05f}, {4.0f, .012f}, {3.5f, .004f}, {3.12f, .012f}});
        a.plate(a.strip(shell, .028f), -half, half, paint, .003f, 1);
        for (float s : sides) {
            Outline cheek = shell;
            cheek.push_back({3.1f, .06f}), cheek.push_back({3.28f, .5f}), cheek.push_back({3.62f, .93f});
            a.plate(cheek, s * half, s * (half + .026f), paint, .006f);
            a.plate({{3.06f, .035f}, {3.16f, .035f}, {3.35f, .5f}, {3.68f, .93f}, {3.6f, .965f}, {3.24f, .5f}}, s * (half + .02f), s * (half + .045f), iron, .006f);
            a.plate(fillet({{3.0f, .1f}, {3.22f, .12f}, {3.38f, .4f}, {3.2f, .42f}}, .02f), s * (half + .045f), s * (half + .068f), iron, .005f);
            for (Vec2 b : {Vec2{3.2f, .2f}, Vec2{3.29f, .36f}}) a.bolt(v3(b, s * (half + .068f)), Y * s, .02f, false);
            // Hinge ears straddle the stick nose and the push link.
            Outline ear = fillet({{3.82f, .96f}, {3.94f, 1.22f}, {4.12f, 1.31f}, {4.28f, 1.2f}, {4.62f, .88f}, {4.6f, .7f}, {4.44f, .74f}, {4.25f, .88f}}, .06f);
            a.plate(ear, s * .225f, s * .265f, paint, .008f);
        }
        a.pin(v3(hinge), Y, .055f, .285f, dark, iron);
        a.pin(v3(link), Y, .05f, .285f, dark, iron);
        for (float y : {-.5f, -.25f, 0.f, .25f, .5f}) {
            Outline runner = a.spline({{4.625f, .5f}, {4.62f, .32f}, {4.51f, .145f}, {4.3f, .033f}, {4.0f, -.004f}, {3.5f, -.012f}}, 4);
            a.plate(a.strip(runner, -.02f), y - .03f, y + .03f, iron, .004f, 1);
        }
        a.plate({{2.98f, .012f}, {3.42f, -.006f}, {3.42f, .034f}, {3.02f, .044f}}, -half - .02f, half + .02f, iron, .006f);
        for (int i = 0; i < 5; i++) {
            float y = (i - 2) * .305f, lift = .006f;
            a.plate({{3.2f, .062f}, {2.98f, .072f}, {2.9f, .06f}, {2.9f, .004f}, {3.2f, -.012f}}, y - .055f, y + .055f, cast, .012f, 2);
            a.plate({{2.96f, .066f + lift}, {2.72f, .026f + lift}, {2.71f, .012f}, {2.96f, -.006f}}, y - .042f, y + .042f, iron, .014f, 2);
            a.rod({2.93f, y - .062f, .036f}, {2.93f, y + .062f, .036f}, .012f, iron, 10);
        }
        // Spoil left in the bowl after the last pass.
        Vec3 offset = Rng(seed.child("spoil")).unit_sphere() * 9;
        a.patch(26, 40, caked, [&](float u, float v) {
            float x = lerpf(3.3f, 4.585f, u), y = (2 * v - 1) * (half - .004f);
            float z = .05f + .40f * smoothstep(0, 1, u) + .05f * fbm(Vec3{x, y, 0} * 3 + offset, 4) - .06f * bell((1 - std::abs(2 * v - 1)) / .15f) * u;
            return Vec3{x, y, z};
        });
    }

    void build() {
        scour = [](Vec3 p) {
            if (p.x < 2.7f || p.z > 1.1f) return 0.f;
            return .95f - .95f * p.z + (std::abs(p.y) < .64f && p.x < 4.4f ? .45f : 0);
        };
        undercarriage();
        upperStructure();
        cab();
        frontLinkage();
        workSurface({-3.75f, -2.2f}, {7.25f, 2.2f}, [&](float x, float y) {
            // Cleat marks trail behind the tracks; displaced fines bank up outside.
            float side = std::abs(std::abs(y) - gauge), z = 0;
            if (std::abs(x) < 3.6f) {
                float rut = 1 - smoothstep(.27f, .36f, side);
                float bars = .5f + .5f * std::sin(kTwoPi * x / (pitch / 3));
                z -= rut * (.016f + (std::abs(x) > 2.2f ? .014f * bars : 0));
                z += .022f * bell((side - .42f) / .09f);
            }
            return z + .05f * bell((x - 2.62f) / .16f) * bell(y / .62f);
        });
        asset.terrain_hint.preferred_camera_dist = 13.2f;
        asset.terrain_hint.preferred_target_z = 1.75f;
        complete(30100);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "hydraulic_crawler_excavator";
    out.category = "vehicle.construction";
    Excavator{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("hydraulic_crawler_excavator", "vehicle.construction",
                    "30 t hydraulic crawler excavator with triple-grouser tracks, slewing upper house and curled digging bucket",
                    generate_asset)
