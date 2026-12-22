#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
    // Convex armour casting or weldment through the given corners. Every edge
    // is chamfered by an extra cutting plane, as on ground plate. `cuts` holds
    // {outward normal, point} pairs that trim the block before chamfering.
    void solid(std::vector<Vec3> pts, Mat mat, float bevel = .012f, const std::vector<std::array<Vec3, 2>>& cuts = {}) const {
        struct Plane {
            Vec3 n;
            float d;
        };
        std::vector<Plane> planes;
        for (size_t i = 0; i < pts.size(); i++)
            for (size_t j = i + 1; j < pts.size(); j++)
                for (size_t k = j + 1; k < pts.size(); k++) {
                    Vec3 n = cross(pts[j] - pts[i], pts[k] - pts[i]);
                    if (length(n) < 1e-6f) continue;
                    n = normalize(n);
                    float d = dot(n, pts[i]), lo = 0, hi = 0;
                    for (Vec3 p : pts) lo = std::min(lo, dot(n, p) - d), hi = std::max(hi, dot(n, p) - d);
                    if (lo < -1.5e-3f && hi > 1.5e-3f) continue;
                    if (hi > 1.5e-3f) n = -n, d = -d;
                    bool seen = std::any_of(planes.begin(), planes.end(), [&](Plane q) { return dot(q.n, n) > .9995f; });
                    if (!seen) planes.push_back({n, d});
                }
        if (!cuts.empty()) {
            for (auto c : cuts) planes.push_back({normalize(c[0]), dot(normalize(c[0]), c[1])});
            pts.clear();
            for (size_t i = 0; i < planes.size(); i++)
                for (size_t j = i + 1; j < planes.size(); j++)
                    for (size_t k = j + 1; k < planes.size(); k++) {
                        Vec3 a = planes[i].n, b = planes[j].n, c = planes[k].n;
                        float det = dot(a, cross(b, c));
                        if (std::abs(det) < 1e-4f) continue;
                        Vec3 p = (cross(b, c) * planes[i].d + cross(c, a) * planes[j].d + cross(a, b) * planes[k].d) / det;
                        bool inside = std::all_of(planes.begin(), planes.end(), [&](Plane q) { return dot(q.n, p) < q.d + 1e-3f; });
                        bool fresh = std::none_of(pts.begin(), pts.end(), [&](Vec3 q) { return length_sq(p - q) < 1e-6f; });
                        if (inside && fresh) pts.push_back(p);
                    }
        }
        size_t sharp = planes.size();
        for (size_t i = 0; i < sharp && bevel > 0; i++)
            for (size_t j = i + 1; j < sharp; j++) {
                Vec3 a = planes[i].n, b = planes[j].n, on{};
                int shared = 0;
                for (Vec3 p : pts)
                    if (std::abs(dot(a, p) - planes[i].d) < 3e-3f && std::abs(dot(b, p) - planes[j].d) < 3e-3f) on = p, shared++;
                if (shared < 2 || dot(a, b) > .996f) continue;
                Vec3 n = normalize(a + b);
                planes.push_back({n, dot(n, on) - bevel * .5f * length(a - b)});
            }
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (size_t i = 0; i < planes.size(); i++) {
            auto b = Basis::from_normal(planes[i].n);
            Vec3 o = b.normal * planes[i].d;
            Path face{o - b.tangent * 40 - b.bitangent * 40, o + b.tangent * 40 - b.bitangent * 40, o + b.tangent * 40 + b.bitangent * 40,
                      o - b.tangent * 40 + b.bitangent * 40};
            for (size_t j = 0; j < planes.size() && face.size() > 2; j++) {
                if (j == i) continue;
                Path kept;
                for (size_t k = 0; k < face.size(); k++) {
                    Vec3 p = face[k], q = face[(k + 1) % face.size()];
                    float u = dot(planes[j].n, p) - planes[j].d, v = dot(planes[j].n, q) - planes[j].d;
                    if (u <= 0) kept.push_back(p);
                    if ((u < 0 && v > 0) || (u > 0 && v < 0)) kept.push_back(lerp(p, q, u / (u - v)));
                }
                face = std::move(kept);
            }
            if (face.size() < 3) continue;
            uint32_t base = m.positions.size();
            for (Vec3 p : face) {
                m.positions.push_back(p);
                m.normals.push_back(planes[i].n);
                m.uvs.push_back({dot(p, b.tangent), dot(p, b.bitangent)});
            }
            for (uint32_t k = 2; k < face.size(); k++) m.indices.insert(m.indices.end(), {base, base + k - 1, base + k});
        }
        add(m);
    }
    // Bent-rod grab handle between two feet.
    void handle(Vec3 p, Vec3 q, Vec3 out, Mat mat, float reach = .06f, float r = .009f) const {
        pipe({p, p + out * reach, q + out * reach, q}, r, mat, .025f, 8);
    }
    // Tow shackle hanging in a pair of lugs; `out` points away from the plate.
    void shackle(Vec3 p, Vec3 out, float size, Mat lugs, Mat bow) const {
        auto a = local(facing(p, out, Z));
        for (float s : sides) a.box({0, s * size * .55f, size * .2f}, {size * 1.1f, size * .26f, size * 1.4f}, lugs, .006f);
        Path loop;
        for (int i = 0; i <= 12; i++) {
            float t = kPi * i / 12;
            loop.push_back({-size * 1.5f * std::sin(t) - (i % 12 ? size * .35f : 0), size * .34f * std::cos(t), size * (.5f + .55f * std::sin(t))});
        }
        a.pipe(loop, size * .16f, bow, .02f, 10);
        a.rod({0, -size * .85f, size * .5f}, {0, size * .85f, size * .5f}, size * .18f, bow, 14);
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
            {'B', {{{0, 3.7}, {3, 3.7}, {4, 4.6}, {4, 6}, {3, 7}, {0, 7}, {0, 0}, {3, 0}, {4, 1}, {4, 2.8}, {3, 3.7}}}},
            {'C', {{{4, 6}, {3, 7}, {1, 7}, {0, 6}, {0, 1}, {1, 0}, {3, 0}, {4, 1}}}},
            {'R', {{{0, 0}, {0, 7}, {3, 7}, {4, 6}, {4, 4.4}, {3, 3.4}, {0, 3.4}}, {{2, 3.4}, {4, 0}}}},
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
    CurveSet hoses = tubing("Hoses, cables and lashings"), whips = tubing("Whip antennas");
    Fasteners bolts{};

    static CurveSet tubing(const char* name) {
        CurveSet set;
        set.name = name;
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
        m.coat_roughness = std::max(.2f + .2f * wear, rough - .2f);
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
    // Chemical agent resistant coating. Green 383 tracks foliage past the red
    // edge, so an olive vehicle stays bright at 850 nm.
    struct Coating {
        Vec3 rgb;
        float nir;
    };
    Coating carc(float tone = 1) const {
        bool desert = params.get_string("camo", "olive") == "desert";
        auto c = desert ? Coating{{.240f, .172f, .090f}, .41f} : Coating{{.050f, .056f, .030f}, .36f};
        return {c.rgb * tone, c.nir * (.6f + .4f * tone)};
    }
    Mat coating(const char* name, float tone, float rough) {
        auto c = carc(tone);
        Mat id = finish(name, c.rgb, c.nir, rough, 0, 0, {tone < .6f ? .5f : 1.f, 1});
        // Coarse flatting pigment scatters most of the interface reflection.
        auto m = asset.custom_materials.get(id);
        m.ior = 1.3f;
        return asset.custom_materials.set_material(m);
    }

    Vec3 soil = Vec3{.205f, .148f, .096f} * (1 - .52f * wet);
    Mat paint = coating("carc_topcoat", 1, .84f);
    Mat patch = coating("carc_repaint", .80f, .88f);
    Mat tread = coating("carc_antislip", .52f, .95f);
    Mat dark = finish("phosphated_steel", {.028f, .028f, .029f}, .045f, .56f, .15f, 0, {1, .6f});
    Mat plastic = finish("moulded_polymer", {.017f, .017f, .017f}, .035f, .66f, 0, 0, {.9f, 0});
    Mat black = finish("shadow_gap", {.004f, .004f, .004f}, .006f, .95f, 0, 0, {.2f, 0});
    Mat iron = finish("abraded_steel", {.24f, .228f, .212f}, .28f, .42f, .8f, 0, {.8f, 0});
    Mat cast = finish("oxidised_casting", {.082f, .058f, .042f}, .13f, .68f, .35f, 0, {1.1f, 0});
    Mat chrome = finish("hard_chrome", {.62f, .635f, .65f}, .66f, .13f, .97f, 0, {.12f, 0});
    Mat zinc = finish("zinc_plate", {.20f, .197f, .18f}, .26f, .5f, .6f, 0, {.8f, 0});
    Mat rubber = finish("hose_rubber", {.017f, .016f, .016f}, .04f, .7f, 0, 0, {.6f, 0});
    Mat pads = finish("track_pad_rubber", {.027f, .026f, .025f}, .05f, .8f, 0, 0, {.8f, 0});
    Mat red = finish("reflector_red", {.26f, .010f, .009f}, .34f, .34f, 0, .5f, {.6f, 0});
    Mat amber = finish("marker_amber", {.50f, .15f, .010f}, .45f, .3f, 0, .5f, {.4f, 0});
    Mat ink = finish("stencil_black", {.022f, .022f, .021f}, .05f, .86f, 0, 0, {1, 0});
    Mat fabric = finish("seat_cordura", {.036f, .037f, .027f}, .22f, .92f, 0, 0, {.5f, 0});
    Mat webbing = finish("nylon_webbing", {.052f, .053f, .034f}, .30f, .9f, 0, 0, {.8f, 0});
    Mat timber = finish("ash_tool_handle", {.21f, .135f, .070f}, .42f, .78f, 0, 0, {.8f, 0});
    Mat caked = finish("caked_soil", soil, .25f, .93f, 0, 0, {0, 0});
    Mat glass = clear("ballistic_glass", .5f);
    Mat lens = clear("lamp_lens", .98f);

    PartId body = asset.register_part("Armoured hull and bodywork", "vehicle.body");
    PartId frame = asset.register_part("Chassis frame", "vehicle.chassis");
    PartId cabin = asset.register_part("Crew station", "vehicle.interior");
    PartId glazing = asset.register_part("Ballistic glazing", "vehicle.glass");
    PartId turret = asset.register_part("Turret and mission equipment", "vehicle.implement");
    PartId running = asset.register_part("Running gear", "vehicle.wheel");
    PartId fittings = asset.register_part("External fittings", "vehicle.trim");
    PartId ground = asset.register_part("Compacted hardstand", "ground.gravel");

    Assembly group(const char* name, PartId part, float refineTo = .11f) {
        asset.meshes.reserve(64); // Assemblies keep references to their mesh.
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        detail.push_back(refineTo);
        return {m, hoses, bolts, part};
    }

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

    // --- Run-flat tactical tyre and rim --------------------------------------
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
        Mat side = finish("tyre_sidewall", {.021f, .020f, .0195f}, .045f, .82f, 0, 0, {.5f, 0});
        Mat crown = finish("tyre_lug_face", {.030f, .029f, .028f}, .055f, .78f, 0, 0, {.3f, 0});
        Prototype proto;
        proto.name = "Run-flat tactical wheel";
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
        n.boltRing(Y * (face + .026f), Y, hub * .85f, 10, .075f * r, false);
        n.boltRing(Y * (nose - .003f), Y, hub * .42f, 8, .038f * r, false);
        for (auto& xf : studs.steel) {
            auto s = a.local(xf);
            s.rod({}, Z * .22f, .95f, zinc, 12), s.rod(Z * .22f, Z * 1.15f, .8f, zinc, 6), s.rod({}, Z * 1.45f, .5f, zinc, 8);
        }
        a.rod(Vec3{.72f * r, face + .01f, 0}, Vec3{.8f * r, face + .09f, 0}, .008f, zinc, 8);
        return asset.add_prototype(std::move(proto));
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
        auto a = group("Rutted gravel and compacted dirt", ground, 0);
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
        // Dried crust is paler than the compacted, traffic-darkened running lines.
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

    // Spring-based fibreglass whip that bows under its own weight.
    void whip(Assembly a, Vec3 p, float height, Vec3 lean) {
        a.rod(p - Z * .04f, p + Z * .05f, .05f, paint, 20);
        a.rod(p + Z * .05f, p + Z * .09f, .03f, plastic, 16);
        for (int i = 0; i < 7; i++) a.rod(p + Z * (.09f + .013f * i), p + Z * (.099f + .013f * i), .024f, dark, 14);
        a.rod(p + Z * .18f, p + Z * .26f, .014f, dark, 10, .009f);
        Path line;
        std::vector<float> radii;
        for (int i = 0; i <= 14; i++) {
            float t = i / 14.f;
            line.push_back(a.frame.transform_point(p + Z * (.25f + (height - .25f) * t * (1 - .06f * t * t)) + lean * (height * t * t * (1 + 1.6f * env.wind_damage))));
            radii.push_back(lerpf(.0075f, .0032f, t));
        }
        whips.add_strand(line, radii);
    }
    // Suspension seat with a slab-sided back; `p` is on the floor under the cushion.
    void seat(Assembly a, Vec3 p) const {
        a.pad(p + Z * .16f, {.34f, .36f, .3f}, .04f, dark);
        a.pad(p + Z * .36f, {.46f, .46f, .12f}, .05f, fabric);
        auto back = a.local(at(p + Vec3{-.22f, 0, .40f}) * Mat4::rotation_y(-.14f));
        back.pad({0, 0, .30f}, {.11f, .44f, .58f}, .045f, fabric);
        back.pad({0, 0, .67f}, {.09f, .26f, .16f}, .04f, fabric);
        for (float s : sides) back.box({.062f, s * .11f, .3f}, {.008f, .045f, .56f}, webbing, .002f);
    }
    void steering(Assembly a, Vec3 hub, float tilt) const {
        auto w = a.local(at(hub) * Mat4::rotation_y(-tilt));
        Path rim;
        for (int i = 0; i <= 28; i++) rim.push_back({.21f * std::cos(kTwoPi * i / 28), .21f * std::sin(kTwoPi * i / 28), 0});
        w.pipe(rim, .015f, plastic, .001f, 8);
        for (int i = 0; i < 3; i++) w.rod({}, {.21f * std::cos(2.094f * i), .21f * std::sin(2.094f * i), 0}, .011f, plastic, 8);
        w.pad({0, 0, .01f}, {.1f, .1f, .05f}, .03f, plastic);
        w.rod({}, {0, 0, -.4f}, .03f, plastic, 10);
    }
    // Flat-glass upper cab between two level rectangles. `bays` splits each side
    // from the windshield back; a negative share is an opaque armour panel.
    struct Ring {
        float rear, front, half, z;
    };
    void greenhouse(Assembly a, Ring lo, Ring hi, const std::vector<float>& bays, int panes, float border, bool rearGlass) {
        auto quad = [&](Vec3 p0, Vec3 p1, Vec3 q0, Vec3 q1, float u0, float u1, bool window, float edge) {
            panel(a, {lerp(p0, p1, u0), lerp(p0, p1, u1), lerp(q0, q1, u1), lerp(q0, q1, u0)}, edge, paint, window ? glass : paint, window ? .035f : .02f);
        };
        for (float s : sides) {
            Vec3 pf{lo.front, s * lo.half, lo.z}, pr{lo.rear, s * lo.half, lo.z}, qf{hi.front, s * hi.half, hi.z}, qr{hi.rear, s * hi.half, hi.z};
            float u = 0;
            for (float b : bays) {
                float v = u + std::abs(b);
                if (s > 0) quad(pf, pr, qf, qr, u, v, b > 0, border);
                else quad(pr, pf, qr, qf, 1 - v, 1 - u, b > 0, border);
                u = v;
            }
            for (auto [p, q] : {std::pair{pf, qf}, std::pair{pr, qr}}) a.rod(p, q, .022f, paint, 12);
        }
        Vec3 pl{lo.front, -lo.half, lo.z}, pr{lo.front, lo.half, lo.z}, ql{hi.front, -hi.half, hi.z}, qr{hi.front, hi.half, hi.z};
        for (int i = 0; i < panes; i++) quad(pl, pr, ql, qr, float(i) / panes, float(i + 1) / panes, true, border);
        Vec3 bl{lo.rear, lo.half, lo.z}, br{lo.rear, -lo.half, lo.z}, tl{hi.rear, hi.half, hi.z}, tr{hi.rear, -hi.half, hi.z};
        if (rearGlass)
            for (int i = 0; i < 3; i++) quad(bl, br, tl, tr, i / 3.f, (i + 1) / 3.f, i != 1, border * 1.4f);
        else
            quad(bl, br, tl, tr, 0, 1, false, border);
    }
    // Driven beam axle on parabolic leaf springs hung from the frame at `rail`.
    void beamAxle(Assembly a, float x, float z, float track, float rail) const {
        auto f = a.local(at({x, 0, z}));
        f.turned({{-track, 0}, {-track, .15f}, {-track + .1f, .15f}, {-track + .14f, .09f}, {-.26f, .105f}, {-.17f, .2f}, {.17f, .2f}, {.26f, .105f}, {track - .14f, .09f}, {track - .1f, .15f}, {track, .15f}, {track, 0}}, dark, 28);
        f.rod({.26f, 0, .03f}, {-.24f, 0, .03f}, .085f, dark, 18);
        for (float s : sides) {
            for (int k = 0; k < 4; k++) {
                float reach = .56f - .1f * k;
                f.plate(f.strip({{-reach, .22f - .02f * k}, {-reach * .5f, .155f - .018f * k}, {0, .135f - .018f * k}, {reach * .5f, .155f - .018f * k}, {reach, .22f - .02f * k}}, .016f), s * .46f - .04f, s * .46f + .04f, iron, .003f, 1);
            }
            for (float k : sides) {
                f.box({k * .56f, s * .46f, rail - z - .06f}, {.07f, .07f, std::max(.06f, rail - z - .16f)}, dark, .01f);
                f.pipe({{k * .055f, s * .40f, .17f}, {k * .055f, s * .40f, -.1f}, {k * .055f, s * .52f, -.1f}, {k * .055f, s * .52f, .17f}}, .011f, iron, .03f, 8);
            }
            f.rod({.16f, s * .60f, -.02f}, {.24f, s * .56f, rail - z}, .035f, paint, 16);
        }
    }
    // Flat-faced cab-over with a split windshield. Doors open in the front share.
    struct CabBox {
        float rear, front, half, floor, belt, roof;
        float rake = .12f, lean = .10f;
    };
    void tacticalCab(const CabBox& c, const std::string& number) {
        auto a = group("Armoured cab", body, .1f), in = group("Cab interior", cabin, 0), t = group("Cab fittings", fittings);
        float mid = (c.rear + c.front) * .5f, len = c.front - c.rear, tall = c.belt - c.floor;
        // Lower shell: floor, walls and a chamfered nose plate.
        a.box({mid, 0, c.floor + .03f}, {len, 2 * c.half, .06f}, dark, .01f);
        a.box({c.rear + .03f, 0, c.floor + tall * .5f}, {.06f, 2 * c.half, tall}, paint, .008f);
        a.solid({{c.front - .09f, -c.half, c.floor}, {c.front - .09f, c.half, c.floor}, {c.front, -c.half + .10f, c.floor}, {c.front, c.half - .10f, c.floor}, {c.front - .09f, -c.half, c.belt}, {c.front - .09f, c.half, c.belt},
                 {c.front, -c.half + .10f, c.belt}, {c.front, c.half - .10f, c.belt}}, paint, .01f);
        for (float s : sides) a.box({mid - .03f, s * (c.half - .03f), c.floor + tall * .5f}, {len - .1f, .06f, tall}, paint, .008f);
        Ring lo{c.rear, c.front - .02f, c.half - .02f, c.belt}, hi{c.rear + .04f, c.front - c.rake, c.half - c.lean, c.roof - .08f};
        constexpr float door = .66f;
        greenhouse(a, lo, hi, {door, -(1 - door)}, 2, .058f, false);
        // Belt moulding hides the joint between shell and glazing.
        for (float s : sides) a.box({mid, s * (c.half - .012f), c.belt}, {len - .03f, .03f, .035f}, patch, .006f);
        a.box({c.front - .012f, 0, c.belt}, {.035f, 2 * c.half - .1f, .035f}, patch, .006f);
        // Roof armour with a falling front edge and a hinged observation hatch.
        float w = hi.half + .035f;
        a.solid({{c.rear, -w, c.roof - .09f}, {c.rear, w, c.roof - .09f}, {hi.front + .07f, -w, c.roof - .09f}, {hi.front + .07f, w, c.roof - .09f}, {c.rear, -w + .06f, c.roof}, {c.rear, w - .06f, c.roof},
                 {hi.front - .1f, -w + .06f, c.roof}, {hi.front - .1f, w - .06f, c.roof}}, paint, .014f);
        auto up = Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1});
        Vec3 h{mid - .06f, -.36f * c.half, c.roof};
        a.local(at(h) * up).turned({{-.01f, .43f}, {.05f, .425f}, {.065f, .40f}, {.065f, .36f}, {.075f, .355f}, {.105f, .33f}, {.11f, 0}}, patch, 48);
        a.box(h + Vec3{-.42f, 0, .05f}, {.14f, .28f, .06f}, dark, .012f);
        t.handle(h + Vec3{.14f, -.1f, .10f}, h + Vec3{.14f, .1f, .10f}, Z, dark, .045f);
        a.slab(fillet({{c.rear + .12f, .12f}, {hi.front - .22f, .12f}, {hi.front - .22f, w - .16f}, {c.rear + .12f, w - .16f}}, .05f, 3), c.roof - .005f, c.roof + .006f, tread, .002f, 1);
        for (float y : {-.75f, -.12f, 0.f, .12f, .75f}) t.pad({hi.front - .02f, y * c.half, c.roof + .005f}, {.05f, .08f, .04f}, .014f, amber);
        for (float s : sides) {
            auto m = a.mirrored(s), f = t.mirrored(s);
            float x1 = c.front - .13f, x0 = c.front - door * len + .02f, z0 = c.floor + .04f;
            // Door skin stands proud on heavy strap hinges.
            m.plate(fillet({{x0, z0}, {x1, z0}, {x1, c.belt - .04f}, {x0, c.belt - .04f}}, .05f, 4), c.half - .005f, c.half + .026f, paint, .008f);
            for (float z : {z0 + .12f, c.belt - .16f}) {
                f.box({x1 - .06f, c.half + .034f, z}, {.26f, .022f, .06f}, patch, .006f);
                f.rod({x1 + .06f, c.half + .035f, z - .05f}, {x1 + .06f, c.half + .035f, z + .05f}, .02f, dark, 14);
                for (float k : {.02f, -.1f, -.16f}) f.bolt({x1 + k - .02f, c.half + .045f, z}, Y, .012f);
            }
            f.box({x0 + .12f, c.half + .032f, c.belt - .17f}, {.16f, .02f, .07f}, dark, .008f);
            f.rod({x0 + .07f, c.half + .055f, c.belt - .17f}, {x0 + .18f, c.half + .055f, c.belt - .17f}, .012f, iron, 10);
            f.handle({x0 - .07f, c.half - .01f, c.floor + .3f}, {x0 - .09f, c.half - .07f, c.belt + .42f}, Y, dark, .055f, .011f);
            m.local(facing({c.rear + (x0 - c.rear) * .45f, c.half + .012f, c.floor + tall * .5f}, Y, -X)).louvre(std::max(.16f, (x0 - c.rear) * .5f), tall * .5f, 6, patch, paint, black, .012f);
            // Convoy mirrors on a braced loop ahead of the door.
            Vec3 e{c.front - .16f, c.half + .30f, c.belt + .46f};
            f.pipe({{c.front - .12f, c.half - .02f, c.belt + .06f}, {e.x, e.y, c.belt + .08f}, {e.x, e.y, c.belt + .74f}, {hi.front - .03f, hi.half, c.roof - .12f}}, .013f, dark, .07f);
            f.pad(e, {.06f, .2f, .36f}, .025f, dark);
            f.box(e - X * .032f, {.003f, .17f, .32f}, chrome, 0);
            f.pad({e.x, e.y, c.belt + .16f}, {.05f, .17f, .15f}, .022f, dark);
            // Wiper swept across the pane
            Vec3 n = normalize(Vec3{c.roof - .08f - c.belt, 0, c.rake - .02f});
            auto pane = [&](float y, float v) { return Vec3{lerpf(lo.front, hi.front, v), y, lerpf(c.belt, c.roof - .08f, v)} + n * .02f; };
            f.rod(pane(.55f * c.half, .02f) + n * .01f, pane(.36f * c.half, .48f) + n * .012f, .008f, plastic, 8);
            f.rod(pane(.30f * c.half, .20f), pane(.42f * c.half, .78f), .009f, plastic, 6);
            in.box({mid + .06f, s * (c.half - .08f), c.belt - .16f}, {len * .6f, .06f, .09f}, plastic, .02f);
        }
        a.local(facing({c.front + .001f, -.62f * c.half, c.floor + .2f}, X, Y)).stencil(number, .12f, ink);
        for (float y : {-.42f, .42f}) {
            seat(in, {mid - .22f, y * c.half * 1.22f, c.floor + .06f});
            t.pipe({{c.front - .01f, y * c.half - .16f, c.belt - .1f}, {c.front + .055f, y * c.half - .16f, c.belt - .1f}, {c.front + .055f, y * c.half + .16f, c.belt - .1f}, {c.front - .01f, y * c.half + .16f, c.belt - .1f}}, .010f, dark, .03f, 8);
        }
        in.pad({c.front - .24f, 0, c.belt - .12f}, {.32f, 2 * c.half - .2f, .22f}, .06f, plastic);
        in.pad({mid - .1f, 0, c.floor + .28f}, {len * .62f, .42f, .5f}, .08f, plastic);
        steering(in, {c.front - .50f, .51f * c.half, c.belt + .06f}, .62f);
    }
    // --- Weathering ------------------------------------------------------------
    // Recolour a refined mesh from its baked exposure: dust settles on ledges and
    // in crevices, splash fades with height, edges chip and runoff leaves streaks.
    void weather(Mesh& m, bool prototype, Vec3 offset) {
        std::vector<Mat> owner(m.positions.size());
        for (size_t f = 0; f < m.triangle_count(); f++)
            for (int k = 0; k < 3; k++) owner[m.indices[3 * f + k]] = m.face_materials[f];
        std::vector<float> cover(m.positions.size());
        m.vertex_albedo.resize(m.positions.size());
        Vec3 bare{.105f, .083f, .064f}, grease{.018f, .015f, .013f};
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i] + offset, n = m.normals[i];
            auto& a = m.attrs[i];
            auto r = owner[i] < response.size() ? response[owner[i]] : Response{0, 0};
            auto& mat = asset.custom_materials.get(owner[i]);
            Vec3 rgb = mat.reflectance.to_linear_srgb();
            float nir = mat.reflectance.nir_850nm(), h = std::max(0.f, m.positions[i].z);
            float coarse = fbm(p * 1.9f, 4), fine = fbm(p * 11, 3), crevice = 1 - a.ao;
            float dust, run = 0;
            if (prototype) {
                h = 1;
                dust = wear * (.16f + .95f * crevice + .5f * coarse + .55f * fine);
            } else {
                float low = std::exp(-h * 1.25f), up = smoothstep(.35f, .95f, n.z);
                dust = wear * (.03f + .72f * low + .17f * up * a.sky_exposure + .5f * crevice * (.25f + std::exp(-h * .6f)) +
                               (.22f + .6f * low) * (coarse + .7f * fine));
                run = smoothstep(.12f, .5f, gradient_noise(p * Vec3{13, 13, .9f}) + .2f * fine);
                run *= a.drip_factor * (1 - std::abs(n.z));
                dust += wear * .2f * run;
            }
            dust = saturate(dust) * r.dust * (1 - .35f * wet);
            if (r.chip > 0) {
                // Chalked coating, oily seams, then primer and bare steel along proud edges.
                rgb = lerp(rgb, Vec3(luminance(rgb)) * .4f + rgb * .7f, .14f * wear * a.sky_exposure);
                rgb = rgb * (1 + .30f * wear * coarse) * (1 - .35f * wear * run);
                rgb = lerp(rgb, grease, .55f * wear * smoothstep(.55f, .95f, crevice + .3f * coarse));
                float chip = smoothstep(.34f, .5f, fine * 1.5f + 1.2f * std::max(0.f, a.curvature) + .22f * std::exp(-h) - .17f);
                rgb = lerp(rgb, bare, .6f * wear * chip * r.chip);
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
            a.drip_factor = 0; // Runoff is already painted in, so keep the wet film off matte finishes.
            a.moisture = .25f * wet * dust;
        }
        // Heavy deposits kill the gloss of whatever they cover.
        for (size_t f = 0; f < m.triangle_count(); f++) {
            float t = (cover[m.indices[3 * f]] + cover[m.indices[3 * f + 1]] + cover[m.indices[3 * f + 2]]) / 3;
            Mat id = m.face_materials[f];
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
            Mat mat = painted ? paint : zinc;
            a.rod({}, Z * .16f, .98f, mat, 12);
            a.rod(Z * .16f, Z * .72f, .8f, mat, 6);
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(p));
            for (auto& xf : list) g.add(xf);
            asset.instances.push_back(std::move(g));
        }
        for (CurveSet* set : {&hoses, &whips}) {
            if (set->empty()) continue;
            set->material = rubber;
            set->part = fittings;
            asset.curves.push_back(std::move(*set));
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

// 8x8 heavy tactical truck with a command shelter, generator and an elevated
// phased-array radar on a braced mast, deployed on outriggers. +X faces the cab.
struct RadarTruck : Machine {
    static constexpr float radius = .665f, sink = .018f, axle = radius - sink, gauge = 1.065f;
    static constexpr float stations[]{4.02f, 2.58f, -2.85f, -4.27f};
    static constexpr float deck = 1.40f, mastX = -2.02f;
    float azimuth = deg_to_rad(params.get_float("radar_azimuth_deg", 64)), tilt = deg_to_rad(clampf(params.get_float("radar_tilt_deg", 12), 0, 45));

    void chassis() {
        uint32_t id = wheel({radius, .425f, .285f, 23, .026f, .62f, .085f, .15f, sink});
        InstanceGroup g;
        g.prototype_index = id;
        auto a = group("Axles and suspension", running, .13f);
        for (float x : stations) {
            for (float s : sides) g.add(at({x, s * gauge, axle}) * Mat4::rotation_z(s < 0 ? kPi : 0));
            beamAxle(a, x, axle, .84f, 1.04f);
        }
        asset.instances.push_back(std::move(g));
        a.rod({2.58f, 0, axle + .1f}, {-4.27f, 0, axle + .1f}, .055f, cast, 16);
        auto f = group("Chassis frame and deck", frame, .18f), t = group("Chassis fittings", fittings);
        for (float s : sides) {
            f.box({-.15f, s * .43f, 1.12f}, {9.9f, .09f, .30f}, dark, .012f);
            for (int i = 0; i < 26; i++) f.bolt({4.6f - .38f * i, s * .476f, 1.19f}, Y * s, .016f);
        }
        for (float x : {4.6f, 3.3f, 1.6f, .3f, -1.0f, -2.1f, -3.5f, -4.9f}) f.box({x, 0, 1.12f}, {.10f, .84f, .22f}, dark, .01f);
        f.box({-1.12f, 0, deck - .06f}, {8.14f, 2.46f, .09f}, patch, .012f);
        for (float x : {2.4f, .9f, -.6f, -2.1f, -3.6f, -4.9f}) f.box({x, 0, 1.27f}, {.08f, 2.30f, .10f}, dark, .008f);
        for (float s : sides) {
            f.box({-1.12f, s * 1.225f, deck - .07f}, {8.16f, .05f, .14f}, paint, .01f);
            auto m = f.mirrored(s), k = t.mirrored(s);
            // Folded fenders over each axle pair
            for (auto c : {Vec2{2.58f, 2.58f}, Vec2{-2.85f, -4.27f}})
                m.plate(m.strip({{c.y - .78f, .95f}, {c.y - .62f, 1.24f}, {c.y - .42f, 1.345f}, {c.x + .42f, 1.345f}, {c.x + .62f, 1.24f}, {c.x + .78f, .95f}}, .014f), .82f, 1.27f, plastic, .004f, 1);
            // Fuel cell, battery box and air reservoirs between the axle groups
            if (s > 0) {
                m.plate(fillet({{.05f, .62f}, {1.16f, .62f}, {1.16f, 1.22f}, {.05f, 1.22f}}, .12f, 6), .62f, 1.2f, paint, .03f, 3);
                for (float x : {.28f, .93f}) m.box({x, .92f, .915f}, {.05f, .61f, .65f}, dark, .01f);
                k.local(at({.6f, 1.02f, 1.21f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .07f}, {.05f, .07f}, {.06f, .055f}, {.06f, 0}}, dark, 24);
            } else {
                m.box({.72f, .92f, .94f}, {.80f, .54f, .50f}, paint, .02f);
                k.box({.72f, 1.195f, .98f}, {.70f, .012f, .36f}, patch, .004f);
                for (float z : {.78f, 1.04f}) m.rod({.07f, .74f, z}, {.07f, 1.18f, z}, .12f, dark, 24);
            }
            for (float x : {-.35f, -.75f}) k.rod({x, .60f, .92f}, {x, 1.16f, .92f}, .15f, s > 0 ? dark : patch, 28);
            // Entry steps below the cab door
            for (float z : {.62f, .94f}) k.grating({3.12f, 1.12f, z}, .42f, .22f, dark, .045f);
            for (float x : {2.93f, 3.34f}) k.box({x, 1.05f, .98f}, {.03f, .05f, .82f}, dark, .005f);
            k.plate({{-5.16f, .38f}, {-5.145f, .38f}, {-5.12f, 1.24f}, {-5.135f, 1.24f}}, .84f, 1.28f, rubber, .003f, 1);
            k.box({-5.2f, 1.08f, 1.26f}, {.06f, .22f, .12f}, dark, .01f);
            k.box({-5.235f, 1.13f, 1.26f}, {.012f, .08f, .08f}, red, .003f);
            k.box({-5.235f, 1.03f, 1.26f}, {.012f, .08f, .08f}, amber, .003f);
            k.shackle({-5.12f, .43f, 1.04f}, -X, .062f, paint, iron);
            k.shackle({5.30f, .55f, .82f}, X, .062f, paint, iron);
            k.lamp({5.30f, .92f, 1.02f}, X, .17f, dark, chrome, lens);
            k.lamp({5.30f, 1.09f, 1.02f}, X, .10f, dark, amber, lens);
            k.pipe({{5.28f, .80f, .92f}, {5.38f, .80f, .92f}, {5.38f, 1.17f, .92f}, {5.28f, 1.17f, .92f}}, .012f, dark, .03f, 8);
            k.pipe({{5.28f, .80f, 1.13f}, {5.38f, .80f, 1.13f}, {5.38f, 1.17f, 1.13f}, {5.28f, 1.17f, 1.13f}}, .012f, dark, .03f, 8);
        }
        f.solid({{4.86f, -1.24f, .70f}, {4.86f, 1.24f, .70f}, {5.28f, -1.1f, .70f}, {5.28f, 1.1f, .70f}, {4.86f, -1.25f, 1.20f}, {4.86f, 1.25f, 1.20f}, {5.28f, -1.22f, 1.20f}, {5.28f, 1.22f, 1.20f}, {5.28f, -1.22f, .86f}, {5.28f, 1.22f, .86f}},
                paint, .016f);
        f.box({5.284f, 0, .94f}, {.02f, .56f, .16f}, black, .004f);
        for (float z : {.90f, .99f}) t.rod({5.30f, -.24f, z}, {5.30f, .24f, z}, .02f, iron, 12);
        t.rod({-5.05f, 0, 1.06f}, {-5.26f, 0, 1.06f}, .05f, cast, 16);
        t.box({-5.25f, 0, 1.06f}, {.09f, .17f, .17f}, cast, .025f);
    }

    void outriggers() {
        // Extended box beams with vertical jack legs on timber-cribbed pads.
        auto a = group("Stabiliser outriggers", frame, .1f), h = group("Outrigger pads", fittings);
        int n = 0;
        for (float x : {1.52f, -1.42f}) {
            a.box({x, 0, 1.06f}, {.26f, 2.34f, .24f}, paint, .016f);
            for (float s : sides) {
                Rng rng(seed.child("outrigger", n++));
                float skew = rng.range(-.22f, .22f), reach = 2.18f + rng.range(-.05f, .05f);
                auto m = a.mirrored(s), p = h.mirrored(s);
                m.box({x, (1.1f + reach) * .5f, 1.06f}, {.19f, reach - 1.1f + .1f, .17f}, patch, .012f);
                m.box({x, 1.175f, 1.06f}, {.31f, .07f, .29f}, paint, .012f);
                m.rod({x, reach, .56f}, {x, reach, 1.30f}, .092f, paint, 28);
                m.rod({x, reach, 1.30f}, {x, reach, 1.33f}, .105f, dark, 28);
                m.rod({x, reach, .15f}, {x, reach, .58f}, .062f, chrome, 28);
                m.box({x, reach, 1.06f}, {.23f, .23f, .26f}, paint, .016f);
                m.pipe({{x + .07f, reach + .08f, 1.24f}, {x + .07f, reach + .14f, 1.24f}, {x + .07f, reach + .14f, .66f}, {x + .05f, reach + .08f, .62f}}, .010f, iron, .03f, 8);
                p.local(at({x, reach, .075f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .21f}, {.025f, .21f}, {.04f, .15f}, {.07f, .10f}, {.11f, .085f}, {.11f, 0}}, dark, 36);
                auto crib = p.local(at({x, reach, 0}) * Mat4::rotation_z(skew));
                for (int k = -1; k <= 1; k++) crib.box({k * .19f, 0, .032f}, {.18f, .60f, .09f}, timber, .008f);
                h.hose({{x + .1f, s * 1.2f, 1.16f}, {x + .16f, s * 1.5f, 1.06f}, {x + .15f, s * (reach - .25f), 1.10f}, {x + .06f, s * (reach - .05f), 1.32f}}, .012f);
                for (float z : {.72f, .80f}) m.rod({x, reach, z}, {x, reach, z + .035f}, .0935f, amber, 28);
            }
        }
    }

    void shelter() {
        auto a = group("Command and control shelter", body, .16f), t = group("Shelter fittings", fittings);
        constexpr float x0 = -1.36f, x1 = 2.92f, z0 = deck + .06f, z1 = 3.34f, half = 1.235f;
        a.box({(x0 + x1) * .5f, 0, (z0 + z1) * .5f}, {x1 - x0, 2 * half - .06f, z1 - z0}, paint, .02f);
        for (float x : {x0, x1})
            for (float s : sides) {
                a.box({x, s * (half - .03f), (z0 + z1) * .5f}, {.11f, .11f, z1 - z0 + .03f}, patch, .014f);
                for (float z : {z0, z1}) a.box({x, s * (half - .03f), z}, {.17f, .15f, .13f}, dark, .014f);
            }
        for (float s : sides) {
            for (float z : {z0 + .02f, z1 - .02f}) a.box({(x0 + x1) * .5f, s * (half - .02f), z}, {x1 - x0, .09f, .09f}, patch, .012f);
            // Pressed vertical ribs interrupted by the door on the left
            for (int i = 0; i < 19; i++) {
                float x = x0 + .22f + i * .213f;
                if (s > 0 && x > -.80f && x < .38f) continue;
                if (s < 0 && x > 1.42f && x < 2.52f) {
                    a.solid({{x - .055f, -half + .035f, z0 + .10f}, {x + .055f, -half + .035f, z0 + .10f}, {x - .035f, -half, z0 + .10f}, {x + .035f, -half, z0 + .10f}, {x - .055f, -half + .035f, z0 + .74f}, {x + .055f, -half + .035f, z0 + .74f},
                             {x - .035f, -half, z0 + .74f}, {x + .035f, -half, z0 + .74f}}, paint, .008f);
                    continue;
                }
                a.solid({{x - .055f, s * (half - .035f), z0 + .10f}, {x + .055f, s * (half - .035f), z0 + .10f}, {x - .035f, s * half, z0 + .13f}, {x + .035f, s * half, z0 + .13f}, {x - .055f, s * (half - .035f), z1 - .10f},
                         {x + .055f, s * (half - .035f), z1 - .10f}, {x - .035f, s * half, z1 - .13f}, {x + .035f, s * half, z1 - .13f}}, paint, .008f);
            }
        }
        // Roof ribs run across the shelter, with a walkway and equipment
        for (int i = 0; i < 13; i++) a.box({x0 + .28f + i * .31f, 0, z1 + .008f}, {.09f, 2 * half - .22f, .026f}, paint, .01f);
        a.slab(fillet({{x0 + .2f, .52f}, {x1 - .2f, .52f}, {x1 - .2f, .98f}, {x0 + .2f, .98f}}, .04f, 3), z1, z1 + .035f, tread, .006f, 1);
        for (float x : {2.18f, 1.02f}) {
            a.box({x, -.42f, z1 + .20f}, {.80f, .92f, .36f}, patch, .025f);
            a.local(at({x, -.42f, z1 + .41f})).louvre(.62f, .72f, 9, paint, plastic, black, .03f);
            for (float s : sides) t.box({x + s * .33f, -.42f, z1 + .03f}, {.07f, .98f, .05f}, dark, .008f);
        }
        t.local(at({-.1f, -.5f, z1}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .14f}, {.05f, .14f}, {.07f, .11f}, {.22f, .11f}, {.25f, .19f}, {.36f, .185f}, {.44f, .13f}, {.47f, 0}}, patch, 36);
        for (float s : sides)
            for (float x : {x0 + .12f, x1 - .12f}) t.pipe({{x - .06f, s * 1.08f, z1 - .01f}, {x - .06f, s * 1.08f, z1 + .10f}, {x + .06f, s * 1.08f, z1 + .10f}, {x + .06f, s * 1.08f, z1 - .01f}}, .014f, paint, .035f);
        // Personnel door, hung ladder and shaded lamp
        float d = -.21f;
        a.plate(fillet({{d - .47f, z0 + .10f}, {d + .47f, z0 + .10f}, {d + .47f, z1 - .11f}, {d - .47f, z1 - .11f}}, .07f, 5), half - .035f, half - .012f, black, .004f);
        a.plate(fillet({{d - .44f, z0 + .13f}, {d + .44f, z0 + .13f}, {d + .44f, z1 - .14f}, {d - .44f, z1 - .14f}}, .07f, 5), half - .03f, half + .022f, patch, .012f, 3);
        a.local(facing({d, half + .046f, z0 + .46f}, Y, -X)).louvre(.44f, .34f, 6, paint, patch, black, .022f);
        for (float z : {z0 + .34f, 2.4f, z1 - .36f}) t.box({d + .46f, half + .02f, z}, {.10f, .04f, .13f}, dark, .01f);
        t.handle({d - .34f, half + .02f, 2.16f}, {d - .34f, half + .02f, 2.46f}, Y, iron, .05f, .011f);
        for (float x : {d - .22f, d + .22f}) t.rod({x, half + .05f, z0 + .10f}, {x, half + .62f, .02f}, .018f, zinc, 12);
        for (int i = 0; i < 6; i++) {
            float k = (i + .4f) / 6;
            t.box({d, half + .05f + .57f * k, z0 + .10f - (z0 + .08f) * k}, {.44f, .085f, .022f}, zinc, .005f);
        }
        t.lamp({d, half + .06f, z1 - .06f}, {0, .7f, -.7f}, .10f, dark, amber, lens);
        // Signal entry panel, fibre connectors and equipment hatch on the right
        a.box({1.97f, -half + .005f, 2.62f}, {.94f, .05f, .80f}, patch, .014f);
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 3; k++) t.rod({1.66f + .2f * i, -half - .01f, 2.40f + .19f * k}, {1.66f + .2f * i, -half - .055f, 2.40f + .19f * k}, .034f, k ? dark : zinc, 16);
        t.hose({{1.66f, -half - .05f, 2.40f}, {1.62f, -half - .13f, 2.0f}, {1.3f, -half - .12f, 1.5f}, {.2f, -half - .14f, 1.30f}, {-1.0f, -half - .1f, 1.36f}, {-1.8f, -half + .1f, 1.52f}}, .019f);
        t.hose({{1.86f, -half - .05f, 2.40f}, {1.84f, -half - .15f, 1.95f}, {1.45f, -half - .16f, 1.42f}, {.2f, -half - .10f, 1.22f}, {-1.1f, -half - .13f, 1.30f}, {-2.6f, -half + .06f, 1.50f}}, .016f);
        for (float s : sides) a.box({s > 0 ? 2.03f : .62f, s * (half + .002f), 2.95f}, {1.02f, .012f, .36f}, paint, .004f);
        a.local(facing({2.03f, half + .0085f, 2.95f}, Y, -X)).stencil("C2 40", .22f, ink);
        a.local(facing({.62f, -half - .0085f, 2.95f}, -Y, X)).stencil("C2 40", .22f, ink);
        whip(t, {2.72f, .30f, z1 + .03f}, 1.6f, {.14f, .03f, 0});
        whip(t, {-1.16f, .30f, z1 + .03f}, 1.4f, {-.16f, .02f, 0});
    }

    void generator() {
        auto a = group("Generator module", body, .16f), t = group("Generator fittings", fittings);
        constexpr float x0 = -5.08f, x1 = -3.16f, z0 = deck + .02f, z1 = 2.78f, half = 1.12f;
        float mid = (x0 + x1) * .5f;
        for (float s : sides) a.box({mid, s * .8f, z0 + .05f}, {x1 - x0 + .06f, .16f, .12f}, dark, .012f);
        a.plate(fillet({{x0, z0 + .10f}, {x1, z0 + .10f}, {x1, z1 - .12f}, {x1 - .12f, z1}, {x0 + .12f, z1}, {x0, z1 - .12f}}, .03f, 3), -half, half, paint, .024f, 3);
        for (float s : sides) {
            auto m = a.mirrored(s), f = t.mirrored(s);
            for (float x : {mid - .47f, mid + .47f}) {
                m.plate(fillet({{x - .43f, z0 + .18f}, {x + .43f, z0 + .18f}, {x + .43f, z1 - .16f}, {x - .43f, z1 - .16f}}, .04f, 4), half - .01f, half + .018f, x < mid ? patch : paint, .008f);
                m.local(facing({x, half + .046f, x < mid ? 2.28f : 1.98f}, Y, -X)).louvre(.62f, x < mid ? .52f : .80f, x < mid ? 7 : 11, patch, paint, black, .026f);
                f.box({x - .36f, half + .024f, 1.72f}, {.05f, .022f, .13f}, dark, .008f);
            }
        }
        a.local(facing({x0 - .032f, 0, 2.12f}, -X, -Y)).louvre(1.62f, .84f, 11, patch, paint, black, .03f);
        a.slab(fillet({{mid - .55f, -.62f}, {mid + .55f, -.62f}, {mid + .55f, .62f}, {mid - .55f, .62f}}, .05f, 3), z1 - .01f, z1 + .03f, patch, .01f);
        a.local(at({mid + .2f, 0, z1 + .06f})).louvre(.52f, .92f, 12, paint, plastic, black, .028f);
        // Exhaust with a rain flap, lifting eyes and grounding rod
        t.pipe({{mid - .62f, -.72f, z1 - .05f}, {mid - .62f, -.72f, z1 + .30f}, {mid - .78f, -.72f, z1 + .42f}}, .055f, cast, .1f, 18);
        t.rod({mid - .62f, -.72f, z1 + .02f}, {mid - .62f, -.72f, z1 + .24f}, .085f, cast, 24);
        for (float s : sides)
            for (float x : {x0 + .26f, x1 - .26f}) t.pipe({{x - .05f, s * .94f, z1 - .02f}, {x - .05f, s * .94f, z1 + .08f}, {x + .05f, s * .94f, z1 + .08f}, {x + .05f, s * .94f, z1 - .02f}}, .013f, paint, .03f);
        t.rod({-5.6f, 1.05f, -.2f}, {-5.6f, 1.05f, .42f}, .011f, iron, 10);
        t.hose({{-5.1f, 1.0f, 1.52f}, {-5.28f, 1.06f, 1.05f}, {-5.42f, 1.12f, .3f}, {-5.55f, 1.06f, .30f}, {-5.6f, 1.05f, .36f}}, .008f);
        t.box({x1 + .06f, .55f, 1.98f}, {.10f, .60f, .56f}, patch, .014f);
        t.hose({{x1 + .1f, .5f, 1.72f}, {x1 + .26f, .45f, 1.58f}, {-2.6f, .3f, 1.52f}, {-2.42f, .2f, 1.62f}}, .024f);
    }

    void mast() {
        // Telescoping square mast on a slewing base, guyed by folding struts.
        auto a = group("Telescoping mast", turret, .12f), t = group("Mast services", fittings);
        Vec3 b{mastX, 0, deck};
        constexpr float top = 5.42f;
        a.box(b + Z * .06f, {.92f, 1.5f, .14f}, dark, .014f);
        a.box({mastX, 0, 2.52f}, {.46f, .46f, 2.10f}, paint, .018f);
        a.box({mastX, 0, 4.18f}, {.37f, .37f, 1.50f}, patch, .014f);
        a.box({mastX, 0, 5.05f}, {.29f, .29f, .84f}, paint, .012f);
        for (Vec2 c : {Vec2{3.52f, .54f}, Vec2{4.88f, .45f}, Vec2{1.58f, .56f}}) {
            a.box({mastX, 0, c.x}, {c.y, c.y, .12f}, dark, .014f);
            for (float s : sides)
                for (float k : {-.16f, .16f}) a.bolt({mastX + k, s * c.y * .5f, c.x}, Y * s, .016f), a.bolt({mastX + s * c.y * .5f, k, c.x}, X * s, .016f);
        }
        // Four braces to the deck corners with a horizontal tie at mid height
        for (float sx : sides)
            for (float sy : sides) {
                Vec3 foot{mastX + sx * .58f, sy * 1.12f, deck + .04f}, head{mastX + sx * .20f, sy * .24f, 3.50f};
                a.rod(foot, head, .042f, paint, 16);
                a.rod(lerp(foot, head, .42f), lerp(foot, head, .56f), .054f, dark, 16);
                a.box(foot + Z * .02f, {.18f, .18f, .10f}, dark, .014f);
                a.pin(foot + Z * .06f, X, .026f, .08f, paint, iron);
                Vec3 tie = lerp(foot, head, .34f);
                a.rod(tie, {mastX + sx * .22f, sy * .22f, tie.z - .12f}, .022f, paint, 12);
                if (sx > 0) a.rod(lerp(foot, head, .34f), lerp({mastX - .58f, foot.y, foot.z}, {mastX - .20f, head.y, head.z}, .34f), .020f, paint, 12);
            }
        a.ram({mastX - .42f, 0, deck + .16f}, {mastX - .26f, 0, 3.30f}, .058f, .42f, paint, chrome, iron);
        // Ladder rungs and a looped cable drag chain
        for (int i = 0; i < 7; i++) t.pipe({{mastX + .10f, .23f, 1.86f + .26f * i}, {mastX + .10f, .32f, 1.86f + .26f * i}, {mastX - .16f, .32f, 1.86f + .26f * i}, {mastX - .16f, .23f, 1.86f + .26f * i}}, .010f, zinc, .02f, 8);
        for (int i = 0; i < 3; i++) {
            float y = -.24f - .03f * i;
            t.hose({{mastX + .1f, y, 1.6f}, {mastX + .14f, y - .02f, 2.6f}, {mastX + .10f, y - .05f, 3.6f}, {mastX + .16f, y - .06f, 4.5f}, {mastX + .10f, y + .06f, 5.2f}, {mastX + .06f, y + .14f, 5.7f}}, .015f);
        }
        // Slewing head
        t.as(turret).local(at({mastX, 0, top}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .24f}, {.03f, .34f}, {.09f, .34f}, {.10f, .30f}, {.20f, .30f}, {.21f, .27f}, {.21f, 0}}, dark, 48);
        antenna(Mat4::translation({mastX, 0, top + .20f}) * Mat4::rotation_z(azimuth));
    }

    void antenna(Mat4 pose) {
        // Local +X is broadside. Three folding leaves form one planar aperture.
        auto y = group("Antenna yoke", turret, .12f).local(pose);
        auto a = group("Phased-array aperture", turret, .17f).local(pose * at({.12f, 0, .92f}) * Mat4::rotation_y(-tilt));
        Mat radome = finish("radome_coating", carc(1.32f).rgb + Vec3{.02f, .02f, .018f}, .34f, .74f, 0, 0, {.45f, .2f});
        constexpr float w = 1.92f, h = 1.05f;
        for (float s : sides) {
            y.plate(fillet({{-.34f, .0f}, {.22f, .0f}, {.12f, .84f}, {.04f, .99f}, {-.12f, .99f}, {-.24f, .80f}}, .05f, 4), s * .46f - .035f, s * .46f + .035f, paint, .012f);
            y.pin({-.02f, s * .46f, .90f}, Y, .05f, .07f, dark, iron);
            y.ram({-.30f, s * .28f, .06f}, {-.12f, s * .28f, 1.34f}, .04f, .35f, paint, chrome, iron);
        }
        y.box({-.05f, 0, .04f}, {.62f, 1.06f, .12f}, patch, .016f);
        y.box({-.34f, 0, .44f}, {.22f, .62f, .52f}, patch, .02f);
        // Leaves: tray, radome tiles between raised seams, and a protective rim
        constexpr float cuts[]{-w, -.66f, .66f, w};
        for (int i = 0; i < 3; i++) {
            float y0 = cuts[i] + .008f, y1 = cuts[i + 1] - .008f, c = (y0 + y1) * .5f, wide = y1 - y0;
            a.box({0, c, 0}, {.20f, wide, 2 * h}, paint, .02f);
            a.box({.108f, c, 0}, {.02f, wide - .09f, 2 * h - .09f}, radome, .006f);
            constexpr int nx = 4, nz = 6;
            for (int k = 0; k <= nx; k++) a.box({.121f, y0 + .045f + (wide - .09f) * k / nx, 0}, {.012f, .014f, 2 * h - .09f}, patch, .002f);
            for (int k = 0; k <= nz; k++) a.box({.121f, c, -h + .045f + (2 * h - .09f) * k / nz}, {.012f, wide - .09f, .014f}, patch, .002f);
            // Rear ribs and finned transmit modules
            for (int k = 0; k < 4; k++) a.box({-.13f, y0 + wide * (k + .5f) / 4, 0}, {.09f, .05f, 2 * h - .16f}, patch, .01f);
            for (float z : {-.80f, -.28f, .28f, .80f}) a.box({-.13f, c, z}, {.08f, wide - .12f, .06f}, paint, .01f);
            for (float z : {-.54f, 0.f, .54f})
                for (int k = 0; k < 3; k++) {
                    float q = y0 + wide * (k + 1) / 4;
                    a.box({-.135f, q, z}, {.07f, wide / 4 - .08f, .36f}, dark, .008f);
                    for (int j = -2; j <= 2; j++) a.box({-.178f, q + j * .034f, z}, {.04f, .006f, .33f}, dark, 0);
                }
        }
        // Leaf hinges with locking struts, and an interrogator bar along the top edge
        for (float s : sides) {
            for (float z : {-.82f, 0.f, .82f}) {
                a.rod({-.13f, s * .66f, z - .10f}, {-.13f, s * .66f, z + .10f}, .032f, iron, 16);
                a.box({-.12f, s * .66f, z}, {.07f, .26f, .12f}, dark, .01f);
            }
            a.rod({-.22f, s * .42f, .55f}, {-.20f, s * 1.32f, .55f}, .022f, paint, 12);
            a.rod({-.22f, s * .42f, -.55f}, {-.20f, s * 1.32f, -.55f}, .022f, paint, 12);
            a.box({-.24f, s * .46f, -.02f}, {.14f, .12f, 1.5f}, paint, .014f);
        }
        a.box({.0f, 0, h + .10f}, {.16f, 2.5f, .15f}, patch, .02f);
        a.box({.084f, 0, h + .10f}, {.012f, 2.42f, .11f}, radome, .003f);
        for (float q : {-1.0f, 0.f, 1.0f}) a.box({-.02f, q, h + .02f}, {.08f, .06f, .06f}, dark, .006f);
        a.rod({-.05f, 1.72f, h}, {-.05f, 1.72f, h + .22f}, .012f, dark, 10);
    }

    void build() {
        chassis();
        tacticalCab({3.30f, 5.24f, 1.24f, 1.28f, 1.98f, 2.86f, .16f, .10f}, "R 40");
        outriggers();
        shelter();
        generator();
        mast();
        workSurface({-5.75f, -2.7f}, {5.75f, 2.7f}, [&](float x, float y) {
            float side = std::abs(std::abs(y) - gauge), z = 0;
            float rut = 1 - smoothstep(.18f, .25f, side), phase = std::abs(std::fmod(x + 20 + side * .4f, .182f) / .182f - .5f) * 2;
            z -= rut * (.010f + .010f * smoothstep(.25f, .55f, phase));
            z += .016f * bell((side - .28f) / .05f);
            return z;
        });
        asset.terrain_hint.preferred_camera_dist = 14;
        asset.terrain_hint.preferred_target_z = 2.7f;
        complete(29500);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "mobile_radar_command_truck";
    out.category = "vehicle.defense";
    RadarTruck{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mobile_radar_command_truck", "vehicle.defense",
                    "Deployed 8x8 radar truck with ribbed command shelter, generator, outriggers and mast-mounted planar phased array",
                    generate_asset)
