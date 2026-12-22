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
    // Bolted plate standing proud of the quad c, listed counterclockwise from outside.
    void tile(std::array<Vec3, 4> c, float inset, float thick, Mat mat, int perSide = 2, float head = .016f) const {
        Vec3 u = normalize(c[1] - c[0]), n = normalize(cross(u, c[3] - c[0])), v = cross(n, u);
        Outline o;
        for (Vec3 p : c) o.push_back({dot(p - c[0], u), dot(p - c[0], v)});
        Outline in;
        for (int i = 0; i < 4; i++) {
            Vec2 l = rightOf(unit(o[i] - o[(i + 3) % 4])), r = rightOf(unit(o[(i + 1) % 4] - o[i]));
            in.push_back(o[i] - (l + r) * (inset / (1 + dot(l, r))));
        }
        auto f = local(Mat4::from_basis(u, v, n, c[0]));
        f.prism(fillet(in, .02f, 2), -.012f, thick, mat, .006f);
        Vec2 mid = (in[0] + in[1] + in[2] + in[3]) * .25f;
        for (int e = 0; e < 4; e += 2)
            for (int i = 0; i < perSide; i++) {
                float t = perSide > 1 ? float(i) / (perSide - 1) : .5f;
                Vec2 p = in[e] + (in[e + 1] - in[e]) * t, d = mid - p;
                p = p + d * std::min(.3f, .06f / std::max(.01f, length(d)));
                f.bolt({p.x, p.y, thick}, Z, head);
            }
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
    // Vision block: armoured hood with a coated prism face.
    void periscope(Vec3 p, Vec3 dir, float w, Mat shell, Mat prismFace) const {
        dir = normalize(Vec3{dir.x, dir.y, 0});
        auto a = local(Mat4::from_basis(dir, cross(Z, dir), Z, p));
        float h = w * .5f;
        a.solid({{-.07f, -h, -.02f}, {.07f, -h, -.02f}, {.07f, h, -.02f}, {-.07f, h, -.02f}, {-.07f, -h, .06f}, {-.07f, h, .06f},
                 {-.03f, -h, .1f}, {-.03f, h, .1f}, {.075f, -h, .1f}, {.075f, h, .1f}}, shell, .008f);
        a.box({.074f, 0, .045f}, {.008f, w * .8f, .06f}, prismFace, .002f);
    }
    // 20 litre can standing on its base, broad faces along local X.
    void jerrycan(Vec3 p, Mat shell, Mat cap) const {
        auto a = local(at(p));
        a.plate(fillet({{-.17f, 0}, {.17f, 0}, {.17f, .36f}, {.09f, .455f}, {-.17f, .455f}}, .035f, 3), -.082f, .082f, shell, .03f, 3);
        for (float s : sides) {
            for (float k : sides) a.rod({-k * .12f, s * .083f, .08f}, {k * .12f, s * .083f, .35f}, .009f, shell, 8);
        }
        for (float y : {-.045f, 0.f, .045f}) a.pipe({{-.13f, y, .44f}, {-.12f, y, .50f}, {.02f, y, .50f}, {.03f, y, .44f}}, .008f, shell, .02f, 8);
        a.local(at({.125f, 0, .415f}) * Mat4::rotation_y(.86f)).rod({}, Z * .055f, .032f, cap, 16);
    }
    // Slumped, strapped soft bag along local X.
    void duffel(Vec3 p, float len, float r, float yaw, Mat cloth, Mat strap) const {
        auto a = local(at(p) * Mat4::rotation_z(yaw));
        float phase = 7 * p.x + 13 * p.y;
        auto skin = [&](float u, float v, float grow) {
            float t = kTwoPi * u, x = (v - .5f) * len, end = std::sqrt(std::max(0.f, 1 - std::pow(std::abs(2 * v - 1), 7.f)));
            Vec3 q{x, std::cos(t), std::sin(t)};
            float fold = 1 + .10f * gradient_noise(Vec3{x * 9 + phase, q.y * 1.7f, q.z * 1.7f}) + .05f * std::sin(34 * x + 3 * q.y + phase) * (1 - std::abs(q.z) * .4f);
            float k = (r * fold + grow) * end;
            return Vec3{x, q.y * k * 1.12f, std::max(q.z * k * .9f, -r * .72f) + r * .72f};
        };
        a.patch(28, 26, cloth, [&](float u, float v) { return skin(u, v, 0); });
        for (float c : {.27f, .73f})
            a.patch(28, 1, strap, [&](float u, float v) { return skin(u, c + (v - .5f) * .035f / len, .006f); });
    }
    // Welded wire basket: open box of rod from lo to hi with a mesh floor and sides.
    void basket(Vec3 lo, Vec3 hi, float cell, Mat mat, float r = .0055f) const {
        auto line = [&](Vec3 a, Vec3 b, float k) { rod(a, b, k, mat, 6); };
        for (float z : {lo.z, (lo.z + hi.z) * .5f, hi.z}) {
            float k = z == hi.z ? r * 2.1f : r * 1.5f;
            line({lo.x, lo.y, z}, {hi.x, lo.y, z}, k), line({hi.x, lo.y, z}, {hi.x, hi.y, z}, k);
            line({hi.x, hi.y, z}, {lo.x, hi.y, z}, k), line({lo.x, hi.y, z}, {lo.x, lo.y, z}, k);
        }
        int nx = std::max(1, int(std::lround((hi.x - lo.x) / cell))), ny = std::max(1, int(std::lround((hi.y - lo.y) / cell)));
        for (int i = 0; i <= nx; i++) {
            float x = lerpf(lo.x, hi.x, float(i) / nx);
            line({x, lo.y, lo.z}, {x, hi.y, lo.z}, r);
            for (float y : {lo.y, hi.y}) line({x, y, lo.z}, {x, y, hi.z}, r);
        }
        for (int i = 0; i <= ny; i++) {
            float y = lerpf(lo.y, hi.y, float(i) / ny);
            line({lo.x, y, lo.z}, {hi.x, y, lo.z}, r);
            for (float x : {lo.x, hi.x}) line({x, y, lo.z}, {x, y, hi.z}, r);
        }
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
    void lamp(Vec3 p, Vec3 dir, float size, Mat shell, Mat reflector, Mat lens) const {
        auto a = local(facing(p, dir, std::abs(dir.z) > .9f ? X : cross(Z, dir)));
        a.pad({0, 0, -.035f}, {size * 1.25f, size, .07f}, .018f, shell);
        a.box({0, 0, .003f}, {size * 1.06f, size * .8f, .008f}, reflector, .002f);
        a.box({0, 0, .010f}, {size * 1.1f, size * .84f, .002f}, lens, 0);
        for (float s : sides) a.box({s * size * .28f, 0, .008f}, {.006f, size * .78f, .008f}, shell, 0);
        a.rod({0, -size * .7f, -.04f}, {0, -size * .45f, -.04f}, .012f, shell, 10);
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
    Mat red = finish("reflector_red", {.26f, .010f, .009f}, .34f, .34f, 0, .5f, {.6f, 0});
    Mat amber = finish("marker_amber", {.50f, .15f, .010f}, .45f, .3f, 0, .5f, {.4f, 0});
    Mat ink = finish("stencil_black", {.022f, .022f, .021f}, .05f, .86f, 0, 0, {1, 0});
    Mat fabric = finish("seat_cordura", {.036f, .037f, .027f}, .22f, .92f, 0, 0, {.5f, 0});
    Mat canvas = finish("cotton_duck_olive", {.056f, .056f, .031f}, .32f, 1, 0, 0, {.75f, 0});
    Mat webbing = finish("nylon_webbing", {.052f, .053f, .034f}, .30f, .9f, 0, 0, {.8f, 0});
    Mat timber = finish("ash_tool_handle", {.21f, .135f, .070f}, .42f, .78f, 0, 0, {.8f, 0});
    Mat caked = finish("caked_soil", soil, .25f, .93f, 0, 0, {0, 0});
    Mat glass = clear("ballistic_glass", .5f);
    Mat optic = finish("coated_optic", {.011f, .013f, .024f}, .02f, .07f, 0, 1, {.1f, 0});
    Mat lens = clear("lamp_lens", .98f);

    PartId body = asset.register_part("Armoured hull and bodywork", "vehicle.body");
    PartId frame = asset.register_part("Chassis frame", "vehicle.chassis");
    PartId glazing = asset.register_part("Ballistic glazing", "vehicle.glass");
    PartId turret = asset.register_part("Turret and mission equipment", "vehicle.implement");
    PartId running = asset.register_part("Running gear", "vehicle.wheel");
    PartId fittings = asset.register_part("External fittings", "vehicle.trim");
    PartId stowage = asset.register_part("Stowage", "vehicle.cargo");
    PartId ground = asset.register_part("Compacted hardstand", "ground.gravel");

    Assembly group(const char* name, PartId part, float refineTo = .11f) {
        asset.meshes.reserve(64); // Assemblies keep references to their mesh.
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        detail.push_back(refineTo);
        return {m, hoses, bolts, part};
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

// 8x8 armoured personnel carrier. +X faces the glacis, +Y is the driver's side.
struct Carrier : Machine {
    static constexpr float radius = .565f, sink = .016f, axle = radius - sink, gauge = 1.205f;
    static constexpr float stations[]{2.28f, 1.04f, -.72f, -1.94f};
    // Hull section: sponson floor, beltline and roof edge as (half width, height).
    static constexpr Vec2 low{1.30f, 1.20f}, mid{1.355f, 1.60f}, top{1.03f, 2.10f};
    static constexpr float stern = -3.46f, prow = 3.56f, brow = 1.86f;
    float steer = deg_to_rad(clampf(params.get_float("steer_deg", 5), -25, 25));

    void runningGear() {
        uint32_t id = wheel({radius, .335f, .272f, 25, .024f, .62f, .075f, .13f, sink});
        InstanceGroup g;
        g.prototype_index = id;
        auto a = group("Drivetrain and independent suspension", running, .13f);
        for (int i = 0; i < 4; i++)
            for (float s : sides) {
                Rng rng(seed.child(s > 0 ? "left wheel" : "right wheel", i));
                float x = stations[i], yaw = i == 0 ? steer : i == 1 ? steer * .7f : 0, spin = rng.range(-.05f, .05f);
                g.add(at({x, s * gauge, axle}) * Mat4::rotation_z(yaw + (s < 0 ? kPi : 0) + spin * .2f));
                a.rod({x, s * .3f, axle + .12f}, {x, s * 1.12f, axle}, .045f, dark, 14);
                a.rod({x, s * .92f, axle}, {x, s * 1.12f, axle}, .15f, dark, 24);
                // Trailing arm and coil-over strut.
                a.rod({x + .42f, s * .86f, axle + .1f}, {x, s * 1.0f, axle - .06f}, .055f, dark, 14);
                a.rod({x - .12f, s * .98f, axle}, {x - .16f, s * .9f, axle + .62f}, .045f, dark, 14);
                Path coil;
                for (int k = 0; k <= 56; k++) {
                    float t = k / 56.f, q = t * kTwoPi * 6;
                    Vec3 c = lerp(Vec3{x - .13f, s * .97f, axle + .14f}, Vec3{x - .16f, s * .905f, axle + .56f}, t);
                    coil.push_back(c + Vec3{.085f * std::cos(q), .085f * std::sin(q), 0});
                }
                a.pipe(coil, .013f, paint, .001f, 6);
            }
        asset.instances.push_back(std::move(g));
        a.rod({2.3f, 0, axle + .1f}, {-2.0f, 0, axle + .1f}, .06f, dark, 16);
    }

    // Glacis height at x, on the plane shared by hull, tiles and fittings.
    static float glacis(float x) { return 1.21f + (prow - x) * (top.y - 1.21f) / (prow - brow); }

    void hull() {
        auto a = group("Sloped armour hull", body), f = group("Hull fittings", fittings);
        std::vector<std::array<Vec3, 2>> nose{{Vec3{top.y - 1.21f, 0, prow - brow}, Vec3{prow, 0, 1.21f}}, {Vec3{.76f, 0, -.62f}, Vec3{prow, 0, 1.17f}},
                                              {Vec3{.52f, 1, .16f}, Vec3{3.16f, 1.16f, 1.3f}}, {Vec3{.52f, -1, .16f}, Vec3{3.16f, -1.16f, 1.3f}}};
        std::vector<Vec3> shell;
        for (float s : sides)
            for (float x : {stern, prow + .1f})
                for (Vec2 q : {low, mid, top}) shell.push_back({x + (x < 0 ? (q.y - 1.2f) * .09f : 0), s * q.x, q.y});
        a.solid(shell, paint, .016f, nose);
        a.solid({{stern + .02f, -.90f, 1.24f}, {stern + .02f, .90f, 1.24f}, {stern + .16f, -.72f, .56f}, {stern + .16f, .72f, .56f}, {prow + .1f, -.90f, 1.24f}, {prow + .1f, .90f, 1.24f},
                 {prow + .1f, -.72f, .56f}, {prow + .1f, .72f, .56f}}, paint, .014f, {nose[1]});
        applique(a);
        for (float s : sides) {
            auto m = a.mirrored(s), t = f.mirrored(s);
            // Splash guards: short folded lips over each pair of wheels.
            for (auto span : {Vec2{.42f, 2.93f}, Vec2{-2.62f, -.10f}}) {
                m.plate(m.strip({{span.x, 1.03f}, {span.x + .1f, 1.2f}, {span.y - .1f, 1.2f}, {span.y, 1.03f}}, .014f), 1.0f, 1.385f, patch, .004f, 1);
                m.box({span.x - .006f, 1.2f, .93f}, {.012f, .36f, .22f}, rubber, .003f);
            }
            // Entry steps between the axle groups and a stowage locker behind them.
            m.solid({{-.02f, .88f, .60f}, {.34f, .88f, .60f}, {-.02f, 1.26f, .70f}, {.34f, 1.26f, .70f}, {-.02f, .88f, 1.2f}, {.34f, .88f, 1.2f}, {-.02f, 1.3f, 1.2f}, {.34f, 1.3f, 1.2f}}, patch, .014f);
            for (float z : {.80f, 1.02f}) t.pipe({{.05f, 1.27f, z}, {.05f, 1.37f, z}, {.27f, 1.37f, z}, {.27f, 1.27f, z}}, .012f, dark, .03f);
            // Service headlamps behind a brush guard on the prow shoulders.
            float x = 3.02f, z = glacis(x);
            t.box({x, .74f, z + .03f}, {.2f, .34f, .06f}, patch, .01f);
            t.lamp({x + .08f, .65f, z + .13f}, X, .13f, paint, chrome, lens);
            t.lamp({x + .08f, .81f, z + .115f}, X, .09f, paint, amber, lens);
            t.pipe({{x + .19f, .52f, z - .1f}, {x + .19f, .52f, z + .24f}, {x + .19f, .92f, z + .24f}, {x + .19f, .92f, z - .1f}}, .013f, paint, .05f);
            t.pipe({{x + .19f, .72f, z + .24f}, {x - .16f, .72f, z + .22f}, {x - .24f, .72f, z + .1f}}, .012f, paint, .05f);
            t.shackle({prow - .152f, .30f, .98f}, Vec3{.76f, 0, -.62f}, .058f, paint, iron);
            // Mirror on a sprung arm at the driver's shoulder.
            t.pipe({{2.35f, 1.12f, 1.72f}, {2.5f, 1.38f, 1.95f}, {2.5f, 1.42f, 2.05f}}, .012f, dark, .05f);
            t.pad({2.5f, 1.42f, 2.12f}, {.04f, .16f, .24f}, .018f, dark);
            t.box({2.478f, 1.42f, 2.12f}, {.003f, .13f, .2f}, chrome, 0);
        }
        // Winch fairlead and bow number.
        f.box({3.20f, -.1f, .86f}, {.16f, .34f, .18f}, dark, .02f);
        for (float z : {.83f, .89f}) f.rod({3.30f, -.22f, z}, {3.30f, .02f, z}, .018f, iron, 12);
        // Surf board folded on the glacis, with the driver's wire cutter above.
        Vec3 up = normalize(Vec3{brow - prow, 0, top.y - 1.21f}), out = normalize(Vec3{top.y - 1.21f, 0, prow - brow});
        auto g = a.local(Mat4::from_basis(Y, up, out, Vec3{prow, 0, 1.21f}));
        g.prism(fillet({{-.95f, .10f}, {.95f, .10f}, {1.02f, .42f}, {-1.02f, .42f}}, .04f, 3), .014f, .034f, patch, .006f);
        for (float x : {-.7f, 0.f, .7f}) g.box({x, .43f, .03f}, {.14f, .05f, .04f}, dark, .008f);
        // Engine access plate and intake louvres on the right, driver's plate on the left.
        g.prism(fillet({{-1.0f, .92f}, {-.12f, .92f}, {-.12f, 1.78f}, {-1.0f, 1.78f}}, .06f, 4), -.01f, .026f, paint, .008f);
        g.local(at({-.56f, 1.42f, .058f})).louvre(.74f, .56f, 9, patch, paint, black, .03f);
        for (float x : {-.94f, -.18f})
            for (float y : {.98f, 1.2f, 1.72f}) g.bolt({x, y, .026f}, Z, .018f);
        g.prism(fillet({{.10f, .92f}, {.98f, .92f}, {.94f, 1.60f}, {.10f, 1.60f}}, .06f, 4), -.01f, .02f, paint, .006f);
        a.local(facing({prow - .1345f, .56f, 1.0f}, {.76f, 0, -.62f}, Y)).stencil("A 27", .11f, ink);
    }

    void applique(Assembly a) {
        // Ceramic tiles stand off the base plate with dark gaps between them.
        constexpr float cuts[]{1.72f, .86f, -.0f, -.86f, -1.72f, -2.58f, -3.36f};
        for (float s : sides) {
            auto m = a.mirrored(s);
            for (int i = 0; i < 6; i++) {
                float x1 = cuts[i], x0 = cuts[i + 1];
                auto quad = [&](Vec2 p, Vec2 q) { return std::array<Vec3, 4>{Vec3{x1, p.x, p.y}, {x0, p.x, p.y}, {x0, q.x, q.y}, {x1, q.x, q.y}}; };
                m.tile(quad(low, mid), .012f, .034f, (i + (s > 0)) % 4 == 1 ? patch : paint, 3);
                m.tile(quad(mid, top), .012f, .034f, i % 5 == 3 ? patch : paint, 3);
            }
            // Bow quarter
            m.tile({Vec3{2.62f, low.x, low.y}, {1.74f, low.x, low.y}, {1.74f, mid.x, mid.y}, {2.62f, mid.x, mid.y}}, .012f, .034f, paint, 3);
            m.tile({Vec3{2.30f, mid.x, mid.y}, {1.74f, mid.x, mid.y}, {1.74f, top.x + .03f, top.y - .05f}, {1.96f, top.x + .03f, top.y - .05f}}, .014f, .034f, patch, 2);
        }
    }

    void crewStations() {
        auto a = group("Roof hatches and vision blocks", body), f = group("Roof fittings", fittings);
        auto up = Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1});
        auto cupola = [&](Vec3 p, float r, int blocks, float from, float sweep) {
            auto c = a.local(at(p) * up);
            c.turned({{-.03f, r + .10f}, {.05f, r + .09f}, {.07f, r + .06f}, {.07f, r}}, paint, 48);
            c.turned({{.07f, r + .02f}, {.10f, r + .015f}, {.125f, r - .06f}, {.128f, 0}}, patch, 48);
            a.box(p + Vec3{-r - .06f, 0, .06f}, {.14f, .26f, .06f}, dark, .012f);
            a.handle(p + Vec3{.06f, -.08f, .125f}, p + Vec3{.06f, .08f, .125f}, Z, dark, .045f);
            for (int i = 0; i < blocks; i++) {
                float t = from + sweep * (blocks > 1 ? float(i) / (blocks - 1) - .5f : 0);
                a.periscope(p + Vec3{(r + .15f) * std::cos(t), (r + .15f) * std::sin(t), 0}, {std::cos(t), std::sin(t), 0}, .2f, paint, optic);
            }
        };
        cupola({1.38f, .56f, 2.10f}, .27f, 3, 0, 1.7f);
        cupola({.30f, .52f, 2.10f}, .27f, 5, .4f, 4.0f);
        // Two long troop hatches over the rear compartment.
        for (float s : sides) {
            a.slab(fillet({{-2.75f, s * .07f}, {-1.15f, s * .07f}, {-1.15f, s * .72f}, {-2.75f, s * .72f}}, .08f, 5), 2.095f, 2.15f, patch, .014f, 3);
            for (float x : {-2.45f, -1.45f}) {
                f.box({x, s * .76f, 2.13f}, {.14f, .1f, .07f}, dark, .012f);
                f.handle({x - .07f, s * .2f, 2.15f}, {x + .07f, s * .2f, 2.15f}, Z, dark, .045f);
            }
            f.pipe({{.92f, s * .93f, 2.09f}, {.92f, s * .93f, 2.18f}, {.78f, s * .93f, 2.18f}, {.78f, s * .93f, 2.09f}}, .016f, paint, .04f);
            f.pipe({{-3.1f, s * .9f, 2.09f}, {-3.1f, s * .9f, 2.18f}, {-3.24f, s * .9f, 2.18f}, {-3.24f, s * .9f, 2.09f}}, .016f, paint, .04f);
        }
        a.slab(fillet({{.9f, -.95f}, {1.72f, -.95f}, {1.72f, -.12f}, {.9f, -.12f}}, .06f, 4), 2.095f, 2.125f, paint, .008f);
        a.local(at({1.31f, -.53f, 2.155f}) * Mat4::rotation_z(kHalfPi)).louvre(.62f, .6f, 9, patch, paint, black, .03f);
        for (auto q : {Outline{{-1.02f, -.95f}, {-.45f, -.95f}, {-.45f, .95f}, {-1.02f, .95f}}, Outline{{-3.2f, -.8f}, {-2.85f, -.8f}, {-2.85f, .8f}, {-3.2f, .8f}}})
            a.slab(fillet(q, .05f, 3), 2.095f, 2.1025f, tread, .002f, 1);
        // Muffled exhaust runs along the right roof edge.
        f.rod({.62f, -1.0f, 2.2f}, {-.42f, -1.0f, 2.2f}, .1f, cast, 24);
        f.pipe({{.60f, -1.0f, 2.2f}, {.8f, -1.0f, 2.2f}, {.86f, -.94f, 2.06f}}, .05f, cast, .1f, 14);
        f.pipe({{-.40f, -1.0f, 2.2f}, {-.58f, -1.0f, 2.2f}, {-.66f, -1.08f, 2.28f}}, .048f, cast, .08f, 14);
        for (float x : {.4f, -.2f}) f.box({x, -1.0f, 2.13f}, {.05f, .2f, .1f}, patch, .008f);
        whip(f, {-3.12f, .62f, 2.13f}, 1.5f, {-.18f, .03f, 0});
        whip(f, {.62f, -.66f, 2.13f}, 1.25f, {-.15f, -.04f, 0});
    }

    void weaponStation() {
        // Remote station: slewing base, sensor pod and cradle-mounted heavy gun.
        auto a = group("Remote optical and weapon station", turret, .09f).local(at({-.30f, -.34f, 2.09f}) * Mat4::rotation_z(deg_to_rad(params.get_float("station_yaw_deg", 9))));
        a.local(Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .40f}, {.05f, .40f}, {.06f, .36f}, {.09f, .34f}, {.15f, .27f}, {.17f, .27f}, {.17f, 0}}, paint, 56);
        a.boltRing(Z * .055f, Z, .38f, 20, .013f, false);
        for (float s : sides) a.solid({{-.18f, s * .15f, .16f}, {.18f, s * .15f, .16f}, {-.18f, s * .20f, .16f}, {.18f, s * .20f, .16f}, {-.09f, s * .15f, .47f}, {.11f, s * .15f, .47f},
                                      {-.09f, s * .20f, .47f}, {.11f, s * .20f, .47f}}, paint, .012f);
        a.rod({0, -.26f, .40f}, {0, .26f, .40f}, .05f, dark, 20);
        auto g = a.local(at({0, 0, .40f}) * Mat4::rotation_y(-.05f));
        g.box({.05f, 0, 0}, {.66f, .1f, .13f}, dark, .012f);
        g.box({-.12f, 0, .075f}, {.34f, .09f, .03f}, dark, .008f);
        g.rod({.36f, 0, .01f}, {.7f, 0, .01f}, .036f, dark, 16);
        for (int i = 0; i < 6; i++) g.rod({.42f + .045f * i, 0, .01f}, {.435f + .045f * i, 0, .01f}, .040f, black, 14);
        g.rod({.7f, 0, .01f}, {1.42f, 0, .01f}, .021f, dark, 14, .018f);
        g.rod({1.40f, 0, .01f}, {1.52f, 0, .01f}, .029f, dark, 14);
        g.rod({1.52f, 0, .01f}, {1.522f, 0, .01f}, .013f, black, 10);
        // Ammunition can on the left, day/thermal sensor pod on the right.
        g.box({.02f, .33f, -.03f}, {.42f, .2f, .28f}, patch, .014f);
        g.box({.02f, .33f, .118f}, {.43f, .21f, .02f}, paint, .005f);
        g.box({.05f, .17f, .035f}, {.12f, .16f, .05f}, zinc, .01f);
        g.solid({{-.2f, -.46f, -.12f}, {.24f, -.46f, -.12f}, {.24f, -.24f, -.12f}, {-.2f, -.24f, -.12f}, {-.2f, -.46f, .16f}, {.30f, -.46f, .16f}, {.30f, -.24f, .16f}, {-.2f, -.24f, .16f}}, paint, .02f);
        g.rod({.262f, -.40f, .06f}, {.292f, -.40f, .06f}, .046f, dark, 24), g.rod({.286f, -.40f, .06f}, {.294f, -.40f, .06f}, .037f, optic, 24);
        g.rod({.262f, -.30f, .06f}, {.292f, -.30f, .06f}, .035f, dark, 24), g.rod({.286f, -.30f, .06f}, {.294f, -.30f, .06f}, .027f, optic, 24);
        g.box({.256f, -.35f, -.05f}, {.02f, .1f, .05f}, optic, .004f);
        a.hose({{-.15f, -.2f, .17f}, {-.28f, -.26f, .28f}, {-.26f, -.34f, .42f}, {-.18f, -.36f, .44f}}, .012f);
        // Smoke grenade banks on the shoulders of the mount.
        for (float s : sides) {
            auto d = a.local(at({-.1f, s * .40f, .2f}) * Mat4::rotation_z(s * .7f));
            d.box({0, 0, 0}, {.13f, .32f, .1f}, paint, .012f);
            for (int i = 0; i < 4; i++) {
                Vec3 root{.05f, -.12f + .08f * i, .02f}, dir = normalize(Vec3{1, (i - 1.5f) * .14f, .6f});
                d.rod(root, root + dir * .17f, .032f, paint, 18), d.rod(root + dir * .145f, root + dir * .175f, .036f, dark, 18);
            }
        }
    }

    void sternAndStowage() {
        auto a = group("Rear ramp", body), f = group("Rear fittings", fittings), w = group("Wire stowage baskets", fittings, 0), load = group("Crew stowage", stowage, .12f);
        // Stern face leans forward slightly toward the roof.
        Vec3 n = normalize(Vec3{-1, 0, .09f}), u = normalize(cross(-Y, n)) * -1.f;
        if (u.z < 0) u = -u;
        auto r = a.local(Mat4::from_basis(-Y, u, n, {stern, 0, 1.2f}));
        r.prism(fillet({{-.80f, -.50f}, {.80f, -.50f}, {.80f, .80f}, {-.80f, .80f}}, .05f, 4), -.02f, .055f, paint, .014f, 3);
        r.prism(fillet({{-.36f, -.28f}, {.36f, -.28f}, {.36f, .70f}, {-.36f, .70f}}, .08f, 5), .05f, .085f, patch, .010f, 3);
        r.box({.2f, .48f, .092f}, {.2f, .08f, .018f}, optic, .004f);
        r.handle({.27f, .05f, .085f}, {.27f, .24f, .085f}, Z, dark);
        for (float y : {-.12f, .5f}) r.box({-.38f, y, .085f}, {.12f, .1f, .05f}, dark, .01f);
        for (float x : {-.62f, .62f}) {
            r.rod({x - .12f, -.52f, .03f}, {x + .12f, -.52f, .03f}, .045f, dark, 18);
            r.box({x, -.47f, .05f}, {.16f, .12f, .04f}, dark, .01f);
            r.boltRing({x, .55f, .055f}, Z, .06f, 6, .013f);
            // Raising rams tucked beside the opening.
            f.ram({stern - .07f, x * 1.46f, .98f}, {stern - .02f, x * 1.46f, 1.72f}, .034f, .35f, paint, chrome, iron);
        }
        for (float s : sides) {
            auto t = f.mirrored(s);
            t.box({stern - .012f, 1.14f, 1.42f}, {.106f, .1f, .26f}, dark, .012f);
            t.box({stern - .068f, 1.14f, 1.48f}, {.008f, .07f, .07f}, red, .002f);
            t.box({stern - .068f, 1.14f, 1.38f}, {.008f, .07f, .07f}, amber, .002f);
            t.shackle({stern + .06f, .82f, .86f}, -X, .058f, paint, iron);
        }
        f.rod({stern + .1f, 0, .62f}, {stern - .14f, 0, .62f}, .045f, cast, 16);
        f.box({stern - .15f, 0, .62f}, {.1f, .15f, .15f}, cast, .025f);
        a.local(facing({stern + .038f, -1.13f, 1.66f}, {-1, 0, .09f}, -Y)).stencil("27", .13f, ink);
        // Baskets hang on the sloped upper sides and behind the roof hatches.
        Rng rng(seed.child("stowage"));
        for (float s : sides) {
            auto m = w.mirrored(s), c = load.mirrored(s);
            float x0 = s > 0 ? -3.1f : -2.7f, x1 = s > 0 ? -1.05f : -.95f;
            m.basket({x0, 1.24f, 1.84f}, {x1, 1.56f, 2.16f}, .105f, dark);
            for (float x : {x0 + .15f, (x0 + x1) * .5f, x1 - .15f}) m.solid({{x - .02f, 1.1f, 1.92f}, {x + .02f, 1.1f, 1.92f}, {x - .02f, 1.34f, 1.6f}, {x + .02f, 1.34f, 1.6f}, {x - .02f, 1.5f, 1.835f}, {x + .02f, 1.5f, 1.835f},
                                                                           {x - .02f, 1.18f, 1.86f}, {x + .02f, 1.18f, 1.86f}}, paint, .004f);
            for (int i = 0; i < 3; i++) {
                float len = rng.range(.56f, .66f), size = rng.range(.125f, .15f), yaw = rng.range(-.07f, .07f), pick = rng.uniform();
                float x = lerpf(x0 + .36f, x1 - .34f, i / 2.f);
                if (i == 1 && s > 0)
                    for (float k : sides) c.local(at({x + k * .19f, 1.39f, 1.85f})).jerrycan({}, patch, dark);
                else
                    c.duffel({x, 1.40f, 1.85f}, len, size, yaw, pick < .5f ? canvas : fabric, webbing);
            }
        }
        w.basket({-3.40f, -.72f, 2.12f}, {-2.92f, .72f, 2.36f}, .115f, dark);
        load.duffel({-3.16f, .02f, 2.13f}, 1.25f, .15f, kHalfPi + .03f, canvas, webbing);
        // Pioneer tools and recovery cable strapped to the left bow quarter.
        f.rod({1.62f, 1.245f, 1.86f}, {.55f, 1.245f, 1.86f}, .017f, timber, 10);
        f.solid({{1.6f, 1.23f, 1.80f}, {1.6f, 1.23f, 1.92f}, {1.6f, 1.262f, 1.80f}, {1.6f, 1.262f, 1.92f}, {1.86f, 1.225f, 1.82f}, {1.86f, 1.225f, 1.90f}, {1.86f, 1.24f, 1.82f}, {1.86f, 1.24f, 1.90f}}, dark, .004f);
        for (float x : {1.35f, .8f}) f.box({x, 1.235f, 1.86f}, {.04f, .05f, .07f}, dark, .008f);
        Path cable;
        for (int i = 0; i <= 20; i++) cable.push_back({lerpf(1.6f, -.85f, i / 20.f), -1.30f, 1.76f + .012f * std::sin(.9f * i)});
        f.pipe(cable, .014f, iron, .05f, 8);
        for (float x : {1.5f, .7f, -.1f, -.8f}) f.box({x, -1.285f, 1.76f}, {.03f, .05f, .06f}, dark, .008f);
    }

    void build() {
        runningGear();
        hull();
        crewStations();
        weaponStation();
        sternAndStowage();
        workSurface({-4.0f, -1.95f}, {4.0f, 1.95f}, [&](float x, float y) {
            float side = std::abs(std::abs(y) - gauge), z = 0;
            float rut = 1 - smoothstep(.13f, .20f, side), phase = std::abs(std::fmod(x + 20 + side * .4f, .142f) / .142f - .5f) * 2;
            z -= rut * (.010f + .010f * smoothstep(.25f, .55f, phase));
            z += .016f * bell((side - .225f) / .05f);
            return z;
        });
        asset.terrain_hint.preferred_camera_dist = 7.5f;
        asset.terrain_hint.preferred_target_z = 1.35f;
        complete(18800);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "wheeled_apc_carrier";
    out.category = "vehicle.defense";
    Carrier{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("wheeled_apc_carrier", "vehicle.defense",
                    "8x8 armoured personnel carrier with applique plate, remote weapon station, rear ramp and wire stowage baskets",
                    generate_asset)
