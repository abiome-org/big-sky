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
        bool desert = params.get_string("camo", "desert") == "desert";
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

    // --- Track -----------------------------------------------------------------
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
    // Double-pin shoe: cast body, two bolted rubber pads, end connectors and a
    // centre guide horn. +X runs along the belt, +Z faces outward.
    uint32_t shoe(float pitch, float width) {
        Prototype proto;
        proto.name = "Rubber-padded track shoe";
        Assembly a{proto.meshes.emplace_back(), hoses, bolts, running};
        float h = pitch * .5f, w = width * .5f;
        for (float s : sides) {
            float y0 = s * .045f, y1 = s * (w - .035f);
            a.plate(fillet({{-h + .012f, -.026f}, {h - .012f, -.026f}, {h - .006f, .004f}, {h - .022f, .026f}, {-h + .022f, .026f}, {-h + .006f, .004f}}, .012f, 2), y0, y1, cast, .004f, 1);
            // Pads carry a chamfered block split by a drainage groove.
            for (float k : sides)
                a.solid({{k * .008f, y0 + s * .012f, .02f}, {k * (h - .02f), y0 + s * .012f, .02f}, {k * (h - .02f), y1 - s * .008f, .02f}, {k * .008f, y1 - s * .008f, .02f},
                         {k * .012f, y0 + s * .022f, .056f}, {k * (h - .032f), y0 + s * .022f, .056f}, {k * (h - .032f), y1 - s * .02f, .056f}, {k * .012f, y1 - s * .02f, .056f}}, pads, .005f);
            a.box({h, s * (w - .012f), 0}, {.105f, .036f, .056f}, iron, .012f);
            for (float k : sides) a.rod({h + k * .026f, s * (w - .03f), 0}, {h + k * .026f, s * (w + .012f), 0}, .017f, iron, 10);
        }
        a.box({h, 0, .0f}, {.1f, .062f, .05f}, iron, .01f);
        a.solid({{h - .045f, -.03f, -.02f}, {h + .045f, -.03f, -.02f}, {h + .045f, .03f, -.02f}, {h - .045f, .03f, -.02f},
                 {h - .018f, -.01f, -.115f}, {h + .018f, -.01f, -.115f}, {h + .018f, .01f, -.115f}, {h - .018f, .01f, -.115f}}, cast, .006f);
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

// 65 t class main battle tank with composite wedge armour. +X faces the glacis,
// +Y is the loader's side.
struct Tank : Machine {
    static constexpr float gauge = 1.42f, belt = .635f, pitch = .194f, ref = .044f;
    static constexpr float road = .318f, hubs = ref + .028f + road;
    float traverse = deg_to_rad(clampf(params.get_float("turret_yaw_deg", 0), -180, 180));
    float elevation = deg_to_rad(clampf(params.get_float("gun_elevation_deg", 1.2f), -8, 20));

    static float station(int i) { return 2.18f - .762f * i; }

    uint32_t roadWheel(float r, bool toothed) {
        Prototype proto;
        proto.name = toothed ? "Drive sprocket" : "Dual road wheel";
        Fasteners unused;
        Assembly a{proto.meshes.emplace_back(), hoses, unused, running};
        for (float s : sides) {
            float i = .062f, o = .205f;
            auto half = a.local(Mat4::scale({1, s, 1}));
            if (toothed) {
                // Bolted sprocket ring that engages the end connectors.
                Outline ring;
                for (int k = 0; k < 11; k++)
                    for (int j = 0; j < 10; j++) {
                        float t = kTwoPi * (k + j / 10.f) / 11, u = std::abs(j / 10.f - .5f) * 2;
                        float q = r - .03f + .075f * (1 - smoothstep(.18f, .6f, u));
                        ring.push_back({q * std::cos(t), q * std::sin(t)});
                    }
                half.plate(ring, .245f, .285f, iron, .008f, 2);
                half.turned({{.06f, r - .05f}, {.24f, r - .05f}, {.286f, r - .065f}, {.287f, r * .62f}, {.25f, r * .55f}, {.25f, 0}}, paint, 40);
            } else {
                half.turned({{i, r - .05f}, {i, r - .008f}, {i + .008f, r}, {o - .008f, r}, {o, r - .008f}, {o, r - .052f}}, pads, 48);
                half.turned({{o, r - .052f}, {o + .006f, r - .058f}, {o - .006f, r - .075f}, {o - .05f, r - .088f}, {o - .075f, r * .58f}, {o - .045f, r * .45f},
                             {o - .02f, r * .42f}, {o - .02f, .06f}}, paint, 48);
                half.turned({{i, 0}, {i, r - .05f}}, dark, 32);
            }
            // Hub cap with its oil sight glass and ring of studs.
            float face = toothed ? .25f : o - .02f;
            half.turned({{face, .115f}, {face + .035f, .112f}, {face + .06f, .096f}, {face + .068f, .06f}, {face + .068f, 0}}, paint, 32);
            half.turned({{face + .068f, .034f}, {face + .076f, .033f}, {face + .077f, 0}}, optic, 18);
            int studs = toothed ? 12 : 10;
            for (int k = 0; k < studs; k++) {
                float t = kTwoPi * k / studs, q = toothed ? r * .72f : .118f;
                Vec3 p{q * std::sin(t), toothed ? .285f : face - .004f, q * std::cos(t)};
                half.rod(p, p + Y * .022f, .012f, zinc, 6);
            }
        }
        return asset.add_prototype(std::move(proto));
    }

    void suspension() {
        uint32_t link = shoe(pitch, belt), wheelId = roadWheel(road, false), driveId = roadWheel(.33f, true);
        float in = .028f;
        Belt loop({{station(6), hubs, road + in}, {station(0), hubs, road + in}, {3.08f, .80f, .30f + in}, {-3.2f, .78f, .33f + in}}, .012f);
        InstanceGroup roads, drives;
        roads.prototype_index = wheelId, drives.prototype_index = driveId;
        auto a = group("Torsion bars, road arms and dampers", running, .13f);
        for (float s : sides) {
            lay(loop, link, s * gauge, pitch);
            for (int i = 0; i < 7; i++) {
                Rng rng(seed.child(s > 0 ? "left wheel" : "right wheel", i));
                float spin = rng.range(0, kTwoPi);
                roads.add(at({station(i), s * gauge, hubs}) * Mat4::rotation_y(spin));
                Vec3 pivot{station(i) + .42f, s * 1.08f, hubs + .17f}, hub{station(i), s * 1.17f, hubs};
                a.rod(pivot - Y * (s * .08f), pivot + Y * (s * .09f), .1f, dark, 20);
                a.rod(pivot + Y * (s * .05f), hub, .062f, dark, 14, .05f);
            }
            roads.add(at({3.08f, s * gauge, .80f}) * Mat4::scale({.945f, 1, .945f}));
            drives.add(at({-3.2f, s * gauge, .78f}));
            a.rod({3.08f, s * .95f, .80f}, {3.08f, s * 1.25f, .80f}, .12f, dark, 20);
            a.rod({-3.2f, s * .9f, .78f}, {-3.2f, s * 1.2f, .78f}, .26f, dark, 32);
            for (float x : {1.3f, -1.1f}) {
                a.rod({x, s * (gauge - .13f), 1.0f}, {x, s * (gauge + .13f), 1.0f}, .075f, pads, 20);
                a.rod({x, s * 1.0f, 1.0f}, {x, s * (gauge + .17f), 1.0f}, .035f, dark, 12);
            }
        }
        asset.instances.push_back(std::move(roads));
        asset.instances.push_back(std::move(drives));
    }

    void hull() {
        auto a = group("Hull weldment", body), f = a.as(fittings);
        // Tub between the tracks, then sponsons and the shallow composite glacis.
        a.plate({{-3.86f, .74f}, {-3.62f, .46f}, {3.02f, .46f}, {3.9f, .98f}, {3.9f, 1.12f}, {-3.9f, 1.3f}}, -1.05f, 1.05f, paint, .018f);
        a.solid({{-3.92f, -1.76f, 1.17f}, {-3.92f, 1.76f, 1.17f}, {1.86f, -1.76f, 1.17f}, {1.86f, 1.76f, 1.17f}, {-3.95f, -1.76f, 1.46f}, {-3.95f, 1.76f, 1.46f},
                 {1.86f, -1.76f, 1.46f}, {1.86f, 1.76f, 1.46f}}, paint, .014f);
        a.solid({{1.8f, -1.08f, 1.02f}, {1.8f, 1.08f, 1.02f}, {1.8f, -1.08f, 1.46f}, {1.8f, 1.08f, 1.46f}, {3.93f, -1.08f, .97f}, {3.93f, 1.08f, .97f},
                 {3.96f, -1.08f, 1.09f}, {3.96f, 1.08f, 1.09f}}, paint, .016f);
        a.box({1.862f, 0, 1.462f}, {.022f, 3.4f, .012f}, patch, .004f);
        for (float s : sides) {
            auto m = a.mirrored(s), t = f.mirrored(s);
            // Fender over the front run, folding down into a rubber-edged guard.
            m.solid({{1.84f, 1.1f, 1.22f}, {1.84f, 1.76f, 1.22f}, {1.84f, 1.1f, 1.45f}, {1.84f, 1.76f, 1.45f}, {3.42f, 1.1f, 1.19f}, {3.42f, 1.76f, 1.19f},
                     {3.42f, 1.1f, 1.235f}, {3.42f, 1.76f, 1.235f}}, paint, .01f);
            m.plate(m.strip({{3.4f, 1.225f}, {3.62f, 1.2f}, {3.74f, 1.1f}, {3.78f, .96f}}, .022f), 1.1f, 1.77f, paint, .006f, 1);
            m.plate(m.strip({{3.772f, .97f}, {3.79f, .72f}}, .012f), 1.12f, 1.75f, rubber, .003f, 1);
            m.plate(m.strip({{-3.94f, 1.18f}, {-3.99f, .82f}}, .014f), 1.12f, 1.75f, rubber, .003f, 1);
            // Headlight cluster inside its brush guard.
            t.box({3.22f, 1.2f, 1.27f}, {.2f, .26f, .05f}, patch, .008f);
            t.lamp({3.3f, 1.15f, 1.37f}, X, .12f, paint, chrome, lens);
            t.lamp({3.3f, 1.29f, 1.35f}, X, .08f, paint, optic, lens);
            t.pipe({{3.42f, 1.03f, 1.2f}, {3.42f, 1.03f, 1.47f}, {3.42f, 1.38f, 1.47f}, {3.42f, 1.38f, 1.2f}}, .013f, paint, .05f);
            t.pipe({{3.42f, 1.2f, 1.47f}, {3.16f, 1.2f, 1.46f}, {3.02f, 1.2f, 1.26f}}, .012f, paint, .05f);
            t.shackle({3.93f, .74f, 1.0f}, X, .062f, paint, iron);
            t.shackle({-3.9f, .72f, .86f}, -X, .062f, paint, iron);
            // Lifting eyes and grab handles along the sponson roof.
            for (float x : {1.55f, -3.72f}) t.pipe({{x - .06f, 1.62f, 1.44f}, {x - .06f, 1.62f, 1.54f}, {x + .06f, 1.62f, 1.54f}, {x + .06f, 1.62f, 1.44f}}, .014f, paint, .04f);
        }
        skirts();
        // Driver's hatch under the gun with three vision blocks.
        a.slab(fillet({{1.32f, -.36f}, {2.0f, -.3f}, {2.0f, .3f}, {1.32f, .36f}}, .1f, 5), 1.45f, 1.52f, patch, .018f, 3);
        for (float t : {-.62f, 0.f, .62f}) f.periscope({2.02f + .1f * std::cos(t) - .05f, .36f * std::sin(t), 1.44f}, {std::cos(t), std::sin(t), 0}, .19f, paint, optic);
        f.handle({1.5f, -.12f, 1.52f}, {1.5f, .12f, 1.52f}, Z, dark);
        // Bolt-on glacis plates and spare shoes clamped across the nose.
        for (float s : sides)
            a.tile({Vec3{2.35f, s > 0 ? .12f : -1.0f, 1.365f}, {3.7f, s > 0 ? .12f : -1.0f, 1.133f}, {3.7f, s > 0 ? 1.0f : -.12f, 1.133f}, {2.35f, s > 0 ? 1.0f : -.12f, 1.365f}}, .02f, .016f, paint, 4, .02f);
        engineDeck(a, f);
        // Braided recovery cable stowed along the right sponson.
        Path cable;
        for (int i = 0; i <= 26; i++) {
            float x = lerpf(1.7f, -3.3f, i / 26.f);
            cable.push_back({x, -1.66f + .03f * std::sin(5 * x), 1.485f + .006f * std::sin(9 * x)});
        }
        f.pipe(cable, .017f, iron, .06f, 8);
        for (float x : {1.72f, -3.36f}) f.pad({x, -1.66f, 1.49f}, {.16f, .07f, .05f}, .022f, iron);
        // Pioneer tools on the left sponson.
        f.rod({.9f, 1.68f, 1.49f}, {-.25f, 1.68f, 1.49f}, .018f, timber, 10);
        f.box({1.04f, 1.68f, 1.488f}, {.3f, .13f, .014f}, dark, .005f);
        f.rod({-.5f, 1.68f, 1.49f}, {-1.42f, 1.68f, 1.49f}, .017f, timber, 10);
        f.box({-1.44f, 1.68f, 1.49f}, {.08f, .16f, .05f}, dark, .012f);
        for (float x : {.6f, -.1f, -.7f, -1.25f}) f.box({x, 1.68f, 1.495f}, {.035f, .07f, .055f}, dark, .006f);
    }

    void number(Assembly a, float s) const { a.local(facing({1.11f, s * 1.8655f, 1.13f}, Y * s, X * -s)).stencil("B 42", .17f, ink); }

    void skirts() {
        auto a = group("Ballistic side skirts", body, .1f);
        // Seven hinged panels per side. The last one is notched around the sprocket.
        constexpr float cuts[]{3.42f, 2.52f, 1.58f, .64f, -.3f, -1.24f, -2.18f, -3.05f};
        for (float s : sides) {
            auto m = a.mirrored(s);
            for (int i = 0; i < 7; i++) {
                Rng rng(seed.child(s > 0 ? "left skirt" : "right skirt", i));
                float lean = rng.range(-.012f, .012f), drop = rng.range(-.008f, .008f);
                float x0 = cuts[i + 1] + .007f, x1 = cuts[i] - .007f, thick = i < 3 ? .075f : .042f, z0 = .60f + drop;
                Outline o{{x0, z0}, {x1, z0}, {x1, 1.36f}, {x0, 1.36f}};
                if (i == 0) o = {{x0, z0}, {x1 - .28f, z0}, {x1, .92f}, {x1, 1.2f}, {x1 - .1f, 1.235f}, {x0, 1.36f}};
                if (i == 6) o = {{x0, .86f}, {x0 + .2f, .82f}, {x0 + .46f, z0}, {x1, z0}, {x1, 1.36f}, {x0, 1.36f}};
                auto p = m.local(at({0, 1.79f, 1.36f}) * Mat4::rotation_x(lean) * at({0, 0, -1.36f}));
                p.plate(o, 0, thick, i % 3 == 1 ? patch : paint, .008f);
                // Hinge pins, lifting slots and through bolts.
                for (float x : {x0 + .16f, x1 - .16f}) {
                    if (i == 0 && x > 3) continue;
                    p.rod({x - .07f, thick * .5f, 1.385f}, {x + .07f, thick * .5f, 1.385f}, .024f, dark, 12);
                    p.box({x, -.01f, 1.41f}, {.1f, .05f, .05f}, dark, .008f);
                    for (float z : {.98f, 1.24f}) p.bolt({x, thick, z}, Y, .026f);
                }
                if (i && i < 6) {
                    p.box({(x0 + x1) * .5f, thick + .001f, .75f}, {.16f, .004f, .05f}, black, 0);
                    p.handle({(x0 + x1) * .5f - .09f, thick, .84f}, {(x0 + x1) * .5f + .09f, thick, .84f}, Y, dark, .035f, .007f);
                }
            }
            number(a, s);
            // Retaining strake along the sponson edge.
            m.box({-.55f, 1.775f, 1.445f}, {5.0f, .05f, .05f}, paint, .01f);
        }
    }

    void engineDeck(Assembly a, Assembly f) {
        a.slab(fillet({{-3.88f, -1.3f}, {-1.75f, -1.3f}, {-1.75f, 1.3f}, {-3.88f, 1.3f}}, .05f), 1.45f, 1.505f, paint, .012f);
        for (float s : sides) {
            for (float x : {-2.2f, -3.0f})
                a.local(at({x, s * .72f, 1.536f}) * Mat4::rotation_z(kHalfPi)).louvre(.9f, .68f, 11, patch, paint, black, .03f);
            f.local(at({-3.62f, s * .9f, 1.5f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .09f}, {.03f, .09f}, {.036f, .08f}, {.036f, 0}}, patch, 24);
        }
        for (int i = 0; i < 7; i++)
            for (float s : sides) a.bolt({-1.86f - i * .32f, s * 1.24f, 1.505f}, Z, .018f);
        // Rear plate dominated by the turbine exhaust and cooling grilles.
        a.box({-3.93f, 0, 1.18f}, {.08f, 3.3f, .56f}, paint, .014f);
        for (int i = -1; i <= 1; i++)
            a.local(facing({-4.02f, i * .98f, 1.17f}, -X, -Y)).louvre(.9f, .46f, 8, patch, i ? paint : cast, black, .05f);
        for (float s : sides) {
            f.box({-4.0f, s * 1.60f, 1.3f}, {.09f, .15f, .13f}, dark, .012f);
            f.box({-4.046f, s * 1.60f, 1.325f}, {.008f, .1f, .035f}, red, .002f);
            f.box({-4.046f, s * 1.60f, 1.27f}, {.008f, .1f, .035f}, amber, .002f);
        }
        f.rod({-3.74f, 0, .72f}, {-3.98f, 0, .72f}, .05f, cast, 18);
        f.box({-4.0f, 0, .72f}, {.09f, .16f, .16f}, cast, .025f);
        f.pad({-3.9f, -1.35f, .94f}, {.16f, .26f, .24f}, .03f, patch);
        a.local(facing({-3.862f, .62f, .92f}, {-1, 0, -.2f}, -Y)).stencil("B 42", .13f, ink);
    }

    void turretShell(Assembly a) {
        // Roof falls toward the gun; the same cutting plane trims every block.
        std::vector<std::array<Vec3, 2>> roof{{Vec3{.17f, 0, 1}, Vec3{.5f, 0, 2.36f}}};
        for (float s : sides) {
            auto m = a.mirrored(s);
            // Composite cheek wedge
            m.solid({{2.2f, .43f, 1.56f}, {1.1f, 1.71f, 1.56f}, {-1.2f, 1.71f, 1.56f}, {-1.2f, .3f, 1.56f}, {1.647f, .43f, 2.4f}, {.718f, 1.51f, 2.4f}, {-1.2f, 1.51f, 2.4f},
                     {-1.2f, .3f, 2.4f}}, paint, .018f, {roof[0], {Z, {0, 0, 2.36f}}});
            // Welded seam between special armour and the turret side.
            m.box({.52f, 1.645f, 1.84f}, {.02f, .02f, .5f}, patch, .004f);
        }
        a.solid({{1.4f, -.46f, 1.56f}, {1.4f, .46f, 1.56f}, {-1.3f, .46f, 1.56f}, {-1.3f, -.46f, 1.56f}, {1.4f, -.46f, 2.4f}, {1.4f, .46f, 2.4f}, {-1.3f, .46f, 2.4f}, {-1.3f, -.46f, 2.4f}},
                paint, .004f, {roof[0], {Z, {0, 0, 2.358f}}});
        // Ammunition bustle with blow-off panels
        a.solid({{-1.18f, -1.70f, 1.63f}, {-1.18f, 1.70f, 1.63f}, {-2.92f, -1.42f, 1.67f}, {-2.92f, 1.42f, 1.67f}, {-1.18f, -1.505f, 2.352f}, {-1.18f, 1.505f, 2.352f},
                 {-2.92f, -1.23f, 2.352f}, {-2.92f, 1.23f, 2.352f}}, paint, .016f);
        for (float s : sides) {
            a.slab(fillet({{-2.8f, s * .09f}, {-1.9f, s * .09f}, {-1.9f, s * 1.12f}, {-2.8f, s * 1.06f}}, .05f, 3), 2.345f, 2.374f, patch, .008f);
            for (int i = 0; i < 5; i++)
                for (float y : {.15f, 1.0f}) a.bolt({-2.7f + i * .175f, s * y, 2.374f}, Z, .018f);
        }
        a.local(at({0, 0, 1.44f}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, 1.16f}, {.05f, 1.16f}, {.06f, 1.12f}, {.14f, 1.12f}}, dark, 64);
        // Anti-slip panels bonded to the walkable roof.
        for (auto q : {Outline{{-1.75f, -1.32f}, {-1.28f, -1.34f}, {-1.28f, 1.34f}, {-1.75f, 1.32f}}, Outline{{-1.1f, .95f}, {.3f, .95f}, {.3f, 1.38f}, {-1.1f, 1.38f}},
                       Outline{{-1.1f, -1.38f}, {.3f, -1.38f}, {.3f, -1.02f}, {-1.1f, -1.02f}}})
            a.slab(fillet(q, .05f, 3), 2.35f, 2.3625f, tread, .002f, 1);
    }

    void gun(Assembly a) {
        // Everything on the trunnion elevates together; local +Y runs to the muzzle.
        auto m = a.local(at({1.45f, 0, 1.94f}) * Mat4::rotation_y(-elevation));
        m.solid({{0, -.4f, -.3f}, {0, .4f, -.3f}, {0, -.4f, .30f}, {0, .4f, .30f}, {.62f, -.38f, -.27f}, {.62f, .38f, -.27f}, {.78f, -.36f, -.12f}, {.78f, .36f, -.12f},
                 {.70f, -.36f, .1f}, {.70f, .36f, .1f}, {.42f, -.38f, .24f}, {.42f, .38f, .24f}}, paint, .02f);
        auto bore = m.local(Mat4::from_basis(Y, X, -Z, {}));
        float tip = 4.42f;
        bore.turned({{.66f, .19f}, {.86f, .185f}, {.9f, .165f}, {.98f, .155f}, {.985f, .118f}, {1.6f, .112f}, {1.604f, .116f}, {1.64f, .116f}, {1.644f, .110f}, {2.02f, .106f}}, paint, 40);
        // Concentric bore evacuator
        bore.turned({{2.0f, .108f}, {2.04f, .145f}, {2.1f, .152f}, {2.72f, .15f}, {2.80f, .14f}, {2.86f, .102f}}, paint, 40);
        bore.turned({{2.86f, .102f}, {3.5f, .096f}, {3.503f, .1f}, {3.54f, .1f}, {3.543f, .094f}, {4.2f, .089f}, {4.205f, .098f}, {tip - .02f, .098f}, {tip, .09f}, {tip, .061f}}, paint, 40);
        bore.turned({{tip, .061f}, {tip - .5f, .06f}, {tip - .5f, 0}}, black, 32);
        for (float y : {1.3f, 1.95f, 3.1f, 3.9f})
            for (float t : {.4f, kPi + .4f}) {
                float r = y < 2 ? .113f : .096f;
                m.box({y, r * std::cos(t), r * std::sin(t)}, {.05f, .024f, .024f}, dark, .004f);
            }
        // Muzzle reference sensor, coaxial port and mantlet lifting eyes.
        m.box({tip - .07f, 0, .115f}, {.1f, .055f, .055f}, dark, .01f);
        m.rod({.6f, -.27f, .02f}, {.83f, -.27f, .02f}, .036f, dark, 18);
        m.rod({.83f, -.27f, .02f}, {.832f, -.27f, .02f}, .022f, black, 14);
        for (float s : sides) m.bolt({.5f, s * .3f, .205f}, Vec3{.42f, 0, 1}, .024f);
        // Rubberised dust cover closing the slot above the mantlet.
        m.plate(m.strip({{-.08f, .30f}, {.2f, .315f}, {.43f, .25f}}, -.02f), -.41f, .41f, plastic, .006f);
    }

    void machineGun(Assembly a, Vec3 p, float yaw, float pitchUp, float size) {
        auto g = a.local(at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-pitchUp) * Mat4::scale(size));
        g.box({0, 0, 0}, {.62f, .075f, .12f}, dark, .01f);
        g.box({-.06f, 0, .065f}, {.36f, .08f, .022f}, dark, .006f);
        g.rod({.3f, 0, .01f}, {.62f, 0, .01f}, .034f, dark, 14);
        g.rod({.6f, 0, .01f}, {1.32f, 0, .01f}, .02f, dark, 12, .017f);
        g.rod({1.30f, 0, .01f}, {1.42f, 0, .01f}, .027f, dark, 12);
        g.rod({1.42f, 0, .01f}, {1.422f, 0, .01f}, .012f, black, 10);
        for (float s : sides) g.rod({-.32f, s * .05f, -.03f}, {-.42f, s * .06f, -.01f}, .014f, plastic, 8);
        g.box({.04f, .17f, -.03f}, {.3f, .17f, .19f}, webbing, .012f);
        g.solid({{-.08f, -.03f, -.06f}, {.12f, -.03f, -.06f}, {.12f, .03f, -.06f}, {-.08f, .03f, -.06f}, {.0f, -.03f, -.24f}, {.06f, -.03f, -.24f}, {.06f, .03f, -.24f}, {.0f, .03f, -.24f}}, dark, .006f);
    }

    void hatch(Assembly a, Vec3 p, float r, float open) {
        auto h = a.local(at(p) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1}));
        h.turned({{-.02f, r + .09f}, {.035f, r + .09f}, {.05f, r + .07f}, {.05f, r}, {.0f, r}}, paint, 48);
        auto lid = a.local(at(p + Vec3{-r, 0, .055f}) * Mat4::rotation_y(-open) * at({r, 0, 0}) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1}));
        lid.turned({{0, r - .02f}, {.0f, r + .035f}, {.03f, r + .03f}, {.05f, r - .06f}, {.052f, 0}}, patch, 48);
        a.box(p + Vec3{-r - .05f, 0, .05f}, {.12f, .3f, .05f}, dark, .01f);
        a.handle(p + Vec3{.1f, -.1f, .1f}, p + Vec3{.1f, .1f, .1f}, Z, dark, .045f);
    }

    void roofGear(Assembly a) {
        // Commander's station: eight vision blocks around a raised collar.
        Vec3 c{-.62f, -.58f, 2.36f}, l{-.55f, .58f, 2.36f};
        a.local(at(c) * Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .47f}, {.09f, .45f}, {.12f, .42f}, {.12f, .3f}}, paint, 48);
        for (int i = 0; i < 8; i++) {
            float t = kTwoPi * (i + .5f) / 8;
            a.periscope(c + Vec3{.40f * std::cos(t), .40f * std::sin(t), .1f}, {std::cos(t), std::sin(t), 0}, .2f, paint, optic);
        }
        hatch(a, c + Z * .12f, .28f, 0);
        hatch(a, l, .29f, 0);
        a.periscope(l + Vec3{.46f, .06f, 0}, {1, .12f, 0}, .2f, paint, optic);
        // Skate-mounted heavy machine gun, laid slightly off axis.
        a.rod(c + Vec3{.56f, .1f, 0}, c + Vec3{.56f, .1f, .28f}, .045f, dark, 18);
        machineGun(a, c + Vec3{.54f, .1f, .5f}, .05f, .05f, .95f);
        a.rod(l + Vec3{.2f, .5f, 0}, l + Vec3{.2f, .5f, .2f}, .035f, dark, 16);
        machineGun(a, l + Vec3{.2f, .5f, .38f}, .16f, .03f, .72f);
        // Gunner's primary sight doghouse
        a.solid({{.98f, -1.0f, 2.2f}, {.98f, -.5f, 2.2f}, {.28f, -.5f, 2.3f}, {.28f, -1.0f, 2.3f}, {.98f, -1.0f, 2.58f}, {.98f, -.5f, 2.58f}, {.28f, -.5f, 2.6f}, {.28f, -1.0f, 2.6f}}, paint, .025f);
        a.box({.978f, -.86f, 2.44f}, {.02f, .17f, .16f}, optic, .004f);
        a.box({.978f, -.63f, 2.44f}, {.02f, .14f, .16f}, optic, .004f);
        a.plate(a.strip({{1.1f, 2.6f}, {.9f, 2.605f}}, .012f), -1.0f, -.5f, paint, .003f, 1);
        // Independent thermal viewer: stabilised head on a drum pedestal.
        auto v = a.local(at({.42f, .74f, 2.33f}) * Mat4::rotation_z(.35f));
        v.local(Mat4::rotation_x(kHalfPi) * Mat4::scale({1, 1, -1})).turned({{0, .22f}, {.06f, .22f}, {.075f, .19f}, {.2f, .19f}, {.21f, .175f}, {.21f, 0}}, paint, 40);
        v.solid({{-.2f, -.18f, .21f}, {.2f, -.18f, .21f}, {.2f, .18f, .21f}, {-.2f, .18f, .21f}, {-.17f, -.17f, .56f}, {.2f, -.17f, .56f}, {.2f, .17f, .56f}, {-.17f, .17f, .56f}}, paint, .03f);
        v.box({.2f, 0, .4f}, {.016f, .23f, .22f}, optic, .02f);
        v.boltRing({0, 0, .07f}, Z, .205f, 12, .012f, false);
        // Crosswind mast, spotlight and the roof lifting lugs.
        a.rod({-1.5f, 0, 2.35f}, {-1.5f, 0, 2.78f}, .02f, paint, 10);
        a.rod({-1.5f, 0, 2.78f}, {-1.5f, 0, 2.9f}, .045f, dark, 16);
        for (float s : sides) {
            a.pipe({{-.95f, s * 1.36f, 2.34f}, {-.95f, s * 1.36f, 2.45f}, {-1.09f, s * 1.36f, 2.45f}, {-1.09f, s * 1.36f, 2.34f}}, .016f, paint, .04f);
            a.pipe({{1.16f, s * .66f, 2.18f}, {1.16f, s * .66f, 2.33f}, {1.02f, s * .66f, 2.34f}, {1.02f, s * .66f, 2.2f}}, .016f, paint, .04f);
        }
        whip(a, {-2.7f, 1.12f, 2.38f}, 1.55f, {-.16f, .05f, 0});
        whip(a, {-2.7f, -1.10f, 2.38f}, 1.7f, {-.20f, -.03f, 0});
    }

    void turretSides(Assembly a) {
        for (float s : sides) {
            auto m = a.mirrored(s);
            // Lateral wall leans from (y 1.71, z 1.56) to (y 1.51, z 2.40).
            auto wall = [](float x, float z, float off) { return Vec3{x, 1.71f - .238f * (z - 1.56f) + off, z}; };
            // Smoke dischargers: two rows of angled tubes on a common base.
            auto d = m.local(at(wall(.12f, 2.0f, .02f)) * Mat4::rotation_z(.62f));
            d.solid({{-.2f, -.16f, -.13f}, {.2f, -.02f, -.13f}, {.2f, .12f, -.13f}, {-.2f, .14f, -.13f}, {-.2f, -.16f, .13f}, {.2f, -.02f, .13f}, {.2f, .12f, .13f}, {-.2f, .14f, .13f}}, paint, .012f);
            for (int row = 0; row < 2; row++)
                for (int i = 0; i < 3; i++) {
                    Vec3 root{.12f, -.04f + .10f * i, -.06f + .125f * row};
                    Vec3 dir = normalize(Vec3{1, (i - 1) * .16f, .42f});
                    d.rod(root, root + dir * .21f, .043f, paint, 20);
                    d.rod(root + dir * .17f, root + dir * .215f, .047f, dark, 20);
                    d.rod(root + dir * .215f, root + dir * .217f, .036f, plastic, 16);
                }
            // Sponson boxes with folded lids and draw latches.
            for (int i = 0; i < 2; i++) {
                float x = -.55f - .68f * i;
                m.solid({wall(x - .32f, 1.7f, -.03f), wall(x + .32f, 1.7f, -.03f), wall(x - .32f, 1.7f, .16f), wall(x + .32f, 1.7f, .16f), wall(x - .32f, 2.16f, -.03f),
                         wall(x + .32f, 2.16f, -.03f), wall(x - .32f, 2.16f, .21f), wall(x + .32f, 2.16f, .21f)}, i ? patch : paint, .016f);
                m.box(wall(x, 2.165f, .09f), {.67f, .27f, .018f}, paint, .006f);
                for (float k : sides) m.box(wall(x + k * .2f, 2.09f, .205f), {.05f, .02f, .1f}, dark, .005f);
                m.handle(wall(x - .08f, 1.94f, .185f), wall(x + .08f, 1.94f, .185f), Y, dark, .04f, .007f);
            }
            // Thermal identification panel on the cheek.
            Vec3 n = normalize(Vec3{.758f, .652f, .5f}), mid{1.42f, 1.0f, 1.98f};
            auto p = m.local(facing(mid + n * .022f, n, {-.652f, .758f, 0}));
            p.box({0, 0, 0}, {.56f, .4f, .012f}, dark, .003f);
            for (int i = 0; i < 6; i++) p.local(at({0, -.165f + .066f * i, .016f}) * Mat4::rotation_x(.5f)).box({}, {.54f, .058f, .005f}, patch, .001f);
        }
    }

    void bustle(Assembly a, Assembly load) {
        // Tubular stowage rack wrapped around the ammunition compartment.
        Rng rng(seed.child("stowage"));
        float x0 = -2.94f, x1 = -3.6f, y = 1.4f;
        for (float z : {1.76f, 1.98f, 2.2f}) {
            float r = z > 2.1f ? .021f : .015f;
            a.pipe({{-1.75f, y + .23f, z}, {x0 + .1f, y + .09f, z}, {x1, y, z}, {x1, -y, z}, {x0 + .1f, -y - .09f, z}, {-1.75f, -y - .23f, z}}, r, paint, .14f, 10);
        }
        for (int i = -4; i <= 4; i++) {
            float q = i * .33f;
            a.rod({x1, q, 1.72f}, {x1, q, 2.2f}, .012f, paint, 8);
            a.rod({x1, q, 1.74f}, {x0 + .04f, q, 1.74f}, .012f, paint, 8);
        }
        for (float s : sides)
            for (float x : {-1.9f, -2.25f, -2.6f, -2.95f, -3.28f}) {
                float q = y + .02f + .21f * smoothstep(-3.6f, -1.75f, x);
                a.rod({x, s * q, 1.74f}, {x, s * q, 2.2f}, .012f, paint, 8);
                if (x > -3) a.rod({x, s * q, 1.76f}, {x, s * (q - .22f), 1.76f}, .012f, paint, 8);
            }
        a.box({-3.27f, 0, 1.728f}, {.62f, 2.72f, .012f}, dark, .003f);
        // Crew kit: duffels, rolled camouflage screen, water and ration boxes.
        for (int i = 0; i < 4; i++) {
            float yaw = kHalfPi + rng.range(-.14f, .14f), r = rng.range(.17f, .215f), shift = rng.range(-.03f, .03f);
            load.duffel({-3.27f + shift, -1.02f + .6f * i, 1.735f}, .62f, r, yaw, i % 2 ? fabric : canvas, webbing);
        }
        load.duffel({-3.2f, .28f, 2.09f}, 1.25f, .13f, kHalfPi + .05f, canvas, webbing);
        load.box({-3.24f, -.93f, 2.11f}, {.36f, .5f, .2f}, webbing, .02f);
        for (float x : {-2.02f, -2.42f}) load.local(at({x, 1.51f - .16f * (-1.9f - x), 1.755f}) * Mat4::rotation_z(.16f)).jerrycan({}, patch, dark);
        load.duffel({-2.3f, -1.47f, 1.76f}, .8f, .125f, -.16f, fabric, webbing);
        // Ratchet straps hold the load against the rack.
        for (Vec2 q : {Vec2{-.86f, 2.225f}, Vec2{.42f, 2.30f}, Vec2{1.02f, 2.08f}})
            load.hose({{-3.6f, q.x, 2.2f}, {-3.46f, q.x, q.y - .03f}, {-3.3f, q.x, q.y}, {-3.1f, q.x, q.y}, {-2.98f, q.x, q.y - .1f}, {-2.94f, q.x, 1.95f}}, .010f);
    }

    void build() {
        suspension();
        hull();
        Mat4 swing = Mat4::rotation_z(traverse);
        turretShell(group("Turret armour", turret).local(swing));
        gun(group("Main gun and mantlet", turret, .12f).local(swing));
        roofGear(group("Sights, hatches and roof weapons", turret, .1f).local(swing));
        turretSides(group("Smoke dischargers and side boxes", fittings).local(swing));
        auto rack = group("Bustle rack", fittings, .14f).local(swing), load = group("Crew stowage", stowage, .12f).local(swing);
        bustle(rack, load);
        workSurface({-4.7f, -2.25f}, {4.7f, 2.25f}, [&](float x, float y) {
            float side = std::abs(std::abs(y) - gauge), z = 0;
            float rut = 1 - smoothstep(.29f, .36f, side);
            // Pad prints survive behind the hull where the ground was just rolled.
            float phase = std::abs(std::fmod(x + 20, pitch) / pitch - .5f) * 2;
            z -= rut * (.014f + .012f * smoothstep(.2f, .5f, phase) * (side > .05f));
            z += .022f * bell((side - .40f) / .07f);
            return z;
        });
        asset.terrain_hint.preferred_camera_dist = 9;
        asset.terrain_hint.preferred_target_z = 1.45f;
        complete(65000);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "main_battle_tank";
    out.category = "vehicle.defense";
    Tank{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("main_battle_tank", "vehicle.defense",
                    "Modern 65 t main battle tank with wedge composite turret, 120 mm smoothbore gun and skirted seven-wheel running gear",
                    generate_asset)
