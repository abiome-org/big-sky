#include "sierra/geom_ops.hpp"
#include "bake_watch.hpp"
#include "sierra/ground_gen.hpp"

#include <embree4/rtcore.h>

#include <atomic>
#include <bit>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sierra::geom_ops {
namespace {
Vec3 orthogonal(Vec3 n, Vec3 t) {
    t = cross(n, cross(t, n));
    return length_sq(t) > 1e-16f ? normalize(t) : Basis::from_normal(n).tangent;
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
}

Mesh mesh_for(MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    return m;
}

void finish(Mesh& m) {
    if (m.normals.size() != m.positions.size()) compute_normals(m);
    compute_tangents(m);
    ensure_attrs(m);
}

// Each face has its own UV chart and hard boundary normals.
void face(Mesh& m, Vec3 outward, std::initializer_list<Vec3> points) {
    uint32_t base = m.positions.size();
    Vec3 n = normalize(outward);
    Vec3 origin = *points.begin();
    Vec3 u = normalize(points.begin()[1] - origin), v = cross(n, u);
    for (Vec3 p : points) {
        m.positions.push_back(p);
        m.normals.push_back(n);
        m.uvs.push_back({dot(u, p - origin), dot(v, p - origin)});
    }
    bool flip = dot(v, points.begin()[2] - origin) < 0;
    for (uint32_t i = 1; i + 1 < points.size(); ++i)
        m.indices.insert(m.indices.end(), {base, base + i + flip, base + i + !flip});
}

template <class Evaluate> void grid(Mesh& m, int nx, int ny, Evaluate eval, bool reverse = false) {
    uint32_t start = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, v = float(j) / ny;
            m.positions.push_back(eval(u, v));
            m.uvs.push_back({u, v});
            if (i < nx && j < ny) {
                uint32_t a = start + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (reverse)
                    quad(m, a, d, c, b);
                else
                    quad(m, a, b, c, d);
            }
        }
}

Vec3 axis(int i, float size = 1) {
    Vec3 a;
    a[i] = size;
    return a;
}
} // namespace

void compute_normals(Mesh& m) {
    m.normals.assign(m.positions.size(), {});
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        auto a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        Vec3 n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
        for (auto j : {a, b, c}) m.normals[j] += n;
    }
    for (auto& n : m.normals) n = normalize(n);
}

void compute_tangents(Mesh& m) {
    if (m.normals.size() != m.positions.size()) compute_normals(m);
    m.tangents.assign(m.positions.size(), {});
    if (m.uvs.size() == m.positions.size()) {
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
            auto a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
            Vec2 u = m.uvs[b] - m.uvs[a], v = m.uvs[c] - m.uvs[a];
            float det = u.x * v.y - u.y * v.x;
            if (std::abs(det) < 1e-15f) continue;
            Vec3 t = ((m.positions[b] - m.positions[a]) * v.y - (m.positions[c] - m.positions[a]) * u.y) / det;
            for (auto j : {a, b, c}) m.tangents[j] += t;
        }
    }
    for (size_t i = 0; i < m.tangents.size(); ++i) m.tangents[i] = orthogonal(m.normals[i], m.tangents[i]);
}

void ensure_attrs(Mesh& mesh) {
    mesh.attrs.resize(mesh.positions.size());
}

void append_mesh(Mesh& dst, const Mesh& src, const Mat4& xf, float jitter) {
    if (src.empty()) return;
    if (&dst == &src) return append_mesh(dst, Mesh(src), xf, jitter);
    uint32_t base = dst.positions.size();
    if (base && (dst.terrain_raster != src.terrain_raster ||
                 dst.vertex_albedo.empty() != src.vertex_albedo.empty() ||
                 ((src.terrain_raster || !src.vertex_albedo.empty()) && src.albedo_blend != dst.albedo_blend)))
        throw std::invalid_argument("Cannot combine meshes with different albedo bindings");
    if (!base) {
        dst.terrain_raster = src.terrain_raster;
        dst.albedo_blend = src.albedo_blend;
    }
    if (!src.vertex_albedo.empty())
        dst.vertex_albedo.insert(dst.vertex_albedo.end(), src.vertex_albedo.begin(), src.vertex_albedo.end());
    Mat4 inv = xf.inverse_affine();
    bool mirror =
        dot(xf.transform_vector(axis(0)), cross(xf.transform_vector(axis(1)), xf.transform_vector(axis(2)))) < 0;
    if (dst.normals.size() != base) compute_normals(dst);
    if (dst.tangents.size() != base) compute_tangents(dst);
    dst.uvs.resize(base);
    ensure_attrs(dst);
    Mesh generated;
    if (src.normals.size() != src.positions.size() || src.tangents.size() != src.positions.size()) {
        generated = src;
        compute_tangents(generated);
    }
    auto& frames = generated.empty() ? src : generated;
    for (size_t i = 0; i < src.positions.size(); ++i) {
        Vec3 n = frames.normals[i];
        n = normalize(Vec3{dot(n, inv.transform_vector(axis(0))), dot(n, inv.transform_vector(axis(1))),
                           dot(n, inv.transform_vector(axis(2)))});
        dst.positions.push_back(xf.transform_point(src.positions[i]));
        dst.normals.push_back(n);
        dst.tangents.push_back(orthogonal(n, xf.transform_vector(frames.tangents[i])));
        dst.uvs.push_back(i < src.uvs.size() ? src.uvs[i] : Vec2{});
        auto a = i < src.attrs.size() ? src.attrs[i] : SurfaceAttrs{};
        a.color_jitter = clampf(a.color_jitter + jitter, -1, 1);
        dst.attrs.push_back(a);
    }
    dst.face_materials.resize(dst.triangle_count(), dst.default_material);
    dst.face_parts.resize(dst.triangle_count(), dst.default_part);
    for (size_t i = 0; i < src.triangle_count(); ++i) {
        dst.indices.insert(dst.indices.end(), {base + src.indices[3 * i], base + src.indices[3 * i + 1 + mirror],
                                               base + src.indices[3 * i + 2 - mirror]});
        dst.face_materials.push_back(i < src.face_materials.size() ? src.face_materials[i] : src.default_material);
        dst.face_parts.push_back(i < src.face_parts.size() ? src.face_parts[i] : src.default_part);
    }
    dst.double_sided |= src.double_sided;
}

Mesh make_box(const Vec3& h, MaterialId mat, PartId part, int subdiv) {
    Mesh m = mesh_for(mat, part);
    int count = std::max(1, subdiv);
    for (int i = 0; i < 3; ++i)
        for (float sign : {-1.f, 1.f}) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            grid(m, count, count, [&](float u, float v) {
                return axis(i, sign * h[i]) + axis(j, (2 * u - 1) * h[j]) + axis(k, (2 * v - 1) * h[k] * sign);
            });
        }
    finish(m);
    return m;
}

Mesh make_beveled_box(const Vec3& h, float bevel, MaterialId mat, PartId part) {
    if (bevel <= 0) return make_box(h, mat, part);
    Mesh m = mesh_for(mat, part);
    Vec3 inner = h - Vec3(std::min(bevel, .95f * std::min({h.x, h.y, h.z})));
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        for (float s : {-1.f, 1.f}) {
            Vec3 p = axis(i, s * h[i]), u = axis(j, inner[j]), v = axis(k, inner[k]);
            face(m, axis(i, s), {p - u - v, p + u - v, p + u + v, p - u + v});
            for (float t : {-1.f, 1.f}) {
                Vec3 a = p + u * t, b = axis(i, s * inner[i]) + axis(j, t * h[j]);
                face(m, axis(i, s) + axis(j, t), {a - v, b - v, b + v, a + v});
            }
        }
    }
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f})
            for (float z : {-1.f, 1.f}) {
                Vec3 p = inner * Vec3{x, y, z};
                face(m, {x, y, z}, {{x * h.x, p.y, p.z}, {p.x, y * h.y, p.z}, {p.x, p.y, z * h.z}});
            }
    finish(m);
    return m;
}

namespace {
Vec3 radial(float u) {
    float a = u == 1 ? 0 : kTwoPi * u;
    return {std::cos(a), std::sin(a), 0};
}

void barrel(Mesh& m, float r0, float r1, float h, int nx, int ny, bool inside) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j) {
        float v = float(j) / ny, r = lerpf(r0, r1, v);
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx;
            Vec3 dir = radial(u);
            m.positions.push_back(dir * r + axis(2, v * h));
            m.normals.push_back(normalize(dir * h + axis(2, r0 - r1)) * (inside ? -1.f : 1.f));
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (inside)
                quad(m, a, d, c, b);
            else {
                if (r > 0) m.indices.insert(m.indices.end(), {a, b, c});
                if (j + 1 < ny || r1 > 0) m.indices.insert(m.indices.end(), {a, c, d});
            }
        }
    }
}

void cap(Mesh& m, float inner, float outer, float z, int count, bool top) {
    if (outer <= 0) return;
    Vec3 center = axis(2, z), n = axis(2, top ? 1 : -1);
    auto push = [&](Vec3 d) {
        m.positions.push_back(center + d);
        m.normals.push_back(n);
        m.uvs.push_back({.5f + .5f * d.x / outer, .5f + .5f * d.y / outer});
    };
    uint32_t base = m.positions.size();
    if (inner == 0) push({});
    for (int i = 0; i <= count; ++i) {
        Vec3 r = radial(float(i) / count);
        if (!top) r.y = -r.y;
        push(r * outer);
        if (inner > 0) push(r * inner);
        if (!i) continue;
        uint32_t last = m.positions.size() - 1;
        if (inner > 0)
            quad(m, last - 3, last - 1, last, last - 2);
        else
            m.indices.insert(m.indices.end(), {base, last - 1, last});
    }
}
} // namespace

Mesh make_cylinder(float r0, float r1, float h, int nx, int ny, MaterialId mat, PartId part, bool capped) {
    Mesh m = mesh_for(mat, part);
    nx = std::max(3, nx);
    barrel(m, r0, r1, h, nx, std::max(1, ny), false);
    if (capped) {
        cap(m, 0, r0, 0, nx, false);
        cap(m, 0, r1, h, nx, true);
    }
    finish(m);
    return m;
}

Mesh make_hollow_cylinder(float inner, float outer, float h, int nx, int ny, MaterialId mat, PartId part) {
    if (inner <= 0) return make_cylinder(outer, outer, h, nx, ny, mat, part);
    Mesh m = mesh_for(mat, part);
    nx = std::max(3, nx);
    ny = std::max(1, ny);
    barrel(m, outer, outer, h, nx, ny, false);
    barrel(m, inner, inner, h, nx, ny, true);
    cap(m, inner, outer, 0, nx, false);
    cap(m, inner, outer, h, nx, true);
    finish(m);
    return m;
}

Mesh make_corrugated_sheet(float width, float length, float amplitude, float wavelength, float thickness, int nx,
                           int ny, MaterialId mat, PartId part) {
    Mesh m = mesh_for(mat, part);
    nx = std::max(nx, 1);
    ny = std::max(ny, 1);
    auto point = [&](float u, float v, float layer) {
        float x = (u - .5f) * width;
        return Vec3{x, (v - .5f) * length,
                    amplitude * std::sin(kTwoPi * x / std::max(wavelength, 1e-6f)) + thickness * (layer - .5f)};
    };
    grid(m, nx, ny, [&](float u, float v) { return point(u, v, 1); });
    if (thickness > 0) {
        grid(m, nx, ny, [&](float u, float v) { return point(u, v, 0); }, true);
        for (int side : {0, 1}) {
            grid(m, nx, 1, [&](float u, float t) { return point(u, side, t); }, side == 1);
            grid(m, ny, 1, [&](float v, float t) { return point(side, v, t); }, side == 0);
        }
    } else
        m.double_sided = true;
    finish(m);
    return m;
}

Mesh make_displaced_rock(Seed seed, const Vec3& radii, const RockOptions& opts) {
    Mesh m = mesh_for(opts.material, opts.part);
    constexpr float g = 1.618033989f;
    m.positions = {{-1, g, 0},  {1, g, 0},  {-1, -g, 0}, {1, -g, 0}, {0, -1, g},  {0, 1, g},
                   {0, -1, -g}, {0, 1, -g}, {g, 0, -1},  {g, 0, 1},  {-g, 0, -1}, {-g, 0, 1}};
    for (auto& p : m.positions) p = normalize(p);
    m.indices = {0, 11, 5,  0, 5,  1, 0, 1, 7, 0, 7,  10, 0, 10, 11, 1, 5, 9, 5, 11,
                 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3,  9,  4, 3,  4,  2, 3, 2, 6, 3,
                 6, 8,  3,  8, 9,  4, 9, 5, 2, 4, 11, 6,  2, 10, 8,  6, 7, 9, 8, 1};
    for (int level = 0; level < opts.subdivisions; ++level) {
        std::unordered_map<uint64_t, uint32_t> midpoints;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
            auto [it, inserted] = midpoints.try_emplace(key, m.positions.size());
            if (inserted) m.positions.push_back(normalize(m.positions[a] + m.positions[b]));
            return it->second;
        };
        auto old = std::move(m.indices);
        m.indices.clear();
        m.indices.reserve(old.size() * 4);
        for (size_t i = 0; i < old.size(); i += 3) {
            auto a = old[i], b = old[i + 1], c = old[i + 2];
            auto d = midpoint(a, b), e = midpoint(b, c), f = midpoint(c, a);
            m.indices.insert(m.indices.end(), {a, d, f, d, b, e, f, e, c, d, e, f});
        }
    }
    std::vector<Vec4> planes;
    for (int i = 0; i < opts.fracture_planes; ++i) {
        Rng rng(seed.child("cleavage", i));
        Vec3 n = rng.unit_sphere();
        float d = 1 - saturate(opts.fracture_strength) * rng.range(.48f, .97f);
        planes.emplace_back(n, d);
    }
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 17;
    for (Vec3& p : m.positions) {
        Vec3 q = p * 2 + shift;
        Vec2 cell = worley_noise(q);
        float fracture = 1 - smoothstep(.01, .16, cell.y - cell.x);
        float r = 1 + opts.ridge_strength * (fbm(q, 3) - .39f * fracture);
        // Intersect each direction with the half-spaces of the joint sets.
        for (auto plane : planes) {
            float cosine = dot(plane.xyz(), p);
            if (cosine * r > plane.w) r = plane.w / cosine;
        }
        float texture = gradient_noise(q * 5);
        r += opts.micro_roughness * texture;
        p *= std::max(.05f, r);
        p.z = std::max(p.z, -1 + saturate(opts.flatten_bottom) + .2f * opts.micro_roughness * texture);
        p *= radii;
        m.uvs.push_back({p.x, p.y});
    }
    finish(m);
    return m;
}

namespace {
struct Rect {
    float left, right, bottom, top;
};

std::vector<Rect> subtract(std::vector<Rect> pieces, Rect cut) {
    std::vector<Rect> out;
    for (auto r : pieces) {
        float x0 = std::max(cut.left, r.left), x1 = std::min(cut.right, r.right);
        float z0 = std::max(cut.bottom, r.bottom), z1 = std::min(cut.top, r.top);
        if (x1 <= x0 || z1 <= z0) {
            out.push_back(r);
            continue;
        }
        if (x0 > r.left) out.push_back({r.left, x0, r.bottom, r.top});
        if (x1 < r.right) out.push_back({x1, r.right, r.bottom, r.top});
        if (z0 > r.bottom) out.push_back({x0, x1, r.bottom, z0});
        if (z1 < r.top) out.push_back({x0, x1, z1, r.top});
    }
    return out;
}
} // namespace

Mesh make_brick_wall(Seed seed, const BrickWallOptions& o) {
    Mesh wall = mesh_for(o.brick_material, o.brick_part);
    float dx = o.brick_length + o.mortar_joint, dz = o.brick_height + o.mortar_joint;
    if (dx <= 0 || dz <= 0 || o.thickness <= 0) return wall;
    Rect bounds{-.5f * o.length, .5f * o.length, 0, o.height};
    std::vector<Rect> openings, lintels, mortar{bounds};
    for (auto w : o.openings) {
        Rect hole{std::max(bounds.left, w.x_min), std::min(bounds.right, w.x_max), std::max(0.f, w.z_min),
                  std::min(o.height, w.z_max)};
        if (hole.left >= hole.right || hole.bottom >= hole.top) continue;
        openings.push_back(hole);
        mortar = subtract(std::move(mortar), hole);
        if (w.soldier_lintel && hole.top + dz <= o.height)
            lintels.push_back({hole.left, hole.right, hole.top, std::min(o.height, hole.top + dx)});
    }
    auto center = [](Rect r) { return Vec3{(r.left + r.right) * .5f, 0, (r.bottom + r.top) * .5f}; };
    for (Rect r : mortar) {
        Vec3 h{(r.right - r.left) * .5f, std::max(.001f, o.thickness * .5f - o.mortar_recess),
               (r.top - r.bottom) * .5f};
        append_mesh(wall, make_box(h, o.mortar_material, o.mortar_part), Mat4::translation(center(r)));
    }
    auto brick = [&](Rect r, Seed key) {
        Rng rng(key);
        float w = r.right - r.left, h = r.top - r.bottom;
        if (std::min(w, h) <= o.mortar_joint + .001f) return;
        float angle = rng.range(-o.tilt_jitter_rad, o.tilt_jitter_rad);
        float jitter = std::min(o.position_jitter, .24f * o.mortar_joint);
        Vec3 p =
            center(r) + Vec3{rng.range(-jitter, jitter), rng.range(-jitter, jitter), rng.range(-jitter, jitter)};
        // Leave enough joint clearance for the swept corners at jambs and sills.
        float clearance = o.mortar_joint - 2 * jitter;
        angle = clampf(angle, -clearance / std::max(w, h), clearance / std::max(w, h));
        Vec3 half{(w - o.mortar_joint) * .5f, o.thickness * .5f, (h - o.mortar_joint) * .5f};
        Mesh block = make_beveled_box(half, o.brick_bevel, o.brick_material, o.brick_part);
        append_mesh(wall, block, Mat4::translation(p) * Mat4::rotation_y(angle), rng.range(-1, 1));
    };
    auto courses = openings;
    courses.insert(courses.end(), lintels.begin(), lintels.end());
    for (int j = 0; j * dz < o.height; ++j) {
        float start = bounds.left - (j % 2) * dx * .5f;
        for (int i = 0; start + i * dx < bounds.right; ++i) {
            std::vector<Rect> pieces{{std::max(start + i * dx, bounds.left),
                                      std::min(start + (i + 1) * dx, bounds.right), j * dz,
                                      std::min((j + 1) * dz, o.height)}};
            for (Rect cut : courses) pieces = subtract(std::move(pieces), cut);
            for (size_t k = 0; k < pieces.size(); ++k) brick(pieces[k], seed.child("course", j).child(i).child(k));
        }
    }
    for (size_t i = 0; i < lintels.size(); ++i) {
        auto r = lintels[i];
        int count = std::max(1, int(std::round((r.right - r.left) / dz)));
        float step = (r.right - r.left) / count;
        for (int j = 0; j < count; ++j) {
            std::vector<Rect> pieces{{r.left + j * step, r.left + (j + 1) * step, r.bottom, r.top}};
            for (auto hole : openings) pieces = subtract(std::move(pieces), hole);
            for (size_t k = 0; k < pieces.size(); ++k)
                brick(pieces[k], seed.child("soldier", i).child(j).child(k));
        }
    }
    return wall;
}

Mesh catmull_clark(std::span<const Vec3> vertices, std::span<const Quad> faces,
                   int levels, MaterialId mat, PartId part) {
    if (levels < 0) throw std::invalid_argument("Negative subdivision count");
    Mesh mesh = mesh_for(mat, part);
    auto& points = mesh.positions;
    points.assign(vertices.begin(), vertices.end());
    std::vector<Quad> cage(faces.begin(), faces.end());
    for (const auto& face : cage)
        for (int i = 0; i < 4; ++i)
            if (face[i] >= points.size() || std::count(face.begin(), face.end(), face[i]) != 1)
                throw std::invalid_argument("Invalid subdivision face");
    for (int level = 0; level < levels && !cage.empty(); ++level) {
        if (points.size() + 5ull * cage.size() > UINT32_MAX)
            throw std::length_error("Subdivision exceeds mesh index range");
        struct Vertex {
            Vec3 midpoints, centers, boundary;
            int degree = 0, ends = 0;
        };
        struct Edge {
            uint32_t a, b, index;
            bool shared = false;
        };
        std::vector<Vertex> sums(points.size());
        std::vector<Vec3> next(points.size());
        std::unordered_map<uint64_t, Edge> edges;
        std::vector<Quad> refined;
        refined.reserve(4 * cage.size());
        for (const auto& face : cage) {
            Vec3 center;
            for (auto i : face) center += points[i] * .25f;
            uint32_t f = next.size();
            next.push_back(center);
            Quad ring;
            for (int i = 0; i < 4; ++i) {
                uint32_t a = face[i], b = face[(i + 1) % 4];
                uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
                auto [it, inserted] = edges.try_emplace(key, a, b, uint32_t(next.size()));
                Edge& e = it->second;
                if (inserted) {
                    next.push_back(points[a] + points[b] + center);
                } else {
                    if (e.shared || e.a == a) throw std::invalid_argument("Non-manifold subdivision edge");
                    next[e.index] = (next[e.index] + center) * .25f;
                    e.shared = true;
                }
                ring[i] = e.index;
                sums[a].centers += center;
                sums[a].midpoints += (points[a] + points[b]) * .5f;
                ++sums[a].degree;
            }
            for (int i = 0; i < 4; ++i)
                refined.push_back({face[i], ring[i], f, ring[(i + 3) % 4]});
        }
        for (const auto& [key, e] : edges) {
            if (e.shared) continue;
            next[e.index] = (points[e.a] + points[e.b]) * .5f;
            sums[e.a].boundary += points[e.b];
            sums[e.b].boundary += points[e.a];
            ++sums[e.a].ends;
            ++sums[e.b].ends;
        }
        for (size_t i = 0; i < points.size(); ++i) {
            const auto& s = sums[i];
            if (s.ends == 2) next[i] = points[i] * .75f + s.boundary * .125f;
            else if (s.ends) throw std::invalid_argument("Non-manifold subdivision boundary");
            else if (!s.degree) next[i] = points[i];
            else {
                float n = s.degree;
                next[i] = ((s.centers + 2 * s.midpoints) / n + (n - 3) * points[i]) / n;
            }
        }
        points.swap(next);
        cage.swap(refined);
    }
    mesh.indices.reserve(cage.size() * 6);
    for (auto f : cage) quad(mesh, f[0], f[1], f[2], f[3]);
    finish(mesh);
    return mesh;
}

Mesh sweep_profile(std::span<const Vec2> profile, std::span<const SweepKnot> path, const SweepOptions& o) {
    if (path.size() < 2 || profile.size() < (o.closed_profile ? 3u : 2u) ||
        o.steps_per_span < 1 || (o.cap_ends && !o.closed_profile))
        throw std::invalid_argument("Invalid sweep section or path");
    const size_t count = profile.size() + o.closed_profile;
    const size_t rings = 1 + (path.size() - 1) * size_t(o.steps_per_span);
    if (rings + 2 > UINT32_MAX / count) throw std::length_error("Sweep exceeds mesh index range");
    std::vector<float> arc(count);
    for (size_t j = 1; j < count; ++j) {
        float d = length(profile[j % profile.size()] - profile[j - 1]);
        if (!(d > 0)) throw std::invalid_argument("Duplicate sweep profile point");
        arc[j] = arc[j - 1] + d;
    }
    std::vector<Vec3> slopes(path.size());
    Vec3 last;
    for (size_t i = 0; i < path.size(); ++i) {
        if (!(path[i].scale.x > 0 && path[i].scale.y > 0))
            throw std::invalid_argument("Sweep scales must be positive");
        if (!i) continue;
        Vec3 delta = path[i].position - path[i - 1].position;
        if (!(length_sq(delta) > 1e-12f)) throw std::invalid_argument("Duplicate sweep knot");
        Vec3 v = normalize(delta);
        if (i > 1 && dot(last, v) < -.9999f) throw std::invalid_argument("Sweep path reverses");
        slopes[i - 1] = i == 1 ? v : normalize(last + v);
        last = v;
    }
    slopes.back() = last;
    Mesh m = mesh_for(o.material, o.part);
    Vec3 prev, axis, y;
    float length_along = 0;
    for (size_t i = 1; i < path.size(); ++i) {
        auto a = path[i - 1], b = path[i];
        auto delta = b.position - a.position;
        float span = length(delta);
        for (int k = i == 1 ? 0 : 1; k <= o.steps_per_span; ++k) {
            float t = float(k) / o.steps_per_span, u = 1 - t;
            auto center = a.position + delta * (t * t * (3 - 2 * t)) +
                          (slopes[i - 1] * u - slopes[i] * t) * (t * u * span);
            Vec3 dir = normalize(delta * (6 * t * u) + span *
                       (slopes[i - 1] * (u * (1 - 3 * t)) + slopes[i] * (t * (3 * t - 2))));
            if (m.positions.empty()) y = orthogonal(dir, o.up);
            else {
                length_along += length(center - prev);
                // Rotate the last frame along the shortest great-circle arc.
                Vec3 bisector = axis + dir;
                y = orthogonal(dir, y - 2 * dot(y, bisector) * bisector / std::max(1e-8f, length_sq(bisector)));
            }
            axis = dir;
            prev = center;
            Vec3 x = cross(y, dir);
            for (size_t j = 0; j < count; ++j) {
                Vec2 p = profile[j % profile.size()] * (a.scale * u + b.scale * t);
                uint32_t v = m.positions.size();
                m.positions.push_back(center + x * p.x + y * p.y);
                m.uvs.emplace_back(arc[j], length_along);
                if (v >= count && j) quad(m, v - count - 1, v - count, v, v - 1);
            }
        }
    }
    if (o.cap_ends) {
        for (bool end : {false, true}) {
            uint32_t base = m.positions.size();
            for (size_t i = 0; i < profile.size(); ++i) {
                m.positions.push_back(m.positions[(end ? (rings - 1) * count : 0) + i]);
                m.uvs.push_back(profile[i]);
                if (i >= 2) m.indices.insert(m.indices.end(), {base, base + uint32_t(i) - end,
                                                               base + uint32_t(i) - !end});
            }
        }
    }
    compute_normals(m);
    if (o.closed_profile)
        for (size_t i = 0; i < rings; ++i) {
            auto& a = m.normals[i * count];
            auto& b = m.normals[(i + 1) * count - 1];
            a = b = normalize(a + b);
        }
    finish(m);
    return m;
}

std::vector<Vec2> poisson_disk(Seed seed, Vec2 lo, Vec2 hi, float separation) {
    if (!(separation > 0 && hi.x > lo.x && hi.y > lo.y && std::isfinite(separation)))
        throw std::invalid_argument("Invalid Poisson disk bounds or separation");
    float inv = std::sqrt(2.f) / separation;
    Vec2 size = (hi - lo) * inv;
    if (!(size.x > 0 && size.y > 0 && std::ceil(double(size.x)) * std::ceil(double(size.y)) <= INT32_MAX))
        throw std::length_error("Poisson grid too large");
    int cols = int(std::ceil(size.x)), rows = int(std::ceil(size.y));
    std::vector<int> grid(size_t(cols) * rows, -1), active;
    std::vector<Vec2> result;
    Rng rng(seed);
    auto add = [&](Vec2 p) {
        if (p.x < lo.x || p.y < lo.y || p.x >= hi.x || p.y >= hi.y) return false;
        auto cell = (p - lo) * inv;
        int x = std::min(cols - 1, int(cell.x)), y = std::min(rows - 1, int(cell.y));
        if (grid[y * cols + x] >= 0) return false;
        for (int j = std::max(0, y - 2); j <= std::min(rows - 1, y + 2); ++j)
            for (int i = std::max(0, x - 2); i <= std::min(cols - 1, x + 2); ++i) {
                int k = grid[j * cols + i];
                if (k >= 0 && length(result[k] - p) < separation) return false;
            }
        grid[y * cols + x] = result.size();
        active.push_back(result.size());
        result.push_back(p);
        return true;
    };
    if (!add({rng.range(lo.x, hi.x), rng.range(lo.y, hi.y)})) add(lo);
    while (!active.empty()) {
        int i = rng.range_int(0, int(active.size()) - 1);
        Vec2 center = result[active[i]];
        bool accepted = false;
        for (int k = 0; k < 30 && !accepted; ++k) {
            float angle = kTwoPi * rng.uniform();
            Vec2 offset{std::cos(angle), std::sin(angle)};
            accepted = add(center + offset * (separation * std::sqrt(1 + 3 * rng.uniform())));
        }
        if (!accepted) {
            active[i] = active.back();
            active.pop_back();
        }
    }
    return result;
}

Mesh mesh_tube_graph(const TubeGraph& graph, const TubeMeshOptions& opts, Seed seed) {
    Mesh m;
    const auto& nodes = graph.nodes;
    std::vector<int> continuation(nodes.size(), -1);
    float largest = 1e-6f;
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto& node = nodes[i];
        largest = std::max(largest, node.radius);
        if (node.parent < 0) continue;
        if (size_t(node.parent) >= nodes.size()) throw std::invalid_argument("Invalid tube parent");
        int& next = continuation[node.parent];
        if (next < 0 || node.order < nodes[next].order ||
            (node.order == nodes[next].order && node.radius > nodes[next].radius))
            next = i;
    }
    struct Ring {
        uint32_t start;
        int sides;
    };
    std::vector<Ring> seams;
    auto label = [&](const TubeGraph::Node& node) {
        m.face_materials.resize(m.triangle_count(), node.material);
        m.face_parts.resize(m.triangle_count(), node.part);
    };
    auto cap_ring = [&](Ring ring, Vec3 center, bool end) {
        uint32_t base = m.positions.size();
        m.positions.push_back(center);
        m.uvs.push_back({.5, .5});
        for (int i = 0; i <= ring.sides; ++i) {
            Vec3 p = m.positions[ring.start + i];
            m.positions.push_back(p);
            Vec3 d = radial(float(i) / ring.sides);
            m.uvs.push_back({.5f + .5f * d.x, .5f + .5f * d.y});
            if (i) m.indices.insert(m.indices.end(), {base, base + i + !end, base + i + end});
        }
    };
    // Merge the two sorted sets of angular breakpoints, even when adjacent
    // rings have different vertex counts. UV seam duplicates meet exactly.
    auto stitch = [&](Ring a, Ring b) {
        int i = 0, j = 0;
        while (i < a.sides || j < b.sides) {
            if ((i + 1) * b.sides <= (j + 1) * a.sides) {
                m.indices.insert(m.indices.end(), {a.start + i, a.start + i + 1, b.start + j});
                ++i;
            } else {
                m.indices.insert(m.indices.end(), {a.start + i, b.start + j + 1, b.start + j});
                ++j;
            }
        }
    };
    int steps = std::max(1, opts.subdivisions_per_segment);
    int min_sides = std::max(3, opts.radial_segments_min);
    int max_sides = std::max(min_sides, opts.radial_segments_base);
    for (int first = 0; first < int(nodes.size()); ++first) {
        int root = nodes[first].parent;
        if (root < 0) continue;
        bool lateral = continuation[root] != first;
        if (!lateral && nodes[root].parent >= 0) continue;
        Vec3 offset = Rng(seed.child("flutes", first)).unit_sphere() * 19;
        Vec3 tangent, previous;
        Ring last{};
        float distance = 0;
        int prev = -1;
        size_t visited = 0;
        for (int id = first; id >= 0; id = continuation[id]) {
            if (++visited > nodes.size()) throw std::invalid_argument("Cyclic tube graph");
            const auto& b = nodes[id];
            const auto& a = nodes[b.parent];
            int next = continuation[id];
            Vec3 delta = b.pos - a.pos;
            float span = length(delta);
            if (span < 1e-7f) continue;
            Vec3 dir = delta / span;
            Vec3 da = prev < 0 ? dir : normalize(normalize(a.pos - nodes[prev].pos) + dir);
            Vec3 db = next < 0 ? dir : normalize(normalize(nodes[next].pos - b.pos) + dir);
            float r0 = lateral && id == first ? std::min(a.radius, b.radius * 1.14f) : a.radius;
            bool collar = lateral && id == first && opts.branch_collar > 0 && b.order == 1;
            int samples = collar ? std::max(steps, 4) : steps;
            for (int j = last.sides ? 1 : 0; j <= samples; ++j) {
                float t = float(j) / samples, u = 1 - t;
                Vec3 center = lerp(a.pos, b.pos, t * t * (3 - 2 * t)) + (da * u - db * t) * (span * t * u);
                Vec3 normal =
                    normalize(delta * (6 * t * u) + (da * (u * (1 - 3 * t)) + db * (t * (3 * t - 2))) * span);
                if (last.sides) distance += length(center - previous);
                tangent = last.sides ? orthogonal(normal, tangent) : Basis::from_normal(normal).tangent;
                Vec3 binormal = cross(normal, tangent);
                float radius = std::max(.00001f, lerpf(r0, b.radius, t));
                if (collar) {
                    // The swollen collar continues past the parent surface,
                    // then tapers into the daughter branch.
                    float opening = a.radius / std::max(span, a.radius);
                    radius *= 1 + opts.branch_collar * (1 - smoothstep(.55f * opening, 1.65f * opening, t));
                }
                int sides =
                    std::clamp(int(std::round(max_sides * std::sqrt(radius / largest))), min_sides, max_sides);
                Ring ring{uint32_t(m.positions.size()), sides};
                float flare = lerpf(a.flare, b.flare, t);
                if (b.order != 0 || lateral)
                    flare = 0;
                else
                    flare *= 1 - smoothstep(0, std::max(.001f, opts.root_flare_height), center.z);
                for (int i = 0; i <= sides; ++i) {
                    float f = float(i) / sides;
                    Vec3 v = radial(f);
                    float angle = i == sides ? 0 : kTwoPi * f;
                    float scale = 1;
                    if (flare > 0) {
                        float phase = angle * opts.root_flare_lobes + offset.x + .61f * std::sin(3 * angle + offset.y);
                        float lobe = .5f + .5f * std::cos(phase + .34f * center.z);
                        scale += flare * (.14f + lobe * lobe * (.86f + .22f * std::cos(2 * angle + offset.z)));
                    }
                    if (opts.bark_ridge_depth > 0) {
                        Vec3 q = offset + v * (opts.bark_ridge_freq / kTwoPi) +
                                 axis(2, distance / std::max(.001f, opts.bark_vertical_scale));
                        float ridge =
                            std::sin(angle * std::round(opts.bark_ridge_freq) + 2 * gradient_noise(q) + offset.y);
                        scale += opts.bark_ridge_depth *
                                 (.31f * ridge - .78f * smoothstep(.38, 1, -ridge) + .35f * gradient_noise(q * 2));
                    }
                    Vec3 radial_dir = tangent * v.x + binormal * v.y;
                    m.positions.push_back(center + radial_dir * (radius * std::max(.1f, scale)));
                    m.uvs.push_back({f, distance});
                }
                seams.push_back(ring);
                if (last.sides)
                    stitch(last, ring);
                else if (opts.cap_tips && !lateral)
                    cap_ring(ring, center, false);
                previous = center;
                last = ring;
            }
            if (next < 0 && opts.cap_tips) cap_ring(last, b.pos, true);
            label(b);
            prev = b.parent;
        }
    }
    compute_normals(m);
    for (auto [start, sides] : seams) {
        auto& a = m.normals[start];
        auto& b = m.normals[start + sides];
        a = b = normalize(a + b);
    }
    finish(m);
    for (auto [start, sides] : seams) {
        auto& a = m.tangents[start];
        auto& b = m.tangents[start + sides];
        a = b = normalize(a + b);
    }
    return m;
}

AABB compute_mesh_bounds(const Mesh& m) {
    AABB bounds;
    for (Vec3 v : m.positions) bounds.expand(v);
    return bounds;
}

namespace {
struct Totals {
    AABB bounds;
    size_t triangles = 0, curves = 0, instances = 0;
};

Totals summarize(const AssetGeometry& asset, bool with_bounds) {
    // Cache each subtree in its own frame. Counting a forest must not walk
    // every twig under every tree.
    std::vector<Totals> cache(asset.prototypes.size());
    std::vector<int> state(cache.size());
    auto gather = [&](auto&& self, const auto& meshes, const auto& curves, const auto& groups) -> Totals {
        Totals result;
        for (auto& m : meshes) {
            result.triangles += m.triangle_count();
            if (with_bounds) result.bounds.expand(compute_mesh_bounds(m));
        }
        for (auto& c : curves) {
            result.curves += c.segment_count();
            if (with_bounds)
                for (auto p : c.vertices) {
                    result.bounds.expand(p.xyz() - Vec3(p.w));
                    result.bounds.expand(p.xyz() + Vec3(p.w));
                }
        }
        for (auto& g : groups) {
            auto id = g.prototype_index;
            if (id >= cache.size()) throw std::out_of_range("Invalid prototype index");
            if (state[id] == 1) throw std::invalid_argument("Cyclic prototype references");
            if (!state[id]) {
                state[id] = 1;
                const auto& p = asset.prototypes[id];
                cache[id] = self(self, p.meshes, p.curves, p.sub_instances);
                state[id] = 2;
            }
            auto& proto = cache[id];
            result.triangles += proto.triangles * g.count();
            result.curves += proto.curves * g.count();
            result.instances += (1 + proto.instances) * g.count();
            if (with_bounds)
                for (auto& xf : g.transforms) result.bounds.expand(proto.bounds.transformed(xf));
        }
        return result;
    };
    return gather(gather, asset.meshes, asset.curves, asset.instances);
}
} // namespace

AABB compute_asset_bounds(const AssetGeometry& asset) {
    return summarize(asset, true).bounds;
}

AssetStats compute_asset_stats(const AssetGeometry& a) {
    AssetStats stats;
    auto totals = summarize(a, false);
    stats.virtual_triangles = totals.triangles;
    stats.virtual_curve_segments = totals.curves;
    stats.total_instances = totals.instances;
    // Resident C++ storage, including reserved buffer space but excluding
    // allocator metadata and any renderer-side acceleration structures.
    stats.memory_bytes = sizeof(a);
    auto count = [&](const auto&... v) { stats.memory_bytes += ((v.capacity() * sizeof(v.front())) + ...); };
    auto name = [&](const std::string& s) {
        auto ptr = reinterpret_cast<uintptr_t>(s.data()), base = reinterpret_cast<uintptr_t>(&s);
        if (ptr < base || ptr >= base + sizeof(s)) stats.memory_bytes += s.capacity() + 1;
    };
    std::unordered_set<const TerrainRaster*> rasters;
    auto geometry = [&](const auto& meshes, const auto& curves, const auto& groups) {
        count(meshes, curves, groups);
        for (auto& m : meshes) {
            name(m.name);
            count(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts,
                  m.vertex_albedo);
            if (auto r = m.terrain_raster.get(); r && rasters.insert(r).second) {
                stats.memory_bytes += sizeof(*r);
                count(r->albedo_rgbnir, r->landcover, r->moisture);
            }
            stats.unique_vertices += m.positions.size();
            stats.unique_triangles += m.triangle_count();
        }
        for (auto& c : curves) {
            name(c.name);
            count(c.vertices, c.indices, c.vertex_tints, c.vertex_v);
            stats.unique_vertices += c.vertices.size();
            stats.unique_curve_segments += c.segment_count();
        }
        for (auto& g : groups) count(g.transforms, g.states);
    };
    geometry(a.meshes, a.curves, a.instances);
    name(a.asset_name);
    name(a.category);
    count(a.parts, a.prototypes, a.skeletons, a.cutouts);
    for (auto& p : a.parts) {
        name(p.name);
        name(p.semantic_class);
    }
    for (auto& p : a.prototypes) {
        name(p.name);
        geometry(p.meshes, p.curves, p.sub_instances);
    }
    for (auto& s : a.skeletons) {
        name(s.name);
        count(s.nodes);
        stats.skeleton_nodes += s.nodes.size();
    }
    for (size_t i = 0; i < a.custom_materials.size(); ++i) {
        stats.memory_bytes += sizeof(PhysicalMaterial);
        name(a.custom_materials.get(i).name);
    }
    return stats;
}

namespace {
void curvature(Mesh& m) {
    struct Ring {
        Vec3 deviation, normal;
        float distance = 0;
    };
    // Join UV seams and hard face boundaries for the geometric measurement only.
    struct Position {
        Vec3 p;
        bool operator==(Position b) const { return p.x == b.p.x && p.y == b.p.y && p.z == b.p.z; }
    };
    struct Hash {
        size_t operator()(Position a) const {
            std::hash<float> hash;
            return hash(a.p.x) ^ (hash(a.p.y) << 1) ^ (hash(a.p.z) << 2);
        }
    };
    std::unordered_map<Position, uint32_t, Hash> map;
    std::vector<uint32_t> index;
    std::vector<Ring> rings;
    map.reserve(m.positions.size());
    for (auto p : m.positions) {
        auto [it, added] = map.try_emplace(Position{p}, rings.size());
        if (added) rings.emplace_back();
        index.push_back(it->second);
    }
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        for (int k = 0; k < 3; ++k) {
            auto a = m.indices[i + k], b = m.indices[i + (k + 1) % 3], c = m.indices[i + (k + 2) % 3];
            auto& ring = rings[index[a]];
            Vec3 u = m.positions[a] - m.positions[b], v = m.positions[a] - m.positions[c];
            ring.deviation += u + v;
            ring.distance += length(u) + length(v);
            ring.normal += normalize(cross(u, v));
        }
    }
    for (size_t i = 0; i < index.size(); ++i) {
        auto& ring = rings[index[i]];
        float h = dot(normalize(ring.normal), ring.deviation) / std::max(1e-9f, ring.distance);
        m.attrs[i].curvature = clampf(2 * h, -1, 1);
    }
}

struct BakeScene {
    RTCScene handle;
    explicit BakeScene(RTCDevice device) : handle(rtcNewScene(device)) {}
    ~BakeScene() { rtcReleaseScene(handle); }
    BakeScene(const BakeScene&) = delete;
    BakeScene& operator=(const BakeScene&) = delete;

    void attach(RTCGeometry geometry) {
        rtcCommitGeometry(geometry);
        rtcAttachGeometry(handle, geometry);
        rtcReleaseGeometry(geometry);
    }

    void add(RTCDevice device, const std::vector<Mesh>& meshes, const std::vector<CurveSet>& curves) {
        for (auto& m : meshes) {
            if (m.empty()) continue;
            auto g = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
            // Embree may read a fourth float at the last float3.
            auto p = static_cast<Vec3*>(rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                                                                sizeof(Vec3), m.positions.size()));
            std::copy(m.positions.begin(), m.positions.end(), p);
            rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, m.indices.data(), 0,
                                       3 * sizeof(uint32_t), m.triangle_count());
            attach(g);
        }
        for (auto& c : curves) {
            if (c.empty()) continue;
            auto type = c.type == CurveSet::CurveType::FlatLinear ? RTC_GEOMETRY_TYPE_FLAT_LINEAR_CURVE
                                                                  : RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE;
            auto g = rtcNewGeometry(device, type);
            rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4, c.vertices.data(), 0,
                                       sizeof(Vec4), c.vertices.size());
            rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT, c.indices.data(), 0,
                                       sizeof(uint32_t), c.indices.size());
            attach(g);
        }
    }
};

// Up to sixteen occlusion rays, traced together.
class RayPacket {
    alignas(64) RTCRay16 rays{};
    alignas(64) int valid[16]{};
    int count = 0;

public:
    void add(Vec3 origin, Vec3 dir, float range) {
        int i = count++;
        valid[i] = -1;
        rays.org_x[i] = origin.x;
        rays.org_y[i] = origin.y;
        rays.org_z[i] = origin.z;
        rays.dir_x[i] = dir.x;
        rays.dir_y[i] = dir.y;
        rays.dir_z[i] = dir.z;
        rays.tnear[i] = 1e-5f;
        rays.tfar[i] = range;
        rays.mask[i] = ~0u;
    }
    // One bit for each ray that nothing blocks, in the order they were added. Empties the packet.
    uint32_t trace(RTCScene scene) {
        uint32_t open = 0;
        if (count) rtcOccluded16(valid, scene, &rays);
        for (int i = 0; i < count; ++i) {
            open |= uint32_t(!(rays.tfar[i] < 0)) << i;
            valid[i] = 0;
        }
        count = 0;
        return open;
    }
};

void bake_rays(std::vector<Mesh>& meshes, RTCScene scene, const AttrBakeOptions& opts) {
    struct Batch {
        Mesh* mesh;
        size_t start, end;
    };
    std::vector<Batch> batches;
    for (auto& m : meshes) {
        for (size_t i = 0; i < m.positions.size(); i += 256)
            batches.push_back({&m, i, std::min(i + 256, m.positions.size())});
    }
    if (batches.empty()) return;
    int samples = std::max(1, opts.ao_samples);
    std::atomic<size_t> cursor{0};
    auto worker = [&] {
        RayPacket rays;
        while (true) {
            size_t index = cursor.fetch_add(1, std::memory_order_relaxed);
            if (index >= batches.size()) return;
            auto [mesh, start, end] = batches[index];
            for (size_t i = start; i < end; ++i) {
                auto& a = mesh->attrs[i];
                Vec3 n = mesh->normals[i], origin = mesh->positions[i] + n * .00018f;
                Basis basis = Basis::from_normal(n);
                float rotation = hash_float(i) * kTwoPi;
                std::array<Vec3, 16> dirs;
                int open = 0, sky = 0;
                for (int first = 0; first < samples; first += 16) {
                    int batch = std::min(16, samples - first);
                    for (int j = 0; j < batch; ++j) {
                        int k = first + j;
                        float angle = rotation + k * 2.39996323f, r2 = (k + .5f) / samples;
                        dirs[j] = {std::sqrt(r2) * std::cos(angle), std::sqrt(r2) * std::sin(angle), std::sqrt(1 - r2)};
                    }
                    if (opts.compute_ao) {
                        for (int j = 0; j < batch; ++j) rays.add(origin, basis.to_world(dirs[j]), opts.ao_radius);
                        open += std::popcount(rays.trace(scene));
                    }
                    if (opts.compute_sky_exposure) {
                        for (int j = 0; j < batch; ++j)
                            if (dot(n, dirs[j]) > 0) rays.add(origin, dirs[j], 1e6f);
                        sky += std::popcount(rays.trace(scene));
                    }
                }
                if (opts.compute_ao) a.ao = float(open) / samples;
                if (opts.compute_sky_exposure) {
                    a.sky_exposure = float(sky) / samples;
                    // A vertical rain path feeds streaks down exposed walls.
                    // Ledges interrupt the run and trap wet debris.
                    rays.add(origin, {0, 0, 1}, 1e6f);
                    rays.add(origin, {0, 0, -1}, .35f);
                    uint32_t clear = rays.trace(scene);
                    float rain = clear & 1 ? 1 : 0;
                    float ledge = clear & 2 ? 0 : 1;
                    float wall = 1 - std::abs(n.z);
                    a.drip_factor = saturate(wall * (.45f * rain + .45f * a.sky_exposure + .1f * ledge) +
                                             .22f * (1 - a.ao) * ledge);
                }
            }
        }
    };
    size_t count = std::min<size_t>(batches.size(), std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::jthread> pool;
    for (size_t i = 1; i < count; ++i) pool.emplace_back(worker);
    worker();
}
} // namespace

void bake_surface_attrs(AssetGeometry& asset, const AttrBakeOptions& opts) {
    auto prepare = [&](auto& meshes) {
        for (auto& m : meshes) {
            ensure_attrs(m);
            if (m.normals.size() != m.positions.size()) compute_normals(m);
            if (opts.compute_curvature) curvature(m);
            if (opts.compute_height)
                for (size_t i = 0; i < m.positions.size(); ++i)
                    m.attrs[i].height_above_ground = m.positions[i].z - opts.ground_z;
        }
    };
    prepare(asset.meshes);
    for (auto& proto : asset.prototypes) prepare(proto.meshes);
    if (!opts.compute_ao && !opts.compute_sky_exposure) return;
    auto device = rtcNewDevice(nullptr);
    if (!device) throw std::runtime_error("Cannot create Embree device for surface bake");
    struct Release {
        RTCDevice device;
        ~Release() { rtcReleaseDevice(device); }
    } release{device};
    std::vector<std::unique_ptr<BakeScene>> prototypes;
    for (auto& p : asset.prototypes) {
        auto& scene = prototypes.emplace_back(std::make_unique<BakeScene>(device));
        scene->add(device, p.meshes, p.curves);
        rtcCommitScene(scene->handle);
        if (p.sub_instances.empty()) bake_rays(p.meshes, scene->handle, opts);
    }

    // The distributed Embree build supports one instance level. Compose
    // nested transforms, retaining one copy of each prototype's geometry.
    auto place = [&](auto&& self, BakeScene& scene, const auto& groups, const Mat4& parent, size_t depth) -> void {
        if (depth > prototypes.size()) throw std::invalid_argument("Cyclic prototype references");
        for (auto& g : groups) {
            auto& proto = asset.prototypes.at(g.prototype_index);
            for (auto& xf : g.transforms) {
                Mat4 world = parent * xf;
                if (!proto.meshes.empty() || !proto.curves.empty()) {
                    auto inst = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE);
                    rtcSetGeometryInstancedScene(inst, prototypes[g.prototype_index]->handle);
                    rtcSetGeometryTransform(inst, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, world.m);
                    scene.attach(inst);
                }
                self(self, scene, proto.sub_instances, world, depth + 1);
            }
        }
    };
    // Attributes are stored once per prototype. Include its own children as
    // occluders in prototype space, independent of placements higher up.
    auto bake = [&](auto& meshes, const auto& curves, const auto& groups) {
        if (meshes.empty()) return;
        BakeScene scene(device);
        scene.add(device, meshes, curves);
        place(place, scene, groups, Mat4{}, 0);
        rtcCommitScene(scene.handle);
        bake_rays(meshes, scene.handle, opts);
    };
    for (auto& p : asset.prototypes)
        if (!p.sub_instances.empty()) bake(p.meshes, p.curves, p.sub_instances);
    bake(asset.meshes, asset.curves, asset.instances);
    if (rtcGetDeviceError(device) != RTC_ERROR_NONE) throw std::runtime_error("Embree surface bake failed");
}

namespace {
thread_local bool only_geometry = false;
thread_local BakeWatch* watch = nullptr;

// Made-up values over the whole range, both ends included. A generator that reads them after all then most likely changes
// its geometry, and LoadedAssetPlugin::generate notices.
void make_up_attrs(std::vector<Mesh>& meshes, const AttrBakeOptions& opts) {
    uint32_t n = 0;
    auto value = [&] { return saturate(1.2f * hash_float(n++) - .1f); };
    for (auto& m : meshes)
        for (auto& a : m.attrs) {
            if (opts.compute_curvature) a.curvature = 2 * value() - 1;
            if (opts.compute_ao) a.ao = value();
            if (opts.compute_sky_exposure) {
                a.sky_exposure = value();
                a.drip_factor = value();
            }
        }
}
} // namespace

GeometryOnlyScope::GeometryOnlyScope(bool active) : outer_(std::exchange(only_geometry, active)) {}
GeometryOnlyScope::~GeometryOnlyScope() { only_geometry = outer_; }

BakeWatch::BakeWatch() : outer(std::exchange(watch, this)) {}
BakeWatch::~BakeWatch() { watch = outer; }

uint64_t geometry_hash(const AssetGeometry& asset) {
    uint64_t hash = 0;
    auto add = [&](const auto&... arrays) {
        auto one = [&](const auto& v) {
            std::string_view bytes(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
            hash = splitmix64(hash ^ std::hash<std::string_view>{}(bytes));
        };
        (one(arrays), ...);
    };
    auto values = [&](auto... x) { add(std::array{float(x)...}); };
    auto surfaces = [&](const auto& meshes, const auto& curves, const auto& groups) {
        for (auto& m : meshes) {
            if (m.empty()) continue;
            add(m.positions, m.normals, m.tangents, m.uvs, m.indices, m.face_materials, m.face_parts, m.vertex_albedo);
            values(m.default_material, m.default_part, m.double_sided, m.albedo_blend);
        }
        for (auto& c : curves) {
            if (c.empty()) continue;
            add(c.vertices, c.indices, c.vertex_tints, c.vertex_v);
            values(int(c.type), c.material, c.part);
        }
        for (auto& g : groups) {
            if (!g.count()) continue;
            values(g.prototype_index);
            add(g.transforms);
            for (auto& s : g.states)
                values(s.instance_id, s.part_override, s.material_override, s.tint_scale.x, s.tint_scale.y, s.tint_scale.z,
                       s.nir_scale, s.weathering, s.moisture, s.scorch, s.snow, s.char_temp_k);
        }
    };
    surfaces(asset.meshes, asset.curves, asset.instances);
    for (size_t i = 0; i < asset.prototypes.size(); ++i) {
        auto& p = asset.prototypes[i];
        values(i);
        surfaces(p.meshes, p.curves, p.sub_instances);
    }
    return hash;
}

void populate_surface_attrs(AssetGeometry& asset, const AttrBakeOptions& opts) {
    AttrBakeOptions wanted = opts;
    if (only_geometry) wanted.compute_curvature = wanted.compute_ao = wanted.compute_sky_exposure = false;
    bake_surface_attrs(asset, wanted);
    if (!watch) return;
    if (!watch->geometry) watch->geometry = geometry_hash(asset);
    if (!only_geometry) return;
    make_up_attrs(asset.meshes, opts);
    for (auto& p : asset.prototypes) make_up_attrs(p.meshes, opts);
}

namespace {
using Kind = CutoutVolume::Kind;

float footprint_distance(Vec3 p, const CutoutVolume& c) {
    Vec3 q = p - c.center;
    Vec2 delta{std::abs(dot(q, c.axis_x)) - c.half_extents.x,
               std::abs(dot(q, c.axis_y)) -
                   (c.kind == Kind::TunnelHole && c.radius > 0 ? c.radius : c.half_extents.y)};
    return length(Vec2{std::max(0.f, delta.x), std::max(0.f, delta.y)}) +
           std::min(0.f, std::max(delta.x, delta.y));
}

float field_weight(Vec3 p, const CutoutVolume& c) {
    float d = footprint_distance(p, c);
    return c.blend_width > 0 ? 1 - smoothstep(0, c.blend_width, d) : float(d <= 0);
}

struct TerrainField {
    const TerrainHint& hint;
    const std::vector<CutoutVolume>& cuts;
    Vec3 offset;
    float anchor, slope;

    TerrainField(const TerrainHint& h, const std::vector<CutoutVolume>& cuts, Seed seed)
        : hint(h), cuts(cuts), offset(Rng(seed.child("relief")).unit_sphere() * 31), anchor(relief({})),
          slope(std::tan(deg_to_rad(h.slope_deg))) {}

    float relief(Vec3 p) const {
        return hint.relief_amplitude * (fbm(offset + p * .142f, 5) + .19f * fbm(offset + p * 1.36f, 4) +
                                        .042f * gradient_noise(offset + p * 12));
    }

    float height(float x, float y) const {
        Vec3 p{x, y, 0};
        float z = slope * (.8f * x + .6f * y) + relief(p) - anchor;
        // Grade the road first, then foundations, then excavate approaches.
        for (auto kind : {Kind::EmbankmentBerm, Kind::FlattenPad, Kind::ChannelTrough})
            for (auto& c : cuts)
                if (c.kind == kind) {
                    float target = c.target_z;
                    if (kind == Kind::EmbankmentBerm) target = std::max(z, target);
                    if (kind == Kind::ChannelTrough) target = std::min(z, target);
                    z = lerpf(z, target, field_weight(p, c));
                }
        float d_edge = std::max(std::abs(x), std::abs(y)) - hint.patch_radius;
        if (d_edge > 0.0f) {
            // Keep the near meadow gently undulating, then let distant foothills rise beyond ~100 m.
            float slope_fade = 1.0f - smoothstep(hint.patch_radius * 0.5f, hint.patch_radius * 6.0f, d_edge);
            float local_slope = slope * (.8f * x + .6f * y);
            z -= local_slope * (1.0f - slope_fade);
            float near_roll = smoothstep(0.0f, 90.0f, d_edge) * 3.5f * fbm(Vec3{x * 0.012f, y * 0.012f, 0.5f} + offset * 0.05f, 3);
            float far_hills = smoothstep(85.0f, 420.0f, d_edge) *
                              (28.0f * ridged_fbm(Vec3{x * 0.0028f, y * 0.0028f, 0.3f} + offset * 0.05f, 4) - 4.0f);
            z += near_roll + far_hills;
        }
        return z;
    }
};

// Clip a triangle against the finite barrel. A circumscribed 32-gon errs
// toward clearance by at most 0.49% of radius, including at grazing edges.
struct Tunnel {
    CutoutVolume cut;
    std::vector<Vec4> planes;
    explicit Tunnel(const CutoutVolume& c) : cut(c) {
        for (float side : {-1.f, 1.f}) {
            planes.emplace_back(c.axis_x * side, c.half_extents.x);
            if (c.radius <= 0) {
                planes.emplace_back(c.axis_y * side, c.half_extents.y);
                planes.emplace_back(axis(2, side), c.half_extents.z);
            }
        }
        if (c.radius > 0) {
            Vec3 up = normalize(cross(c.axis_x, c.axis_y));
            for (int i = 0; i < 32; ++i) {
                Vec3 v = radial(float(i) / 32);
                planes.emplace_back(c.axis_y * v.x + up * v.y, c.radius);
            }
        }
    }

    bool intersects(Vec3 a, Vec3 b, Vec3 c) const {
        Vec3 center = (a + b + c) / 3;
        float reach = std::max({length(a - center), length(b - center), length(c - center)});
        if (footprint_distance(center, cut) > reach ||
            std::abs(dot(center - cut.center, normalize(cross(cut.axis_x, cut.axis_y)))) >
                (cut.radius > 0 ? cut.radius : cut.half_extents.z) + reach)
            return false;
        Vec3 buffer[2][40];
        Vec3* in = buffer[0];
        Vec3* out = buffer[1];
        in[0] = a - cut.center;
        in[1] = b - cut.center;
        in[2] = c - cut.center;
        int n = 3;
        for (auto plane : planes) {
            int count = 0;
            Vec3 prev = in[n - 1];
            float d0 = dot(prev, plane.xyz()) - plane.w;
            for (int i = 0; i < n; ++i) {
                Vec3 p = in[i];
                float d1 = dot(p, plane.xyz()) - plane.w;
                if ((d0 < 0) != (d1 < 0)) out[count++] = lerp(prev, p, d0 / (d0 - d1));
                if (d1 < 0) out[count++] = p;
                prev = p;
                d0 = d1;
            }
            if (!count) return false;
            n = count;
            std::swap(in, out);
        }
        return true;
    }
};

void scatter(TerrainBuildResult& result, const TerrainField& field, Vec3 center, Seed seed) {
    const auto& h = field.hint;
    float radius = std::min(h.patch_radius * .94f, std::max(5.f, h.accent_radius * 1.7f));
    auto allowed = [&](Vec3 p, float margin) {
        if (std::max(std::abs(p.x), std::abs(p.y)) + margin >= h.patch_radius) return false;
        for (auto& c : field.cuts)
            if (footprint_distance(p, c) < margin) return false;
        return true;
    };
    auto position = [&](Rng& rng) {
        Vec2 d = rng.disk() * radius;
        Vec3 p = center + Vec3{d.x, d.y, 0};
        p.z = field.height(p.x, p.y);
        return p;
    };
    float area = kPi * radius * radius;
    if (h.scatter_grass && h.grass_density > 0) {
        CurveSet green, dry;
        green.material = mat_id(BuiltinMaterial::LiveGrass);
        dry.material = mat_id(BuiltinMaterial::DryGrass);
        for (int i = 0; i < int(area * 8 * h.grass_density); ++i) {
            Seed clump = seed.child("tuft", i);
            Rng rng(clump);
            Vec3 p = position(rng);
            float patch = gradient_noise(field.offset + p * 1.15f);
            if (!allowed(p, .21f) || !rng.chance(saturate(.57f + 1.48f * patch))) continue;
            bool live = rng.chance(.38f + .56f * patch);
            float size = rng.range(.042f, .189f);
            int count = rng.range_int(5, 15);
            for (int j = 0; j < count; ++j) {
                Rng blade(clump.child("blade", j));
                Vec2 disk = blade.disk();
                Vec3 dir{disk.x, disk.y, 0};
                Vec3 base = p + dir * .035f;
                base.z = field.height(base.x, base.y) - .012f;
                float height = size * blade.range(.53f, 1.22f);
                Vec3 lean = (dir * .72f + Vec3{.18f, .06f, 0}) * height;
                float width = blade.range(.0007f, .0021f);
                auto& set = blade.chance(.82f) == live ? green : dry;
                set.add_strand({base, base + lean * .26f + axis(2, height * .61f),
                                base + lean + axis(2, height * (1 - .27f * length(disk)))},
                               {width, width * .79f, .00008f}, blade.range(-.85f, .85f));
            }
        }
        if (!green.empty()) result.ground_curves.push_back(std::move(green));
        if (!dry.empty()) result.ground_curves.push_back(std::move(dry));
    }
    constexpr int variants = 6;
    std::array<InstanceGroup, variants> groups;
    for (int i = 0; i < int(area * 3.4f); ++i) {
        Rng rng(seed.child("pebble", i));
        Vec3 p = position(rng);
        float size = .008f + .073f * std::pow(rng.uniform(), 3.f);
        if (!allowed(p, size * 1.4f) || !rng.chance(.64f + gradient_noise(field.offset + p * 2))) continue;
        p.z += size * .08f;
        auto& group = groups[rng.range_int(0, variants - 1)];
        InstanceState state;
        state.tint_scale = Vec3(rng.range(.39f, 1.18f));
        float yaw = rng.uniform() * kTwoPi;
        float sy = size * rng.range(.47f, .97f);
        float sz = size * rng.range(.32f, .67f);
        group.add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, sy, sz}), state);
    }
    for (int i = 0; i < variants; ++i)
        if (groups[i].count()) {
            Prototype p;
            RockOptions o;
            o.subdivisions = 1;
            o.material = mat_id(i % 3 ? BuiltinMaterial::SierraGranite : BuiltinMaterial::GravelRoad);
            p.meshes.push_back(make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            groups[i].prototype_index = result.scatter_prototypes.size();
            result.scatter_prototypes.push_back(std::move(p));
            result.scatter_instances.push_back(std::move(groups[i]));
        }
}

// The near patch as rendered: a regular grid of triangles with alternating diagonals.
struct PatchSurface {
    std::vector<float> axis; // Shared by x and y
    std::vector<float> z;

    float height(float x, float y) const {
        auto locate = [&](float v, float& f) {
            int last = int(axis.size()) - 2;
            int i = std::clamp(int(std::upper_bound(axis.begin(), axis.end(), v) - axis.begin()) - 1, 0, last);
            f = saturate((v - axis[i]) / (axis[i + 1] - axis[i]));
            return i;
        };
        float u, v;
        int i = locate(x, u), j = locate(y, v);
        const float* row = z.data() + size_t(j) * axis.size() + i;
        float a = row[0], b = row[1], d = row[axis.size()], c = row[axis.size() + 1];
        if ((i + j) % 2) return u > v ? a + u * (b - a) + v * (c - b) : a + v * (d - a) + u * (c - d);
        return u + v < 1 ? a + u * (b - a) + v * (d - a) : c + (1 - u) * (d - c) + (1 - v) * (b - c);
    }
};

// Plan-view distance to everything that rests on the ground, from the assets' own triangles. Bounding boxes
// would clear the whole area under a pylon, a crane jib or a tree crown.
class ContactMap {
    static constexpr float kReach = .6f;  // Metres above grade that the ground cover can touch
    static constexpr float kSunk = .05f;  // Depth below grade at which a surface is out of the way
    static constexpr float kGap = .6f;    // Half width of the doorways and wheel gaps that count as closed
    static constexpr float kMargin = 3;   // Distances are exact up to here
    const PatchSurface& surface;
    Vec2 lo;
    float cell = .06f, lowest = 0, highest = 0; // Terrain range below the assets
    int nx = 0, ny = 0;
    std::vector<float> distance;

    float* find(float x, float y) {
        int i = int(std::floor((x - lo.x) / cell)), j = int(std::floor((y - lo.y) / cell));
        return i < 0 || j < 0 || i >= nx || j >= ny ? nullptr : &distance[size_t(j) * nx + i];
    }

    void mark(float x, float y) {
        if (float* at = find(x, y)) std::atomic_ref(*at).store(0, std::memory_order_relaxed);
    }

    void split(Vec3 a, Vec3 b, Vec3 c) {
        if (std::min({a.z, b.z, c.z}) > highest + kReach || std::max({a.z, b.z, c.z}) < lowest) return;
        if (std::max({a.x, b.x, c.x}) < lo.x || std::max({a.y, b.y, c.y}) < lo.y ||
            std::min({a.x, b.x, c.x}) > lo.x + nx * cell || std::min({a.y, b.y, c.y}) > lo.y + ny * cell)
            return;
        float ab = length_sq(b - a), bc = length_sq(c - b), ca = length_sq(a - c);
        if (std::max({ab, bc, ca}) > cell * cell) {
            if (ab >= bc && ab >= ca) {
                Vec3 m = (a + b) * .5f;
                split(a, m, c);
                split(m, b, c);
            } else if (bc >= ca) {
                Vec3 m = (b + c) * .5f;
                split(a, b, m);
                split(a, m, c);
            } else {
                Vec3 m = (c + a) * .5f;
                split(a, b, m);
                split(m, b, c);
            }
            return;
        }
        Vec3 p = (a + b + c) / 3;
        float* at = find(p.x, p.y);
        if (!at || std::atomic_ref(*at).load(std::memory_order_relaxed) == 0) return;
        float above = p.z - surface.height(p.x, p.y);
        if (above > -kSunk && above < kReach) std::atomic_ref(*at).store(0, std::memory_order_relaxed);
    }

    struct Piece {
        const Mesh* mesh;
        AABB box;
        Mat4 xf;
        size_t first, last; // Range of triangles
    };

    // Several threads may clear the same cell.
    void rasterize(const Piece& piece) {
        const Mesh& m = *piece.mesh;
        const Mat4& xf = piece.xf;
        const float ceiling = highest + kReach;
        const AABB& box = piece.box;
        if (box.min.z > ceiling || box.max.z < lowest) return;
        if (std::max(box.max.x - box.min.x, box.max.y - box.min.y) < cell) {
            // Pebbles and leaves
            Vec3 p = box.center();
            float grade = surface.height(p.x, p.y);
            if (box.max.z > grade - kSunk && box.min.z < grade + kReach) mark(p.x, p.y);
            return;
        }
        auto level = [&](uint32_t i) {
            Vec3 p = m.positions[i];
            return xf.m[8] * p.x + xf.m[9] * p.y + xf.m[10] * p.z + xf.m[11];
        };
        for (size_t k = 3 * piece.first; k < 3 * piece.last; k += 3) {
            uint32_t a = m.indices[k], b = m.indices[k + 1], c = m.indices[k + 2];
            if (std::min({level(a), level(b), level(c)}) > ceiling) continue;
            split(xf.transform_point(m.positions[a]), xf.transform_point(m.positions[b]), xf.transform_point(m.positions[c]));
        }
    }

    // Chamfer transform of a field that is zero at its sources, in metres. Overestimates by at most 8%.
    void spread(std::vector<float>& d) const {
        const float side = cell, diagonal = cell * 1.41421356f;
        auto relax = [&](int i, int j, int di, int dj, float step) {
            if (i + di >= 0 && i + di < nx && j + dj >= 0 && j + dj < ny)
                d[size_t(j) * nx + i] = std::min(d[size_t(j) * nx + i], d[size_t(j + dj) * nx + i + di] + step);
        };
        for (int sign : {1, -1})
            for (int row = 0; row < ny; ++row)
                for (int column = 0; column < nx; ++column) {
                    int i = sign > 0 ? column : nx - 1 - column, j = sign > 0 ? row : ny - 1 - row;
                    relax(i, j, -sign, 0, side);
                    relax(i, j, 0, -sign, side);
                    relax(i, j, -sign, -sign, diagonal);
                    relax(i, j, sign, -sign, diagonal);
                }
    }

    // Floors without geometry, such as the inside of a tent, are contact too: close narrow openings, then
    // keep only what the outside can reach.
    void enclose() {
        constexpr float far = std::numeric_limits<float>::infinity();
        std::vector<float> open(distance.size(), far);
        std::vector<size_t> stack;
        auto visit = [&](int i, int j) {
            size_t k = size_t(j) * nx + i;
            if (i < 0 || j < 0 || i >= nx || j >= ny || open[k] == 0 || distance[k] <= kGap) return;
            open[k] = 0;
            stack.push_back(k);
        };
        for (int i = 0; i < nx; ++i) visit(i, 0), visit(i, ny - 1);
        for (int j = 0; j < ny; ++j) visit(0, j), visit(nx - 1, j);
        while (!stack.empty()) {
            int i = int(stack.back() % nx), j = int(stack.back() / nx);
            stack.pop_back();
            visit(i - 1, j), visit(i + 1, j), visit(i, j - 1), visit(i, j + 1);
        }
        spread(open);
        for (size_t k = 0; k < open.size(); ++k) distance[k] = open[k] >= kGap || distance[k] == 0 ? 0 : far;
    }

public:
    ContactMap(std::span<const GroundObstacle> obstacles, const PatchSurface& surface, Vec2 center, float radius)
        : surface(surface) {
        // Trunks and stems are solid, and litter belongs right up against them.
        auto grows = [](const GroundObstacle& o) { return o.asset->category.starts_with("vegetation"); };
        const AABB disc{{center.x - radius, center.y - radius, -1e9f}, {center.x + radius, center.y + radius, 1e9f}};
        const float ceiling = *std::max_element(surface.z.begin(), surface.z.end()) + kReach;
        // Declared bounds often cover only the subject, without its paths and yard, so measure the meshes.
        std::vector<Piece> pieces;
        AABB bounds;
        auto collect = [&](const Mesh& m, const AABB& local, const Mat4& xf) {
            AABB box = local.transformed(xf);
            if (m.indices.empty() || box.min.z > ceiling || box.max.x < disc.min.x || box.max.y < disc.min.y ||
                box.min.x > disc.max.x || box.min.y > disc.max.y)
                return;
            bounds.expand(box);
            constexpr size_t batch = 20'000;
            for (size_t k = 0; k < m.triangle_count(); k += batch)
                pieces.push_back({&m, box, xf, k, std::min(k + batch, m.triangle_count())});
        };
        for (auto& o : obstacles) {
            if (grows(o)) continue;
            std::vector<std::vector<AABB>> boxes;
            for (auto& proto : o.asset->prototypes) {
                auto& list = boxes.emplace_back();
                for (auto& m : proto.meshes) list.push_back(compute_mesh_bounds(m));
            }
            auto place = [&](auto&& self, const std::vector<InstanceGroup>& groups, const Mat4& parent) -> void {
                for (auto& g : groups) {
                    auto& proto = o.asset->prototypes.at(g.prototype_index);
                    for (auto& xf : g.transforms) {
                        Mat4 world = parent * xf;
                        for (size_t k = 0; k < proto.meshes.size(); ++k) collect(proto.meshes[k], boxes[g.prototype_index][k], world);
                        self(self, proto.sub_instances, world);
                    }
                }
            };
            for (auto& m : o.asset->meshes) collect(m, compute_mesh_bounds(m), o.transform);
            place(place, o.asset->instances, o.transform);
        }
        if (pieces.empty()) return;
        lo = {std::max(bounds.min.x - kMargin, disc.min.x), std::max(bounds.min.y - kMargin, disc.min.y)};
        Vec2 span = Vec2{std::min(bounds.max.x + kMargin, disc.max.x), std::min(bounds.max.y + kMargin, disc.max.y)} - lo;
        cell = std::max(cell, std::max(span.x, span.y) / 480);
        nx = int(std::ceil(span.x / cell));
        ny = int(std::ceil(span.y / cell));
        distance.assign(size_t(nx) * ny, std::numeric_limits<float>::infinity());
        lowest = highest = surface.height(lo.x, lo.y);
        for (int j = 0; j <= 64; ++j)
            for (int i = 0; i <= 64; ++i) {
                float z = surface.height(lo.x + span.x * i / 64, lo.y + span.y * j / 64);
                lowest = std::min(lowest, z);
                highest = std::max(highest, z);
            }
        lowest -= kSunk;
        std::atomic<size_t> next = 0;
        auto work = [&] {
            constexpr size_t stride = 8;
            for (size_t k; (k = next.fetch_add(stride)) < pieces.size();)
                for (size_t i = k; i < std::min(k + stride, pieces.size()); ++i) rasterize(pieces[i]);
        };
        std::vector<std::jthread> workers;
        size_t threads = std::min<size_t>({pieces.size() / 8 + 1, std::max(1u, std::thread::hardware_concurrency()), 16});
        for (size_t i = 1; i < threads; ++i) workers.emplace_back(work);
        work();
        workers.clear();
        spread(distance);
        enclose();
        spread(distance);
    }

    float clearance(Vec2 p) const {
        int i = int(std::floor((p.x - lo.x) / cell)), j = int(std::floor((p.y - lo.y) / cell));
        if (i < 0 || j < 0 || i >= nx || j >= ny) return std::numeric_limits<float>::infinity();
        return .92f * distance[size_t(j) * nx + i] - cell;
    }
};

using ground::GroundBiome;
using ground::GroundFamily;

// What the terrain material at a point says about the ground there.
struct GroundCover {
    uint8_t part = 0; // Semantic part as in GroundSample, 0 where nothing loose belongs
    float gravel = 0, canopy = 0, moisture = 0;

    explicit GroundCover(MaterialId id) {
        switch (static_cast<BuiltinMaterial>(id)) {
        case BuiltinMaterial::SierraSoil:
        case BuiltinMaterial::DryGrass: part = 1; break;
        case BuiltinMaterial::DampSoil: part = 1, moisture = .7f; break;
        case BuiltinMaterial::GravelRoad: part = 1, gravel = .75f; break;
        case BuiltinMaterial::PineDuffLitter: part = 1, canopy = .95f; break;
        case BuiltinMaterial::SierraGranite:
        case BuiltinMaterial::SierraGraniteMossy: part = 2; break;
        case BuiltinMaterial::LiveGrass:
        case BuiltinMaterial::MossLichen: part = 3; break;
        default: break; // Paving, water and bare sheets
        }
    }
};

// Below about .91 the accent material shows. The noise gives the accent an irregular outline.
float accent_field(const TerrainField& field, Vec3 center, Vec3 p) {
    float dist = length(Vec2{p.x - center.x, p.y - center.y});
    return dist / field.hint.accent_radius + .84f * fbm(p * 2.1f + field.offset, 3);
}

GroundBiome ground_biome(const TerrainHint& hint) {
    const GroundCover base(hint.ground_material), accent(hint.accent_radius > 0 ? hint.accent_material : hint.ground_material);
    // Meadow under a litter accent is how the broadleaf species describe their site.
    if (base.canopy > 0 || accent.canopy > 0) return base.part == 3 ? GroundBiome::TemperateBroadleaf : GroundBiome::MontaneConifer;
    if (base.gravel > 0) return GroundBiome::CampEarth;
    if (base.part != 1) return GroundBiome::Default;
    return hint.scatter_grass && hint.grass_density >= .35f ? GroundBiome::MontaneConifer : GroundBiome::AridChaparral;
}

void scatter_ground(TerrainBuildResult& result, const TerrainField& field, const PatchSurface& surface, Vec3 center,
                    const AABB& bounds, Seed seed, ground::GroundPalette palette, const MaterialLibrary& library,
                    std::span<const GroundObstacle> obstacles) {
    constexpr float far = std::numeric_limits<float>::infinity();
    const auto& hint = field.hint;
    const GroundCover base(hint.ground_material);
    const bool has_accent = hint.accent_radius > 0;
    const GroundCover accent(has_accent ? hint.accent_material : hint.ground_material);
    const bool forest = base.canopy > 0 || accent.canopy > 0;
    const float grass = hint.scatter_grass ? std::max(0.f, hint.grass_density) : 0;

    Vec3 extent = bounds.valid() ? bounds.extent() * .5f : Vec3{};
    const float radius = std::min(hint.patch_radius * .92f, std::max({12.f, hint.accent_radius * 2.5f, 2.2f * std::max(extent.x, extent.y)}));
    ContactMap contact(obstacles, surface, {center.x, center.y}, radius);

    std::vector<const CutoutVolume*> streams;
    for (auto& c : field.cuts) {
        if (c.kind != Kind::ChannelTrough) continue;
        // A trough inside a graded pad is a basin or a pit in the works.
        bool inside = std::any_of(field.cuts.begin(), field.cuts.end(), [&](const CutoutVolume& pad) {
            return pad.kind == Kind::FlattenPad && footprint_distance(c.center + c.axis_x * c.half_extents.x + c.axis_y * c.half_extents.y, pad) <= 0 &&
                   footprint_distance(c.center - c.axis_x * c.half_extents.x - c.axis_y * c.half_extents.y, pad) <= 0;
        });
        if (!inside) streams.push_back(&c);
    }

    // Share of the ground under sward. Bare earth needs a dense hint before it closes into turf.
    auto sward = [&](const GroundCover& c) {
        return c.part == 3 ? 1 - std::exp(-2.2f * hint.grass_density) : c.canopy > 0 || c.gravel > 0 ? 0 : 1 - std::exp(-.16f * std::max(0.f, grass - 1));
    };
    const float base_sward = sward(base), accent_sward = sward(accent);

    auto sample = [&](Vec2 xy) {
        ground::GroundSample s;
        s.z = surface.height(xy.x, xy.y);
        Vec3 p{xy.x, xy.y, s.z};
        float reach = length(Vec2{p.x - center.x, p.y - center.y}) / radius;
        // Thin out toward the rim one placement at a time, in drifts, so that no circle shows.
        float drift = reach + .16f * gradient_noise(p * .31f + field.offset);
        Rng dither(seed.child("rim", (uint64_t(std::bit_cast<uint32_t>(xy.x)) << 32) | std::bit_cast<uint32_t>(xy.y)));
        if (reach >= 1 || std::max(std::abs(p.x), std::abs(p.y)) > hint.patch_radius * .96f) {
            s.paving_clearance = -far;
            return s;
        }
        s.paving_clearance = dither.chance(smoothstep(.5f, 1, drift)) ? -.01f : far;

        if (!obstacles.empty()) s.paving_clearance = std::min(s.paving_clearance, contact.clearance(xy));
        else if (bounds.valid() && !forest) {
            Vec2 d{std::abs(p.x - center.x) - extent.x, std::abs(p.y - center.y) - extent.y};
            s.paving_clearance = std::min(s.paving_clearance, std::max(d.x, d.y));
        }
        for (auto& c : field.cuts)
            if (c.kind != Kind::ChannelTrough) s.paving_clearance = std::min(s.paving_clearance, footprint_distance(p, c) - .15f);
        if (s.paving_clearance < -2) return s;

        constexpr float step = .22f; // Half the footprint of a typical instance
        s.normal = normalize(Vec3{surface.height(xy.x - step, xy.y) - surface.height(xy.x + step, xy.y),
                                  surface.height(xy.x, xy.y - step) - surface.height(xy.x, xy.y + step), 2 * step});

        float t = has_accent ? accent_field(field, center, p) : 2;
        bool inner = t < .91f;
        float w = 1 - smoothstep(.62f, 1.2f, t);
        const GroundCover& cover = inner ? accent : base;
        s.gravel = lerpf(base.gravel, accent.gravel, w);
        s.canopy = lerpf(base.canopy, accent.canopy, w);
        s.moisture = lerpf(base.moisture, accent.moisture, w);
        s.part = cover.part;
        if (!cover.part) {
            s.paving_clearance = std::min(s.paving_clearance, -.01f);
            return s;
        }
        // Gaussian noise mapped to a uniform rank, so the share is the area covered.
        float n = gradient_noise(p * .37f + field.offset) + .45f * gradient_noise(p * 1.3f - field.offset);
        float rank = .5f + .5f * std::erf(n / .36f);
        if (cover.part == 2) s.part = s.normal.z < .97f || rank < .55f ? 2 : 1;
        else s.part = rank < (inner ? accent_sward : base_sward) ? 3 : 1;

        for (auto* c : streams) {
            float d = footprint_distance(p, *c);
            // Troughs come without water, so the bed itself is laid with cobbles.
            float shore = c->surface_material == mat_id(BuiltinMaterial::ShallowWater)
                              ? d : .12f + std::max(0.f, d + .5f) / std::max(1.f, c->blend_width / 1.5f);
            if (shore >= s.water_dist) continue;
            s.water_dist = shore;
            Vec3 along = c->half_extents.x >= c->half_extents.y ? c->axis_x : c->axis_y;
            float downhill = -field.slope * (.8f * along.x + .6f * along.y);
            s.flow_dir = Vec2{along.x, along.y} * (downhill < 0 ? -1.f : 1.f);
            s.moisture = std::max(s.moisture, .78f * field_weight(p, *c));
        }
        return s;
    };

    auto population = ground::populate_ground(palette, {.min_xy = {center.x - radius, center.y - radius},
                                                        .max_xy = {center.x + radius, center.y + radius},
                                                        .sample = sample,
                                                        .seed = seed.child("ground"),
                                                        .detail_density = 2.4f,
                                                        .max_instances = 7'000});

    // Loose earth takes the tone of the terrain material it lies on.
    Vec3 local = library.get(hint.ground_material).reflectance.to_linear_srgb();
    Vec3 native = library.get(library.find_by_name("ground/" + std::string(ground::ground_biome_name(palette.biome)) + "/soil")).reflectance.to_linear_srgb();
    Vec3 tone = base.part == 1 && !base.canopy ? clamp(local / native, .6f, 1.7f) : Vec3(1);
    for (size_t f = 0; f < ground::kGroundFamilyCount; ++f) {
        auto family = GroundFamily(f);
        auto& info = palette.info(family);
        float keep = 1;
        if (family == GroundFamily::Bunchgrass) keep = saturate(grass);
        else if (info.part == 3 && family != GroundFamily::MossCushion) keep = hint.scatter_grass;
        else if (family == GroundFamily::ConiferDuff || family == GroundFamily::BroadleafLitter) keep = forest; // No trees, no litter
        // Broken rock belongs to outcrops and steep faces.
        bool talus = family == GroundFamily::ScreeTalus && base.part != 2;
        bool earth = family == GroundFamily::SoilClods || family == GroundFamily::GravelCarpet;
        // Sward fades into the color of the bare meadow material beyond the rim.
        bool turf = info.live && base.part == 3 && family != GroundFamily::MossCushion;
        Vec3 meadow = clamp(local / info.albedo, .5f, 1.8f);
        for (uint32_t k = info.first; k < info.first + info.count; ++k) {
            auto& group = population.groups[k];
            Rng rng(seed.child("thin", k));
            size_t kept = 0;
            for (size_t i = 0; i < group.count(); ++i) {
                if (!rng.chance(keep)) continue;
                if (talus && normalize(group.transforms[i].transform_vector({0, 0, 1})).z > .92f) continue;
                group.transforms[kept] = group.transforms[i];
                group.states[kept] = group.states[i];
                if (earth) group.states[kept].tint_scale *= tone;
                if (turf) {
                    Vec3 d = group.transforms[i].transform_point({}) - center;
                    group.states[kept].tint_scale *= lerp(Vec3(1), meadow, smoothstep(.25f, .85f, length(Vec2{d.x, d.y}) / radius));
                }
                ++kept;
            }
            group.transforms.resize(kept);
            group.states.resize(kept);
        }
    }
    append_ground(std::move(palette), std::move(population), result.scatter_prototypes, result.scatter_instances);
}
} // namespace

float sample_terrain_height(float x, float y, const TerrainHint& hint, const std::vector<CutoutVolume>& cuts,
                            Seed seed) {
    return TerrainField(hint, cuts, seed).height(x, y);
}

TerrainBuildResult build_terrain_patch(const TerrainHint& hint, const std::vector<CutoutVolume>& cuts,
                                       const AABB& bounds, Seed seed, MaterialLibrary* materials,
                                       std::span<const GroundObstacle> obstacles) {
    TerrainBuildResult result;
    if (!hint.enabled || hint.patch_radius <= 0) return result;
    // The palette takes about as long to grow as the terrain mesh, so build the two side by side.
    std::future<ground::GroundPalette> palette;
    if (materials && GroundCover(hint.ground_material).part)
        palette = std::async(std::launch::async, [&, materials] {
            return ground::GroundPalette::build(*materials, seed.child("palette"), ground_biome(hint));
        });
    TerrainField field(hint, cuts, seed);
    std::vector<Tunnel> tunnels;
    for (auto& c : cuts)
        if (c.kind == Kind::TunnelHole) tunnels.emplace_back(c);
    Mesh& m = result.terrain_mesh;
    m.default_material = hint.ground_material;
    Vec3 center = bounds.valid() ? bounds.center() : Vec3{};
    center.z = 0;
    int half = std::clamp(int(std::ceil(hint.patch_radius * 8)), 40, 256);
    auto coordinate = [&](int i) {
        float t = float(i) / half;
        return hint.patch_radius * t * (.33f + .67f * t * t);
    };
    for (int j = -half; j <= half; ++j)
        for (int i = -half; i <= half; ++i) {
            float x = coordinate(i), y = coordinate(j);
            Vec3 p{x, y, field.height(x, y)};
            m.positions.push_back(p);
            m.uvs.push_back({x, y});
            SurfaceAttrs a;
            a.height_above_ground = 0;
            a.color_jitter = gradient_noise(p * 2.37f + field.offset);
            for (auto& c : cuts)
                if (c.kind == Kind::ChannelTrough) a.moisture = std::max(a.moisture, .78f * field_weight(p, c));
            m.attrs.push_back(a);
        }
    auto triangle = [&](uint32_t i, uint32_t j, uint32_t k) {
        Vec3 a = m.positions[i], b = m.positions[j], c = m.positions[k];
        for (auto& t : tunnels)
            if (t.intersects(a, b, c)) return;
        Vec3 p = (a + b + c) / 3;
        MaterialId mat = hint.ground_material;
        if (hint.accent_radius > 0 && length(Vec2{p.x - center.x, p.y - center.y}) < hint.accent_radius * 1.42f &&
            accent_field(field, center, p) < .91f)
            mat = hint.accent_material;
        for (auto& cut : cuts)
            if (cut.kind != Kind::TunnelHole && footprint_distance(p, cut) <= 0)
                mat = cut.surface_material ? cut.surface_material : hint.ground_material;
        m.indices.insert(m.indices.end(), {i, j, k});
        m.face_materials.push_back(mat);
    };
    for (int j = 0; j < 2 * half; ++j)
        for (int i = 0; i < 2 * half; ++i) {
            uint32_t a = j * (2 * half + 1) + i, b = a + 1, d = a + 2 * half + 1, c = d + 1;
            if ((i + j) % 2) {
                triangle(a, b, c);
                triangle(a, c, d);
            } else {
                triangle(a, b, d);
                triangle(b, c, d);
            }
        }

    // Seamless distant Sierra landscape skirt extending out to ~650 m so horizon views
    // never show a floating terrain patch edge.
    const int nside = 2 * half;
    const int stride = nside + 1;
    std::vector<uint32_t> ring;
    ring.reserve(4 * nside);
    for (int i = 0; i < nside; ++i) ring.push_back(i);                           // bottom edge (+x)
    for (int j = 0; j < nside; ++j) ring.push_back(j * stride + nside);          // right edge (+y)
    for (int i = nside; i > 0; --i) ring.push_back(nside * stride + i);          // top edge (-x)
    for (int j = nside; j > 0; --j) ring.push_back(j * stride);                  // left edge (-y)

    const int ring_count = 14;
    const float max_dist = std::max(700.0f, hint.patch_radius * 26.0f);
    std::vector<uint32_t> prev_ring = ring;
    for (int r_idx = 1; r_idx <= ring_count; ++r_idx) {
        float t = float(r_idx) / float(ring_count);
        float scale = 1.0f + (max_dist / hint.patch_radius - 1.0f) * (t * t * t);
        std::vector<uint32_t> cur_ring;
        cur_ring.reserve(ring.size());
        for (size_t k = 0; k < ring.size(); ++k) {
            Vec3 bp = m.positions[ring[k]];
            float x = bp.x * scale;
            float y = bp.y * scale;
            float z = field.height(x, y);
            uint32_t vid = static_cast<uint32_t>(m.positions.size());
            m.positions.push_back({x, y, z});
            m.uvs.push_back({x, y});
            SurfaceAttrs a;
            a.height_above_ground = 0.0f;
            a.color_jitter = gradient_noise(Vec3{x * 0.04f, y * 0.04f, 0.0f} + field.offset);
            m.attrs.push_back(a);
            cur_ring.push_back(vid);
        }
        for (size_t k = 0; k < ring.size(); ++k) {
            size_t kn = (k + 1) % ring.size();
            uint32_t a = prev_ring[k], b = prev_ring[kn], c = cur_ring[kn], d = cur_ring[k];
            m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
            MaterialId mat = hint.ground_material;
            m.face_materials.push_back(mat);
            m.face_materials.push_back(mat);
        }
        prev_ring = std::move(cur_ring);
    }

    finish(m);
    if (palette.valid()) {
        PatchSurface surface;
        for (int i = -half; i <= half; ++i) surface.axis.push_back(coordinate(i));
        for (int i = 0; i < stride * stride; ++i) surface.z.push_back(m.positions[i].z);
        scatter_ground(result, field, surface, center, bounds, seed, palette.get(), *materials, obstacles);
    } else if (!materials)
        scatter(result, field, center, seed);
    return result;
}

} // namespace sierra::geom_ops
