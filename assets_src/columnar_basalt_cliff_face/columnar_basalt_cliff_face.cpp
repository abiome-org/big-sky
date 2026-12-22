// The caller and worker threads can inline different copies of the field
// evaluator. Contracting only one copy changes contour crossings by a few ulps.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

// Keep out-of-line copies of these inline operations bound to this
// module's FP policy, even if the host exports a contracted implementation.
#if defined(__ELF__)
namespace sierra {
class __attribute__((visibility("protected"))) Rng;
struct __attribute__((visibility("protected"))) Mat4;
}
#endif

#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <thread>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
float smax(float a, float b, float k) {
    float h = std::max(k - std::abs(a - b), 0.f) / k;
    return std::max(a, b) + .25f * k * h * h;
}

struct Plane {
    Vec3 n;
    float d;
    Plane(Vec3 normal, float offset) : n(normalize(normal)), d(offset) {}
    float distance(Vec3 p) const { return dot(n, p) - d; }
};

template <class Fn> void parallel(size_t count, const Fn& fn) {
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) fn(i);
    };
    std::vector<std::jthread> pool;
    size_t threads = std::min<size_t>({count, 8, std::max(1u, std::thread::hardware_concurrency())});
    for (size_t i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
}

// Dual contouring of a solid (negative inside). One vertex per cell minimizes
// the distance to the tangent planes at its edge crossings, so joint corners
// and bed lips stay sharp at any orientation to the grid. `slack` bounds how
// far the field departs from a true distance, for skipping empty blocks. Walls
// stay open where the solid leaves the box, which is always below grade.
template <class Field> Mesh contour(const Field& field, AABB box, float h, float slack, size_t debris = 0) {
    constexpr int brick = 8;
    std::array<int, 3> n, blocks;
    for (int a = 0; a < 3; ++a) {
        n[a] = int(std::ceil(box.extent()[a] / h)) + 1;
        blocks[a] = (n[a] + brick - 1) / brick;
    }
    const std::array<uint32_t, 3> stride{1, uint32_t(n[0]), uint32_t(n[0] * n[1])};
    auto node = [&](uint32_t i) {
        return box.min + Vec3{float(i % n[0]), float(i / n[0] % n[1]), float(i / stride[2])} * h;
    };
    std::vector<float> value(size_t(stride[2]) * n[2]);
    std::vector<uint8_t> active(size_t(blocks[0]) * blocks[1] * blocks[2]);
    auto visit = [&](size_t b, auto&& fn) {
        int x0 = b % blocks[0] * brick, y0 = b / blocks[0] % blocks[1] * brick, z0 = b / blocks[0] / blocks[1] * brick;
        for (int z = z0; z < std::min(z0 + brick, n[2]); ++z)
            for (int y = y0; y < std::min(y0 + brick, n[1]); ++y)
                for (int x = x0; x < std::min(x0 + brick, n[0]); ++x) fn(x, y, z, x + y * stride[1] + z * stride[2]);
    };
    parallel(active.size(), [&](size_t b) {
        Vec3 corner{float(b % blocks[0]), float(b / blocks[0] % blocks[1]), float(b / blocks[0] / blocks[1])};
        float mid = field(box.min + (corner + Vec3(.5f)) * (brick * h));
        active[b] = std::abs(mid) < 1.05f * brick * h + slack;
        visit(b, [&](int, int, int, uint32_t i) { value[i] = active[b] ? field(node(i)) : mid; });
    });

    struct Crossing {
        uint32_t at;
        int axis;
        Vec3 p, normal;
    };
    std::vector<Crossing> hits;
    for (size_t b = 0; b < active.size(); ++b)
        visit(b, [&](int x, int y, int z, uint32_t i) {
            int c[]{x, y, z};
            for (int a = 0; a < 3; ++a) {
                int u = (a + 1) % 3, v = (a + 2) % 3;
                if (c[a] + 1 >= n[a] || !c[u] || !c[v] || c[u] + 1 >= n[u] || c[v] + 1 >= n[v]) continue;
                if ((value[i] < 0) != (value[i + stride[a]] < 0)) hits.push_back({i, a, {}, {}});
            }
        });
    parallel((hits.size() + 255) / 256, [&](size_t chunk) {
        for (size_t k = chunk * 256; k < std::min(hits.size(), chunk * 256 + 256); ++k) {
            auto& hit = hits[k];
            Vec3 a = node(hit.at), b = node(hit.at + stride[hit.axis]);
            float fa = value[hit.at], fb = value[hit.at + stride[hit.axis]], f = 0;
            for (int i = 0; i < 3; ++i) {
                hit.p = lerp(a, b, clampf(fa / (fa - fb), .02f, .98f));
                f = field(hit.p);
                bool low = (f < 0) == (fa < 0);
                (low ? a : b) = hit.p;
                (low ? fa : fb) = f;
            }
            float e = .3f * h;
            float x = field(hit.p + Vec3{e, 0, 0}), y = field(hit.p + Vec3{0, e, 0}), z = field(hit.p + Vec3{0, 0, e});
            hit.normal = normalize(Vec3{x - f, y - f, z - f});
        }
    });

    struct Cell {
        uint32_t at = 0;
        float count = 0;
        Vec3 mass, diagonal, off, rhs;
    };
    std::vector<int32_t> lookup(value.size(), -1);
    std::vector<Cell> cells;
    auto around = [&](const Crossing& hit) {
        uint32_t u = stride[(hit.axis + 1) % 3], v = stride[(hit.axis + 2) % 3];
        return std::array<uint32_t, 4>{hit.at - u - v, hit.at - v, hit.at, hit.at - u};
    };
    for (auto& hit : hits)
        for (uint32_t c : around(hit)) {
            if (lookup[c] < 0) {
                lookup[c] = cells.size();
                cells.push_back({});
                cells.back().at = c;
            }
            auto& cell = cells[lookup[c]];
            Vec3 m = hit.normal, p = hit.p - node(c);
            cell.count += 1;
            cell.mass += p;
            cell.diagonal += m * m;
            cell.off += Vec3{m.y * m.z, m.z * m.x, m.x * m.y};
            cell.rhs += m * dot(m, p);
        }
    Mesh m;
    m.positions.reserve(cells.size());
    for (auto& c : cells) {
        Vec3 mid = c.mass / c.count;
        float bias = .035f * c.count;
        // Regularize toward the mean crossing along directions the planes leave free.
        Vec3 rx{c.diagonal.x + bias, c.off.z, c.off.y}, ry{c.off.z, c.diagonal.y + bias, c.off.x},
            rz{c.off.y, c.off.x, c.diagonal.z + bias};
        Vec3 rhs = c.rhs - Vec3{dot(rx, mid), dot(ry, mid), dot(rz, mid)} + mid * bias;
        Vec3 yz = cross(ry, rz), zx = cross(rz, rx), xy = cross(rx, ry);
        Vec3 delta = (yz * rhs.x + zx * rhs.y + xy * rhs.z) / dot(rx, yz);
        m.positions.push_back(node(c.at) + clamp(mid + delta, 0, h));
    }
    m.indices.reserve(6 * hits.size());
    for (auto& hit : hits) {
        auto c = around(hit);
        std::array<uint32_t, 4> q;
        for (int i = 0; i < 4; ++i) q[i] = lookup[c[i]];
        if (value[hit.at] >= 0) std::swap(q[1], q[3]);
        auto& p = m.positions;
        if (length_sq(p[q[0]] - p[q[2]]) <= length_sq(p[q[1]] - p[q[3]]))
            m.indices.insert(m.indices.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
        else
            m.indices.insert(m.indices.end(), {q[0], q[1], q[3], q[1], q[2], q[3]});
    }

    // Noise can sever crumbs from thin edges. Drop pieces under `debris` vertices.
    std::vector<uint32_t> root(cells.size()), size(cells.size()), remap(cells.size());
    for (size_t i = 0; i < root.size(); ++i) root[i] = i;
    auto find = [&](uint32_t i) {
        while (root[i] != i) i = root[i] = root[root[i]];
        return i;
    };
    for (size_t i = 0; i < m.indices.size(); i += 3)
        for (int k = 1; k < 3; ++k) root[find(m.indices[i + k])] = find(m.indices[i]);
    for (size_t i = 0; i < root.size(); ++i) ++size[find(i)];
    size_t kept = 0;
    for (size_t i = 0; i < root.size(); ++i)
        if (size[find(i)] > debris) {
            remap[i] = kept;
            m.positions[kept++] = m.positions[i];
        }
    std::vector<uint32_t> faces;
    faces.reserve(m.indices.size());
    for (size_t i = 0; i < m.indices.size(); i += 3)
        if (size[find(m.indices[i])] > debris)
            for (int k = 0; k < 3; ++k) faces.push_back(remap[m.indices[i + k]]);
    m.indices = std::move(faces);
    m.positions.resize(kept);
    m.positions.shrink_to_fit();
    m.indices.shrink_to_fit();
    geom_ops::compute_normals(m);
    return m;
}

// Upper envelope of everything placed so far. Falling rocks come to rest on
// it, and plants root in it.
struct Relief {
    Vec2 lo;
    float pitch;
    int nx, ny;
    std::vector<float> z;
    Relief(Vec2 a, Vec2 b, float step)
        : lo(a), pitch(step), nx(int((b.x - a.x) / step) + 2), ny(int((b.y - a.y) / step) + 2),
          z(size_t(nx) * ny, -50) {}

    float at(Vec3 p) const {
        float x = clampf((p.x - lo.x) / pitch, 0, nx - 1.001f), y = clampf((p.y - lo.y) / pitch, 0, ny - 1.001f);
        const float* row = &z[size_t(y) * nx + size_t(x)];
        float u = x - std::floor(x), v = y - std::floor(y);
        return lerpf(lerpf(row[0], row[1], u), lerpf(row[nx], row[nx + 1], u), v);
    }
    float slope(Vec3 p, float reach) const {
        float x = at(p + Vec3{reach, 0, 0}) - at(p - Vec3{reach, 0, 0});
        float y = at(p + Vec3{0, reach, 0}) - at(p - Vec3{0, reach, 0});
        return std::hypot(x, y) / (2 * reach);
    }

    void project(const Mesh& m, const Mat4& xf = {}) {
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = xf.transform_point(m.positions[m.indices[i]]), b = xf.transform_point(m.positions[m.indices[i + 1]]),
                 c = xf.transform_point(m.positions[m.indices[i + 2]]);
            Vec3 s = b - a, t = c - a;
            float det = s.x * t.y - s.y * t.x;
            if (det <= 1e-10f) continue;
            auto [x0, x1] = std::minmax({a.x, b.x, c.x});
            auto [y0, y1] = std::minmax({a.y, b.y, c.y});
            for (int y = std::max(0, int(std::ceil((y0 - lo.y) / pitch))); y < ny && lo.y + y * pitch <= y1; ++y)
                for (int x = std::max(0, int(std::ceil((x0 - lo.x) / pitch))); x < nx && lo.x + x * pitch <= x1; ++x) {
                    float px = lo.x + x * pitch - a.x, py = lo.y + y * pitch - a.y;
                    float u = (px * t.y - py * t.x) / det, v = (s.x * py - s.y * px) / det;
                    if (u < 0 || v < 0 || u + v > 1) continue;
                    float& top = z[size_t(y) * nx + x];
                    top = std::max(top, a.z + s.z * u + t.z * v);
                }
        }
    }
};

// Plan distance to the rock's ground contact, by a two-pass chamfer sweep.
struct Margin {
    Vec2 lo;
    float pitch;
    int nx, ny;
    std::vector<float> d;

    template <class Solid>
    Margin(Vec2 a, Vec2 b, float step, const Solid& solid)
        : lo(a), pitch(step), nx(int((b.x - a.x) / step) + 1), ny(int((b.y - a.y) / step) + 1),
          d(size_t(nx) * ny, 60) {
        parallel(ny, [&](size_t j) {
            for (int i = 0; i < nx; ++i)
                if (solid(Vec3{lo.x + i * pitch, lo.y + j * pitch, 0})) d[j * nx + i] = 0;
        });
        auto relax = [&](int i, int j, int di, int dj) {
            if (i + di < 0 || i + di >= nx || j + dj < 0 || j + dj >= ny) return;
            float& v = d[size_t(j) * nx + i];
            v = std::min(v, d[size_t(j + dj) * nx + i + di] + pitch * std::hypot(float(di), float(dj)));
        };
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                for (auto [u, v] : {std::pair{-1, 0}, {-1, -1}, {0, -1}, {1, -1}}) relax(i, j, u, v);
        for (int j = ny - 1; j >= 0; --j)
            for (int i = nx - 1; i >= 0; --i)
                for (auto [u, v] : {std::pair{1, 0}, {1, 1}, {0, 1}, {-1, 1}}) relax(i, j, u, v);
    }
    float at(Vec3 p) const {
        int x = std::clamp(int((p.x - lo.x) / pitch + .5f), 0, nx - 1);
        int y = std::clamp(int((p.y - lo.y) / pitch + .5f), 0, ny - 1);
        return d[size_t(y) * nx + x];
    }
};

// Joint-bounded clast in a unit frame. Three conjugate plane pairs set the
// block and random cleavage truncates its corners. Every face keeps its own
// shallow warp, so arrises run slightly crooked instead of ruler straight.
struct Shard {
    std::vector<Plane> cuts;
    Vec3 offset;
    float round, warp;

    Shard(Seed key, float arris, float roughness, int chips) : round(arris), warp(roughness) {
        Rng r(key);
        offset = r.unit_sphere() * 40;
        for (int i = 0; i < 3; ++i)
            for (float sign : {-1.f, 1.f}) {
                Vec3 n = r.unit_sphere() * .27f;
                n[i] += sign;
                cuts.emplace_back(n, r.range(.66f, .92f));
            }
        for (int i = 0; i < chips; ++i) {
            Vec3 n = r.unit_sphere();
            cuts.emplace_back(n, r.range(.72f, 1.02f));
        }
    }
    float operator()(Vec3 p) const {
        float d = -10, k = 0;
        for (auto& c : cuts) {
            float face = c.distance(p);
            k += 5.3f;
            if (face > d - .4f) d = smax(d, face + warp * fbm((p + offset) * 1.6f + Vec3{k, 0, -k}, 3), round);
        }
        return d + .22f * warp * gradient_noise((p + offset) * 7);
    }
    Mesh mesh(float h) const { return contour(*this, {Vec3(-1.35f), Vec3(1.35f)}, h, .12f, 20); }
};

// Lower a transformed clast until a tenth of its underside is bedded in the
// relief. Walls beside the resting place push nothing up.
void settle(Relief& relief, const Mesh& m, Mat4& xf, float bedded = .1f) {
    std::vector<float> gaps;
    float wall = relief.at({xf.m[3], xf.m[7], 0}) + length(Vec3{xf.m[0], xf.m[4], xf.m[8]});
    size_t step = std::max<size_t>(1, m.positions.size() / 260);
    for (size_t i = 0; i < m.positions.size(); i += step) {
        if (xf.transform_vector(m.normals[i]).z > -.1f) continue;
        Vec3 p = xf.transform_point(m.positions[i]);
        float floor = relief.at(p);
        if (floor < wall) gaps.push_back(floor - p.z);
    }
    if (gaps.empty()) return;
    auto rank = gaps.begin() + size_t(bedded * (gaps.size() - 1));
    std::nth_element(gaps.begin(), rank, gaps.end(), std::greater<>());
    xf.m[11] += *rank;
}

// Height field over a rectangle, facing up.
template <class Height, class Color>
Mesh sheet(Vec2 lo, Vec2 hi, float pitch, const Height& height, const Color& color) {
    int nx = std::ceil((hi.x - lo.x) / pitch), ny = std::ceil((hi.y - lo.y) / pitch);
    Mesh m;
    m.positions.reserve(size_t(nx + 1) * (ny + 1));
    m.indices.reserve(size_t(6) * nx * ny);
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            Vec3 p{lo.x + i * pitch, lo.y + j * pitch, 0};
            p.z = height(p);
            uint32_t k = m.positions.size();
            m.positions.push_back(p);
            if (i && j) {
                uint32_t a = k - nx - 2, b = k - nx - 1, d = k - 1;
                if ((i + j) % 2)
                    m.indices.insert(m.indices.end(), {a, b, k, a, k, d});
                else
                    m.indices.insert(m.indices.end(), {a, b, d, b, k, d});
            }
        }
    geom_ops::compute_normals(m);
    m.vertex_albedo.reserve(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); ++i) m.vertex_albedo.push_back(color(m.positions[i], m.normals[i]));
    return m;
}

// Bunchgrass: arching basal blades around a thatch of last year's growth,
// with a few seed culms standing clear of the crown.
Prototype bunchgrass(Seed key, int blades, float height, float green, MaterialId live, MaterialId dry, PartId part) {
    Prototype p;
    p.name = "Bunchgrass";
    CurveSet fresh, cured;
    fresh.material = live;
    cured.material = dry;
    fresh.part = cured.part = part;
    for (int j = 0; j < blades; ++j) {
        Rng r(key.child("blade", j));
        Vec2 v = r.disk();
        Vec3 dir{v.x, v.y, 0};
        Vec3 root = dir * (.13f * height);
        float h = height * r.range(.42f, 1.f);
        float w = r.range(.0009f, .0022f);
        float arch = dot(v, v) * r.range(.5f, 1.3f);
        float bend = r.range(.25f, .8f);
        auto blade = [&](float t) {
            return root + up * (h * (t - .55f * arch * t * t * t)) + (dir + Vec3{.12f, .05f, 0}) * (h * bend * t * t);
        };
        bool living = r.chance(green * (1 - .4f * arch));
        float tint = r.range(-.95f, .9f);
        (living ? fresh : cured)
            .add_strand({root - up * .02f, blade(.35f), blade(.7f), blade(1)}, {w, .92f * w, .6f * w, .0001f}, tint);
        if (j % 11) continue;
        float tall = height * r.range(1.05f, 1.4f);
        Vec3 tip = root + dir * (.3f * tall) + up * tall;
        cured.add_strand({root, lerp(root, tip, .5f) + up * (.05f * tall), tip, tip + up * (.05f * tall) + dir * .02f,
                          tip + up * (.09f * tall) + dir * .035f},
                         {.0011f, .0009f, .0008f, .0032f, .0002f}, tint);
    }
    if (!fresh.empty()) p.curves.push_back(std::move(fresh));
    if (!cured.empty()) p.curves.push_back(std::move(cured));
    return p;
}

// Cooling-contraction columns: a jittered hexagonal lattice whose Voronoi
// cells are the prism sections, extruded along gently fanning axes.
struct Colonnade {
    struct Column {
        Vec2 center;
        float top = -9;
        Vec3 crown;          // Slope of the broken top (xy) and its dish (z)
        float phase, joint;  // Cross-joint origin and spacing
        std::vector<Vec3> sides;
        uint32_t id;
    };
    Seed seed;
    float width, height, depth, weathering, girth;
    Vec3 offset;
    std::vector<Column> columns;
    int bx, by;
    Vec2 lo;
    std::vector<std::vector<uint32_t>> buckets;

    Colonnade(Seed key, float w, float h, float wear, float diameter)
        : seed(key), width(w), height(h), depth(std::clamp(.62f * h, 3.f, .75f * w)), weathering(wear), girth(diameter) {
        offset = Rng(seed.child("flow")).unit_sphere() * 47;
        float s = girth, row = s * .866f;
        int nx = int(.5f * width / s) + 5, ny = int(.7f * depth / row) + 5;
        for (int j = -ny; j <= ny; ++j)
            for (int i = -nx; i <= nx; ++i) {
                Rng r(seed.child("column", (j + 512) * 1024 + i + 512));
                float a = r.uniform() * kTwoPi;
                float wander = s * .27f * std::sqrt(r.uniform());
                Column c;
                c.center = {(i + (j & 1 ? .5f : 0)) * s + wander * std::cos(a), j * row + wander * std::sin(a)};
                c.phase = r.range(0, 9);
                c.joint = r.range(.55f, 1.35f);
                float ax = r.range(-.16f, .16f);
                float ay = r.range(-.12f, .2f);
                c.crown = {ax, ay, r.range(-.09f, .12f)};
                c.id = columns.size();
                c.top = summit(c.center, r);
                columns.push_back(std::move(c));
            }
        for (auto& c : columns)
            for (auto& o : columns) {
                Vec2 v = o.center - c.center;
                float l = length(v);
                if (l < 1e-4f || l > 2.3f * s) continue;
                Vec2 n = v / l;
                c.sides.push_back({n.x, n.y, dot(n, (o.center + c.center) * .5f)});
            }
        lo = {-(nx + 1) * s, -(ny + 1) * row};
        bx = 2 * nx + 3;
        by = int(-2 * lo.y / s) + 2;
        buckets.resize(size_t(bx) * by);
        for (int j = 0; j < by; ++j)
            for (int i = 0; i < bx; ++i)
                for (auto& c : columns) {
                    Vec2 d = c.center - (lo + Vec2{i + .5f, j + .5f} * s);
                    if (length(d) < 1.95f * s) buckets[size_t(j) * bx + i].push_back(c.id);
                }
    }

    // Stepped skyline: high in the middle, quarried back at the ends, broken
    // down in clusters along the face, and descending in giant steps behind.
    float summit(Vec2 c, Rng& r) const {
        Vec3 q{c.x * .55f, c.y * .55f, 0};
        float u = 2 * c.x / width, front = .42f * depth + 1.9f * fbm(q * .55f + offset, 3) - .9f * u * u;
        float inset = front - c.y;
        float ends = .5f * width - std::abs(c.x) + .5f * fbm(q + offset * 1.3f, 2) - 1.3f * saturate(fbm(q * .7f - offset, 2) + .1f);
        float loss = r.uniform(), cluster = fbm(q * 1.25f - offset, 3);
        if (inset < 0 || ends < .1f || inset > .98f * depth + 2.2f * cluster) return -9;
        float ridge = 1 - .30f * smoothstep(.35f, 1, std::abs(u + .12f)) - .10f * smoothstep(-.4f, 1, u) + .16f * fbm(q * .5f + offset, 2);
        float h = ridge;
        // Front ranks topple first. Survivors stand proud of the stumps.
        float exposed = smoothstep(1.9f * girth, 0, inset);
        h *= 1 - exposed * smoothstep(-.12f, .42f, cluster + .55f * (loss - .5f)) * r.range(.35f, .92f);
        h *= lerpf(1, r.range(.3f, .85f), smoothstep(1.5f, .2f, ends));
        float back = smoothstep(.40f * depth, 1.02f * depth, inset + 2.4f * cluster);
        h *= 1 - .84f * back;
        // Columns part at cross joints, so neighbors differ by whole lifts.
        float step = .034f + .045f * back;
        h = (std::floor(h / step) + r.range(.0f, .55f)) * step;
        return h < .035f ? -9 : h * height;
    }

    Vec2 section(Vec3 p) const {
        float fan = .035f + .15f * p.x / width;
        return {p.x - fan * p.z - .0028f * p.z * p.z, p.y + .075f * p.z + .03f * std::sin(.45f * p.z + .2f * p.x)};
    }

    struct Hit {
        float d = 10;
        uint32_t column = 0;
        float joint = 1; // Distance to the nearest cross joint
        int lift = 0;
    };
    Hit query(Vec3 p) const {
        Vec2 c = section(p);
        int i = std::clamp(int((c.x - lo.x) / girth), 0, bx - 1), j = std::clamp(int((c.y - lo.y) / girth), 0, by - 1);
        Vec3 q = p + offset;
        float wobble = .012f * gradient_noise(q * 2.3f);
        struct Near {
            float side, roof;
            uint32_t id;
        };
        std::array<Near, 24> near;
        size_t count = 0;
        float exterior = 9;
        for (uint32_t id : buckets[size_t(j) * bx + i]) {
            const auto& col = columns[id];
            float side = -10;
            for (auto& s : col.sides) side = std::max(side, s.x * c.x + s.y * c.y - s.z);
            side += wobble;
            Vec2 v = c - col.center;
            float r2 = dot(v, v) / (girth * girth);
            float roof = p.z - col.top - col.crown.x * v.x - col.crown.y * v.y + col.crown.z * (1 - 3 * r2) * girth;
            // Open space above a broken neighbor weathers this column's flank.
            exterior = std::min(exterior, std::max(side, -roof));
            if (side < 1.1f * girth && count < near.size()) near[count++] = {side, roof, id};
        }
        Hit hit;
        float erosion = saturate(1 - exterior / (.26f * girth));
        for (size_t k = 0; k < count; ++k) {
            const auto& col = columns[near[k].id];
            if (col.top < -8) continue;
            float along = (p.z + .06f * gradient_noise(q * 1.7f) + col.crown.x * (c.x - col.center.x)) / col.joint + col.phase;
            float lift = std::floor(along + .5f);
            float seam = std::abs(along - lift) * col.joint;
            float jog = hash_float(uint32_t(int(std::floor(along)) * 911 + int(col.id) * 7129));
            // Buried joints are welded shut, so only the open part of a joint is meshed.
            float gap = -.05f * (1 - erosion) + .038f * erosion * erosion + .034f * jog * jog * erosion;
            gap += erosion * (.012f + .05f * jog * jog) * smoothstep(.055f, .004f, seam);
            float d = smax(near[k].side + gap, near[k].roof, .02f + .025f * weathering);
            if (d < hit.d) hit = {d, near[k].id, seam, int(std::floor(along))};
        }
        return hit;
    }

    float operator()(Vec3 p) const {
        float d = query(p).d;
        if (std::abs(d) > .5f) return d;
        Vec3 q = p + offset;
        // Chisel marks: faint horizontal bands left as each joint advanced.
        float band = gradient_noise({q.x * .8f, q.y * .8f, q.z * 13});
        return d + .0075f * band + .034f * fbm(q * 2.7f, 4) + .012f * fbm(q * 12, 2);
    }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float vegetation;
    Colonnade rock;
    Vec2 reach;
    Margin contact;
    Relief relief;
    MaterialId basalt, grit, live, dry;
    PartId columns = out.register_part("Columnar basalt", "geology.bedrock");
    PartId prisms = out.register_part("Toppled column blocks", "geology.boulder");
    PartId scree = out.register_part("Basalt scree", "geology.talus");
    PartId soil = out.register_part("Scree fines", "terrain.soil");
    PartId grass = out.register_part("Crevice grass", "vegetation.grass");

    Site(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), vegetation(saturate(params.get_float("vegetation", .5f))),
          rock(key.child("flow"), clampf(params.get_float("width", 14), 4, 40), clampf(params.get_float("height", 9), 2, 24),
               state.weathering, clampf(params.get_float("column_diameter", .62f), .3f, 1.5f)),
          reach(.5f * rock.width + 3.2f, .5f * rock.depth + 4.4f),
          contact(reach * -1, reach, .06f, [&](Vec3 p) { return rock.query(p + up * .1f).d < 0; }),
          relief(reach * -1, reach, .04f) {
        auto& hint = out.terrain_hint;
        hint.slope_deg = -2.2f;
        hint.relief_amplitude = 0;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = .5f * rock.width;
        hint.grass_density = vegetation;
        hint.patch_radius = 3.2f * rock.width;
        hint.preferred_camera_dist = 1.75f * rock.width;
        hint.preferred_target_z = .45f * rock.height;

        auto m = out.custom_materials.get(mat_id(B::SierraGranite));
        m.name = "columnar_basalt";
        m.reflectance = Spectrum12::from_rgb_and_nir({.05f, .049f, .049f}, .066f);
        m.micro_detail = D::LimeMortar;
        m.bump_scale = 58;
        m.bump_strength = .75f;
        m.roughness = .79f;
        // Porous ground scatters the thin moisture film instead of glinting.
        m.coat_roughness = .8f;
        m.weathering_tint = {.075f, .058f, .043f};
        m.density_kg_m3 = 2940;
        basalt = out.custom_materials.register_material(m);
        auto fines = out.custom_materials.get(mat_id(B::SierraSoil));
        fines.name = "basaltic_fines";
        fines.coat_roughness = .95f;
        fines.reflectance = Spectrum12::from_rgb_and_nir({.063f, .05f, .038f}, .1f);
        fines.weathering_tint = {.05f, .038f, .027f};
        grit = out.custom_materials.register_material(fines);
        float summer = saturate(1 - 2.4f * std::abs(env.season - .42f));
        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        blade.name = "cliff_fescue";
        blade.reflectance = Spectrum12::from_rgb_and_nir(lerp({.13f, .115f, .045f}, {.058f, .095f, .024f}, summer), lerpf(.36f, .5f, summer));
        live = out.custom_materials.register_material(blade);
        blade.name = "cured_fescue";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.2f, .15f, .072f}, .32f);
        dry = out.custom_materials.register_material(blade);
    }

    float grade(Vec3 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    void cliff() {
        AABB box{{-.5f * rock.width - 1, -.62f * rock.depth - 1, -.3f}, {.5f * rock.width + 2.2f, .5f * rock.depth + 1, 1.12f * rock.height}};
        float h = .037f * std::sqrt(rock.width * rock.height / 126);
        Mesh m = contour(rock, box, h, .12f, 500);
        m.name = "Jointed colonnade";
        m.default_material = basalt;
        m.default_part = columns;
        out.meshes.push_back(std::move(m));
        out.bounds = geom_ops::compute_asset_bounds(out);
        relief.project(out.meshes[0]);
    }

    void bank() {
        Vec3 o = rock.offset;
        Vec3 earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance.to_linear_srgb();
        auto rim = [&](Vec3 p) { return std::max(std::abs(p.x) - reach.x, std::abs(p.y) - reach.y); };
        auto height = [&](Vec3 p) {
            float d = contact.at(p);
            float face = smoothstep(-1.5f, .8f, p.y);
            float cone = lerpf(.45f, 1.25f + .7f * fbm(p * .4f + o, 2), face) * rock.height / 9;
            float run = lerpf(1.3f, 2.2f, face) + 1.1f * fbm(p * .5f - o, 3);
            float pile = cone * std::exp(-d * d / (run * run)) * (1 + .5f * fbm(p * 1.1f + o, 3));
            float rough = .10f * fbm(p * .7f - o, 4) + .012f * gradient_noise(p * 6 + o);
            return grade(p) - .04f + smoothstep(0, -1.6f, rim(p)) * (.07f + pile + rough);
        };
        auto color = [&](Vec3 p, Vec3) {
            float d = contact.at(p), patch = fbm(p * .8f + o, 4), grain = fbm(p * 8 + o, 3);
            Vec3 c = lerp({.06f, .047f, .036f}, {.088f, .068f, .048f}, saturate(.5f + 1.7f * patch));
            c = lerp(c, {.115f, .06f, .033f}, .4f * smoothstep(.05f, .3f, fbm(p * 1.4f - o, 3)));
            c = lerp(c, earth, smoothstep(.6f, 3.4f, d + 4.5f * patch));
            c = lerp(c, earth, smoothstep(-1.4f, -.1f, rim(p) + patch)) * (1 + .55f * grain);
            return Vec4(c, 1.25f * c.x + .02f);
        };
        Mesh m = sheet(reach * -1, reach, .085f, height, color);
        m.name = "Scree bank";
        m.default_material = grit;
        m.default_part = soil;
        relief.project(m);
        out.meshes.push_back(std::move(m));
    }

    void patina() {
        auto& m = out.meshes[0];
        Vec3 o = rock.offset;
        float age = env.weathering, alive = 1 - env.burn_severity;
        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i], q = p + o;
            auto& a = m.attrs[i];
            auto hit = rock.query(p - n * .03f);
            Rng tone(seed.child("tone", hit.column));
            float shaft = tone.range(.78f, 1.25f);
            float rusty = tone.uniform();
            Rng part(seed.child("lift", hit.column * 64 + uint32_t(hit.lift + 32)));
            float lift = part.range(.84f, 1.18f);
            float stain = part.uniform();
            float grain = fbm(q * 10, 3), broad = fbm(q * .6f, 3), band = gradient_noise({q.x, q.y, q.z * 13});
            float edge = saturate(2 * a.curvature) * a.ao, hollow = saturate(-1.5f * a.curvature) + .8f * (1 - a.ao);
            float value = shaft * lift * (1 + .5f * grain + .3f * broad + .13f * band + .5f * edge);
            Vec3 c = Vec3{.047f, .0462f, .0462f} * std::max(.3f, value);
            float ir = 1.25f * c.x;
            // Iron oxide creeps in from the joints across individual lifts.
            float rust = smoothstep(.02f, .34f, fbm(q * Vec3{1.6f, 1.6f, .8f}, 4) + .30f * (stain - .62f) + .22f * (rusty - .5f) +
                                                    .22f * smoothstep(.16f, .02f, hit.joint) + .12f * hollow);
            rust *= .3f + .8f * age;
            Vec3 oxide = lerp({.085f, .041f, .021f}, {.15f, .073f, .031f}, saturate(.5f + 1.8f * grain));
            c = lerp(c, oxide * (1 - .35f * hollow), saturate(.78f * rust));
            ir = lerpf(ir, .21f, .7f * saturate(rust));
            // Broken crowns are paler, dusted and grey with crustose lichen.
            float flat = smoothstep(.45f, .85f, n.z);
            c = lerp(c, Vec3{.088f, .083f, .072f} * (1 + .7f * grain), .6f * flat);
            float light = a.sky_exposure * smoothstep(-.05f, .5f, n.z + .22f) * alive;
            float crust = smoothstep(.06f, .16f, fbm(q * 3.4f + Vec3(9), 4) + .25f * gradient_noise(q * 19) + .13f * light - .06f) * light;
            c = lerp(c, Vec3{.165f, .172f, .125f} * (1 + .5f * grain), .62f * crust * age);
            ir = lerpf(ir, .36f, .6f * crust * age);
            // Seepage blackens the sheltered joints.
            c *= 1 - .45f * saturate(hollow);
            c *= 1 - .3f * smoothstep(.06f, .3f, fbm(q * Vec3{3, 3, .25f}, 3)) * (1 - std::abs(n.z)) * (.4f + env.moisture);
            m.vertex_albedo.emplace_back(vmax(c, Vec3(.008f)), std::max(ir, .02f));
            a.color_jitter = clampf(1.4f * grain, -1, 1);
            a.height_above_ground = 2;
        }
    }

    void rubble() {
        constexpr int large = 12, small = 7;
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < large + small; ++i) {
            Seed key = seed.child("clast", i);
            bool big = i < large;
            Prototype p;
            Shard shard(key, big ? .07f : .04f, big ? .10f : .08f, big ? 3 : 5);
            if (i < 8) {
                // A drum of one column, snapped at its cross joints.
                Rng r(key.child("drum"));
                int sides = r.range_int(5, 6);
                float length = r.range(.55f, .98f);
                shard.cuts.clear();
                for (int k = 0; k < sides; ++k) {
                    float a = kTwoPi * (k + r.range(-.16f, .16f)) / sides;
                    shard.cuts.emplace_back(radial(a), r.range(.52f, .66f));
                }
                for (float sign : {-1.f, 1.f}) {
                    Vec3 cap = r.unit_sphere() * .25f + up * sign;
                    shard.cuts.emplace_back(cap, length);
                }
                Vec3 chip = r.unit_sphere();
                shard.cuts.emplace_back(chip, .72f);
            }
            p.name = i < 8 ? "Column drum" : big ? "Joint block" : "Basalt chip";
            Mesh m = shard.mesh(big ? .075f : .3f);
            m.default_material = basalt;
            m.default_part = big ? prisms : scree;
            Vec3 o = Rng(key.child("tone")).unit_sphere() * 9;
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3 v = m.positions[j];
                float grain = fbm(v * 5 + o, 3);
                Vec3 c = Vec3{.051f, .05f, .0495f} * (1 + .7f * grain);
                float rust = smoothstep(.0f, .28f, fbm(v * 1.6f - o, 3)) * (.3f + .7f * env.weathering);
                c = lerp(c, {.115f, .057f, .028f}, .7f * rust);
                float crust = smoothstep(.06f, .2f, fbm(v * 2.7f + o * 2, 3)) * smoothstep(0, .6f, m.normals[j].z);
                c = lerp(c, {.2f, .205f, .155f}, .55f * crust * env.weathering);
                m.vertex_albedo.emplace_back(c, 1.3f * c.x);
            }
            p.meshes.push_back(std::move(m));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        auto place = [&](int variant, Vec3 at, Vec3 scale, Rng& r, bool record) {
            float yaw = r.uniform() * kTwoPi;
            float pitch = r.range(-.6f, .6f);
            float roll = r.range(-.6f, .6f);
            // Drums come to rest on a flank.
            if (variant < 8 && r.chance(.8f)) pitch += kHalfPi;
            Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) *
                      Mat4::scale(scale);
            const Mesh& m = out.prototypes[first + variant].meshes[0];
            settle(relief, m, xf, r.range(.2f, .5f));
            if (record) relief.project(m, xf);
            InstanceState st;
            float tone = r.range(.7f, 1.35f);
            float warm = r.range(.9f, 1.04f);
            st.tint_scale = Vec3{tone, tone * lerpf(1, warm, .5f), tone * warm};
            st.nir_scale = tone;
            out.instances[first + variant].add(xf, st);
        };
        auto spot = [&](Rng& r) {
            float x = r.range(-reach.x, reach.x);
            float y = r.range(-reach.y, reach.y);
            return Vec3{x, y, 0} * .97f;
        };
        int blocks = 0, stones = 0;
        for (int i = 0; i < 30000 && blocks < 210; ++i) {
            Rng r(seed.child("block", i));
            Vec3 p = spot(r);
            float d = contact.at(p), radius = rock.girth * r.range(.36f, .78f);
            float face = smoothstep(-1.5f, 1, p.y);
            if (d < .55f * radius || !r.chance((.32f + .68f * face) * smoothstep(3.6f, .2f, d))) continue;
            if (relief.at(p) > grade(p) + 2.1f * rock.height / 9) continue;
            float wide = r.range(.85f, 1.1f);
            place(r.range_int(0, large - 1), p, Vec3{1, wide, 1} * radius, r, true);
            ++blocks;
        }
        for (int i = 0; i < 60000 && stones < 1700; ++i) {
            Rng r(seed.child("stone", i));
            Vec3 p = spot(r);
            float d = contact.at(p), face = smoothstep(-1.5f, 1, p.y);
            if (d < .06f || !r.chance((.5f + .5f * face) * std::exp(-.62f * d) + .006f)) continue;
            if (relief.at(p) > grade(p) + 2.4f * rock.height / 9) continue;
            float u = r.uniform(), radius = .06f + .2f * u * u;
            float wide = r.range(.7f, 1);
            float thick = r.range(.5f, 1);
            place(r.range_int(4, large - 1), p, Vec3{1, wide, thick} * radius, r, true);
            ++stones;
        }
        for (int i = 0; i < 36000; ++i) {
            Rng r(seed.child("chip", i));
            Vec3 p = spot(r);
            float d = contact.at(p), patch = fbm(p * .8f + rock.offset, 3);
            if (d < .03f || !r.chance(saturate(std::exp(-.5f * d) + .04f + .6f * patch))) continue;
            if (relief.at(p) > grade(p) + 2.2f * rock.height / 9) continue;
            float u = r.uniform(), radius = .012f + .055f * u * u * u;
            float wide = r.range(.6f, 1);
            float thick = r.range(.4f, .85f);
            place(large + r.range_int(0, small - 1), p, Vec3{1, wide, thick} * radius, r, false);
        }
    }

    void ledgeGrass() {
        uint32_t first = out.instances.size();
        float summer = saturate(1 - 2.4f * std::abs(env.season - .42f));
        for (int i = 0; i < 8; ++i) {
            auto p = bunchgrass(seed.child("tussock", i), 90, .2f + .03f * i, lerpf(.15f, 1.2f, summer), live, dry, grass);
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        for (int i = 0; i < 56000; ++i) {
            Rng r(seed.child("plant", i));
            float x = r.range(-1.5f, 1.5f) * reach.x;
            float y = r.range(-1.5f, 1.5f) * reach.y;
            Vec3 p{x, y, 0};
            bool inside = std::abs(x) < reach.x - .1f && std::abs(y) < reach.y - .1f;
            float base = grade(p), d = inside ? contact.at(p) : 9, z = inside ? relief.at(p) : base;
            float patch = fbm(p * .6f - rock.offset, 3);
            // Soil collects on the stepped crowns as well as beyond the scree.
            bool ledge = d < .02f;
            float chance = ledge ? .10f : saturate(.5f + 1.5f * patch) * smoothstep(.5f, 2.6f, d);
            if (!r.chance(vegetation * chance) || z < base - .5f) continue;
            if (inside && relief.slope(p, .07f) > (ledge ? .45f : .7f)) continue;
            float outer = std::max(std::abs(x) / reach.x, std::abs(y) / reach.y);
            if (!r.chance(smoothstep(1.55f, .75f, outer)) || r.chance(.93f * env.burn_severity)) continue;
            float size = r.range(.5f, 1.2f) * (ledge ? .75f : 1);
            float yaw = r.uniform() * kTwoPi;
            p.z = z - .015f;
            InstanceState st;
            st.tint_scale = Vec3{1, .95f, .84f} * r.range(.65f, 1.1f);
            out.instances[first + r.range_int(0, 7)].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, size * (1 - .5f * env.snow_load)}), st);
        }
    }

    void generate() {
        cliff();
        bank();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .7f;
        geom_ops::populate_surface_attrs(out, bake);
        // Sheltered fines are dry dust. Leave wetting to the rain state.
        for (auto& a : out.meshes[1].attrs) {
            a.height_above_ground = 2;
            a.drip_factor = 0;
        }
        patina();
        rubble();
        ledgeGrass();
        out.estimated_mass_kg = 2940 * .5 * rock.width * rock.height * rock.depth;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) geom_ops::ensure_attrs(m);
        std::erase_if(out.instances, [](auto& g) { return g.transforms.empty(); });
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "columnar_basalt_cliff_face";
    out.category = "geology.rock";
    Site(out, seed, params, env).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("columnar_basalt_cliff_face", "geology.rock",
                    "Columnar basalt cliff with stepped cross-jointed crowns, iron staining and prismatic scree", generate)
