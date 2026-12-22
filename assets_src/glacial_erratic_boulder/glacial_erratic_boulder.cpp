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

// Plucked granodiorite block. The faces are named joint planes in the frame
// of the block's center, stoss side toward -x, plucked lee faces toward +y.
struct Boulder {
    Seed seed;
    Vec3 size, center, offset;
    std::vector<Plane> faces;
    struct Spall {
        Vec3 corner;
        std::array<Vec3, 3> walls;
    };
    std::vector<Spall> spalls;
    struct Crack {
        Plane plane;
        Vec3 slip;
        float width, reach, phase;
    };
    std::vector<Crack> cracks;
    float weathering;

    Boulder(Seed key, Vec3 half, float wear) : seed(key), size(half), weathering(wear) {
        Rng r(seed.child("block"));
        offset = r.unit_sphere() * 37;
        center = {0, 0, half.z - .1f};
        struct Face {
            float x, y, z, d;
        };
        // Offsets are fractions of the half extents along each normal.
        constexpr Face joints[] = {
            {.10f, 1, -.10f, .90f},   {-.86f, .62f, .16f, 1.06f},  {1, .30f, -.16f, .93f},   {-1, -.24f, .24f, .93f},
            {.16f, -1, .20f, .92f},   {.84f, -.66f, .14f, 1.05f},  {.14f, .13f, 1, .93f},    {-.62f, .16f, .86f, .99f},
            {.66f, .42f, .74f, 1.10f}, {.04f, -.70f, .76f, 1.02f}, {.08f, .72f, -.82f, .97f}, {.76f, .12f, -.80f, 1.02f},
            {-.74f, .26f, -.76f, 1.04f}, {0, -.78f, -.72f, 1.06f}, {-.30f, .84f, .62f, 1.12f}, {0, 0, -1, 1.12f}};
        for (auto& j : joints) {
            Vec3 tilt = r.unit_sphere() * .07f;
            float d = j.d * r.range(.965f, 1.035f);
            Vec3 n = normalize(Vec3{j.x, j.y, j.z} + tilt);
            faces.emplace_back(n, d * length(n * size));
        }

        // Blocks bounded by the regional joint set popped off along the
        // arrises, leaving stepped re-entrant corners.
        Vec3 strike = normalize(Vec3{.95f, .28f, .06f}), dip = normalize(cross(Vec3{.12f, -.16f, 1}, strike));
        Vec3 sheeting = cross(strike, dip);
        for (int i = 0; i < 10; ++i) {
            Rng g(seed.child("scar", i));
            Vec3 ray = g.unit_sphere();
            ray = normalize(Vec3{ray.x, ray.y, std::abs(ray.z) * .8f - .12f});
            float t = 0;
            for (int k = 0; k < 24; ++k) t -= envelope(ray * t);
            Spall s;
            float bite = g.uniform();
            s.corner = ray * (t - .07f - .26f * bite * bite);
            int k = 0;
            for (Vec3 axis : {strike, dip, sheeting}) {
                Vec3 n = axis * (dot(axis, ray) < 0 ? -1.f : 1.f) + g.unit_sphere() * .24f + ray * .62f;
                s.walls[k++] = normalize(n);
            }
            // The wall facing most nearly along strike closes the scar farther out.
            float along = g.range(.1f, .8f);
            s.corner -= s.walls[i % 3] * along;
            spalls.push_back(s);
        }
        cracks.push_back({Plane({.93f, .34f, .14f}, .62f * size.x * .55f), {.05f, .045f, -.035f}, .022f, .95f, 3});
        cracks.push_back({Plane({-.22f, .20f, .95f}, .16f * size.z), {}, .015f, .34f, 11});
        cracks.push_back({Plane({.95f, -.12f, -.28f}, -.46f * size.x), {}, .014f, .3f, 19});
        cracks.push_back({Plane({.31f, .10f, .94f}, .56f * size.z), {}, .012f, .3f, 29});
    }

    float envelope(Vec3 p) const {
        float d = -10;
        for (auto& f : faces) d = std::max(d, f.distance(p));
        return d;
    }

    float operator()(Vec3 world) const {
        Vec3 p = world - center;
        // Frost heave leaves each side of an open joint slightly out of register.
        float open = -10;
        std::array<float, 4> gap{};
        for (size_t i = 0; i < cracks.size(); ++i) {
            auto& c = cracks[i];
            gap[i] = c.plane.distance(p) + .17f * fbm(p * .9f + offset + Vec3(c.phase), 4) +
                     .016f * gradient_noise(p * 7 + offset);
            if (gap[i] > 0) p -= c.slip;
        }
        Vec3 q = p + offset;
        float d = -10, k = 0;
        // Arrises are bruised unevenly: long crisp runs broken by blunt, crushed stretches.
        float arris = .035f + (.10f + .10f * weathering) * smoothstep(-.12f, .38f, fbm(q * 1.7f, 3));
        float hull = envelope(p);
        if (hull > .8f) return hull;
        for (auto& f : faces) {
            k += 7.7f;
            float face = f.distance(p);
            // Beyond the reach of the swell and the arris rounding.
            if (face < hull - .45f) continue;
            // Joint faces carry a long swell and a few hackle steps each.
            float swell = .085f * fbm(q * .62f + Vec3{k, -k, 0}, 2);
            float hackle = .035f * smoothstep(-.06f, .06f, gradient_noise(q * Vec3{.9f, .9f, 1.6f} + Vec3{0, k, k}));
            d = smax(d, face + swell - hackle, arris);
        }
        for (auto& s : spalls) {
            Vec3 v = p - s.corner;
            float scar = std::min({dot(s.walls[0], v), dot(s.walls[1], v), dot(s.walls[2], v)});
            if (scar < d - .2f) continue;
            scar = 10;
            for (int i = 0; i < 3; ++i)
                scar = std::min(scar, dot(s.walls[i], v) + .03f * fbm(q * 1.9f + Vec3(3.f * i), 3));
            d = smax(d, scar, .6f * arris + .02f);
        }
        d += .034f * fbm(q * 2.6f, 4) + .017f * fbm(q * 9, 3);
        // Exfoliation flakes stop at low irregular risers.
        d += .016f * smoothstep(-.02f, .025f, fbm(q * Vec3{1.5f, 1.5f, 2.1f} - Vec3(9), 4));
        for (size_t i = 0; i < cracks.size(); ++i) {
            auto& c = cracks[i];
            float run = smoothstep(-.10f, .16f, fbm(q * .55f + Vec3(c.phase), 2) + (i ? .02f : .3f));
            float width = c.width * run * smoothstep(-c.reach, -.04f, d) + .04f * run * smoothstep(-.07f, .02f, d);
            open = std::max(open, width - std::abs(gap[i]));
        }
        return smax(d, open, .02f);
    }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float meadow;
    Boulder rock;
    Relief relief;
    float reach;
    Margin contact;
    MaterialId granite, gravel, cobble, crust, live, dry, forb;
    PartId block = out.register_part("Glacial erratic", "geology.boulder");
    PartId lodged = out.register_part("Basal cobbles", "geology.talus");
    PartId till = out.register_part("Till and grus", "terrain.soil");
    PartId lichen = out.register_part("Crustose lichen", "vegetation.lichen");
    PartId grass = out.register_part("Alpine bunchgrass", "vegetation.grass");
    PartId cushion = out.register_part("Alpine forbs", "vegetation.forb");

    static Vec3 extents(const AssetParams& p) {
        Vec3 v{p.get_float("length", 6.5f), p.get_float("width", 5.f), p.get_float("height", 4.2f)};
        return clamp(v * p.get_float("scale", 1), 1.2f, 14) * .5f;
    }

    Site(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), meadow(saturate(params.get_float("vegetation", .7f))),
          rock(key.child("boulder"), extents(params), state.weathering),
          relief(Vec2(-2.5f * rock.size.x), Vec2(2.5f * rock.size.x), .035f), reach(2.45f * rock.size.x),
          contact(Vec2(-reach), Vec2(reach), .05f, [&](Vec3 p) { return rock(p + up * (.04f * p.x + .06f)) < 0; }) {
        auto& hint = out.terrain_hint;
        hint.slope_deg = 2.4f;
        hint.relief_amplitude = 0;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = 1.5f * rock.size.x;
        hint.grass_density = .8f * meadow;
        hint.patch_radius = 7 * rock.size.x;
        hint.preferred_camera_dist = 4.6f * rock.size.x;
        hint.preferred_target_z = .92f * rock.size.z;
        materials();
    }

    MaterialId mineral(const char* name, Vec3 rgb, float nir, D detail, float scale, float bump, float rough) {
        auto m = out.custom_materials.get(mat_id(B::SierraGranite));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = detail;
        m.bump_scale = scale;
        m.bump_strength = bump;
        m.roughness = rough;
        // Porous ground scatters the thin moisture film instead of glinting.
        m.coat_roughness = .9f;
        m.weathering_tint = rgb * Vec3{.42f, .38f, .33f};
        return out.custom_materials.register_material(m);
    }

    void materials() {
        granite = mineral("erratic_granodiorite", {.29f, .272f, .246f}, .31f, D::GraniteMineral, 95, .95f, .86f);
        cobble = mineral("till_cobble", {.24f, .222f, .197f}, .27f, D::GraniteMineral, 150, .35f, .82f);
        gravel = mineral("alpine_till", {.118f, .088f, .058f}, .17f, D::SoilGravel, 46, .5f, .93f);
        crust = mineral("crustose_lichen", {.4f, .3f, .06f}, .41f, D::LimeMortar, 260, .5f, .95f);
        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        // Alpine turf greens in early summer and has cured by autumn.
        float summer = saturate(1 - 2.6f * std::abs(env.season - .44f));
        blade.name = "alpine_sedge";
        blade.reflectance = Spectrum12::from_rgb_and_nir(
            lerp({.15f, .125f, .046f}, {.05f, .092f, .022f}, summer), lerpf(.38f, .5f, summer));
        live = out.custom_materials.register_material(blade);
        blade.name = "alpine_forb_leaf";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.05f, .083f, .024f}, .5f);
        forb = out.custom_materials.register_material(blade);
        blade.name = "cured_sedge";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.185f, .135f, .062f}, .31f);
        dry = out.custom_materials.register_material(blade);
    }

    float grade(Vec3 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    void boulder() {
        AABB box{{-1.35f * rock.size.x, -1.4f * rock.size.y, -.42f},
                 {1.35f * rock.size.x, 1.4f * rock.size.y, 2.25f * rock.size.z}};
        float h = .0245f * std::cbrt(rock.size.x * rock.size.y * rock.size.z / 17.f);
        Mesh m = contour(rock, box, h, .3f, 400);
        m.name = "Plucked granodiorite block";
        m.default_material = granite;
        m.default_part = block;
        out.meshes.push_back(std::move(m));
        out.bounds = geom_ops::compute_asset_bounds(out);
        relief.project(out.meshes[0]);
    }

    // Till banked against the contact, hollowed by drip and wind scour under
    // the overhang, and running out into meadow turf.
    void soil() {
        Vec3 o = rock.offset;
        auto height = [&](Vec3 p) {
            float d = contact.at(p);
            float bank = .15f * std::exp(-d * 1.9f) * (1 + 1.5f * fbm(p * .9f + o, 3));
            float edge = smoothstep(reach, .62f * reach, length(p));
            float rough = .05f * fbm(p * .8f + o, 4) + .011f * gradient_noise(p * 6 + o) + .006f * gradient_noise(p * 17);
            return grade(p) - .035f + edge * (.05f + bank + rough);
        };
        auto earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance;
        auto color = [&](Vec3 p, Vec3) {
            float d = contact.at(p);
            float turf = fbm(p * .7f + o, 3) + .4f * gradient_noise(p * 2.9f);
            Vec3 grus{.185f, .156f, .122f}, humus{.05f, .036f, .023f};
            Vec3 c = lerp(earth.to_linear_srgb(), grus, smoothstep(.02f, .36f, -turf + .5f * std::exp(-d)));
            c = lerp(c, humus, .7f * smoothstep(.0f, .3f, turf) * smoothstep(.1f, .6f, d));
            c = lerp(earth.to_linear_srgb(), c, smoothstep(reach, .6f * reach, length(p) + turf));
            c *= 1 + .7f * fbm(p * 9 + o, 3);
            return Vec4(c, 1.22f * c.x + .035f);
        };
        Mesh m = sheet(Vec2(-reach), Vec2(reach), .07f, height, color);
        m.name = "Till and meadow soil";
        m.default_material = gravel;
        m.default_part = till;
        relief.project(m);
        out.meshes.push_back(std::move(m));
    }

    void stain() {
        auto& m = out.meshes[0];
        Vec3 o = rock.offset;
        float age = env.weathering, wet = env.moisture, alive = 1 - env.burn_severity;
        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i], q = p + o;
            auto& a = m.attrs[i];
            float ground = std::max(0.f, p.z - grade(p));
            float grain = fbm(q * 9, 3), broad = fbm(q * .8f, 3), speck = gradient_noise(q * 31);
            float arris = saturate(2.2f * a.curvature) * a.ao;
            float hollow = saturate(-1.7f * a.curvature) + .6f * (1 - a.ao);
            float value = 1 + .34f * grain + .2f * broad + .26f * speck + .3f * arris - .5f * saturate(hollow);
            Vec3 c = Vec3{.30f, .28f, .252f} * std::max(.2f, value);
            // Iron released along sheltered joints stains the feldspar buff.
            c = lerp(c, c * Vec3{1.2f, .93f, .66f}, saturate(.55f + 1.9f * broad + .5f * hollow) * (.35f + .6f * age));
            float ir = 1.08f * c.x + .01f;
            // Runoff feeds dark cyanobacterial tapestry below the shoulders.
            float wall = 1 - std::abs(n.z);
            float streak = fbm(q * Vec3{3.7f, 3.7f, .32f}, 4) + .25f * gradient_noise(q * Vec3{19, 19, 1.1f});
            float tapestry = smoothstep(.02f, .33f, streak + .16f * a.drip_factor - .1f) * wall * a.sky_exposure * 1.7f;
            tapestry = saturate(tapestry * (.3f + .8f * age));
            c = lerp(c, Vec3{.062f, .058f, .052f} * (1 + .6f * grain), .72f * tapestry);
            // Splash line and permanently shaded undercut.
            float base = smoothstep(.62f, .03f, ground + .35f * grain) * (.55f + .4f * wet);
            float under = smoothstep(-.1f, -.7f, n.z) * (1 - .6f * a.sky_exposure);
            c = lerp(c, Vec3{.082f, .068f, .05f} * (1 + .5f * grain), saturate(base + .45f * under));
            ir = lerpf(ir, .11f, saturate(.7f * tapestry + base));
            // Grey-green and black foliose cover on the sunlit upper faces.
            float light = saturate(1.25f * a.sky_exposure) * smoothstep(-.1f, .45f, n.z) * alive;
            float rim = fbm(q * 3.1f + Vec3(8), 4) + .3f * gradient_noise(q * 21);
            float pale = smoothstep(.03f, .13f, rim + .16f * light - .1f) * light;
            c = lerp(c, Vec3{.30f, .32f, .245f} * (1 + .5f * speck), .62f * pale * age);
            ir = lerpf(ir, .4f, .55f * pale * age);
            float black = smoothstep(.17f, .24f, fbm(q * 4.4f - Vec3(5), 4) + .2f * gradient_noise(q * 25)) * light;
            c = lerp(c, Vec3{.052f, .05f, .044f}, .7f * black);
            m.vertex_albedo.emplace_back(vmax(c, Vec3(.012f)), std::max(ir, .03f));
            // Damp shading is painted above, so keep the generic moss term off the dry faces.
            a.height_above_ground = 2;
            a.color_jitter = clampf(1.6f * grain, -1, 1);
            a.moisture = .25f * base;
            a.drip_factor *= .3f;
        }
    }

    // Thalli are thin lobed plaques draped on the actual fracture surface.
    void lichens() {
        float cover = saturate(1.4f * env.weathering + .25f * env.age) * (1 - env.burn_severity);
        const auto& host = out.meshes[0];
        Vec3 o = rock.offset;
        Mesh m;
        m.name = "Lichen thalli";
        m.default_material = crust;
        m.default_part = lichen;
        constexpr Vec4 pigments[] = {
            {.50f, .140f, .012f, .44f}, {.47f, .205f, .022f, .44f}, {.31f, .335f, .035f, .42f}, {.35f, .385f, .085f, .43f}};
        int target = int(2300 * cover), placed = 0;
        for (int i = 0; i < 40000 && placed < target; ++i) {
            Rng r(seed.child("thallus", i));
            size_t k = r.next_u64() % host.positions.size();
            Vec3 c = host.positions[k], n = host.normals[k];
            auto& a = host.attrs[k];
            if (a.ao < .55f || c.z < .5f) continue;
            float colony = fbm(c * .95f + o - Vec3(3), 3) + .4f * gradient_noise(c * 2.6f + o);
            float favor = smoothstep(-.15f, .55f, n.z) * smoothstep(.0f, .3f, colony + .06f) * smoothstep(.4f, 1.8f, c.z);
            float draw = r.uniform();
            if (draw > favor) continue;
            ++placed;
            // Neighboring thalli of a colony are usually the same species.
            float kind = gradient_noise(c * .85f - o) + r.range(-.12f, .12f);
            Vec4 pigment = pigments[(kind > 0 ? 0 : 2) + r.range_int(0, 1)];
            float skew = r.uniform();
            float radius = .006f + .125f * skew * skew * skew * skew;
            float shade = r.range(.72f, 1.15f);
            Basis frame = Basis::from_normal(n);
            auto drape = [&](Vec3 p, float lift) {
                for (int s = 0; s < 2; ++s) p -= n * clampf(rock(p), -.03f, .03f);
                return p + n * lift;
            };
            auto areole = [&](Vec3 mid, float size, float phase) {
                int spokes = std::clamp(int(size * 330), 6, 26), rings = size > .035f ? 2 : 1;
                uint32_t base = m.positions.size();
                auto add = [&](Vec3 p, float t) {
                    m.positions.push_back(p);
                    // Older centers grey and crumble while the margin stays bright.
                    float mottle = shade * clampf(1 + .9f * gradient_noise(p * 70) + .5f * gradient_noise(p * 24), .25f, 1.35f);
                    Vec3 col = lerp(pigment.xyz() * .74f + Vec3(.03f), pigment.xyz(), t) * mottle;
                    m.vertex_albedo.emplace_back(col, pigment.w);
                };
                add(drape(mid, .003f), 0);
                for (int j = 1; j <= rings; ++j)
                    for (int s = 0; s < spokes; ++s) {
                        float t = float(j) / rings;
                        Vec3 dir = radial(kTwoPi * s / spokes);
                        float lobe = fbm(dir * .8f + Vec3(phase), 2) + .22f * gradient_noise(dir * 17 + Vec3(phase));
                        add(drape(mid + frame.to_world(dir) * (size * (t + lobe * t * t)), j == rings ? -.004f : .003f), t);
                    }
                for (int s = 0; s < spokes; ++s) {
                    uint32_t s1 = (s + 1) % spokes;
                    m.indices.insert(m.indices.end(), {base, base + 1 + s, base + 1 + s1});
                    for (int j = 0; j + 1 < rings; ++j) {
                        uint32_t u = base + 1 + j * spokes, v = u + spokes;
                        m.indices.insert(m.indices.end(), {u + s, v + s, v + s1, u + s, v + s1, u + s1});
                    }
                }
            };
            // Thalli merge with their own offspring into ragged composite patches.
            int parts = radius > .025f ? r.range_int(5, 11) : r.range_int(1, 4);
            for (int k = 0; k < parts; ++k) {
                Vec2 v = r.disk() * (k ? 1.7f * radius : 0);
                float size = radius * (k ? r.range(.16f, .62f) : .8f);
                float phase = r.range(0, 100);
                areole(c + frame.to_world({v.x, v.y, 0}), size, phase);
            }
        }
        if (m.positions.empty()) return;
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (auto& a : m.attrs) a.height_above_ground = 2;
        out.meshes.push_back(std::move(m));
    }

    void clasts() {
        constexpr int large = 9, small = 7;
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < large + small; ++i) {
            Seed key = seed.child("clast", i);
            Prototype p;
            p.name = i < large ? "Till cobble" : "Grus chip";
            Mesh m = i < large ? Shard(key, .16f, .16f, 9).mesh(.085f) : Shard(key, .05f, .1f, 6).mesh(.3f);
            m.default_material = cobble;
            m.default_part = i < large ? lodged : till;
            Vec3 o = Rng(key.child("tone")).unit_sphere() * 9;
            for (Vec3 v : m.positions) {
                Vec3 c = Vec3{.125f, .114f, .098f} * (1 + .45f * fbm(v * 3 + o, 3));
                c = lerp(c, {.24f, .25f, .185f}, .5f * smoothstep(.05f, .2f, fbm(v * 2.4f - o, 3)) * smoothstep(-.1f, .6f, v.z));
                m.vertex_albedo.emplace_back(c, 1.1f * c.x);
            }
            p.meshes.push_back(std::move(m));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        auto place = [&](int variant, Vec3 at, Vec3 scale, Rng& r, bool record) {
            float yaw = r.uniform() * kTwoPi;
            float pitch = r.range(-.35f, .35f);
            float roll = r.range(-.3f, .3f);
            Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) *
                      Mat4::scale(scale);
            const Mesh& m = out.prototypes[first + variant].meshes[0];
            settle(relief, m, xf, r.range(.25f, .6f));
            if (record) relief.project(m, xf);
            InstanceState st;
            float tone = r.range(.62f, 1.25f);
            float warm = r.range(.86f, 1.06f);
            st.tint_scale = Vec3{tone, tone * lerpf(1, warm, .5f), tone * warm};
            st.nir_scale = tone;
            out.instances[first + variant].add(xf, st);
        };
        // Cobbles dumped with the block lie in its lee, thinning outward.
        int count = 0;
        for (int i = 0; i < 9000 && count < 330; ++i) {
            Rng r(seed.child("cobble", i));
            Vec2 v = r.disk() * (.92f * reach);
            Vec3 p{v.x, v.y, 0};
            float d = contact.at(p);
            if (d < .04f) continue;
            float chance = .85f * std::exp(-1.5f * d) + .022f;
            if (!r.chance(chance)) continue;
            float s = r.uniform();
            float radius = .035f + .3f * s * s * s * (d < 1.6f ? 1 : .8f);
            float flat = r.range(.5f, .85f);
            float wide = r.range(.65f, 1);
            // Nothing sits where the block itself fills the space overhead.
            Vec3 crown = p + up * (grade(p) + 2.2f * radius * flat);
            if (rock(crown) < .5f * radius || relief.at(p) > grade(p) + .45f) continue;
            place(r.range_int(0, large - 1), p, Vec3{1, wide, flat} * radius, r, radius > .06f);
            ++count;
        }
        for (int i = 0; i < 26000; ++i) {
            Rng r(seed.child("chip", i));
            Vec2 v = r.disk() * (.95f * reach);
            Vec3 p{v.x, v.y, 0};
            float d = contact.at(p);
            float bare = -fbm(p * .7f + rock.offset, 3) + .9f * std::exp(-1.4f * d);
            if (d < .02f || !r.chance(saturate(.2f + 1.3f * bare))) continue;
            float s = r.uniform();
            float radius = .008f + .036f * s * s * s;
            float flat = r.range(.4f, .8f);
            float wide = r.range(.6f, 1);
            if (relief.at(p) > grade(p) + .4f) continue;
            place(large + r.range_int(0, small - 1), p, Vec3{1, wide, flat} * radius, r, false);
        }
    }

    // Low rosettes of alpine forbs tucked between the tussocks.
    Prototype rosette(Seed key) const {
        Prototype p;
        p.name = "Alpine rosette";
        Mesh m;
        m.default_material = forb;
        m.default_part = cushion;
        m.double_sided = true;
        for (int i = 0; i < 64; ++i) {
            Rng r(key.child("leaf", i));
            Vec2 v = r.disk() * .1f;
            Vec3 root{v.x, v.y, -.01f};
            Vec3 dir = radial(r.uniform() * kTwoPi);
            float len = r.range(.028f, .062f);
            float rise = r.range(.25f, 1.1f);
            Vec3 axis = normalize(dir + up * rise) * len, side = cross(up, dir) * (.21f * len);
            Vec3 mid = root + axis * .55f, tip = root + axis - up * (.2f * len);
            uint32_t a = m.positions.size();
            m.positions.insert(m.positions.end(), {root, mid - side, tip, mid + side});
            m.indices.insert(m.indices.end(), {a, a + 1, a + 2, a, a + 2, a + 3});
            SurfaceAttrs attr;
            attr.color_jitter = r.range(-.9f, .9f);
            m.attrs.insert(m.attrs.end(), 4, attr);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        return p;
    }

    void turf() {
        uint32_t tufts = out.instances.size();
        float summer = saturate(1 - 2.6f * std::abs(env.season - .44f));
        for (int i = 0; i < 8; ++i) {
            float green = lerpf(.1f, 1.28f, summer) * (i % 3 ? 1 : .5f);
            auto p = bunchgrass(seed.child("tussock", i), 100, .21f + .028f * i, green, live, dry, grass);
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        uint32_t forbs = out.instances.size();
        for (int i = 0; i < 3; ++i)
            out.instances.push_back({out.add_prototype(rosette(seed.child("rosette", i))), {}, {}});
        for (int i = 0; i < 60000; ++i) {
            Rng r(seed.child("plant", i));
            Vec2 v = r.disk() * (1.35f * reach);
            Vec3 p{v.x, v.y, 0};
            bool inside = std::max(std::abs(p.x), std::abs(p.y)) < reach - .05f;
            float d = inside ? contact.at(p) : 9;
            float patch = fbm(p * .7f + rock.offset, 3) + .4f * gradient_noise(p * 2.9f);
            // Drip from the shoulders waters a denser ring just off the contact.
            float ring = .3f * std::exp(-(d - .7f) * (d - .7f) * 3);
            if (d < .08f || !r.chance(meadow * saturate(.38f + 1.5f * patch + ring))) continue;
            if (!r.chance(smoothstep(1.35f * reach, .8f * reach, length(p)))) continue;
            float z = inside ? relief.at(p) : grade(p);
            if (z > grade(p) + .3f || rock(p + up * (z + .3f)) < .05f) continue;
            if (r.chance(.93f * env.burn_severity)) continue;
            bool herb = r.chance(.25f);
            float size = r.range(.45f, 1.15f);
            float yaw = r.uniform() * kTwoPi;
            uint32_t id = herb ? forbs + r.range_int(0, 2) : tufts + r.range_int(0, 7);
            p.z = z - .012f;
            InstanceState st;
            st.tint_scale = Vec3{1, .95f, .82f} * r.range(.6f, 1.12f);
            out.instances[id].add(Mat4::translation(p) * Mat4::rotation_z(yaw) *
                                      Mat4::scale({size, size, size * (1 - .5f * env.snow_load)}), st);
        }
    }

    void generate() {
        boulder();
        soil();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .8f;
        geom_ops::populate_surface_attrs(out, bake);
        // Sheltered fines are dry dust. Leave wetting to the rain state.
        for (auto& a : out.meshes[1].attrs) {
            a.height_above_ground = 2;
            a.drip_factor = 0;
        }
        stain();
        lichens();
        clasts();
        turf();
        Vec3 s = rock.size * 2;
        out.estimated_mass_kg = .56 * s.x * s.y * s.z * 2670;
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
    out.asset_name = "glacial_erratic_boulder";
    out.category = "geology.rock";
    Site(out, seed, params, env).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("glacial_erratic_boulder", "geology.rock",
                    "Joint-bounded granite erratic perched on alpine till, with frost cracks and crustose lichen", generate)
