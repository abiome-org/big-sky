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

// Bedded, jointed limestone dissolved from the top down. Beds step back as
// clint-and-grike pavement; runoff cuts rillenkarren down every free edge.
struct Karst {
    Seed seed;
    Vec3 size;
    Vec3 offset;
    float weathering;
    struct Bed {
        float base, top, setback, recess, tone;
    };
    std::vector<Bed> beds;
    struct Joint {
        Vec3 normal;
        float at, width, soil, phase;
    };
    std::vector<Joint> joints;

    Karst(Seed key, Vec3 s, float wear) : seed(key), size(s), weathering(wear) {
        Rng r(seed.child("bank"));
        offset = r.unit_sphere() * 53;
        // Fractions of the exposed section and how far each bed steps in.
        constexpr float tops[] = {.10f, .33f, .39f, .70f, .76f, .93f, 1.04f};
        constexpr float steps[] = {0, .05f, .15f, .22f, .47f, .60f, .80f};
        float z = -.8f;
        for (int i = 0; i < 7; ++i) {
            float top = size.z * tops[i] + r.range(-.04f, .04f);
            float recess = r.range(.10f, .34f);
            float tone = r.range(.86f, 1.12f);
            beds.push_back({z, top, steps[i], recess, tone});
            z = top;
        }
        // Two conjugate master sets, with minor grikes splitting the clints.
        auto set = [&](const char* name, float strike, float spacing, float reach, float width) {
            Rng g(seed.child(name));
            for (float at = -reach + g.uniform() * spacing; at < reach; at += spacing * g.range(.62f, 1.45f)) {
                float a = strike + g.range(-.09f, .09f);
                float w = width * g.range(.45f, 1.5f);
                float soil = g.range(.35f, 1.15f);
                float phase = g.range(0, 90);
                joints.push_back({radial(a), at, w, soil, phase});
            }
        };
        set("strike", .24f, 1.35f, .55f * size.x, .062f);
        set("dip", 1.83f, 1.5f, .55f * size.y, .052f);
        set("minor", 1.02f, 2.6f, .5f * size.x, .036f);
    }

    // Distance inland from the outcrop's plan edge, compressed where the
    // cliff faces +y and stretched over the back slope.
    float inland(Vec3 p) const {
        Vec3 q = p + offset;
        float x = p.x + 2.1f * fbm(Vec3{q.x, q.y, 0} * .27f, 3), y = p.y + 2.6f * fbm(Vec3{q.y, q.x, 7} * .27f, 3);
        float a = .455f * size.x, front = .44f * size.y, back = front;
        float ex = (a - std::abs(x)) / (x < 0 ? .52f : .85f);
        float ey = y > 0 ? (front - y) / .48f : (back + y) / 1.18f;
        // Broken corners, cut along the joint directions.
        float corner = (a + front - 1.9f - std::abs(x) - .8f * std::abs(y)) / 1.1f;
        return std::min({ex, ey, corner});
    }

    // Blocks between grikes weather back and settle independently.
    float chunk(Vec3 p, int bed) const {
        float u = p.x * .97f + p.y * .24f, v = p.y * .97f - p.x * .26f;
        float a = std::floor(u / (1.1f + .13f * (bed % 4)) + .37f * bed), b = std::floor(v / 1.45f + .61f * bed);
        return hash_float(uint32_t(int(a) * 7919 + int(b) * 104729 + bed * 6151));
    }

    struct Sample {
        float d;
        float soil;  // Negative inside a grike's soil fill
        int bed;
        float fall;  // Drop below the free edge feeding this face
    };
    Sample sample(Vec3 p) const {
        Vec3 q = p + offset;
        float z = p.z + .045f * p.x + .035f * p.y + .06f * fbm(Vec3{q.x, q.y, 0} * .5f, 2);
        float in = inland(p);
        float d = 10, fall = 0;
        int bed = 0;
        // The stack is a stair of prisms. Track the nearest tread and riser.
        for (size_t i = 0; i < beds.size(); ++i) {
            auto& b = beds[i];
            float step = b.setback * .42f * size.y;
            // Each bed breaks back to its own joint-bounded outline.
            float jag = .24f * fbm(Vec3{q.x * .8f, q.y * .8f, 5.f * i}, 3) + .62f * (chunk(p, i) - .5f);
            float riser = step + jag - in * .72f;
            if (riser > d + .1f) continue;
            float notch = b.recess * smoothstep(.085f, .0f, z - b.base) * (i ? 1 : 0);
            // Bedding planes open unevenly along strike.
            notch *= smoothstep(-.15f, .15f, fbm(Vec3{q.x * .5f, q.y * .5f, 3.f * i + 20}, 2) + .03f);
            riser += notch * smoothstep(-.9f, -.1f, -std::abs(riser));
            float slab = smax(riser, z - b.top + .17f * chunk(p, i + 40), .10f + .10f * weathering);
            if (slab < d) {
                d = slab;
                bed = i;
                fall = b.top - z;
            }
        }
        if (d > .7f) return {d, 1, bed, fall};
        // Solution flutes: rounded troughs meeting in sharp cusps. Depending on
        // plan position alone, they plunge vertically down whatever face they cut.
        float open = smoothstep(-.9f, -.05f, d);
        Vec3 plan{q.x + .05f * fbm(q * 1.3f, 2), q.y + .05f * fbm(q * 1.3f + Vec3(9), 2), .5f};
        float rill = worley_noise(plan * Vec3{8.6f, 8.6f, 0} + Vec3{0, 0, .5f}).x;
        float runnel = worley_noise(plan * Vec3{2.5f, 2.5f, 0} + Vec3{0, 0, .5f}).x;
        float run = 1.25f + 1.1f * fbm(Vec3{q.x, q.y, 0} * 1.7f, 2);
        float carve = smoothstep(run, .12f, fall) * smoothstep(-.02f, .16f, fall);
        float tread = 1 - smoothstep(0, .2f, fall);
        float strength = open * (.6f + .7f * weathering);
        d += strength * carve * (.13f * (.55f - rill) + .24f * (.5f - runnel));
        d += strength * tread * (.014f * (.5f - rill) + .075f * (.45f - runnel));

        float soil = 1;
        for (auto& j : joints) {
            float line = dot(j.normal, p) - j.at;
            if (std::abs(line) > .6f) continue;
            float gap = std::abs(line + .16f * fbm(q * .7f + Vec3(j.phase), 3) + .025f * gradient_noise(q * 3.1f));
            if (gap > .3f) continue;
            float along = fbm(Vec3{p.x, p.y, 0} * .55f + Vec3(j.phase), 2);
            float run = smoothstep(-.17f, .08f, along + .02f);
            if (run <= 0) continue;
            // Funnelled lips narrow to a slot, then to the soil fill.
            float width = run * j.width * (.72f + 1.5f * smoothstep(-.26f, .03f, d) + .35f * fbm(q * 1.9f, 2)) - .02f * (1 - run);
            float slot = width - gap;
            float depth = beds[bed].top - z;
            float fill = depth - j.soil * run + .10f * fbm(q * 2.1f, 3);
            // Above the fill the slot is open; below it, packed earth.
            float cut = std::min(slot, -fill);
            if (cut > d) {
                d = smax(d, cut, .045f);
                soil = std::min(soil, std::max(-.12f - slot, -.05f - fill));
            }
        }
        d += .030f * fbm(q * 2.4f, 4) + .012f * fbm(q * 9, 3);
        // Etched pits and stylolite partings within the beds.
        d += .013f * smoothstep(.25f, .02f, std::abs(gradient_noise({q.x * .4f, q.y * .4f, z * 8.5f}))) * open;
        return {d, soil, bed, fall};
    }
    float operator()(Vec3 p) const { return sample(p).d; }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float vegetation;
    Karst rock;
    Vec2 reach;
    Margin contact;
    Relief relief;
    MaterialId stone, humus, live, dry, leaf, bark, moss;
    PartId clint = out.register_part("Karst limestone", "geology.bedrock");
    PartId pocket = out.register_part("Grike soil", "terrain.soil");
    PartId fallen = out.register_part("Limestone blocks", "geology.boulder");
    PartId scree = out.register_part("Limestone clitter", "geology.talus");
    PartId soil = out.register_part("Rendzina soil", "terrain.soil");
    PartId pads = out.register_part("Grike moss", "vegetation.moss");
    PartId grass = out.register_part("Blue moor-grass", "vegetation.grass");
    PartId brush = out.register_part("Calcicole shrub", "vegetation.shrub");

    static Vec3 extents(const AssetParams& p) {
        Vec3 v{p.get_float("length", 10), p.get_float("width", 7), p.get_float("height", 4.5f)};
        return clamp(v * p.get_float("scale", 1), 1.5f, 30);
    }

    Site(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), vegetation(saturate(params.get_float("vegetation", .6f))),
          rock(key.child("bank"), extents(params), state.weathering),
          reach(.5f * rock.size.x + 3.6f, .5f * rock.size.y + 3.6f),
          contact(reach * -1, reach, .05f, [&](Vec3 p) { return rock(p + up * .1f) < 0; }),
          relief(reach * -1, reach, .035f) {
        auto& hint = out.terrain_hint;
        hint.slope_deg = 2.f;
        hint.relief_amplitude = 0;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = .62f * rock.size.x;
        hint.grass_density = vegetation;
        hint.patch_radius = 3.6f * rock.size.x;
        hint.preferred_camera_dist = 1.65f * rock.size.x;
        hint.preferred_target_z = .42f * rock.size.z;
        materials();
    }

    void materials() {
        auto m = out.custom_materials.get(mat_id(B::SierraGranite));
        m.name = "weathered_karst_limestone";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .318f, .285f}, .4f);
        m.micro_detail = D::LimeMortar;
        m.bump_scale = 64;
        m.bump_strength = .8f;
        m.roughness = .9f;
        // Porous ground scatters the thin moisture film instead of glinting.
        m.coat_roughness = .85f;
        m.weathering_tint = {.15f, .14f, .118f};
        m.density_kg_m3 = 2620;
        stone = out.custom_materials.register_material(m);
        auto earth = out.custom_materials.get(mat_id(B::DampSoil));
        earth.name = "rendzina";
        earth.coat_roughness = .95f;
        earth.reflectance = Spectrum12::from_rgb_and_nir({.052f, .037f, .024f}, .1f);
        humus = out.custom_materials.register_material(earth);
        auto pad = out.custom_materials.get(mat_id(B::MossLichen));
        pad.name = "grike_moss";
        pad.reflectance = Spectrum12::from_rgb_and_nir({.05f, .074f, .015f}, .38f);
        moss = out.custom_materials.register_material(pad);
        float summer = saturate(1 - 2.3f * std::abs(env.season - .42f));
        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        blade.name = "sesleria";
        blade.reflectance = Spectrum12::from_rgb_and_nir(lerp({.13f, .115f, .048f}, {.052f, .09f, .025f}, summer), lerpf(.36f, .5f, summer));
        live = out.custom_materials.register_material(blade);
        blade.name = "calcicole_leaf";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.043f, .078f, .022f}, .49f);
        if (env.season > .68f && env.season < .9f) blade.reflectance = Spectrum12::from_rgb_and_nir({.24f, .098f, .02f}, .46f);
        leaf = out.custom_materials.register_material(blade);
        blade.name = "cured_moor_grass";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.21f, .157f, .077f}, .33f);
        dry = out.custom_materials.register_material(blade);
        bark = mat_id(B::PonderosaBarkOuter);
    }

    float grade(Vec3 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    void bank() {
        Vec3 s = rock.size;
        float h = .038f * std::sqrt((s.x * s.y + 2 * s.z * (s.x + s.y)) / 223);
        // Carry the open contour past the downhill corner even on a 12 degree bank.
        float depth = std::hypot(.62f * s.x, .64f * s.y) * std::tan(deg_to_rad(12)) + 3 * h;
        Mesh m = contour(rock, {{-.62f * s.x, -.64f * s.y, -depth}, {.62f * s.x, .64f * s.y, 1.2f * s.z}}, h, .42f, 700);
        m.name = "Clints and grikes";
        m.default_material = stone;
        m.default_part = clint;
        out.meshes.push_back(std::move(m));
        out.bounds = geom_ops::compute_asset_bounds(out);
        relief.project(out.meshes[0]);
    }

    void ground() {
        Vec3 o = rock.offset;
        Vec3 earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance.to_linear_srgb();
        auto rim = [&](Vec3 p) { return std::max(std::abs(p.x) - reach.x, std::abs(p.y) - reach.y); };
        auto height = [&](Vec3 p) {
            float d = contact.at(p);
            float cone = (.27f + .3f * fbm(p * .7f + o, 3)) * std::exp(-1.2f * d);
            float rough = .08f * fbm(p * .7f - o, 4) + .012f * gradient_noise(p * 6 + o);
            return grade(p) - .04f + smoothstep(0, -1.5f, rim(p)) * (.07f + cone + rough);
        };
        auto color = [&](Vec3 p, Vec3) {
            float d = contact.at(p), patch = fbm(p * .8f + o, 4), grain = fbm(p * 8 + o, 3);
            Vec3 c = lerp({.055f, .04f, .026f}, {.115f, .09f, .062f}, saturate(.4f + 1.7f * patch));
            c = lerp(c, {.21f, .195f, .165f}, .5f * std::exp(-1.6f * d) * smoothstep(-.1f, .2f, patch));
            c = lerp(c, earth, smoothstep(-1.6f, -.2f, rim(p) + 1.4f * patch)) * (1 + .6f * grain);
            return Vec4(c, 1.35f * c.x + .025f);
        };
        Mesh m = sheet(reach * -1, reach, .075f, height, color);
        m.name = "Thin rendzina";
        m.default_material = humus;
        m.default_part = soil;
        relief.project(m);
        out.meshes.push_back(std::move(m));
    }

    void weather() {
        auto& m = out.meshes[0];
        Vec3 o = rock.offset;
        float age = env.weathering, wet = env.moisture, alive = 1 - env.burn_severity;
        std::vector<uint8_t> packed(m.positions.size());
        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i], q = p + o;
            auto& a = m.attrs[i];
            auto s = rock.sample(p - n * .01f);
            float grain = fbm(q * 10, 3), broad = fbm(q * .7f, 3), speck = gradient_noise(q * 29);
            float edge = saturate(2 * a.curvature) * a.ao, hollow = saturate(-1.6f * a.curvature) + .75f * (1 - a.ao);
            float vein = fbm({q.x * .5f, q.y * .5f, q.z * 11}, 3);
            float value = rock.beds[s.bed].tone * (1 + .3f * grain + .22f * broad + .22f * speck + .2f * vein + .2f * edge);
            // Silver-grey rain-washed crust over buff interior rock.
            Vec3 c = lerp(Vec3{.272f, .264f, .24f}, Vec3{.315f, .245f, .155f},
                          saturate(.12f + 1.5f * fbm(q * 1.2f - Vec3(4), 3) + .55f * hollow - .3f * a.sky_exposure));
            c = c * std::max(.3f, value);
            float ir = 1.15f * c.x + .02f;
            // Blue-black cyanobacterial film rinses down the flutes.
            float wall = 1 - std::abs(n.z);
            float ink = fbm(q * Vec3{4.3f, 4.3f, .33f}, 4) + .28f * gradient_noise(q * Vec3{17, 17, .8f});
            float film = smoothstep(-.02f, .26f, ink + .15f * hollow) * (.35f + .65f * wall) * smoothstep(2.2f, .1f, s.fall);
            film = saturate(film * (.35f + .85f * age));
            c = lerp(c, Vec3{.088f, .088f, .084f} * (1 + .5f * grain), .62f * film);
            ir = lerpf(ir, .14f, .6f * film);
            float pale = smoothstep(.05f, .13f, fbm(q * 3.6f + Vec3(8), 4) + .25f * gradient_noise(q * 23)) * a.sky_exposure * alive;
            c = lerp(c, Vec3{.36f, .352f, .312f} * (1 + .3f * speck), .5f * pale * age);
            c *= 1 - .5f * saturate(hollow - .15f);
            // Humus and moss occupy the grikes and the shaded foot.
            float pack = smoothstep(.05f, -.05f, s.soil + .08f * grain) * smoothstep(-.2f, .35f, n.z);
            c = lerp(c, Vec3{.04f, .029f, .019f} * (1 + .8f * grain), pack);
            float foot = smoothstep(.5f, .05f, p.z - grade(p) + .4f * grain);
            float growth = smoothstep(.5f, .95f, .75f * pack + .55f * hollow + .5f * foot + .5f * wet + 1.1f * fbm(q * 2.6f, 4) + .2f * n.z) * alive;
            c = lerp(c, Vec3{.048f, .066f, .016f} * (1 + .9f * grain), .86f * growth);
            ir = lerpf(lerpf(ir, .09f, pack), .36f, .86f * growth);
            packed[i] = pack > .5f;
            m.vertex_albedo.emplace_back(vmax(c, Vec3(.008f)), std::max(ir, .02f));
            a.color_jitter = clampf(1.4f * grain, -1, 1);
            a.height_above_ground = 2;
            a.moisture = .3f * pack;
        }
        m.face_materials.reserve(m.triangle_count());
        m.face_parts.reserve(m.triangle_count());
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            bool earth = packed[m.indices[i]] && packed[m.indices[i + 1]] && packed[m.indices[i + 2]];
            m.face_materials.push_back(earth ? humus : stone);
            m.face_parts.push_back(earth ? pocket : clint);
        }
    }

    void rubble() {
        constexpr int large = 9, small = 7;
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < large + small; ++i) {
            Seed key = seed.child("clast", i);
            bool big = i < large;
            Prototype p;
            p.name = big ? "Clint block" : "Limestone chip";
            Mesh m = big ? Shard(key, .15f, .2f, 5).mesh(.075f) : Shard(key, .05f, .1f, 5).mesh(.3f);
            m.default_material = stone;
            m.default_part = big ? fallen : scree;
            Vec3 o = Rng(key.child("tone")).unit_sphere() * 9;
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3 v = m.positions[j];
                float grain = fbm(v * 5 + o, 3), light = smoothstep(-.2f, .6f, m.normals[j].z);
                if (big) m.positions[j] += m.normals[j] * (.10f * (worley_noise(v * 3.1f + o).x - .5f));
                Vec3 c = Vec3{.24f, .226f, .193f} * (1 + .6f * grain);
                c = lerp(c, {.1f, .1f, .092f}, .55f * smoothstep(-.02f, .22f, fbm(v * 1.9f - o, 3)) * light);
                c = lerp(c, {.055f, .072f, .02f}, .6f * smoothstep(.1f, .3f, fbm(v * 1.4f + o * 2, 3)) * light * saturate(2 * env.moisture));
                m.vertex_albedo.emplace_back(c, 1.15f * c.x + .02f);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        auto place = [&](int variant, Vec3 at, Vec3 scale, Rng& r, bool record) {
            float yaw = r.uniform() * kTwoPi;
            float pitch = r.range(-.4f, .4f);
            float roll = r.range(-.35f, .35f);
            Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) *
                      Mat4::scale(scale);
            const Mesh& m = out.prototypes[first + variant].meshes[0];
            settle(relief, m, xf, r.range(.25f, .55f));
            if (record) relief.project(m, xf);
            InstanceState st;
            float tone = r.range(.68f, 1.15f);
            float warm = r.range(.82f, 1.03f);
            st.tint_scale = Vec3{tone, tone * lerpf(1, warm, .4f), tone * warm};
            st.nir_scale = tone;
            out.instances[first + variant].add(xf, st);
        };
        auto spot = [&](Rng& r) {
            float x = r.range(-reach.x, reach.x);
            float y = r.range(-reach.y, reach.y);
            return Vec3{x, y, 0} * .97f;
        };
        int blocks = 0, stones = 0;
        for (int i = 0; i < 12000 && blocks < 30; ++i) {
            Rng r(seed.child("block", i));
            Vec3 p = spot(r);
            float d = contact.at(p), radius = r.range(.2f, .62f) * std::min(1.f, rock.size.z / 4.5f);
            if (d < .5f * radius || !r.chance((p.y > 0 ? 1 : .3f) * smoothstep(2.4f, .1f, d))) continue;
            if (relief.at(p) > grade(p) + .7f) continue;
            float thick = r.range(.4f, .7f);
            float wide = r.range(.65f, .95f);
            place(r.range_int(0, large - 1), p, Vec3{1, wide, thick} * radius, r, true);
            ++blocks;
        }
        for (int i = 0; i < 40000 && stones < 560; ++i) {
            Rng r(seed.child("stone", i));
            Vec3 p = spot(r);
            float d = contact.at(p);
            if (d < .05f || !r.chance((p.y > 0 ? 1 : .45f) * std::exp(-1.3f * d) + .01f)) continue;
            if (relief.at(p) > grade(p) + .9f) continue;
            float u = r.uniform(), radius = .035f + .17f * u * u * u;
            float thick = r.range(.4f, .85f);
            float wide = r.range(.65f, 1);
            place(r.range_int(0, large - 1), p, Vec3{1, wide, thick} * radius, r, true);
            ++stones;
        }
        for (int i = 0; i < 24000; ++i) {
            Rng r(seed.child("chip", i));
            Vec3 p = spot(r);
            float d = contact.at(p), patch = fbm(p * .8f + rock.offset, 3);
            if (d < .03f || !r.chance(saturate(.9f * std::exp(-.9f * d) + .02f + .5f * patch))) continue;
            if (relief.at(p) > grade(p) + .9f) continue;
            float u = r.uniform(), radius = .008f + .038f * u * u * u;
            float thick = r.range(.35f, .8f);
            float wide = r.range(.6f, 1);
            place(large + r.range_int(0, small - 1), p, Vec3{1, wide, thick} * radius, r, false);
        }
    }

    // Wind-pruned juniper and hazel scrub, rooted in the grikes: crooked
    // stems with short twigs, each carrying two ranks of small leaves.
    Prototype shrub(Seed key, float height) const {
        Prototype p;
        p.name = "Grike shrub";
        CurveSet wood;
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = bark;
        wood.part = brush;
        Mesh leaves;
        leaves.default_material = leaf;
        leaves.default_part = brush;
        leaves.double_sided = true;
        bool bare = env.season < .12f || env.season > .93f;
        for (int j = 0; j < 9; ++j) {
            Seed stem = key.child("stem", j);
            Rng r(stem);
            float around = j * 2.4f + r.range(-.5f, .5f);
            float splay = r.range(.25f, .95f);
            Vec3 dir = radial(around) * splay;
            float reachUp = height * r.range(.55f, 1);
            Vec3 a = dir * (.25f * height) + up * (.3f * reachUp) + r.unit_sphere() * (.06f * height);
            Vec3 b = dir * (.55f * height) + up * (.7f * reachUp) + r.unit_sphere() * (.09f * height);
            Vec3 c = dir * (.8f * height) + up * reachUp;
            wood.add_strand({up * -.05f, a, b, c}, {.013f, .009f, .006f, .002f}, r.range(-.5f, .5f));
            for (int k = 0; k < 20; ++k) {
                Rng t(stem.child("twig", k));
                float u = t.range(.18f, 1);
                Vec3 root = u < .5f ? lerp(a, b, 2 * u) : lerp(b, c, 2 * u - 1);
                Vec3 heading = normalize(t.unit_sphere() + dir * .7f + up * .55f);
                float len = height * t.range(.12f, .27f);
                Vec3 tip = root + heading * len;
                wood.add_strand({root, lerp(root, tip, .5f) + up * (.05f * len), tip}, {.0026f, .0017f, .0007f}, t.range(-.5f, .5f));
                if (bare || t.chance(env.burn_severity)) continue;
                for (int l = 0; l < 15; ++l) {
                    Vec3 base = lerp(root, tip, .12f + .062f * l);
                    Vec3 out = normalize(t.unit_sphere() + heading * .6f + up * .25f);
                    float size = t.range(.018f, .036f);
                    float wide = t.range(.24f, .36f);
                    Vec3 side = normalize(cross(out, t.unit_sphere() + up * 1.2f)) * (size * wide);
                    Vec3 mid = base + out * (.5f * size), end = base + out * size - up * (.12f * size);
                    uint32_t v = leaves.positions.size();
                    leaves.positions.insert(leaves.positions.end(), {base, mid - side, end, mid + side});
                    leaves.indices.insert(leaves.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
                    SurfaceAttrs attr;
                    attr.color_jitter = t.range(-.95f, .95f);
                    leaves.attrs.insert(leaves.attrs.end(), 4, attr);
                }
            }
        }
        if (!leaves.positions.empty()) {
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
        }
        p.curves.push_back(std::move(wood));
        return p;
    }

    // A moss pad is a low dome of short dense shoots.
    Prototype pad(Seed key) const {
        Prototype p;
        p.name = "Moss pad";
        CurveSet pile;
        pile.material = moss;
        pile.part = pads;
        for (int i = 0; i < 520; ++i) {
            Rng r(key.child("shoot", i));
            Vec2 v = r.disk();
            float rim = 1 - dot(v, v);
            Vec3 root{v.x, v.y, .30f * std::sqrt(std::max(0.f, rim)) - .12f};
            Vec3 lean = r.unit_sphere() * .07f + Vec3{v.x, v.y, 0} * .1f;
            float rise = r.range(.07f, .16f);
            float tint = r.range(-.9f, .9f);
            pile.add_strand({root - up * .1f, root + lean * .5f + up * .05f, root + lean + up * rise},
                            {.035f, .028f, .004f}, tint);
        }
        p.curves.push_back(std::move(pile));
        return p;
    }

    void flora() {
        float summer = saturate(1 - 2.3f * std::abs(env.season - .42f));
        uint32_t tufts = out.instances.size();
        for (int i = 0; i < 8; ++i) {
            auto p = bunchgrass(seed.child("tussock", i), 90, .16f + .028f * i, lerpf(.15f, 1.2f, summer), live, dry, grass);
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        uint32_t shrubs = out.instances.size();
        for (int i = 0; i < 4; ++i)
            out.instances.push_back({out.add_prototype(shrub(seed.child("shrub", i), .34f + .09f * i)), {}, {}});
        uint32_t mosses = out.instances.size();
        for (int i = 0; i < 3; ++i) out.instances.push_back({out.add_prototype(pad(seed.child("pad", i))), {}, {}});

        auto plant = [&](uint32_t first, int variants, Vec3 p, float lo, float hi, Rng& r) {
            uint32_t id = first + r.range_int(0, variants - 1);
            float size = r.range(lo, hi);
            float yaw = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3{1, .96f, .86f} * r.range(.65f, 1.1f);
            out.instances[id].add(Mat4::translation(p - up * .015f) * Mat4::rotation_z(yaw) *
                                      Mat4::scale({size, size, size * (1 - .45f * env.snow_load)}), st);
        };
        // Pockets first: only where the bedrock mesh was classified as soil.
        const auto& m = out.meshes[0];
        for (size_t f = 0; f < m.face_parts.size(); ++f) {
            if (m.face_parts[f] != pocket) continue;
            Rng r(seed.child("grike", f));
            uint32_t v = m.indices[3 * f];
            Vec3 p = m.positions[v];
            if (m.normals[v].z < .45f || r.chance(.95f * env.burn_severity)) continue;
            float patch = fbm(p * 1.3f + rock.offset, 3), draw = r.uniform();
            if (draw < .012f * vegetation)
                plant(shrubs, 4, p, .6f, 1.15f, r);
            else if (draw < (.065f + .16f * patch) * vegetation)
                plant(tufts, 8, p, .45f, .95f, r);
            else if (draw > 1 - .075f * vegetation * (.6f + env.moisture))
                plant(mosses, 3, p, .035f, .11f, r);
        }
        for (int i = 0; i < 46000; ++i) {
            Rng r(seed.child("plant", i));
            float x = r.range(-1.5f, 1.5f) * reach.x;
            float y = r.range(-1.5f, 1.5f) * reach.y;
            Vec3 p{x, y, 0};
            bool inside = std::abs(x) < reach.x - .1f && std::abs(y) < reach.y - .1f;
            float base = grade(p), d = inside ? contact.at(p) : 9, z = inside ? relief.at(p) : base;
            float patch = fbm(p * .6f - rock.offset, 3);
            if (d < .1f || z > base + .5f || !r.chance(vegetation * saturate(.62f + 1.5f * patch) * smoothstep(.1f, 1.3f, d))) continue;
            if (inside && relief.slope(p, .07f) > .7f) continue;
            float outer = std::max(std::abs(x) / reach.x, std::abs(y) / reach.y);
            if (!r.chance(smoothstep(1.55f, .75f, outer)) || r.chance(.93f * env.burn_severity)) continue;
            p.z = z;
            bool woody = r.chance(.007f);
            plant(woody ? shrubs : tufts, woody ? 4 : 8, p, .5f, 1.2f, r);
        }
    }

    void generate() {
        bank();
        ground();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .6f;
        geom_ops::populate_surface_attrs(out, bake);
        // Sheltered fines are dry dust. Leave wetting to the rain state.
        for (auto& a : out.meshes[1].attrs) {
            a.height_above_ground = 2;
            a.drip_factor = 0;
        }
        weather();
        rubble();
        flora();
        out.estimated_mass_kg = 2620 * .52 * rock.size.x * rock.size.y * rock.size.z;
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
    out.asset_name = "karst_limestone_outcrop";
    out.category = "geology.rock";
    Site(out, seed, params, env).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("karst_limestone_outcrop", "geology.rock",
                    "Fluted karst limestone pavement and ledge with soil-filled grikes, moss and calcicole scrub", generate)
