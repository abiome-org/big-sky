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

// One lithologic unit between two bedding planes.
struct Bed {
    float base, top;
    float relief;    // Differential erosion, metres proud of the mean face
    float swell;     // Rounding of the bed's exposed edge
    float foreset;   // Cross-lamination dip, zero where flat bedded
    float azimuth, wavelength;
    float joints;    // Spacing of the stress-release joints
    Vec3 color;
    float phase;
};

struct Hoodoo {
    Seed seed;
    float height, spread, weathering;
    Vec3 offset;
    std::vector<Bed> beds;
    struct Tower {
        Vec3 center;
        std::vector<Plane> joints; // Vertical, at unit radius
        std::vector<Vec2> profile; // Height and radius knots
        float top;
    };
    std::vector<Tower> towers;
    float capBase;

    Hoodoo(Seed key, float h, float w, float wear) : seed(key), height(h), spread(w), weathering(wear) {
        Rng r(seed.child("section"));
        offset = r.unit_sphere() * 43;
        capBase = .853f * height;

        constexpr Vec3 ochre{.40f, .125f, .043f}, brick{.29f, .075f, .031f}, buff{.42f, .165f, .068f},
            shale{.17f, .047f, .026f}, bleached{.50f, .30f, .165f};
        float z = -1.4f;
        for (int i = 0; z < height + 1; ++i) {
            Rng g(seed.child("bed", i));
            Bed b;
            b.base = z;
            // Massive eolian sets between thin, recessive interdune partings.
            // The middle of the section is ledgy, the foot and the neck are massive.
            bool ledgy = z > .24f * height && z < .52f * height;
            bool parting = i % 2 == 1;
            float thick = parting ? g.range(.05f, .15f) : ledgy ? g.range(.17f, .62f) : g.range(.75f, 1.75f);
            b.top = z + thick;
            float lift = g.range(-.13f, .15f);
            float cut = g.range(.03f, .23f);
            b.relief = parting ? -cut : lift;
            b.swell = parting ? 0 : g.range(.03f, .10f);
            float dip = g.range(.32f, .62f);
            b.foreset = !parting && thick > .4f && g.chance(.72f) ? dip : 0;
            b.azimuth = g.range(-.7f, .9f);
            b.wavelength = g.range(.062f, .115f);
            b.joints = g.range(.7f, 1.9f);
            float pick = g.uniform();
            float shade = g.range(.82f, 1.14f);
            b.color = (parting ? shale : pick < .52f ? ochre : pick < .82f ? brick : pick < .97f ? buff : bleached) * shade;
            b.phase = g.range(0, 60);
            // Bedding planes cannot cross the base of the resistant cap.
            if (z < capBase - .02f && b.top > capBase - .16f) b.top = capBase;
            if (z >= capBase - .01f) b.top = z + 1.02f * (height - capBase);
            z = b.top;
            beds.push_back(b);
        }
        for (auto& b : beds)
            if (b.base >= capBase - .01f) {
                b.relief = .05f;
                b.swell = .1f;
                b.foreset = 0;
                b.joints = 2.3f;
                b.color = brick * .8f;
            }

        auto tower = [&](const char* name, Vec3 center, float radius, float slim, float top, std::vector<Vec2> profile) {
            Rng g(seed.child(name));
            Tower t{center, {}, std::move(profile), top};
            int sides = 9;
            for (int i = 0; i < sides; ++i) {
                float a = kTwoPi * (i + g.range(-.27f, .27f)) / sides;
                Vec3 n = radial(a);
                float d = g.range(.86f, 1.12f) * radius * std::hypot(n.x, slim * n.y);
                t.joints.emplace_back(n, d);
            }
            towers.push_back(std::move(t));
        };
        float s = spread, H = height;
        tower("spire", {.55f * s, -.25f * s, 0}, s, .88f, H,
              {{-.1f, 2.05f}, {.07f, 1.82f}, {.2f, 1.66f}, {.36f, 1.55f}, {.5f, 1.42f}, {.6f, 1.2f}, {.68f, .92f},
               {.755f, .66f}, {.81f, .72f}, {.85f, 1.0f}, {.857f, 1.40f}, {.93f, 1.46f}, {.985f, 1.3f}, {1.05f, 1.2f}});
        tower("buttress", {-1.75f * s, .35f * s, 0}, 1.18f * s, .82f, .59f * H,
              {{-.1f, 1.9f}, {.08f, 1.62f}, {.22f, 1.35f}, {.34f, 1.2f}, {.46f, 1.05f}, {.5f, .8f}, {.525f, 1.04f}, {.59f, .92f}});
        tower("fin", {-.62f * s, .1f * s, 0}, 1.12f * s, .62f, .405f * H,
              {{-.1f, 1.8f}, {.1f, 1.55f}, {.25f, 1.36f}, {.34f, 1.18f}, {.4f, 1.08f}});
        tower("bench", {.35f * s, 1.55f * s, 0}, 1.25f * s, .8f, .185f * H,
              {{-.1f, 1.62f}, {.06f, 1.42f}, {.12f, 1.24f}, {.18f, 1.12f}});
        tower("pedestal", {-2.95f * s, -.35f * s, 0}, .72f * s, 1.05f, .245f * H,
              {{-.1f, 1.6f}, {.08f, 1.25f}, {.15f, .95f}, {.19f, .72f}, {.205f, 1.0f}, {.245f, .95f}});
    }

    // Stratigraphic height, removing the gentle regional dip and undulation.
    float strata(Vec3 p) const {
        return p.z + .035f * p.x - .022f * p.y + .13f * fbm(Vec3{p.x, p.y, 0} * .23f + offset, 2);
    }
    const Bed& bed(float s) const {
        auto it = std::upper_bound(beds.begin(), beds.end(), s, [](float v, const Bed& b) { return v < b.top; });
        return it == beds.end() ? beds.back() : *it;
    }
    float erosion(const Bed& b, Vec3 p, float s) const {
        Vec3 q = p + offset;
        float t = clampf(2 * (s - b.base) / (b.top - b.base) - 1, -1, 1);
        float d = b.relief - b.swell * t * t * t * t;
        // Recessive partings pinch out along strike, letting faces run through several beds.
        d *= .35f + 1.1f * smoothstep(-.2f, .2f, fbm({q.x * .42f, q.y * .42f, b.phase * 3}, 2));
        // Ledges fail along joints, one block at a time.
        float cut = p.x * .83f + p.y * .55f + .1f * gradient_noise(q * 2), cross = p.y * .87f - p.x * .5f;
        float cell = std::floor(cut / b.joints + b.phase), side = std::floor(cross / (1.2f * b.joints) + b.phase);
        float block = hash_float(uint32_t(int(cell) * 7919 + int(side) * 104729 + int(b.phase * 64)));
        d += (b.relief > 0 ? .19f : .07f) * (block - .5f);
        d += .14f * fbm({q.x * .55f, q.y * .55f, b.phase}, 3);
        if (b.foreset > 0) {
            // Curved foresets steepen up section and flatten onto the bounding surface.
            float along = p.x * std::cos(b.azimuth) + p.y * std::sin(b.azimuth);
            float rise = s - b.base;
            float lamina = (rise - b.foreset * along * (1 + .05f * along) + .17f * fbm(q * .75f, 3)) / b.wavelength;
            float tri = std::abs(lamina - std::floor(lamina) - .5f) * 2;
            float strength = hash_float(uint32_t(int(std::floor(lamina)) + 4096));
            // Only the coarser, less cemented grainfall layers weather into grooves.
            strength *= strength * smoothstep(-.22f, .2f, fbm(q * 1.1f + Vec3(b.phase), 3));
            d -= .062f * strength * smoothstep(.4f, 1.f, tri);
        } else {
            float lamina = (s + .016f * fbm(q * 1.3f, 2)) / .071f;
            float tri = std::abs(lamina - std::floor(lamina) - .5f) * 2;
            float strength = hash_float(uint32_t(int(std::floor(lamina)) + 8192));
            d -= .034f * strength * smoothstep(.5f, 1.f, tri);
        }
        return d;
    }

    float operator()(Vec3 p) const {
        Vec3 q = p + offset;
        float s = strata(p);
        const Bed& b = bed(s);
        float body = 10, u = p.z / height;
        for (auto& t : towers) {
            if (u > t.top / height + .1f) continue;
            size_t k = 1;
            while (k + 1 < t.profile.size() && t.profile[k].x < u) ++k;
            Vec2 a = t.profile[k - 1], c = t.profile[k];
            float radius = lerpf(a.y, c.y, saturate((u - a.x) / (c.x - a.x)));
            Vec3 v = p - t.center;
            // The spire leans a little where the waist has been scoured from one side.
            v.x += .28f * smoothstep(.5f, .95f, u) * spread;
            float d = -10;
            for (auto& j : t.joints) d = smax(d, dot(j.n, v) - j.d * radius, .11f * radius);
            float roof = p.z - t.top - .55f * fbm(q * .8f, 3) + .07f * v.x - .05f * v.y;
            body = std::min(body, smax(d * .96f, roof, .16f));
        }
        if (body > 1.6f) return body - .8f;
        // Blend across each bedding plane over a few centimetres.
        float rim = std::min(.045f, .35f * (b.top - b.base));
        float offsetHere = erosion(b, p, s);
        if (b.top - s < rim) {
            const Bed& above = bed(b.top + .001f);
            offsetHere = lerpf(offsetHere, erosion(above, p, b.top + .001f), .5f * smoothstep(rim, 0, b.top - s));
        } else if (s - b.base < rim) {
            const Bed& below = bed(b.base - .001f);
            offsetHere = lerpf(offsetHere, erosion(below, p, b.base - .001f), .5f * smoothstep(rim, 0, s - b.base));
        }
        float d = body - offsetHere * smoothstep(-1.4f, -.5f, body);
        // Through-going joints widen upward from hairlines.
        float crack = -1;
        constexpr Vec4 sets[] = {{.93f, .37f, -.35f, .06f}, {-.34f, .94f, .55f, .045f}, {.88f, -.47f, 1.7f, .05f}, {.97f, .22f, -3.6f, .06f}};
        for (auto& j : sets) {
            float gap = p.x * j.x + p.y * j.y - j.z * spread + .14f * fbm(q * .6f + Vec3(j.z * 9), 3);
            float run = smoothstep(-.12f, .12f, fbm(Vec3{j.z * 5, p.z * .45f, 0} + offset, 2) + .03f);
            crack = std::max(crack, run * (j.w * smoothstep(-.55f, .03f, d) + .02f) - std::abs(gap));
        }
        d = smax(d, crack, .05f);
        return d + .021f * fbm(q * 3.1f, 4) + .011f * fbm(q * Vec3{10, 10, 17}, 2);
    }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float vegetation;
    Hoodoo rock;
    float reach;
    Margin contact;
    Relief relief;
    MaterialId stone, sand, live, dry;
    PartId strata = out.register_part("Bedded eolian sandstone", "geology.bedrock");
    PartId caprock = out.register_part("Varnished caprock", "geology.bedrock");
    PartId fallen = out.register_part("Fallen sandstone blocks", "geology.boulder");
    PartId talus = out.register_part("Sandstone rubble", "geology.talus");
    PartId apron = out.register_part("Talus sand", "terrain.soil");
    PartId grass = out.register_part("Desert bunchgrass", "vegetation.grass");

    Site(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), vegetation(saturate(params.get_float("vegetation", .3f))),
          rock(key.child("butte"), clampf(params.get_float("height", 11), 4, 30),
               clampf(params.get_float("width", 9), 4, 24) / 6.3f, state.weathering),
          reach(8.2f * rock.spread),
          contact(Vec2(-reach), Vec2(reach), .06f, [&](Vec3 p) { return rock(p + up * .15f) < 0; }),
          relief(Vec2(-reach), Vec2(reach), .04f) {
        auto& hint = out.terrain_hint;
        hint.slope_deg = 1.6f;
        hint.relief_amplitude = 0;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.patch_radius = 4.5f * reach;
        hint.preferred_camera_dist = 2.5f * rock.height;
        hint.preferred_target_z = .46f * rock.height;

        auto rockMaterial = out.custom_materials.get(mat_id(B::SierraGranite));
        rockMaterial.name = "navajo_wingate_sandstone";
        // Hematite absorption edge near 550 nm, flat through the near infrared.
        rockMaterial.reflectance =
            Spectrum12({.055f, .064f, .076f, .098f, .158f, .292f, .372f, .402f, .418f, .43f, .418f, .421f});
        rockMaterial.micro_detail = D::SoilGravel;
        rockMaterial.bump_scale = 74;
        rockMaterial.bump_strength = .62f;
        // Porous ground scatters the thin moisture film instead of glinting.
        rockMaterial.coat_roughness = .95f;
        rockMaterial.roughness = .93f;
        rockMaterial.weathering_tint = {.15f, .066f, .036f};
        rockMaterial.density_kg_m3 = 2250;
        rockMaterial.moisture_darkening = .5f;
        stone = out.custom_materials.register_material(rockMaterial);
        auto grit = out.custom_materials.get(mat_id(B::SierraSoil));
        grit.name = "red_talus_sand";
        grit.reflectance = Spectrum12::from_rgb_and_nir({.33f, .142f, .068f}, .37f);
        grit.bump_scale = 95;
        grit.coat_roughness = .95f;
        grit.weathering_tint = {.2f, .09f, .05f};
        sand = out.custom_materials.register_material(grit);
        auto blade = out.custom_materials.get(mat_id(B::LiveGrass));
        blade.name = "galleta_grass";
        blade.reflectance = Spectrum12::from_rgb_and_nir({.115f, .125f, .052f}, .44f);
        live = out.custom_materials.register_material(blade);
        dry = mat_id(B::DryGrass);
    }

    float grade(Vec3 p) const { return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed); }

    void butte() {
        float s = rock.spread, h = .036f * std::sqrt(s * rock.height / 15.7f);
        Mesh m = contour(rock, {{-5.4f * s, -3.4f * s, -.4f}, {4.2f * s, 4.4f * s, 1.05f * rock.height}}, h, .62f, 900);
        m.name = "Differentially eroded sandstone";
        m.default_material = stone;
        m.default_part = strata;
        for (size_t i = 0; i < m.indices.size(); i += 3)
            m.face_parts.push_back(rock.strata(m.positions[m.indices[i]]) > rock.capBase ? caprock : strata);
        out.meshes.push_back(std::move(m));
        out.bounds = geom_ops::compute_asset_bounds(out);
        relief.project(out.meshes[0]);
    }

    void dunes() {
        Vec3 o = rock.offset;
        Vec3 earth = out.custom_materials.get(mat_id(B::SierraSoil)).reflectance.to_linear_srgb();
        auto fade = [&](Vec3 p) { 
            float r = length(p) / reach;
            // Sand thins outward in wind-laid tongues, not along a contour.
            float tongues = 1.5f * fbm(Vec3{p.x * .32f, p.y * .13f, 0} + o, 4) + .55f * fbm(p * 1.3f - o, 3);
            return smoothstep(1.02f, .12f, r + tongues) * smoothstep(1, .42f, r);
        };
        auto height = [&](Vec3 p) {
            float d = contact.at(p);
            float cone = (.62f + .5f * fbm(p * .45f + o, 3)) * std::exp(-.85f * d);
            float rough = .11f * fbm(p * .5f - o, 4) + .012f * gradient_noise(p * 5 + o);
            // Wind ripples run across the open sand and die out on rubble.
            float ripple = .0055f * std::sin(47 * (p.x + .4f * p.y) + 7 * fbm(p * .9f + o, 2)) * smoothstep(.6f, 2, d);
            return grade(p) - .04f + smoothstep(reach, .75f * reach, length(p)) * (.09f + cone + rough + ripple);
        };
        auto color = [&](Vec3 p, Vec3) {
            float d = contact.at(p), patch = fbm(p * .8f + o, 4), grain = fbm(p * 8 + o, 3);
            Vec3 c = lerp({.35f, .125f, .05f}, {.41f, .18f, .085f}, saturate(.5f + 1.6f * patch));
            c = lerp(c, {.24f, .085f, .045f}, .7f * std::exp(-1.1f * d));
            // Dark cryptobiotic crust occupies the stable interspaces.
            c = lerp(c, {.13f, .066f, .042f}, .55f * smoothstep(.1f, .28f, fbm(p * 1.7f - o, 4)) * smoothstep(1, 3, d));
            c = lerp(earth, c, fade(p)) * (1 + .55f * grain);
            return Vec4(c, 1.02f * c.x + .025f);
        };
        Mesh m = sheet(Vec2(-reach), Vec2(reach), .1f, height, color);
        m.name = "Talus cone and sand sheet";
        m.default_material = sand;
        m.default_part = apron;
        relief.project(m);
        out.meshes.push_back(std::move(m));
    }

    void varnish() {
        auto& m = out.meshes[0];
        Vec3 o = rock.offset;
        float age = env.weathering;
        m.vertex_albedo.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i], q = p + o;
            auto& a = m.attrs[i];
            float s = rock.strata(p);
            const Bed& b = rock.bed(s + .02f * fbm(q * 2, 2));
            float grain = fbm(q * 9, 3), broad = fbm(q * .7f, 3);
            float lamina = fbm({q.x * .5f, q.y * .5f, (s + (b.foreset > 0 ? -b.foreset * (p.x * std::cos(b.azimuth) + p.y * std::sin(b.azimuth)) : 0)) * 17}, 3);
            float hollow = saturate(-1.6f * a.curvature) + .7f * (1 - a.ao);
            float edge = saturate(2 * a.curvature) * a.ao;
            Vec3 c = b.color * std::max(.3f, 1 + .75f * lamina + .3f * grain + .25f * broad + .28f * edge - .42f * hollow);
            // Bleached reduction bands follow bedding, not the exposed surface.
            c = lerp(c, Vec3{.5f, .33f, .2f}, .5f * smoothstep(.16f, .3f, fbm({q.x * .3f, q.y * .3f, s * 2.7f}, 3)));
            // Manganese and iron varnish accretes on stable faces fed by runoff.
            float wall = 1 - std::abs(n.z);
            float cap = smoothstep(-.06f, .1f, s - rock.capBase);
            float streak = fbm(q * Vec3{2.6f, 2.6f, .19f}, 4) + .3f * gradient_noise(q * Vec3{11, 11, .5f});
            float below = smoothstep(.45f, 1, s / rock.capBase);
            float coat = smoothstep(-.02f, .22f, streak + .16f * below + .12f * a.drip_factor + .03f) * wall * a.sky_exposure * 2.3f;
            coat = std::max(coat, cap * saturate(.86f + 1.1f * fbm(q * 1.6f, 4) + .2f * n.z - .5f * hollow));
            coat = saturate(coat * (.45f + .85f * age));
            Vec3 patina = lerp({.082f, .036f, .024f}, {.155f, .06f, .034f}, saturate(.5f + 1.7f * grain));
            c = lerp(c, patina, .82f * coat);
            float ir = lerpf(1.03f * c.x + .03f, .17f, .5f * coat);
            // Blown sand and splash redden the lowest half metre.
            float dust = smoothstep(.8f, .05f, p.z - grade(p) + .3f * grain) * .55f + .5f * smoothstep(.5f, .9f, n.z) * (1 - cap);
            c = lerp(c, Vec3{.37f, .135f, .056f} * (1 + .4f * grain), saturate(.8f * dust));
            m.vertex_albedo.emplace_back(vmax(c, Vec3(.012f)), ir);
            a.color_jitter = clampf(1.4f * grain, -1, 1);
            a.height_above_ground = 2;
        }
    }

    void rubble() {
        constexpr int large = 10, small = 7;
        uint32_t first = out.prototypes.size();
        for (int i = 0; i < large + small; ++i) {
            Seed key = seed.child("clast", i);
            Prototype p;
            bool big = i < large;
            p.name = big ? "Joint block" : "Sandstone chip";
            Mesh m = big ? Shard(key, .10f, .2f, 5).mesh(.075f) : Shard(key, .05f, .1f, 5).mesh(.3f);
            m.default_material = stone;
            m.default_part = big ? fallen : talus;
            Vec3 o = Rng(key.child("tone")).unit_sphere() * 9;
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3 v = m.positions[j];
                float lamina = fbm({v.x * .4f + o.x, v.y * .4f, v.z * 7 + o.z}, 3);
                // Preserve bedding relief on the broken edges.
                if (big) m.positions[j] += m.normals[j] * (.09f * lamina * (1 - std::abs(m.normals[j].z)));
                Vec3 c = Vec3{.35f, .115f, .044f} * std::max(.35f, 1 + .9f * lamina + .5f * fbm(v * 4 + o, 3));
                float coat = smoothstep(.02f, .22f, fbm(v * 1.5f - o, 3)) * smoothstep(-.3f, .5f, m.normals[j].z);
                c = lerp(c, {.12f, .05f, .031f}, .6f * coat * env.weathering);
                m.vertex_albedo.emplace_back(c, 1.03f * c.x + .03f);
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        auto place = [&](int variant, Vec3 at, Vec3 scale, float tilt, Rng& r, bool record) {
            float yaw = r.uniform() * kTwoPi;
            float pitch = r.range(-tilt, tilt);
            float roll = r.range(-tilt, tilt);
            Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_y(roll) *
                      Mat4::scale(scale);
            const Mesh& m = out.prototypes[first + variant].meshes[0];
            settle(relief, m, xf, r.range(.25f, .55f));
            if (record) relief.project(m, xf);
            InstanceState st;
            float tone = r.range(.72f, 1.2f);
            float warm = r.range(.82f, 1.25f);
            st.tint_scale = Vec3{tone, tone * warm, tone * warm};
            st.nir_scale = tone;
            out.instances[first + variant].add(xf, st);
        };
        float s = rock.spread;
        int blocks = 0, stones = 0;
        for (int i = 0; i < 6000 && blocks < 34; ++i) {
            Rng r(seed.child("block", i));
            Vec2 v = r.disk() * (.68f * reach);
            Vec3 p{v.x, v.y, 0};
            float d = contact.at(p), radius = s * r.range(.22f, .74f);
            if (d < .55f * radius || !r.chance(.9f * std::exp(-.8f * d))) continue;
            if (relief.at(p) > grade(p) + 1.1f) continue;
            float thick = r.range(.34f, .72f);
            float wide = r.range(.6f, .95f);
            place(r.range_int(0, large - 1), p, Vec3{1, wide, thick} * radius, .33f, r, true);
            ++blocks;
        }
        for (int i = 0; i < 30000 && stones < 620; ++i) {
            Rng r(seed.child("stone", i));
            Vec2 v = r.disk() * (.76f * reach);
            Vec3 p{v.x, v.y, 0};
            float d = contact.at(p);
            if (d < .05f || !r.chance(.95f * std::exp(-1.05f * d) + .012f)) continue;
            if (relief.at(p) > grade(p) + 1.4f) continue;
            float u = r.uniform(), radius = .045f + .21f * u * u * u;
            float thick = r.range(.35f, .8f);
            float wide = r.range(.6f, 1);
            place(r.range_int(0, large - 1), p, Vec3{1, wide, thick} * radius, .45f, r, true);
            ++stones;
        }
        for (int i = 0; i < 24000; ++i) {
            Rng r(seed.child("chip", i));
            Vec2 v = r.disk() * (.95f * reach);
            Vec3 p{v.x, v.y, 0};
            float d = contact.at(p), patch = fbm(p * .8f + rock.offset, 3);
            if (d < .03f || !r.chance(saturate(.95f * std::exp(-.75f * d) + .1f + .7f * patch))) continue;
            if (relief.at(p) > grade(p) + 1.5f) continue;
            float u = r.uniform(), radius = .008f + .042f * u * u * u;
            float thick = r.range(.3f, .75f);
            float wide = r.range(.55f, 1);
            place(large + r.range_int(0, small - 1), p, Vec3{1, wide, thick} * radius, .4f, r, false);
        }
    }

    void bunchgrasses() {
        uint32_t first = out.instances.size();
        float spring = saturate(1 - 3 * std::abs(env.season - .38f));
        for (int i = 0; i < 8; ++i) {
            auto p = bunchgrass(seed.child("tussock", i), 120, .27f + .03f * i, .16f + .55f * spring + .3f * env.moisture, live, dry, grass);
            out.instances.push_back({out.add_prototype(std::move(p)), {}, {}});
        }
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("plant", i));
            Vec2 v = r.disk() * (1.15f * reach);
            Vec3 p{v.x, v.y, 0};
            bool inside = std::max(std::abs(p.x), std::abs(p.y)) < reach - .1f;
            float d = inside ? contact.at(p) : 9;
            float patch = fbm(p * .6f - rock.offset, 3);
            if (d < .35f || !r.chance(vegetation * saturate(.16f + 1.2f * patch))) continue;
            float z = inside ? relief.at(p) : grade(p);
            if (z > grade(p) + .8f || (inside && relief.slope(p, .08f) > .7f)) continue;
            if (r.chance(.93f * env.burn_severity)) continue;
            float size = r.range(.5f, 1.3f);
            float yaw = r.uniform() * kTwoPi;
            p.z = z - .012f;
            InstanceState st;
            st.tint_scale = Vec3{1, .93f, .8f} * r.range(.65f, 1.1f);
            out.instances[first + r.range_int(0, 7)].add(
                Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, size * (1 - .5f * env.snow_load)}), st);
        }
    }

    void generate() {
        butte();
        dunes();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(out, bake);
        // Sheltered fines are dry dust. Leave wetting to the rain state.
        for (auto& a : out.meshes[1].attrs) {
            a.height_above_ground = 2;
            a.drip_factor = 0;
        }
        varnish();
        rubble();
        bunchgrasses();
        out.estimated_mass_kg = 2250 * 14.5 * rock.spread * rock.spread * .5 * rock.height;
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
    out.asset_name = "red_sandstone_hoodoo_butte";
    out.category = "geology.rock";
    Site(out, seed, params, env).generate();
    return !out.meshes.empty();
}
} // namespace

SIERRA_DEFINE_ASSET("red_sandstone_hoodoo_butte", "geology.rock",
                    "Layered red sandstone hoodoo and buttress with varnished caprock over a sandy talus apron", generate)
