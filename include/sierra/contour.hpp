#pragma once

#include "sierra/geom_ops.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace sierra::geom_ops {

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
// far the field departs from a true distance, for skipping empty bricks. Walls
// stay open where the solid leaves the box, which is always below grade.
template <class Field> Mesh contour(const Field& field, AABB box, float h, float slack, size_t debris = 0) {
    constexpr int brick = 8, step = brick / 2;
    std::array<int, 3> n, bricks, blocks;
    for (int a = 0; a < 3; ++a) {
        n[a] = int(std::ceil(box.extent()[a] / h)) + 1;
        bricks[a] = (n[a] + brick - 1) / brick;
        blocks[a] = (n[a] + step - 1) / step;
    }
    const std::array<uint32_t, 3> stride{1, uint32_t(n[0]), uint32_t(n[0] * n[1])};
    auto node = [&](uint32_t i) {
        return box.min + Vec3{float(i % n[0]), float(i / n[0] % n[1]), float(i / stride[2])} * h;
    };
    std::vector<float> value(size_t(stride[2]) * n[2]);
    auto place = [](size_t i, const std::array<int, 3>& size) {
        return std::array<int, 3>{int(i % size[0]), int(i / size[0] % size[1]), int(i / size[0] / size[1])};
    };
    // Calls fn for the nodes of a cube with `width` nodes along each edge.
    auto visit = [&](std::array<int, 3> at, int width, auto&& fn) {
        auto [x0, y0, z0] = at;
        for (int z = z0 * width; z < std::min((z0 + 1) * width, n[2]); ++z)
            for (int y = y0 * width; y < std::min((y0 + 1) * width, n[1]); ++y)
                for (int x = x0 * width; x < std::min((x0 + 1) * width, n[0]); ++x)
                    fn(x, y, z, x + y * stride[1] + z * stride[2]);
    };
    auto first = [&](std::array<int, 3> block) {
        return step * (block[0] + block[1] * stride[1] + block[2] * stride[2]);
    };

    // The field is costly, so only the blocks that the surface enters are evaluated at every node. The others repeat
    // the value of their first node. A piece small enough to slip between those nodes is one that `debris` drops.
    std::vector<uint8_t> settled(size_t(blocks[0]) * blocks[1] * blocks[2]);
    auto index = [&](std::array<int, 3> block) {
        return block[0] + size_t(blocks[0]) * (block[1] + size_t(blocks[1]) * block[2]);
    };
    parallel(size_t(bricks[0]) * bricks[1] * bricks[2], [&](size_t b) {
        auto at = place(b, bricks);
        float mid = field(box.min + (Vec3{float(at[0]), float(at[1]), float(at[2])} + Vec3(.5f)) * (brick * h));
        bool near = std::abs(mid) < 1.05f * brick * h + slack;
        for (int k = 0; k < 8; ++k) {
            std::array<int, 3> block{2 * at[0] + (k & 1), 2 * at[1] + (k >> 1 & 1), 2 * at[2] + (k >> 2)};
            if (block[0] >= blocks[0] || block[1] >= blocks[1] || block[2] >= blocks[2]) continue;
            float v = near ? field(node(first(block))) : mid;
            visit(block, step, [&](int, int, int, uint32_t i) { value[i] = v; });
            settled[index(block)] = !near;
        }
    });
    std::vector<std::array<int, 3>> found;
    // Marks the blocks at all corners of a cube for evaluation if the surface passes between them.
    auto check = [&](int x, int y, int z, int width) {
        auto corners = [&](auto&& fn) {
            for (int k = 0; k < 8; ++k) {
                std::array<int, 3> c{x + (k & 1) * width, y + (k >> 1 & 1) * width, z + (k >> 2) * width};
                if (c[0] < n[0] && c[1] < n[1] && c[2] < n[2]) fn(c);
            }
        };
        int solid = 0, open = 0;
        corners([&](auto& c) { ++(value[c[0] + c[1] * stride[1] + c[2] * stride[2]] < 0 ? solid : open); });
        if (solid && open)
            corners([&](auto& c) {
                std::array<int, 3> block{c[0] / step, c[1] / step, c[2] / step};
                if (!std::exchange(settled[index(block)], true)) found.push_back(block);
            });
    };
    for (int z = 0; z < n[2]; z += step)
        for (int y = 0; y < n[1]; y += step)
            for (int x = 0; x < n[0]; x += step) check(x, y, z, step);
    while (!found.empty()) {
        auto front = std::exchange(found, {});
        parallel(front.size(), [&](size_t k) {
            visit(front[k], step, [&](int, int, int, uint32_t i) { value[i] = field(node(i)); });
        });
        for (auto [bx, by, bz] : front)
            for (int z = std::max(0, bz * step - 1); z < (bz + 1) * step; ++z)
                for (int y = std::max(0, by * step - 1); y < (by + 1) * step; ++y)
                    for (int x = std::max(0, bx * step - 1); x < (bx + 1) * step; ++x) check(x, y, z, 1);
    }

    struct Crossing {
        uint32_t at;
        int axis;
        Vec3 p, normal;
    };
    std::vector<Crossing> hits;
    for (size_t b = 0; b < size_t(bricks[0]) * bricks[1] * bricks[2]; ++b)
        visit(place(b, bricks), brick, [&](int x, int y, int z, uint32_t i) {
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

} // namespace sierra::geom_ops
