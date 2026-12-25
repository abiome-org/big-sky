#include "sierra/physics.hpp"
#include "workers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace sierra::physics {
namespace {
size_t cell_count(const Grid3& g) {
    if (g.nx < 2 || g.ny < 2 || g.nz < 2 || !(g.dx > 0) || double(g.nx) * g.ny * g.nz > 32000000)
        throw std::invalid_argument("Invalid or excessive air grid");
    if (!g.z_edges.empty()) {
        if (int(g.z_edges.size()) != g.nz + 1 || g.origin.z != g.z_edges.front())
            throw std::invalid_argument("Invalid air grid edges");
        for (int z = 0; z < g.nz; ++z)
            if (!(g.dz(z) > 0)) throw std::invalid_argument("Unordered air grid edges");
    }
    return size_t(g.nx) * g.ny * g.nz;
}

float vertical_index(const Grid3& g, float z) {
    if (g.z_edges.empty()) return (z - g.origin.z) / g.dx - .5f;
    if (z <= g.height(0)) return 0.f;
    if (z >= g.height(g.nz - 1)) return float(g.nz - 1);
    int k = g.layer(z);
    if (z < g.height(k) && k > 0) --k;
    int next = std::min(g.nz - 1, k + 1);
    float span = std::max(1e-5f, g.height(next) - g.height(k));
    return k + saturate((z - g.height(k)) / span);
}

AirCell sample_cell(const Grid3& g, const std::vector<AirCell>& src, Vec3 p) {
    float fx = clampf((p.x - g.origin.x) / g.dx - .5f, 0.f, float(g.nx - 1));
    float fy = clampf((p.y - g.origin.y) / g.dx - .5f, 0.f, float(g.ny - 1));
    float fz = clampf(vertical_index(g, p.z), 0.f, float(g.nz - 1));
    int x0 = std::min(int(fx), g.nx - 2), y0 = std::min(int(fy), g.ny - 2), z0 = std::min(int(fz), g.nz - 2);
    float tx = fx - x0, ty = fy - y0, tz = fz - z0;
    auto lerp_cell = [](const AirCell& a, const AirCell& b, float t) {
        return AirCell{
            a.velocity + (b.velocity - a.velocity) * t,
            lerpf(a.temperature_k, b.temperature_k, t),
        };
    };
    auto row = [&](int y, int z) {
        return lerp_cell(src[g.index(x0, y, z)], src[g.index(x0 + 1, y, z)], tx);
    };
    auto plane = [&](int z) { return lerp_cell(row(y0, z), row(y0 + 1, z), ty); };
    return lerp_cell(plane(z0), plane(z0 + 1), tz);
}
} // namespace

Grid3 Grid3::stretched(AABB box, float spacing, float fine_depth) {
    auto e = box.extent();
    int nx = std::max(2, int(std::ceil(e.x / spacing)));
    int ny = std::max(2, int(std::ceil(e.y / spacing)));
    std::vector<float> edges{box.min.z};
    float step = spacing;
    while (edges.back() < box.max.z) {
        edges.push_back(edges.back() + step);
        if (edges.back() - box.min.z >= fine_depth) step = std::min(step * 1.18f, 4 * spacing);
    }
    return {box.min, nx, ny, int(edges.size()) - 1, spacing, std::move(edges)};
}

int Grid3::layer(float z) const {
    if (z_edges.empty()) return std::clamp(int(std::floor((z - origin.z) / dx)), 0, nz - 1);
    auto it = std::upper_bound(z_edges.begin(), z_edges.end(), z);
    return std::clamp(int(it - z_edges.begin()) - 1, 0, nz - 1);
}

int Grid3::locate(Vec3 p) const {
    int x = int(std::floor((p.x - origin.x) / dx));
    int y = int(std::floor((p.y - origin.y) / dx));
    if (x < 0 || x >= nx || y < 0 || y >= ny || p.z < edge(0) || p.z >= edge(nz)) return -1;
    return index(x, y, layer(p.z));
}

struct EulerianFluid3D::Workspace {
    Workers pool;
    std::vector<AirCell> scratch;
    // Relaxation updates the cells with x + y + z even from those with it odd, and back. Each half is stored
    // apart so that its cells are contiguous, inside a border of zeros.
    struct Half {
        std::vector<float> pressure, divergence, diagonal;
    };
    std::array<Half, 2> halves;
    int line, sheet;
    double time = 0;

    Workspace(const Grid3& g, int threads)
        : pool(threads), scratch(cell_count(g)), line((g.nx + 1) / 2 + 2), sheet(line * (g.ny + 2)) {
        for (auto& half : halves)
            for (auto field : {&half.pressure, &half.divergence, &half.diagonal})
                field->resize(size_t(sheet) * (g.nz + 2));
    }
    int index(int x, int y, int z) const { return (z + 1) * sheet + (y + 1) * line + 1 + x / 2; }
    float pressure(int x, int y, int z) const { return halves[(x + y + z) & 1].pressure[index(x, y, z)]; }
};

EulerianFluid3D::EulerianFluid3D(Grid3 g, Vec3 v, int threads)
    : work(std::make_unique<Workspace>(g, threads)), grid(std::move(g)), wind(v),
      cells(size_t(grid.nx) * grid.ny * grid.nz), solid(cells.size(), 0), canopy_drag(cells.size(), 0),
      open_volume(cells.size(), 1) {
    for (auto& c : cells) {
        c.velocity = wind;
        c.temperature_k = ambient_k;
    }
}

EulerianFluid3D::~EulerianFluid3D() = default;

int EulerianFluid3D::worker_count() const { return work->pool.size(); }

void EulerianFluid3D::parallel_for(int n, int grain, const std::function<void(int, int)>& task) const {
    work->pool.run(n, grain, task);
}

void EulerianFluid3D::set_wind(Vec3 next) { wind = next; }

Vec3 EulerianFluid3D::velocity(Vec3 p) const {
    if (grid.locate(p) < 0) return wind;
    return sample_cell(grid, cells, p).velocity;
}

void EulerianFluid3D::add_combustion(int i, float energy_kj) {
    if (i < 0 || i >= int(cells.size()) || solid[i]) return;
    int z = i / (grid.nx * grid.ny);
    float vol = grid.dx * grid.dx * grid.dz(z) * std::max(.1f, open_volume[i]);
    // Dry air Cp ~ 1.005 kJ/(kg K), rho ~ 1.15 kg/m^3.
    float dT = energy_kj / std::max(1.f, vol * 1.15f * 1.005f);
    cells[i].temperature_k = std::min(1800.f, cells[i].temperature_k + dT);
}

float EulerianFluid3D::divergence_rms() const {
    double sum = 0;
    size_t count = 0;
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float inv_dx = 1.f / grid.dx;
    auto face = [&](int i, int xx, int yy, int zz, int axis) {
        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz) return wind[axis];
        int j = grid.index(xx, yy, zz);
        if (solid[j]) return 0.f;
        return .5f * (cells[i].velocity[axis] + cells[j].velocity[axis]);
    };
    for (int z = 0; z < nz; ++z) {
        float inv_dz = 1.f / grid.dz(z);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                int i = grid.index(x, y, z);
                if (solid[i]) continue;
                float ux = (face(i, x + 1, y, z, 0) - face(i, x - 1, y, z, 0)) * inv_dx;
                float uy = (face(i, x, y + 1, z, 1) - face(i, x, y - 1, z, 1)) * inv_dx;
                float uz = (face(i, x, y, z + 1, 2) - face(i, x, y, z - 1, 2)) * inv_dz;
                double d = ux + uy + uz;
                sum += d * d;
                ++count;
            }
    }
    return count ? float(std::sqrt(sum / count)) : 0.f;
}

void EulerianFluid3D::project(int iterations) {
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const float dx = grid.dx, inv_dx = 1.f / dx, inv_dx2 = inv_dx * inv_dx;
    for (int i = 0; i < int(cells.size()); ++i)
        if (solid[i]) cells[i].velocity = {};

    auto face = [&](int i, int xx, int yy, int zz, int axis) {
        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz) return wind[axis];
        int j = grid.index(xx, yy, zz);
        if (solid[j]) return 0.f;
        return .5f * (cells[i].velocity[axis] + cells[j].velocity[axis]);
    };

    parallel_for(nz, 2, [&](int z0, int z1) {
        for (int z = z0; z < z1; ++z) {
            const float inv_dz = 1.f / grid.dz(z), inv_dz2 = 1.f / (grid.dz(z) * grid.dz(z));
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    int i = grid.index(x, y, z), k = work->index(x, y, z);
                    auto& half = work->halves[(x + y + z) & 1];
                    // An infinite diagonal holds the pressure at zero.
                    half.pressure[k] = half.divergence[k] = 0;
                    half.diagonal[k] = INFINITY;
                    if (solid[i]) continue;
                    float ux = (face(i, x + 1, y, z, 0) - face(i, x - 1, y, z, 0)) * inv_dx;
                    float uy = (face(i, x, y + 1, z, 1) - face(i, x, y - 1, z, 1)) * inv_dx;
                    float uz = (face(i, x, y, z + 1, 2) - face(i, x, y, z - 1, 2)) * inv_dz;
                    half.divergence[k] = ux + uy + uz;
                    float diag = 0;
                    if (x == 0 || !solid[i - 1]) diag += inv_dx2;
                    if (x + 1 == nx || !solid[i + 1]) diag += inv_dx2;
                    if (y == 0 || !solid[i - nx]) diag += inv_dx2;
                    if (y + 1 == ny || !solid[i + nx]) diag += inv_dx2;
                    if (z == 0 || !solid[i - nx * ny]) diag += inv_dz2;
                    if (z + 1 == nz || !solid[i + nx * ny]) diag += inv_dz2;
                    if (diag > 0) half.diagonal[k] = diag;
                }
        }
    });

    // Walls and the border hold zero pressure, so every cell can take the same sum over its neighbours.
    const int line = work->line, sheet = work->sheet;
    for (int it = 0; it < std::max(1, iterations); ++it)
        for (int parity = 0; parity < 2; ++parity)
            parallel_for(nz, 2, [&](int z0, int z1) {
                for (int z = z0; z < z1; ++z) {
                    const float inv_dz2 = 1.f / (grid.dz(z) * grid.dz(z));
                    for (int y = 0; y < ny; ++y) {
                        const int first = (y + z + parity) & 1, count = (nx - first + 1) / 2;
                        const int row = work->index(0, y, z);
                        auto& half = work->halves[parity];
                        float* p = &half.pressure[row];
                        const float *div = &half.divergence[row], *diag = &half.diagonal[row];
                        const float *q = &work->halves[!parity].pressure[row], *west = q + first - 1, *east = q + first;
                        for (int k = 0; k < count; ++k)
                            p[k] = (inv_dx2 * west[k] + inv_dx2 * east[k] + inv_dx2 * q[k - line] +
                                    inv_dx2 * q[k + line] + inv_dz2 * q[k - sheet] + inv_dz2 * q[k + sheet] - div[k]) /
                                   diag[k];
                    }
                }
            });

    auto& updated = work->scratch;
    parallel_for(nz, 2, [&](int z0, int z1) {
        for (int z = z0; z < z1; ++z) {
            float inv_dz = 1.f / grid.dz(z);
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    int i = grid.index(x, y, z);
                    updated[i] = cells[i];
                    if (solid[i]) {
                        updated[i].velocity = {};
                        continue;
                    }
                    const float p = work->pressure(x, y, z);
                    auto corr = [&](int xx, int yy, int zz, int axis, float inv_h, float sign) {
                        if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz)
                            return wind[axis] - sign * (0.f - p) * inv_h;
                        int j = grid.index(xx, yy, zz);
                        if (solid[j]) return 0.f;
                        return .5f * (cells[i].velocity[axis] + cells[j].velocity[axis]) -
                               sign * (work->pressure(xx, yy, zz) - p) * inv_h;
                    };
                    updated[i].velocity.x = .5f * (corr(x + 1, y, z, 0, inv_dx, 1.f) + corr(x - 1, y, z, 0, inv_dx, -1.f));
                    updated[i].velocity.y = .5f * (corr(x, y + 1, z, 1, inv_dx, 1.f) + corr(x, y - 1, z, 1, inv_dx, -1.f));
                    updated[i].velocity.z = .5f * (corr(x, y, z + 1, 2, inv_dz, 1.f) + corr(x, y, z - 1, 2, inv_dz, -1.f));
                }
        }
    });
    cells.swap(updated);
}

void EulerianFluid3D::step(float dt) {
    if (!(dt > 0 && std::isfinite(dt))) throw std::invalid_argument("Invalid air time step");
    const int n = int(cells.size());
    const int nx = grid.nx, ny = grid.ny;

    // 1. Buoyancy, canopy drag, cooling, and inflow relaxation.
    parallel_for(n, 2048, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            if (solid[i]) {
                cells[i].velocity = {};
                cells[i].temperature_k = ambient_k;
                continue;
            }
            auto& c = cells[i];
            float dT = c.temperature_k - ambient_k;
            c.velocity.z += dt * gravity * (dT / std::max(200.f, ambient_k));
            float drag = canopy_drag[i] * length(c.velocity);
            if (drag > 0.f) c.velocity = c.velocity * (1.f / (1.f + dt * drag));
            c.temperature_k = ambient_k + dT * std::exp(-dt * 0.08f);
        }
    });

    // 2. Semi-Lagrangian advection.
    auto& next = work->scratch;
    parallel_for(n, 2048, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            if (solid[i]) {
                next[i] = cells[i];
                continue;
            }
            int x = i % nx, y = i / nx % ny, z = i / (nx * ny);
            Vec3 pos = grid.center(i);
            Vec3 back = pos - cells[i].velocity * dt;
            bool outside = grid.locate(back) < 0;
            AirCell adv = outside ? AirCell{wind, ambient_k} : sample_cell(grid, cells, back);
            // Enforce ambient wind along upwind lateral boundaries.
            bool upwind = (x == 0 && wind.x > 0) || (x == nx - 1 && wind.x < 0) ||
                          (y == 0 && wind.y > 0) || (y == ny - 1 && wind.y < 0);
            if (upwind) {
                adv.velocity = lerp(adv.velocity, wind, saturate(dt * 2.f));
                adv.temperature_k = lerpf(adv.temperature_k, ambient_k, saturate(dt * 2.f));
            }
            if (z == 0 && adv.velocity.z < 0) adv.velocity.z = 0;
            next[i] = adv;
        }
    });
    cells.swap(next);

    // 3. Divergence-free projection.
    project(pressure_iterations);
    work->time += dt;
}

} // namespace sierra::physics
