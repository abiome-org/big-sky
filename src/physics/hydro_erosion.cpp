#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"

#include <algorithm>
#include <bit>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace sierra::physics {
HydroErosionSolver::HydroErosionSolver(Vec2 lo, Vec2 hi, int cols, int rows) {
    if (rows < 2 || cols < 2 || double(rows) * cols > 16000000 || !(hi.x > lo.x && hi.y > lo.y))
        throw std::invalid_argument("Invalid surface grid");
    dx = (hi.x - lo.x) / cols;
    dy = (hi.y - lo.y) / rows;
    auto half = Vec2(dx, dy) * .5f;
    field.reset_grid(rows, cols, lo + half, hi - half);
    size_t n = field.cell_count();
    bed.resize(n);
    solid.resize(n);
    cells.resize(n);
    hail.resize(n);
    next.resize(n);
}
Vec2 HydroErosionSolver::point(int i) const {
    return {field.min_xy.x + (i % field.cols) * dx, field.max_xy.y - (i / field.cols) * dy};
}
int HydroErosionSolver::locate(Vec2 p) const {
    int x = int(std::floor((p.x - field.min_xy.x) / dx + .5f)),
        y = int(std::floor((field.max_xy.y - p.y) / dy + .5f));
    return x < 0 || y < 0 || x >= field.cols || y >= field.rows ? -1 : y * field.cols + x;
}
Vec2 HydroErosionSolver::upstream_entry() const {
    // Choose the lowest-elevation boundary cell whose terrain slopes inward
    // (an upstream valley mouth rather than a downstream outlet).
    int cols = field.cols, rows = field.rows;
    int best_inward = -1, best_any = -1;
    float z_inward = INFINITY, z_any = INFINITY;
    auto consider = [&](int i, int inside) {
        if (solid[i]) return;
        float zi = ground(i), zin = ground(inside);
        if (zi < z_any) {
            z_any = zi;
            best_any = i;
        }
        if (zi > zin + 1e-4f && zi < z_inward) {
            z_inward = zi;
            best_inward = i;
        }
    };
    for (int x = 0; x < cols; ++x) {
        consider(x, cols + x);
        consider((rows - 1) * cols + x, (rows - 2) * cols + x);
    }
    for (int y = 0; y < rows; ++y) {
        consider(y * cols, y * cols + 1);
        consider(y * cols + cols - 1, y * cols + cols - 2);
    }
    if (best_inward >= 0) return point(best_inward);
    if (best_any >= 0) return point(best_any);
    return (field.min_xy + field.max_xy) * .5f;
}
double HydroErosionSolver::water_volume() const {
    double v = 0;
    for (auto& c : cells) v += c.depth;
    return v * dx * dy;
}
double HydroErosionSolver::sediment_volume() const {
    double v = 0;
    for (auto& c : cells) v += c.suspended + (1. - rheology.porosity) * c.bed_change;
    return v * dx * dy;
}

namespace {
constexpr int tile = 16; // Cells along each side of a tile, which advances as a whole or not at all

// std::cbrt and std::pow in a form that vectorises. Working in double leaves the float result correctly
// rounded but for rare near-ties. x > 0 in the root, x >= 0 and e > 0 in the power.
inline float cube_root(float x) {
    double r = std::bit_cast<float>(std::bit_cast<uint32_t>(x) / 3 + 709921077u);
    for (int k = 0; k < 2; ++k) {
        double t = r * r * r;
        r *= (t + 2. * x) / (2 * t + x);
    }
    return float(r);
}
inline float power(float x, float e) {
    // x = m 2^k with m within sqrt(2) of 1, whose logarithm is a short series in (m - 1) / (m + 1).
    int64_t bits = std::bit_cast<int64_t>(x > 0 ? double(x) : 1.), k = (bits - 0x3fe6a09e667f3bcdll) >> 52;
    double m = std::bit_cast<double>(bits - (k << 52)), s = (m - 1) / (m + 1), q = s * s, log = 0, exp = 1;
    for (int n = 13; n > 0; n -= 2) log = log * q + 1. / n;
    double y = std::clamp(e * (double(k) + 2 / std::numbers::ln2 * s * log), -1000., 1000.), whole = std::floor(y);
    double f = (y - whole - .5) * std::numbers::ln2;
    for (int n = 9; n > 0; --n) exp = 1 + exp * f * (1. / n);
    exp *= std::numbers::sqrt2 * std::bit_cast<double>((int64_t(whole) + 1023) << 52);
    return x > 0 ? float(exp) : 0.f;
}

inline float wave_speed(float depth, float vx, float vy) {
    return depth > 0 ? std::sqrt(vx * vx + vy * vy) + std::sqrt(gravity * depth) : 0.f;
}

// A tile with a margin of one cell, copied into an array per quantity so that compilers vectorise its loops.
struct Patch {
    static constexpr int size = tile + 2;
    enum Kind { Open, Wall, Outlet };
    // What a row of cells `a` passes to its eastern or southern neighbours `b`. Foam is what either side gains.
    struct Faces {
        float water[size], mx[size], my[size], pressure[size], sediment[size], foam_a[size], foam_b[size];
    };
    float depth[size][size], mx[size][size], my[size][size], vx[size][size], vy[size][size];
    float suspended[size][size], foam[size][size], ground[size][size];
    Kind kind[size][size];
    bool all_open = true;

    // x0 and y0 locate the corner of the margin, which can lie outside the grid.
    Patch(const HydroErosionSolver& s, int x0, int y0) {
        const int cols = s.field.cols;
        for (int y = 0; y < size; ++y) {
            const int row = (y0 + y) * cols + x0;
            const bool inside = y0 + y >= 0 && y0 + y < s.field.rows;
            const int first = inside ? std::max(0, -x0) : size, last = inside ? std::min(size, cols - x0) : size;
            for (int x = 0; x < size && last - first < size; ++x) {
                if (x >= first && x < last) continue;
                set(y, x, {});
                ground[y][x] = 0;
                kind[y][x] = s.open_boundaries ? Outlet : Wall;
                all_open = false;
            }
            for (int x = first; x < last; ++x) {
                set(y, x, s.cells[row + x]);
                ground[y][x] = s.ground(row + x);
            }
            int walls = 0;
            for (int x = first; x < last; ++x) {
                kind[y][x] = s.solid[row + x] ? Wall : Open;
                walls |= kind[y][x];
            }
            all_open &= !walls;
            derive_velocity(y);
        }
    }
    void set(int y, int x, const HydroCell& c) {
        depth[y][x] = c.depth;
        mx[y][x] = c.momentum.x;
        my[y][x] = c.momentum.y;
        suspended[y][x] = c.suspended;
        foam[y][x] = c.foam;
    }
    void derive_velocity(int y) {
        for (int x = 0; x < size; ++x) {
            float d = depth[y][x];
            vx[y][x] = d > 1e-5f ? mx[y][x] / d : 0.f;
            vy[y][x] = d > 1e-5f ? my[y][x] / d : 0.f;
        }
    }

    // Hydrostatic reconstruction with a local Lax-Friedrichs flux.
    template <bool south>
    void flux(int ya, float dt, float spacing, Faces& f) const {
        const int yb = ya + south, east = !south;
        for (int x = south; x <= tile; ++x) {
            float da = depth[ya][x], db = depth[yb][x + east], dz = ground[yb][x + east] - ground[ya][x];
            float ax = vx[ya][x], ay = vy[ya][x], bx = vx[yb][x + east], by = vy[yb][x + east];
            float sa = suspended[ya][x], sb = suspended[yb][x + east], fa = foam[ya][x], fb = foam[yb][x + east];
            float l = std::max(0.f, da - std::max(dz, 0.f)), h = std::max(0.f, db + std::min(dz, 0.f));
            float ul = south ? -ay : ax, ur = south ? -by : bx;
            float s = std::max(std::abs(ul) + std::sqrt(gravity * l), std::abs(ur) + std::sqrt(gravity * h));
            float k = .5f * dt / spacing, left = k * l * (ul + s), right = k * h * (ur - s);
            float q = left + right;
            f.water[x] = q;
            f.mx[x] = ax * left + bx * right;
            f.my[x] = ay * left + by * right;
            f.pressure[x] = .5f * k * gravity * (h * h - l * l);
            f.sediment[x] = q * (q >= 0 ? sa : sb) / std::max(1e-9f, q >= 0 ? da : db);
            float aerated = q * (q >= 0 ? fa : fb);
            float jump = dt * std::max(0.f, ul - ur - .12f) * std::min(1.f, 4 * std::min(h, l)) / spacing;
            f.foam_a[x] = -aerated + jump * da;
            f.foam_b[x] = aerated + jump * db;
        }
        if (all_open) return;
        for (int x = south; x <= tile; ++x) {
            const Kind a = kind[ya][x], b = kind[yb][x + east];
            if (a == Open && b == Open) continue;
            f.water[x] = f.mx[x] = f.my[x] = f.pressure[x] = f.sediment[x] = f.foam_a[x] = f.foam_b[x] = 0;
            if (a != Open && b != Open) continue;
            // A wall returns the pressure of the open cell beside it, and an outlet drains the cell.
            const int y = a == Open ? ya : yb, i = a == Open ? x : x + east;
            const float sign = a == Open ? 1 : -1, out = sign * (south ? -vy[y][i] : vx[y][i]);
            const float h = depth[y][i], wave = std::sqrt(gravity * h);
            float& foam_gain = a == Open ? f.foam_a[x] : f.foam_b[x];
            if (a == Wall || b == Wall) {
                f.pressure[x] = sign * (dt * h * out * (out + (std::abs(out) + wave)) / spacing);
                foam_gain = dt * std::max(0.f, out) * h / spacing;
            } else {
                float q = std::min(h, dt * h * std::max(std::max(0.f, out), .5f * wave) / spacing);
                f.water[x] = sign * q;
                f.mx[x] = sign * (vx[y][i] * q);
                f.my[x] = sign * (vy[y][i] * q);
                f.sediment[x] = sign * (q * suspended[y][i] / std::max(1e-9f, h));
                foam_gain = -q * foam[y][i];
            }
        }
    }
};
} // namespace

void HydroErosionSolver::step(float duration, const EulerianFluid3D* air) {
    const auto r = rheology;
    if (!(duration > 0 && std::isfinite(duration) && r.porosity >= 0 && r.porosity < 1 && r.exponent > 0))
        throw std::invalid_argument("Invalid water step or rheology");
    const int n = int(cells.size()), cols = field.cols, rows = field.rows;
    const int across = (cols + tile - 1) / tile, down = (rows + tile - 1) / tile;
    const bool have_air_flow = air && air->grid.nx > 2 && air->grid.ny > 2;
    const bool falling = rain_mm_hr > 0 || snow_mm_hr > 0;
    struct Tile {
        float speed = 0; // Of the fastest wave
        bool wet = false, fed = false, snowy = false;
        bool active = false, settled = false; // Settled tiles are the same in `next` as in `cells`
    };
    std::vector<Tile> tiles(size_t(across) * down);
    std::vector<int> work(tiles.size());
    std::iota(work.begin(), work.end(), 0);
    // Tiles write only their own cells, so the result does not depend on the thread count.
    auto run = [&](auto&& visit) {
        auto range = [&](int begin, int end) {
            for (int k = begin; k < end; ++k) visit(work[k]);
        };
        if (air)
            air->parallel_for(int(work.size()), 16, range);
        else
            range(0, int(work.size()));
    };
    auto each_cell = [&](int t, auto&& visit) {
        const int x0 = t % across * tile, y0 = t / across * tile;
        for (int y = y0; y < std::min(rows, y0 + tile); ++y)
            for (int x = x0; x < std::min(cols, x0 + tile); ++x) visit(y * cols + x);
    };
    auto reaches = [&](const HydroInflow& in, int i) {
        Vec2 dp = point(i) - in.center;
        return in.depth_m > 0 && in.radius_m > 0 && dot(dp, dp) <= in.radius_m * in.radius_m;
    };
    run([&](int t) {
        auto& state = tiles[t];
        each_cell(t, [&](int i) {
            const auto& c = cells[i];
            state.speed = std::max(state.speed, wave_speed(c.depth, c.velocity().x, c.velocity().y));
            state.wet |= c.depth != 0 || c.momentum.x != 0 || c.momentum.y != 0 || c.suspended != 0 || c.foam != 0;
            state.snowy |= c.snow > 0;
            for (const auto& in : inflows) state.fed |= reaches(in, i);
        });
    });
    const bool drifting =
        have_air_flow && (snow_mm_hr > 0 || std::ranges::any_of(tiles, [](const Tile& t) { return t.snowy; }));
    const bool snowing = snow_mm_hr > 0 || drifting;
    // What the air does to a cell. It stands still for the whole step, so this only changes with the ground.
    struct Exposure {
        float ground = NAN, lift = 1;
        Vec2 wind{};
    };
    std::vector<Exposure> exposure(have_air_flow && (falling || drifting) ? n : 0);
    auto lift_over = [&](int i) {
        if (exposure.empty()) return 1.f;
        auto& e = exposure[i];
        if (const float z = ground(i); !solid[i] && e.ground != z) {
            const Vec2 at = point(i);
            e.ground = z;
            if (falling) {
                // Orographic precipitation enhancement on windward slopes, rain shadow in lee
                Vec3 u = air->velocity({at.x, at.y, z + 12.f});
                float uh = std::max(2.f, length(Vec2{u.x, u.y}));
                e.lift = clampf(1.f + .6f * (u.z / uh), .45f, 1.85f);
            }
            if (drifting) {
                Vec3 u = air->velocity({at.x, at.y, z + 1.5f});
                e.wind = {u.x, u.y};
            }
        }
        return e.lift;
    };

    for (double remaining = duration; remaining > 1e-8;) {
        float speed = .01f;
        for (const auto& t : tiles) speed = std::max(speed, t.speed);
        for (const auto& in : inflows)
            if (in.depth_m > 0)
                speed = std::max(speed, length(in.velocity) + std::sqrt(gravity * in.depth_m));
        float dt = std::min(float(remaining), .39f * std::min(dx, dy) / speed);
        if (drifting) dt = std::min(dt, 1.0f);
        remaining -= dt;
        const float rain = dt * rain_mm_hr, snow = dt * snow_mm_hr, decay = std::exp(-1.25f * dt);
        auto advance = [&](int t) {
            const int x0 = t % across * tile - 1, y0 = t / across * tile - 1;
            const int last = std::min(tile, cols - x0 - 1), bottom = std::min(tile, rows - y0 - 1);
            Patch p(*this, x0, y0);
            Patch::Faces side, faces[tile + 1];
            for (int y = 0; y <= bottom; ++y) p.flux<true>(y, dt, dy, faces[y]);
            float lift[p.size], burn[p.size]{}, v[p.size], d[p.size], root[p.size], strain[p.size]{};
            float snow_gain[p.size], bed_gain[p.size], fastest[p.size]{};
            std::ranges::fill(lift, 1.f);
            for (int y = 1; y <= bottom; ++y) {
                const int row = (y0 + y) * cols + x0;
                const auto &north = faces[y - 1], &south = faces[y];
                float *depth = p.depth[y], *mx = p.mx[y], *my = p.my[y], *vx = p.vx[y], *vy = p.vy[y];
                float *suspended = p.suspended[y], *foam = p.foam[y];
                p.flux<false>(y, dt, dx, side);
                for (int x = 1; x <= tile; ++x) {
                    const int w = x - 1;
                    foam[x] = foam[x] * depth[x] + side.foam_b[w] + side.foam_a[x] + north.foam_b[x] + south.foam_a[x];
                    depth[x] = depth[x] + side.water[w] - side.water[x] + north.water[x] - south.water[x];
                    suspended[x] =
                        suspended[x] + side.sediment[w] - side.sediment[x] + north.sediment[x] - south.sediment[x];
                    mx[x] = mx[x] + (side.mx[w] - side.pressure[w]) + (-side.pressure[x] - side.mx[x]) + north.mx[x] -
                            south.mx[x];
                    my[x] = my[x] + side.my[w] - side.my[x] + (north.my[x] + north.pressure[x]) +
                            (south.pressure[x] - south.my[x]);
                }
                for (int x = 1; x <= last; ++x) lift[x] = lift_over(row + x);
                for (int x = 1; x <= tile; ++x) {
                    depth[x] = std::max(0.f, depth[x]) + rain * lift[x] / 3600000;
                    snow_gain[x] = snow * lift[x] / 3600000;
                }
                for (const auto& in : inflows)
                    for (int x = 1; x <= last && tiles[t].fed; ++x) {
                        if (!reaches(in, row + x)) continue;
                        float target = in.depth_m, alpha = saturate(dt * 3.f);
                        if (depth[x] < target) depth[x] = lerpf(depth[x], target, saturate(dt * 4.f));
                        depth[x] = std::max(depth[x], .65f * target);
                        mx[x] = lerpf(mx[x], in.velocity.x * depth[x], alpha);
                        my[x] = lerpf(my[x], in.velocity.y * depth[x], alpha);
                        if (in.sediment > 0) suspended[x] = std::max(suspended[x], in.sediment * depth[x]);
                    }
                p.derive_velocity(y);
                for (int x = 1; x <= tile; ++x) {
                    v[x] = std::sqrt(vx[x] * vx[x] + vy[x] * vy[x]);
                    d[x] = std::max(.002f, depth[x]);
                    root[x] = cube_root(d[x]);
                }
                if (r.consistency != 0)
                    for (int x = 1; x <= tile; ++x) strain[x] = power(v[x] / d[x], r.exponent);
                if (!field.burn_severity.empty()) std::copy_n(&field.burn_severity[row + 1], last, burn + 1);
                for (int x = 1; x <= tile; ++x) {
                    float shear = 1000 * gravity * r.manning * r.manning * v[x] * v[x] / root[x];
                    float stress = r.yield_pa + r.consistency * strain[x];
                    float inertia = 1000 * d[x] * std::max(v[x], 1e-7f);
                    float slow = std::max(0.f, 1 - dt * stress / inertia) / (1 + dt * shear / inertia);
                    // Exner exchange uses one signed solid volume for both reservoirs.
                    float entrain = r.erodibility * std::max(0.f, shear - r.critical_shear_pa * (1 - .8f * burn[x]));
                    float deposit = r.settling_mps * suspended[x] / d[x];
                    float exchange = clampf(dt * (entrain - deposit), -suspended[x],
                                            std::max(0.f, .55f * depth[x] - suspended[x]));
                    float froth = saturate(foam[x] / depth[x] * decay +
                                           dt * .12f * std::max(0.f, v[x] / std::sqrt(gravity * d[x]) - .8f));
                    bool dry = depth[x] < 1e-5f;
                    bed_gain[x] = (dry ? suspended[x] : -exchange) / (1 - r.porosity);
                    suspended[x] = dry ? 0.f : suspended[x] + exchange;
                    mx[x] = dry ? 0.f : mx[x] * slow;
                    my[x] = dry ? 0.f : my[x] * slow;
                    foam[x] = dry ? 0.f : froth;
                }
                // Walls keep their state.
                for (int x = 1; x <= tile && !p.all_open; ++x)
                    if (p.kind[y][x] != Patch::Open) {
                        p.set(y, x, x <= last ? cells[row + x] : HydroCell{});
                        bed_gain[x] = snow_gain[x] = 0;
                    }
                p.derive_velocity(y);
                for (int x = 1; x <= tile; ++x) fastest[x] = std::max(fastest[x], wave_speed(depth[x], vx[x], vy[x]));
                for (int x = 1; x <= last; ++x) {
                    const auto& c = cells[row + x];
                    next[row + x] = {depth[x], {mx[x], my[x]}, suspended[x], c.bed_change + bed_gain[x], foam[x],
                                     c.snow + snow_gain[x]};
                }
            }
            tiles[t].speed = std::ranges::max(fastest);
            tiles[t].wet = tiles[t].speed > 0;
        };
        // Water crosses at most one cell in this time, so a dry tile among dry neighbours stays dry.
        work.clear();
        for (int t = 0; t < int(tiles.size()); ++t) {
            const int x = t % across, y = t / across;
            auto& state = tiles[t];
            state.active = rain_mm_hr > 0 || state.wet || state.fed || (x > 0 && tiles[t - 1].wet) ||
                           (x + 1 < across && tiles[t + 1].wet) || (y > 0 && tiles[t - across].wet) ||
                           (y + 1 < down && tiles[t + across].wet);
            if (state.active || !state.settled) work.push_back(t);
        }
        run([&](int t) {
            if (tiles[t].active)
                advance(t);
            else
                each_cell(t, [&](int i) {
                    next[i] = cells[i];
                    if (snowing && !solid[i]) next[i].snow += snow * lift_over(i) / 3600000;
                });
            tiles[t].settled = !tiles[t].active && !snowing;
        });
        if (drifting) {
            for (int i = 0; i < n; ++i) {
                if (solid[i] || cells[i].snow <= 0) continue;
                auto u = exposure[i].wind;
                float drift = std::max(0.f, length(u) - 5);
                if (drift <= 0) continue;
                int dest = i;
                if (std::abs(u.x) > std::abs(u.y)) {
                    if (u.x > 0 ? i % cols + 1 < cols : i % cols > 0) dest += u.x > 0 ? 1 : -1;
                } else if (u.y > 0 ? i >= cols : i + cols < n)
                    dest += u.y > 0 ? -cols : cols;
                if (dest != i && !solid[dest]) {
                    float rise = (ground(dest) + cells[dest].snow - ground(i) - cells[i].snow) / std::min(dx, dy);
                    float mass = cells[i].snow * saturate(dt * .002f * drift * drift * clampf(1 - rise, 0, 2));
                    next[i].snow -= mass;
                    next[dest].snow += mass;
                }
            }
        }
        cells.swap(next);
    }
}

void HydroErosionSolver::export_field() {
    auto& f = field;
    for (auto v : {&f.water_depth_m, &f.water_vel_x, &f.water_vel_y, &f.water_turbidity, &f.snow_depth_m,
                   &f.hail_cover, &f.debris_cover, &f.wetness})
        v->resize(cells.size());
    for (size_t i = 0; i < cells.size(); ++i) {
        auto& c = cells[i];
        auto v = c.velocity();
        f.water_depth_m[i] = c.depth;
        f.water_vel_x[i] = v.x;
        f.water_vel_y[i] = v.y;
        f.water_turbidity[i] = saturate(c.suspended / std::max(.0001f, .1f * c.depth));
        f.snow_depth_m[i] = c.snow;
        f.hail_cover[i] = i < hail.size() ? saturate(hail[i]) : 0.f;
        f.debris_cover[i] = std::max(f.debris_cover[i], saturate(8 * c.bed_change));
        f.wetness[i] = std::max(f.wetness[i], saturate(24 * c.depth));
    }
}

Mesh HydroErosionSolver::water_mesh(MaterialLibrary& lib, double time) const {
    Mesh mesh;
    mesh.default_part = 4;
    mesh.name = "flowing water";
    float load = 0;
    int wet = 0;
    for (const auto& c : cells)
        if (c.depth > .004f) {
            load += saturate(12 * c.suspended / c.depth);
            ++wet;
        }
    if (!wet) return mesh;
    float mud = load / wet;
    auto water = lib.get(mat_id(BuiltinMaterial::ShallowWater));
    water.name = "sediment suspension";
    water.reflectance =
        Spectrum12::from_rgb_and_nir(lerp({.026f, .069f, .065f}, {.115f, .069f, .033f}, mud), .035f);
    water.transmittance = Spectrum12::from_rgb_and_nir(lerp({.5f, .64f, .6f}, {.015f, .007f, .004f}, mud), .003f);
    water.bump_strength = .058f;
    water.bump_scale = 5.1f;
    water.roughness = .028f + .033f * mud;
    mesh.default_material = lib.set_material(water);
    auto foam = lib.get(mat_id(BuiltinMaterial::LimeMortar));
    foam.name = "aerated floodwater";
    foam.reflectance = Spectrum12::from_rgb_and_nir({.62f, .56f, .42f}, .35f);
    auto foam_id = lib.set_material(foam);
    // Extrapolate wet stage into a one-cell dry apron. The terrain itself
    // clips the submerged edge, so no grid-aligned bank or trunk holes appear.
    std::vector<float> stage(cells.size()), froth(cells.size()), vx(cells.size()), vy(cells.size());
    int cols = field.cols;
    for (int i = 0; i < int(cells.size()); ++i) {
        auto& c = cells[i];
        stage[i] = ground(i) + c.depth;
        froth[i] = c.foam;
        vx[i] = c.velocity().x;
        vy[i] = c.velocity().y;
        if (c.depth > .003f) continue;
        float sum = 0;
        int m = 0;
        for (int d : {-cols, -1, 1, cols}) {
            int j = i + d;
            if (j < 0 || j >= int(cells.size()) || std::abs(i % cols - j % cols) > 1 || cells[j].depth <= .003f)
                continue;
            sum += ground(j) + cells[j].depth;
            ++m;
        }
        stage[i] = m ? sum / m : ground(i) - .10f;
        if (!solid[i]) stage[i] = std::min(stage[i], ground(i) - .045f);
    }
    int max_sub = std::max(1, 512 / std::max(1, std::max(cols, field.rows) - 1));
    int sub = std::clamp(int(std::ceil(std::max(dx, dy) / .09f)), 1, std::min(8, max_sub));
    int width = (cols - 1) * sub + 1, height = (field.rows - 1) * sub + 1;
    // A bilinear surface has a pointed crest at each stagnation cell.
    // Use a bounded quadratic B-spline for the rendered stage, leaving
    // the finite-volume depths and momentum unchanged.
    auto weights = [sub](int n, int cell) {
        float u = float(n - sub * cell) / sub;
        return std::array{.5f * (.5f - u) * (.5f - u), .75f - u * u, .5f * (.5f + u) * (.5f + u)};
    };
    auto surface = [&](int x, int y) {
        int cx = (x + sub / 2) / sub, cy = (y + sub / 2) / sub;
        auto wx = weights(x, cx), wy = weights(y, cy);
        float base = stage[cy * cols + cx], offset = 0;
        for (int j = 0; j < 3; ++j) {
            int row = std::clamp(cy + j - 1, 0, field.rows - 1) * cols;
            for (int k = 0; k < 3; ++k)
                offset += wy[j] * wx[k] * (stage[row + std::clamp(cx + k - 1, 0, cols - 1)] - base);
        }
        return base + offset;
    };
    std::vector<int> rows(2 * width, -1);
    float t = float(time);
    for (int y = 0; y < height; ++y) {
        int row = (y % 2) * width, prev = width - row;
        for (int x = 0; x < width; ++x) {
            int i = std::min(y / sub, field.rows - 2) * cols + std::min(x / sub, cols - 2);
            rows[row + x] = -1;
            Vec2 p{field.min_xy.x + x * dx / sub, field.max_xy.y - y * dy / sub};
            bool use = false;
            for (int j : {i, i + 1, i + cols, i + cols + 1}) use |= cells[j].depth > .003f;
            if (!use) continue;
            Vec2 v{field.sample(vx, p), field.sample(vy, p)};
            float f = field.sample(froth, p);
            // Decorrelate the short crests with a slowly advected turbulent
            // displacement. Use the velocity field only for local phase
            // speed, avoiding discontinuous phase jumps at flow reversals.
            Vec2 q = p - v * (.19f * std::sin(t * .64f));
            Vec3 coord{q.x, q.y, .62f * t};
            Vec2 warp{fbm(coord * .49f, 3), fbm(coord * .52f + Vec3(22), 3)};
            q += warp * .84f;
            float ripples = .34f * std::sin(4.2f * q.x + 1.3f * q.y - 2.1f * t) +
                            .19f * std::sin(6.8f * q.y - 2.6f * q.x - 3.4f * t) +
                            .77f * fbm({q.x * 1.7f, q.y * 1.1f, t * .84f}, 3);
            float curl = fbm(coord * Vec3{1.5f, 3.7f, 1.4f}, 3);
            float z = surface(x, y) + ripples * (.005f + .009f * std::min(3.f, length(v)) + .049f * f) +
                      .025f * f * curl;
            int id = int(mesh.positions.size());
            rows[row + x] = id;
            mesh.positions.push_back({p.x, p.y, z});
            mesh.uvs.push_back(p);
            if (!x || !y) continue;
            int a = rows[prev + x - 1], b = rows[prev + x], c = rows[row + x - 1];
            if (a < 0 || b < 0 || c < 0) continue;
            auto mat = f > .24f && curl + .16f * ripples > .62f - .43f * f ? foam_id : mesh.default_material;
            mesh.indices.insert(mesh.indices.end(),
                                {uint32_t(a), uint32_t(c), uint32_t(b), uint32_t(b), uint32_t(c), uint32_t(id)});
            mesh.face_materials.insert(mesh.face_materials.end(), 2, mat);
        }
    }
    geom_ops::compute_normals(mesh);
    return mesh;
}
} // namespace sierra::physics
