#include "sierra/physics.hpp"
#include "sierra/geom_ops.hpp"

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

void HydroErosionSolver::step(float duration, const EulerianFluid3D* air) {
    auto& r = rheology;
    if (!(duration > 0 && std::isfinite(duration) && r.porosity >= 0 && r.porosity < 1 && r.exponent > 0))
        throw std::invalid_argument("Invalid water step or rheology");
    int n = int(cells.size()), cols = field.cols;
    const bool have_air_flow = air && air->grid.nx > 2 && air->grid.ny > 2;
    bool has_snow_src = snow_mm_hr > 0;
    for (double remaining = duration; remaining > 1e-8;) {
        float speed = .01f;
        bool any_snow = has_snow_src;
        for (auto& c : cells) {
            if (c.depth > 0) speed = std::max(speed, length(c.velocity()) + std::sqrt(gravity * c.depth));
            any_snow |= c.snow > 0;
        }
        for (const auto& in : inflows)
            if (in.depth_m > 0)
                speed = std::max(speed, length(in.velocity) + std::sqrt(gravity * in.depth_m));
        float dt = std::min(float(remaining), .39f * std::min(dx, dy) / speed);
        if (any_snow && have_air_flow) dt = std::min(dt, 1.0f);
        remaining -= dt;
        // Hydrostatic reconstruction with a local Lax-Friedrichs flux.
        // Gather each cell's four faces symmetrically so parallel updates are
        // race-free, strictly conservative, and thread-count deterministic.
        struct FaceFlux {
            float q = 0, sed = 0, foam_i = 0, foam_j = 0;
            Vec2 mom_i{}, mom_j{};
        };
        auto wall_flux = [&](int i, Vec2 outward, float spacing) {
            FaceFlux f{};
            if (solid[i] || cells[i].depth <= 0) return f;
            float h = cells[i].depth, u = dot(cells[i].velocity(), outward);
            float spd = std::abs(u) + std::sqrt(gravity * h);
            f.mom_i = outward * (-dt * h * u * (u + spd) / spacing);
            f.foam_i = dt * std::max(0.f, u) * h / spacing;
            return f;
        };
        auto open_flux = [&](int i, Vec2 outward, float spacing) {
            FaceFlux f{};
            if (solid[i] || cells[i].depth <= 0) return f;
            auto& a = cells[i];
            float h = a.depth;
            Vec2 u = a.velocity();
            float un = std::max(0.f, dot(u, outward));
            float q_rate = std::max(un, .5f * std::sqrt(gravity * h));
            float q = std::min(h, dt * h * q_rate / spacing);
            f.q = q;
            f.mom_i = u * (-q);
            f.sed = q * a.suspended / std::max(1e-9f, h);
            f.foam_i = -q * a.foam;
            return f;
        };
        auto pair_flux = [&](int i, int j, Vec2 normal, float spacing) {
            FaceFlux f{};
            if (solid[i] || solid[j]) {
                if (!solid[i]) {
                    auto w = wall_flux(i, normal, spacing);
                    f.mom_i = w.mom_i;
                    f.foam_i = w.foam_i;
                }
                if (!solid[j]) {
                    auto w = wall_flux(j, normal * (-1), spacing);
                    f.mom_j = w.mom_i;
                    f.foam_j = w.foam_i;
                }
                return f;
            }
            const auto& a = cells[i];
            const auto& b = cells[j];
            if (a.depth + b.depth <= 0) return f;
            float dz = ground(j) - ground(i);
            float l = std::max(0.f, a.depth - std::max(dz, 0.f));
            float h = std::max(0.f, b.depth + std::min(dz, 0.f));
            Vec2 u = a.velocity(), v = b.velocity();
            float ul = dot(u, normal), ur = dot(v, normal);
            float s = std::max(std::abs(ul) + std::sqrt(gravity * l), std::abs(ur) + std::sqrt(gravity * h));
            float k = .5f * dt / spacing, left = k * l * (ul + s), right = k * h * (ur - s);
            float q = left + right;
            Vec2 advected = u * left + v * right;
            Vec2 pressure = normal * (.5f * k * gravity * (h * h - l * l));
            f.q = q;
            f.mom_i = pressure * (-1) - advected;
            f.mom_j = advected - pressure;
            const auto& upstream = q >= 0 ? a : b;
            f.sed = q * upstream.suspended / std::max(1e-9f, upstream.depth);
            float aerated = q * upstream.foam;
            float jump = dt * std::max(0.f, ul - ur - .12f) * std::min(1.f, 4 * std::min(h, l)) / spacing;
            f.foam_i = -aerated + jump * a.depth;
            f.foam_j = aerated + jump * b.depth;
            return f;
        };
        auto update_range = [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                auto c = cells[i];
                if (solid[i]) {
                    next[i] = c;
                    continue;
                }
                c.foam *= c.depth;
                int x = i % cols;
                // West face
                if (x == 0) {
                    auto f = open_boundaries ? open_flux(i, {-1, 0}, dx) : wall_flux(i, {-1, 0}, dx);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                } else {
                    auto f = pair_flux(i - 1, i, {1, 0}, dx);
                    c.depth += f.q;
                    c.momentum += f.mom_j;
                    c.suspended += f.sed;
                    c.foam += f.foam_j;
                }
                // East face
                if (x + 1 < cols) {
                    auto f = pair_flux(i, i + 1, {1, 0}, dx);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                } else {
                    auto f = open_boundaries ? open_flux(i, {1, 0}, dx) : wall_flux(i, {1, 0}, dx);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                }
                // North face (+Y outward)
                if (i < cols) {
                    auto f = open_boundaries ? open_flux(i, {0, 1}, dy) : wall_flux(i, {0, 1}, dy);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                } else {
                    auto f = pair_flux(i - cols, i, {0, -1}, dy);
                    c.depth += f.q;
                    c.momentum += f.mom_j;
                    c.suspended += f.sed;
                    c.foam += f.foam_j;
                }
                // South face (-Y outward)
                if (i + cols < n) {
                    auto f = pair_flux(i, i + cols, {0, -1}, dy);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                } else {
                    auto f = open_boundaries ? open_flux(i, {0, -1}, dy) : wall_flux(i, {0, -1}, dy);
                    c.depth -= f.q;
                    c.momentum += f.mom_i;
                    c.suspended -= f.sed;
                    c.foam += f.foam_i;
                }
                // Orographic precipitation enhancement on windward slopes, rain shadow in lee
                float oro = 1.f;
                if (have_air_flow && (rain_mm_hr > 0 || snow_mm_hr > 0)) {
                    Vec2 p = point(i);
                    Vec3 u = air->velocity({p.x, p.y, ground(i) + 12.f});
                    float uh = std::max(2.f, length(Vec2{u.x, u.y}));
                    oro = clampf(1.f + .6f * (u.z / uh), .45f, 1.85f);
                }
                c.depth = std::max(0.f, c.depth) + dt * rain_mm_hr * oro / 3600000;
                c.snow += dt * snow_mm_hr * oro / 3600000;
                if (!inflows.empty()) {
                    Vec2 p = point(i);
                    for (const auto& in : inflows) {
                        if (in.depth_m <= 0 || in.radius_m <= 0) continue;
                        Vec2 dp = p - in.center;
                        if (dot(dp, dp) <= in.radius_m * in.radius_m) {
                            float target = in.depth_m;
                            if (c.depth < target) c.depth = lerpf(c.depth, target, saturate(dt * 4.f));
                            c.depth = std::max(c.depth, .65f * target);
                            Vec2 target_mom = in.velocity * c.depth;
                            float alpha = saturate(dt * 3.f);
                            c.momentum = c.momentum + (target_mom - c.momentum) * alpha;
                            if (in.sediment > 0) c.suspended = std::max(c.suspended, in.sediment * c.depth);
                        }
                    }
                }
                if (c.depth < 1e-5f) {
                    c.momentum = {};
                    c.bed_change += c.suspended / (1 - r.porosity);
                    c.suspended = 0;
                    c.foam = 0;
                    next[i] = c;
                    continue;
                }
                float v = length(c.velocity()), d = std::max(.002f, c.depth);
                float shear = 1000 * gravity * r.manning * r.manning * v * v / std::cbrt(d);
                float stress = r.yield_pa + r.consistency * std::pow(v / d, r.exponent);
                c.momentum *= std::max(0.f, 1 - dt * stress / (1000 * d * std::max(v, 1e-7f))) /
                              (1 + dt * shear / (1000 * d * std::max(v, 1e-7f)));
                // Exner exchange uses one signed solid volume for both reservoirs.
                float burn = field.burn_severity.empty() ? 0 : field.burn_severity[i];
                float entrain = r.erodibility * std::max(0.f, shear - r.critical_shear_pa * (1 - .8f * burn));
                float deposit = r.settling_mps * c.suspended / d;
                float exchange =
                    clampf(dt * (entrain - deposit), -c.suspended, std::max(0.f, .55f * c.depth - c.suspended));
                c.suspended += exchange;
                c.bed_change -= exchange / (1 - r.porosity);
                c.foam = saturate(c.foam / c.depth * std::exp(-1.25f * dt) +
                                  dt * .12f * std::max(0.f, v / std::sqrt(gravity * d) - .8f));
                next[i] = c;
            }
        };
        if (air && n >= 2048)
            air->parallel_for(n, 256, update_range);
        else
            update_range(0, n);
        if (any_snow && have_air_flow) {
            for (int i = 0; i < n; ++i) {
                if (solid[i] || cells[i].snow <= 0) continue;
                auto p = point(i);
                auto u = air->velocity({p.x, p.y, ground(i) + 1.5f});
                float drift = std::max(0.f, length(Vec2{u.x, u.y}) - 5);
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
