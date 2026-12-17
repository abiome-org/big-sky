#include "sierra/physics.hpp"
#include "sierra/rng.hpp"

#include <bit>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace sierra::physics {
namespace {
constexpr float sigma = 5.670374419e-8f;
float fourth(float v) {
    return v * v * v * v;
}
bool active(const Fuel& f) {
    return f.arrival >= 0 && f.consumed < 1;
}
bool ignite_fuel(Fuel& f, float time) {
    if (f.arrival >= 0 || f.kg_m2 <= 0 || f.moisture >= .3f) return false;
    f.arrival = time;
    f.temperature_k = std::max(f.temperature_k, 700.f);
    return true;
}

struct Bed {
    float sav, bulk, load, flaming_s, smoldering_s, flame_share;
};
// Effective dry fuel beds. SAV is in ft^-1 for Rothermel's wind fit,
// bulk density in kg/m³ and loading in kg/m².
constexpr Bed beds[] = {
    {2000, 3.2f, .65f, 12, 80, .87f},
    {1650, 4.1f, .95f, 19, 140, .77f},
    {1450, 5.2f, 1.4f, 24, 210, .69f},
    {1100, 35, Structure::load_kg_m2, 520, 1050, .65f},
};
struct Burn {
    float flame = 0, smolder = 0, residence = 0;
};

struct Spread {
    float base, wind, exponent, slope;
    float rate(float speed, float rise) const {
        speed = std::max(0.f, speed);
        float forced = base * wind * std::pow(speed, exponent);
        // The empirical wind power law is unbounded in gusts. Limit
        // wind-driven travel by the rate at which fresh fuel is preheated.
        float limit = .12f * speed;
        return base * (1 + slope * rise * rise) + std::min(forced, limit);
    }
};

Spread spread_law(const Fuel& f) {
    static const auto laws = [] {
        std::array<Spread, std::size(beds)> table;
        for (size_t i = 0; i < table.size(); ++i) {
            auto& bed = beds[i];
            float sav = bed.sav, beta = bed.bulk / 512;
            float packing = beta / (3.348f * std::pow(sav, -.8189f));
            float a = 133 * std::pow(sav, -.7913f);
            float gamma =
                std::pow(packing, a) * std::exp(a * (1 - packing)) / (.0594f + 495 / std::pow(sav, 1.5f));
            float xi = std::exp((.792f + .681f * std::sqrt(sav)) * (beta + .1f)) / (192 + .2595f * sav);
            float base = gamma * .9445f * 18600 * .417f * xi / (60 * bed.bulk * std::exp(-138 / sav));
            float exponent = .02526f * std::pow(sav, .54f);
            float wind = 7.47f * std::exp(-.133f * std::pow(sav, .55f)) *
                         std::pow(packing, -.715f * std::exp(-.000359f * sav)) * std::pow(60 / .3048f, exponent);
            table[i] = {base, wind, exponent, 5.275f * std::pow(beta, -.3f)};
        }
        return table;
    }();
    Spread law = laws[int(f.type)];
    float m = saturate(f.moisture / .3f);
    law.base *= std::min(f.kg_m2, beds[int(f.type)].load) *
                std::max(0.f, 1 - m * (2.59f - m * (5.11f - 3.52f * m))) / (581 + 2594 * f.moisture);
    return law;
}
Burn balance(Fuel& f, float dt, float external, float ambient, float wind, float solar, float rate, float end) {
    Burn burned;
    if (dt <= 0) return burned;
    float h = 8 + 4 * wind;
    float cooling =
        h * (f.temperature_k - ambient) + sigma * f.emissivity * (fourth(f.temperature_k) - fourth(ambient));
    float release = 0;
    if (active(f)) {
        auto& bed = beds[int(f.type)];
        float share = bed.flame_share * (1 - .55f * f.moisture);
        if (f.flaming_left + f.smoldering_left == 0) {
            f.flaming_left = (1 - f.consumed) * share;
            f.smoldering_left = (1 - f.consumed) * (1 - share);
        }
        float load = std::sqrt(clampf(f.kg_m2 / bed.load, .25f, 4));
        float ventilation = 1 + .18f * std::sqrt(wind);
        float drying = 1 + 2.5f * f.moisture;
        burned.residence = bed.flaming_s * load * drying / ventilation;
        float slow = bed.smoldering_s * load * drying / std::sqrt(ventilation);
        // A roof ignition initially exposes only the exterior fuel. The
        // involved area grows quadratically as fire crosses compartments.
        // Integrate that area over the step before depleting either reservoir.
        float exposure = dt;
        if (f.type == FuelClass::Structure) {
            constexpr float growth_s = 180;
            auto integral = [](float age) {
                float t = clampf(age, 0, growth_s);
                return .15f * t + .85f * t * t * t / (3 * growth_s * growth_s) + std::max(0.f, age - growth_s);
            };
            float age = end - f.arrival;
            exposure = integral(age) - integral(age - dt);
        }
        burned.flame = -f.flaming_left * std::expm1(-exposure / burned.residence);
        burned.smolder = -f.smoldering_left * std::expm1(-exposure / slow);
        f.flaming_left -= burned.flame;
        f.smoldering_left -= burned.smolder;
        if (f.flaming_left + f.smoldering_left < .001f) {
            burned.flame += f.flaming_left;
            burned.smolder += f.smoldering_left;
            f.flaming_left = f.smoldering_left = 0;
            f.burnout_s = end;
        }
        f.flame_activity = saturate(f.flaming_left / share);
        f.consumed = 1 - (f.flaming_left + f.smoldering_left);
        release = .3f * 18.6e6f * f.kg_m2 * (burned.flame + burned.smolder) / dt;
        f.char_m += dt * rate * smoothstep(510, 780, f.temperature_k);
    }
    float dloss = h + 4 * sigma * f.emissivity * f.temperature_k * f.temperature_k * f.temperature_k;
    f.temperature_k = clampf(f.temperature_k + dt * (solar * .72f + external + release - cooling) /
                                                   (f.heat_capacity + dt * dloss),
                             200, 1500);
    return burned;
}

// The three adjacent quadratic B-splines sum to one at any offset.
float footprint(float offset) {
    float u = std::abs(offset);
    if (u < .5f) return .75f - u * u;
    float edge = std::max(0.f, 1.5f - u);
    return .5f * edge * edge;
}

float moisture(const Fuel& f, float live_moisture) {
    return lerpf(f.moisture, live_moisture, saturate(f.canopy_kg_m2 / std::max(1e-6f, f.kg_m2)));
}

void inject(EulerianFluid3D& air, Vec3 p, Vec3 flow, const Fuel& f, Burn burn, float dx, float dy, bool crown,
            float live_moisture) {
    const auto& g = air.grid;
    // Live foliage carries water at the moisture used for crown ignition.
    float mass = f.kg_m2 * dx * dy * (burn.flame + burn.smolder);
    float heat = mass * (.62f * 18600 - 2260 * moisture(f, live_moisture));
    float flame = .0775f * std::pow(f.intensity_kw_m, .46f);
    // The burning facade and roof span a finite source layer even
    // during late smouldering. Retain an entrainment length above it.
    float depth = std::max(f.structure >= 0 ? 4.f : 1.f, .55f * flame);
    if (crown) {
        p.z += f.canopy_base;
        depth = std::max(depth, .5f * (f.canopy_height - f.canopy_base));
    }
    Vec3 tilt = flow / std::max(5.f, 7.f + flame + flow.z);
    tilt.z = 1;
    // Deposit each tilted stratum through a quadratic B-spline (support
    // +/-1.5 cells) and interpolate between actual stretched layer centres.
    // Weight by open volume so a roof sliver cannot take a full cell's heat.
    std::array<std::pair<int, float>, 4 * 3 * 3 * 2> targets;
    int n = 0;
    float total = 0;
    auto weights = [](float u) {
        return std::array{footprint(u + 1), footprint(u), footprint(u - 1)};
    };
    for (int k = 0; k < 4; ++k) {
        Vec3 q = p + tilt * (depth * (k + .42f));
        int cell = g.locate(q);
        if (cell < 0) continue;
        int x = cell % g.nx, y = cell / g.nx % g.ny, z = cell / (g.nx * g.ny);
        auto offset = (q - g.center(cell)) / g.dx;
        auto wx = weights(offset.x), wy = weights(offset.y);
        z = std::clamp(z - int(offset.z < 0), 0, g.nz - 2);
        float upper = saturate((q.z - g.height(z)) / (g.height(z + 1) - g.height(z)));
        for (int j = std::max(0, y - 1); j <= std::min(g.ny - 1, y + 1); ++j)
            for (int i = std::max(0, x - 1); i <= std::min(g.nx - 1, x + 1); ++i) {
                float w = std::exp(-float(k)) * wx[i - x + 1] * wy[j - y + 1];
                for (int l = 0; l < 2; ++l) {
                    int index = g.index(i, j, z + l);
                    if (air.solid[index]) continue;
                    float weight = w * (l ? upper : 1 - upper) * air.open_volume[index];
                    if (weight == 0) continue;
                    targets[n++] = {index, weight};
                    total += weight;
                }
            }
    }
    // A tilted flame can intersect a taller building or terrain across
    // its entire footprint. Vent that patch above its own source column.
    if (n == 0) {
        int i = g.locate(p);
        while (i >= 0 && i < int(air.cells.size()) && air.solid[i]) i += g.nx * g.ny;
        air.add_combustion(i, heat);
        return;
    }
    for (int j = 0; j < n; ++j) {
        auto [i, w] = targets[j];
        air.add_combustion(i, heat * w / total);
    }
}
} // namespace

ThermalFireSolver::ThermalFireSolver(size_t n, uint64_t s, bool surface)
    : seed(s), heat(n), surface_only(surface), fuels(n) {}
float ThermalFireSolver::flux(float source, float target, float emissivity, float area, float distance) {
    float view = saturate(area / (kPi * std::max(1e-6f, distance * distance)));
    return emissivity * sigma * (fourth(source) - fourth(target)) * view;
}
float ThermalFireSolver::brightness(float temp, float emissivity, float reflected) {
    // Invert band-integrated Planck radiance over the 8–14 micron window.
    auto radiance = [](float t) {
        double sum = 0;
        for (int i = 0; i < 12; ++i) {
            double wavelength = 8 + .5 * (i + .5);
            sum += 1 / (std::pow(wavelength, 5) * std::expm1(14387.77 / (t * wavelength)));
        }
        return sum;
    };
    if (temp == reflected || emissivity >= 1) return temp;
    if (std::abs(temp - reflected) < .5f) return lerpf(reflected, temp, emissivity);
    double target = emissivity * radiance(temp) + (1 - emissivity) * radiance(reflected);
    float lo = std::min(temp, reflected), hi = std::max(temp, reflected);
    for (int j = 0; j < 17; ++j) {
        float mid = .5f * (lo + hi);
        if (radiance(mid) < target)
            lo = mid;
        else
            hi = mid;
    }
    return .5f * (lo + hi);
}
bool ThermalFireSolver::ignite(int i) {
    return ignite_at(i, float(time_s));
}
bool ThermalFireSolver::ignite_at(int i, float arrival) {
    if (i < 0 || i >= int(fuels.size())) return false;
    auto& f = fuels[i];
    if (f.structure >= 0) {
        if (!enable_structure_burn) return false;
        auto& building = structures[f.structure];
        if (!ignite_fuel(building.fuel, arrival)) return false;
        if (surface_only) front.insert(front.end(), building.footprint.begin(), building.footprint.end());
    } else {
        if (!ignite_fuel(f, arrival)) return false;
        if (surface_only) front.push_back(i);
    }
    return true;
}

void ThermalFireSolver::step(float dt, HydroErosionSolver& s, EulerianFluid3D& air,
                             const RigidBodySolver* obstacles, bool simulate_air) {
    if (!(dt > 0 && std::isfinite(dt)) || s.cells.size() != fuels.size())
        throw std::invalid_argument("Invalid fire step or surface");
    auto step_seed = Seed::from_u64(seed).child("thermal", tick++);
    const float char_rate = char_rate_m_s * severity_scale;
    const float speed = length(air.wind);
    const float end = float(time_s + dt);
    Vec3 unresolved = air.wind * 0.55f;
    auto local = [&](Vec3 p) {
        if (!simulate_air) return unresolved;
        int j = air.grid.locate(p);
        while (j >= 0 && air.solid[j]) {
            p.z = air.grid.edge(j / (air.grid.nx * air.grid.ny) + 1) + .01f;
            j = air.grid.locate(p);
        }
        return air.velocity(p);
    };
    std::vector<Burn> building_burn(structures.size());
    std::vector<float> radiative(structures.size());
    // Integrate visible emitting facades. Use the actual surveyed separation,
    // including a third building's occlusion, instead of centre-to-centre range.
    if (enable_structure_burn)
        for (auto& emitter : structures)
            if (active(emitter.fuel)) {
                for (size_t j = 0; j < structures.size(); ++j) {
                    auto& receiver = structures[j];
                    if (active(receiver.fuel) || (surface_only && receiver.fuel.arrival >= 0)) continue;
                    auto p = emitter.bounds.center(), q = receiver.bounds.center();
                    if (length_sq(p - q) > 14400) continue;
                    auto e = emitter.bounds.extent();
                    Vec3 u = normalize(q - p);
                    float area = e.z * (e.x * std::abs(u.y) + e.y * std::abs(u.x));
                    Vec3 a = vmax(emitter.bounds.min, vmin(q, emitter.bounds.max));
                    Vec3 b = vmax(receiver.bounds.min, vmin(a, receiver.bounds.max));
                    float distance = std::max(1.f, length(b - a));
                    if (obstacles) {
                        auto hit = obstacles->ray(a + normalize(b - a) * .05f, b - a, distance - .1f);
                        if (hit && hit->instance_id != emitter.instance_id &&
                            hit->instance_id != receiver.instance_id)
                            continue;
                    }
                    radiative[j] += flux(std::max(1120.f, emitter.fuel.temperature_k), receiver.fuel.temperature_k,
                                         emitter.fuel.emissivity * receiver.fuel.emissivity, area, distance);
                }
            }
    for (size_t j = 0; j < structures.size(); ++j) {
        auto& f = structures[j].fuel;
        f.type = FuelClass::Structure;
        auto p = structures[j].bounds.center();
        p.z = structures[j].bounds.max.z + 1;
        building_burn[j] = balance(f, dt, radiative[j], ambient_k, length(local(p)), solar_w_m2, char_rate, end);
        if (enable_structure_burn && f.temperature_k > 565 && radiative[j] > 0 && ignite_fuel(f, float(time_s))) {
            ++radiant_ignitions;
            auto& cells = structures[j].footprint;
            if (surface_only) front.insert(front.end(), cells.begin(), cells.end());
        }
    }
    int cols = s.field.cols;
    std::vector<int> heated;
    // With fixed hydrology only burning cells can drive the next ignition.
    // Passive insolation and cooling evolve on a much longer thermal timescale.
    if (surface_only && time_s + dt - passive_time_s >= 30) {
        for (auto& f : fuels) {
            if (f.structure >= 0 || active(f)) continue;
            double start = f.arrival < 0 ? passive_time_s : std::max(passive_time_s, double(f.burnout_s));
            if (start < time_s + dt)
                balance(f, float(time_s + dt - start), 0, ambient_k, speed, solar_w_m2, char_rate, end);
        }
        passive_time_s = time_s + dt;
    }
    std::priority_queue<std::pair<float, int>> arrivals;
    struct Patch {
        Vec3 p, flow;
        Burn burned;
        bool first;
    };
    auto prepare = [&](int i, float duration) {
        auto& f = fuels[i];
        Vec2 xy = s.point(i);
        Vec3 p{xy.x, xy.y, s.ground(i) + .55f};
        bool first = f.consumed == 0;
        if (f.structure >= 0) {
            int id = f.structure;
            float roof = f.roof_z;
            f = structures[id].fuel;
            f.structure = id;
            f.roof_z = roof;
            if (!structures[id].collapsed)
                p.z = std::isfinite(roof) ? roof + .25f : structures[id].bounds.max.z + .25f;
            return Patch{p, local(p + Vec3{0, 0, 1}), building_burn[id], first};
        }
        auto& water = s.cells[i];
        if (water.depth > .015f || water.snow > .02f) {
            f.moisture = .5f;
            f.temperature_k = lerpf(f.temperature_k, ambient_k, saturate(duration * 5));
            if (active(f)) f.consumed = 1;
        }
        Vec3 flow = local(p + Vec3{0, 0, 1});
        auto burned = balance(f, duration, 0, ambient_k, length(flow), solar_w_m2, char_rate, end);
        return Patch{p, flow, burned, first};
    };
    auto advance_cell = [&](int i, float duration, Patch patch) {
        auto& f = fuels[i];
        auto [p, flow, burn, first_burn] = patch;
        bool building = f.structure >= 0;
        if (!active(f) && !(burn.flame + burn.smolder > 0)) {
            f.intensity_kw_m = 0;
            return;
        }
        bool flaming = !surface_only || f.flame_activity >= .01f;
        Spread law{};
        Vec2 wind{flow.x, flow.y};
        float area = s.dx * s.dy;
        float intensity = 0.f;
        bool crown = false;
        if (flaming) {
            law = spread_law(f);
            float magnitude = length(wind);
            auto bed = [&](int j) { return s.ground(j); };
            float sx = (bed(i % cols + 1 < cols ? i + 1 : i) - bed(i % cols ? i - 1 : i)) / (2 * s.dx);
            float sy =
                (bed(i >= cols ? i - cols : i) - bed(i + cols < int(fuels.size()) ? i + cols : i)) / (2 * s.dy);
            float slope = std::max(0.f, dot(wind, Vec2{sx, sy}) / std::max(.01f, magnitude));
            float rate = spread_scale * law.rate(magnitude, slope);
            intensity = building ? 18600 * f.kg_m2 * burn.flame * std::sqrt(area) / duration
                                 : 18600 * f.kg_m2 * rate * f.flame_activity;
            float critical = std::pow(.01f * f.canopy_base * (460 + 2590 * live_fuel_moisture), 1.5f);
            crown = enable_crown_fire && !building && f.canopy_height > 0 && intensity > critical;
        }
        f.intensity_kw_m = intensity;
        Rng rng((surface_only ? Seed::from_u64(seed) : step_seed).child("column", i));
        if (burn.flame + burn.smolder > 0) {
            if (simulate_air) inject(air, p, flow, f, burn, s.dx, s.dy, crown, live_fuel_moisture);
            if (record_smoke) {
                auto release = smoke_release(f.type, f.kg_m2 * burn.flame, f.kg_m2 * burn.smolder,
                                             moisture(f, live_fuel_moisture));
                release.depth_m = building ? 4.f : crown ? f.canopy_height
                                           : std::max(1.f, .0775f * std::pow(intensity, .46f));
                record(s, i, release);
            }
        }
        if (!flaming || !active(f)) return;
        if (crown) p.z += rng.range(f.canopy_base, f.canopy_height);
        float yield = building || crown ? 1.f : .035f;
        float flux_scale = yield * saturate(intensity / 3500.f) * f.flame_activity;
        float eff_brands = enable_spotting ? brands_per_m2_s * saturate(spot_probability) : 0.f;
        float brand_probability = -std::expm1(-eff_brands * duration * area * flux_scale);
        if (surface_only && first_burn) {
            // Without a resolved updraft, sample one representative lofted
            // brand per burning column using the same launch hazard integrated
            // over the cell's residence time.
            float residence = burn.residence;
            float launches = eff_brands * area * residence * flux_scale;
            brand_probability = -std::expm1(-launches);
        } else if (surface_only)
            brand_probability = 0;
        if (brand_probability > 0 && rng.chance(brand_probability)) {
            Vec3 kick = rng.unit_sphere() * 2;
            float lift = rng.range(2, 7);
            Vec3 velocity = (simulate_air ? air.velocity(p) : air.wind) + kick + Vec3{0, 0, lift};
            brands.push_back({p, velocity, rng.range(8, 32), rng.range(1.4f, 4.5f), rng.range(1050, 1570),
                              float(time_s + dt - duration)});
        }
        if (f.flame_activity < .01f) return;
        auto spread = [&](int j, float distance, float along) {
            auto& target = fuels[j];
            if (target.arrival >= 0 || (target.structure >= 0 && !enable_structure_burn) ||
                (target.structure < 0 && (target.kg_m2 <= 0 || target.moisture >= .3f)))
                return;
            float slope = std::max(0.f, (s.ground(j) - s.ground(i)) / distance);
            float advance = building ? .015f : spread_scale * law.rate(along, slope);
            if (crown && advance * .18f * 60 > 3) advance *= 1.25f;
            if (advance <= 0) return;
            if (!heat[j]) heated.push_back(j);
            float gain = duration * advance / distance;
            heat[j] = std::max(heat[j], gain);
            if (gain + target.spread >= 1) {
                float travel = (1 - target.spread) * distance / advance;
                arrivals.emplace(std::max(0.f, duration - travel), j);
            }
        };
        if (i % cols + 1 < cols) spread(i + 1, s.dx, wind.x);
        if (i % cols) spread(i - 1, s.dx, -wind.x);
        if (i + cols < int(fuels.size())) spread(i + cols, s.dy, -wind.y);
        if (i >= cols) spread(i - cols, s.dy, wind.y);
        float diagonal = std::hypot(s.dx, s.dy);
        for (int dx : {-1, 1})
            for (int dy : {-1, 1}) {
                int j = i + dx + dy * cols;
                if (i % cols + dx < 0 || i % cols + dx >= cols || j < 0 || j >= int(fuels.size())) continue;
                spread(j, diagonal, (dx * s.dx * wind.x - dy * s.dy * wind.y) / diagonal);
            }
    };
    size_t remaining = 0;
    size_t count = surface_only ? front.size() : fuels.size();
    std::vector<Patch> patches(count);
    air.parallel_for(int(count), surface_only ? 16384 : 512, [&](int begin, int stop) {
        for (int k = begin; k < stop; ++k) patches[k] = prepare(surface_only ? front[k] : k, dt);
    });
    // Ordered scatter keeps ignition ties, heat and random launches invariant
    // under changes to the worker count.
    for (size_t k = 0; k < count; ++k) {
        int i = surface_only ? front[k] : int(k);
        advance_cell(i, dt, patches[k]);
        if (surface_only && active(fuels[i])) front[remaining++] = i;
    }
    front.resize(remaining);
    // Process crossings in chronological order. Only newly ignited cells need
    // fractional steps, so fast fronts can traverse several cells in one step.
    while (!arrivals.empty()) {
        auto [left, j] = arrivals.top();
        arrivals.pop();
        if (ignite_at(j, float(time_s + dt - left)) && left > 0 && fuels[j].structure < 0)
            advance_cell(j, left, prepare(j, left));
    }
    // Apply the strongest incident front once, after all emitters have advanced.
    for (int j : heated) {
        fuels[j].spread += heat[j];
        heat[j] = 0;
    }

    // Uniform wind needs no MAC interpolation or sub-voxel obstacle tracing.
    // Limit horizontal travel to a cell and resolve the initial ballistic arc.
    float frequency = simulate_air ? 35.f : std::max(6.f, speed / std::min(s.dx, s.dy));
    int steps = std::max(1, int(std::ceil(dt * frequency)));
    float h = dt / steps, cooling = std::exp(-.035f * h);
    struct Landing {
        int cell = -1;
        float arrival = 0;
        bool dead = false;
    };
    std::vector<Landing> impacts(brands.size());
    auto fly = [&](Firebrand& e, Landing& landing) {
        int start = int(std::ceil(std::max(0., e.launch_s - time_s) / h));
        for (int k = start; k < steps; ++k) {
            Vec3 slip = (simulate_air ? air.velocity(e.position) : air.wind) - e.velocity;
            float drag = gravity * length(slip) / (e.terminal_mps * e.terminal_mps);
            Vec3 change = (slip * drag - Vec3{0, 0, gravity}) * (h / (1 + h * drag));
            Vec3 delta = (e.velocity + change * .5f) * h;
            auto hit =
                simulate_air && obstacles ? obstacles->ray(e.position, delta, length(delta)) : std::nullopt;
            e.position = hit ? hit->position : e.position + delta;
            e.velocity += change;
            e.life_s -= h;
            e.temperature_k = ambient_k + (e.temperature_k - ambient_k) * cooling;
            int i = s.locate({e.position.x, e.position.y});
            if (i < 0 || e.life_s <= 0) return true;
            if (hit || e.position.z <= s.ground(i) + s.cells[i].depth ||
                (!simulate_air && s.solid[i] && e.position.z <= fuels[i].roof_z)) {
                landing.cell = i;
                landing.arrival = float(time_s) + (k + 1) * h;
                return true;
            }
        }
        return false;
    };
    air.parallel_for(int(brands.size()), 16, [&](int begin, int stop) {
        for (int j = begin; j < stop; ++j) impacts[j].dead = fly(brands[j], impacts[j]);
    });
    size_t alive = 0;
    for (size_t j = 0; j < brands.size(); ++j) {
        auto& hit = impacts[j];
        if (hit.cell >= 0) {
            ++landings;
            if (enable_spotting && brands[j].temperature_k > 640 && s.cells[hit.cell].depth < .005f &&
                ignite_at(hit.cell, hit.arrival))
                ++spot_ignitions;
        }
        if (!hit.dead) brands[alive++] = brands[j];
    }
    brands.resize(alive);
    time_s += dt;
}
void ThermalFireSolver::record(const HydroErosionSolver& s, int cell, SmokeRelease release) {
    if (slots.empty()) {
        slots.assign(fuels.size(), {-1, 0});
        smoke.cols = s.field.cols;
        smoke.rows = s.field.rows;
        smoke.spacing = {s.dx, s.dy};
        smoke.min_xy = s.field.min_xy - smoke.spacing * .5f;
    }
    int now = int(time_s / smoke.interval_s + 1e-6);
    if (now >= int(smoke.records.size())) {
        smoke.records.resize(now + 1);
        constexpr int kept = 900;
        for (int old = now - kept; old >= 0 && !smoke.records[old].empty(); --old)
            std::vector<SmokeRelease>().swap(smoke.records[old]);
    }
    auto& records = smoke.records[now];
    auto& [last, slot] = slots[cell];
    if (last != now) {
        last = now;
        slot = int(records.size());
        records.emplace_back().cell =
            uint32_t((smoke.rows - 1 - cell / smoke.cols) * smoke.cols + cell % smoke.cols);
    }
    // The step's release, averaged over the record.
    release.heat_kw_m2 /= smoke.interval_s;
    release.organic_g_m2_s /= smoke.interval_s;
    release.black_g_m2_s /= smoke.interval_s;
    records[slot].add(release);
}

void ThermalFireSolver::export_field(TerrainEventField& out, bool post_fire) const {
    for (auto v : {&out.fire_arrival_s, &out.burn_severity, &out.char_temp_k, &out.fireline_intensity_kw_m,
                   &out.flame_length_m, &out.ash_cover})
        v->resize(fuels.size());
    // In uniform wind most cells share the same few equilibrium temperatures.
    // Reuse the full Planck inversion only for identical material/temperature pairs.
    std::unordered_map<uint64_t, float> temperatures;
    auto temperature = [&](const Fuel& f) {
        if (post_fire) return ambient_k;
        if (!surface_only) return brightness(f.temperature_k, f.emissivity, ambient_k);
        uint64_t key =
            (uint64_t(std::bit_cast<uint32_t>(f.temperature_k)) << 32) | std::bit_cast<uint32_t>(f.emissivity);
        auto [it, inserted] = temperatures.try_emplace(key);
        if (inserted) it->second = brightness(f.temperature_k, f.emissivity, ambient_k);
        return it->second;
    };
    for (size_t i = 0; i < fuels.size(); ++i) {
        auto& f = fuels[i];
        const auto& source = f.structure < 0 ? f : structures[f.structure].fuel;
        float damage = severity(source);
        out.fire_arrival_s[i] = source.arrival;
        out.burn_severity[i] = damage;
        // Fine fuels leave scattered mineral ash over carbon, not a solid pale layer.
        out.ash_cover[i] = damage * damage * lerpf(.08f, .25f, smoothstep(.3f, 2.f, source.kg_m2));
        out.char_temp_k[i] = temperature(source);
        out.fireline_intensity_kw_m[i] = post_fire ? 0 : f.intensity_kw_m;
        out.flame_length_m[i] = .0775f * std::pow(out.fireline_intensity_kw_m[i], .46f);
    }
}
} // namespace sierra::physics
