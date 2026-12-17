#pragma once

#include "sierra/world.hpp"

#include <functional>
#include <span>

namespace sierra::physics {

inline constexpr float gravity = 9.80665f;

struct Grid3 {
    Vec3 origin{}; // lower corner of voxel (0,0,0)
    int nx = 32, ny = 32, nz = 24;
    float dx = 1;
    std::vector<float> z_edges{};
    static Grid3 stretched(AABB box, float dx, float fine_depth_m = 32);
    float edge(int k) const { return z_edges.empty() ? origin.z + k * dx : z_edges[k]; }
    float dz(int k) const { return z_edges.empty() ? dx : z_edges[k + 1] - z_edges[k]; }
    float height(int k) const { return edge(k) + .5f * dz(k); }
    int layer(float z) const;
    int index(int x, int y, int z) const { return (z * ny + y) * nx + x; }
    Vec3 center(int i) const {
        return {origin.x + dx * (i % nx + .5f), origin.y + dx * (i / nx % ny + .5f), height(i / (nx * ny))};
    }
    int locate(Vec3 p) const; // -1 outside
};

struct AirCell {
    Vec3 velocity{};
    float temperature_k = 293;
};

class EulerianFluid3D {
    struct Workspace;
    std::unique_ptr<Workspace> work;

  public:
    const Grid3 grid;
    Vec3 wind;
    float ambient_k = 293, viscosity = .018f;
    int pressure_iterations = 16;
    int worker_count() const;
    std::vector<AirCell> cells;
    std::vector<uint8_t> solid;
    std::vector<float> canopy_drag; // Cd times leaf area density, m^-1
    std::vector<float> open_volume;
    void set_wind(Vec3 wind);
    void parallel_for(int n, int grain, const std::function<void(int, int)>& task) const;
    void add_combustion(int i, float energy_kj);
    explicit EulerianFluid3D(Grid3 grid, Vec3 wind = {}, int threads = 0);
    ~EulerianFluid3D();
    Vec3 velocity(Vec3 p) const;
    float divergence_rms() const;
    void project(int iterations);
    void step(float dt);
};

struct HydroCell {
    float depth = 0;
    Vec2 momentum{};
    float suspended = 0;
    float bed_change = 0, foam = 0, snow = 0;
    Vec2 velocity() const { return depth > 1e-5f ? momentum / depth : Vec2{}; }
};
struct Rheology {
    float manning = .032f, yield_pa = 0, consistency = 0, exponent = 1;
    float erodibility = .000015f, critical_shear_pa = 2, settling_mps = .018f;
    float porosity = .4f;
};
struct HydroInflow {
    Vec2 center{};
    float radius_m = 8.f;
    float depth_m = 1.f;
    Vec2 velocity{};
    float sediment = 0.f; // volumetric sediment concentration (0..0.45)
};
class HydroErosionSolver {
    std::vector<HydroCell> next;

  public:
    TerrainEventField field;
    float dx, dy;
    std::vector<float> bed;
    std::vector<uint8_t> solid;
    std::vector<HydroCell> cells;
    std::vector<float> hail;
    Rheology rheology;
    float rain_mm_hr = 0, snow_mm_hr = 0;
    bool open_boundaries = false;
    std::vector<HydroInflow> inflows;
    HydroErosionSolver(Vec2 lo, Vec2 hi, int cols, int rows);
    Vec2 point(int i) const;
    int locate(Vec2 p) const;
    Vec2 upstream_entry() const;
    float ground(int i) const { return bed[i] + cells[i].bed_change; }
    double water_volume() const;
    double sediment_volume() const;
    void step(float dt, const EulerianFluid3D* air = nullptr);
    void export_field();
    Mesh water_mesh(MaterialLibrary& materials, double time_s) const;
};

struct RigidBody {
    Vec3 position{}, half{.5f}, velocity{}, angular_velocity{};
    Mat4 orientation{};
    float mass = 500, friction = .55f, restitution = .08f, drag = 1;
    uint32_t instance_id = 0;
    Mat4 transform() const { return Mat4::translation(position) * orientation; }
    Vec3 velocity_at(Vec3 p) const { return velocity + cross(angular_velocity, p - position); }
};
struct SurfaceHit {
    Vec3 position{}, normal{};
    uint32_t instance_id = 0;
};
class RigidBodySolver {
    struct CollisionScene;
    std::unique_ptr<CollisionScene> collision;

  public:
    std::vector<RigidBody> bodies;
    float floor_z = 0;
    explicit RigidBodySolver(int threads = 0);
    ~RigidBodySolver();
    size_t add(RigidBody body);
    void build_static(const Mesh& terrain, std::span<const PlacedAsset> obstacles = {});
    void remove_obstacle(uint32_t id);
    std::optional<SurfaceHit> ray(Vec3 origin, Vec3 direction, float distance, bool terrain_only = false) const;
    void step(float dt, const EulerianFluid3D* air = nullptr, HydroErosionSolver* water = nullptr);
};

struct BeamMaterial {
    float young_pa = 9e9f, rupture_pa = 48e6f, density = 550, drag = .42f;
};
struct Beam {
    TubeGraph rest, deformed;
    BeamMaterial material;
    std::vector<Vec3> loads, velocity, plastic, bend, angular_rate;
    std::vector<float> area, char_loss, stress_pa;
    std::vector<int> detached;
    std::vector<Mat4> frame, body_local;
    explicit Beam(TubeGraph graph, BeamMaterial material = {});
    void solve_static();
    float peak_ratio() const;
};
struct Cable {
    Vec3 a{}, b{};
    float radius = .008f, kg_per_m = .64f, tension_n = 2200, break_n = 13000, ice_m = 0;
    float axial_stiffness_n = 12e6f, support_tension_n = 0;
    Vec3 displacement{}, velocity{};
    std::vector<Vec3> points, previous;
    int split = -1;
    void step(float dt, Vec3 wind, const std::function<float(Vec2)>& ground = {});
};
class StructuralSolver {
  public:
    std::vector<Beam> beams;
    std::vector<Cable> cables;
    size_t fractures = 0;
    float snow_kg_m2 = 0;
    void step(float dt, RigidBodySolver& rigid, const EulerianFluid3D* air = nullptr,
              const HydroErosionSolver* ground = nullptr);
    void update_detached(const RigidBodySolver& rigid);
};

struct Fuel {
    FuelClass type = FuelClass::Grass;
    float flaming_left = 0, smoldering_left = 0, flame_activity = 0, burnout_s = -1;
    float kg_m2 = .65f, moisture = .06f, canopy_base = 0, canopy_height = 0, canopy_kg_m2 = 0;
    float emissivity = .95f, heat_capacity = 3400;
    float temperature_k = 293, consumed = 0, arrival = -1, spread = 0;
    float char_m = 0, intensity_kw_m = 0;
    int structure = -1;
    float roof_z = -INFINITY;
};
struct Structure {
    static constexpr float load_kg_m2 = 42;
    uint32_t instance_id = 0;
    AABB bounds;
    std::vector<int> footprint;
    Fuel fuel;
    bool collapsed = false;
    float timber_half_width_m = .019f, service_load_ratio = .4f;
};
struct Firebrand {
    Vec3 position{}, velocity{};
    float life_s = 22, terminal_mps = 3, temperature_k = 1100;
    float launch_s = 0;
};
class ThermalFireSolver {
    uint64_t seed, tick = 0;
    std::vector<float> heat;
    std::vector<int> front;
    double passive_time_s = 0;
    bool surface_only;
    std::vector<std::pair<int, int>> slots; // Record and entry that a cell last wrote to
    bool ignite_at(int cell, float arrival_s);
    void record(const HydroErosionSolver& surface, int cell, SmokeRelease release);

  public:
    std::vector<Fuel> fuels;
    std::vector<Structure> structures;
    std::vector<Firebrand> brands;
    SmokeFire smoke; // What the fire gives off, kept for long enough to leave any site
    bool record_smoke = false;
    double time_s = 0;
    float solar_w_m2 = 500, ambient_k = 293, char_rate_m_s = .000012f, brands_per_m2_s = .18f;
    float live_fuel_moisture = .85f, spot_probability = 1.f;
    float spread_scale = 1, severity_scale = 1;
    bool enable_crown_fire = true, enable_spotting = true, enable_structure_burn = true;
    int spot_ignitions = 0, radiant_ignitions = 0, landings = 0;
    explicit ThermalFireSolver(size_t cells, uint64_t seed = 42, bool surface_only = false);
    static float flux(float source_k, float target_k, float emissivity, float projected_area, float distance);
    static float brightness(float temperature_k, float emissivity, float reflected_k);
    bool ignite(int cell);
    float severity(const Fuel& f) const {
        if (f.consumed <= 0) return 0;
        float energy = f.structure >= 0
            ? 1.35f
            : clampf(.55f + .45f * (f.kg_m2 / .65f) + .25f * saturate(f.canopy_height / 12.f), .45f, 1.50f);
        return saturate(f.consumed * energy * severity_scale);
    }
    void step(float dt, HydroErosionSolver& surface, EulerianFluid3D& air,
              const RigidBodySolver* obstacles = nullptr, bool simulate_air = true);
    void export_field(TerrainEventField& field, bool post_fire = false) const;
};

struct StormConfig {
    bool active = false;
    std::string kind = "thunderstorm"; // thunderstorm, windstorm, hailstorm, blizzard
    float gust_factor = 1.45f;
    float precip_rate_mm_hr = 48.f;
    float lightning_intensity = 0.f;
    float hail_fraction = 0.f;
    bool enable_windthrow = true;
    bool enable_puddles = true;
};

struct WorldConfig {
    uint64_t seed = 42;
    int threads = 0;
    Vec3 wind{3, 0, 0};
    std::optional<AABB> region;
    float air_spacing = 0, surface_spacing = 0;
    float air_height_m = 400;
    BeamMaterial wood;
    bool simulate_air = true, simulate_water = true, simulate_fire = true, simulate_structures = true;
    bool simulate_smoke = true; // Needs fire and a plugin that draws smoke
    bool smoke_from_surface = false; // Allow fast surface fire (simulate_air=false) to emit GPU smoke
    bool buildings_block_flow = true;
    bool generate_water_mesh = true;
    SmokeSpec smoke;            // The wind and the seed come from the world
    StormConfig storm;
    bool terrain_contacts = true;
    bool surface_only() const { return simulate_fire && !simulate_air && !simulate_water && !simulate_structures; }
};
struct Motion {
    uint32_t id = 0;
    Vec3 center{}, linear{}, angular{};
    Mat4 pose{};
    std::vector<Vec3> nodes;
    std::vector<Mat4> frames;
};
struct Snapshot {
    double time_s = 0;
    std::vector<Motion> instances;
    std::vector<RigidBody> bodies;
    std::vector<Firebrand> brands;
    TerrainEventField field;
    std::vector<SmokeColumn> smoke; // On the grid of `field`
    SmokeColumn column(Vec2 p) const;
};
struct FlowAOV {
    std::vector<Vec3> scene_m;
    std::vector<Vec2> pixels;
    std::vector<uint8_t> valid;
};
FlowAOV scene_flow(const RenderResult& from, const CameraSpec& camera, const Snapshot& before,
                   const Snapshot& after, const CameraSpec& next_camera);

class PhysicsWorld {
    struct State;
    std::unique_ptr<State> state;
    PhysicsWorld(const RenderScene&, const CompiledTile*, WorldConfig);

  public:
    explicit PhysicsWorld(const CompiledTile&, WorldConfig config = {});
    explicit PhysicsWorld(const RenderScene&, WorldConfig config = {});
    ~PhysicsWorld();
    EulerianFluid3D& air();
    HydroErosionSolver& water();
    StructuralSolver& structures();
    RigidBodySolver& rigid();
    ThermalFireSolver& fire();
    // The plume at the current time, simulated on request. Null without smoke.
    std::shared_ptr<SmokePlume> smoke();
    double time_s() const;
    void step(float dt);
    void advance(double duration_s, float dt = .1f);
    void advance_storm(double duration_s, float air_dt = .25f);
    Snapshot snapshot(bool include_fields = true, bool post_fire = false) const;
    void sync_to_scene(RenderScene&);
    void sync_to_tile(CompiledTile&, bool post_fire = false);
};

} // namespace sierra::physics
