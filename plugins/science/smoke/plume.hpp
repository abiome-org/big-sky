#pragma once

#include "gpu.hpp"
#include "sierra/smoke.hpp"

#include <algorithm>
#include <atomic>
#include <thread>

namespace sierra::smoke {

template<class Body>
void parallel(int count, Body body) {
    std::atomic<int> next{};
    std::vector<std::jthread> pool;
    for (unsigned t=0; t<std::min<unsigned>(unsigned(count),std::max(1u,std::thread::hardware_concurrency())); ++t)
        pool.emplace_back([&] { for (int i; (i = next++)<count;) body(i); });
}

// Wind-aligned coordinates: x points downwind, z is zero at the lowest ground.
struct Frame {
    Vec2 origin, ex, ey;
    float datum = 0;
    Vec2 local(Vec2 p) const { return {dot(p-origin,ex),dot(p-origin,ey)}; }
    Vec2 world(Vec2 q) const { return origin+ex*q.x+ey*q.y; }
};

struct Level {
    std::array<int,3> n{};
    float h = 1;
    Vec3 origin{};
    double time = 0;
    float fastest = 0;
    float select_drift = 1e9f; // Cumulative motion since active blocks were last marked
    Image flow, gas;
    Buffer surface, a_coarse, nest, fuel;
    Buffer marks, marks_dil, work, work_div, work_proj, work_press;
    struct Grid { std::array<int,3> n; int offset; };
    std::vector<Grid> grids;
    size_t total_cells = 0;
    int record = -1; // Of the fire, held by `fuel`

    size_t cells() const { return size_t(n[0])*n[1]*n[2]; }
    Vec3 top() const { return origin+Vec3(float(n[0]),float(n[1]),float(n[2]))*h; }
};

// Shared across levels so only the largest active level allocates workspace, and
// freed before light() bakes the render volumes.
struct Scratch {
    std::array<uint32_t,3> img_size{};
    Image flow_a, gas_a, flow_b, gas_b;
    Buffer p, f0, fc;

    void clear() { *this = {}; }
};

struct Columns {
    struct Cell {
        float organic, black; // g/m2
        float height;         // Above z = 0 and weighted by extinction, as the motion
        Vec3 velocity;
    };
    std::vector<Cell> cells;
    std::array<int,3> low{}, high{-1,-1,-1};
};

// Large-eddy simulation of the air above a fire on nested grids. The coarsest
// level follows the fire from its start. Each finer one covers the smoke at
// twice the resolution, and only runs for as long as its eddies need to form.
class Solver {
public:
    Solver(DevicePtr device, const SmokeSite& site, const SmokeSpec& spec);

    void advance(const SmokeFire& fire, double time_s);
    void release_scratch() { scratch.clear(); }
    double time() const { return levels.empty() ? 0 : levels.front().time; }
    Columns columns(Level& level);

    DevicePtr device;
    SmokeSite site;
    SmokeSpec spec;
    Frame frame;
    Vec2 view_low, view_high; // Local box around the visible area
    std::vector<Level> levels; // Coarse to fine

private:
    struct Push;
    Pipeline advect[4], boundary, nested_boundary, sparse_boundary, sparse_nested_boundary,
        start, nested_start, shell, div_coarsen, openness_k1, project,
        smoothing, coarsen, coarsen_zero, refine, refine_set, openness, solve_coarse, refine_fine, smooth_fine,
        gather, mark, dilate, list_div, list_press, list_all, burn_pipe;
    Image eddies, fine_eddies; // In the wind, and between the resolutions of two levels
    Buffer stats, extent, fire_raster, fire_staging;
    int fire_record = -2;
    const SmokeFire* fire_ptr = nullptr;
    Scratch scratch;

    float finest() const { return spec.spacing_m>0 ? spec.spacing_m : 1; }
    float lead(float h) const;
    std::array<int,3> dimensions(float h, Vec3 low, Vec3 high) const;
    void ensure_scratch(const Level& level);
    void create(std::array<int,3> n, float h, Vec3 low, Level* parent, double time);
    void record_step(Commands& c, Level& level, int level_idx, Level* parent, const SmokeFire& fire, float dt);
    void burn(Commands& c, Level& level, const SmokeFire& fire, int record);
    void select(Commands& c, Level& level, bool all);
    void solve(Commands& c, Level& level);
    void enclose(Commands& c, Level& level, Level* parent, Image& flow_img, Image& gas_img, Push& push, bool sparse);
    Push constants(const Level& level, int level_idx = 0) const;
    bool spawn(Level& parent); // False if it does not fit
};

bool available();
std::unique_ptr<SmokePlume> create_plume(const SmokeSite& site, const SmokeSpec& spec);

} // namespace sierra::smoke
