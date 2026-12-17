#pragma once

#include "sierra/material.hpp"
#include "sierra/math.hpp"
#include "sierra/smoke.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace sierra {

// North-up, edge-inclusive 2D physical event state fields aligned to a tile footprint.
// Row 0 corresponds to max_xy.y (north edge), row rows-1 to min_xy.y (south edge).
struct TerrainEventField {
    Vec2 min_xy{};
    Vec2 max_xy{};
    int rows = 0;
    int cols = 0;

    // Wildfire state channels
    std::vector<float> burn_severity;
    std::vector<float> fire_arrival_s;
    std::vector<float> fireline_intensity_kw_m;
    std::vector<float> flame_length_m;
    std::vector<float> char_temp_k;
    std::vector<float> ash_cover;

    // Hydrodynamic / flood channels
    std::vector<float> water_depth_m;
    std::vector<float> water_vel_x;
    std::vector<float> water_vel_y;
    std::vector<float> water_turbidity;
    std::vector<float> wetness;

    // Storm / weather accumulation channels
    std::vector<float> snow_depth_m;
    std::vector<float> hail_cover;
    std::vector<float> wind_x;
    std::vector<float> wind_y;
    std::vector<float> debris_cover;

    bool empty() const { return rows < 2 || cols < 2; }
    size_t cell_count() const { return rows > 0 && cols > 0 ? size_t(rows) * size_t(cols) : 0; }

    void reset_grid(int r, int c, Vec2 lo, Vec2 hi) {
        rows = r;
        cols = c;
        min_xy = lo;
        max_xy = hi;
    }

    float sample(const std::vector<float>& grid, Vec2 xy, float fallback = 0.0f) const {
        if (empty() || grid.size() != cell_count()) return fallback;
        float dx = max_xy.x - min_xy.x;
        float dy = max_xy.y - min_xy.y;
        if (dx <= 1e-6f || dy <= 1e-6f) return fallback;
        float u = saturate((xy.x - min_xy.x) / dx) * float(cols - 1);
        float v = saturate((max_xy.y - xy.y) / dy) * float(rows - 1);
        int x0 = std::clamp(int(u), 0, cols - 1);
        int y0 = std::clamp(int(v), 0, rows - 1);
        int x1 = std::min(x0 + 1, cols - 1);
        int y1 = std::min(y0 + 1, rows - 1);
        float fx = u - float(x0);
        float fy = v - float(y0);
        float a = lerpf(grid[size_t(y0) * cols + x0], grid[size_t(y0) * cols + x1], fx);
        float b = lerpf(grid[size_t(y1) * cols + x0], grid[size_t(y1) * cols + x1], fx);
        return lerpf(a, b, fy);
    }

    bool in_bounds(Vec2 xy) const {
        return !empty() && xy.x >= min_xy.x && xy.x <= max_xy.x && xy.y >= min_xy.y && xy.y <= max_xy.y;
    }
};

struct LightningBolt {
    struct Segment {
        Vec3 a{};
        Vec3 b{};
        float radius_m = 0.14f;
        float intensity = 1.0f;
    };
    std::vector<Segment> segments;
    Vec3 color{0.74f, 0.85f, 1.0f};
    float radiance = 80.0f;
    Vec3 flash_center{};
    float point_light_power = 0.0f;

    bool empty() const { return segments.empty(); }
};

struct PrecipitationVolume {
    enum class Type : uint8_t { None = 0, Rain, Snow, Hail };

    Type type = Type::None;
    float rate_mm_hr = 0.0f;
    Vec3 wind_mps{};
    float fall_speed_mps = 7.5f;
    float exposure_s = 0.012f;
    float drop_radius_m = 0.0018f;
    float curtain_extinction = 0.0f;
    float curtain_base_z_m = 0.0f;
    float curtain_top_z_m = 900.0f;
    uint64_t seed = 1337;

    bool active() const { return type != Type::None && (rate_mm_hr > 0.0f || curtain_extinction > 0.0f); }
};

struct FireLightSample {
    Vec3 position{};
    Vec3 rgb_power{};
    float nir_power = 0.0f;
    float radius_m = 2.0f;
};

struct EventVolumes {
    std::shared_ptr<SmokePlume> smoke;
    std::vector<LightningBolt> lightning;
    PrecipitationVolume precipitation;
    std::vector<FireLightSample> fire_lights;

    bool empty() const {
        return !precipitation.active() && lightning.empty() && fire_lights.empty() && !smoke;
    }
};

Spectrum12 blackbody_radiance_12(float temperature_k);
bool save_event_grid_f32(const std::filesystem::path& path, const std::vector<float>& grid);

} // namespace sierra
