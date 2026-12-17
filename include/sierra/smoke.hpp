#pragma once

#include "sierra/math.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace sierra {

enum class FuelClass { Grass, Brush, Timber, Structure };

// What a patch of burning surface gives off, averaged over one record.
struct SmokeRelease {
    uint32_t cell = 0;        // row * cols + col, row 0 along the south edge
    float heat_kw_m2 = 0;     // Includes the part that flames radiate away
    float organic_g_m2_s = 0; // Organic aerosol
    float black_g_m2_s = 0;   // Black carbon
    float depth_m = 0;        // Height of the burning fuel above the ground or roof

    void add(const SmokeRelease& r);
};

// Heat and aerosol of dry fuel that burns in flames or smoulders, in kg/m2/s.
SmokeRelease smoke_release(FuelClass fuel, float flaming, float smoldering, float moisture);

// The history of a fire on a horizontal raster. Record i covers the interval
// that starts at start_s + i * interval_s.
struct SmokeFire {
    Vec2 min_xy{}, spacing{1,1}; // South-west corner, and the size of a cell
    int cols = 0, rows = 0;
    double start_s = 0;
    float interval_s = 1;
    std::vector<std::vector<SmokeRelease>> records;

    bool empty() const {
        for (const auto& r : records) if (!r.empty()) return false;
        return true;
    }
};

// Everything the wind meets around a fire. Row 0 lies along the south edge. The
// ground goes on beyond the raster at the height of its edge.
struct SmokeSite {
    Vec2 view_min{}, view_max{}; // The area that images will show
    Vec2 min_xy{}, spacing{1,1};
    int cols = 0, rows = 0;
    std::vector<float> ground_m;    // World height
    std::vector<float> building_m;  // Roof height above the ground, 0 outside
    std::vector<float> canopy_m;    // Tree height above the ground, 0 outside
};

struct SmokeSpec {
    Vec2 wind_mps{5,0};          // At 10 m above open ground
    float roughness_m = .3f;
    float turbulence = .24f;     // Standard deviation of the wind over its mean
    float mixing_height_m = 900; // Above this height the air is stably stratified
    float air_height_m = 600;    // Depth of the simulated air
    float spacing_m = 0;         // Finest grid. 0 picks the finest of 1 m and up that fits the GPU
    uint64_t seed = 42;
};

// Light on the smoke, with directions and colours in the renderer's units.
// Vec4 holds red, green, blue and 850 nm.
struct SmokeLighting {
    struct Ground {
        float z = 0;        // Relative to the anchor
        Vec4 albedo{};
        float sunlit = 1;   // Cosine of the sun times its visibility past solid objects
    };
    Vec3d anchor{};         // World position of the renderer's origin
    Vec3 sun{0,0,1};
    Vec4 sunlight{};        // Irradiance normal to the sun at the smoke
    Vec4 solar{};           // The same above the atmosphere
    // Both are called from several threads.
    std::function<Vec4(Vec3 dir)> sky;
    std::function<Ground(Vec2 xy)> ground; // Anchor-relative
    uint64_t seed = 1337;
};

// How much of the light on the ground is left under the smoke.
struct SmokeShade {
    Vec2 min_xy{}, ex{1,0};       // Anchor-relative corner and the direction of the columns
    Vec3 sun{0,0,1};
    float datum = 0;              // Height of the plane that `direct` lies in
    float spacing = 1, sky_spacing = 1;
    Vec2 sky_min{};
    int cols = 0, rows = 0, sky_cols = 0, sky_rows = 0;
    std::vector<Vec4> direct;     // Transmittance of the sun's ray through a point of the plane
    std::vector<Vec4> diffuse;    // Light from the hemisphere over that of the clear sky

    Vec4 sun_at(Vec3 p) const;
    Vec4 sky_at(Vec3 p) const;
};

struct SmokeView {
    struct Ray { Vec3 origin, dir; };
    int width = 0, height = 0;
    std::vector<Ray> corners;     // (width + 1) x (height + 1), anchor-relative, north-west first
    std::vector<float> reach;     // Distance to the surface in the four quadrants of each pixel
    int spp = 512;
    uint64_t seed = 1337;
};

// The smoke in front of the surfaces: what it adds and what it lets through.
struct SmokeImage {
    std::vector<Vec4> radiance, transmittance;
    std::vector<float> optical_depth; // At 550 nm
    std::vector<float> distance;      // Mean distance to the smoke, 0 without any
    std::vector<Vec2> thermal;        // Emission at 8-14 um as 1 / (exp(1308 K / T) - 1), and transmittance
};

// What hangs above a point: optical depth at 550 nm, and the mean height and
// motion of the smoke, weighted by its share of that depth.
struct SmokeColumn {
    float optical_depth = 0, height_m = 0;
    Vec3 velocity{};
};

// A plume that a plugin simulates and draws.
class SmokePlume {
public:
    virtual ~SmokePlume() = default;
    // Times before the last one restart the plume.
    virtual void advance(const SmokeFire& fire, double time_s) = 0;
    virtual double time_s() const = 0;
    virtual float spacing_m() const = 0;
    virtual AABB bounds() const = 0;
    virtual SmokeColumn column(Vec2 xy) const = 0;
    virtual SmokeShade light(const SmokeLighting& lighting) = 0;
    virtual SmokeImage draw(const SmokeView& view) = 0; // After light()
};

} // namespace sierra
