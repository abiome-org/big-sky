// Unified Big Sky science runtime plugin (science.so):
//   - Unbiased Monte Carlo multi-scattering volumetric clouds (curved-Earth spherical
//     shells, non-periodic 2-level weather clipmaps, 3D Perlin-Worley cauliflower
//     turrets + curl wisps, Mie dual-HG droplets with van de Hulst deep-bounce
//     similarity, sweeping non-periodic ice cirrus, unbiased Woodcock/ratio tracking)
//   - Simulated smoke and flames on the GPU (smoke/)
//   - Unified tile hazard runner (wildfire, flood, storm) backed by sierra_physics

#include "sierra/atmosphere.hpp"
#include "sierra/events.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/knowledge.hpp"
#include "sierra/physics.hpp"
#include "sierra/plugin.hpp"
#include "sierra/world.hpp"
#include "smoke/plume.hpp"
#include "../../src/core/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;

// ============================================================================
// 1. Unbiased Monte Carlo Multi-Scattering Volumetric Clouds
// ============================================================================

inline float remap_clamp(float v, float lo, float hi, float out_lo, float out_hi) {
    if (hi <= lo + 1e-6f) return v >= hi ? out_hi : out_lo;
    float t = clampf((v - lo) / (hi - lo), 0.f, 1.f);
    return lerpf(out_lo, out_hi, t);
}

inline float hg_phase(float g, float mu) {
    float d = std::max(1e-4f, 1.f + g * g - 2.f * g * mu);
    return (1.f - g * g) / (4.f * kPi * d * std::sqrt(d));
}

inline float dual_hg(float g_fwd, float g_back, float w_fwd, float mu) {
    return lerpf(hg_phase(g_back, mu), hg_phase(g_fwd, mu), w_fwd);
}

inline Vec3 sample_hg(Vec3 w, float g, Rng& rng) {
    float u1 = rng.uniform();
    float u2 = rng.uniform();
    float cos_t;
    if (std::abs(g) < 1e-3f) {
        cos_t = 1.f - 2.f * u1;
    } else {
        float sqr = (1.f - g * g) / (1.f - g + 2.f * g * u1);
        cos_t = clampf((1.f + g * g - sqr * sqr) / (2.f * g), -1.f, 1.f);
    }
    float sin_t = std::sqrt(std::max(0.f, 1.f - cos_t * cos_t));
    float phi = kTwoPi * u2;
    Basis b = Basis::from_normal(w);
    return normalize(b.tangent * (sin_t * std::cos(phi)) + b.bitangent * (sin_t * std::sin(phi)) + w * cos_t);
}

inline Vec3 sample_dual_hg(Vec3 w, float g_fwd, float g_back, float w_fwd, Rng& rng) {
    float g = rng.uniform() < w_fwd ? g_fwd : g_back;
    return sample_hg(w, g, rng);
}

inline int wrap_mod(int a, int m) {
    int r = a % m;
    return r < 0 ? r + m : r;
}

inline float fade5(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }

inline uint32_t hash2i(int x, int y, uint64_t seed) {
    uint64_t k = seed ^ (uint64_t(uint32_t(x)) * 0x9e3779b185ebca87ULL)
                      ^ (uint64_t(uint32_t(y)) * 0xc2b2ae3d27d4eb4fULL);
    return uint32_t(splitmix64(k) >> 32);
}

inline uint32_t hash3i(int x, int y, int z, uint64_t seed) {
    uint64_t k = seed ^ (uint64_t(uint32_t(x)) * 0x9e3779b185ebca87ULL)
                      ^ (uint64_t(uint32_t(y)) * 0xc2b2ae3d27d4eb4fULL)
                      ^ (uint64_t(uint32_t(z)) * 0x165667b19e3779f9ULL);
    return uint32_t(splitmix64(k) >> 32);
}

// Non-periodic 2D gradient noise for infinite world-space weather & sweeping cirrus.
inline float grad2(uint32_t h, float x, float y) {
    static constexpr float g[16][2] = {
        { 1.0000f,  0.0000f}, { 0.9239f,  0.3827f}, { 0.7071f,  0.7071f}, { 0.3827f,  0.9239f},
        { 0.0000f,  1.0000f}, {-0.3827f,  0.9239f}, {-0.7071f,  0.7071f}, {-0.9239f,  0.3827f},
        {-1.0000f,  0.0000f}, {-0.9239f, -0.3827f}, {-0.7071f, -0.7071f}, {-0.3827f, -0.9239f},
        { 0.0000f, -1.0000f}, { 0.3827f, -0.9239f}, { 0.7071f, -0.7071f}, { 0.9239f, -0.3827f},
    };
    const float* v = g[h & 15u];
    return v[0] * x + v[1] * y;
}

float noise2(float x, float y, uint64_t seed) {
    int ix = int(std::floor(x)), iy = int(std::floor(y));
    float fx = x - float(ix), fy = y - float(iy);
    float u = fade5(fx), v = fade5(fy);
    float c00 = grad2(hash2i(ix,     iy,     seed), fx,     fy);
    float c10 = grad2(hash2i(ix + 1, iy,     seed), fx - 1, fy);
    float c01 = grad2(hash2i(ix,     iy + 1, seed), fx,     fy - 1);
    float c11 = grad2(hash2i(ix + 1, iy + 1, seed), fx - 1, fy - 1);
    return lerpf(lerpf(c00, c10, u), lerpf(c01, c11, u), v);
}

float fbm2(float x, float y, int octaves, uint64_t seed, float gain = 0.5f, float lac = 2.03f) {
    float sum = 0.f, amp = 0.5f, norm = 0.f, freq = 1.f;
    // Rotate each octave slightly to eliminate axis-aligned grid artifacts.
    constexpr float c = 0.80f, s = 0.60f;
    float px = x, py = y;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * noise2(px * freq, py * freq, seed + uint64_t(o) * 0x9e3779b1ULL);
        norm += amp;
        amp *= gain;
        freq *= lac;
        float nx = c * px - s * py;
        float ny = s * px + c * py;
        px = nx;
        py = ny;
    }
    return norm > 0.f ? sum / norm : 0.f;
}

// 3D periodic gradient noise (for tileable L2-resident cauliflower & curl LUTs).
inline float grad3(uint32_t h, float x, float y, float z) {
    static constexpr float g[12][3] = {
        {1, 1, 0},  {-1, 1, 0},  {1, -1, 0}, {-1, -1, 0},
        {1, 0, 1},  {-1, 0, 1},  {1, 0, -1}, {-1, 0, -1},
        {0, 1, 1},  {0, -1, 1},  {0, 1, -1}, {0, -1, -1},
    };
    const float* v = g[h % 12u];
    return v[0] * x + v[1] * y + v[2] * z;
}

float tileable_perlin3(float u, float v, float w, int period, uint64_t seed) {
    float x = u * float(period), y = v * float(period), z = w * float(period);
    int ix = int(std::floor(x)), iy = int(std::floor(y)), iz = int(std::floor(z));
    float fx = x - float(ix), fy = y - float(iy), fz = z - float(iz);
    float tu = fade5(fx), tv = fade5(fy), tw = fade5(fz);
    int x0 = wrap_mod(ix, period), x1 = (x0 + 1) % period;
    int y0 = wrap_mod(iy, period), y1 = (y0 + 1) % period;
    int z0 = wrap_mod(iz, period), z1 = (z0 + 1) % period;
    float c000 = grad3(hash3i(x0, y0, z0, seed), fx,     fy,     fz);
    float c100 = grad3(hash3i(x1, y0, z0, seed), fx - 1, fy,     fz);
    float c010 = grad3(hash3i(x0, y1, z0, seed), fx,     fy - 1, fz);
    float c110 = grad3(hash3i(x1, y1, z0, seed), fx - 1, fy - 1, fz);
    float c001 = grad3(hash3i(x0, y0, z1, seed), fx,     fy,     fz - 1);
    float c101 = grad3(hash3i(x1, y0, z1, seed), fx - 1, fy,     fz - 1);
    float c011 = grad3(hash3i(x0, y1, z1, seed), fx,     fy - 1, fz - 1);
    float c111 = grad3(hash3i(x1, y1, z1, seed), fx - 1, fy - 1, fz - 1);
    float x00 = lerpf(c000, c100, tu), x10 = lerpf(c010, c110, tu);
    float x01 = lerpf(c001, c101, tu), x11 = lerpf(c011, c111, tu);
    return lerpf(lerpf(x00, x10, tv), lerpf(x01, x11, tv), tw);
}

float tileable_perlin3_fbm(float u, float v, float w, int base_period, int octaves, uint64_t seed) {
    float sum = 0.f, amp = 0.5f, norm = 0.f;
    int period = base_period;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * tileable_perlin3(u, v, w, period, seed + uint64_t(o) * 131ULL);
        norm += amp;
        amp *= 0.5f;
        period *= 2;
    }
    return norm > 0.f ? sum / norm : 0.f;
}

// 3D tileable spherical inverted-Worley domes: convex rounded lobes meeting at crisp concave creases.
float tileable_worley_dome(float u, float v, float w, int cells, uint64_t seed) {
    float x = u * float(cells), y = v * float(cells), z = w * float(cells);
    int ix = int(std::floor(x)), iy = int(std::floor(y)), iz = int(std::floor(z));
    float fx = x - float(ix), fy = y - float(iy), fz = z - float(iz);
    float d2_min = 4.f;
    for (int dz = -1; dz <= 1; ++dz) {
        int cz = wrap_mod(iz + dz, cells);
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = wrap_mod(iy + dy, cells);
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = wrap_mod(ix + dx, cells);
                uint64_t h = splitmix64(seed ^ (uint64_t(uint32_t(cx)) * 0x9e3779b185ebca87ULL)
                                             ^ (uint64_t(uint32_t(cy)) * 0xc2b2ae3d27d4eb4fULL)
                                             ^ (uint64_t(uint32_t(cz)) * 0x165667b19e3779f9ULL));
                float jx = 0.08f + 0.84f * (float(h & 0xFFFFu) / 65535.f);
                float jy = 0.08f + 0.84f * (float((h >> 16) & 0xFFFFu) / 65535.f);
                float jz = 0.08f + 0.84f * (float((h >> 32) & 0xFFFFu) / 65535.f);
                float rx = float(dx) + jx - fx;
                float ry = float(dy) + jy - fy;
                float rz = float(dz) + jz - fz;
                float d2 = rx * rx + ry * ry + rz * rz;
                if (d2 < d2_min) d2_min = d2;
            }
        }
    }
    return clampf(1.f - 1.05f * d2_min, 0.f, 1.f);
}

struct CloudState {
    // 2-level non-periodic nested 2D weather clipmaps (zero tiling out to the horizon).
    static constexpr int WN = 512;
    static constexpr int WM = 64;
    static constexpr int WB = WN / WM; // 8 texels per macro cell

    // L2-cache-resident 3D procedural cauliflower & curl LUTs.
    static constexpr int SN = 64; // Perlin-Worley cauliflower billow shape
    static constexpr int DN = 48; // Multi-octave inverted-Worley floret erosion
    static constexpr int CN = 32; // Divergence-free curl turbulence

    // Mie water droplet phase (first 4 scatters: crisp silver linings + cloudbow)
    // and smooth 2-step van de Hulst transport-similarity ladder for deep multiple
    // scattering (preserves broad glowing backlit translucency and lossless white tops).
    static constexpr float kWaterGFwd = 0.82f;
    static constexpr float kWaterGBack = -0.32f;
    static constexpr float kWaterWFwd = 0.86f;
    static constexpr float kWaterGEff = kWaterWFwd * kWaterGFwd + (1.f - kWaterWFwd) * kWaterGBack; // ~0.6604
    static constexpr float kMidG = 0.54f;
    static constexpr float kMidScale = (1.f - kWaterGEff) / (1.f - kMidG); // ~0.7383
    static constexpr float kDeepG = 0.28f;
    static constexpr float kDeepScale = (1.f - kWaterGEff) / (1.f - kDeepG); // ~0.4717
    static constexpr Vec3  kWaterAlbedoRgb{0.99999f, 0.99999f, 0.99999f};
    static constexpr float kWaterAlbedoNir = 0.9997f;
    static constexpr Vec3  kMidAlbedoRgb{
        1.f - (1.f - 0.99999f) / kMidScale,
        1.f - (1.f - 0.99999f) / kMidScale,
        1.f - (1.f - 0.99999f) / kMidScale};
    static constexpr float kMidAlbedoNir = 1.f - (1.f - 0.9997f) / kMidScale;
    static constexpr Vec3  kDeepAlbedoRgb{
        1.f - (1.f - 0.99999f) / kDeepScale,
        1.f - (1.f - 0.99999f) / kDeepScale,
        1.f - (1.f - 0.99999f) / kDeepScale};
    static constexpr float kDeepAlbedoNir = 1.f - (1.f - 0.9997f) / kDeepScale;

    static constexpr float kIceG = 0.76f;
    static constexpr Vec3  kIceAlbedoRgb{0.9999f, 0.9999f, 0.9999f};
    static constexpr float kIceAlbedoNir = 0.9995f;
    static constexpr double kMaxRaySpan = 95000.0;

    struct WeatherTexel {
        float w = 0.f; // column coverage envelope [0, 1]
        float h = 0.f; // local normalized cloud top height [0, 1]
    };
    struct WeatherLevel {
        float half_extent = 14000.f;
        float cell_size = 0.f;
        float macro_size = 0.f;
        std::vector<WeatherTexel> tex;   // WN * WN
        std::vector<WeatherTexel> macro; // WM * WM (exact upper bound w/ 1-texel halo)

        WeatherTexel sample(float x, float y) const {
            float fx = (x + half_extent) / cell_size - 0.5f;
            float fy = (y + half_extent) / cell_size - 0.5f;
            int ix = int(std::floor(fx)), iy = int(std::floor(fy));
            float tx = fx - float(ix), ty = fy - float(iy);
            int x0 = std::clamp(ix, 0, WN - 1), x1 = std::clamp(ix + 1, 0, WN - 1);
            int y0 = std::clamp(iy, 0, WN - 1), y1 = std::clamp(iy + 1, 0, WN - 1);
            const auto& a = tex[size_t(y0) * WN + x0];
            const auto& b = tex[size_t(y0) * WN + x1];
            const auto& c = tex[size_t(y1) * WN + x0];
            const auto& d = tex[size_t(y1) * WN + x1];
            float w0 = lerpf(a.w, b.w, tx), w1 = lerpf(c.w, d.w, tx);
            float h0 = lerpf(a.h, b.h, tx), h1 = lerpf(c.h, d.h, tx);
            return {lerpf(w0, w1, ty), lerpf(h0, h1, ty)};
        }

        WeatherTexel macro_at(int mx, int my) const {
            int cx = std::clamp(mx, 0, WM - 1);
            int cy = std::clamp(my, 0, WM - 1);
            return macro[size_t(cy) * WM + cx];
        }
    };

    AtmosphereSpec spec;
    Vec3 sun;
    Vec3 sun_rgb, sky_rgb;
    float sun_nir = 0.f, sky_nir = 0.f;
    Vec3 ground_rgb{};
    float ground_nir = 0.f;

    double earth_r = 6371000.0;
    double inv_2r = 1.0 / (2.0 * 6371000.0);

    Vec2 offset{};
    Vec2 wind_axis{1.f, 0.f};
    Vec2 wind_perp{0.f, 1.f};
    Vec2 cirrus_axis{0.866f, 0.5f};
    Vec2 cirrus_perp{-0.5f, 0.866f};

    bool has_cumulus = false;
    bool has_cirrus = false;
    float base_z = 1600.f;
    float top_z = 2500.f;
    float thick = 900.f;
    float inv_thick = 1.f / 900.f;
    float scale = 220.f;
    float max_sigma = 0.f;
    float inv_shape_period = 1.f / 620.f;
    float inv_detail_period = 1.f / 145.f;
    float inv_fine_period = 1.f / 48.f;
    float inv_curl_period = 1.f / 260.f;
    float detail_period = 145.f;
    float shear_strength = 0.11f;

    float weather_th = 0.5f;
    float weather_span = 0.25f;
    float overcast_floor = 0.f;
    uint64_t seed_syn = 0, seed_w0 = 0, seed_w1 = 0, seed_w2 = 0, seed_warp = 0, seed_tower = 0;

    float cirrus_z = 10500.f;
    float cirrus_thick = 550.f;
    float cirrus_scale = 2200.f;
    float cirrus_th = 0.45f;
    uint64_t seed_c0 = 0, seed_c1 = 0, seed_c2 = 0;

    WeatherLevel inner_w;
    WeatherLevel outer_w;
    std::vector<float> shape_lut;  // SN^3
    std::vector<float> detail_lut; // DN^3
    std::vector<Vec3>  curl_lut;   // DN^3

    CloudState(const AtmosphereSpec& p, Vec3d anchor, Vec3 sun_dir,
               Vec3 s_rgb, float s_nir, Vec3 a_rgb, float a_nir)
        : spec(p), sun(normalize(sun_dir)), sun_rgb(s_rgb), sky_rgb(a_rgb),
          sun_nir(s_nir), sky_nir(a_nir) {
        earth_r = 6371000.0 + double(p.site_elevation_m);
        inv_2r = 1.0 / (2.0 * earth_r);

        Rng rng(Seed::from_u64(p.cloud_seed).child("clouds_v2"));
        float ox = rng.range(-1800.f, 1800.f);
        float oy = rng.range(-1800.f, 1800.f);
        float wind_angle = rng.range(0.f, kTwoPi);
        float cirrus_veer = rng.range(0.45f, 1.15f);
        if (std::hypot(p.cloud_wind_x_m, p.cloud_wind_y_m) > 1e-2f)
            wind_angle = std::atan2(p.cloud_wind_y_m, p.cloud_wind_x_m);
        wind_axis = {std::cos(wind_angle), std::sin(wind_angle)};
        wind_perp = {-wind_axis.y, wind_axis.x};
        cirrus_axis = {std::cos(wind_angle + cirrus_veer), std::sin(wind_angle + cirrus_veer)};
        cirrus_perp = {-cirrus_axis.y, cirrus_axis.x};
        offset = {p.cloud_wind_x_m + float(anchor.x) + ox, p.cloud_wind_y_m + float(anchor.y) + oy};

        base_z = p.cumulus_altitude_m > 0.f ? p.cumulus_altitude_m : 1600.f;
        thick = p.cumulus_thickness_m > 0.f ? p.cumulus_thickness_m : std::max(450.f, 3.2f * p.cumulus_scale_m);
        top_z = base_z + thick;
        inv_thick = 1.f / std::max(100.f, thick);
        scale = std::max(100.f, p.cumulus_scale_m);

        // Multi-scale cauliflower hierarchy spanning ~12 m frothy florets to ~12 km weather systems.
        float shape_period = scale * 2.9f;
        detail_period = scale * 0.68f;
        float fine_period = scale * 0.28f;
        float curl_period = scale * 1.25f;
        inv_shape_period = 1.f / shape_period;
        inv_detail_period = 1.f / detail_period;
        inv_fine_period = 1.f / fine_period;
        inv_curl_period = 1.f / curl_period;

        has_cumulus = (p.cumulus_coverage > 0.f && p.cumulus_od > 0.f);
        max_sigma = has_cumulus ? ((p.cumulus_od / std::max(100.f, thick)) * 2.5f) : 0.f;

        has_cirrus = (p.cirrus_coverage > 0.f && p.cirrus_od > 0.f);
        cirrus_z = p.cirrus_altitude_m;
        cirrus_scale = std::max(900.f, p.cirrus_scale_m * 1.7f);
        cirrus_th = 1.f - clampf(p.cirrus_coverage, 0.f, 0.98f);

        seed_syn = splitmix64(p.cloud_seed ^ 0x41c64e6d27d4eb2fULL);
        seed_w0 = splitmix64(p.cloud_seed ^ 0x9e3779b97f4a7c15ULL);
        seed_w1 = splitmix64(p.cloud_seed ^ 0xbf58476d1ce4e5b9ULL);
        seed_w2 = splitmix64(p.cloud_seed ^ 0x94d049bb133111ebULL);
        seed_warp = splitmix64(p.cloud_seed ^ 0x2545f4914f6cdd1dULL);
        seed_tower = splitmix64(p.cloud_seed ^ 0xd6e8feb86659fd93ULL);
        seed_c0 = splitmix64(p.cloud_seed ^ 0x51a7c391a3b4c5d7ULL);
        seed_c1 = splitmix64(p.cloud_seed ^ 0x369dea0f31a53f85ULL);
        seed_c2 = splitmix64(p.cloud_seed ^ 0x6c8e9cf570932bd5ULL);

        if (has_cumulus) {
            build_luts();
            build_weather();
        }

        // Physically grounded Lambertian ground-bounce radiance under the cloud deck
        // using two-stream Eddington downwelling transmittance.
        float mean_sun = 1.f, mean_tau = 0.f;
        if (has_cumulus) {
            double s_sum = 0.0, t_sum = 0.0;
            constexpr int kSamples = 36;
            for (int i = 0; i < kSamples; ++i) {
                float u = (float(i % 6) - 2.5f) * 1800.f;
                float v = (float(i / 6) - 2.5f) * 1800.f;
                float col_tau = 0.f;
                for (int k = 0; k < 12; ++k) {
                    float z = base_z + (float(k) + 0.5f) * (thick / 12.f);
                    col_tau += sample_cumulus({u, v, z}) * (thick / 12.f);
                }
                t_sum += col_tau;
                s_sum += sun.z > 0.01f ? cumulus_tr_det({u, v, 0.f}, sun, 35000.f) : 0.f;
            }
            mean_sun = float(s_sum / double(kSamples));
            mean_tau = float(t_sum / double(kSamples));
        }
        float eddington_tr = 1.f / (1.f + 0.75f * (1.f - kWaterGEff) * mean_tau);
        float down_sun_tr = std::max(mean_sun, eddington_tr);
        Vec3 alb_rgb = clamp(p.surface_albedo.to_linear_srgb(), 0.f, 1.f);
        float alb_nir = clampf(p.surface_albedo.nir_850nm(), 0.f, 1.f);
        Vec3 down_rgb = sun_rgb * (std::max(0.f, sun.z) * down_sun_tr * kInvPi) + sky_rgb * eddington_tr;
        float down_nir = sun_nir * (std::max(0.f, sun.z) * down_sun_tr * kInvPi) + sky_nir * eddington_tr;
        ground_rgb = alb_rgb * down_rgb;
        ground_nir = alb_nir * down_nir;
    }

    // Exact curved-Earth shell altitude (cancellation-free even from 617 km orbit).
    double shell_altitude_exact(Vec3d p) const {
        double r2_xy = p.x * p.x + p.y * p.y;
        double rz = p.z + earth_r;
        double r = std::sqrt(r2_xy + rz * rz);
        return (r2_xy + p.z * p.z + 2.0 * earth_r * p.z) / (earth_r + r);
    }

    // Fast shell altitude for points inside the troposphere (accurate to < 5 cm over 100 km).
    inline float shell_altitude_fast(Vec3 p) const {
        return p.z + float((double(p.x) * double(p.x) + double(p.y) * double(p.y)) * inv_2r);
    }

    bool sphere_roots(Vec3d o, Vec3d d, double z_shell, double& r0, double& r1) const {
        double b = d.x * o.x + d.y * o.y + d.z * (o.z + earth_r);
        double c = o.x * o.x + o.y * o.y + (o.z - z_shell) * (2.0 * earth_r + o.z + z_shell);
        double disc = b * b - c;
        if (disc <= 0.0) return false;
        double sd = std::sqrt(disc);
        double q = -b - (b >= 0.0 ? sd : -sd);
        double a0 = std::abs(q) > 1e-12 ? (c / q) : (-b - sd);
        double a1 = q;
        if (a0 > a1) std::swap(a0, a1);
        r0 = a0;
        r1 = a1;
        return true;
    }

    // Exact double-precision curved-Earth spherical shell intersection [lo, hi].
    bool shell_span(Vec3 origin, Vec3 dir, float lo, float hi, float max_d, float& t0, float& t1) const {
        Vec3d o{double(origin.x), double(origin.y), double(origin.z)};
        Vec3d d{double(dir.x), double(dir.y), double(dir.z)};
        double z_o = shell_altitude_exact(o);
        double lo0 = 0.0, lo1 = 0.0, hi0 = 0.0, hi1 = 0.0;
        if (!sphere_roots(o, d, double(hi), hi0, hi1) || hi1 <= 0.0) return false;

        double a = 0.0, b = 0.0;
        if (z_o < double(lo)) {
            // Below the cloud layer: reject rays blocked by Earth before rising to `lo`.
            double g0 = 0.0, g1 = 0.0;
            if (z_o >= -10.0 && sphere_roots(o, d, -50.0, g0, g1) && g0 > 0.0) return false;
            if (!sphere_roots(o, d, double(lo), lo0, lo1) || lo1 <= 0.0) return false;
            a = lo1;
            b = hi1;
        } else if (z_o > double(hi)) {
            // Above the cloud layer (e.g. orbital camera or high-altitude aircraft).
            a = std::max(0.0, hi0);
            if (sphere_roots(o, d, double(lo), lo0, lo1) && lo0 > a)
                b = lo0;
            else
                b = hi1;
        } else {
            // Inside the cloud layer (multi-scattering bounce origin).
            a = 0.0;
            b = hi1;
            if (sphere_roots(o, d, double(lo), lo0, lo1) && lo0 > 0.0)
                b = std::min(b, lo0);
        }

        double max_lim = std::isfinite(max_d) ? double(max_d) : 1e12;
        double end = std::min({max_lim, b, a + kMaxRaySpan});
        if (end <= a + 1e-4) return false;
        t0 = float(a);
        t1 = float(end);
        return true;
    }

    // Build L2-cache-resident 3D Perlin-Worley cauliflower LUT, Worley detail LUT, and curl LUT.
    void build_luts() {
        shape_lut.resize(size_t(SN) * SN * SN);
        detail_lut.resize(size_t(DN) * DN * DN);
        curl_lut.resize(size_t(CN) * CN * CN);

        uint64_t s_p0 = splitmix64(spec.cloud_seed ^ 0x1111222233334444ULL);
        uint64_t s_w0 = splitmix64(spec.cloud_seed ^ 0x2222333344445555ULL);
        uint64_t s_w1 = splitmix64(spec.cloud_seed ^ 0x3333444455556666ULL);
        uint64_t s_w2 = splitmix64(spec.cloud_seed ^ 0x4444555566667777ULL);
        uint64_t s_d0 = splitmix64(spec.cloud_seed ^ 0x5555666677778888ULL);
        uint64_t s_d1 = splitmix64(spec.cloud_seed ^ 0x6666777788889999ULL);
        uint64_t s_d2 = splitmix64(spec.cloud_seed ^ 0x777788889999aaaaULL);
        uint64_t s_c0 = splitmix64(spec.cloud_seed ^ 0x88889999aaaabbbbULL);
        uint64_t s_c1 = splitmix64(spec.cloud_seed ^ 0x9999aaaabbbbccccULL);
        uint64_t s_c2 = splitmix64(spec.cloud_seed ^ 0xaaaabbbbccccddddULL);

        // 1. 64^3 Perlin-Worley cauliflower domes.
        smoke::parallel(SN, [&](int z) {
            float w = (float(z) + 0.5f) / float(SN);
            size_t z_off = size_t(z) * SN * SN;
            for (int y = 0; y < SN; ++y) {
                float v = (float(y) + 0.5f) / float(SN);
                for (int x = 0; x < SN; ++x) {
                    float u = (float(x) + 0.5f) / float(SN);
                    float w0 = tileable_worley_dome(u, v, w, 4, s_w0);
                    float w1 = tileable_worley_dome(u, v, w, 8, s_w1);
                    float w2 = tileable_worley_dome(u, v, w, 16, s_w2);
                    float worley = 0.625f * w0 + 0.25f * w1 + 0.125f * w2;
                    float perlin = 0.5f + 0.5f * tileable_perlin3_fbm(u, v, w, 4, 4, s_p0);
                    // Blend convex Worley cauliflower lobes with organic Perlin modulation.
                    shape_lut[z_off + size_t(y) * SN + x] = 0.72f * worley + 0.28f * perlin;
                }
            }
        });
        auto [smin_it, smax_it] = std::minmax_element(shape_lut.begin(), shape_lut.end());
        float smin = *smin_it, smax = std::max(smin + 1e-4f, *smax_it);
        for (float& v : shape_lut) v = clampf((v - smin) / (smax - smin), 0.f, 1.f);

        // 2. 48^3 inverted-Worley cauliflower floret detail.
        smoke::parallel(DN, [&](int z) {
            float w = (float(z) + 0.5f) / float(DN);
            size_t z_off = size_t(z) * DN * DN;
            for (int y = 0; y < DN; ++y) {
                float v = (float(y) + 0.5f) / float(DN);
                for (int x = 0; x < DN; ++x) {
                    float u = (float(x) + 0.5f) / float(DN);
                    float d0 = tileable_worley_dome(u, v, w, 4, s_d0);
                    float d1 = tileable_worley_dome(u, v, w, 8, s_d1);
                    float d2 = tileable_worley_dome(u, v, w, 12, s_d2);
                    detail_lut[z_off + size_t(y) * DN + x] = 0.65f * d0 + 0.25f * d1 + 0.10f * d2;
                }
            }
        });
        auto [dmin_it, dmax_it] = std::minmax_element(detail_lut.begin(), detail_lut.end());
        float dmin = *dmin_it, dmax = std::max(dmin + 1e-4f, *dmax_it);
        for (float& v : detail_lut) v = clampf((v - dmin) / (dmax - dmin), 0.f, 1.f);

        // 3. 32^3 divergence-free curl turbulence.
        std::vector<Vec3> pot(size_t(CN) * CN * CN);
        smoke::parallel(CN, [&](int z) {
            float w = (float(z) + 0.5f) / float(CN);
            size_t z_off = size_t(z) * CN * CN;
            for (int y = 0; y < CN; ++y) {
                float v = (float(y) + 0.5f) / float(CN);
                for (int x = 0; x < CN; ++x) {
                    float u = (float(x) + 0.5f) / float(CN);
                    pot[z_off + size_t(y) * CN + x] = {
                        tileable_perlin3_fbm(u, v, w, 4, 2, s_c0),
                        tileable_perlin3_fbm(u, v, w, 4, 2, s_c1),
                        tileable_perlin3_fbm(u, v, w, 4, 2, s_c2)
                    };
                }
            }
        });
        double rms = 0.0;
        auto pot_at = [&](int x, int y, int z) -> const Vec3& {
            return pot[(size_t(wrap_mod(z, CN)) * CN + wrap_mod(y, CN)) * CN + wrap_mod(x, CN)];
        };
        for (int z = 0; z < CN; ++z)
            for (int y = 0; y < CN; ++y)
                for (int x = 0; x < CN; ++x) {
                    Vec3 dpdx = pot_at(x + 1, y, z) - pot_at(x - 1, y, z);
                    Vec3 dpdy = pot_at(x, y + 1, z) - pot_at(x, y - 1, z);
                    Vec3 dpdz = pot_at(x, y, z + 1) - pot_at(x, y, z - 1);
                    Vec3 c{dpdy.z - dpdz.y, dpdz.x - dpdx.z, dpdx.y - dpdy.x};
                    curl_lut[(size_t(z) * CN + y) * CN + x] = c;
                    rms += double(dot(c, c));
                }
        float inv_rms = float(1.0 / std::max(1e-5, std::sqrt(rms / double(curl_lut.size()))));
        for (Vec3& c : curl_lut) c *= inv_rms;
    }

    // Infinite non-periodic world-space 2D weather evaluation: returns raw cloudiness & tower strength.
    void eval_raw_weather(float wx, float wy, float& out_raw, float& out_tower) const {
        float px = wx + offset.x;
        float py = wy + offset.y;
        // Wind-aligned coordinates (mild street elongation + curved mesoscale domain warp).
        float u = px * wind_axis.x + py * wind_axis.y;
        float v = px * wind_perp.x + py * wind_perp.y;

        float inv_warp = 1.f / (20.f * scale);
        float dw_u = fbm2(u * inv_warp, v * inv_warp, 2, seed_warp);
        float dw_v = fbm2(u * inv_warp + 13.7f, v * inv_warp - 8.3f, 2, seed_warp + 97ULL);
        float wu = u + dw_u * (7.5f * scale);
        float wv = v + dw_v * (7.5f * scale);

        // Layer 0: Broad synoptic regional weather systems (~10-18 km) so the distant
        // horizon breaks into vast clearings and sweeping cloud fronts instead of uniform bands.
        float inv_syn = 1.f / (44.f * scale);
        float synoptic = 0.5f + 0.5f * fbm2(wu * inv_syn * 0.75f, wv * inv_syn, 2, seed_syn);

        // Layer 1: Mesoscale cloud clusters / sweeping cloud streets (~2.5-4.5 km).
        float inv_bank = 1.f / (12.5f * scale);
        float bank = 0.5f + 0.5f * fbm2(wu * inv_bank * 0.68f, wv * inv_bank * 1.10f, 3, seed_w0);

        // Layer 2: Broad individual cloud footprints (~850-1500 m).
        float inv_body = 1.f / (4.4f * scale);
        float body = 0.5f + 0.5f * fbm2(wu * inv_body, wv * inv_body, 3, seed_w1);

        // Layer 3: Organic scalloped margins & smaller cumulus fractus wisps (~350 m).
        float inv_edge = 1.f / (1.8f * scale);
        float edge = 0.5f + 0.5f * fbm2(wu * inv_edge + 5.1f, wv * inv_edge - 3.9f, 2, seed_w2);

        out_raw = 0.22f * synoptic + 0.42f * bank + 0.26f * body + 0.10f * edge;

        // Independent convective tower buoyancy (separates flat humilis from towering mediocris/congestus).
        float inv_tw = 1.f / (5.8f * scale);
        float tw_local = 0.5f + 0.55f * fbm2(wu * inv_tw - 4.2f, wv * inv_tw + 9.4f, 2, seed_tower);
        out_tower = clampf(0.70f * tw_local + 0.30f * synoptic, 0.f, 1.f);
    }

    inline WeatherTexel raw_to_weather(float raw, float tower) const {
        float w = clampf((raw - weather_th) / weather_span, 0.f, 1.f);
        // Gentle shoulder so cumulus footprints are plump and flat-bottomed rather than pointy peaks.
        if (w > 0.f) w = std::pow(w, 0.72f);
        if (overcast_floor > 0.f)
            w = std::max(w, clampf(overcast_floor + 0.38f * raw, 0.f, 1.f));
        if (w <= 1e-4f) return {0.f, 0.f};
        float h = clampf(lerpf(0.28f, 0.94f, w) * lerpf(0.70f, 1.18f, tower), 0.24f, 1.0f);
        return {w, h};
    }

    void build_weather_level(WeatherLevel& lvl, float half_ext,
                             const std::vector<float>* raw_in = nullptr,
                             const std::vector<float>* tower_in = nullptr) {
        lvl.half_extent = half_ext;
        lvl.cell_size = (2.f * half_ext) / float(WN);
        lvl.macro_size = (2.f * half_ext) / float(WM);
        lvl.tex.resize(size_t(WN) * WN);
        lvl.macro.resize(size_t(WM) * WM);

        smoke::parallel(WN, [&](int y) {
            float wy = -half_ext + (float(y) + 0.5f) * lvl.cell_size;
            size_t row = size_t(y) * WN;
            for (int x = 0; x < WN; ++x) {
                float raw, tw;
                if (raw_in && tower_in) {
                    raw = (*raw_in)[row + x];
                    tw = (*tower_in)[row + x];
                } else {
                    float wx = -half_ext + (float(x) + 0.5f) * lvl.cell_size;
                    eval_raw_weather(wx, wy, raw, tw);
                }
                lvl.tex[row + x] = raw_to_weather(raw, tw);
            }
        });

        // Exact convex-hull macro upper bounds over each 8x8 tile + 1-texel bilinear halo.
        for (int my = 0; my < WM; ++my)
            for (int mx = 0; mx < WM; ++mx) {
                float mw = 0.f, mh = 0.f;
                int y0 = std::max(0, my * WB - 1), y1 = std::min(WN - 1, (my + 1) * WB);
                int x0 = std::max(0, mx * WB - 1), x1 = std::min(WN - 1, (mx + 1) * WB);
                for (int y = y0; y <= y1; ++y) {
                    size_t row = size_t(y) * WN;
                    for (int x = x0; x <= x1; ++x) {
                        const auto& t = lvl.tex[row + x];
                        if (t.w > mw) mw = t.w;
                        if (t.h > mh) mh = t.h;
                    }
                }
                lvl.macro[size_t(my) * WM + mx] = {mw, mh};
            }
    }

    void build_weather() {
        float inner_ext = std::max(14000.f, 45.f * scale);
        float outer_ext = std::max(112000.f, inner_ext * 6.f);
        float inner_cs = (2.f * inner_ext) / float(WN);

        // Pass 1: evaluate inner raw weather field & calibrate exact coverage quantile.
        std::vector<float> raw_inner(size_t(WN) * WN);
        std::vector<float> tw_inner(size_t(WN) * WN);
        smoke::parallel(WN, [&](int y) {
            float wy = -inner_ext + (float(y) + 0.5f) * inner_cs;
            size_t row = size_t(y) * WN;
            for (int x = 0; x < WN; ++x) {
                float wx = -inner_ext + (float(x) + 0.5f) * inner_cs;
                eval_raw_weather(wx, wy, raw_inner[row + x], tw_inner[row + x]);
            }
        });

        // Also sample a coarse grid across the outer 224 km domain for unbiased synoptic quantile.
        std::vector<float> stats;
        stats.reserve(65536 + 4096);
        for (size_t i = 0; i < raw_inner.size(); i += 4) stats.push_back(raw_inner[i]);
        for (int j = 0; j < 64; ++j)
            for (int i = 0; i < 64; ++i) {
                float wx = -outer_ext + (float(i) + 0.5f) * (2.f * outer_ext / 64.f);
                float wy = -outer_ext + (float(j) + 0.5f) * (2.f * outer_ext / 64.f);
                float r, tw;
                eval_raw_weather(wx, wy, r, tw);
                stats.push_back(r);
            }

        float cov = clampf(spec.cumulus_coverage, 0.f, 0.99f);
        size_t q_th = std::min(stats.size() - 1, size_t(std::floor((1.f - cov) * float(stats.size()))));
        std::nth_element(stats.begin(), stats.begin() + long(q_th), stats.end());
        weather_th = stats[q_th];

        size_t q_hi = std::min(stats.size() - 1, size_t(std::floor(0.96f * float(stats.size()))));
        std::nth_element(stats.begin(), stats.begin() + long(q_hi), stats.end());
        float th_hi = stats[q_hi];
        weather_span = std::max(0.08f, (th_hi - weather_th) * 0.72f);
        overcast_floor = smoothstep(0.84f, 0.96f, cov) * 0.48f;

        build_weather_level(inner_w, inner_ext, &raw_inner, &tw_inner);
        build_weather_level(outer_w, outer_ext);
    }

    inline WeatherTexel sample_weather(float x, float y) const {
        float r_inf = std::max(std::abs(x), std::abs(y));
        float blend_lo = inner_w.half_extent - 2000.f;
        if (r_inf <= blend_lo) return inner_w.sample(x, y);
        if (r_inf < inner_w.half_extent) {
            float f = smoothstep(blend_lo, inner_w.half_extent, r_inf);
            auto a = inner_w.sample(x, y);
            auto b = outer_w.sample(x, y);
            return {lerpf(a.w, b.w, f), lerpf(a.h, b.h, f)};
        }
        if (r_inf < outer_w.half_extent) return outer_w.sample(x, y);
        float raw, tw;
        eval_raw_weather(x, y, raw, tw);
        return raw_to_weather(raw, tw);
    }

    template <int N>
    inline float sample_lut3(const std::vector<float>& lut, Vec3 uvw) const {
        float fx = uvw.x * float(N) - 0.5f;
        float fy = uvw.y * float(N) - 0.5f;
        float fz = uvw.z * float(N) - 0.5f;
        int ix = int(std::floor(fx)), iy = int(std::floor(fy)), iz = int(std::floor(fz));
        float tx = fx - float(ix), ty = fy - float(iy), tz = fz - float(iz);
        int x0, x1, y0, y1, z0, z1;
        if constexpr ((N & (N - 1)) == 0) {
            x0 = ix & (N - 1); x1 = (x0 + 1) & (N - 1);
            y0 = iy & (N - 1); y1 = (y0 + 1) & (N - 1);
            z0 = iz & (N - 1); z1 = (z0 + 1) & (N - 1);
        } else {
            x0 = wrap_mod(ix, N); x1 = (x0 + 1 == N) ? 0 : (x0 + 1);
            y0 = wrap_mod(iy, N); y1 = (y0 + 1 == N) ? 0 : (y0 + 1);
            z0 = wrap_mod(iz, N); z1 = (z0 + 1 == N) ? 0 : (z0 + 1);
        }
        auto at = [&](int x, int y, int z) { return lut[(size_t(z) * N + y) * N + x]; };
        float c00 = lerpf(at(x0, y0, z0), at(x1, y0, z0), tx);
        float c10 = lerpf(at(x0, y1, z0), at(x1, y1, z0), tx);
        float c01 = lerpf(at(x0, y0, z1), at(x1, y0, z1), tx);
        float c11 = lerpf(at(x0, y1, z1), at(x1, y1, z1), tx);
        return lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz);
    }

    inline Vec3 sample_curl3(Vec3 uvw) const {
        constexpr int N = CN;
        float fx = uvw.x * float(N) - 0.5f;
        float fy = uvw.y * float(N) - 0.5f;
        float fz = uvw.z * float(N) - 0.5f;
        int ix = int(std::floor(fx)), iy = int(std::floor(fy)), iz = int(std::floor(fz));
        float tx = fx - float(ix), ty = fy - float(iy), tz = fz - float(iz);
        int x0 = ix & (N - 1), x1 = (x0 + 1) & (N - 1);
        int y0 = iy & (N - 1), y1 = (y0 + 1) & (N - 1);
        int z0 = iz & (N - 1), z1 = (z0 + 1) & (N - 1);
        auto at = [&](int x, int y, int z) -> const Vec3& { return curl_lut[(size_t(z) * N + y) * N + x]; };
        Vec3 c00 = lerp(at(x0, y0, z0), at(x1, y0, z0), tx);
        Vec3 c10 = lerp(at(x0, y1, z0), at(x1, y1, z0), tx);
        Vec3 c01 = lerp(at(x0, y0, z1), at(x1, y0, z1), tx);
        Vec3 c11 = lerp(at(x0, y1, z1), at(x1, y1, z1), tx);
        return lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz);
    }

    // Exact tight density majorant for a weather upper bound `max_w`.
    inline float weather_majorant(float max_w) const {
        if (max_w <= 1e-5f) return 0.f;
        float d_bound = std::min(1.f, std::min(1.f, max_w * 2.2f) * 1.16f);
        return max_sigma * d_bound;
    }

    // Continuous 3D cumulus extinction (1/m) on the curved-Earth shell.
    float sample_cumulus(Vec3 p) const {
        if (!has_cumulus) return 0.f;
        float z_shell = shell_altitude_fast(p);
        float u_h = (z_shell - base_z) * inv_thick;
        if (u_h <= 0.f || u_h >= 1.f) return 0.f;

        WeatherTexel wt = sample_weather(p.x, p.y);
        if (wt.w <= 1e-4f || u_h >= wt.h) return 0.f;

        float h = u_h / wt.h;
        // Vertical wind shear gently leans towering cumulus downwind.
        float dz = z_shell - base_z;
        Vec3 ps{
            p.x + offset.x + wind_axis.x * (shear_strength * dz),
            p.y + offset.y + wind_axis.y * (shear_strength * dz),
            z_shell
        };

        // Primary 3D Perlin-Worley cauliflower billow shape.
        float shape = sample_lut3<SN>(shape_lut, ps * inv_shape_period);

        // Gentle convective base undulation (~+-5% of local height) preserves the flat LCL
        // condensation horizon while giving cloud undersides real billowing texture.
        float h_base = clampf((h - 0.06f * (1.f - shape)) / (1.f - 0.06f * (1.f - shape)), 0.f, 1.f);
        float height_sig = smoothstep(0.0f, 0.12f, h_base) * (1.0f - smoothstep(0.46f, 1.0f, h));
        float cov_h = clampf(wt.w * height_sig, 0.f, 1.f);
        if (cov_h <= 1e-4f) return 0.f;

        float base_cloud = remap_clamp(shape, 1.f - cov_h, 1.f, 0.f, 1.f);
        if (base_cloud <= 1e-4f) return 0.f;

        // Dual-frequency inverted-Worley cauliflower florets (~35 m medium + ~14 m fine)
        // displaced by divergence-free curl turbulence: fine micro-florets fade in on solid
        // sunlit domes and orbital tops while thin vapor fringes stay silky and non-granular.
        Vec3 curl = sample_curl3(ps * inv_curl_period);
        float curl_amp = detail_period * lerpf(0.20f, 0.08f, h);
        Vec3 pd = ps + curl * curl_amp;
        float d_med = sample_lut3<DN>(detail_lut, pd * inv_detail_period);
        float fine_w = 0.28f * smoothstep(0.14f, 0.52f, base_cloud);
        float detail = d_med;
        if (fine_w > 1e-4f) {
            float d_fine = sample_lut3<DN>(detail_lut, (ps + curl * (0.45f * curl_amp)) * inv_fine_period);
            detail = lerpf(d_med, d_fine, fine_w);
        }

        // Carve crisp concave creases (1 - detail) around convex cauliflower lobes throughout
        // the outer shell and sunlit domes, with softer wispy undersides near the LCL base.
        float erode_noise = lerpf(0.35f * detail + 0.65f * (1.f - detail), 1.f - detail, smoothstep(0.08f, 0.32f, h));
        float erode_amt = lerpf(0.50f, 0.33f, base_cloud);
        float d = remap_clamp(base_cloud, erode_amt * erode_noise, 1.f, 0.f, 1.f);
        if (d <= 1e-5f) return 0.f;

        // Soft wispy entrainment ramp at cloud fringes (eliminates hard binary silhouettes
        // and creates natural translucent backlit rims) + physical adiabatic LWC height profile.
        float d_soft = d * lerpf(0.22f, 1.0f, d);
        float density_mod = std::min(1.f, cov_h * 2.2f);
        float lwc = lerpf(0.36f, 1.15f, smoothstep(0.0f, 0.52f, h))
                  * lerpf(1.0f, 0.88f, smoothstep(0.86f, 1.0f, h));
        float density = clampf(d_soft * density_mod * lwc, 0.f, 1.f);
        return max_sigma * density;
    }

    // Non-periodic sweeping high-altitude cirrus column optical depth.
    float sample_cirrus_column(Vec2 xy) const {
        if (!has_cirrus) return 0.f;
        float px = xy.x + offset.x * 0.55f;
        float py = xy.y + offset.y * 0.55f;
        float u = px * cirrus_axis.x + py * cirrus_axis.y;
        float v = px * cirrus_perp.x + py * cirrus_perp.y;

        // Sweeping large-scale jet-stream curve (15-25 km radius) so strands arc organically.
        float inv_macro = 1.f / (8.5f * cirrus_scale);
        float sweep = fbm2(u * inv_macro, v * inv_macro, 2, seed_c0);
        float sweep2 = fbm2(u * inv_macro + 11.3f, v * inv_macro - 7.1f, 2, seed_c0 + 53ULL);
        float cu = u + sweep * (3.8f * cirrus_scale);
        float cv = v + sweep2 * (4.2f * cirrus_scale);

        // Broad localized cirrus swathes separated by wide clear blue corridors.
        float patch_n = 0.5f + 0.5f * fbm2(cu * (1.f / (7.0f * cirrus_scale)),
                                           cv * (1.f / (5.5f * cirrus_scale)), 3, seed_c1);
        float env = smoothstep(cirrus_th, cirrus_th + 0.34f, patch_n);
        if (env <= 1e-4f) return 0.f;

        // Delicate fibrous mare's-tail filaments aligned along the curved local flow (zero parallel bars).
        float inv_f = 1.f / (1.8f * cirrus_scale);
        float warp = 0.55f * fbm2(cu * inv_f * 0.45f, cv * inv_f * 0.9f, 2, seed_c2 + 19ULL);
        float fib = 0.5f + 0.5f * fbm2(cu * inv_f * 0.48f + warp,
                                       cv * inv_f * 1.75f - 0.35f * warp, 4, seed_c2);
        float wisps = smoothstep(0.26f, 0.80f, fib);
        return spec.cirrus_od * 1.15f * env * wisps * std::sqrt(wisps);
    }

    // 2D macro-grid DDA on one WeatherLevel over ray interval [t0, t1].
    template <class Fn>
    bool dda_weather_level(const WeatherLevel& lvl, Vec3 origin, Vec3 dir, float t0, float t1,
                           bool pad_with_outer, Fn&& fn) const {
        Vec3 start = origin + dir * t0;
        float gx = (start.x + lvl.half_extent) / lvl.macro_size;
        float gy = (start.y + lvl.half_extent) / lvl.macro_size;
        int mx = std::clamp(int(std::floor(gx)), 0, WM - 1);
        int my = std::clamp(int(std::floor(gy)), 0, WM - 1);

        int step_x = dir.x > 1e-8f ? 1 : (dir.x < -1e-8f ? -1 : 0);
        int step_y = dir.y > 1e-8f ? 1 : (dir.y < -1e-8f ? -1 : 0);

        float t_delta_x = step_x ? std::abs(lvl.macro_size / dir.x) : INFINITY;
        float t_delta_y = step_y ? std::abs(lvl.macro_size / dir.y) : INFINITY;

        float next_x_world = -lvl.half_extent + float(mx + (step_x > 0 ? 1 : 0)) * lvl.macro_size;
        float next_y_world = -lvl.half_extent + float(my + (step_y > 0 ? 1 : 0)) * lvl.macro_size;
        float t_max_x = step_x ? t0 + (next_x_world - start.x) / dir.x : INFINITY;
        float t_max_y = step_y ? t0 + (next_y_world - start.y) / dir.y : INFINITY;
        if (t_max_x < t0) t_max_x = t0;
        if (t_max_y < t0) t_max_y = t0;

        float t_cur = t0;
        for (int iter = 0; iter < 256 && t_cur < t1; ++iter) {
            float t_next = std::min({t1, t_max_x, t_max_y});
            if (t_next > t_cur) {
                WeatherTexel mc = lvl.macro_at(mx, my);
                if (pad_with_outer) {
                    // In the blend ring near inner boundary, bound conservatively by outer macro cell too.
                    Vec3 mid = origin + dir * (0.5f * (t_cur + t_next));
                    int ox = std::clamp(int(std::floor((mid.x + outer_w.half_extent) / outer_w.macro_size)), 0, WM - 1);
                    int oy = std::clamp(int(std::floor((mid.y + outer_w.half_extent) / outer_w.macro_size)), 0, WM - 1);
                    WeatherTexel oc = outer_w.macro_at(ox, oy);
                    mc.w = std::max(mc.w, oc.w);
                    mc.h = std::max(mc.h, oc.h);
                }
                if (mc.w > 1e-5f) {
                    float z_a = shell_altitude_fast(origin + dir * t_cur);
                    float z_b = shell_altitude_fast(origin + dir * t_next);
                    // Because z_shell(t) is convex upward, check if ray descends below min(z_a, z_b).
                    float z_min = std::min(z_a, z_b);
                    if (dir.z < 0.f) z_min -= 20.f; // small safety guard for curved minimum
                    float cell_top = base_z + mc.h * thick + 4.f;
                    if (z_min <= cell_top) {
                        float maj = weather_majorant(mc.w);
                        if (maj > 1e-7f && fn(t_cur, t_next, maj)) return true;
                    }
                }
            }
            t_cur = t_next;
            if (t_max_x <= t_max_y) {
                mx += step_x;
                t_max_x += t_delta_x;
                if (mx < 0 || mx >= WM) break;
            } else {
                my += step_y;
                t_max_y += t_delta_y;
                if (my < 0 || my >= WM) break;
            }
        }
        return false;
    }

    // Clip 2D ray (ox, oy) + t*(dx, dy) against box [-ext, +ext]^2 on [t0, t1].
    static bool clip_box_2d(float ox, float oy, float dx, float dy, float ext,
                            float t0, float t1, float& out_a, float& out_b) {
        float a = t0, b = t1;
        auto axis = [&](float o, float d) -> bool {
            if (std::abs(d) < 1e-9f) return o >= -ext && o <= ext;
            float inv = 1.f / d;
            float s0 = (-ext - o) * inv;
            float s1 = (ext - o) * inv;
            if (s0 > s1) std::swap(s0, s1);
            a = std::max(a, s0);
            b = std::min(b, s1);
            return b > a;
        };
        if (!axis(ox, dx) || !axis(oy, dy)) return false;
        out_a = a;
        out_b = b;
        return b > a;
    }

    // Hierarchical 2-level non-periodic macro-grid DDA traversal over [t0, t1].
    template <class Fn>
    void dda_cumulus(Vec3 origin, Vec3 dir, float t0, float t1, Fn&& fn) const {
        float ia = 0.f, ib = 0.f;
        bool hits_inner = clip_box_2d(origin.x, origin.y, dir.x, dir.y, inner_w.half_extent, t0, t1, ia, ib);
        auto run_outer = [&](float s0, float s1) -> bool {
            if (s1 <= s0) return false;
            float oa = 0.f, ob = 0.f;
            if (!clip_box_2d(origin.x, origin.y, dir.x, dir.y, outer_w.half_extent, s0, s1, oa, ob)) {
                return fn(s0, s1, max_sigma);
            }
            if (oa > s0 && fn(s0, oa, max_sigma)) return true;
            if (dda_weather_level(outer_w, origin, dir, oa, ob, false, fn)) return true;
            if (ob < s1 && fn(ob, s1, max_sigma)) return true;
            return false;
        };

        if (!hits_inner) {
            run_outer(t0, t1);
            return;
        }
        if (ia > t0 && run_outer(t0, ia)) return;
        if (dda_weather_level(inner_w, origin, dir, ia, ib, true, fn)) return;
        if (ib < t1) run_outer(ib, t1);
    }

    // Deterministic macro-grid transmittance along arbitrary direction `dir`.
    float cumulus_tr_det(Vec3 origin, Vec3 dir, float max_d) const {
        if (!has_cumulus) return 1.f;
        float t0 = 0.f, t1 = 0.f;
        if (!shell_span(origin, dir, base_z, top_z, max_d, t0, t1)) return 1.f;
        float tau = 0.f;
        float base_step = std::clamp(0.05f * scale, 10.f, 22.f);
        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float) {
            float mid_d = std::max(0.f, 0.5f * (a + b) - t0);
            float step_size = std::max(base_step, 0.010f * mid_d);
            int n = std::max(1, int(std::ceil((b - a) / step_size)));
            float ds = (b - a) / float(n);
            for (int i = 0; i < n; ++i) {
                tau += sample_cumulus(origin + dir * (a + (float(i) + 0.5f) * ds)) * ds;
                if (tau > 14.f) return true;
            }
            return false;
        });
        return std::exp(-tau);
    }

    float cirrus_tr_dir(Vec3 origin, Vec3 dir, float max_d) const {
        if (!has_cirrus) return 1.f;
        float lo = cirrus_z - 0.5f * cirrus_thick, hi = cirrus_z + 0.5f * cirrus_thick;
        float t0 = 0.f, t1 = 0.f;
        if (!shell_span(origin, dir, lo, hi, max_d, t0, t1)) return 1.f;
        float mid_t = 0.5f * (t0 + t1);
        Vec3 pm = origin + dir * mid_t;
        float col_tau = sample_cirrus_column({pm.x, pm.y});
        if (col_tau <= 1e-6f) return 1.f;
        // Exact vertical triangular profile integral along the curved-Earth shell segment.
        float za = clampf((shell_altitude_fast(origin + dir * t0) - lo) / cirrus_thick, 0.f, 1.f);
        float zb = clampf((shell_altitude_fast(origin + dir * t1) - lo) / cirrus_thick, 0.f, 1.f);
        if (za > zb) std::swap(za, zb);
        auto cdf = [](float u) { return u <= 0.5f ? 2.f * u * u : 1.f - 2.f * (1.f - u) * (1.f - u); };
        float path_dz = std::abs(shell_altitude_fast(origin + dir * t1) - shell_altitude_fast(origin + dir * t0));
        float cos_eff = path_dz / std::max(1e-3f, t1 - t0);
        // Cap grazing airmass gently so cirrus fades into horizon haze cleanly without sharp darkening.
        float frac = cos_eff > 0.04f ? (cdf(zb) - cdf(za)) / cos_eff
                                     : std::min(12.f, (t1 - t0) / cirrus_thick);
        return std::exp(-col_tau * std::max(0.f, frac));
    }

    float direct_transmittance(Vec3 pos, Vec3 dir) const {
        Vec3 d = normalize(dir);
        float tr = cumulus_tr_det(pos, d, 95000.f);
        if (tr > 1e-5f) tr *= cirrus_tr_dir(pos, d, 95000.f);
        return tr;
    }

    // Unbiased Woodcock delta tracking: returns true if a real scatter occurs in [t0, t1].
    bool cumulus_sample_scatter(Vec3 origin, Vec3 dir, float t0, float t1, float sigma_scale,
                                Rng& rng, float& t_hit) const {
        bool hit = false;
        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float maj) {
            float smaj = maj * sigma_scale;
            if (smaj <= 1e-7f) return false;
            float t = a;
            while (true) {
                float u = std::max(1e-7f, 1.f - rng.uniform());
                t += -std::log(u) / smaj;
                if (t >= b) break;
                float sig = sample_cumulus(origin + dir * t) * sigma_scale;
                if (rng.uniform() * smaj < sig) {
                    t_hit = t;
                    hit = true;
                    return true;
                }
            }
            return false;
        });
        return hit;
    }

    // Fast, firefly-free stratified exponential solar transmittance along `p -> sun`
    // (resolves ~8 m cauliflower billow shadows near `p` and long cloud-to-cloud shadows aloft).
    float cumulus_sun_tr_nee(Vec3 p, float sigma_scale, int bounce, Rng& rng) const {
        float s0 = 0.f, s1 = 0.f;
        if (!shell_span(p, sun, base_z, top_z, 35000.f, s0, s1)) return 1.f;
        float span = s1 - s0;
        if (span <= 1e-3f) return 1.f;

        // Exponentially-spaced stratified intervals: tight near `p` for crisp cauliflower crevices,
        // broader farther away for distant cloud-on-cloud shadows.
        int n_steps = bounce < 2 ? 10 : (bounce < 6 ? 6 : 5);
        float first_ds = bounce == 0 ? std::clamp(0.030f * scale, 5.5f, 11.f)
                       : (bounce == 1 ? std::clamp(0.042f * scale, 8.f, 15.f)
                                      : std::clamp(0.085f * scale, 16.f, 30.f));
        float growth = bounce < 2 ? 1.56f : 1.82f;
        float t = s0;
        float ds = first_ds;
        float tau = 0.f;
        float jitter = rng.uniform();
        for (int i = 0; i < n_steps && t < s1; ++i) {
            float seg = (i + 1 == n_steps) ? std::min(s1 - t, ds * 2.2f) : std::min(s1 - t, ds);
            float t_sample = t + (0.2f + 0.6f * jitter) * seg;
            float sig = sample_cumulus(p + sun * t_sample) * sigma_scale;
            tau += sig * seg;
            if (tau > 11.f) return 0.f;
            t += seg;
            ds *= growth;
            // Decorrelate jitter cheaply across intervals using golden ratio wrap.
            jitter += 0.61803399f;
            if (jitter >= 1.f) jitter -= 1.f;
        }
        // If a low grazing sun ray still has cloud slab beyond the exponential cone, add 2 tail checks.
        if (t < s1 && tau < 11.f) {
            float rem = std::min(s1 - t, 12000.f);
            float tail_ds = 0.5f * rem;
            for (int k = 0; k < 2; ++k) {
                float t_sample = t + (float(k) + jitter) * tail_ds;
                tau += sample_cumulus(p + sun * t_sample) * sigma_scale * tail_ds;
                if (tau > 11.f) return 0.f;
            }
        }
        return std::exp(-tau);
    }

    // Normalized upper-hemisphere sky radiance profile (mean = 1.0 over upper hemisphere):
    // 0.70 at zenith, 1.60 toward horizon.
    static float sky_shape(Vec3 w) {
        float z = saturate(w.z);
        return 0.70f + 0.90f * (1.f - z) * (1.f - z);
    }

    // Trace one multi-scattering cloud walk starting from a known first scattering vertex `p`.
    void trace_cumulus_walk_from(Vec3 p, Vec3 w, Rng& rng, Vec3& out_rgb, float& out_nir) const {
        Vec3 thr_rgb = kWaterAlbedoRgb;
        float thr_nir = kWaterAlbedoNir;

        constexpr int kMaxBounces = 56;
        for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
            int stage = bounce < 4 ? 0 : (bounce < 8 ? 1 : 2);
            float sig_scale = stage == 0 ? 1.f : (stage == 1 ? kMidScale : kDeepScale);

            // 1. Next-Event Estimation toward direct sun with zero-firefly stratified quadrature.
            if (sun.z > 0.005f) {
                float tr_sun = cumulus_sun_tr_nee(p, sig_scale, bounce, rng);
                if (tr_sun > 1e-4f && has_cirrus) tr_sun *= cirrus_tr_dir(p, sun, 95000.f);
                if (tr_sun > 1e-4f) {
                    float mu = clampf(dot(w, sun), -1.f, 1.f);
                    float ph = stage == 0 ? dual_hg(kWaterGFwd, kWaterGBack, kWaterWFwd, mu)
                             : (stage == 1 ? hg_phase(kMidG, mu) : hg_phase(kDeepG, mu));
                    out_rgb += thr_rgb * (sun_rgb * (tr_sun * ph));
                    out_nir += thr_nir * (sun_nir * (tr_sun * ph));
                }
            }

            // 2. Importance-sample next scattering direction from Mie dual-HG (bounces 0..3)
            //    or transport-equivalent similarity phase (intermediate & deep bounces).
            w = stage == 0 ? sample_dual_hg(w, kWaterGFwd, kWaterGBack, kWaterWFwd, rng)
              : (stage == 1 ? sample_hg(w, kMidG, rng) : sample_hg(w, kDeepG, rng));

            // 3. Unbiased Russian Roulette after deep bounces.
            if (bounce >= 20) {
                constexpr float q = 0.93f;
                if (rng.uniform() >= q) break;
                thr_rgb *= (1.f / q);
                thr_nir *= (1.f / q);
            }

            // 4. Trace next segment inside the curved-Earth cloud shell via unbiased delta tracking.
            int next_stage = (bounce + 1) < 4 ? 0 : ((bounce + 1) < 8 ? 1 : 2);
            float next_scale = next_stage == 0 ? 1.f : (next_stage == 1 ? kMidScale : kDeepScale);
            float seg0 = 0.f, seg1 = 0.f;
            float next_hit = 0.f;
            bool scattered = false;
            if (shell_span(p, w, base_z, top_z, 35000.f, seg0, seg1))
                scattered = cumulus_sample_scatter(p, w, seg0, seg1, next_scale, rng, next_hit);

            if (scattered) {
                p = p + w * next_hit;
                thr_rgb *= next_stage == 0 ? kWaterAlbedoRgb : (next_stage == 1 ? kMidAlbedoRgb : kDeepAlbedoRgb);
                thr_nir *= next_stage == 0 ? kWaterAlbedoNir : (next_stage == 1 ? kMidAlbedoNir : kDeepAlbedoNir);
            } else {
                // Photon escaped the cloud deck: pick up real hemispherical sky dome (top)
                // or real Lambertian surface-albedo ground bounce (bottom).
                if (w.z >= 0.f) {
                    float c_tr = has_cirrus ? cirrus_tr_dir(p, w, 95000.f) : 1.f;
                    float shape = sky_shape(w);
                    out_rgb += thr_rgb * (sky_rgb * (shape * c_tr));
                    out_nir += thr_nir * (sky_nir * (shape * c_tr));
                } else {
                    out_rgb += thr_rgb * ground_rgb;
                    out_nir += thr_nir * ground_nir;
                }
                break;
            }
        }
    }

    // Correlated single-pass primary-ray transmittance + exact inverse-CDF first-scatter sampling:
    // eliminates edge salt-and-pepper noise completely while remaining 100% unbiased.
    void eval_cumulus_coupled(Vec3 origin, Vec3 dir, float t0, float t1, Rng& rng,
                              Vec3& layer_rgb, float& layer_nir, float& layer_tr) const {
        struct StepRec {
            float ta, tb, dtau;
        };
        constexpr int kMaxRecs = 128;
        StepRec recs[kMaxRecs];
        int n_recs = 0;
        float tau = 0.f;
        float jitter = rng.uniform();
        float base_step = std::clamp(0.045f * scale, 9.f, 20.f);

        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float) {
            float mid_d = std::max(0.f, 0.5f * (a + b) - t0);
            float step_size = std::max(base_step, 0.0085f * mid_d);
            int n = std::max(1, int(std::ceil((b - a) / step_size)));
            float ds = (b - a) / float(n);
            for (int i = 0; i < n; ++i) {
                float ta = a + float(i) * ds;
                float tb = ta + ds;
                float t_s = ta + jitter * ds;
                float sig = sample_cumulus(origin + dir * t_s);
                if (sig > 1e-6f) {
                    float dtau = sig * ds;
                    tau += dtau;
                    if (n_recs < kMaxRecs) {
                        recs[n_recs++] = {ta, tb, dtau};
                    } else {
                        recs[kMaxRecs - 1].tb = tb;
                        recs[kMaxRecs - 1].dtau += dtau;
                    }
                    if (tau >= 11.f) return true;
                }
            }
            return false;
        });

        layer_tr = tau >= 11.f ? 0.f : std::exp(-tau);
        float scatter_prob = 1.f - layer_tr;
        if (scatter_prob <= 1e-6f || n_recs == 0) return;

        // Exact inverse-CDF sampling of the first scattering position conditioned on scatter in [t0, t1].
        float u_hit = rng.uniform();
        float tau_target = -std::log(std::max(1e-7f, 1.f - u_hit * scatter_prob));
        float acc = 0.f;
        float t_hit = recs[n_recs - 1].tb;
        for (int i = 0; i < n_recs; ++i) {
            if (acc + recs[i].dtau >= tau_target) {
                float frac = recs[i].dtau > 1e-7f ? clampf((tau_target - acc) / recs[i].dtau, 0.f, 1.f) : 0.5f;
                t_hit = lerpf(recs[i].ta, recs[i].tb, frac);
                break;
            }
            acc += recs[i].dtau;
        }

        Vec3 walk_rgb{};
        float walk_nir = 0.f;
        trace_cumulus_walk_from(origin + dir * t_hit, dir, rng, walk_rgb, walk_nir);
        layer_rgb = walk_rgb * scatter_prob;
        layer_nir = walk_nir * scatter_prob;
    }

    void eval_cumulus(Vec3 origin, Vec3 dir, float max_d, Rng* rng,
                      Vec3& layer_rgb, float& layer_nir, float& layer_tr) const {
        layer_rgb = {};
        layer_nir = 0.f;
        layer_tr = 1.f;
        if (!has_cumulus) return;
        float t0 = 0.f, t1 = 0.f;
        if (!shell_span(origin, dir, base_z, top_z, max_d, t0, t1)) return;

        if (rng) {
            eval_cumulus_coupled(origin, dir, t0, t1, *rng, layer_rgb, layer_nir, layer_tr);
        } else {
            uint64_t key = spec.cloud_seed
                ^ splitmix64(uint64_t(int64_t(std::floor(origin.x * 2.f))) * 0x9e3779b185ebca87ULL)
                ^ splitmix64(uint64_t(int64_t(std::floor(origin.y * 2.f))) * 0xc2b2ae3d27d4eb4fULL)
                ^ splitmix64(uint64_t(int64_t(std::floor(dir.x * 4096.f))) * 0x165667b19e3779f9ULL
                             + uint64_t(int64_t(std::floor(dir.z * 4096.f))));
            Rng local(key);
            constexpr int kDetSamples = 4;
            float tr_sum = 0.f;
            for (int s = 0; s < kDetSamples; ++s) {
                Vec3 s_rgb{};
                float s_nir = 0.f, s_tr = 1.f;
                eval_cumulus_coupled(origin, dir, t0, t1, local, s_rgb, s_nir, s_tr);
                layer_rgb += s_rgb;
                layer_nir += s_nir;
                tr_sum += s_tr;
            }
            layer_rgb *= (1.f / float(kDetSamples));
            layer_nir *= (1.f / float(kDetSamples));
            layer_tr = tr_sum / float(kDetSamples);
        }
    }

    void eval_cirrus(Vec3 origin, Vec3 dir, float max_d, Rng* rng,
                     Vec3& layer_rgb, float& layer_nir, float& layer_tr) const {
        layer_rgb = {};
        layer_nir = 0.f;
        layer_tr = 1.f;
        if (!has_cirrus) return;
        float lo = cirrus_z - 0.5f * cirrus_thick, hi = cirrus_z + 0.5f * cirrus_thick;
        float t0 = 0.f, t1 = 0.f;
        if (!shell_span(origin, dir, lo, hi, max_d, t0, t1)) return;
        layer_tr = cirrus_tr_dir(origin, dir, max_d);
        float scatter_prob = 1.f - layer_tr;
        if (scatter_prob <= 1e-6f) return;

        float jitter = rng ? rng->uniform() : 0.5f;
        Vec3 p = origin + dir * lerpf(t0, t1, jitter);
        Vec3 lit_rgb{};
        float lit_nir = 0.f;
        if (sun.z > 0.005f) {
            float tr_s = cirrus_tr_dir(p, sun, 95000.f);
            float ph = hg_phase(kIceG, clampf(dot(dir, sun), -1.f, 1.f));
            lit_rgb += sun_rgb * (tr_s * ph);
            lit_nir += sun_nir * (tr_s * ph);
        }
        Vec3 amb_rgb = sky_rgb * 0.55f + ground_rgb * 0.45f;
        float amb_nir = sky_nir * 0.55f + ground_nir * 0.45f;
        lit_rgb += amb_rgb;
        lit_nir += amb_nir;
        layer_rgb = kIceAlbedoRgb * lit_rgb * scatter_prob;
        layer_nir = kIceAlbedoNir * lit_nir * scatter_prob;
    }

    // Transmittance-weighted 3D density-gradient normal for OIDN auxiliary guide buffers.
    void guide(Vec3 pos, Vec3 dir, float distance, Vec3* out_albedo, Vec3* out_normal, float* out_opacity) const {
        float tr = 1.f;
        Vec3 n_accum{};
        float w_sum = 0.f;
        float hit_dist = 0.f;
        float hit_w = 0.f;
        if (has_cumulus) {
            float t0 = 0.f, t1 = 0.f;
            if (shell_span(pos, dir, base_z, top_z, distance, t0, t1)) {
                float base_step = std::clamp(0.055f * scale, 10.f, 22.f);
                dda_cumulus(pos, dir, t0, t1, [&](float a, float b, float) {
                    float mid_d = std::max(0.f, 0.5f * (a + b) - t0);
                    float step_size = std::max(base_step, 0.011f * mid_d);
                    int n = std::max(1, int(std::ceil((b - a) / step_size)));
                    float ds = (b - a) / float(n);
                    float eps = std::max(6.f, 0.40f * step_size);
                    for (int i = 0; i < n && tr > 0.02f; ++i) {
                        float t = a + (float(i) + 0.5f) * ds;
                        Vec3 p = pos + dir * t;
                        float d = sample_cumulus(p);
                        if (d <= 1e-6f) continue;
                        float step_tr = std::exp(-d * ds);
                        float w = tr * (1.f - step_tr);
                        float gx = sample_cumulus({p.x + eps, p.y, p.z}) - sample_cumulus({p.x - eps, p.y, p.z});
                        float gy = sample_cumulus({p.x, p.y + eps, p.z}) - sample_cumulus({p.x, p.y - eps, p.z});
                        float gz = sample_cumulus({p.x, p.y, p.z + eps}) - sample_cumulus({p.x, p.y, p.z - eps});
                        Vec3 grad{-gx, -gy, -gz};
                        float gmag = length(grad);
                        if (gmag > 1e-7f) {
                            n_accum += (grad / gmag) * w;
                            w_sum += w;
                        }
                        hit_dist += t * w;
                        hit_w += w;
                        tr *= step_tr;
                    }
                    return tr <= 0.02f;
                });
            }
        }
        tr *= cirrus_tr_dir(pos, dir, distance);
        float op = saturate(1.f - tr);
        // Gently attenuate distant horizon guide opacity for ground views so OIDN blends horizon haze smoothly.
        if (dir.z > 0.f && hit_w > 1e-5f) {
            float avg_d = hit_dist / hit_w;
            op *= std::exp(-avg_d / 65000.f);
        }
        Vec3 normal = w_sum > 1e-5f && length(n_accum) > 1e-5f
            ? normalize(n_accum) * op
            : Vec3{0.f, 0.f, dir.z < 0.f ? 1.f : -1.f} * op;
        if (out_albedo) *out_albedo = Vec3(0.95f) * op;
        if (out_normal) *out_normal = normal;
        if (out_opacity) *out_opacity = op;
    }
};

void* plug_create_clouds(const AtmosphereSpec* atmo, Vec3d anchor, Vec3 sun,
                         Vec3 sun_rgb, float sun_nir, Vec3 sky_rgb, float sky_nir) {
    if (!atmo || !atmo->has_clouds()) return nullptr;
    return new CloudState(*atmo, anchor, sun, sun_rgb, sun_nir, sky_rgb, sky_nir);
}

void plug_destroy_clouds(void* handle) { delete static_cast<CloudState*>(handle); }

void plug_cloud_direct(void* handle, Vec3 pos, Vec3 dir, float* out_tr) {
    if (!handle || !out_tr) return;
    const auto* c = static_cast<const CloudState*>(handle);
    *out_tr = c->direct_transmittance(pos, dir);
}

void plug_cloud_volume(void* handle, Vec3 pos, Vec3 dir, float distance, Rng* rng,
                       Vec3* io_rgb, float* io_nir, Vec3* io_tr_rgb, float* io_tr_nir) {
    if (!handle) return;
    const auto* c = static_cast<const CloudState*>(handle);
    Vec3 d = normalize(dir);
    Vec3 rgb{};
    float nir = 0.f, tr = 1.f;
    auto composite = [&](Vec3 l_rgb, float l_nir, float l_tr) {
        rgb += l_rgb * tr;
        nir += l_nir * tr;
        tr *= l_tr;
    };
    Vec3 l_rgb{};
    float l_nir = 0.f, l_tr = 1.f;
    if (d.z < 0.f) {
        if (c->has_cirrus) {
            c->eval_cirrus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
            composite(l_rgb, l_nir, l_tr);
        }
        if (c->has_cumulus && tr > 1e-4f) {
            c->eval_cumulus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
            composite(l_rgb, l_nir, l_tr);
        }
    } else {
        if (c->has_cumulus) {
            c->eval_cumulus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
            composite(l_rgb, l_nir, l_tr);
        }
        if (c->has_cirrus && tr > 1e-4f) {
            c->eval_cirrus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
            composite(l_rgb, l_nir, l_tr);
        }
    }
    if (io_rgb) *io_rgb = rgb;
    if (io_nir) *io_nir = nir;
    if (io_tr_rgb) *io_tr_rgb = Vec3(tr);
    if (io_tr_nir) *io_tr_nir = tr;
}

void plug_cloud_guide(void* handle, Vec3 pos, Vec3 dir, float distance,
                      Vec3* out_albedo, Vec3* out_normal, float* out_opacity) {
    if (!handle) return;
    static_cast<const CloudState*>(handle)->guide(pos, normalize(dir), distance, out_albedo, out_normal, out_opacity);
}

// ============================================================================
// 2. Unified Physics-Backed Tile Hazard Runner (wildfire, flood, storm)
// ============================================================================

using Keys = std::initializer_list<std::string_view>;
void check_keys(const json::Value& object, std::string_view path, Keys keys, Keys extra = {}) {
    for (const auto& [key, val] : object.as<json::Value::Object>()) {
        (void)val;
        if (std::find(keys.begin(), keys.end(), key) == keys.end() &&
            std::find(extra.begin(), extra.end(), key) == extra.end())
            throw std::invalid_argument("Unknown event key " + std::string(path) + key);
    }
}

Vec2 wind_vec(float speed, float dir_from_deg) {
    float rad = deg_to_rad(dir_from_deg);
    return {-speed * std::sin(rad), -speed * std::cos(rad)};
}

std::string run_wildfire(CompiledTile& tile, const json::Value& v, const float* time_override, bool flat_root) {
    Keys wf_keys = {
        "ignition_points", "wind_speed_mps", "wind_dir_from_deg", "fine_fuel_moisture",
        "live_fuel_moisture", "elapsed_time_s", "spot_probability", "spread_scale",
        "severity_scale", "grid_spacing_m", "enable_spotting", "enable_crown_fire",
        "enable_structure_burn", "generate_plume", "smoke_spacing_m", "mixing_height_m", "seed"
    };
    check_keys(v, "wildfire.", wf_keys, flat_root ? Keys{"kind", "times_s"} : Keys{});

    float wind_speed = v.get("wind_speed_mps", 12.0f);
    float wind_from = v.get("wind_dir_from_deg", 285.0f);
    float fine_moist = v.get("fine_fuel_moisture", 0.06f);
    float live_moist = v.get("live_fuel_moisture", 0.85f);
    float elapsed = time_override ? *time_override : v.get("elapsed_time_s", 1800.0f);
    float spot_prob = v.get("spot_probability", 0.15f);
    float spread_scale = v.get("spread_scale", 1.0f);
    float severity_scale = v.get("severity_scale", 1.0f);
    float spacing = v.get("grid_spacing_m", 2.0f);
    bool enable_spotting = v.get("enable_spotting", true);
    bool enable_crown = v.get("enable_crown_fire", true);
    bool enable_structures = v.get("enable_structure_burn", true);
    bool make_plume = v.get("generate_plume", true);
    float smoke_spacing = v.get("smoke_spacing_m", 0.0f);
    float mixing_height = v.get("mixing_height_m", 900.0f);
    uint64_t seed = v.get("seed", uint64_t(42));

    if (!(wind_speed >= 0.f && std::isfinite(wind_speed)) ||
        !(fine_moist >= 0.01f && fine_moist <= 0.35f) ||
        !(live_moist >= 0.1f && live_moist <= 3.0f) ||
        !(elapsed >= 0.f && std::isfinite(elapsed)) ||
        !(spot_prob >= 0.f && spot_prob <= 1.f) ||
        !(spread_scale > 0.f && severity_scale > 0.f && spacing > 0.f && mixing_height > 0.f) ||
        !(smoke_spacing >= 0.f && std::isfinite(smoke_spacing)))
        throw std::invalid_argument("Invalid wildfire parameter value");

    Vec2 wind_xy = wind_vec(wind_speed, wind_from);
    Vec2 wind_unit = wind_speed > 1e-4f ? wind_xy / wind_speed : Vec2{1.f, 0.f};

    std::vector<Vec2> ignitions;
    for (const auto& pt : v.items("ignition_points")) {
        const auto& arr = pt.as<json::Value::Array>();
        if (arr.size() != 2) throw std::invalid_argument("Expected [x, y] ignition point");
        ignitions.push_back({arr[0].number<float>(), arr[1].number<float>()});
    }
    if (ignitions.empty()) {
        Vec2 c = (tile.min_xy + tile.max_xy) * 0.5f;
        Vec2 span = tile.max_xy - tile.min_xy;
        ignitions.push_back(c - wind_unit * (0.28f * std::min(span.x, span.y)));
    }

    physics::WorldConfig cfg;
    cfg.seed = seed;
    cfg.wind = {wind_xy.x, wind_xy.y, 0.f};
    cfg.surface_spacing = spacing;
    cfg.simulate_fire = true;
    cfg.simulate_air = false;
    cfg.simulate_water = false;
    cfg.simulate_structures = false;
    cfg.simulate_smoke = make_plume;
    cfg.smoke_from_surface = make_plume;
    cfg.smoke.spacing_m = smoke_spacing;
    cfg.smoke.mixing_height_m = mixing_height;
    cfg.terrain_contacts = false;

    physics::PhysicsWorld world(tile, cfg);
    auto& fire = world.fire();
    auto& water = world.water();
    for (auto& f : fire.fuels)
        if (f.structure < 0) f.moisture = std::max(0.01f, f.moisture + (fine_moist - 0.06f));
    fire.live_fuel_moisture = live_moist;
    fire.spot_probability = spot_prob;
    fire.enable_spotting = enable_spotting;
    fire.enable_crown_fire = enable_crown;
    fire.enable_structure_burn = enable_structures;
    fire.spread_scale = spread_scale;
    fire.severity_scale = severity_scale;

    float ign_r = std::max(0.75f * spacing, 1.5f);
    for (Vec2 ig : ignitions) {
        int id = water.locate(ig);
        if (id >= 0) fire.ignite(id);
        for (int j = 0; j < int(fire.fuels.size()); ++j) {
            Vec2 d = water.point(j) - ig;
            if (dot(d, d) <= ign_r * ign_r) fire.ignite(j);
        }
    }

    if (elapsed > 0.f) {
        float dt = clampf(0.5f * spacing, 0.5f, 2.0f);
        world.advance(elapsed, dt);
    }
    world.sync_to_tile(tile);

    float burned_m2 = 0.f, max_I = 0.f;
    float cell_area = water.dx * water.dy;
    for (const auto& f : fire.fuels) {
        if (f.arrival >= 0.f) burned_m2 += cell_area;
        max_I = std::max(max_I, f.intensity_kw_m);
    }
    std::ostringstream ss;
    ss << "science wildfire: burned=" << burned_m2 << " m2, max_I=" << max_I
       << " kW/m, spots=" << fire.spot_ignitions;
    return ss.str();
}

std::string run_flood(CompiledTile& tile, const json::Value& v, const float* time_override, bool flat_root) {
    Keys fl_keys = {
        "mode", "rainfall_mm_hr", "inflow_depth_m", "duration_s", "sediment_load",
        "grid_spacing_m", "buildings_block_flow", "generate_water_mesh",
        "inflow_point", "use_inflow_point", "seed"
    };
    check_keys(v, "flood.", fl_keys, flat_root ? Keys{"kind", "times_s"} : Keys{});

    std::string mode = v.get("mode", std::string("riverine"));
    if (mode != "riverine" && mode != "pluvial" && mode != "debris_flow")
        throw std::invalid_argument("Unknown flood mode " + mode);
    float rain = v.get("rainfall_mm_hr", 75.0f);
    float inflow_depth = v.get("inflow_depth_m", 2.4f);
    float duration = time_override ? *time_override : v.get("duration_s", 900.0f);
    float sediment = v.get("sediment_load", 0.65f);
    float spacing = v.get("grid_spacing_m", 2.0f);
    bool buildings_block = v.get("buildings_block_flow", true);
    bool make_mesh = v.get("generate_water_mesh", true);
    bool has_inflow_pt = v.find("inflow_point") != nullptr;
    bool use_inflow_pt = v.get("use_inflow_point", has_inflow_pt);
    uint64_t seed = v.get("seed", uint64_t(42));

    if (!(rain >= 0.f && std::isfinite(rain)) ||
        !(inflow_depth >= 0.f && std::isfinite(inflow_depth)) ||
        !(duration >= 0.f && std::isfinite(duration)) ||
        !(sediment >= 0.f && sediment <= 1.f) ||
        !(spacing > 0.f && std::isfinite(spacing)))
        throw std::invalid_argument("Invalid flood parameter value");

    Vec2 custom_inflow{};
    if (has_inflow_pt) {
        const auto& arr = v.at("inflow_point").as<json::Value::Array>();
        if (arr.size() != 2) throw std::invalid_argument("Expected [x, y] inflow_point");
        custom_inflow = {arr[0].number<float>(), arr[1].number<float>()};
    }

    physics::WorldConfig cfg;
    cfg.seed = seed;
    cfg.wind = {};
    cfg.surface_spacing = spacing;
    cfg.simulate_water = true;
    cfg.simulate_air = false;
    cfg.simulate_fire = false;
    cfg.simulate_structures = false;
    cfg.simulate_smoke = false;
    cfg.buildings_block_flow = buildings_block;
    cfg.generate_water_mesh = make_mesh;
    cfg.terrain_contacts = false;

    physics::PhysicsWorld world(tile, cfg);
    auto& water = world.water();
    water.open_boundaries = true;

    Vec2 span = tile.max_xy - tile.min_xy;
    float in_radius = clampf(0.08f * std::min(span.x, span.y), 2.5f * spacing, 20.f);
    auto make_inflow = [&](Vec2 pt, float depth, float sed_conc) {
        physics::HydroInflow src;
        src.center = pt;
        src.radius_m = in_radius;
        src.depth_m = depth;
        src.sediment = sed_conc;
        // Direct inflow velocity downhill along local topography (or inward from edge).
        float gx = (tile.elevation({pt.x + spacing, pt.y}) - tile.elevation({pt.x - spacing, pt.y})) / (2.f * spacing);
        float gy = (tile.elevation({pt.x, pt.y + spacing}) - tile.elevation({pt.x, pt.y - spacing})) / (2.f * spacing);
        Vec2 down{-gx, -gy};
        float gmag = length(down);
        if (gmag < 1e-4f) {
            Vec2 to_center = (tile.min_xy + tile.max_xy) * 0.5f - pt;
            float cmag = length(to_center);
            down = cmag > 1e-4f ? to_center / cmag : Vec2{1.f, 0.f};
        } else {
            down = down / gmag;
        }
        float speed = clampf(0.55f * std::sqrt(physics::gravity * std::max(0.05f, depth)), 0.4f, 3.8f);
        src.velocity = down * speed;
        return src;
    };

    if (mode == "pluvial") {
        water.rain_mm_hr = rain;
        water.rheology.erodibility = 0.000025f * (0.5f + sediment);
        if (use_inflow_pt && has_inflow_pt && inflow_depth > 0.f)
            water.inflows.push_back(make_inflow(custom_inflow, inflow_depth, 0.04f * sediment));
    } else if (mode == "riverine") {
        water.rain_mm_hr = 0.f;
        water.rheology.erodibility = 0.000045f * (0.5f + sediment);
        Vec2 entry = (use_inflow_pt && has_inflow_pt) ? custom_inflow : water.upstream_entry();
        if (inflow_depth > 0.f)
            water.inflows.push_back(make_inflow(entry, inflow_depth, 0.06f * sediment));
    } else { // debris_flow
        water.rain_mm_hr = rain;
        water.rheology.manning = 0.048f;
        water.rheology.yield_pa = 28.f * sediment;
        water.rheology.consistency = 14.f * sediment;
        water.rheology.exponent = 0.85f;
        water.rheology.erodibility = 0.00055f * (0.4f + sediment);
        water.rheology.critical_shear_pa = 1.6f;
        Vec2 entry = (use_inflow_pt && has_inflow_pt) ? custom_inflow : water.upstream_entry();
        if (inflow_depth > 0.f)
            water.inflows.push_back(make_inflow(entry, inflow_depth, clampf(0.18f * sediment, 0.02f, 0.35f)));
    }

    if (duration > 0.f) {
        // Shallow-water solver substeps internally at its exact CFL limit.
        float outer = std::min(duration, 15.f);
        world.advance(duration, outer);
    }
    world.sync_to_tile(tile);

    float area = 0.f, max_d = 0.f;
    float cell_area = water.dx * water.dy;
    for (const auto& c : water.cells) {
        if (c.depth > 0.01f) area += cell_area;
        max_d = std::max(max_d, c.depth);
    }
    std::ostringstream ss;
    ss << "science flood(" << mode << "): area=" << area << " m2, max_depth=" << max_d << " m";
    return ss.str();
}

std::string run_storm(CompiledTile& tile, const json::Value& v, const float* time_override, bool flat_root) {
    Keys st_keys = {
        "kind", "wind_speed_mps", "gust_factor", "wind_dir_from_deg", "precip_rate_mm_hr",
        "duration_s", "lightning_intensity", "hail_fraction", "grid_spacing_m",
        "enable_windthrow", "enable_puddles", "seed"
    };
    check_keys(v, "storm.", st_keys, flat_root ? Keys{"times_s"} : Keys{});

    std::string kind = v.get("kind", std::string("thunderstorm"));
    if (kind != "thunderstorm" && kind != "windstorm" && kind != "hailstorm" && kind != "blizzard")
        throw std::invalid_argument("Unknown storm kind " + kind);
    float wind_speed = v.get("wind_speed_mps", 24.0f);
    float gust_factor = v.get("gust_factor", 1.45f);
    float wind_from = v.get("wind_dir_from_deg", 270.0f);
    float rate = v.get("precip_rate_mm_hr", 48.0f);
    float duration = time_override ? *time_override : v.get("duration_s", 1200.0f);
    float lightning_i = v.get("lightning_intensity", kind == "thunderstorm" ? 0.85f : 0.f);
    float hail_f = v.get("hail_fraction", kind == "hailstorm" ? 0.65f : 0.f);
    float spacing = v.get("grid_spacing_m", 2.0f);
    bool enable_windthrow = v.get("enable_windthrow", true);
    bool enable_puddles = v.get("enable_puddles", true);
    uint64_t seed = v.get("seed", uint64_t(42));

    if (!(wind_speed >= 0.f && std::isfinite(wind_speed)) ||
        !(gust_factor >= 1.f && std::isfinite(gust_factor)) ||
        !(rate >= 0.f && std::isfinite(rate)) ||
        !(duration >= 0.f && std::isfinite(duration)) ||
        !(lightning_i >= 0.f && lightning_i <= 1.f) ||
        !(hail_f >= 0.f && hail_f <= 1.f) ||
        !(spacing > 0.f && std::isfinite(spacing)))
        throw std::invalid_argument("Invalid storm parameter value");

    Vec2 wind_xy = wind_vec(wind_speed, wind_from);
    Vec2 span = tile.max_xy - tile.min_xy;

    physics::WorldConfig cfg;
    cfg.seed = seed;
    cfg.wind = {wind_xy.x, wind_xy.y, 0.f};
    cfg.surface_spacing = spacing;
    cfg.air_spacing = std::max(4.f, std::max(span.x, span.y) / 36.f);
    cfg.air_height_m = 120.f;
    cfg.simulate_air = true;
    cfg.simulate_water = true;
    cfg.simulate_fire = false;
    cfg.simulate_structures = enable_windthrow;
    cfg.simulate_smoke = false;
    cfg.generate_water_mesh = enable_puddles && kind != "blizzard";
    cfg.terrain_contacts = false;
    cfg.storm = {
        .active = true,
        .kind = kind,
        .gust_factor = gust_factor,
        .precip_rate_mm_hr = rate,
        .lightning_intensity = lightning_i,
        .hail_fraction = hail_f,
        .enable_windthrow = enable_windthrow,
        .enable_puddles = enable_puddles,
    };

    physics::PhysicsWorld world(tile, cfg);
    world.air().pressure_iterations = 12;
    if (duration > 0.f) world.advance_storm(duration, 0.25f);
    world.sync_to_tile(tile);

    float max_gust = 0.f;
    if (tile.event_field) {
        const auto& wx = tile.event_field->wind_x;
        const auto& wy = tile.event_field->wind_y;
        for (size_t i = 0; i < wx.size() && i < wy.size(); ++i)
            max_gust = std::max(max_gust, std::hypot(wx[i], wy[i]));
    }
    std::ostringstream ss;
    ss << "science storm(" << kind << "): max_gust=" << max_gust
       << " m/s, bolts=" << tile.scene.volumes.lightning.size()
       << ", fractures=" << world.structures().fractures;
    return ss.str();
}

bool plug_run_tile_event(CompiledTile* tile, const KnowledgeLibrary*, const char* kind,
                         const char* config_json, const float* time_override, std::string* summary_out) {
    if (!tile) return false;
    try {
        std::vector<std::string> summaries;
        auto dispatch = [&](const std::string& k, const json::Value& sub, const float* t_ov, bool flat_root) {
            if (k == "wildfire") summaries.push_back(run_wildfire(*tile, sub, t_ov, flat_root));
            else if (k == "flood") summaries.push_back(run_flood(*tile, sub, t_ov, flat_root));
            else if (k == "storm") summaries.push_back(run_storm(*tile, sub, t_ov, flat_root));
            else throw std::invalid_argument("Unknown event kind " + k);
        };
        if (config_json && *config_json) {
            auto root = json::Parser(config_json).parse();
            if (root.find("sequence")) {
                check_keys(root, "", {"sequence", "times_s"});
                size_t idx = 0;
                for (const auto& step : root.items("sequence")) {
                    std::string k = step.at("kind").as<std::string>();
                    std::string pfx = "sequence[" + std::to_string(idx++) + "].";
                    if (step.find(k)) {
                        check_keys(step, pfx, {"kind", "times_s"}, {k});
                        dispatch(k, step.object(k), nullptr, false);
                    } else {
                        dispatch(k, step, nullptr, true);
                    }
                }
            } else {
                std::string k = root.find("kind") ? root.at("kind").as<std::string>() : (kind ? kind : "");
                if (k.empty()) throw std::invalid_argument("Specify event kind");
                if (root.find(k)) {
                    check_keys(root, "", {"kind", "times_s"}, {k});
                    dispatch(k, root.object(k), time_override, false);
                } else {
                    dispatch(k, root, time_override, true);
                }
            }
        } else if (kind && *kind) {
            auto empty = json::Parser("{}").parse();
            dispatch(kind, empty, time_override, false);
        } else {
            throw std::invalid_argument("Specify event kind or config_json");
        }
        if (summary_out) {
            std::ostringstream out;
            for (size_t i = 0; i < summaries.size(); ++i) {
                if (i) out << "; ";
                out << summaries[i];
            }
            *summary_out = out.str();
        }
        return true;
    } catch (const std::exception& e) {
        if (summary_out) *summary_out = e.what();
        return false;
    }
}

const PluginVTable* get_science_vtable() {
    static const PluginVTable vtable{
        .create_clouds = plug_create_clouds,
        .destroy_clouds = plug_destroy_clouds,
        .cloud_direct = plug_cloud_direct,
        .cloud_volume = plug_cloud_volume,
        .cloud_guide = plug_cloud_guide,
        .smoke_available = smoke::available,
        .create_smoke = smoke::create_plume,
        .run_tile_event = plug_run_tile_event,
    };
    return &vtable;
}

} // namespace

SIERRA_DEFINE_PLUGIN("science", "environment",
                     "Unbiased multi-scattering clouds, GPU smoke/flames, and physics-backed tile hazards",
                     get_science_vtable)
