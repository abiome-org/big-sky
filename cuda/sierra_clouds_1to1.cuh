#pragma once

/* ============================================================================
 * BigSky 1:1 CUDA Port of src/render/atmosphere.cpp (Sky::Transport)
 * AND plugins/science/science_plugin.cpp (Perlin-Worley Multi-Scattering Clouds)
 *
 * - Host multi-threaded Sky::Transport spherical-chord LUT builder (all 9 presets)
 * - GPU-accelerated 64^3 Perlin-Worley shape LUT, 48^3 Worley floret LUT,
 *   32^3 divergence-free curl LUT, and 2x512^2 non-periodic weather clipmaps bound
 *   to hardware 3D/2D cudaTextureObject_t with 64^2 macro-grid DDA bounds
 * - Device-side sky_dome, sky_direct, sky_segment, sky_sensor_segment,
 *   cloud_direct, cloud_volume (zero-spill exact weighted-reservoir + Woodcock
 *   delta tracking + Mie dual-HG + van de Hulst deep-bounce similarity + cirrus),
 *   and cloud_guide
 * ============================================================================ */

#include "sierra_bsdf_1to1.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace sierra_cuda {

/* ============================================================================
 * Atmosphere Presets (Exact 1:1 Port of src/core/atmosphere.cpp)
 * ============================================================================ */

__host__ inline void init_sierra_atmo_spec_default(BigskySierraAtmoSpec& p) {
    memset(&p, 0, sizeof(p));
    p.legacy_turbidity = 0u;
    p.site_elevation_m = 0.0f;
    p.datum_z_m = 0.0;
    const float def_alb[12] = {
        0.06f, 0.06f, 0.08f, 0.11f, 0.14f, 0.13f,
        0.12f, 0.11f, 0.21f, 0.32f, 0.34f, 0.32f
    };
    for (int i = 0; i < 12; ++i) p.surface_albedo[i] = def_alb[i];
    p.ozone_du = 300.0f;
    p.pwv_g_cm2 = 1.4f;
    p.pbl_height_m = 1600.0f;
    p.pbl_aod_550 = 0.10f;
    p.angstrom_alpha = 1.35f;
    p.ssa_550 = 0.93f;
    p.ssa_spectral_slope = 0.0f;
    p.g_forward = 0.76f;
    p.g_back = -0.28f;
    p.forward_weight = 0.94f;
    p.tropo_aod_550 = 0.015f;
    p.tropo_scale_height_m = 3500.0f;
    p.strato_aod_550 = 0.005f;
    p.lofted_aod_550 = 0.0f;
    p.lofted_altitude_m = 2800.0f;
    p.lofted_thickness_m = 1200.0f;
    p.lofted_angstrom = 1.9f;
    p.lofted_ssa_550 = 0.84f;
    p.lofted_g_forward = 0.68f;
    p.fog_extinction_550 = 0.0f;
    p.fog_top_z_m = 12.0f;
    p.fog_falloff_m = 6.0f;
    p.fog_g_forward = 0.84f;
    p.fog_patchiness = 0.0f;
    p.cirrus_od = 0.0f;
    p.cirrus_altitude_m = 10500.0f;
    p.cirrus_coverage = 0.65f;
    p.cirrus_scale_m = 1400.0f;
    p.cumulus_coverage = 0.0f;
    p.cumulus_altitude_m = 1600.0f;
    p.cumulus_thickness_m = 900.0f;
    p.cumulus_scale_m = 220.0f;
    p.cumulus_od = 45.0f;
    p.cloud_seed = 42ULL;
    p.cloud_wind_x_m = 0.0f;
    p.cloud_wind_y_m = 0.0f;
    p.adjacency_strength = 0.0f;
    p.adjacency_radius_m = 30.0f;
}

__host__ inline BigskySierraAtmoSpec make_sierra_atmo_preset(int32_t preset) {
    BigskySierraAtmoSpec p;
    init_sierra_atmo_spec_default(p);
    if (preset == BIGSKY_SIERRA_ATMO_LEGACY) {
        p.legacy_turbidity = 1u;
        return p;
    }
    p.site_elevation_m = 900.0f;
    p.adjacency_strength = 0.28f;
    switch (preset) {
    case BIGSKY_SIERRA_ATMO_RURAL:
        break;
    case BIGSKY_SIERRA_ATMO_ALPINE:
        p.site_elevation_m = 1800.0f;
        p.pbl_aod_550 = 0.02f;
        p.pwv_g_cm2 = 0.6f;
        p.adjacency_strength = 0.12f;
        break;
    case BIGSKY_SIERRA_ATMO_INVERSION:
        p.site_elevation_m = 200.0f;
        p.pbl_height_m = 1350.0f;
        p.pbl_aod_550 = 0.36f;
        p.angstrom_alpha = 1.3f;
        p.ssa_550 = 0.91f;
        p.pwv_g_cm2 = 2.6f;
        p.adjacency_strength = 0.68f;
        p.adjacency_radius_m = 45.0f;
        break;
    case BIGSKY_SIERRA_ATMO_SMOKE:
        p.pbl_aod_550 = 0.33f;
        p.lofted_aod_550 = 0.80f;
        p.angstrom_alpha = p.lofted_angstrom;
        p.ssa_550 = p.lofted_ssa_550;
        p.ssa_spectral_slope = 1.15f;
        p.g_forward = p.lofted_g_forward;
        p.adjacency_strength = 0.48f;
        p.adjacency_radius_m = 65.0f;
        break;
    case BIGSKY_SIERRA_ATMO_CLOUDY:
        p.cumulus_coverage = 0.40f;
        p.cumulus_altitude_m = 1600.0f;
        p.cumulus_thickness_m = 900.0f;
        p.cumulus_scale_m = 220.0f;
        p.cumulus_od = 45.0f;
        p.cirrus_od = 0.14f;
        break;
    case BIGSKY_SIERRA_ATMO_GOLDEN:
        p.cumulus_coverage = 0.38f;
        p.cumulus_altitude_m = 1900.0f;
        p.cumulus_thickness_m = 1600.0f;
        p.cumulus_scale_m = 360.0f;
        p.cumulus_od = 90.0f;
        p.cirrus_od = 0.10f;
        p.pbl_aod_550 = 0.055f;
        break;
    case BIGSKY_SIERRA_ATMO_FOG:
        p.pbl_aod_550 = 0.045f;
        p.fog_extinction_550 = 0.014f;
        p.fog_patchiness = 0.78f;
        break;
    case BIGSKY_SIERRA_ATMO_MARINE:
        p.site_elevation_m = 20.0f;
        p.pbl_height_m = 850.0f;
        p.pbl_aod_550 = 0.23f;
        p.angstrom_alpha = 0.4f;
        p.ssa_550 = 0.98f;
        p.g_forward = 0.81f;
        p.pwv_g_cm2 = 3.4f;
        break;
    default:
        break;
    }
    return p;
}

__host__ __device__ __forceinline__ bool atmo_has_clouds(const BigskySierraAtmoSpec& p) {
    return (p.cumulus_coverage > 0.0f && p.cumulus_od > 0.0f) ||
           (p.cirrus_coverage > 0.0f && p.cirrus_od > 0.0f);
}

/* ============================================================================
 * Shared Atmosphere / Cloud Math Primitives
 * ============================================================================ */

__host__ __device__ __forceinline__ float atmo_hg(float g, float mu) {
    float d = (1.0f - g) * (1.0f - g) + 2.0f * g * (1.0f - mu);
    return (1.0f - g * g) / (4.0f * kPi * d * sqrtf(d));
}

__host__ __device__ __forceinline__ SVec3 atmo_phase(const BigskySierraAtmoSpec& p, float cosine) {
    float mu = clampf(cosine, -1.0f, 1.0f);
    auto double_hg = [&](float g) -> float {
        return lerpf(atmo_hg(p.g_back, mu), atmo_hg(g, mu), p.forward_weight);
    };
    return {
        3.0f * (1.0f + mu * mu) / (16.0f * kPi),
        p.legacy_turbidity ? atmo_hg(0.76f, mu) : double_hg(p.g_forward),
        double_hg(p.lofted_g_forward)
    };
}

__host__ __device__ __forceinline__ float atmo_path_length(float beta, float len, float& trans) {
    float tau = beta * len;
    if (tau < 0.001f) {
        float fraction = 1.0f - 0.5f * tau;
        trans = 1.0f - tau * fraction;
        return len * fraction;
    }
#ifdef __CUDA_ARCH__
    trans = __expf(-tau);
#else
    trans = expf(-tau);
#endif
    return (1.0f - trans) / beta;
}

__host__ __device__ __forceinline__ float cloud_remap_clamp(float v, float lo, float hi, float out_lo, float out_hi) {
    if (hi <= lo + 1e-6f) return v >= hi ? out_hi : out_lo;
    float t = clampf((v - lo) / (hi - lo), 0.0f, 1.0f);
    return lerpf(out_lo, out_hi, t);
}

__host__ __device__ __forceinline__ float cloud_hg_phase(float g, float mu) {
    float d = fmaxf(1e-4f, 1.0f + g * g - 2.0f * g * mu);
    return (1.0f - g * g) / (4.0f * kPi * d * sqrtf(d));
}

__host__ __device__ __forceinline__ float cloud_dual_hg(float g_fwd, float g_back, float w_fwd, float mu) {
    return lerpf(cloud_hg_phase(g_back, mu), cloud_hg_phase(g_fwd, mu), w_fwd);
}

__host__ __device__ __forceinline__ SVec3 cloud_sample_hg(SVec3 w, float g, SRng& rng) {
    float u1 = rng.uniform();
    float u2 = rng.uniform();
    float cos_t;
    if (fabsf(g) < 1e-3f) {
        cos_t = 1.0f - 2.0f * u1;
    } else {
        float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cos_t = clampf((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
    }
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float phi = kTwoPi * u2;
    SBasis b = SBasis::from_normal(w);
    return normalize(b.tangent * (sin_t * cosf(phi)) + b.bitangent * (sin_t * sinf(phi)) + w * cos_t);
}

__host__ __device__ __forceinline__ SVec3 cloud_sample_dual_hg(
    SVec3 w, float g_fwd, float g_back, float w_fwd, SRng& rng)
{
    float g = rng.uniform() < w_fwd ? g_fwd : g_back;
    return cloud_sample_hg(w, g, rng);
}

__host__ __device__ __forceinline__ int cloud_wrap_mod(int a, int m) {
    int r = a % m;
    return r < 0 ? r + m : r;
}

__host__ __device__ __forceinline__ uint32_t cloud_hash2i(int x, int y, uint64_t seed) {
    uint64_t k = seed ^ ((uint64_t)(uint32_t)x * 0x9e3779b185ebca87ULL)
                      ^ ((uint64_t)(uint32_t)y * 0xc2b2ae3d27d4eb4fULL);
    return (uint32_t)(splitmix64(k) >> 32);
}

__host__ __device__ __forceinline__ uint32_t cloud_hash3i(int x, int y, int z, uint64_t seed) {
    uint64_t k = seed ^ ((uint64_t)(uint32_t)x * 0x9e3779b185ebca87ULL)
                      ^ ((uint64_t)(uint32_t)y * 0xc2b2ae3d27d4eb4fULL)
                      ^ ((uint64_t)(uint32_t)z * 0x165667b19e3779f9ULL);
    return (uint32_t)(splitmix64(k) >> 32);
}

__host__ __device__ __forceinline__ float cloud_grad2(uint32_t h, float x, float y) {
    uint32_t q = h & 3u;
    float a = (q == 0u) ? 1.0000f : (q == 1u ? 0.9239f : (q == 2u ? 0.7071f : 0.3827f));
    float b = (q == 0u) ? 0.0000f : (q == 1u ? 0.3827f : (q == 2u ? 0.7071f : 0.9239f));
    if (h & 4u) { float t = a; a = -b; b = t; }
    float r = a * x + b * y;
    return (h & 8u) ? -r : r;
}

__host__ __device__ __forceinline__ float cloud_noise2(float x, float y, uint64_t seed) {
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x - (float)ix, fy = y - (float)iy;
    float u = fade5(fx), v = fade5(fy);
    float c00 = cloud_grad2(cloud_hash2i(ix,     iy,     seed), fx,        fy);
    float c10 = cloud_grad2(cloud_hash2i(ix + 1, iy,     seed), fx - 1.0f, fy);
    float c01 = cloud_grad2(cloud_hash2i(ix,     iy + 1, seed), fx,        fy - 1.0f);
    float c11 = cloud_grad2(cloud_hash2i(ix + 1, iy + 1, seed), fx - 1.0f, fy - 1.0f);
    return lerpf(lerpf(c00, c10, u), lerpf(c01, c11, u), v);
}

__host__ __device__ inline float cloud_fbm2(
    float x, float y, int octaves, uint64_t seed, float gain = 0.5f, float lac = 2.03f)
{
    float sum = 0.0f, amp = 0.5f, norm = 0.0f, freq = 1.0f;
    constexpr float c = 0.80f, s = 0.60f;
    float px = x, py = y;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * cloud_noise2(px * freq, py * freq, seed + (uint64_t)o * 0x9e3779b1ULL);
        norm += amp;
        amp *= gain;
        freq *= lac;
        float nx = c * px - s * py;
        float ny = s * px + c * py;
        px = nx;
        py = ny;
    }
    return norm > 0.0f ? sum / norm : 0.0f;
}

__host__ __device__ __forceinline__ float cloud_grad3(uint32_t h, float x, float y, float z) {
    uint32_t idx = h % 12u;
    float u = (idx < 8u) ? x : y;
    float v = (idx < 4u) ? y : z;
    return ((idx & 1u) ? -u : u) + ((idx & 2u) ? -v : v);
}

__host__ __device__ inline float cloud_tileable_perlin3(float u, float v, float w, int period, uint64_t seed) {
    float x = u * (float)period, y = v * (float)period, z = w * (float)period;
    int ix = (int)floorf(x), iy = (int)floorf(y), iz = (int)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    float tu = fade5(fx), tv = fade5(fy), tw = fade5(fz);
    int x0 = cloud_wrap_mod(ix, period), x1 = (x0 + 1) % period;
    int y0 = cloud_wrap_mod(iy, period), y1 = (y0 + 1) % period;
    int z0 = cloud_wrap_mod(iz, period), z1 = (z0 + 1) % period;
    float c000 = cloud_grad3(cloud_hash3i(x0, y0, z0, seed), fx,        fy,        fz);
    float c100 = cloud_grad3(cloud_hash3i(x1, y0, z0, seed), fx - 1.0f, fy,        fz);
    float c010 = cloud_grad3(cloud_hash3i(x0, y1, z0, seed), fx,        fy - 1.0f, fz);
    float c110 = cloud_grad3(cloud_hash3i(x1, y1, z0, seed), fx - 1.0f, fy - 1.0f, fz);
    float c001 = cloud_grad3(cloud_hash3i(x0, y0, z1, seed), fx,        fy,        fz - 1.0f);
    float c101 = cloud_grad3(cloud_hash3i(x1, y0, z1, seed), fx - 1.0f, fy,        fz - 1.0f);
    float c011 = cloud_grad3(cloud_hash3i(x0, y1, z1, seed), fx,        fy - 1.0f, fz - 1.0f);
    float c111 = cloud_grad3(cloud_hash3i(x1, y1, z1, seed), fx - 1.0f, fy - 1.0f, fz - 1.0f);
    float x00 = lerpf(c000, c100, tu), x10 = lerpf(c010, c110, tu);
    float x01 = lerpf(c001, c101, tu), x11 = lerpf(c011, c111, tu);
    return lerpf(lerpf(x00, x10, tv), lerpf(x01, x11, tv), tw);
}

__host__ __device__ inline float cloud_tileable_perlin3_fbm(
    float u, float v, float w, int base_period, int octaves, uint64_t seed)
{
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    int period = base_period;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * cloud_tileable_perlin3(u, v, w, period, seed + (uint64_t)o * 131ULL);
        norm += amp;
        amp *= 0.5f;
        period *= 2;
    }
    return norm > 0.0f ? sum / norm : 0.0f;
}

__host__ __device__ inline float cloud_tileable_worley_dome(float u, float v, float w, int cells, uint64_t seed) {
    float x = u * (float)cells, y = v * (float)cells, z = w * (float)cells;
    int ix = (int)floorf(x), iy = (int)floorf(y), iz = (int)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    float d2_min = 4.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        int cz = cloud_wrap_mod(iz + dz, cells);
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = cloud_wrap_mod(iy + dy, cells);
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = cloud_wrap_mod(ix + dx, cells);
                uint64_t h = splitmix64(seed ^ ((uint64_t)(uint32_t)cx * 0x9e3779b185ebca87ULL)
                                             ^ ((uint64_t)(uint32_t)cy * 0xc2b2ae3d27d4eb4fULL)
                                             ^ ((uint64_t)(uint32_t)cz * 0x165667b19e3779f9ULL));
                float jx = 0.08f + 0.84f * ((float)(h & 0xFFFFu) / 65535.0f);
                float jy = 0.08f + 0.84f * ((float)((h >> 16) & 0xFFFFu) / 65535.0f);
                float jz = 0.08f + 0.84f * ((float)((h >> 32) & 0xFFFFu) / 65535.0f);
                float rx = (float)dx + jx - fx;
                float ry = (float)dy + jy - fy;
                float rz = (float)dz + jz - fz;
                float d2 = rx * rx + ry * ry + rz * rz;
                if (d2 < d2_min) d2_min = d2;
            }
        }
    }
    return clampf(1.0f - 1.05f * d2_min, 0.0f, 1.0f);
}

/* ============================================================================
 * GPU-Resident Sky & Cloud View Structures
 * ============================================================================ */

struct SSkyNodeGpu {
    float  z;
    float  horizon;
    float  ext[12];
    float  ray[12];
    float  aer[12];
    float  lft[12];
    float  sunlight[12];
    float  diffuse[12];
    SLight direct;
};

struct SViewColumnGpu {
    SLight rayleigh;
    SLight aerosol;
    SLight lofted;
    SLight multiple;
    SLight transmission;

    __host__ __device__ __forceinline__ SLight radiance(SVec3 ph) const {
        return rayleigh * ph.x + aerosol * ph.y + lofted * ph.z + multiple;
    }
};

struct SViewTableGpu {
    const SViewColumnGpu* data;
    int angles;
    int azimuths;
    int rows;

    __host__ __device__ __forceinline__ int offset(int height_idx, int angle_idx, int az_idx) const {
        return ((height_idx * (angles + 1) + angle_idx) * azimuths + az_idx);
    }
};

struct SCloudGpuView {
    static constexpr int WN = 512;
    static constexpr int WM = 128;
    static constexpr int WB = 4;
    static constexpr int SN = 64;
    static constexpr int DN = 48;
    static constexpr int CN = 32;
    static constexpr int CIRN = 2048;
    static constexpr float kCirrusHalfExtent = 131072.0f;

    static constexpr float kWaterGFwd   = 0.82f;
    static constexpr float kWaterGBack  = -0.32f;
    static constexpr float kWaterWFwd   = 0.86f;
    static constexpr float kWaterGEff   = kWaterWFwd * kWaterGFwd + (1.0f - kWaterWFwd) * kWaterGBack;
    static constexpr float kMidG        = 0.54f;
    static constexpr float kMidScale    = (1.0f - kWaterGEff) / (1.0f - kMidG);
    static constexpr float kDeepG       = 0.28f;
    static constexpr float kDeepScale   = (1.0f - kWaterGEff) / (1.0f - kDeepG);
    static constexpr float kWaterAlbRgb = 0.99999f;
    static constexpr float kWaterAlbNir = 0.9997f;
    static constexpr float kMidAlbRgb   = 1.0f - (1.0f - kWaterAlbRgb) / kMidScale;
    static constexpr float kMidAlbNir   = 1.0f - (1.0f - kWaterAlbNir) / kMidScale;
    static constexpr float kDeepAlbRgb  = 1.0f - (1.0f - kWaterAlbRgb) / kDeepScale;
    static constexpr float kDeepAlbNir  = 1.0f - (1.0f - kWaterAlbNir) / kDeepScale;
    static constexpr float kIceG        = 0.76f;
    static constexpr float kIceAlbRgb   = 0.9999f;
    static constexpr float kIceAlbNir   = 0.9995f;
    static constexpr double kMaxRaySpan = 95000.0;
    static constexpr float  kMaxRaySpanF = 95000.0f;

    SVec3  sun;
    SVec3  sun_rgb, sky_rgb, ground_rgb;
    float  sun_nir, sky_nir, ground_nir;
    double earth_r;
    double inv_2r;
    float  inv_2r_f;

    SVec2  offset;
    SVec2  wind_axis, wind_perp;
    SVec2  cirrus_axis, cirrus_perp;

    int    has_cumulus;
    int    has_cirrus;
    float  base_z, top_z, thick, inv_thick, scale, max_sigma;
    float  inv_shape_period, inv_detail_period, inv_fine_period, inv_curl_period;
    float  detail_period, shear_strength;

    float  weather_th, weather_span, overcast_floor;
    uint64_t seed_syn, seed_w0, seed_w1, seed_w2, seed_warp, seed_tower;

    float  cirrus_z, cirrus_thick, cirrus_scale, cirrus_th, cirrus_od;
    uint64_t seed_c0, seed_c1, seed_c2;
    uint64_t cloud_seed;

    float inner_half_extent, inner_cell_size, inner_macro_size, inv_2inner_ext;
    float outer_half_extent, outer_cell_size, outer_macro_size, inv_2outer_ext;

    cudaTextureObject_t shape_tex;   /* 64^3 float, wrap, trilinear */
    cudaTextureObject_t detail_tex;  /* 48^3 float, wrap, trilinear */
    cudaTextureObject_t curl_tex;    /* 32^3 float4, wrap, trilinear */
    cudaTextureObject_t inner_tex;   /* 512^2 float2, clamp, bilinear */
    cudaTextureObject_t outer_tex;   /* 512^2 float2, clamp, bilinear */
    cudaTextureObject_t cirrus_tex;  /* 2048^2 float, clamp, bilinear (+/- 131 km) */
    const float2* inner_macro;       /* 128^2 float2 */
    const float2* outer_macro;       /* 128^2 float2 */

    __host__ __device__ __forceinline__ double shell_altitude_exact(SVec3d p) const {
        double r2_xy = p.x * p.x + p.y * p.y;
        double rz = p.z + earth_r;
        double r = sqrt(r2_xy + rz * rz);
        return (r2_xy + p.z * p.z + 2.0 * earth_r * p.z) / (earth_r + r);
    }

    __host__ __device__ __forceinline__ float shell_altitude_fast(SVec3 p) const {
        return p.z + (p.x * p.x + p.y * p.y) * inv_2r_f;
    }

    __host__ __device__ __forceinline__ bool sphere_roots(
        SVec3d o, SVec3d d, double z_shell, double& r0, double& r1) const
    {
        double b = d.x * o.x + d.y * o.y + d.z * (o.z + earth_r);
        double c = o.x * o.x + o.y * o.y + (o.z - z_shell) * (2.0 * earth_r + o.z + z_shell);
        double disc = b * b - c;
        if (disc <= 0.0) return false;
        double sd = sqrt(disc);
        double q = -b - (b >= 0.0 ? sd : -sd);
        double a0 = fabs(q) > 1e-12 ? (c / q) : (-b - sd);
        double a1 = q;
        if (a0 > a1) { double tmp = a0; a0 = a1; a1 = tmp; }
        r0 = a0;
        r1 = a1;
        return true;
    }

    /* Exact cancellation-free FP32 spherical shell roots:
     * sphere equation divided by 2R: A*t^2 + 2*half_B*t + C = 0 (pure FP32 on GPU) */
    __device__ __forceinline__ bool sphere_roots_f32(
        SVec3 o, SVec3 d, float o_xy2, float A, float inv_A, float half_B,
        float z_shell, float& r0, float& r1) const
    {
        float dz = o.z - z_shell;
        float C = dz + (o_xy2 + dz * (o.z + z_shell)) * inv_2r_f;
        float disc = half_B * half_B - A * C;
        if (disc <= 0.0f) return false;
        float sd = sqrtf(disc);
        float q = -half_B - (half_B >= 0.0f ? sd : -sd);
        float a0 = fabsf(q) > 1e-12f ? (C / q) : ((-half_B - sd) * inv_A);
        float a1 = q * inv_A;
        if (a0 > a1) { float tmp = a0; a0 = a1; a1 = tmp; }
        r0 = a0;
        r1 = a1;
        return true;
    }

    __host__ __device__ inline bool shell_span(
        SVec3 origin, SVec3 dir, float lo, float hi, float max_d, float& t0, float& t1) const
    {
#ifdef __CUDA_ARCH__
        /* Fast exact cancellation-free FP32 path for all troposphere & low-altitude rays */
        if (fabsf(origin.z) < 50000.0f && fabsf(origin.x) < 150000.0f && fabsf(origin.y) < 150000.0f) {
            float o_xy2 = origin.x * origin.x + origin.y * origin.y;
            float rhs = origin.z + (o_xy2 + origin.z * origin.z) * inv_2r_f;
            float z_o = rhs / (1.0f + rhs * inv_2r_f);
            float d2 = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
            float A = d2 * inv_2r_f;
            float inv_A = 1.0f / A;
            float half_B = 0.5f * dir.z + (origin.x * dir.x + origin.y * dir.y + origin.z * dir.z) * inv_2r_f;

            float lo0 = 0.0f, lo1 = 0.0f, hi0 = 0.0f, hi1 = 0.0f;
            if (!sphere_roots_f32(origin, dir, o_xy2, A, inv_A, half_B, hi, hi0, hi1) || hi1 <= 0.0f)
                return false;

            float a = 0.0f, b = 0.0f;
            if (z_o < lo) {
                float g0 = 0.0f, g1 = 0.0f;
                if (z_o >= -10.0f && sphere_roots_f32(origin, dir, o_xy2, A, inv_A, half_B, -50.0f, g0, g1) && g0 > 0.0f)
                    return false;
                if (!sphere_roots_f32(origin, dir, o_xy2, A, inv_A, half_B, lo, lo0, lo1) || lo1 <= 0.0f)
                    return false;
                a = lo1;
                b = hi1;
            } else if (z_o > hi) {
                a = hi0 > 0.0f ? hi0 : 0.0f;
                if (sphere_roots_f32(origin, dir, o_xy2, A, inv_A, half_B, lo, lo0, lo1) && lo0 > a) b = lo0;
                else b = hi1;
            } else {
                a = 0.0f;
                b = hi1;
                if (sphere_roots_f32(origin, dir, o_xy2, A, inv_A, half_B, lo, lo0, lo1) && lo0 > 0.0f && lo0 < b) b = lo0;
            }

            float max_lim = isfinite(max_d) ? max_d : 1e12f;
            float end = fminf(fminf(max_lim, b), a + kMaxRaySpanF);
            if (end <= a + 1e-4f) return false;
            t0 = a;
            t1 = end;
            return true;
        }
#endif
        SVec3d o{(double)origin.x, (double)origin.y, (double)origin.z};
        SVec3d d{(double)dir.x, (double)dir.y, (double)dir.z};
        double z_o = shell_altitude_exact(o);
        double lo0 = 0.0, lo1 = 0.0, hi0 = 0.0, hi1 = 0.0;
        if (!sphere_roots(o, d, (double)hi, hi0, hi1) || hi1 <= 0.0) return false;

        double a = 0.0, b = 0.0;
        if (z_o < (double)lo) {
            double g0 = 0.0, g1 = 0.0;
            if (z_o >= -10.0 && sphere_roots(o, d, -50.0, g0, g1) && g0 > 0.0) return false;
            if (!sphere_roots(o, d, (double)lo, lo0, lo1) || lo1 <= 0.0) return false;
            a = lo1;
            b = hi1;
        } else if (z_o > (double)hi) {
            a = hi0 > 0.0 ? hi0 : 0.0;
            if (sphere_roots(o, d, (double)lo, lo0, lo1) && lo0 > a) b = lo0;
            else b = hi1;
        } else {
            a = 0.0;
            b = hi1;
            if (sphere_roots(o, d, (double)lo, lo0, lo1) && lo0 > 0.0 && lo0 < b) b = lo0;
        }

        double max_lim = isfinite(max_d) ? (double)max_d : 1e12;
        double end = max_lim;
        if (b < end) end = b;
        if (a + kMaxRaySpan < end) end = a + kMaxRaySpan;
        if (end <= a + 1e-4) return false;
        t0 = (float)a;
        t1 = (float)end;
        return true;
    }

    __host__ __device__ inline void eval_raw_weather(float wx, float wy, float& out_raw, float& out_tower) const {
        float px = wx + offset.x;
        float py = wy + offset.y;
        float u = px * wind_axis.x + py * wind_axis.y;
        float v = px * wind_perp.x + py * wind_perp.y;

        float inv_warp = 1.0f / (20.0f * scale);
        float dw_u = cloud_fbm2(u * inv_warp, v * inv_warp, 2, seed_warp);
        float dw_v = cloud_fbm2(u * inv_warp + 13.7f, v * inv_warp - 8.3f, 2, seed_warp + 97ULL);
        float wu = u + dw_u * (7.5f * scale);
        float wv = v + dw_v * (7.5f * scale);

        float inv_syn = 1.0f / (44.0f * scale);
        float synoptic = 0.5f + 0.5f * cloud_fbm2(wu * inv_syn * 0.75f, wv * inv_syn, 2, seed_syn);

        float inv_bank = 1.0f / (12.5f * scale);
        float bank = 0.5f + 0.5f * cloud_fbm2(wu * inv_bank * 0.68f, wv * inv_bank * 1.10f, 3, seed_w0);

        float inv_body = 1.0f / (4.4f * scale);
        float body = 0.5f + 0.5f * cloud_fbm2(wu * inv_body, wv * inv_body, 3, seed_w1);

        float inv_edge = 1.0f / (1.8f * scale);
        float edge = 0.5f + 0.5f * cloud_fbm2(wu * inv_edge + 5.1f, wv * inv_edge - 3.9f, 2, seed_w2);

        out_raw = 0.22f * synoptic + 0.42f * bank + 0.26f * body + 0.10f * edge;

        float inv_tw = 1.0f / (5.8f * scale);
        float tw_local = 0.5f + 0.55f * cloud_fbm2(wu * inv_tw - 4.2f, wv * inv_tw + 9.4f, 2, seed_tower);
        out_tower = clampf(0.70f * tw_local + 0.30f * synoptic, 0.0f, 1.0f);
    }

    __host__ __device__ __forceinline__ float2 raw_to_weather(float raw, float tower) const {
        float w = clampf((raw - weather_th) / weather_span, 0.0f, 1.0f);
        if (w > 0.0f) w = powf(w, 0.72f);
        if (overcast_floor > 0.0f)
            w = fmaxf(w, clampf(overcast_floor + 0.38f * raw, 0.0f, 1.0f));
        if (w <= 1e-4f) return make_float2(0.0f, 0.0f);
        float h = clampf(lerpf(0.28f, 0.94f, w) * lerpf(0.70f, 1.18f, tower), 0.24f, 1.0f);
        return make_float2(w, h);
    }

    __device__ __noinline__ float2 sample_weather_fallback_dev(float x, float y) const {
        float raw, tw;
        eval_raw_weather(x, y, raw, tw);
        return raw_to_weather(raw, tw);
    }

    __device__ __forceinline__ float2 sample_weather_dev(float x, float y) const {
        float r_inf = fmaxf(fabsf(x), fabsf(y));
        float blend_lo = inner_half_extent - 2000.0f;
        if (r_inf <= blend_lo) {
            float u = (x + inner_half_extent) * inv_2inner_ext;
            float v = (y + inner_half_extent) * inv_2inner_ext;
            return tex2D<float2>(inner_tex, u, v);
        }
        if (r_inf < inner_half_extent) {
            float f = smoothstep(blend_lo, inner_half_extent, r_inf);
            float ui = (x + inner_half_extent) * inv_2inner_ext;
            float vi = (y + inner_half_extent) * inv_2inner_ext;
            float uo = (x + outer_half_extent) * inv_2outer_ext;
            float vo = (y + outer_half_extent) * inv_2outer_ext;
            float2 a = tex2D<float2>(inner_tex, ui, vi);
            float2 b = tex2D<float2>(outer_tex, uo, vo);
            return make_float2(lerpf(a.x, b.x, f), lerpf(a.y, b.y, f));
        }
        if (r_inf < outer_half_extent) {
            float uo = (x + outer_half_extent) * inv_2outer_ext;
            float vo = (y + outer_half_extent) * inv_2outer_ext;
            return tex2D<float2>(outer_tex, uo, vo);
        }
        return sample_weather_fallback_dev(x, y);
    }

    __device__ __forceinline__ float weather_majorant(float max_w) const {
        if (max_w <= 1e-5f) return 0.0f;
        float d_bound = fminf(1.0f, fminf(1.0f, max_w * 2.2f) * 1.16f);
        return max_sigma * d_bound;
    }

    /* Exact zero-bias lazy-rejection cumulus scatter test for Woodcock delta tracking:
     * rejects before 3D texture fetches whenever analytic upper bound <= thresh! */
    __device__ inline bool sample_cumulus_gt(SVec3 p, float thresh) const {
        if (!has_cumulus) return false;
        float z_shell = shell_altitude_fast(p);
        float u_h = (z_shell - base_z) * inv_thick;
        if (u_h <= 0.0f || u_h >= 1.0f) return false;

        float2 wt = sample_weather_dev(p.x, p.y);
        if (wt.x <= 1e-4f || u_h >= wt.y) return false;

        float h = u_h / wt.y;
        float lwc = lerpf(0.36f, 1.15f, smoothstep(0.0f, 0.52f, h))
                  * lerpf(1.0f, 0.88f, smoothstep(0.86f, 1.0f, h));
        /* Since h_base <= h, height_sig <= smoothstep(0, 0.12, h) * (1 - smoothstep(0.46, 1, h)) */
        float hs_upper = smoothstep(0.0f, 0.12f, h) * (1.0f - smoothstep(0.46f, 1.0f, h));
        float cov_upper = clampf(wt.x * hs_upper, 0.0f, 1.0f);
        if (cov_upper <= 1e-4f) return false;
        float sig_ub0 = max_sigma * fminf(1.0f, fminf(1.0f, cov_upper * 2.2f) * lwc);
        if (sig_ub0 <= thresh) return false;

        float dz = z_shell - base_z;
        SVec3 ps{
            p.x + offset.x + wind_axis.x * (shear_strength * dz),
            p.y + offset.y + wind_axis.y * (shear_strength * dz),
            z_shell
        };

        float shape = tex3D<float>(shape_tex, ps.x * inv_shape_period, ps.y * inv_shape_period, ps.z * inv_shape_period);

        float h_base = clampf((h - 0.06f * (1.0f - shape)) / (1.0f - 0.06f * (1.0f - shape)), 0.0f, 1.0f);
        float height_sig = smoothstep(0.0f, 0.12f, h_base) * (1.0f - smoothstep(0.46f, 1.0f, h));
        float cov_h = clampf(wt.x * height_sig, 0.0f, 1.0f);
        if (cov_h <= 1e-4f) return false;

        float base_cloud = cloud_remap_clamp(shape, 1.0f - cov_h, 1.0f, 0.0f, 1.0f);
        if (base_cloud <= 1e-4f) return false;

        /* Since d <= base_cloud, test exact upper bound BEFORE curl/detail/fine 3D fetches! */
        float density_mod = fminf(1.0f, cov_h * 2.2f);
        float d_ub = base_cloud * lerpf(0.22f, 1.0f, base_cloud);
        float sig_ub1 = max_sigma * fminf(1.0f, d_ub * density_mod * lwc);
        if (sig_ub1 <= thresh) return false;

        float4 c4 = tex3D<float4>(curl_tex, ps.x * inv_curl_period, ps.y * inv_curl_period, ps.z * inv_curl_period);
        SVec3 curl{c4.x, c4.y, c4.z};
        float curl_amp = detail_period * lerpf(0.20f, 0.08f, h);
        SVec3 pd = ps + curl * curl_amp;
        float d_med = tex3D<float>(detail_tex, pd.x * inv_detail_period, pd.y * inv_detail_period, pd.z * inv_detail_period);
        float fine_w = 0.28f * smoothstep(0.14f, 0.52f, base_cloud);
        float detail = d_med;
        if (fine_w > 1e-4f) {
            SVec3 pf = ps + curl * (0.45f * curl_amp);
            float d_fine = tex3D<float>(detail_tex, pf.x * inv_fine_period, pf.y * inv_fine_period, pf.z * inv_fine_period);
            detail = lerpf(d_med, d_fine, fine_w);
        }

        float erode_noise = lerpf(0.35f * detail + 0.65f * (1.0f - detail), 1.0f - detail, smoothstep(0.08f, 0.32f, h));
        float erode_amt = lerpf(0.50f, 0.33f, base_cloud);
        float d = cloud_remap_clamp(base_cloud, erode_amt * erode_noise, 1.0f, 0.0f, 1.0f);
        if (d <= 1e-5f) return false;

        float d_soft = d * lerpf(0.22f, 1.0f, d);
        float density = clampf(d_soft * density_mod * lwc, 0.0f, 1.0f);
        return (max_sigma * density) > thresh;
    }

    __device__ inline float sample_cumulus(SVec3 p) const {
        if (!has_cumulus) return 0.0f;
        float z_shell = shell_altitude_fast(p);
        float u_h = (z_shell - base_z) * inv_thick;
        if (u_h <= 0.0f || u_h >= 1.0f) return 0.0f;

        float2 wt = sample_weather_dev(p.x, p.y);
        if (wt.x <= 1e-4f || u_h >= wt.y) return 0.0f;

        float h = u_h / wt.y;
        float dz = z_shell - base_z;
        SVec3 ps{
            p.x + offset.x + wind_axis.x * (shear_strength * dz),
            p.y + offset.y + wind_axis.y * (shear_strength * dz),
            z_shell
        };

        float shape = tex3D<float>(shape_tex, ps.x * inv_shape_period, ps.y * inv_shape_period, ps.z * inv_shape_period);

        float h_base = clampf((h - 0.06f * (1.0f - shape)) / (1.0f - 0.06f * (1.0f - shape)), 0.0f, 1.0f);
        float height_sig = smoothstep(0.0f, 0.12f, h_base) * (1.0f - smoothstep(0.46f, 1.0f, h));
        float cov_h = clampf(wt.x * height_sig, 0.0f, 1.0f);
        if (cov_h <= 1e-4f) return 0.0f;

        float base_cloud = cloud_remap_clamp(shape, 1.0f - cov_h, 1.0f, 0.0f, 1.0f);
        if (base_cloud <= 1e-4f) return 0.0f;

        float4 c4 = tex3D<float4>(curl_tex, ps.x * inv_curl_period, ps.y * inv_curl_period, ps.z * inv_curl_period);
        SVec3 curl{c4.x, c4.y, c4.z};
        float curl_amp = detail_period * lerpf(0.20f, 0.08f, h);
        SVec3 pd = ps + curl * curl_amp;
        float d_med = tex3D<float>(detail_tex, pd.x * inv_detail_period, pd.y * inv_detail_period, pd.z * inv_detail_period);
        float fine_w = 0.28f * smoothstep(0.14f, 0.52f, base_cloud);
        float detail = d_med;
        if (fine_w > 1e-4f) {
            SVec3 pf = ps + curl * (0.45f * curl_amp);
            float d_fine = tex3D<float>(detail_tex, pf.x * inv_fine_period, pf.y * inv_fine_period, pf.z * inv_fine_period);
            detail = lerpf(d_med, d_fine, fine_w);
        }

        float erode_noise = lerpf(0.35f * detail + 0.65f * (1.0f - detail), 1.0f - detail, smoothstep(0.08f, 0.32f, h));
        float erode_amt = lerpf(0.50f, 0.33f, base_cloud);
        float d = cloud_remap_clamp(base_cloud, erode_amt * erode_noise, 1.0f, 0.0f, 1.0f);
        if (d <= 1e-5f) return 0.0f;

        float d_soft = d * lerpf(0.22f, 1.0f, d);
        float density_mod = fminf(1.0f, cov_h * 2.2f);
        float lwc = lerpf(0.36f, 1.15f, smoothstep(0.0f, 0.52f, h))
                  * lerpf(1.0f, 0.88f, smoothstep(0.86f, 1.0f, h));
        float density = clampf(d_soft * density_mod * lwc, 0.0f, 1.0f);
        return max_sigma * density;
    }

    __host__ __device__ inline float eval_cirrus_column_procedural(SVec2 xy) const {
        if (!has_cirrus) return 0.0f;
        float px = xy.x + offset.x * 0.55f;
        float py = xy.y + offset.y * 0.55f;
        float u = px * cirrus_axis.x + py * cirrus_axis.y;
        float v = px * cirrus_perp.x + py * cirrus_perp.y;

        float inv_macro = 1.0f / (8.5f * cirrus_scale);
        float sweep = cloud_fbm2(u * inv_macro, v * inv_macro, 2, seed_c0);
        float sweep2 = cloud_fbm2(u * inv_macro + 11.3f, v * inv_macro - 7.1f, 2, seed_c0 + 53ULL);
        float cu = u + sweep * (3.8f * cirrus_scale);
        float cv = v + sweep2 * (4.2f * cirrus_scale);

        float patch_n = 0.5f + 0.5f * cloud_fbm2(cu * (1.0f / (7.0f * cirrus_scale)),
                                                 cv * (1.0f / (5.5f * cirrus_scale)), 3, seed_c1);
        float env = smoothstep(cirrus_th, cirrus_th + 0.34f, patch_n);
        if (env <= 1e-4f) return 0.0f;

        float inv_f = 1.0f / (1.8f * cirrus_scale);
        float warp = 0.55f * cloud_fbm2(cu * inv_f * 0.45f, cv * inv_f * 0.9f, 2, seed_c2 + 19ULL);
        float fib = 0.5f + 0.5f * cloud_fbm2(cu * inv_f * 0.48f + warp,
                                             cv * inv_f * 1.75f - 0.35f * warp, 4, seed_c2);
        float wisps = smoothstep(0.26f, 0.80f, fib);
        return cirrus_od * 1.15f * env * wisps * sqrtf(wisps);
    }

    __device__ __noinline__ float sample_cirrus_fallback_dev(SVec2 xy) const {
        return eval_cirrus_column_procedural(xy);
    }

    __device__ __forceinline__ float sample_cirrus_column(SVec2 xy) const {
        if (!has_cirrus) return 0.0f;
        if (cirrus_tex && fabsf(xy.x) < kCirrusHalfExtent && fabsf(xy.y) < kCirrusHalfExtent) {
            constexpr float kInvSpan = 1.0f / (2.0f * kCirrusHalfExtent);
            float u = (xy.x + kCirrusHalfExtent) * kInvSpan;
            float v = (xy.y + kCirrusHalfExtent) * kInvSpan;
            return tex2D<float>(cirrus_tex, u, v);
        }
        return sample_cirrus_fallback_dev(xy);
    }

    __device__ __forceinline__ float2 macro_at(const float2* macro, int mx, int my) const {
        int cx = mx < 0 ? 0 : (mx >= WM ? WM - 1 : mx);
        int cy = my < 0 ? 0 : (my >= WM ? WM - 1 : my);
        return macro[cy * WM + cx];
    }

    __device__ __forceinline__ static bool clip_box_2d(
        float ox, float oy, float dx, float dy, float ext,
        float t0, float t1, float& out_a, float& out_b)
    {
        float a = t0, b = t1;
        auto axis = [&](float o, float d) -> bool {
            if (fabsf(d) < 1e-9f) return o >= -ext && o <= ext;
            float inv = 1.0f / d;
            float s0 = (-ext - o) * inv;
            float s1 = (ext - o) * inv;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; }
            a = fmaxf(a, s0);
            b = fminf(b, s1);
            return b > a;
        };
        if (!axis(ox, dx) || !axis(oy, dy)) return false;
        out_a = a;
        out_b = b;
        return b > a;
    }

    template <class Fn>
    __device__ inline bool dda_weather_level(
        const float2* macro, float half_ext, float macro_sz,
        SVec3 origin, SVec3 dir, float t0, float t1,
        bool pad_with_outer, Fn&& fn) const
    {
        SVec3 start = origin + dir * t0;
        int mx = (int)floorf((start.x + half_ext) / macro_sz);
        int my = (int)floorf((start.y + half_ext) / macro_sz);
        if (mx < 0) mx = 0; else if (mx >= WM) mx = WM - 1;
        if (my < 0) my = 0; else if (my >= WM) my = WM - 1;

        int step_x = dir.x > 1e-8f ? 1 : (dir.x < -1e-8f ? -1 : 0);
        int step_y = dir.y > 1e-8f ? 1 : (dir.y < -1e-8f ? -1 : 0);

        float t_delta_x = step_x ? fabsf(macro_sz / dir.x) : 1e30f;
        float t_delta_y = step_y ? fabsf(macro_sz / dir.y) : 1e30f;

        float next_xw = -half_ext + (float)(mx + (step_x > 0 ? 1 : 0)) * macro_sz;
        float next_yw = -half_ext + (float)(my + (step_y > 0 ? 1 : 0)) * macro_sz;
        float t_max_x = step_x ? t0 + (next_xw - start.x) / dir.x : 1e30f;
        float t_max_y = step_y ? t0 + (next_yw - start.y) / dir.y : 1e30f;
        if (t_max_x < t0) t_max_x = t0;
        if (t_max_y < t0) t_max_y = t0;

        float t_cur = t0;
        for (int iter = 0; iter < 512 && t_cur < t1; ++iter) {
            float t_next = fminf(t1, fminf(t_max_x, t_max_y));
            if (t_next > t_cur) {
                float2 mc = macro_at(macro, mx, my);
                if (pad_with_outer) {
                    SVec3 mid = origin + dir * (0.5f * (t_cur + t_next));
                    if (fmaxf(fabsf(mid.x), fabsf(mid.y)) >= inner_half_extent - 2500.0f) {
                        int ox = (int)floorf((mid.x + outer_half_extent) / outer_macro_size);
                        int oy = (int)floorf((mid.y + outer_half_extent) / outer_macro_size);
                        float2 oc = macro_at(outer_macro, ox, oy);
                        mc.x = fmaxf(mc.x, oc.x);
                        mc.y = fmaxf(mc.y, oc.y);
                    }
                }
                if (mc.x > 1e-5f) {
                    float z_a = shell_altitude_fast(origin + dir * t_cur);
                    float z_b = shell_altitude_fast(origin + dir * t_next);
                    float z_min = fminf(z_a, z_b);
                    float z_max = fmaxf(z_a, z_b);
                    if (dir.z < 0.0f) z_min -= 20.0f;
                    float cell_top = base_z + mc.y * thick + 4.0f;
                    if (z_min <= cell_top && z_max >= base_z - 4.0f) {
                        float u_min = (z_min - base_z) * inv_thick;
                        float h_lo = mc.y > 1e-4f ? clampf(u_min / mc.y, 0.0f, 1.0f) : 0.0f;
                        float max_hs = h_lo > 0.46f ? (1.0f - smoothstep(0.46f, 1.0f, h_lo)) : 1.0f;
                        float maj = weather_majorant(mc.x * max_hs);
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

    /* Direct compile-time-specialized 3-region DDA dispatcher (max throughput in inner/outer loops!) */
    template <class Fn>
    __device__ inline void dda_cumulus(SVec3 origin, SVec3 dir, float t0, float t1, Fn&& fn) const {
        float ia = 0.0f, ib = 0.0f;
        bool hits_inner = clip_box_2d(origin.x, origin.y, dir.x, dir.y, inner_half_extent, t0, t1, ia, ib);
        auto run_outer = [&](float s0, float s1) -> bool {
            if (s1 <= s0) return false;
            float oa = 0.0f, ob = 0.0f;
            if (!clip_box_2d(origin.x, origin.y, dir.x, dir.y, outer_half_extent, s0, s1, oa, ob)) {
                return fn(s0, s1, max_sigma);
            }
            if (oa > s0 && fn(s0, oa, max_sigma)) return true;
            if (dda_weather_level(outer_macro, outer_half_extent, outer_macro_size, origin, dir, oa, ob, false, fn)) return true;
            if (ob < s1 && fn(ob, s1, max_sigma)) return true;
            return false;
        };

        if (!hits_inner) {
            run_outer(t0, t1);
            return;
        }
        if (ia > t0 && run_outer(t0, ia)) return;
        if (dda_weather_level(inner_macro, inner_half_extent, inner_macro_size, origin, dir, ia, ib, true, fn)) return;
        if (ib < t1) run_outer(ib, t1);
    }

    __device__ inline float cumulus_tr_det(SVec3 origin, SVec3 dir, float max_d) const {
        if (!has_cumulus) return 1.0f;
        float t0 = 0.0f, t1 = 0.0f;
        if (!shell_span(origin, dir, base_z, top_z, max_d, t0, t1)) return 1.0f;
        float tau = 0.0f;
        float base_step = clampf(0.05f * scale, 10.0f, 22.0f);
        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float) -> bool {
            float mid_d = fmaxf(0.0f, 0.5f * (a + b) - t0);
            float step_size = fmaxf(base_step, 0.010f * mid_d);
            int n = (int)ceilf((b - a) / step_size);
            if (n < 1) n = 1;
            float ds = (b - a) / (float)n;
            for (int i = 0; i < n; ++i) {
                tau += sample_cumulus(origin + dir * (a + ((float)i + 0.5f) * ds)) * ds;
                if (tau > 14.0f) return true;
            }
            return false;
        });
        return __expf(-tau);
    }

    __device__ inline float cirrus_tr_dir(SVec3 origin, SVec3 dir, float max_d) const {
        if (!has_cirrus) return 1.0f;
        float lo = cirrus_z - 0.5f * cirrus_thick;
        float hi = cirrus_z + 0.5f * cirrus_thick;
        float t0 = 0.0f, t1 = 0.0f;
        if (!shell_span(origin, dir, lo, hi, max_d, t0, t1)) return 1.0f;
        float mid_t = 0.5f * (t0 + t1);
        SVec3 pm = origin + dir * mid_t;
        float col_tau = sample_cirrus_column({pm.x, pm.y});
        if (col_tau <= 1e-6f) return 1.0f;
        float za = clampf((shell_altitude_fast(origin + dir * t0) - lo) / cirrus_thick, 0.0f, 1.0f);
        float zb = clampf((shell_altitude_fast(origin + dir * t1) - lo) / cirrus_thick, 0.0f, 1.0f);
        if (za > zb) { float tmp = za; za = zb; zb = tmp; }
        auto cdf = [](float u) -> float {
            return u <= 0.5f ? 2.0f * u * u : 1.0f - 2.0f * (1.0f - u) * (1.0f - u);
        };
        float path_dz = fabsf(shell_altitude_fast(origin + dir * t1) - shell_altitude_fast(origin + dir * t0));
        float cos_eff = path_dz / fmaxf(1e-3f, t1 - t0);
        float frac = cos_eff > 0.04f ? (cdf(zb) - cdf(za)) / cos_eff
                                     : fminf(12.0f, (t1 - t0) / cirrus_thick);
        return __expf(-col_tau * fmaxf(0.0f, frac));
    }

    __device__ inline float direct_transmittance(SVec3 pos, SVec3 dir) const {
        SVec3 d = normalize(dir);
        float tr = cumulus_tr_det(pos, d, 95000.0f);
        if (tr > 1e-5f) tr *= cirrus_tr_dir(pos, d, 95000.0f);
        return tr;
    }

    __device__ inline bool cumulus_sample_scatter(
        SVec3 origin, SVec3 dir, float t0, float t1, float sigma_scale, SRng& rng, float& t_hit) const
    {
        bool hit = false;
        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float maj) -> bool {
            float smaj = maj * sigma_scale;
            if (smaj <= 1e-7f) return false;
            float inv_smaj = 1.0f / smaj;
            float t = a;
            for (int guard = 0; guard < 2048; ++guard) {
                float u = clampf(1.0f - rng.uniform(), 1e-7f, 1.0f - 1e-7f);
                float dt = -__logf(u) * inv_smaj;
                t += fmaxf(dt, 1e-4f);
                if (t >= b) break;
                float thresh = rng.uniform() * maj;
                if (sample_cumulus_gt(origin + dir * t, thresh)) {
                    t_hit = t;
                    hit = true;
                    return true;
                }
            }
            return false;
        });
        return hit;
    }

    __device__ inline float cumulus_sun_tr_nee(SVec3 p, float sigma_scale, int bounce, SRng& rng) const {
        float s0 = 0.0f, s1 = 0.0f;
        if (!shell_span(p, sun, base_z, top_z, 35000.0f, s0, s1)) return 1.0f;
        float span = s1 - s0;
        if (span <= 1e-3f) return 1.0f;

        int n_steps = bounce < 2 ? 10 : (bounce < 6 ? 6 : 5);
        float first_ds = bounce == 0 ? clampf(0.030f * scale, 5.5f, 11.0f)
                       : (bounce == 1 ? clampf(0.042f * scale, 8.0f, 15.0f)
                                      : clampf(0.085f * scale, 16.0f, 30.0f));
        float growth = bounce < 2 ? 1.56f : 1.82f;
        float t = s0;
        float ds = first_ds;
        float tau = 0.0f;
        float jitter = rng.uniform();
        for (int i = 0; i < n_steps && t < s1; ++i) {
            float seg = (i + 1 == n_steps) ? fminf(s1 - t, ds * 2.2f) : fminf(s1 - t, ds);
            float t_sample = t + (0.2f + 0.6f * jitter) * seg;
            float sig = sample_cumulus(p + sun * t_sample) * sigma_scale;
            tau += sig * seg;
            if (tau > 11.0f) return 0.0f;
            t += seg;
            ds *= growth;
            jitter += 0.61803399f;
            if (jitter >= 1.0f) jitter -= 1.0f;
        }
        if (t < s1 && tau < 11.0f) {
            float rem = fminf(s1 - t, 12000.0f);
            float tail_ds = 0.5f * rem;
            for (int k = 0; k < 2; ++k) {
                float t_sample = t + ((float)k + jitter) * tail_ds;
                tau += sample_cumulus(p + sun * t_sample) * sigma_scale * tail_ds;
                if (tau > 11.0f) return 0.0f;
            }
        }
        return __expf(-tau);
    }

    __device__ __forceinline__ static float sky_shape(SVec3 w) {
        float z = saturate(w.z);
        return 0.70f + 0.90f * (1.0f - z) * (1.0f - z);
    }

    __device__ __noinline__ void trace_cumulus_walk_from(
        SVec3 p, SVec3 w, SRng& rng, SVec3& out_rgb, float& out_nir) const
    {
        SVec3 thr_rgb(kWaterAlbRgb);
        float thr_nir = kWaterAlbNir;

        constexpr int kMaxBounces = 56;
        for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
            int stage = bounce < 4 ? 0 : (bounce < 8 ? 1 : 2);
            float sig_scale = stage == 0 ? 1.0f : (stage == 1 ? kMidScale : kDeepScale);

            if (sun.z > 0.005f) {
                float tr_sun = cumulus_sun_tr_nee(p, sig_scale, bounce, rng);
                if (tr_sun > 1e-4f && has_cirrus) tr_sun *= cirrus_tr_dir(p, sun, 95000.0f);
                if (tr_sun > 1e-4f) {
                    float mu = clampf(dot(w, sun), -1.0f, 1.0f);
                    float ph = stage == 0 ? cloud_dual_hg(kWaterGFwd, kWaterGBack, kWaterWFwd, mu)
                             : (stage == 1 ? cloud_hg_phase(kMidG, mu) : cloud_hg_phase(kDeepG, mu));
                    out_rgb += thr_rgb * (sun_rgb * (tr_sun * ph));
                    out_nir += thr_nir * (sun_nir * (tr_sun * ph));
                }
            }

            w = stage == 0 ? cloud_sample_dual_hg(w, kWaterGFwd, kWaterGBack, kWaterWFwd, rng)
              : (stage == 1 ? cloud_sample_hg(w, kMidG, rng) : cloud_sample_hg(w, kDeepG, rng));

            if (bounce >= 20) {
                constexpr float q = 0.93f;
                if (rng.uniform() >= q) break;
                thr_rgb *= (1.0f / q);
                thr_nir *= (1.0f / q);
            }

            int next_stage = (bounce + 1) < 4 ? 0 : ((bounce + 1) < 8 ? 1 : 2);
            float next_scale = next_stage == 0 ? 1.0f : (next_stage == 1 ? kMidScale : kDeepScale);
            float seg0 = 0.0f, seg1 = 0.0f, next_hit = 0.0f;
            bool scattered = false;
            if (shell_span(p, w, base_z, top_z, 35000.0f, seg0, seg1)) {
                scattered = cumulus_sample_scatter(p, w, seg0, seg1, next_scale, rng, next_hit);
            }
            if (scattered) {
                p = p + w * next_hit;
                float a_rgb = next_stage == 0 ? kWaterAlbRgb : (next_stage == 1 ? kMidAlbRgb : kDeepAlbRgb);
                float a_nir = next_stage == 0 ? kWaterAlbNir : (next_stage == 1 ? kMidAlbNir : kDeepAlbNir);
                thr_rgb *= a_rgb;
                thr_nir *= a_nir;
            } else {
                if (w.z >= 0.0f) {
                    float c_tr = has_cirrus ? cirrus_tr_dir(p, w, 95000.0f) : 1.0f;
                    float sh = sky_shape(w);
                    out_rgb += thr_rgb * (sky_rgb * (sh * c_tr));
                    out_nir += thr_nir * (sky_nir * (sh * c_tr));
                } else {
                    out_rgb += thr_rgb * ground_rgb;
                    out_nir += thr_nir * ground_nir;
                }
                break;
            }
        }
    }

    /* Zero-spill O(1)-register exact weighted-reservoir inverse-CDF first-scatter sampler:
     * mathematically identical to eval_cumulus_coupled in science_plugin.cpp with zero local-mem spill! */
    __device__ __noinline__ void eval_cumulus_coupled(
        SVec3 origin, SVec3 dir, float t0, float t1, SRng& rng,
        SVec3& layer_rgb, float& layer_nir, float& layer_tr) const
    {
        float tau = 0.0f;
        float tr_cur = 1.0f;
        float w_sum = 0.0f;
        float sel_ta = t0, sel_tb = t1, sel_dtau = 0.0f;
        int has_sel = 0;

        float jitter = rng.uniform();
        float base_step = clampf(0.045f * scale, 9.0f, 20.0f);

        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float) -> bool {
            float mid_d = fmaxf(0.0f, 0.5f * (a + b) - t0);
            float step_size = fmaxf(base_step, 0.0085f * mid_d);
            int n = (int)ceilf((b - a) / step_size);
            if (n < 1) n = 1;
            float ds = (b - a) / (float)n;
            for (int i = 0; i < n; ++i) {
                float ta = a + (float)i * ds;
                float tb = ta + ds;
                float t_s = ta + jitter * ds;
                float sig = sample_cumulus(origin + dir * t_s);
                if (sig > 1e-6f) {
                    float dtau = sig * ds;
                    float step_tr = expf(-dtau);
                    float w_i = tr_cur * (1.0f - step_tr);
                    w_sum += w_i;
                    if (rng.uniform() * w_sum < w_i) {
                        sel_ta = ta;
                        sel_tb = tb;
                        sel_dtau = dtau;
                        has_sel = 1;
                    }
                    tr_cur *= step_tr;
                    tau += dtau;
                    if (tau >= 11.0f) return true;
                }
            }
            return false;
        });

        layer_tr = tau >= 11.0f ? 0.0f : expf(-tau);
        float scatter_prob = 1.0f - layer_tr;
        if (scatter_prob <= 1e-6f || !has_sel) return;

        float u_in = rng.uniform();
        float one_m_tr = 1.0f - expf(-sel_dtau);
        float frac = 0.5f;
        if (sel_dtau > 1e-5f && one_m_tr > 1e-6f) {
            float sub_tau = -logf(fmaxf(1e-7f, 1.0f - u_in * one_m_tr));
            frac = clampf(sub_tau / sel_dtau, 0.0f, 1.0f);
        } else {
            frac = u_in;
        }
        float t_hit = lerpf(sel_ta, sel_tb, frac);

        SVec3 walk_rgb{};
        float walk_nir = 0.0f;
        trace_cumulus_walk_from(origin + dir * t_hit, dir, rng, walk_rgb, walk_nir);
        layer_rgb = walk_rgb * scatter_prob;
        layer_nir = walk_nir * scatter_prob;
    }

    /* Wavefront Stage 1: Exact coupled primary transmittance + first-scatter vertex (NO 56-bounce loop!) */
    __device__ inline bool eval_cumulus_first_scatter(
        SVec3 origin, SVec3 dir, float max_d, SRng& rng,
        float& out_tr, SVec3& out_hit_pos, float& out_scatter_prob) const
    {
        out_tr = 1.0f;
        out_scatter_prob = 0.0f;
        if (!has_cumulus) return false;
        float t0 = 0.0f, t1 = 0.0f;
        if (!shell_span(origin, dir, base_z, top_z, max_d, t0, t1)) return false;

        float tau = 0.0f;
        float tr_cur = 1.0f;
        float w_sum = 0.0f;
        float sel_ta = t0, sel_tb = t1, sel_dtau = 0.0f;
        int has_sel = 0;

        float jitter = rng.uniform();
        float base_step = clampf(0.045f * scale, 9.0f, 20.0f);

        dda_cumulus(origin, dir, t0, t1, [&](float a, float b, float) -> bool {
            float mid_d = fmaxf(0.0f, 0.5f * (a + b) - t0);
            float step_size = fmaxf(base_step, 0.0085f * mid_d);
            int n = (int)ceilf((b - a) / step_size);
            if (n < 1) n = 1;
            float ds = (b - a) / (float)n;
            for (int i = 0; i < n; ++i) {
                float ta = a + (float)i * ds;
                float tb = ta + ds;
                float t_s = ta + jitter * ds;
                float sig = sample_cumulus(origin + dir * t_s);
                if (sig > 1e-6f) {
                    float dtau = sig * ds;
                    float step_tr = __expf(-dtau);
                    float w_i = tr_cur * (1.0f - step_tr);
                    w_sum += w_i;
                    if (rng.uniform() * w_sum < w_i) {
                        sel_ta = ta;
                        sel_tb = tb;
                        sel_dtau = dtau;
                        has_sel = 1;
                    }
                    tr_cur *= step_tr;
                    tau += dtau;
                    if (tau >= 11.0f) return true;
                }
            }
            return false;
        });

        out_tr = tau >= 11.0f ? 0.0f : __expf(-tau);
        float scatter_prob = 1.0f - out_tr;
        if (scatter_prob <= 1e-6f || !has_sel) return false;

        float u_in = rng.uniform();
        float one_m_tr = 1.0f - __expf(-sel_dtau);
        float frac = 0.5f;
        if (sel_dtau > 1e-5f && one_m_tr > 1e-6f) {
            float sub_tau = -__logf(fmaxf(1e-7f, 1.0f - u_in * one_m_tr));
            frac = clampf(sub_tau / sel_dtau, 0.0f, 1.0f);
        } else {
            frac = u_in;
        }
        float t_hit = lerpf(sel_ta, sel_tb, frac);
        out_hit_pos = origin + dir * t_hit;
        out_scatter_prob = scatter_prob;
        return true;
    }

    /* Wavefront Stage 2a: High-occupancy Sun NEE + Phase Sample + RR (no Woodcock DDA!) */
    __device__ inline bool step_cumulus_walk_nee(
        int bounce, SVec3 p, SVec3& w, SVec3& thr_rgb, float& thr_nir,
        SRng& rng, SVec3& add_rgb, float& add_nir) const
    {
        add_rgb = {0.0f, 0.0f, 0.0f};
        add_nir = 0.0f;

        int stage = bounce < 4 ? 0 : (bounce < 8 ? 1 : 2);
        float sig_scale = stage == 0 ? 1.0f : (stage == 1 ? kMidScale : kDeepScale);

        if (sun.z > 0.005f) {
            float tr_sun = cumulus_sun_tr_nee(p, sig_scale, bounce, rng);
            if (tr_sun > 1e-4f && has_cirrus) tr_sun *= cirrus_tr_dir(p, sun, 95000.0f);
            if (tr_sun > 1e-4f) {
                float mu = clampf(dot(w, sun), -1.0f, 1.0f);
                float ph = stage == 0 ? cloud_dual_hg(kWaterGFwd, kWaterGBack, kWaterWFwd, mu)
                         : (stage == 1 ? cloud_hg_phase(kMidG, mu) : cloud_hg_phase(kDeepG, mu));
                add_rgb = thr_rgb * (sun_rgb * (tr_sun * ph));
                add_nir = thr_nir * (sun_nir * (tr_sun * ph));
            }
        }

        w = stage == 0 ? cloud_sample_dual_hg(w, kWaterGFwd, kWaterGBack, kWaterWFwd, rng)
          : (stage == 1 ? cloud_sample_hg(w, kMidG, rng) : cloud_sample_hg(w, kDeepG, rng));

        if (bounce >= 20) {
            constexpr float q = 0.93f;
            if (rng.uniform() >= q) return false;
            thr_rgb *= (1.0f / q);
            thr_nir *= (1.0f / q);
        }
        return true;
    }

    /* Wavefront Stage 2b: High-occupancy Woodcock Free-Flight Scatter + Escape Fill (no Sun NEE!) */
    __device__ inline bool step_cumulus_walk_scatter(
        int bounce, SVec3& p, SVec3 w, SVec3& thr_rgb, float& thr_nir,
        SRng& rng, SVec3& add_rgb, float& add_nir) const
    {
        add_rgb = {0.0f, 0.0f, 0.0f};
        add_nir = 0.0f;

        int next_stage = (bounce + 1) < 4 ? 0 : ((bounce + 1) < 8 ? 1 : 2);
        float next_scale = next_stage == 0 ? 1.0f : (next_stage == 1 ? kMidScale : kDeepScale);
        float seg0 = 0.0f, seg1 = 0.0f, next_hit = 0.0f;
        bool scattered = false;
        if (shell_span(p, w, base_z, top_z, 35000.0f, seg0, seg1)) {
            scattered = cumulus_sample_scatter(p, w, seg0, seg1, next_scale, rng, next_hit);
        }
        if (scattered) {
            p = p + w * next_hit;
            float a_rgb = next_stage == 0 ? kWaterAlbRgb : (next_stage == 1 ? kMidAlbRgb : kDeepAlbRgb);
            float a_nir = next_stage == 0 ? kWaterAlbNir : (next_stage == 1 ? kMidAlbNir : kDeepAlbNir);
            thr_rgb *= a_rgb;
            thr_nir *= a_nir;
            return true;
        }
        if (w.z >= 0.0f) {
            float c_tr = has_cirrus ? cirrus_tr_dir(p, w, 95000.0f) : 1.0f;
            float sh = sky_shape(w);
            add_rgb = thr_rgb * (sky_rgb * (sh * c_tr));
            add_nir = thr_nir * (sky_nir * (sh * c_tr));
        } else {
            add_rgb = thr_rgb * ground_rgb;
            add_nir = thr_nir * ground_nir;
        }
        return false;
    }

    /* Wavefront Stage 2: Exact single multi-scattering bounce (used in sparse multi-step tail) */
    __device__ inline bool step_cumulus_walk(
        int bounce, SVec3& p, SVec3& w, SVec3& thr_rgb, float& thr_nir,
        SRng& rng, SVec3& add_rgb, float& add_nir) const
    {
        SVec3 nee_rgb{}, esc_rgb{};
        float nee_nir = 0.0f, esc_nir = 0.0f;
        bool alive = step_cumulus_walk_nee(bounce, p, w, thr_rgb, thr_nir, rng, nee_rgb, nee_nir);
        if (!alive) {
            add_rgb = nee_rgb;
            add_nir = nee_nir;
            return false;
        }
        alive = step_cumulus_walk_scatter(bounce, p, w, thr_rgb, thr_nir, rng, esc_rgb, esc_nir);
        add_rgb = nee_rgb + esc_rgb;
        add_nir = nee_nir + esc_nir;
        return alive;
    }

    __device__ inline void eval_cumulus(
        SVec3 origin, SVec3 dir, float max_d, SRng* rng,
        SVec3& layer_rgb, float& layer_nir, float& layer_tr) const
    {
        layer_rgb = {0.0f, 0.0f, 0.0f};
        layer_nir = 0.0f;
        layer_tr = 1.0f;
        if (!has_cumulus) return;
        float t0 = 0.0f, t1 = 0.0f;
        if (!shell_span(origin, dir, base_z, top_z, max_d, t0, t1)) return;

        if (rng) {
            eval_cumulus_coupled(origin, dir, t0, t1, *rng, layer_rgb, layer_nir, layer_tr);
        } else {
            uint64_t key = cloud_seed
                ^ splitmix64((uint64_t)(int64_t)floorf(origin.x * 2.0f) * 0x9e3779b185ebca87ULL)
                ^ splitmix64((uint64_t)(int64_t)floorf(origin.y * 2.0f) * 0xc2b2ae3d27d4eb4fULL)
                ^ splitmix64((uint64_t)(int64_t)floorf(dir.x * 4096.0f) * 0x165667b19e3779f9ULL
                             + (uint64_t)(int64_t)floorf(dir.z * 4096.0f));
            SRng local(key);
            float tr_sum = 0.0f;
            for (int s = 0; s < 4; ++s) {
                SVec3 s_rgb{};
                float s_nir = 0.0f, s_tr = 1.0f;
                eval_cumulus_coupled(origin, dir, t0, t1, local, s_rgb, s_nir, s_tr);
                layer_rgb += s_rgb;
                layer_nir += s_nir;
                tr_sum += s_tr;
            }
            layer_rgb *= 0.25f;
            layer_nir *= 0.25f;
            layer_tr = tr_sum * 0.25f;
        }
    }

    __device__ inline void eval_cirrus(
        SVec3 origin, SVec3 dir, float max_d, SRng* rng,
        SVec3& layer_rgb, float& layer_nir, float& layer_tr) const
    {
        layer_rgb = {0.0f, 0.0f, 0.0f};
        layer_nir = 0.0f;
        layer_tr = 1.0f;
        if (!has_cirrus) return;
        float lo = cirrus_z - 0.5f * cirrus_thick;
        float hi = cirrus_z + 0.5f * cirrus_thick;
        float t0 = 0.0f, t1 = 0.0f;
        if (!shell_span(origin, dir, lo, hi, max_d, t0, t1)) return;
        layer_tr = cirrus_tr_dir(origin, dir, max_d);
        float scatter_prob = 1.0f - layer_tr;
        if (scatter_prob <= 1e-6f) return;

        float jitter = rng ? rng->uniform() : 0.5f;
        SVec3 p = origin + dir * lerpf(t0, t1, jitter);
        SVec3 lit_rgb{};
        float lit_nir = 0.0f;
        if (sun.z > 0.005f) {
            float tr_s = cirrus_tr_dir(p, sun, 95000.0f);
            float ph = cloud_hg_phase(kIceG, clampf(dot(dir, sun), -1.0f, 1.0f));
            lit_rgb += sun_rgb * (tr_s * ph);
            lit_nir += sun_nir * (tr_s * ph);
        }
        SVec3 amb_rgb = sky_rgb * 0.55f + ground_rgb * 0.45f;
        float amb_nir = sky_nir * 0.55f + ground_nir * 0.45f;
        lit_rgb += amb_rgb;
        lit_nir += amb_nir;
        layer_rgb = SVec3(kIceAlbRgb) * lit_rgb * scatter_prob;
        layer_nir = kIceAlbNir * lit_nir * scatter_prob;
    }

    __device__ __noinline__ void cloud_volume(
        SVec3 pos, SVec3 dir, float distance, SRng* rng,
        SVec3& out_rgb, float& out_nir, SVec3& out_tr_rgb, float& out_tr_nir) const
    {
        SVec3 d = normalize(dir);
        SVec3 rgb{};
        float nir = 0.0f, tr = 1.0f;
        auto composite = [&](SVec3 l_rgb, float l_nir, float l_tr) {
            rgb += l_rgb * tr;
            nir += l_nir * tr;
            tr *= l_tr;
        };
        SVec3 l_rgb{};
        float l_nir = 0.0f, l_tr = 1.0f;
        if (d.z < 0.0f) {
            if (has_cirrus) {
                eval_cirrus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
                composite(l_rgb, l_nir, l_tr);
            }
            if (has_cumulus && tr > 1e-4f) {
                eval_cumulus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
                composite(l_rgb, l_nir, l_tr);
            }
        } else {
            if (has_cumulus) {
                eval_cumulus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
                composite(l_rgb, l_nir, l_tr);
            }
            if (has_cirrus && tr > 1e-4f) {
                eval_cirrus(pos, d, distance, rng, l_rgb, l_nir, l_tr);
                composite(l_rgb, l_nir, l_tr);
            }
        }
        out_rgb = rgb;
        out_nir = nir;
        out_tr_rgb = SVec3(tr);
        out_tr_nir = tr;
    }

    __device__ __noinline__ void cloud_guide(
        SVec3 pos, SVec3 dir, float distance,
        SVec3& out_albedo, SVec3& out_normal, float& out_opacity) const
    {
        SVec3 d = normalize(dir);
        float tr = 1.0f;
        SVec3 n_accum{};
        float w_sum = 0.0f;
        float hit_dist = 0.0f;
        float hit_w = 0.0f;
        if (has_cumulus) {
            float t0 = 0.0f, t1 = 0.0f;
            if (shell_span(pos, d, base_z, top_z, distance, t0, t1)) {
                float base_step = clampf(0.055f * scale, 10.0f, 22.0f);
                dda_cumulus(pos, d, t0, t1, [&](float a, float b, float) -> bool {
                    float mid_d = fmaxf(0.0f, 0.5f * (a + b) - t0);
                    float step_size = fmaxf(base_step, 0.011f * mid_d);
                    int n = (int)ceilf((b - a) / step_size);
                    if (n < 1) n = 1;
                    float ds = (b - a) / (float)n;
                    float eps = fmaxf(6.0f, 0.40f * step_size);
                    for (int i = 0; i < n && tr > 0.02f; ++i) {
                        float t = a + ((float)i + 0.5f) * ds;
                        SVec3 p = pos + d * t;
                        float dens = sample_cumulus(p);
                        if (dens <= 1e-6f) continue;
                        float step_tr = expf(-dens * ds);
                        float w = tr * (1.0f - step_tr);
                        float gx = sample_cumulus({p.x + eps, p.y, p.z}) - sample_cumulus({p.x - eps, p.y, p.z});
                        float gy = sample_cumulus({p.x, p.y + eps, p.z}) - sample_cumulus({p.x, p.y - eps, p.z});
                        float gz = sample_cumulus({p.x, p.y, p.z + eps}) - sample_cumulus({p.x, p.y, p.z - eps});
                        SVec3 grad{-gx, -gy, -gz};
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
        tr *= cirrus_tr_dir(pos, d, distance);
        float op = saturate(1.0f - tr);
        if (d.z > 0.0f && hit_w > 1e-5f) {
            float avg_d = hit_dist / hit_w;
            op *= expf(-avg_d / 65000.0f);
        }
        SVec3 normal = (w_sum > 1e-5f && length(n_accum) > 1e-5f)
            ? normalize(n_accum) * op
            : SVec3{0.0f, 0.0f, d.z < 0.0f ? 1.0f : -1.0f} * op;
        out_albedo = SVec3(0.95f) * op;
        out_normal = normal;
        out_opacity = op;
    }
};

struct SSkyGpuView {
    BigskySierraAtmoSpec p;
    SVec3d anchor; /* anchor.z already -= p.datum_z_m */
    SVec3  sun;
    SBasis sun_frame;
    float  cone;
    float  pdf;
    SLight source;
    SLight air;
    float  sky_scale;
    float  haze_density;
    float  top;
    float  sensor_z;
    float  below_cloud_z;

    const SSkyNodeGpu* grid;
    int                grid_count;

    SViewTableGpu sky;
    SViewTableGpu sensor;
    SViewTableGpu below_cloud;

    int           has_clouds;
    SCloudGpuView clouds;

    __device__ __forceinline__ bool on_disk(SVec3 d) const {
        return d.z >= 0.0f && length_sq(d - sun) <= 2.0f * cone;
    }

    __device__ __forceinline__ SVec3 sample_sun(SRng& rng) const {
        float t = cone * rng.uniform();
        float r = sqrtf(fmaxf(0.0f, t * (2.0f - t)));
        float phi = kTwoPi * rng.uniform();
        return sun_frame.to_world({r * cosf(phi), r * sinf(phi), 1.0f - t});
    }

    __device__ __forceinline__ void height_interval(float z, int& out_i, float& out_f) const {
        int lo = 0, hi = grid_count;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (grid[mid].z <= z) lo = mid + 1;
            else hi = mid;
        }
        int i = lo - 1;
        if (i < 0) i = 0;
        if (i > grid_count - 2) i = grid_count - 2;
        out_i = i;
        out_f = saturate((z - grid[i].z) / (grid[i + 1].z - grid[i].z));
    }

    __device__ __forceinline__ SLight project(const float s[12]) const {
        SVec3 rgb = p.legacy_turbidity ? SVec3{s[5], s[4], s[1]} : spectrum12_to_linear_srgb(s);
        return {rgb, s[10]};
    }

    __device__ __forceinline__ SLight illuminate(const float s[12]) const {
        return project(s) * source;
    }

    __device__ inline float fog_patch(SVec3d pos) const {
        if (p.fog_patchiness <= 0.0f) return 1.0f;
        float n = fbm({(float)(pos.x / 65.0), (float)(pos.y / 65.0), 6.24f}, 3);
        float pool = saturate((float)(-pos.z) / p.fog_falloff_m);
        return lerpf(1.0f, clampf(1.0f + 2.8f * n + pool, 0.08f, 2.5f), p.fog_patchiness);
    }

    __device__ inline float fog_to_sun(SVec3d pos) const {
        if (p.fog_extinction_550 <= 0.0f || pos.z >= (double)p.fog_top_z_m) return 1.0f;
        float mu = fmaxf(0.005f, sun.z), h = p.fog_falloff_m;
        float z = fmaxf(0.0f, (float)pos.z), cut = expf(-p.fog_top_z_m / h);
        float column = (h * (expf(-z / h) - cut) - (p.fog_top_z_m - z) * cut) / (1.0f - cut) + fmaxf(0.0f, (float)-pos.z);
        double d_mid = 0.5 * fmin((double)h, (double)p.fog_top_z_m - pos.z) / (double)mu;
        SVec3d mid = pos + SVec3d(sun) * d_mid;
        return expf(-p.fog_extinction_550 * column * fog_patch(mid) / mu);
    }

    __device__ inline int fog_steps(double len, SVec3 dir) const {
        float density = fabsf(dir.z) * 2.0f / p.fog_falloff_m + (p.fog_patchiness > 0.0f ? 0.05f : 0.0f);
        return (int)clampf(ceilf((float)len * density), 1.0f, 128.0f);
    }

    __device__ inline float fog_density(SVec3d pos, float z) const {
        float cut = expf(-p.fog_top_z_m / p.fog_falloff_m);
        float rho = (expf(-fmaxf(0.0f, z) / p.fog_falloff_m) - cut) / (1.0f - cut);
        return p.fog_extinction_550 * saturate(rho) * fog_patch(pos);
    }

    __device__ inline void view_segment_table(
        const SViewTableGpu& view, SVec3d pos, SVec3 dir, bool upward, SLight& result, SLight& weight) const
    {
        SVec3 outward = upward ? -dir : dir;
        float mu = saturate(outward.z);
        int hi_i;
        float hi_f;
        height_interval((float)pos.z, hi_i, hi_f);
        if (hi_i + 1 >= view.rows) { hi_i = view.rows - 2; hi_f = 1.0f; }

        int a_i = 0;
        float a_f = 0.0f;
        if (view.angles > 0) {
            float t = sqrtf(mu) * (float)view.angles;
            a_i = (int)t;
            if (a_i > view.angles - 1) a_i = view.angles - 1;
            a_f = t - (float)a_i;
        }
        int az_i = 0;
        float az_f = 0.0f;
        if (view.azimuths > 1) {
            float horizontal = sqrtf(fmaxf(1e-12f, (1.0f - mu * mu) * (1.0f - sun.z * sun.z)));
            float cosine = (dot(dir, sun) - mu * sun.z) / horizontal;
            float t = saturate(0.5f + 0.5f * cosine) * (float)(view.azimuths - 1);
            az_i = (int)t;
            if (az_i > view.azimuths - 2) az_i = view.azimuths - 2;
            az_f = t - (float)az_i;
        }
        SVec3 ph = atmo_phase(p, dot(dir, sun));
        SLight path{}, tr{};
        int max_x = view.angles > 0 ? 1 : 0;
        int max_k = view.azimuths > 1 ? 1 : 0;
        for (int y = 0; y < 2; ++y) {
            float wy = y ? hi_f : (1.0f - hi_f);
            for (int x = 0; x <= max_x; ++x) {
                float wx = x ? a_f : (1.0f - a_f);
                for (int k = 0; k <= max_k; ++k) {
                    float wk = k ? az_f : (1.0f - az_f);
                    float w = wy * wx * wk;
                    const SViewColumnGpu& col = view.data[view.offset(hi_i + y, a_i + x, az_i + k)];
                    path += col.radiance(ph) * w;
                    tr += col.transmission * w;
                }
            }
        }
        result += weight * SLight{vmax(path.rgb, SVec3(0.0f)), path.nir};
        weight *= tr;
    }

    __device__ __noinline__ void finite_segment(
        SVec3d from, SVec3 dir, float len, SLight& result, SLight& weight) const
    {
        if (len <= 0.0f) return;
        float tr[12], path[12];
        for (int b = 0; b < 12; ++b) { tr[b] = 1.0f; path[b] = 0.0f; }
        SVec3 ph = atmo_phase(p, dot(dir, sun));

        /* Fast pure-FP32 path for troposphere rays (avoids FP64 divides on GPU) */
        if (from.z < 50000.0 && from.z > -10000.0 && len < 200000.0f && p.fog_extinction_550 <= 0.0f) {
            float fz = (float)from.z;
            float end = len;
            float inv_dz = (fabsf(dir.z) > 1e-7f) ? (1.0f / dir.z) : 0.0f;
            if (dir.z < 0.0f) {
                if (fz + end * dir.z >= top) return;
                if (fz > top) {
                    float skip = (top - fz) * inv_dz;
                    fz = top;
                    end -= skip;
                }
            } else if (fz >= top) {
                return;
            } else if (dir.z > 1e-7f) {
                float lim = (top - fz) * inv_dz;
                if (lim < end) end = lim;
            }
            if (end <= 0.0f) return;

            float t = 0.0f;
            int j;
            float jf_unused;
            height_interval(fz, j, jf_unused);
            if (dir.z < 0.0f && j > 0 && fz <= grid[j].z) --j;

            while (t < end) {
                float boundary = end;
                if (dir.z > 1e-7f && j + 2 < grid_count) {
                    float bnd = (grid[j + 1].z - fz) * inv_dz;
                    if (bnd < boundary) boundary = bnd;
                } else if (dir.z < -1e-7f && j > 0) {
                    float bnd = (grid[j].z - fz) * inv_dz;
                    if (bnd < boundary) boundary = bnd;
                }
                const SSkyNodeGpu& lo = grid[j];
                const SSkyNodeGpu& hi = grid[j + 1];
                float ds = boundary - t;
                if (ds > 0.0f) {
                    float mid_z = fz + (t + 0.5f * ds) * dir.z;
                    float f = saturate((mid_z - lo.z) / (hi.z - lo.z));
                    for (int b = 0; b < 12; ++b) {
                        float atten;
                        float w = tr[b] * atmo_path_length(lo.ext[b], ds, atten);
                        float solar = lerpf(lo.sunlight[b], hi.sunlight[b], f);
                        float diff = lerpf(lo.diffuse[b], hi.diffuse[b], f);
                        float r = lo.ray[b], a = lo.aer[b], l = lo.lft[b];
                        path[b] += w * (solar * (r * ph.x + a * ph.y + l * ph.z) + diff * (r + a + l));
                        tr[b] *= atten;
                    }
                }
                t = boundary;
                if (t >= end) break;
                j += dir.z > 0.0f ? 1 : -1;
                if (j < 0 || j + 1 >= grid_count) break;
            }
            SLight radiance = illuminate(path);
            result += weight * SLight{vmax(radiance.rgb, SVec3(0.0f)), radiance.nir} * sky_scale;
            SLight trans = project(tr);
            weight *= SLight{clamp(trans.rgb, 0.0f, 1.0f), trans.nir};
            return;
        }

        float fog_phase = atmo_hg(p.fog_g_forward, clampf(dot(dir, sun), -1.0f, 1.0f));
        double end = (double)len;
        if (dir.z < 0.0f) {
            if (from.z + end * (double)dir.z >= (double)top) return;
            if (from.z > (double)top) {
                double skip = ((double)top - from.z) / (double)dir.z;
                from = from + SVec3d(dir) * skip;
                end -= skip;
            }
        } else if (from.z >= (double)top) {
            return;
        } else if (dir.z > 0.0f) {
            double lim = ((double)top - from.z) / (double)dir.z;
            if (lim < end) end = lim;
        }

        double t = 0.0;
        int j;
        float jf_unused;
        height_interval((float)from.z, j, jf_unused);
        if (dir.z < 0.0f && j > 0 && from.z <= (double)grid[j].z) --j;

        while (t < end) {
            double boundary = end;
            if (dir.z > 0.0f && j + 2 < grid_count) {
                double bnd = ((double)grid[j + 1].z - from.z) / (double)dir.z;
                if (bnd < boundary) boundary = bnd;
            }
            if (dir.z < 0.0f && j > 0) {
                double bnd = ((double)grid[j].z - from.z) / (double)dir.z;
                if (bnd < boundary) boundary = bnd;
            }
            const SSkyNodeGpu& lo = grid[j];
            const SSkyNodeGpu& hi = grid[j + 1];
            bool has_fog = (p.fog_extinction_550 > 0.0f) && (lo.z < p.fog_top_z_m);
            int steps = has_fog ? fog_steps(boundary - t, dir) : 1;
            float ds = (float)(boundary - t) / (float)steps;
            for (int i = 0; i < steps && ds > 0.0f; ++i) {
                SVec3d pos = from + SVec3d(dir) * (t + ((double)i + 0.5) * (double)ds);
                float f = saturate(((float)pos.z - lo.z) / (hi.z - lo.z));
                float droplets = has_fog ? fog_density(pos, (float)pos.z) : 0.0f;
                float shadow = has_fog ? fog_to_sun(pos) : 1.0f;
                for (int b = 0; b < 12; ++b) {
                    float atten;
                    float w = tr[b] * atmo_path_length(lo.ext[b] + droplets, ds, atten);
                    float solar = lerpf(lo.sunlight[b], hi.sunlight[b], f) * shadow;
                    float diff = lerpf(lo.diffuse[b], hi.diffuse[b], f);
                    float r = lo.ray[b], a = lo.aer[b], l = lo.lft[b];
                    path[b] += w * (solar * (r * ph.x + a * ph.y + l * ph.z + droplets * fog_phase)
                                    + diff * (r + a + l + droplets));
                    tr[b] *= atten;
                }
            }
            t = boundary;
            if (t >= end) break;
            j += dir.z > 0.0f ? 1 : -1;
            if (j < 0 || j + 1 >= grid_count) break;
        }
        SLight radiance = illuminate(path);
        result += weight * SLight{vmax(radiance.rgb, SVec3(0.0f)), radiance.nir} * sky_scale;
        SLight trans = project(tr);
        weight *= SLight{clamp(trans.rgb, 0.0f, 1.0f), trans.nir};
    }

    __device__ inline SLight clear_direct(SVec3d world) const {
        int i;
        float f;
        height_interval((float)world.z, i, f);
        SLight light = grid[i].direct * (1.0f - f) + grid[i + 1].direct * f;
        light.rgb = vmax(light.rgb, SVec3(0.0f));
        light *= SLight(fog_to_sun(world));
        return light;
    }

    __device__ inline SLight clear_dome(SVec3d world, SVec3 dir) const {
        SLight result{}, weight(1.0f);
        if (p.fog_extinction_550 > 0.0f && world.z < (double)p.fog_top_z_m) {
            double dist = ((double)p.fog_top_z_m - world.z) / (double)fmaxf(0.002f, dir.z);
            finite_segment(world, dir, (float)dist, result, weight);
            world = world + SVec3d(dir) * dist;
            world.z = (double)p.fog_top_z_m;
        }
        view_segment_table(sky, world, dir, false, result, weight);
        return result * lerpf(0.42f, 1.0f, smoothstep(-0.09f, 0.02f, dir.z));
    }

    __device__ inline void below_cloud_dome(SVec3d world, SVec3 dir, SLight& path, SLight& tr) const {
        path = SLight{};
        tr = SLight(1.0f);
        if (below_cloud.data == nullptr || world.z >= (double)below_cloud_z) return;
        if (p.fog_extinction_550 > 0.0f && world.z < (double)p.fog_top_z_m) {
            double target = fmin((double)p.fog_top_z_m, (double)below_cloud_z);
            double dist = (target - world.z) / (double)fmaxf(0.002f, dir.z);
            finite_segment(world, dir, (float)dist, path, tr);
            world = world + SVec3d(dir) * dist;
            world.z = target;
            if (world.z >= (double)below_cloud_z) {
                path = path * lerpf(0.42f, 1.0f, smoothstep(-0.09f, 0.02f, dir.z));
                return;
            }
        }
        view_segment_table(below_cloud, world, dir, false, path, tr);
        path = path * lerpf(0.42f, 1.0f, smoothstep(-0.09f, 0.02f, dir.z));
    }

    __device__ inline void clear_sensor_segment(SVec3d world, SVec3 dir, SLight& result, SLight& weight) const {
        double split = p.fog_extinction_550 > 0.0f ? (double)p.fog_top_z_m : 0.0;
        double dist = fmax(0.0, fmin((double)sensor_z, split) - world.z) / (double)fmaxf(0.002f, -dir.z);
        SVec3d start = world - SVec3d(dir) * dist;
        if (start.z < (double)sensor_z) view_segment_table(sensor, start, dir, true, result, weight);
        if (dist > 0.0) finite_segment(start, dir, (float)dist, result, weight);
    }

    /* Public Device-Side Sky Queries (Exact 1:1 with src/render/atmosphere.cpp) */

    __device__ inline SLight sky_direct(SVec3 pos, SVec3 dir) const {
        SVec3d world = anchor + SVec3d(pos);
        SLight light = clear_direct(world);
        if (has_clouds) {
            float tr = clouds.direct_transmittance({pos.x, pos.y, (float)world.z}, dir);
            light = light * tr;
        }
        return light;
    }

    __device__ inline SLight sky_dome(SVec3 pos, SVec3 dir, SRng* rng) const {
        SVec3d world = anchor + SVec3d(pos);
        SLight clear = clear_dome(world, dir);
        if (has_clouds) {
            SVec3 rgb{}, tr_rgb{1.0f, 1.0f, 1.0f};
            float nir = 0.0f, tr_nir = 1.0f;
            clouds.cloud_volume({pos.x, pos.y, (float)world.z}, dir, 1e30f, rng, rgb, nir, tr_rgb, tr_nir);
            if (below_cloud.data != nullptr && world.z < (double)below_cloud_z && dir.z > -0.02f) {
                SLight near_path{}, near_tr(1.0f);
                below_cloud_dome(world, dir, near_path, near_tr);
                SLight far_sky{vmax(clear.rgb - near_path.rgb, SVec3(0.0f)), fmaxf(0.0f, clear.nir - near_path.nir)};
                return SLight{
                    near_path.rgb + near_tr.rgb * rgb + far_sky.rgb * tr_rgb,
                    near_path.nir + near_tr.nir * nir + far_sky.nir * tr_nir
                };
            }
            return SLight{rgb + clear.rgb * tr_rgb, nir + clear.nir * tr_nir};
        }
        return clear;
    }

    __device__ inline void sky_segment(
        SVec3 from, SVec3 to, SVec3 dir, SLight& result, SLight& weight, SRng* rng) const
    {
        float dist = dot(to - from, dir);
        if (has_clouds && dist > 0.0f) {
            SVec3 rgb{}, tr_rgb{1.0f, 1.0f, 1.0f};
            float nir = 0.0f, tr_nir = 1.0f;
            clouds.cloud_volume({from.x, from.y, (float)(from.z + anchor.z)}, dir, dist, rng, rgb, nir, tr_rgb, tr_nir);
            result += weight * SLight{rgb, nir};
            weight *= SLight{tr_rgb, tr_nir};
        }
        if (!p.legacy_turbidity) {
            finite_segment(anchor + SVec3d(from), dir, dist, result, weight);
        } else if (haze_density > 0.0f && dist > 0.0f) {
            SLight trans = attenuation(SLight({0.86f, 1.0f, 1.24f}, 0.65f) * (haze_density * dist));
            result += weight * (SLight(1.0f) - trans) * (air * 0.65f + sky_dome(from, dir, nullptr) * 0.35f);
            weight *= trans;
        }
    }

    __device__ inline void sky_sensor_segment(
        SVec3 hit, SVec3 dir, SLight& result, SLight& weight, SRng* rng) const
    {
        SVec3d world = anchor + SVec3d(hit);
        if (world.z >= (double)sensor_z) return;
        if (has_clouds) {
            float cloud_z = (p.cumulus_coverage > 0.0f && p.cumulus_od > 0.0f)
                ? (p.cumulus_altitude_m > 0.0f ? p.cumulus_altitude_m : 1600.0f) +
                  0.5f * (p.cumulus_thickness_m > 0.0f ? p.cumulus_thickness_m : fmaxf(450.0f, 3.2f * p.cumulus_scale_m))
                : p.cirrus_altitude_m;
            cloud_z = clampf(cloud_z, (float)world.z, sensor_z);
            double denom = (double)fmaxf(0.002f, -dir.z);
            double d_all = ((double)sensor_z - world.z) / denom;
            double d_below = ((double)cloud_z - world.z) / denom;
            SVec3d cloud_world = world - SVec3d(dir) * d_below;
            SLight above_path{}, above_weight(1.0f), below_path{}, below_weight(1.0f);
            if (cloud_world.z < (double)sensor_z) clear_sensor_segment(cloud_world, dir, above_path, above_weight);
            if (d_below > 0.0) finite_segment(cloud_world, dir, (float)d_below, below_path, below_weight);
            SVec3 start{(float)(hit.x - dir.x * d_all), (float)(hit.y - dir.y * d_all), sensor_z};
            SVec3 rgb{}, tr_rgb{1.0f, 1.0f, 1.0f};
            float nir = 0.0f, tr_nir = 1.0f;
            clouds.cloud_volume(start, dir, (float)d_all, rng, rgb, nir, tr_rgb, tr_nir);
            SLight cloud_tr{tr_rgb, tr_nir};
            result += weight * (above_path + above_weight * (SLight{rgb, nir} + cloud_tr * below_path));
            weight *= above_weight * cloud_tr * below_weight;
            return;
        }
        clear_sensor_segment(world, dir, result, weight);
    }

    __device__ inline void sky_cloud_guide(
        SVec3 eye, SVec3 dir, float distance,
        SVec3& out_albedo, SVec3& out_normal, float& out_opacity) const
    {
        if (!has_clouds) {
            out_albedo = {0.0f, 0.0f, 0.0f};
            out_normal = {0.0f, 0.0f, 0.0f};
            out_opacity = 0.0f;
            return;
        }
        eye.z += (float)anchor.z;
        if (sensor_z > 0.0f && dir.z < 0.0f && isfinite(distance)) {
            float extra = (sensor_z - eye.z) / (-dir.z);
            distance += extra;
            eye -= dir * extra;
        }
        clouds.cloud_guide(eye, dir, distance, out_albedo, out_normal, out_opacity);
    }
};

/* ============================================================================
 * GPU Kernels for Cloud LUT Construction
 * ============================================================================ */

static __global__ void build_cloud_shape_kernel(float* out, uint64_t cloud_seed) {
    constexpr int SN = SCloudGpuView::SN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SN * SN * SN) return;
    int x = idx % SN;
    int y = (idx / SN) % SN;
    int z = idx / (SN * SN);
    float u = ((float)x + 0.5f) / (float)SN;
    float v = ((float)y + 0.5f) / (float)SN;
    float w = ((float)z + 0.5f) / (float)SN;

    uint64_t s_p0 = splitmix64(cloud_seed ^ 0x1111222233334444ULL);
    uint64_t s_w0 = splitmix64(cloud_seed ^ 0x2222333344445555ULL);
    uint64_t s_w1 = splitmix64(cloud_seed ^ 0x3333444455556666ULL);
    uint64_t s_w2 = splitmix64(cloud_seed ^ 0x4444555566667777ULL);

    float w0 = cloud_tileable_worley_dome(u, v, w, 4, s_w0);
    float w1 = cloud_tileable_worley_dome(u, v, w, 8, s_w1);
    float w2 = cloud_tileable_worley_dome(u, v, w, 16, s_w2);
    float worley = 0.625f * w0 + 0.25f * w1 + 0.125f * w2;
    float perlin = 0.5f + 0.5f * cloud_tileable_perlin3_fbm(u, v, w, 4, 4, s_p0);
    out[idx] = 0.72f * worley + 0.28f * perlin;
}

static __global__ void build_cloud_detail_kernel(float* out, uint64_t cloud_seed) {
    constexpr int DN = SCloudGpuView::DN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= DN * DN * DN) return;
    int x = idx % DN;
    int y = (idx / DN) % DN;
    int z = idx / (DN * DN);
    float u = ((float)x + 0.5f) / (float)DN;
    float v = ((float)y + 0.5f) / (float)DN;
    float w = ((float)z + 0.5f) / (float)DN;

    uint64_t s_d0 = splitmix64(cloud_seed ^ 0x5555666677778888ULL);
    uint64_t s_d1 = splitmix64(cloud_seed ^ 0x6666777788889999ULL);
    uint64_t s_d2 = splitmix64(cloud_seed ^ 0x777788889999aaaaULL);

    float d0 = cloud_tileable_worley_dome(u, v, w, 4, s_d0);
    float d1 = cloud_tileable_worley_dome(u, v, w, 8, s_d1);
    float d2 = cloud_tileable_worley_dome(u, v, w, 12, s_d2);
    out[idx] = 0.65f * d0 + 0.25f * d1 + 0.10f * d2;
}

static __global__ void normalize_lut_kernel(float* data, int n, float lo, float inv_span) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    data[idx] = clampf((data[idx] - lo) * inv_span, 0.0f, 1.0f);
}

static __global__ void build_cloud_curl_pot_kernel(float4* pot, uint64_t cloud_seed) {
    constexpr int CN = SCloudGpuView::CN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= CN * CN * CN) return;
    int x = idx % CN;
    int y = (idx / CN) % CN;
    int z = idx / (CN * CN);
    float u = ((float)x + 0.5f) / (float)CN;
    float v = ((float)y + 0.5f) / (float)CN;
    float w = ((float)z + 0.5f) / (float)CN;

    uint64_t s_c0 = splitmix64(cloud_seed ^ 0x88889999aaaabbbbULL);
    uint64_t s_c1 = splitmix64(cloud_seed ^ 0x9999aaaabbbbccccULL);
    uint64_t s_c2 = splitmix64(cloud_seed ^ 0xaaaabbbbccccddddULL);

    pot[idx] = make_float4(
        cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s_c0),
        cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s_c1),
        cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s_c2),
        0.0f
    );
}

static __global__ void build_cloud_curl_fin_kernel(const float4* pot, float4* out) {
    constexpr int CN = SCloudGpuView::CN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= CN * CN * CN) return;
    int x = idx % CN;
    int y = (idx / CN) % CN;
    int z = idx / (CN * CN);
    auto at = [&](int ix, int iy, int iz) -> float4 {
        return pot[((cloud_wrap_mod(iz, CN) * CN) + cloud_wrap_mod(iy, CN)) * CN + cloud_wrap_mod(ix, CN)];
    };
    float4 xp = at(x + 1, y, z), xm = at(x - 1, y, z);
    float4 yp = at(x, y + 1, z), ym = at(x, y - 1, z);
    float4 zp = at(x, y, z + 1), zm = at(x, y, z - 1);
    float dpdx_y = xp.y - xm.y, dpdx_z = xp.z - xm.z;
    float dpdy_x = yp.x - ym.x, dpdy_z = yp.z - ym.z;
    float dpdz_x = zp.x - zm.x, dpdz_y = zp.y - zm.y;
    out[idx] = make_float4(dpdy_z - dpdz_y, dpdz_x - dpdx_z, dpdx_y - dpdy_x, 0.0f);
}

static __global__ void build_weather_raw_kernel(
    SCloudGpuView cv, float half_ext, float cell_sz, float* raw_out, float* tw_out)
{
    constexpr int WN = SCloudGpuView::WN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WN * WN) return;
    int x = idx % WN;
    int y = idx / WN;
    float wx = -half_ext + ((float)x + 0.5f) * cell_sz;
    float wy = -half_ext + ((float)y + 0.5f) * cell_sz;
    float raw = 0.0f, tw = 0.0f;
    cv.eval_raw_weather(wx, wy, raw, tw);
    raw_out[idx] = raw;
    tw_out[idx] = tw;
}

static __global__ void build_weather_outer_stats_kernel(
    SCloudGpuView cv, float outer_ext, float* stats_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64 * 64) return;
    int i = idx % 64;
    int j = idx / 64;
    float wx = -outer_ext + ((float)i + 0.5f) * (2.0f * outer_ext / 64.0f);
    float wy = -outer_ext + ((float)j + 0.5f) * (2.0f * outer_ext / 64.0f);
    float raw = 0.0f, tw = 0.0f;
    cv.eval_raw_weather(wx, wy, raw, tw);
    stats_out[idx] = raw;
}

static __global__ void build_weather_inner_tex_kernel(
    SCloudGpuView cv, const float* raw_in, const float* tw_in, float2* tex_out)
{
    constexpr int WN = SCloudGpuView::WN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WN * WN) return;
    tex_out[idx] = cv.raw_to_weather(raw_in[idx], tw_in[idx]);
}

static __global__ void build_weather_outer_tex_kernel(
    SCloudGpuView cv, float half_ext, float cell_sz, float2* tex_out)
{
    constexpr int WN = SCloudGpuView::WN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WN * WN) return;
    int x = idx % WN;
    int y = idx / WN;
    float wx = -half_ext + ((float)x + 0.5f) * cell_sz;
    float wy = -half_ext + ((float)y + 0.5f) * cell_sz;
    float raw = 0.0f, tw = 0.0f;
    cv.eval_raw_weather(wx, wy, raw, tw);
    tex_out[idx] = cv.raw_to_weather(raw, tw);
}

static __global__ void build_weather_macro_kernel(const float2* tex, float2* macro_out) {
    constexpr int WN = SCloudGpuView::WN;
    constexpr int WM = SCloudGpuView::WM;
    constexpr int WB = SCloudGpuView::WB;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WM * WM) return;
    int mx = idx % WM;
    int my = idx / WM;
    float mw = 0.0f, mh = 0.0f;
    int y0 = my * WB - 1; if (y0 < 0) y0 = 0;
    int y1 = (my + 1) * WB; if (y1 >= WN) y1 = WN - 1;
    int x0 = mx * WB - 1; if (x0 < 0) x0 = 0;
    int x1 = (mx + 1) * WB; if (x1 >= WN) x1 = WN - 1;
    for (int y = y0; y <= y1; ++y) {
        int row = y * WN;
        for (int x = x0; x <= x1; ++x) {
            float2 t = tex[row + x];
            if (t.x > mw) mw = t.x;
            if (t.y > mh) mh = t.y;
        }
    }
    macro_out[idx] = make_float2(mw, mh);
}

static __global__ void build_cirrus_tex_kernel(SCloudGpuView cv, float* out) {
    constexpr int N = SCloudGpuView::CIRN;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;
    int x = idx % N;
    int y = idx / N;
    float cell = (2.0f * SCloudGpuView::kCirrusHalfExtent) / (float)N;
    float wx = -SCloudGpuView::kCirrusHalfExtent + ((float)x + 0.5f) * cell;
    float wy = -SCloudGpuView::kCirrusHalfExtent + ((float)y + 0.5f) * cell;
    out[idx] = cv.eval_cirrus_column_procedural({wx, wy});
}

static __global__ void compute_eddington_samples_kernel(SCloudGpuView cv, float* out_sun, float* out_tau) {
    int i = threadIdx.x;
    if (i >= 36) return;
    float u = ((float)(i % 6) - 2.5f) * 1800.0f;
    float v = ((float)(i / 6) - 2.5f) * 1800.0f;
    float col_tau = 0.0f;
    float dz = cv.thick / 12.0f;
    for (int k = 0; k < 12; ++k) {
        float z = cv.base_z + ((float)k + 0.5f) * dz;
        col_tau += cv.sample_cumulus({u, v, z}) * dz;
    }
    out_tau[i] = col_tau;
    out_sun[i] = cv.sun.z > 0.01f ? cv.cumulus_tr_det({u, v, 0.0f}, cv.sun, 35000.0f) : 0.0f;
}

/* ============================================================================
 * Host Sky + Cloud Resource Manager (Owned by SierraGpuScene)
 * ============================================================================ */

struct SSkyCloudResources {
    /* Sky device buffers */
    SSkyNodeGpu*    d_grid        = nullptr;
    SViewColumnGpu* d_sky_view    = nullptr;
    SViewColumnGpu* d_sensor_view = nullptr;
    SViewColumnGpu* d_below_view  = nullptr;

    /* Cloud device textures & macro buffers */
    cudaArray_t         arr_shape  = nullptr;
    cudaArray_t         arr_detail = nullptr;
    cudaArray_t         arr_curl   = nullptr;
    cudaArray_t         arr_inner  = nullptr;
    cudaArray_t         arr_outer  = nullptr;
    cudaArray_t         arr_cirrus = nullptr;
    cudaTextureObject_t tex_shape  = 0;
    cudaTextureObject_t tex_detail = 0;
    cudaTextureObject_t tex_curl   = 0;
    cudaTextureObject_t tex_inner  = 0;
    cudaTextureObject_t tex_outer  = 0;
    cudaTextureObject_t tex_cirrus = 0;
    float2*             d_inner_macro = nullptr;
    float2*             d_outer_macro = nullptr;

    SSkyGpuView view{};
    uint64_t    cache_key = 0;
    bool        valid     = false;

    void destroy() {
        if (tex_shape)  { cudaDestroyTextureObject(tex_shape);  tex_shape = 0; }
        if (tex_detail) { cudaDestroyTextureObject(tex_detail); tex_detail = 0; }
        if (tex_curl)   { cudaDestroyTextureObject(tex_curl);   tex_curl = 0; }
        if (tex_inner)  { cudaDestroyTextureObject(tex_inner);  tex_inner = 0; }
        if (tex_outer)  { cudaDestroyTextureObject(tex_outer);  tex_outer = 0; }
        if (tex_cirrus) { cudaDestroyTextureObject(tex_cirrus); tex_cirrus = 0; }
        if (arr_shape)  { cudaFreeArray(arr_shape);  arr_shape = nullptr; }
        if (arr_detail) { cudaFreeArray(arr_detail); arr_detail = nullptr; }
        if (arr_curl)   { cudaFreeArray(arr_curl);   arr_curl = nullptr; }
        if (arr_inner)  { cudaFreeArray(arr_inner);  arr_inner = nullptr; }
        if (arr_outer)  { cudaFreeArray(arr_outer);  arr_outer = nullptr; }
        if (arr_cirrus) { cudaFreeArray(arr_cirrus); arr_cirrus = nullptr; }
        cudaFree(d_inner_macro); d_inner_macro = nullptr;
        cudaFree(d_outer_macro); d_outer_macro = nullptr;
        cudaFree(d_grid);        d_grid = nullptr;
        cudaFree(d_sky_view);    d_sky_view = nullptr;
        cudaFree(d_sensor_view); d_sensor_view = nullptr;
        cudaFree(d_below_view);  d_below_view = nullptr;
        view = SSkyGpuView{};
        cache_key = 0;
        valid = false;
    }

    ~SSkyCloudResources() { destroy(); }
};

/* Host-side parallel_for helper matching src/render/parallel.hpp */
template <class Fn>
inline void host_parallel_for(int count, int threads, Fn&& fn) {
    if (count <= 0) return;
    if (threads <= 0) threads = (int)std::max(1u, std::thread::hardware_concurrency());
    if (threads > count) threads = count;
    if (threads <= 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve((size_t)threads);
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

/* Exact host builder of Sky::Transport + GPU CloudState -> SSkyCloudResources */
inline bool build_sky_and_clouds(
    SSkyCloudResources& res,
    const BigskySierraRenderParams& params,
    float scene_bounds_max_z,
    bool scene_bounds_valid)
{
    res.destroy();

    const BigskySierraAtmoSpec& p = params.atmo;
    constexpr double kEarth = 6371000.0;
    constexpr float kTopAsl = 80000.0f;
    constexpr int kBands = 12;
    constexpr int kTransAngles = 128;
    constexpr int kMsAngles = 32;
    constexpr int kRings = 16;

    float el = deg_to_rad(params.sun_elevation_deg);
    float az = deg_to_rad(params.sun_azimuth_deg);
    SVec3 sun{cosf(el) * cosf(az), cosf(el) * sinf(az), sinf(el)};
    SBasis sun_frame = SBasis::from_normal(sun);
    float s_ang = sinf(0.5f * deg_to_rad(clampf(params.sun_angular_radius_deg, 0.001f, 89.0f)));
    float cone = 2.0f * s_ang * s_ang;
    float pdf = 1.0f / (kTwoPi * cone);
    SLight source{p.legacy_turbidity ? SVec3{5.8f, 5.75f, 5.6f} : SVec3(5.75f), 4.35f};

    SVec3d anchor{params.anchor[0], params.anchor[1], params.anchor[2] - p.datum_z_m};
    double radius = kEarth + (double)p.site_elevation_m;
    float top = kTopAsl - p.site_elevation_m;
    float sensor_z = fminf(top, (float)(params.sensor_altitude_m - (double)p.site_elevation_m));
    if (params.sensor_altitude_m <= 0.0) sensor_z = 0.0f;

    auto pressure = [](double altitude) -> double {
        constexpr double base[7]   = {0, 11000, 20000, 32000, 47000, 51000, 71000};
        constexpr double kelvin[7] = {288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65};
        constexpr double pascal[7] = {101325, 22632.06, 5474.889, 868.0187, 110.9063, 66.93887, 3.95642};
        constexpr double lapse[7]  = {-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002};
        constexpr double g_over_r  = 9.80665 / 287.05287;
        double h = altitude * 6356766.0 / (6356766.0 + altitude);
        int i = 0;
        while (i < 6 && h >= base[i + 1]) ++i;
        double dh = (h - base[i]) / kelvin[i];
        return (pascal[i] / 101325.0) * (lapse[i] != 0.0 ? pow(1.0 + lapse[i] * dh, -g_over_r / lapse[i])
                                                         : exp(-g_over_r * dh));
    };

    auto rayleigh_depth = [](float nm) -> float {
        float x = nm * nm * 1e-6f;
        return 0.0021520f * (1.0455996f - 341.29061f / x - 0.90230850f * x) /
               (1.0f + 0.0027059889f / x - 85.968563f * x);
    };

    constexpr float kOzone[12] = {
        0.0121f, 0.1369f, 0.6475f, 2.0810f, 4.0933f, 4.8436f,
        3.1201f, 1.4471f, 0.5815f, 0.2592f, 0.0963f, 0.0203f
    };

    auto water_depth = [](float pwv) -> SSpectrum12 {
        SSpectrum12 t(0.0f);
        constexpr float a[7] = {0.00590f, 0.0f, 0.00178f, 0.03717f, 0.01014f, 0.03549f, 0.20519f};
        constexpr float b[7] = {0.69f, 1.0f, 0.84f, 0.56f, 0.58f, 0.54f, 0.50f};
        for (int i = 5; i < kBands; ++i) t.v[i] = a[i - 5] * powf(pwv, b[i - 5]);
        return t;
    };

    auto gaussian_column = [](double a, double b, double center, double sigma) -> double {
        double scale = 1.0 / (sqrt(2.0) * sigma);
        return 0.5 * (erf((b - center) * scale) - erf((a - center) * scale));
    };

    auto capped_column = [](double z, double height, double width) -> double {
        double t = (z - height + width) / (2.0 * width);
        if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
        double m = z < (height - width) ? z : (height - width);
        return m + 2.0 * width * (t - t * t * t * (1.0 - 0.5 * t));
    };

    struct HostMedium {
        SSpectrum12 extinction, rayleigh, aerosol, lofted;
    };

    auto eval_medium = [&](double a, double b) -> HostMedium {
        double h = (double)p.site_elevation_m;
        auto exponential = [&](double sc) { return exp(-a / sc) - exp(-b / sc); };
        double dr = pressure(h + a) - pressure(h + b);
        double o3 = gaussian_column(h + a, h + b, 24000.0, 6370.0) * (double)p.ozone_du * 2.687e-5;
        SSpectrum12 water = water_depth(p.pwv_g_cm2);
        double cap = (double)p.pbl_height_m;
        double pbl = (capped_column(b, cap, cap * 0.12) - capped_column(a, cap, cap * 0.12)) / cap;
        double background = (double)p.tropo_aod_550 * exponential((double)p.tropo_scale_height_m)
                          + (double)p.strato_aod_550 * gaussian_column(h + a, h + b, 20000.0, 3200.0);
        double half = 0.5 * (double)p.lofted_thickness_m;
        double base = fmax(0.0, (double)p.lofted_altitude_m - half);
        double top_l = (double)p.lofted_altitude_m + half;
        double slab = fmax(0.0, fmin(b, top_l) - fmax(a, base)) / (top_l - base);
        HostMedium m;
        for (int i = 0; i < kBands; ++i) {
            float nm = SSpectrum12::wavelength_nm(i);
            double r = dr * (double)rayleigh_depth(nm);
            double gas = o3 * (double)kOzone[i] + (double)water.v[i] * exponential(2100.0);
            double aerosol = (pbl * (double)p.pbl_aod_550 + background) * pow((double)nm / 550.0, (double)-p.angstrom_alpha);
            double lofted = slab * (double)p.lofted_aod_550 * pow((double)nm / 550.0, (double)-p.lofted_angstrom);
            auto albedo = [&](float w) -> float {
                if (w == 0.0f || w == 1.0f || p.ssa_spectral_slope == 0.0f) return w;
                float exponent = -0.55f * p.ssa_spectral_slope / (w * (1.0f - w));
                return w / (w + (1.0f - w) * powf(nm / 550.0f, exponent));
            };
            float ssa = albedo(p.ssa_550);
            if (p.legacy_turbidity) {
                float beta = rayleigh_depth(nm) / 0.008f;
                float ratio = powf(nm / 600.0f, -0.8f);
                if (i == 1)  { beta = 33.1f; ratio = 1.26f; }
                if (i == 4)  { beta = 13.5f; ratio = 1.12f; }
                if (i == 5)  { beta = 5.8f;  ratio = 1.0f; }
                if (i == 10) { beta = 1.8f;  ratio = 0.75f; }
                r = (double)beta * 0.008 * exponential(8000.0);
                aerosol = (double)ratio * 0.0192 * (double)fmaxf(0.0f, params.turbidity - 1.0f) * exponential(1200.0);
                ssa = 0.9f;
                gas = lofted = 0.0;
            }
            double inv_dz = 1.0 / (b - a);
            m.extinction.v[i] = (float)((r + gas + aerosol + lofted) * inv_dz);
            m.rayleigh.v[i]   = (float)(r * inv_dz);
            m.aerosol.v[i]    = (float)((double)ssa * aerosol * inv_dz);
            m.lofted.v[i]     = (float)((double)albedo(p.lofted_ssa_550) * lofted * inv_dz);
        }
        return m;
    };

    auto mix_spec = [](const SSpectrum12& a, const SSpectrum12& b, float t) -> SSpectrum12 {
        SSpectrum12 s;
        for (int i = 0; i < kBands; ++i) s.v[i] = lerpf(a.v[i], b.v[i], t);
        return s;
    };

    auto project_spec = [&](const SSpectrum12& s) -> SLight {
        SVec3 rgb = p.legacy_turbidity ? SVec3{s.v[5], s.v[4], s.v[1]} : s.to_linear_srgb();
        return {rgb, s.nir_850nm()};
    };
    auto illuminate_spec = [&](const SSpectrum12& s) -> SLight {
        return project_spec(s) * source;
    };

    struct HostNode {
        float z, horizon;
        HostMedium above;
        SSpectrum12 transmission[kTransAngles + 1];
        SSpectrum12 ms[kMsAngles + 1];
        SSpectrum12 sunlight, diffuse;
        SLight direct;

        SSpectrum12 to_sun(float mu) const {
            if (mu < horizon) return SSpectrum12(0.0f);
            float u = sqrtf(saturate((mu - horizon) / (1.0f - horizon)));
            float t = u * (float)kTransAngles;
            int i = std::min((int)t, kTransAngles - 1);
            float f = t - (float)i;
            SSpectrum12 s;
            for (int b = 0; b < kBands; ++b) s.v[b] = lerpf(transmission[i].v[b], transmission[i + 1].v[b], f);
            return s;
        }
        SSpectrum12 multiple(float mu) const {
            if (mu < -0.25f) return SSpectrum12(0.0f);
            float u = mu < 0.0f ? 10.0f - 20.0f * sqrtf(-mu)
                                : 10.0f + (float)(kMsAngles - 10) * sqrtf(saturate(mu));
            if (u < 0.0f) u = 0.0f;
            int i = std::min((int)u, kMsAngles - 1);
            float f = u - (float)i;
            SSpectrum12 s;
            for (int b = 0; b < kBands; ++b) s.v[b] = lerpf(ms[i].v[b], ms[i + 1].v[b], f);
            return s;
        }
    };

    /* 1. Build altitude grid */
    std::vector<float> heights{0.0f, top};
    auto add_h = [&](float z) { if (z > 0.0f && z < top) heights.push_back(z); };
    for (int j = 1; j < 64; ++j) add_h(top * (float)(j * j) / (64.0f * 64.0f));
    for (float f : {0.88f, 0.94f, 1.0f, 1.06f, 1.12f}) add_h(p.pbl_height_m * f);
    if (p.lofted_aod_550 > 0.0f) {
        for (int i = -4; i <= 4; ++i) add_h(p.lofted_altitude_m + p.lofted_thickness_m * (float)i / 8.0f);
    }
    if (p.fog_extinction_550 > 0.0f) add_h(p.fog_top_z_m);
    if (params.sensor_altitude_m > 0.0) add_h(sensor_z);
    std::sort(heights.begin(), heights.end());
    heights.erase(std::unique(heights.begin(), heights.end()), heights.end());

    std::vector<HostNode> grid(heights.size());
    for (size_t i = 0; i < grid.size(); ++i) {
        grid[i].z = heights[i];
        double r = radius + (double)grid[i].z;
        grid[i].horizon = (float)(-sqrt((double)grid[i].z * (r + radius)) / r);
        if (i + 1 < grid.size()) grid[i].above = eval_medium((double)grid[i].z, (double)heights[i + 1]);
    }

    auto height_of = [&](float z) -> std::pair<int, float> {
        auto it = std::upper_bound(grid.begin(), grid.end(), z,
                                   [](float h, const HostNode& n) { return h < n.z; });
        int i = std::clamp((int)(it - grid.begin()) - 1, 0, (int)grid.size() - 2);
        return {i, saturate((z - grid[i].z) / (grid[i + 1].z - grid[i].z))};
    };

    auto march = [&](int start, double mu, auto&& step) -> double {
        double r = radius + (double)grid[start].z;
        double x = r * mu, begin = x;
        double impact2 = r * r - x * x;
        int j = start;
        while (x < 0.0 && j > 0) {
            double lower = radius + (double)grid[j - 1].z;
            double d = lower * lower - impact2;
            if (j == 1 && mu >= (double)grid[start].horizon) d = -1.0;
            if (d < 0.0) {
                step(j - 1, (float)(-2.0 * x), -begin);
                x = -x;
                break;
            }
            double y = -sqrt(d);
            step(--j, (float)(y - x), 0.5 * (x + y) - begin);
            x = y;
        }
        if (x < 0.0) return x - begin;
        for (; j + 1 < (int)grid.size(); ++j) {
            double upper = radius + (double)grid[j + 1].z;
            double y = sqrt(upper * upper - impact2);
            step(j, (float)(y - x), 0.5 * (x + y) - begin);
            x = y;
        }
        return -1.0;
    };

    int n_nodes = (int)grid.size();
    int threads = (int)std::max(1u, std::thread::hardware_concurrency());

    /* 2. Build transmission tables */
    host_parallel_for(n_nodes, threads, [&](int i) {
        auto& n = grid[i];
        for (int j = 0; j <= kTransAngles; ++j) {
            double u = (double)j / (double)kTransAngles;
            double mu = (double)n.horizon + (1.0 - (double)n.horizon) * u * u;
            SSpectrum12 depth(0.0f);
            march(i, mu, [&](int k, float ds, double) {
                for (int b = 0; b < kBands; ++b) depth.v[b] += ds * grid[k].above.extinction.v[b];
            });
            for (int b = 0; b < kBands; ++b) n.transmission[j].v[b] = expf(-depth.v[b]);
        }
        n.sunlight = n.to_sun(sun.z);
        n.direct = illuminate_spec(n.sunlight) * params.sun_intensity;
    });

    /* 3. Build Hillaire multiple scattering tables */
    auto solar_cosine = [](int j) -> float {
        float u = ((float)j - 10.0f) / (float)(j < 10 ? 10 : kMsAngles - 10);
        return u * fabsf(u) * (u < 0.0f ? 0.25f : 1.0f);
    };
    host_parallel_for(n_nodes * (kMsAngles + 1), threads, [&](int idx) {
        int i = idx / (kMsAngles + 1);
        int j = idx % (kMsAngles + 1);
        float mu_s = solar_cosine(j);
        SSpectrum12 second(0.0f), retained(0.0f);
        double r = radius + (double)grid[i].z;
        for (int a = 0; a < kRings; ++a) {
            float mu = (2.0f * (float)a + 1.0f) / (float)kRings - 1.0f;
            float radial = sqrtf(fmaxf(0.0f, (1.0f - mu * mu) * (1.0f - mu_s * mu_s)));
            SVec3 ph{};
            constexpr int kAz = 24;
            for (int k = 0; k < kAz; ++k) {
                ph += atmo_phase(p, mu * mu_s + radial * cosf(kTwoPi * ((float)k + 0.5f) / (float)kAz));
            }
            ph *= (1.0f / (float)kAz);
            SSpectrum12 throughput(1.0f);
            auto cosine_fn = [&](double dist, double z) -> float {
                return (float)((double)mu_s * (r + dist * (double)mu) / (radius + z));
            };
            double ground = march(i, (double)mu, [&](int k, float ds, double midpoint) {
                const auto& m = grid[k].above;
                float local = cosine_fn(midpoint, 0.5 * ((double)grid[k].z + (double)grid[k + 1].z));
                SSpectrum12 solar = mix_spec(grid[k].to_sun(local), grid[k + 1].to_sun(local), 0.5f);
                for (int b = 0; b < kBands; ++b) {
                    float tr_s;
                    float w = throughput.v[b] * atmo_path_length(m.extinction.v[b], ds, tr_s);
                    float rs = m.rayleigh.v[b], as = m.aerosol.v[b], ls = m.lofted.v[b];
                    second.v[b] += w * solar.v[b] * (rs * ph.x + as * ph.y + ls * ph.z);
                    retained.v[b] += w * (rs + as + ls);
                    throughput.v[b] *= tr_s;
                }
            });
            if (ground >= 0.0) {
                float cosine_s = fmaxf(0.0f, cosine_fn(ground, 0.0));
                SSpectrum12 solar = grid.front().to_sun(cosine_s);
                for (int b = 0; b < kBands; ++b) {
                    float w = throughput.v[b] * p.surface_albedo[b];
                    second.v[b] += w * solar.v[b] * cosine_s * kInvPi;
                    retained.v[b] += w;
                }
            }
        }
        for (int b = 0; b < kBands; ++b) {
            grid[i].ms[j].v[b] = second.v[b] / fmaxf(0.001f * (float)kRings, (float)kRings - retained.v[b]);
        }
    });
    for (auto& node : grid) node.diffuse = node.multiple(sun.z);

    /* 4. Build sky / sensor / below_cloud view LUTs */
    auto build_column = [&](SViewColumnGpu* out, int start, float mu, float alignment,
                            bool upward, double limit_z = -1.0) {
        if (!upward && limit_z > 0.0 && (double)grid[start].z >= limit_z) {
            *out = SViewColumnGpu{};
            out->transmission = SLight(1.0f);
            return;
        }
        SSpectrum12 trans(1.0f);
        int first = upward ? n_nodes - 2 : start;
        while (upward && first >= start && grid[first].z >= sensor_z) --first;
        double base = radius + (double)grid[start].z;
        double impact2 = base * base * (1.0 - (double)mu * (double)mu);
        auto dist_fn = [&](int i) -> double {
            if (i == start) return 0.0;
            double r = radius + (double)grid[i].z;
            return sqrt(r * r - impact2) - base * (double)mu;
        };
        double t = (first < start || !upward) ? 0.0 : dist_fn(first + 1);
        int j = first;
        SSpectrum12 ray(0.0f), aerosol(0.0f), lofted(0.0f), ms(0.0f);
        while (j >= start && j + 1 < n_nodes) {
            const auto& lo = grid[j];
            const auto& hi = grid[j + 1];
            if (!upward && limit_z > 0.0 && (double)lo.z >= limit_z) break;
            bool clamp_top = !upward && limit_z > 0.0 && (double)hi.z > limit_z;
            double upper_z = clamp_top ? limit_z : (double)hi.z;
            double end = clamp_top
                ? fmax(t, sqrt((radius + upper_z) * (radius + upper_z) - impact2) - base * (double)mu)
                : dist_fn(upward ? j : j + 1);
            float ds = (float)fabs(end - t);
            float local = (float)((base * (double)sun.z + 0.5 * (t + end) * (double)alignment) /
                                  (radius + 0.5 * ((double)lo.z + upper_z)));
            float mid_frac = clamp_top ? (float)(0.5 * (upper_z - (double)lo.z) / fmax(1e-3, (double)(hi.z - lo.z))) : 0.5f;
            SSpectrum12 solar = mix_spec(lo.to_sun(local), hi.to_sun(local), mid_frac);
            SSpectrum12 diff = mix_spec(lo.multiple(local), hi.multiple(local), mid_frac);
            const auto& m = lo.above;
            for (int b = 0; b < kBands; ++b) {
                float atten;
                float w = trans.v[b] * atmo_path_length(m.extinction.v[b], ds, atten);
                float direct = w * solar.v[b];
                ray.v[b] += direct * m.rayleigh.v[b];
                aerosol.v[b] += direct * m.aerosol.v[b];
                lofted.v[b] += direct * m.lofted.v[b];
                ms.v[b] += w * diff.v[b] * (m.rayleigh.v[b] + m.aerosol.v[b] + m.lofted.v[b]);
                trans.v[b] *= atten;
            }
            if (clamp_top) break;
            j += upward ? -1 : 1;
            t = end;
        }
        out->rayleigh = illuminate_spec(ray) * params.sky_intensity;
        out->aerosol  = illuminate_spec(aerosol) * params.sky_intensity;
        out->lofted   = illuminate_spec(lofted) * params.sky_intensity;
        out->multiple = illuminate_spec(ms) * params.sky_intensity;
        SLight tr = project_spec(trans);
        out->transmission = {clamp(tr.rgb, 0.0f, 1.0f), tr.nir};
    };

    struct HostView {
        int angles = 0, azimuths = 1, rows = 0;
        std::vector<SViewColumnGpu> data;
        int offset(int h, int a, int az) const { return ((h * (angles + 1) + a) * azimuths + az); }
    };

    auto build_view = [&](HostView& view, bool upward, SVec3 eye, int rows, double limit_z = -1.0) {
        view.rows = rows;
        view.data.resize((size_t)rows * (size_t)(view.angles + 1) * (size_t)view.azimuths);
        int total = rows * (view.angles + 1) * view.azimuths;
        host_parallel_for(total, threads, [&](int index) {
            int az_i = index % view.azimuths;
            int i = index / view.azimuths / (view.angles + 1);
            int j = index / view.azimuths % (view.angles + 1);
            float u = view.angles ? (float)j / (float)view.angles : 0.0f;
            float mu = view.angles ? u * u : saturate(eye.z);
            float alignment = upward ? dot(eye, sun) : mu * sun.z;
            if (view.azimuths > 1) {
                alignment += sqrtf(fmaxf(0.0f, (1.0f - mu * mu) * (1.0f - sun.z * sun.z))) *
                             (2.0f * (float)az_i / (float)(view.azimuths - 1) - 1.0f);
            }
            build_column(&view.data[(size_t)view.offset(i, j, az_i)], i, mu, alignment, upward, limit_z);
        });
    };

    float z_max = (float)anchor.z + fmaxf(0.0f, scene_bounds_valid ? scene_bounds_max_z : 0.0f);
    if (params.sensor_altitude_m <= 0.0) z_max = fmaxf(z_max, (float)(params.cam_pos[2] - p.datum_z_m));
    if (p.fog_extinction_550 > 0.0f) z_max = fmaxf(z_max, p.fog_top_z_m);
    int rows = std::min(n_nodes, height_of(z_max).first + 2);
    if (rows < 2) rows = std::min(2, n_nodes);

    HostView sky_v, sensor_v, below_v;
    sky_v.angles = 96;
    sky_v.azimuths = (sun.z < 0.22f) ? 9 : 1;
    build_view(sky_v, false, SVec3{}, rows);

    if (params.sensor_altitude_m > 0.0) {
        bool ortho = (params.flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC) != 0u;
        sensor_v.angles = ortho ? 0 : 64;
        sensor_v.azimuths = 1;
        SVec3d eye_d = normalize(SVec3d{
            params.cam_pos[0] - params.cam_look[0],
            params.cam_pos[1] - params.cam_look[1],
            params.cam_pos[2] - params.cam_look[2]
        });
        build_view(sensor_v, true, eye_d.to_float(), rows);
    }

    /* 5. Upload Sky tables to GPU */
    std::vector<SSkyNodeGpu> gpu_nodes((size_t)n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        gpu_nodes[i].z = grid[i].z;
        gpu_nodes[i].horizon = grid[i].horizon;
        for (int b = 0; b < 12; ++b) {
            gpu_nodes[i].ext[b]      = grid[i].above.extinction.v[b];
            gpu_nodes[i].ray[b]      = grid[i].above.rayleigh.v[b];
            gpu_nodes[i].aer[b]      = grid[i].above.aerosol.v[b];
            gpu_nodes[i].lft[b]      = grid[i].above.lofted.v[b];
            gpu_nodes[i].sunlight[b] = grid[i].sunlight.v[b];
            gpu_nodes[i].diffuse[b]  = grid[i].diffuse.v[b];
        }
        gpu_nodes[i].direct = grid[i].direct;
    }

    if (cudaMalloc(&res.d_grid, gpu_nodes.size() * sizeof(SSkyNodeGpu)) != cudaSuccess ||
        cudaMemcpy(res.d_grid, gpu_nodes.data(), gpu_nodes.size() * sizeof(SSkyNodeGpu), cudaMemcpyHostToDevice) != cudaSuccess) {
        res.destroy();
        return false;
    }
    if (cudaMalloc(&res.d_sky_view, sky_v.data.size() * sizeof(SViewColumnGpu)) != cudaSuccess ||
        cudaMemcpy(res.d_sky_view, sky_v.data.data(), sky_v.data.size() * sizeof(SViewColumnGpu), cudaMemcpyHostToDevice) != cudaSuccess) {
        res.destroy();
        return false;
    }
    if (!sensor_v.data.empty()) {
        if (cudaMalloc(&res.d_sensor_view, sensor_v.data.size() * sizeof(SViewColumnGpu)) != cudaSuccess ||
            cudaMemcpy(res.d_sensor_view, sensor_v.data.data(), sensor_v.data.size() * sizeof(SViewColumnGpu), cudaMemcpyHostToDevice) != cudaSuccess) {
            res.destroy();
            return false;
        }
    }

    /* Fill SSkyGpuView */
    SSkyGpuView& sv = res.view;
    sv.p = p;
    sv.anchor = anchor;
    sv.sun = sun;
    sv.sun_frame = sun_frame;
    sv.cone = cone;
    sv.pdf = pdf;
    sv.source = source;
    sv.sky_scale = params.sky_intensity;
    sv.haze_density = params.haze_density;
    sv.top = top;
    sv.sensor_z = sensor_z;
    sv.below_cloud_z = 0.0f;
    sv.grid = res.d_grid;
    sv.grid_count = n_nodes;
    sv.sky = {res.d_sky_view, sky_v.angles, sky_v.azimuths, sky_v.rows};
    sv.sensor = {res.d_sensor_view, sensor_v.angles, sensor_v.azimuths, sensor_v.rows};
    sv.below_cloud = {nullptr, 0, 1, 0};
    sv.has_clouds = 0;

    /* LegacyDefault ambient air sample */
    if (p.legacy_turbidity && !atmo_has_clouds(p)) {
        SVec3 d_air = normalize(SVec3{-sun.y, sun.x, 0.08f});
        float mu = saturate(d_air.z);
        auto hi_p = height_of((float)anchor.z);
        int hi_i = hi_p.first;
        float hi_f = hi_p.second;
        if (hi_i + 1 >= sky_v.rows) { hi_i = sky_v.rows - 2; hi_f = 1.0f; }
        float at = sqrtf(mu) * (float)sky_v.angles;
        int a_i = std::min((int)at, sky_v.angles - 1);
        float a_f = at - (float)a_i;
        int az_i = 0;
        float az_f = 0.0f;
        if (sky_v.azimuths > 1) {
            float hor = sqrtf(fmaxf(1e-12f, (1.0f - mu * mu) * (1.0f - sun.z * sun.z)));
            float cos_az = (dot(d_air, sun) - mu * sun.z) / hor;
            float azt = saturate(0.5f + 0.5f * cos_az) * (float)(sky_v.azimuths - 1);
            az_i = std::min((int)azt, sky_v.azimuths - 2);
            az_f = azt - (float)az_i;
        }
        SVec3 ph = atmo_phase(p, dot(d_air, sun));
        SLight path{};
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x <= 1; ++x)
                for (int k = 0; k <= (sky_v.azimuths > 1 ? 1 : 0); ++k) {
                    float w = (y ? hi_f : 1.0f - hi_f) * (x ? a_f : 1.0f - a_f) * (k ? az_f : 1.0f - az_f);
                    path += sky_v.data[(size_t)sky_v.offset(hi_i + y, a_i + x, az_i + k)].radiance(ph) * w;
                }
        sv.air = SLight{vmax(path.rgb, SVec3(0.0f)), path.nir} * lerpf(0.42f, 1.0f, smoothstep(-0.09f, 0.02f, d_air.z));
    }

    /* 6. Build Perlin-Worley Volumetric Clouds on GPU (if enabled!) */
    if (atmo_has_clouds(p)) {
        bool has_cum = (p.cumulus_coverage > 0.0f && p.cumulus_od > 0.0f);
        bool has_cir = (p.cirrus_coverage > 0.0f && p.cirrus_od > 0.0f);
        float cum_base = p.cumulus_altitude_m > 0.0f ? p.cumulus_altitude_m : 1600.0f;
        float cum_thick = p.cumulus_thickness_m > 0.0f ? p.cumulus_thickness_m : fmaxf(450.0f, 3.2f * p.cumulus_scale_m);
        float below_z = has_cum ? cum_base : fmaxf(0.0f, p.cirrus_altitude_m - 250.0f);
        sv.below_cloud_z = below_z;
        if (below_z > 0.0f) {
            below_v.angles = sky_v.angles;
            below_v.azimuths = sky_v.azimuths;
            build_view(below_v, false, SVec3{}, rows, (double)below_z);
            if (cudaMalloc(&res.d_below_view, below_v.data.size() * sizeof(SViewColumnGpu)) != cudaSuccess ||
                cudaMemcpy(res.d_below_view, below_v.data.data(), below_v.data.size() * sizeof(SViewColumnGpu), cudaMemcpyHostToDevice) != cudaSuccess) {
                res.destroy();
                return false;
            }
            sv.below_cloud = {res.d_below_view, below_v.angles, below_v.azimuths, below_v.rows};
        }

        /* Sun and hemispherical-mean sky fill at cloud altitude (exact atmosphere.cpp:621-642) */
        float mid_cloud_z = has_cum ? (cum_base + 0.45f * cum_thick) : p.cirrus_altitude_m;
        auto hm = height_of(mid_cloud_z);
        SLight sun_at_cloud = grid[hm.first].direct * (1.0f - hm.second) + grid[hm.first + 1].direct * hm.second;
        sun_at_cloud.rgb = vmax(sun_at_cloud.rgb, SVec3(0.0f));

        auto hc = height_of(below_z);
        SLight sky_at_cloud{};
        constexpr int kHemiSamples = 32;
        for (int k = 0; k < kHemiSamples; ++k) {
            float mu = ((float)k + 0.5f) / (float)kHemiSamples;
            float sin_t = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
            float phi = (float)k * 2.39996323f;
            SVec3 d{sin_t * cosf(phi), sin_t * sinf(phi), mu};
            float align = dot(d, sun);
            SVec3 ph = atmo_phase(p, align);
            SViewColumnGpu c0, c1;
            build_column(&c0, hc.first, mu, align, false);
            build_column(&c1, hc.first + 1, mu, align, false);
            SLight r = c0.radiance(ph) * (1.0f - hc.second) + c1.radiance(ph) * hc.second;
            sky_at_cloud += SLight{vmax(r.rgb, SVec3(0.0f)), fmaxf(0.0f, r.nir)} * (1.0f / (float)kHemiSamples);
        }

        /* Initialize CloudState parameters (exact science_plugin.cpp:250-303) */
        SCloudGpuView& cv = sv.clouds;
        cv = SCloudGpuView{};
        cv.sun = normalize(sun);
        cv.sun_rgb = sun_at_cloud.rgb;
        cv.sun_nir = sun_at_cloud.nir;
        cv.sky_rgb = sky_at_cloud.rgb;
        cv.sky_nir = sky_at_cloud.nir;
        cv.earth_r  = 6371000.0 + (double)p.site_elevation_m;
        cv.inv_2r   = 1.0 / (2.0 * cv.earth_r);
        cv.inv_2r_f = (float)cv.inv_2r;

        SRng crng(SSeed::from_u64(p.cloud_seed).child("clouds_v2"));
        float ox = crng.range(-1800.0f, 1800.0f);
        float oy = crng.range(-1800.0f, 1800.0f);
        float wind_angle = crng.range(0.0f, kTwoPi);
        float cirrus_veer = crng.range(0.45f, 1.15f);
        if (hypotf(p.cloud_wind_x_m, p.cloud_wind_y_m) > 1e-2f) {
            wind_angle = atan2f(p.cloud_wind_y_m, p.cloud_wind_x_m);
        }
        cv.wind_axis = {cosf(wind_angle), sinf(wind_angle)};
        cv.wind_perp = {-cv.wind_axis.y, cv.wind_axis.x};
        cv.cirrus_axis = {cosf(wind_angle + cirrus_veer), sinf(wind_angle + cirrus_veer)};
        cv.cirrus_perp = {-cv.cirrus_axis.y, cv.cirrus_axis.x};
        cv.offset = {p.cloud_wind_x_m + (float)anchor.x + ox, p.cloud_wind_y_m + (float)anchor.y + oy};

        cv.has_cumulus = has_cum ? 1 : 0;
        cv.has_cirrus  = has_cir ? 1 : 0;
        cv.base_z      = cum_base;
        cv.thick       = cum_thick;
        cv.top_z       = cum_base + cum_thick;
        cv.inv_thick   = 1.0f / fmaxf(100.0f, cum_thick);
        cv.scale       = fmaxf(100.0f, p.cumulus_scale_m);

        float shape_period  = cv.scale * 2.9f;
        cv.detail_period    = cv.scale * 0.68f;
        float fine_period   = cv.scale * 0.28f;
        float curl_period   = cv.scale * 1.25f;
        cv.inv_shape_period  = 1.0f / shape_period;
        cv.inv_detail_period = 1.0f / cv.detail_period;
        cv.inv_fine_period   = 1.0f / fine_period;
        cv.inv_curl_period   = 1.0f / curl_period;
        cv.shear_strength    = 0.11f;
        cv.max_sigma         = has_cum ? ((p.cumulus_od / fmaxf(100.0f, cum_thick)) * 2.5f) : 0.0f;

        cv.cirrus_z     = p.cirrus_altitude_m;
        cv.cirrus_thick = 550.0f;
        cv.cirrus_scale = fmaxf(900.0f, p.cirrus_scale_m * 1.7f);
        cv.cirrus_th    = 1.0f - clampf(p.cirrus_coverage, 0.0f, 0.98f);
        cv.cirrus_od    = p.cirrus_od;
        cv.cloud_seed   = p.cloud_seed;

        cv.seed_syn   = splitmix64(p.cloud_seed ^ 0x41c64e6d27d4eb2fULL);
        cv.seed_w0    = splitmix64(p.cloud_seed ^ 0x9e3779b97f4a7c15ULL);
        cv.seed_w1    = splitmix64(p.cloud_seed ^ 0xbf58476d1ce4e5b9ULL);
        cv.seed_w2    = splitmix64(p.cloud_seed ^ 0x94d049bb133111ebULL);
        cv.seed_warp  = splitmix64(p.cloud_seed ^ 0x2545f4914f6cdd1dULL);
        cv.seed_tower = splitmix64(p.cloud_seed ^ 0xd6e8feb86659fd93ULL);
        cv.seed_c0    = splitmix64(p.cloud_seed ^ 0x51a7c391a3b4c5d7ULL);
        cv.seed_c1    = splitmix64(p.cloud_seed ^ 0x369dea0f31a53f85ULL);
        cv.seed_c2    = splitmix64(p.cloud_seed ^ 0x6c8e9cf570932bd5ULL);

        float mean_sun = 1.0f, mean_tau = 0.0f;

        if (has_cum) {
            constexpr int SN = SCloudGpuView::SN;
            constexpr int DN = SCloudGpuView::DN;
            constexpr int CN = SCloudGpuView::CN;
            constexpr int WN = SCloudGpuView::WN;
            constexpr int WM = SCloudGpuView::WM;

            auto make_tex3d_f1 = [](const float* d_src, int N, cudaArray_t& arr, cudaTextureObject_t& tex) -> bool {
                cudaChannelFormatDesc ch = cudaCreateChannelDesc<float>();
                cudaExtent ext = make_cudaExtent(N, N, N);
                if (cudaMalloc3DArray(&arr, &ch, ext) != cudaSuccess) return false;
                cudaMemcpy3DParms cp{};
                cp.srcPtr = make_cudaPitchedPtr((void*)d_src, (size_t)N * sizeof(float), N, N);
                cp.dstArray = arr;
                cp.extent = ext;
                cp.kind = cudaMemcpyDeviceToDevice;
                if (cudaMemcpy3D(&cp) != cudaSuccess) return false;
                cudaResourceDesc rdesc{};
                rdesc.resType = cudaResourceTypeArray;
                rdesc.res.array.array = arr;
                cudaTextureDesc tdesc{};
                tdesc.addressMode[0] = cudaAddressModeWrap;
                tdesc.addressMode[1] = cudaAddressModeWrap;
                tdesc.addressMode[2] = cudaAddressModeWrap;
                tdesc.filterMode = cudaFilterModeLinear;
                tdesc.readMode = cudaReadModeElementType;
                tdesc.normalizedCoords = 1;
                return cudaCreateTextureObject(&tex, &rdesc, &tdesc, nullptr) == cudaSuccess;
            };

            auto make_tex3d_f4 = [](const float4* d_src, int N, cudaArray_t& arr, cudaTextureObject_t& tex) -> bool {
                cudaChannelFormatDesc ch = cudaCreateChannelDesc<float4>();
                cudaExtent ext = make_cudaExtent(N, N, N);
                if (cudaMalloc3DArray(&arr, &ch, ext) != cudaSuccess) return false;
                cudaMemcpy3DParms cp{};
                cp.srcPtr = make_cudaPitchedPtr((void*)d_src, (size_t)N * sizeof(float4), N, N);
                cp.dstArray = arr;
                cp.extent = ext;
                cp.kind = cudaMemcpyDeviceToDevice;
                if (cudaMemcpy3D(&cp) != cudaSuccess) return false;
                cudaResourceDesc rdesc{};
                rdesc.resType = cudaResourceTypeArray;
                rdesc.res.array.array = arr;
                cudaTextureDesc tdesc{};
                tdesc.addressMode[0] = cudaAddressModeWrap;
                tdesc.addressMode[1] = cudaAddressModeWrap;
                tdesc.addressMode[2] = cudaAddressModeWrap;
                tdesc.filterMode = cudaFilterModeLinear;
                tdesc.readMode = cudaReadModeElementType;
                tdesc.normalizedCoords = 1;
                return cudaCreateTextureObject(&tex, &rdesc, &tdesc, nullptr) == cudaSuccess;
            };

            auto make_tex2d_f2 = [](const float2* d_src, int N, cudaArray_t& arr, cudaTextureObject_t& tex) -> bool {
                cudaChannelFormatDesc ch = cudaCreateChannelDesc<float2>();
                if (cudaMallocArray(&arr, &ch, N, N) != cudaSuccess) return false;
                if (cudaMemcpy2DToArray(arr, 0, 0, d_src, (size_t)N * sizeof(float2),
                                        (size_t)N * sizeof(float2), N, cudaMemcpyDeviceToDevice) != cudaSuccess)
                    return false;
                cudaResourceDesc rdesc{};
                rdesc.resType = cudaResourceTypeArray;
                rdesc.res.array.array = arr;
                cudaTextureDesc tdesc{};
                tdesc.addressMode[0] = cudaAddressModeClamp;
                tdesc.addressMode[1] = cudaAddressModeClamp;
                tdesc.filterMode = cudaFilterModeLinear;
                tdesc.readMode = cudaReadModeElementType;
                tdesc.normalizedCoords = 1;
                return cudaCreateTextureObject(&tex, &rdesc, &tdesc, nullptr) == cudaSuccess;
            };

            /* Build 64^3 shape, 48^3 detail, 32^3 curl on GPU */
            float* d_shape = nullptr;
            float* d_detail = nullptr;
            float4* d_pot = nullptr;
            float4* d_curl = nullptr;
            if (cudaMalloc(&d_shape, (size_t)SN * SN * SN * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_detail, (size_t)DN * DN * DN * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_pot, (size_t)CN * CN * CN * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&d_curl, (size_t)CN * CN * CN * sizeof(float4)) != cudaSuccess) {
                cudaFree(d_shape); cudaFree(d_detail); cudaFree(d_pot); cudaFree(d_curl);
                res.destroy();
                return false;
            }

            build_cloud_shape_kernel<<<(SN * SN * SN + 255) / 256, 256>>>(d_shape, p.cloud_seed);
            build_cloud_detail_kernel<<<(DN * DN * DN + 255) / 256, 256>>>(d_detail, p.cloud_seed);
            build_cloud_curl_pot_kernel<<<(CN * CN * CN + 255) / 256, 256>>>(d_pot, p.cloud_seed);
            build_cloud_curl_fin_kernel<<<(CN * CN * CN + 255) / 256, 256>>>(d_pot, d_curl);

            /* Normalize shape, detail, curl to exact min/max & RMS (tiny copy < 1.5 MB) */
            std::vector<float> h_shape((size_t)SN * SN * SN);
            std::vector<float> h_detail((size_t)DN * DN * DN);
            std::vector<float4> h_curl((size_t)CN * CN * CN);
            cudaMemcpy(h_shape.data(), d_shape, h_shape.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_detail.data(), d_detail, h_detail.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_curl.data(), d_curl, h_curl.size() * sizeof(float4), cudaMemcpyDeviceToHost);

            auto [smin_it, smax_it] = std::minmax_element(h_shape.begin(), h_shape.end());
            float smin = *smin_it, smax = fmaxf(smin + 1e-4f, *smax_it);
            normalize_lut_kernel<<<(SN * SN * SN + 255) / 256, 256>>>(d_shape, SN * SN * SN, smin, 1.0f / (smax - smin));

            auto [dmin_it, dmax_it] = std::minmax_element(h_detail.begin(), h_detail.end());
            float dmin = *dmin_it, dmax = fmaxf(dmin + 1e-4f, *dmax_it);
            normalize_lut_kernel<<<(DN * DN * DN + 255) / 256, 256>>>(d_detail, DN * DN * DN, dmin, 1.0f / (dmax - dmin));

            double rms = 0.0;
            for (const float4& c : h_curl) rms += (double)c.x * c.x + (double)c.y * c.y + (double)c.z * c.z;
            float inv_rms = (float)(1.0 / fmax(1e-5, sqrt(rms / (double)h_curl.size())));
            for (float4& c : h_curl) { c.x *= inv_rms; c.y *= inv_rms; c.z *= inv_rms; }
            cudaMemcpy(d_curl, h_curl.data(), h_curl.size() * sizeof(float4), cudaMemcpyHostToDevice);

            bool ok_tex = make_tex3d_f1(d_shape, SN, res.arr_shape, res.tex_shape) &&
                          make_tex3d_f1(d_detail, DN, res.arr_detail, res.tex_detail) &&
                          make_tex3d_f4(d_curl, CN, res.arr_curl, res.tex_curl);
            cudaFree(d_shape); cudaFree(d_detail); cudaFree(d_pot); cudaFree(d_curl);
            if (!ok_tex) { res.destroy(); return false; }

            /* Build 2-level non-periodic 512x512 weather clipmaps + quantile calibration on GPU */
            float inner_ext = fmaxf(14000.0f, 45.0f * cv.scale);
            float outer_ext = fmaxf(112000.0f, inner_ext * 6.0f);
            cv.inner_half_extent = inner_ext;
            cv.inner_cell_size   = (2.0f * inner_ext) / (float)WN;
            cv.inner_macro_size  = (2.0f * inner_ext) / (float)WM;
            cv.inv_2inner_ext    = 1.0f / (2.0f * inner_ext);
            cv.outer_half_extent = outer_ext;
            cv.outer_cell_size   = (2.0f * outer_ext) / (float)WN;
            cv.outer_macro_size  = (2.0f * outer_ext) / (float)WM;
            cv.inv_2outer_ext    = 1.0f / (2.0f * outer_ext);

            float* d_raw_inner = nullptr;
            float* d_tw_inner  = nullptr;
            float* d_out_stats = nullptr;
            float2* d_inner_tex = nullptr;
            float2* d_outer_tex = nullptr;
            if (cudaMalloc(&d_raw_inner, (size_t)WN * WN * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_tw_inner,  (size_t)WN * WN * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_out_stats, 64 * 64 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_inner_tex, (size_t)WN * WN * sizeof(float2)) != cudaSuccess ||
                cudaMalloc(&d_outer_tex, (size_t)WN * WN * sizeof(float2)) != cudaSuccess ||
                cudaMalloc(&res.d_inner_macro, (size_t)WM * WM * sizeof(float2)) != cudaSuccess ||
                cudaMalloc(&res.d_outer_macro, (size_t)WM * WM * sizeof(float2)) != cudaSuccess) {
                cudaFree(d_raw_inner); cudaFree(d_tw_inner); cudaFree(d_out_stats);
                cudaFree(d_inner_tex); cudaFree(d_outer_tex);
                res.destroy();
                return false;
            }

            build_weather_raw_kernel<<<(WN * WN + 255) / 256, 256>>>(cv, inner_ext, cv.inner_cell_size, d_raw_inner, d_tw_inner);
            build_weather_outer_stats_kernel<<<(64 * 64 + 255) / 256, 256>>>(cv, outer_ext, d_out_stats);

            std::vector<float> h_raw_inner((size_t)WN * WN);
            std::vector<float> h_out_stats(64 * 64);
            cudaMemcpy(h_raw_inner.data(), d_raw_inner, h_raw_inner.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_out_stats.data(), d_out_stats, h_out_stats.size() * sizeof(float), cudaMemcpyDeviceToHost);

            std::vector<float> stats;
            stats.reserve(65536 + 4096);
            for (size_t i = 0; i < h_raw_inner.size(); i += 4) stats.push_back(h_raw_inner[i]);
            for (float v : h_out_stats) stats.push_back(v);

            float cov = clampf(p.cumulus_coverage, 0.0f, 0.99f);
            size_t q_th = std::min(stats.size() - 1, (size_t)floorf((1.0f - cov) * (float)stats.size()));
            std::nth_element(stats.begin(), stats.begin() + (ptrdiff_t)q_th, stats.end());
            cv.weather_th = stats[q_th];

            size_t q_hi = std::min(stats.size() - 1, (size_t)floorf(0.96f * (float)stats.size()));
            std::nth_element(stats.begin(), stats.begin() + (ptrdiff_t)q_hi, stats.end());
            float th_hi = stats[q_hi];
            cv.weather_span = fmaxf(0.08f, (th_hi - cv.weather_th) * 0.72f);
            cv.overcast_floor = smoothstep(0.84f, 0.96f, cov) * 0.48f;

            build_weather_inner_tex_kernel<<<(WN * WN + 255) / 256, 256>>>(cv, d_raw_inner, d_tw_inner, d_inner_tex);
            build_weather_outer_tex_kernel<<<(WN * WN + 255) / 256, 256>>>(cv, outer_ext, cv.outer_cell_size, d_outer_tex);
            build_weather_macro_kernel<<<(WM * WM + 255) / 256, 256>>>(d_inner_tex, res.d_inner_macro);
            build_weather_macro_kernel<<<(WM * WM + 255) / 256, 256>>>(d_outer_tex, res.d_outer_macro);

            bool ok_wtex = make_tex2d_f2(d_inner_tex, WN, res.arr_inner, res.tex_inner) &&
                           make_tex2d_f2(d_outer_tex, WN, res.arr_outer, res.tex_outer);
            cudaFree(d_raw_inner); cudaFree(d_tw_inner); cudaFree(d_out_stats);
            cudaFree(d_inner_tex); cudaFree(d_outer_tex);
            if (!ok_wtex) { res.destroy(); return false; }

            cv.shape_tex   = res.tex_shape;
            cv.detail_tex  = res.tex_detail;
            cv.curl_tex    = res.tex_curl;
            cv.inner_tex   = res.tex_inner;
            cv.outer_tex   = res.tex_outer;
            cv.inner_macro = res.d_inner_macro;
            cv.outer_macro = res.d_outer_macro;

            /* 36-sample Eddington ground-bounce calibration on GPU */
            float* d_ed_sun = nullptr;
            float* d_ed_tau = nullptr;
            if (cudaMalloc(&d_ed_sun, 36 * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_ed_tau, 36 * sizeof(float)) == cudaSuccess) {
                compute_eddington_samples_kernel<<<1, 36>>>(cv, d_ed_sun, d_ed_tau);
                float h_sun[36], h_tau[36];
                cudaMemcpy(h_sun, d_ed_sun, 36 * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_tau, d_ed_tau, 36 * sizeof(float), cudaMemcpyDeviceToHost);
                double s_sum = 0.0, t_sum = 0.0;
                for (int i = 0; i < 36; ++i) { s_sum += h_sun[i]; t_sum += h_tau[i]; }
                mean_sun = (float)(s_sum / 36.0);
                mean_tau = (float)(t_sum / 36.0);
            }
            cudaFree(d_ed_sun);
            cudaFree(d_ed_tau);
        }

        if (has_cir) {
            constexpr int CIRN = SCloudGpuView::CIRN;
            float* d_cir = nullptr;
            if (cudaMalloc(&d_cir, (size_t)CIRN * CIRN * sizeof(float)) == cudaSuccess) {
                build_cirrus_tex_kernel<<<(CIRN * CIRN + 255) / 256, 256>>>(cv, d_cir);
                cudaChannelFormatDesc ch = cudaCreateChannelDesc<float>();
                bool ok_c = (cudaMallocArray(&res.arr_cirrus, &ch, CIRN, CIRN) == cudaSuccess) &&
                            (cudaMemcpy2DToArray(res.arr_cirrus, 0, 0, d_cir, (size_t)CIRN * sizeof(float),
                                                 (size_t)CIRN * sizeof(float), CIRN, cudaMemcpyDeviceToDevice) == cudaSuccess);
                if (ok_c) {
                    cudaResourceDesc rdesc{};
                    rdesc.resType = cudaResourceTypeArray;
                    rdesc.res.array.array = res.arr_cirrus;
                    cudaTextureDesc tdesc{};
                    tdesc.addressMode[0] = cudaAddressModeClamp;
                    tdesc.addressMode[1] = cudaAddressModeClamp;
                    tdesc.filterMode = cudaFilterModeLinear;
                    tdesc.readMode = cudaReadModeElementType;
                    tdesc.normalizedCoords = 1;
                    if (cudaCreateTextureObject(&res.tex_cirrus, &rdesc, &tdesc, nullptr) == cudaSuccess) {
                        cv.cirrus_tex = res.tex_cirrus;
                    }
                }
                cudaFree(d_cir);
            }
        }

        float eddington_tr = 1.0f / (1.0f + 0.75f * (1.0f - SCloudGpuView::kWaterGEff) * mean_tau);
        float down_sun_tr = fmaxf(mean_sun, eddington_tr);
        SVec3 alb_rgb = clamp(spectrum12_to_linear_srgb(p.surface_albedo), 0.0f, 1.0f);
        float alb_nir = clampf(p.surface_albedo[10], 0.0f, 1.0f);
        SVec3 down_rgb = cv.sun_rgb * (fmaxf(0.0f, cv.sun.z) * down_sun_tr * kInvPi) + cv.sky_rgb * eddington_tr;
        float down_nir = cv.sun_nir * (fmaxf(0.0f, cv.sun.z) * down_sun_tr * kInvPi) + cv.sky_nir * eddington_tr;
        cv.ground_rgb = alb_rgb * down_rgb;
        cv.ground_nir = alb_nir * down_nir;
        sv.has_clouds = 1;
    }

    res.valid = true;
    return true;
}

} // namespace sierra_cuda
