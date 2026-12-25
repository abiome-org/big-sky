#include "bigsky_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace {

/* ============================================================================
 * Error Diagnostics
 * ============================================================================ */

thread_local char g_last_err[256] = {0};

static void set_err(const char* msg, cudaError_t err = cudaSuccess) {
    if (err != cudaSuccess) {
        snprintf(g_last_err, sizeof(g_last_err), "%s: %s", msg, cudaGetErrorString(err));
    } else if (msg) {
        snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
    } else {
        g_last_err[0] = '\0';
    }
}

/* ============================================================================
 * GPU Scene Cache (Static BLAS + Per-Frame TLAS + Persistent Output Buffers)
 * ============================================================================ */

struct SceneGpuView {
    const BigskyTriPrim*      tris;
    uint64_t                  n_tris;
    const BigskyBvhNode*      blas_nodes;
    uint64_t                  n_blas_nodes;
    const uint32_t*           blas_node_offsets;
    const uint32_t*           blas_tri_offsets;
    uint64_t                  n_blases;
    const BigskyMaterial*     mats;
    uint64_t                  n_mats;
    const BigskyInstanceDesc* instances;
    uint64_t                  n_instances;
    const BigskyBvhNode*      tlas_nodes;
    uint64_t                  n_tlas_nodes;
    const uint32_t*           tlas_inst_indices;
    uint64_t                  n_tlas_indices;
};

struct SceneGpu {
    /* Static BLAS & Material VRAM */
    BigskyTriPrim*  d_tris              = nullptr;
    uint64_t        n_tris              = 0;
    BigskyBvhNode*  d_blas_nodes        = nullptr;
    uint64_t        n_blas_nodes        = 0;
    uint32_t*       d_blas_node_offsets = nullptr;
    uint32_t*       d_blas_tri_offsets  = nullptr;
    uint64_t        n_blases            = 0;
    BigskyMaterial* d_mats              = nullptr;
    uint64_t        n_mats              = 0;

    /* Per-frame TLAS VRAM (capacity-cached for >100 FPS updates) */
    BigskyInstanceDesc* d_instances       = nullptr;
    uint64_t            n_instances       = 0;
    uint64_t            cap_instances     = 0;
    BigskyBvhNode*      d_tlas_nodes      = nullptr;
    uint64_t            n_tlas_nodes      = 0;
    uint64_t            cap_tlas_nodes    = 0;
    uint32_t*           d_tlas_indices    = nullptr;
    uint64_t            n_tlas_indices    = 0;
    uint64_t            cap_tlas_indices  = 0;

    /* Persistent trace output scratch */
    uint64_t  cap_pixels = 0;
    float*    d_rgb      = nullptr;
    float*    d_nir      = nullptr;
    float*    d_swir1    = nullptr;
    float*    d_swir2    = nullptr;
    float*    d_mwir     = nullptr;
    float*    d_lwir_k   = nullptr;
    float*    d_albedo   = nullptr;
    float*    d_normal   = nullptr;
    float*    d_depth    = nullptr;
    uint32_t* d_sem_id   = nullptr;
    uint32_t* d_inst_id  = nullptr;

    /* Persistent LiDAR scratch */
    uint64_t  cap_lidar     = 0;
    float*    d_lidar_orig  = nullptr;
    float*    d_lidar_dir   = nullptr;
    float*    d_lidar_range = nullptr;
    float*    d_lidar_int   = nullptr;
    uint32_t* d_lidar_sem   = nullptr;
    uint32_t* d_lidar_inst  = nullptr;

    std::mutex op_mutex;

    SceneGpuView view() const {
        SceneGpuView v;
        v.tris              = d_tris;
        v.n_tris            = n_tris;
        v.blas_nodes        = d_blas_nodes;
        v.n_blas_nodes      = n_blas_nodes;
        v.blas_node_offsets = d_blas_node_offsets;
        v.blas_tri_offsets  = d_blas_tri_offsets;
        v.n_blases          = n_blases;
        v.mats              = d_mats;
        v.n_mats            = n_mats;
        v.instances         = d_instances;
        v.n_instances       = n_instances;
        v.tlas_nodes        = d_tlas_nodes;
        v.n_tlas_nodes      = n_tlas_nodes;
        v.tlas_inst_indices = d_tlas_indices;
        v.n_tlas_indices    = n_tlas_indices;
        return v;
    }

    bool ensure_pixels(uint64_t npix) {
        if (npix <= cap_pixels && d_rgb != nullptr) return true;
        free_pixels();
        size_t f1 = (size_t)npix * sizeof(float);
        size_t f3 = (size_t)npix * 3u * sizeof(float);
        size_t u1 = (size_t)npix * sizeof(uint32_t);
        if (cudaMalloc(&d_rgb, f3) != cudaSuccess ||
            cudaMalloc(&d_nir, f1) != cudaSuccess ||
            cudaMalloc(&d_swir1, f1) != cudaSuccess ||
            cudaMalloc(&d_swir2, f1) != cudaSuccess ||
            cudaMalloc(&d_mwir, f1) != cudaSuccess ||
            cudaMalloc(&d_lwir_k, f1) != cudaSuccess ||
            cudaMalloc(&d_albedo, f3) != cudaSuccess ||
            cudaMalloc(&d_normal, f3) != cudaSuccess ||
            cudaMalloc(&d_depth, f1) != cudaSuccess ||
            cudaMalloc(&d_sem_id, u1) != cudaSuccess ||
            cudaMalloc(&d_inst_id, u1) != cudaSuccess) {
            free_pixels();
            return false;
        }
        cap_pixels = npix;
        return true;
    }

    void free_pixels() {
        cudaFree(d_rgb);     d_rgb = nullptr;
        cudaFree(d_nir);     d_nir = nullptr;
        cudaFree(d_swir1);   d_swir1 = nullptr;
        cudaFree(d_swir2);   d_swir2 = nullptr;
        cudaFree(d_mwir);    d_mwir = nullptr;
        cudaFree(d_lwir_k);  d_lwir_k = nullptr;
        cudaFree(d_albedo);  d_albedo = nullptr;
        cudaFree(d_normal);  d_normal = nullptr;
        cudaFree(d_depth);   d_depth = nullptr;
        cudaFree(d_sem_id);  d_sem_id = nullptr;
        cudaFree(d_inst_id); d_inst_id = nullptr;
        cap_pixels = 0;
    }

    bool ensure_lidar(uint64_t nrays) {
        if (nrays <= cap_lidar && d_lidar_orig != nullptr) return true;
        free_lidar();
        size_t f1 = (size_t)nrays * sizeof(float);
        size_t f3 = (size_t)nrays * 3u * sizeof(float);
        size_t u1 = (size_t)nrays * sizeof(uint32_t);
        if (cudaMalloc(&d_lidar_orig, f3) != cudaSuccess ||
            cudaMalloc(&d_lidar_dir, f3) != cudaSuccess ||
            cudaMalloc(&d_lidar_range, f1) != cudaSuccess ||
            cudaMalloc(&d_lidar_int, f1) != cudaSuccess ||
            cudaMalloc(&d_lidar_sem, u1) != cudaSuccess ||
            cudaMalloc(&d_lidar_inst, u1) != cudaSuccess) {
            free_lidar();
            return false;
        }
        cap_lidar = nrays;
        return true;
    }

    void free_lidar() {
        cudaFree(d_lidar_orig);  d_lidar_orig = nullptr;
        cudaFree(d_lidar_dir);   d_lidar_dir = nullptr;
        cudaFree(d_lidar_range); d_lidar_range = nullptr;
        cudaFree(d_lidar_int);   d_lidar_int = nullptr;
        cudaFree(d_lidar_sem);   d_lidar_sem = nullptr;
        cudaFree(d_lidar_inst);  d_lidar_inst = nullptr;
        cap_lidar = 0;
    }

    void release_all() {
        free_pixels();
        free_lidar();
        cudaFree(d_tris);              d_tris = nullptr;
        cudaFree(d_blas_nodes);        d_blas_nodes = nullptr;
        cudaFree(d_blas_node_offsets); d_blas_node_offsets = nullptr;
        cudaFree(d_blas_tri_offsets);  d_blas_tri_offsets = nullptr;
        cudaFree(d_mats);              d_mats = nullptr;
        cudaFree(d_instances);         d_instances = nullptr;
        cudaFree(d_tlas_nodes);        d_tlas_nodes = nullptr;
        cudaFree(d_tlas_indices);      d_tlas_indices = nullptr;
    }
};

std::mutex g_scene_map_mutex;
std::unordered_map<uint64_t, SceneGpu*> g_scenes;
std::atomic<uint64_t> g_next_scene_handle{1};

/* ============================================================================
 * Device Math, RNG, Noise, & Radiometry Primitives
 * ============================================================================ */

static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kInvPi = 0.31830988618379067154f;
static constexpr float kTwoPi = 6.28318530717958647692f;

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ Vec3 v3_add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ Vec3 v3_sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ Vec3 v3_mul(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3 v3_cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float v3_len_sq(Vec3 a) { return v3_dot(a, a); }
__device__ __forceinline__ Vec3 v3_norm(Vec3 a) {
    float l2 = v3_len_sq(a);
    if (l2 > 1e-24f) {
        float inv = rsqrtf(l2);
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return {0.0f, 0.0f, 1.0f};
}
__device__ __forceinline__ Vec3 v3_reflect(Vec3 v, Vec3 n) {
    return v3_sub(v, v3_mul(n, 2.0f * v3_dot(v, n)));
}

/* Row-major Mat4f operations matching pkg/core/math.blood 1:1 */
__device__ __forceinline__ Vec3 mat4_point(const float m[16], Vec3 p) {
    return {
        m[0] * p.x + m[1] * p.y + m[2]  * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6]  * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
    };
}
__device__ __forceinline__ Vec3 mat4_dir(const float m[16], Vec3 d) {
    return {
        m[0] * d.x + m[1] * d.y + m[2]  * d.z,
        m[4] * d.x + m[5] * d.y + m[6]  * d.z,
        m[8] * d.x + m[9] * d.y + m[10] * d.z
    };
}
/* Inverse-transpose (M^{-1})^T * n_local for transforming normals to world space */
__device__ __forceinline__ Vec3 mat4_inv_transpose_dir(const float inv[16], Vec3 n) {
    return {
        inv[0] * n.x + inv[4] * n.y + inv[8]  * n.z,
        inv[1] * n.x + inv[5] * n.y + inv[9]  * n.z,
        inv[2] * n.x + inv[6] * n.y + inv[10] * n.z
    };
}

__device__ __forceinline__ void make_onb(Vec3 n, Vec3& t, Vec3& b) {
    float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float c = n.x * n.y * a;
    t = {1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x};
    b = {c, sign + n.y * n.y * a, -n.y};
}

__device__ __forceinline__ float clamp01(float x) { return fmaxf(0.0f, fminf(1.0f, x)); }
__device__ __forceinline__ float safe_finite(float x, float fallback = 0.0f) {
    return isfinite(x) ? x : fallback;
}

/* Fast deterministic SplitMix64 / PCG device RNG */
struct DevRng {
    uint64_t state;
    __device__ __forceinline__ uint64_t next_u64() {
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    __device__ __forceinline__ float next_f32() {
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

/* Fast 32-bit integer hash for 3D procedural noise (4x faster than 64-bit mul on SM_86) */
__device__ __forceinline__ float hash3i_f32(int ix, int iy, int iz, uint64_t seed) {
    uint32_t h = (uint32_t)seed ^ (uint32_t)(seed >> 32);
    h ^= (uint32_t)ix * 0x9e3779b1u;
    h ^= (uint32_t)iy * 0x85ebca77u;
    h ^= (uint32_t)iz * 0xc2b2ae3du;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float fade3(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ __forceinline__ float noise3_dev(float x, float y, float z, uint64_t seed) {
    float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    float u = fade3(x - fx), v = fade3(y - fy), w = fade3(z - fz);

    float c000 = hash3i_f32(ix,     iy,     iz,     seed);
    float c100 = hash3i_f32(ix + 1, iy,     iz,     seed);
    float c010 = hash3i_f32(ix,     iy + 1, iz,     seed);
    float c110 = hash3i_f32(ix + 1, iy + 1, iz,     seed);
    float c001 = hash3i_f32(ix,     iy,     iz + 1, seed);
    float c101 = hash3i_f32(ix + 1, iy,     iz + 1, seed);
    float c011 = hash3i_f32(ix,     iy + 1, iz + 1, seed);
    float c111 = hash3i_f32(ix + 1, iy + 1, iz + 1, seed);

    float x00 = c000 + (c100 - c000) * u;
    float x10 = c010 + (c110 - c010) * u;
    float x01 = c001 + (c101 - c001) * u;
    float x11 = c011 + (c111 - c011) * u;
    float y0  = x00 + (x10 - x00) * v;
    float y1  = x01 + (x11 - x01) * v;
    return y0 + (y1 - y0) * w;
}

__device__ __forceinline__ float fbm3_dev(float x, float y, float z, int octaves, uint64_t seed) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f, freq = 1.0f;
    uint64_t s = seed;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * noise3_dev(x * freq, y * freq, z * freq, s);
        norm += amp;
        freq *= 2.02f;
        amp *= 0.5f;
        s = splitmix64_dev(s);
    }
    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

/* ============================================================================
 * 6-Band Solar Spectrum + Exact Double-Precision Planck Thermal Radiometry
 * ============================================================================ */

struct Spec6 {
    float r, g, b, nir, swir1, swir2;
};

__device__ __forceinline__ Spec6 s6_zero() { return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ Spec6 s6_splat(float v) { return {v, v, v, v, v, v}; }
__device__ __forceinline__ Spec6 s6_add(Spec6 a, Spec6 b) {
    return {a.r + b.r, a.g + b.g, a.b + b.b, a.nir + b.nir, a.swir1 + b.swir1, a.swir2 + b.swir2};
}
__device__ __forceinline__ Spec6 s6_mul(Spec6 a, Spec6 b) {
    return {a.r * b.r, a.g * b.g, a.b * b.b, a.nir * b.nir, a.swir1 * b.swir1, a.swir2 * b.swir2};
}
__device__ __forceinline__ Spec6 s6_scale(Spec6 a, float s) {
    return {a.r * s, a.g * s, a.b * s, a.nir * s, a.swir1 * s, a.swir2 * s};
}
__device__ __forceinline__ Spec6 s6_lerp(Spec6 a, Spec6 b, float t) {
    return {
        a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t,
        a.nir + (b.nir - a.nir) * t, a.swir1 + (b.swir1 - a.swir1) * t, a.swir2 + (b.swir2 - a.swir2) * t
    };
}
__device__ __forceinline__ float s6_max(Spec6 a) {
    return fmaxf(fmaxf(a.r, a.g), fmaxf(a.b, fmaxf(a.nir, fmaxf(a.swir1, a.swir2))));
}

/* Exact CIE D65 visible projection matching pkg/core/spectrum.blood */
__device__ __forceinline__ Spec6 mat16_to_spec6(const float b[16]) {
    const float cie_r[9] = { 0.008f, -0.040f, -0.145f, -0.155f, 0.195f, 0.565f,  0.445f,  0.112f, 0.015f};
    const float cie_g[9] = {-0.003f,  0.015f,  0.145f,  0.410f, 0.385f, 0.098f, -0.042f, -0.008f, 0.000f};
    const float cie_b[9] = { 0.095f,  0.485f,  0.415f,  0.048f,-0.028f,-0.012f, -0.003f,  0.000f, 0.000f};
    float r = 0.0f, g = 0.0f, bl = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        float v = b[i];
        r  += v * cie_r[i];
        g  += v * cie_g[i];
        bl += v * cie_b[i];
    }
    return {fmaxf(0.0f, r), fmaxf(0.0f, g), fmaxf(0.0f, bl),
            fmaxf(0.0f, b[10]), fmaxf(0.0f, b[12]), fmaxf(0.0f, b[13])};
}

/* Exact Planck spectral radiance B(lambda_um, T) in W / (m^2 * sr * um) in pure FP32
 * (formulated in micrometers so there is zero subnormal/underflow and 64x higher throughput on SM_86) */
__device__ __forceinline__ float planck_radiance_um(float wavelength_um, float temp_k) {
    if (temp_k <= 1.0f || wavelength_um <= 0.01f) return 0.0f;
    const float c1_um = 1.19104297e8f; /* 2*h*c^2 * 1e24 in W * um^4 / (m^2 sr) */
    const float c2_um = 14387.7688f;   /* h*c/k_B in um * K */
    float x = c2_um / (wavelength_um * temp_k);
    if (x > 80.0f) return 0.0f;
    float l2 = wavelength_um * wavelength_um;
    float l5 = l2 * l2 * wavelength_um;
    return c1_um / (l5 * (expf(x) - 1.0f));
}

__device__ __forceinline__ float inverse_planck_temp_k_um(float wavelength_um, float rad_w_m2_sr_um) {
    if (rad_w_m2_sr_um <= 1e-10f || wavelength_um <= 0.01f) return 0.0f;
    const float c1_um = 1.19104297e8f;
    const float c2_um = 14387.7688f;
    float l2 = wavelength_um * wavelength_um;
    float l5 = l2 * l2 * wavelength_um;
    float arg = 1.0f + c1_um / (l5 * rad_w_m2_sr_um);
    if (arg <= 1.0f) return 0.0f;
    return c2_um / (wavelength_um * logf(arg));
}

/* ============================================================================
 * Two-Level Iterative BVH Traversal (TLAS -> Inverse Ray -> BLAS)
 * ============================================================================ */

__device__ __forceinline__ float aabb_hit(
    const float bmin[3], const float bmax[3],
    Vec3 ro, Vec3 inv_d, float tmin, float best_t)
{
    float tx1 = (bmin[0] - ro.x) * inv_d.x;
    float tx2 = (bmax[0] - ro.x) * inv_d.x;
    float tmin_x = fminf(tx1, tx2);
    float tmax_x = fmaxf(tx1, tx2);

    float ty1 = (bmin[1] - ro.y) * inv_d.y;
    float ty2 = (bmax[1] - ro.y) * inv_d.y;
    float tmin_y = fminf(ty1, ty2);
    float tmax_y = fmaxf(ty1, ty2);

    float tz1 = (bmin[2] - ro.z) * inv_d.z;
    float tz2 = (bmax[2] - ro.z) * inv_d.z;
    float tmin_z = fminf(tz1, tz2);
    float tmax_z = fmaxf(tz1, tz2);

    float t_enter = fmaxf(tmin, fmaxf(tmin_x, fmaxf(tmin_y, tmin_z)));
    float t_exit  = fminf(best_t, fminf(tmax_x, fminf(tmax_y, tmax_z)));
    return (t_exit >= t_enter) ? t_enter : -1.0f;
}

__device__ __forceinline__ Vec3 safe_inv_dir(Vec3 d) {
    return {
        (fabsf(d.x) > 1e-18f) ? (1.0f / d.x) : 1e18f,
        (fabsf(d.y) > 1e-18f) ? (1.0f / d.y) : 1e18f,
        (fabsf(d.z) > 1e-18f) ? (1.0f / d.z) : 1e18f
    };
}

struct TraceHit {
    float    t;
    float    u, v;
    uint32_t inst_idx;
    uint32_t tri_idx;
    int      hit;
};

__device__ __forceinline__ void traverse_blas_closest(
    const SceneGpuView& sc,
    uint32_t inst_idx,
    const BigskyInstanceDesc& inst,
    Vec3 ro_world, Vec3 rd_world, float tmin,
    TraceHit& best)
{
    if (inst.blas_id >= sc.n_blases) return;
    uint32_t node_base = sc.blas_node_offsets[inst.blas_id];
    uint32_t tri_base  = sc.blas_tri_offsets[inst.blas_id];
    if (node_base >= sc.n_blas_nodes) return;

    /* Transform ray into BLAS local space; unnormalized rd_local preserves world t! */
    Vec3 ro = mat4_point(inst.world_to_local, ro_world);
    Vec3 rd = mat4_dir(inst.world_to_local, rd_world);
    Vec3 inv_d = safe_inv_dir(rd);

    if (aabb_hit(sc.blas_nodes[node_base].min, sc.blas_nodes[node_base].max,
                 ro, inv_d, tmin, best.t) < 0.0f) {
        return;
    }

    uint32_t stack[32];
    int sp = 0;
    uint32_t cur = 0u;
    for (;;) {
        const BigskyBvhNode& node = sc.blas_nodes[node_base + cur];
        if (node.prim_count > 0u) {
            uint32_t start = tri_base + node.left_first;
            uint32_t end = start + node.prim_count;
            if (end > sc.n_tris) end = (uint32_t)sc.n_tris;
            for (uint32_t ti = start; ti < end; ++ti) {
                const BigskyTriPrim& tri = sc.tris[ti];
                Vec3 v0 = v3(tri.v0[0], tri.v0[1], tri.v0[2]);
                Vec3 e1 = v3(tri.v1[0] - v0.x, tri.v1[1] - v0.y, tri.v1[2] - v0.z);
                Vec3 e2 = v3(tri.v2[0] - v0.x, tri.v2[1] - v0.y, tri.v2[2] - v0.z);
                Vec3 pvec = v3_cross(rd, e2);
                float det = v3_dot(e1, pvec);
                if (fabsf(det) < 1e-12f) continue;
                float inv_det = 1.0f / det;
                Vec3 tvec = v3_sub(ro, v0);
                float u = v3_dot(tvec, pvec) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                Vec3 qvec = v3_cross(tvec, e1);
                float v = v3_dot(rd, qvec) * inv_det;
                if (v < 0.0f || (u + v) > 1.0f) continue;
                float t = v3_dot(e2, qvec) * inv_det;
                if (t > tmin && t < best.t) {
                    best.t = t;
                    best.u = u;
                    best.v = v;
                    best.inst_idx = inst_idx;
                    best.tri_idx = ti;
                    best.hit = 1;
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint32_t lc = node.left_first;
            uint32_t rc = node.right_child;
            float tl = (node_base + lc < sc.n_blas_nodes)
                ? aabb_hit(sc.blas_nodes[node_base + lc].min, sc.blas_nodes[node_base + lc].max,
                           ro, inv_d, tmin, best.t) : -1.0f;
            float tr = (node_base + rc < sc.n_blas_nodes)
                ? aabb_hit(sc.blas_nodes[node_base + rc].min, sc.blas_nodes[node_base + rc].max,
                           ro, inv_d, tmin, best.t) : -1.0f;
            if (tl >= 0.0f && tr >= 0.0f) {
                uint32_t near_c = (tl <= tr) ? lc : rc;
                uint32_t far_c  = (tl <= tr) ? rc : lc;
                if (sp < 32) stack[sp++] = far_c;
                cur = near_c;
            } else if (tl >= 0.0f) {
                cur = lc;
            } else if (tr >= 0.0f) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
}

__device__ __forceinline__ TraceHit trace_closest(
    const SceneGpuView& sc, Vec3 ro, Vec3 rd, float tmin, float tmax)
{
    TraceHit best;
    best.t = tmax;
    best.u = 0.0f;
    best.v = 0.0f;
    best.inst_idx = 0u;
    best.tri_idx = 0u;
    best.hit = 0;

    if (sc.n_instances == 0u || sc.n_blases == 0u) return best;

    /* Flat fallback if TLAS not supplied */
    if (sc.n_tlas_nodes == 0u || sc.tlas_nodes == nullptr) {
        for (uint32_t i = 0u; i < (uint32_t)sc.n_instances; ++i) {
            traverse_blas_closest(sc, i, sc.instances[i], ro, rd, tmin, best);
        }
        return best;
    }

    Vec3 inv_d = safe_inv_dir(rd);
    if (aabb_hit(sc.tlas_nodes[0].min, sc.tlas_nodes[0].max, ro, inv_d, tmin, best.t) < 0.0f) {
        return best;
    }

    uint32_t stack[32];
    int sp = 0;
    uint32_t cur = 0u;
    for (;;) {
        const BigskyBvhNode& node = sc.tlas_nodes[cur];
        if (node.prim_count > 0u) {
            for (uint32_t k = 0u; k < node.prim_count; ++k) {
                uint32_t slot = node.left_first + k;
                uint32_t inst_idx = (sc.tlas_inst_indices && slot < sc.n_tlas_indices)
                                    ? sc.tlas_inst_indices[slot] : slot;
                if (inst_idx < sc.n_instances) {
                    traverse_blas_closest(sc, inst_idx, sc.instances[inst_idx], ro, rd, tmin, best);
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint32_t lc = node.left_first;
            uint32_t rc = node.right_child;
            float tl = (lc < sc.n_tlas_nodes)
                ? aabb_hit(sc.tlas_nodes[lc].min, sc.tlas_nodes[lc].max, ro, inv_d, tmin, best.t) : -1.0f;
            float tr = (rc < sc.n_tlas_nodes)
                ? aabb_hit(sc.tlas_nodes[rc].min, sc.tlas_nodes[rc].max, ro, inv_d, tmin, best.t) : -1.0f;
            if (tl >= 0.0f && tr >= 0.0f) {
                uint32_t near_c = (tl <= tr) ? lc : rc;
                uint32_t far_c  = (tl <= tr) ? rc : lc;
                if (sp < 32) stack[sp++] = far_c;
                cur = near_c;
            } else if (tl >= 0.0f) {
                cur = lc;
            } else if (tr >= 0.0f) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
    return best;
}

__device__ __forceinline__ bool traverse_blas_any(
    const SceneGpuView& sc,
    const BigskyInstanceDesc& inst,
    Vec3 ro_world, Vec3 rd_world, float tmin, float tmax)
{
    if (inst.blas_id >= sc.n_blases) return false;
    uint32_t node_base = sc.blas_node_offsets[inst.blas_id];
    uint32_t tri_base  = sc.blas_tri_offsets[inst.blas_id];
    if (node_base >= sc.n_blas_nodes) return false;

    Vec3 ro = mat4_point(inst.world_to_local, ro_world);
    Vec3 rd = mat4_dir(inst.world_to_local, rd_world);
    Vec3 inv_d = safe_inv_dir(rd);

    if (aabb_hit(sc.blas_nodes[node_base].min, sc.blas_nodes[node_base].max,
                 ro, inv_d, tmin, tmax) < 0.0f) {
        return false;
    }

    uint32_t stack[32];
    int sp = 0;
    uint32_t cur = 0u;
    for (;;) {
        const BigskyBvhNode& node = sc.blas_nodes[node_base + cur];
        if (node.prim_count > 0u) {
            uint32_t start = tri_base + node.left_first;
            uint32_t end = start + node.prim_count;
            if (end > sc.n_tris) end = (uint32_t)sc.n_tris;
            for (uint32_t ti = start; ti < end; ++ti) {
                const BigskyTriPrim& tri = sc.tris[ti];
                Vec3 v0 = v3(tri.v0[0], tri.v0[1], tri.v0[2]);
                Vec3 e1 = v3(tri.v1[0] - v0.x, tri.v1[1] - v0.y, tri.v1[2] - v0.z);
                Vec3 e2 = v3(tri.v2[0] - v0.x, tri.v2[1] - v0.y, tri.v2[2] - v0.z);
                Vec3 pvec = v3_cross(rd, e2);
                float det = v3_dot(e1, pvec);
                if (fabsf(det) < 1e-12f) continue;
                float inv_det = 1.0f / det;
                Vec3 tvec = v3_sub(ro, v0);
                float u = v3_dot(tvec, pvec) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                Vec3 qvec = v3_cross(tvec, e1);
                float v = v3_dot(rd, qvec) * inv_det;
                if (v < 0.0f || (u + v) > 1.0f) continue;
                float t = v3_dot(e2, qvec) * inv_det;
                if (t > tmin && t < tmax) return true;
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint32_t lc = node.left_first;
            uint32_t rc = node.right_child;
            float tl = (node_base + lc < sc.n_blas_nodes)
                ? aabb_hit(sc.blas_nodes[node_base + lc].min, sc.blas_nodes[node_base + lc].max,
                           ro, inv_d, tmin, tmax) : -1.0f;
            float tr = (node_base + rc < sc.n_blas_nodes)
                ? aabb_hit(sc.blas_nodes[node_base + rc].min, sc.blas_nodes[node_base + rc].max,
                           ro, inv_d, tmin, tmax) : -1.0f;
            if (tl >= 0.0f && tr >= 0.0f) {
                if (sp < 32) stack[sp++] = rc;
                cur = lc;
            } else if (tl >= 0.0f) {
                cur = lc;
            } else if (tr >= 0.0f) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool trace_occluded(
    const SceneGpuView& sc, Vec3 ro, Vec3 rd, float tmin, float tmax)
{
    if (sc.n_instances == 0u || sc.n_blases == 0u) return false;
    if (sc.n_tlas_nodes == 0u || sc.tlas_nodes == nullptr) {
        for (uint32_t i = 0u; i < (uint32_t)sc.n_instances; ++i) {
            if (traverse_blas_any(sc, sc.instances[i], ro, rd, tmin, tmax)) return true;
        }
        return false;
    }

    Vec3 inv_d = safe_inv_dir(rd);
    if (aabb_hit(sc.tlas_nodes[0].min, sc.tlas_nodes[0].max, ro, inv_d, tmin, tmax) < 0.0f) {
        return false;
    }

    uint32_t stack[32];
    int sp = 0;
    uint32_t cur = 0u;
    for (;;) {
        const BigskyBvhNode& node = sc.tlas_nodes[cur];
        if (node.prim_count > 0u) {
            for (uint32_t k = 0u; k < node.prim_count; ++k) {
                uint32_t slot = node.left_first + k;
                uint32_t inst_idx = (sc.tlas_inst_indices && slot < sc.n_tlas_indices)
                                    ? sc.tlas_inst_indices[slot] : slot;
                if (inst_idx < sc.n_instances) {
                    if (traverse_blas_any(sc, sc.instances[inst_idx], ro, rd, tmin, tmax)) return true;
                }
            }
            if (sp == 0) break;
            cur = stack[--sp];
        } else {
            uint32_t lc = node.left_first;
            uint32_t rc = node.right_child;
            float tl = (lc < sc.n_tlas_nodes)
                ? aabb_hit(sc.tlas_nodes[lc].min, sc.tlas_nodes[lc].max, ro, inv_d, tmin, tmax) : -1.0f;
            float tr = (rc < sc.n_tlas_nodes)
                ? aabb_hit(sc.tlas_nodes[rc].min, sc.tlas_nodes[rc].max, ro, inv_d, tmin, tmax) : -1.0f;
            if (tl >= 0.0f && tr >= 0.0f) {
                if (sp < 32) stack[sp++] = rc;
                cur = lc;
            } else if (tl >= 0.0f) {
                cur = lc;
            } else if (tr >= 0.0f) {
                cur = rc;
            } else {
                if (sp == 0) break;
                cur = stack[--sp];
            }
        }
    }
    return false;
}

/* ============================================================================
 * Curved-Earth Spherical-Shell Atmosphere + 3D Volumetric Cumulus Clouds
 * ============================================================================ */

__device__ __forceinline__ float phase_rayleigh(float mu) {
    return (3.0f / (16.0f * kPi)) * (1.0f + mu * mu);
}

__device__ __forceinline__ float phase_hg(float g, float mu) {
    float g2 = g * g;
    float d = fmaxf(1e-4f, 1.0f + g2 - 2.0f * g * mu);
    return (1.0f - g2) / (4.0f * kPi * d * sqrtf(d));
}

__device__ __forceinline__ float phase_dual_hg(float mu) {
    return 0.78f * phase_hg(0.76f, mu) + 0.22f * phase_hg(-0.28f, mu);
}

/* Exact double-precision spherical shell ray intersection:
 * returns distance to positive exit/entry of sphere radius R from radial height r, cos-zenith mu. */
__device__ __forceinline__ bool ray_sphere_t(double r, double mu, double R, double& t0, double& t1) {
    double b = r * mu;
    double c = r * r - R * R;
    double disc = b * b - c;
    if (disc < 0.0) return false;
    double sq = sqrt(disc);
    t0 = -b - sq;
    t1 = -b + sq;
    return true;
}

/* US Standard Atmosphere 1976 approximate temperature (K) vs altitude (m) for thermal path emission */
__device__ __forceinline__ float atmo_temp_k(float alt_m) {
    float h = fmaxf(0.0f, alt_m);
    if (h < 11000.0f) return 288.15f - 0.0065f * h;
    if (h < 20000.0f) return 216.65f;
    if (h < 32000.0f) return 216.65f + 0.001f * (h - 20000.0f);
    if (h < 47000.0f) return 228.65f + 0.0028f * (h - 32000.0f);
    return 250.0f;
}

/* Spectral Rayleigh + Mie extinction coefficients at sea level (1/m) for 6 solar bands */
__device__ __forceinline__ Spec6 beta_rayleigh_sl() {
    /* 640, 550, 460, 850, 1610, 2200 nm (Bodhaine lambda^-4 scaling) */
    return {6.2e-6f, 1.16e-5f, 2.45e-5f, 1.98e-6f, 1.54e-7f, 4.4e-8f};
}

__device__ __forceinline__ Spec6 beta_mie_sl(float haze_od) {
    float base = fmaxf(0.01f, haze_od) / 1400.0f;
    /* Angstrom alpha ~ 1.1 relative to 550 nm */
    return {base * 0.84f, base * 1.00f, base * 1.22f, base * 0.61f, base * 0.30f, base * 0.21f};
}

/* Fast FP32 spherical-shell Chapman transmittance to sun (with Earth umbra check!) */
__device__ __forceinline__ Spec6 sun_transmittance_sphere(
    float alt_m, float sun_mu, float R_e, float haze_od)
{
    /* Analytical Earth horizon umbra test */
    float r = R_e + fmaxf(0.0f, alt_m);
    float sin_h = fminf(1.0f, (R_e - 100.0f) / r);
    float cos_h = -sqrtf(fmaxf(0.0f, 1.0f - sin_h * sin_h));
    if (sun_mu < cos_h) return s6_zero();

    /* Spherical-shell Chapman optical airmass approximation (exact at zenith & smooth at limb) */
    float am_r, am_m;
    if (sun_mu > 0.05f) {
        float x = sun_mu;
        am_r = 1.0f / (x + 0.025f * __expf(-11.0f * x));
        am_m = 1.0f / (x + 0.012f * __expf(-18.0f * x));
    } else {
        /* Grazing / twilight limb path */
        float mu_c = fmaxf(-0.08f, sun_mu);
        float limb = 1.0f / fmaxf(0.025f, mu_c + 0.11f);
        am_r = fminf(38.0f, limb);
        am_m = fminf(65.0f, limb * 1.45f);
    }
    float h = fmaxf(0.0f, alt_m);
    float od_r = 8500.0f * __expf(-h * (1.0f / 8500.0f)) * am_r;
    float od_m = 1400.0f * __expf(-h * (1.0f / 1400.0f)) * am_m;

    Spec6 br = beta_rayleigh_sl();
    Spec6 bm = beta_mie_sl(haze_od);
    return {
        __expf(-(br.r * od_r + bm.r * od_m)),
        __expf(-(br.g * od_r + bm.g * od_m)),
        __expf(-(br.b * od_r + bm.b * od_m)),
        __expf(-(br.nir * od_r + bm.nir * od_m)),
        __expf(-(br.swir1 * od_r + bm.swir1 * od_m)),
        __expf(-(br.swir2 * od_r + bm.swir2 * od_m))
    };
}

struct AtmoSegment {
    Spec6 T;
    Spec6 inscatter;
    float T_mwir;
    float L_mwir;
    float T_lwir;
    float L_lwir;
};

/* Curved spherical-shell radiative transfer along ray from `cam_alt_m` along `rd`
 * for distance `dist_m` (pass `dist_m < 0` for unbounded sky/space limb ray). */
__device__ __forceinline__ AtmoSegment eval_atmosphere(
    float cam_alt_m, Vec3 rd, float dist_m, const BigskyAtmoParams& atmo)
{
    AtmoSegment res;
    res.T = s6_splat(1.0f);
    res.inscatter = s6_zero();
    res.T_mwir = 1.0f;
    res.L_mwir = 0.0f;
    res.T_lwir = 1.0f;
    res.L_lwir = 0.0f;

    if (atmo.flags & BIGSKY_ATMO_FLAG_FLAT_SKY) {
        if (dist_m < 0.0f) {
            float up = clamp01(rd.z * 0.5f + 0.5f);
            res.inscatter = {
                atmo.sky_rgb[0] * (0.4f + 0.6f * up),
                atmo.sky_rgb[1] * (0.4f + 0.6f * up),
                atmo.sky_rgb[2] * (0.4f + 0.6f * up),
                atmo.sky_nir * up, 0.01f, 0.005f
            };
        }
        return res;
    }

    double R_e_d = (atmo.earth_radius_m > 1e5f) ? (double)atmo.earth_radius_m : 6371008.7714;
    double R_toa_d = R_e_d + 90000.0;
    double r0_d = R_e_d + (double)fmaxf(0.0f, cam_alt_m + atmo.datum_elev_m);
    double mu_d = (double)rd.z;

    double s_start_d = 0.0;
    double s_end_d = (double)dist_m;

    /* Exact double-precision spherical-shell bounds (prevents LEO horizon cancellation) */
    double ta0, ta1;
    if (!ray_sphere_t(r0_d, mu_d, R_toa_d, ta0, ta1) || ta1 <= 0.0) {
        return res;
    }
    if (ta0 > 0.0) s_start_d = ta0;
    if (dist_m < 0.0f) {
        s_end_d = ta1;
        double tg0, tg1;
        if (ray_sphere_t(r0_d, mu_d, R_e_d, tg0, tg1) && tg0 > 0.0 && tg0 < s_end_d) {
            s_end_d = tg0;
        }
    } else {
        if (s_end_d > ta1) s_end_d = ta1;
    }
    if (s_end_d <= s_start_d + 1e-3) return res;

    Vec3 sun_d = v3_norm(v3(atmo.sun_dir[0], atmo.sun_dir[1], atmo.sun_dir[2]));
    float cos_theta = v3_dot(rd, sun_d);
    float pr = phase_rayleigh(cos_theta);
    float pm = phase_dual_hg(cos_theta);

    Spec6 sun_rad = {
        fmaxf(0.0f, atmo.sun_rgb[0]), fmaxf(0.0f, atmo.sun_rgb[1]), fmaxf(0.0f, atmo.sun_rgb[2]),
        fmaxf(0.0f, atmo.sun_nir), fmaxf(0.0f, atmo.sun_swir1), fmaxf(0.0f, atmo.sun_swir2)
    };
    Spec6 br = beta_rayleigh_sl();
    Spec6 bm = beta_mie_sl(atmo.haze_od);
    const float mie_ssa = 0.88f;

    float R_e = (float)R_e_d;
    float s_span  = (float)(s_end_d - s_start_d);
    float inv_r0  = 1.0f / (float)r0_d;
    float sin_view = sqrtf(fmaxf(0.0f, 1.0f - rd.z * rd.z));
    float sun_horiz = sun_d.x * rd.x + sun_d.y * rd.y;

    const int STEPS = (dist_m < 0.0f) ? 8 : 4;
    float ds = s_span / (float)STEPS;
    float od_r = 0.0f, od_m = 0.0f;
    float od_mwir = 0.0f, od_lwir = 0.0f;

    /* Exact cancellation-free curved-Earth altitude via double-precision residual at s_start */
    double alt0_d = (double)fmaxf(0.0f, cam_alt_m + atmo.datum_elev_m);
    double h_base_2r = alt0_d * (2.0 * R_e_d + alt0_d);
    double two_r0_mu = 2.0 * r0_d * mu_d;

    for (int i = 0; i < STEPS; ++i) {
        double s_d = s_start_d + ((double)i + 0.5) * (double)ds;
        double dr2 = h_base_2r + s_d * (s_d + two_r0_mu);
        float alt = (dr2 > 0.0) ? (float)(dr2 / (R_e_d + sqrt(R_e_d * R_e_d + dr2))) : 0.0f;

        float sin_ang = fminf(0.99f, (float)s_d * sin_view * inv_r0);
        float local_sun_mu = fmaxf(-1.0f, fminf(1.0f,
            sun_d.z * sqrtf(fmaxf(0.0f, 1.0f - sin_ang * sin_ang)) + sin_ang * sun_horiz));

        float rho_r  = __expf(-alt * (1.0f / 8500.0f));
        float rho_m  = __expf(-alt * (1.0f / 1400.0f));
        float rho_wv = __expf(-alt * (1.0f / 2200.0f));

        float step_r = rho_r * ds;
        float step_m = rho_m * ds;

        float or_mid = od_r + 0.5f * step_r;
        float om_mid = od_m + 0.5f * step_m;
        Spec6 T_view = {
            __expf(-(br.r * or_mid + bm.r * om_mid)),
            __expf(-(br.g * or_mid + bm.g * om_mid)),
            __expf(-(br.b * or_mid + bm.b * om_mid)),
            __expf(-(br.nir * or_mid + bm.nir * om_mid)),
            __expf(-(br.swir1 * or_mid + bm.swir1 * om_mid)),
            __expf(-(br.swir2 * or_mid + bm.swir2 * om_mid))
        };

        Spec6 T_sun = sun_transmittance_sphere(alt, local_sun_mu, R_e, atmo.haze_od);

        float ms_fill = 0.085f * fmaxf(0.0f, local_sun_mu + 0.25f);
        Spec6 scat_r = s6_scale(br, step_r * (pr + ms_fill));
        Spec6 scat_m = s6_scale(bm, step_m * mie_ssa * (pm + ms_fill * 0.6f));
        Spec6 insc = s6_mul(s6_mul(T_view, T_sun), s6_mul(sun_rad, s6_add(scat_r, scat_m)));
        res.inscatter = s6_add(res.inscatter, insc);

        float k_mwir = (3.2e-5f * rho_wv + 1.1e-5f * rho_r) * ds;
        float k_lwir = (2.4e-5f * rho_wv + 2.5e-6f * rho_r) * ds;
        float T_loc = atmo_temp_k(alt);
        float B_mw = planck_radiance_um(4.0f, T_loc);
        float B_lw = planck_radiance_um(10.5f, T_loc);
        res.L_mwir += __expf(-(od_mwir + 0.5f * k_mwir)) * (1.0f - __expf(-k_mwir)) * B_mw;
        res.L_lwir += __expf(-(od_lwir + 0.5f * k_lwir)) * (1.0f - __expf(-k_lwir)) * B_lw;

        od_r += step_r;
        od_m += step_m;
        od_mwir += k_mwir;
        od_lwir += k_lwir;
    }

    res.T = {
        __expf(-(br.r * od_r + bm.r * od_m)),
        __expf(-(br.g * od_r + bm.g * od_m)),
        __expf(-(br.b * od_r + bm.b * od_m)),
        __expf(-(br.nir * od_r + bm.nir * od_m)),
        __expf(-(br.swir1 * od_r + bm.swir1 * od_m)),
        __expf(-(br.swir2 * od_r + bm.swir2 * od_m))
    };
    res.T_mwir = __expf(-od_mwir);
    res.T_lwir = __expf(-od_lwir);
    return res;
}

/* 3D Volumetric Cumulus Cloud Density at ENU point `p` (m) */
__device__ __forceinline__ float cloud_density_at(
    Vec3 p_world, float z_agl, const BigskyAtmoParams& atmo, float time_s)
{
    if (atmo.flags & BIGSKY_ATMO_FLAG_NO_CLOUDS) return 0.0f;
    if (atmo.cloud_cov <= 0.001f || atmo.cloud_od <= 0.001f || atmo.cloud_thick_m <= 1.0f) return 0.0f;
    float h_frac = (z_agl - atmo.cloud_alt_m) / atmo.cloud_thick_m;
    if (h_frac <= 0.0f || h_frac >= 1.0f) return 0.0f;

    float scale = fmaxf(100.0f, atmo.cloud_scale_m);
    float wx = (p_world.x - atmo.cloud_wind_x * time_s) / scale;
    float wy = (p_world.y - atmo.cloud_wind_y * time_s) / scale;
    float wz = h_frac * 1.6f;

    /* Cumulus height shaping: flat base, rounded billowing tops */
    float shape = clamp01(h_frac / 0.16f) * clamp01((1.0f - h_frac) / 0.38f);
    float base_n = fbm3_dev(wx, wy, wz, 2, atmo.cloud_seed);
    float cov_thresh = 1.0f - clamp01(atmo.cloud_cov);
    float d = (base_n * shape - cov_thresh * 0.72f) * 2.5f;
    if (d <= 0.0f) return 0.0f;
    float detail = noise3_dev(wx * 3.7f, wy * 3.7f, wz * 3.7f, atmo.cloud_seed ^ 0x517cc1b7ull);
    return fmaxf(0.0f, d - (1.0f - detail) * 0.22f);
}

/* Fast cloud shadow transmittance from surface/cloud point toward sun */
__device__ __forceinline__ float cloud_sun_transmittance(
    Vec3 pos_world, float pos_alt_m, Vec3 sun_dir, const BigskyAtmoParams& atmo, float time_s, int steps = 3)
{
    if (atmo.flags & BIGSKY_ATMO_FLAG_NO_CLOUDS) return 1.0f;
    if (atmo.cloud_cov <= 0.001f || atmo.cloud_od <= 0.001f || sun_dir.z <= 0.02f) return 1.0f;
    float z0 = atmo.cloud_alt_m;
    float z1 = atmo.cloud_alt_m + atmo.cloud_thick_m;
    if (pos_alt_m >= z1) return 1.0f;
    float t0 = fmaxf(0.0f, (z0 - pos_alt_m) / sun_dir.z);
    float t1 = (z1 - pos_alt_m) / sun_dir.z;
    if (t1 <= t0) return 1.0f;
    float dt = (t1 - t0) / (float)steps;
    float sigma_scale = atmo.cloud_od / fmaxf(10.0f, atmo.cloud_thick_m);
    float tau = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float t = t0 + ((float)i + 0.5f) * dt;
        Vec3 sp = v3_add(pos_world, v3_mul(sun_dir, t));
        float d = cloud_density_at(sp, pos_alt_m + sun_dir.z * t, atmo, time_s);
        tau += d * sigma_scale * dt;
    }
    return __expf(-tau);
}

/* 3D Volumetric Cumulus Raymarch along [0, max_t] */
struct CloudMarch {
    float T;
    Spec6 inscatter;
    float lwir_emit;
    float mwir_emit;
};

__device__ __forceinline__ CloudMarch march_clouds(
    Vec3 ro, Vec3 rd, float max_t, float cam_alt_m,
    const BigskyAtmoParams& atmo, float time_s, DevRng& rng)
{
    CloudMarch cm;
    cm.T = 1.0f;
    cm.inscatter = s6_zero();
    cm.lwir_emit = 0.0f;
    cm.mwir_emit = 0.0f;

    if (atmo.flags & BIGSKY_ATMO_FLAG_NO_CLOUDS) return cm;
    if (atmo.cloud_cov <= 0.001f || atmo.cloud_od <= 0.001f || atmo.cloud_thick_m <= 1.0f) return cm;
    if (fabsf(rd.z) < 1e-4f) return cm;

    float z0 = atmo.cloud_alt_m;
    float z1 = atmo.cloud_alt_m + atmo.cloud_thick_m;
    float ta = (z0 - cam_alt_m) / rd.z;
    float tb = (z1 - cam_alt_m) / rd.z;
    float t_enter = fmaxf(0.0f, fminf(ta, tb));
    float t_exit  = fminf(max_t, fmaxf(ta, tb));
    if (t_exit <= t_enter + 0.5f) return cm;

    float span = fminf(t_exit - t_enter, 25000.0f);
    t_exit = t_enter + span;

    Vec3 sun_d = v3_norm(v3(atmo.sun_dir[0], atmo.sun_dir[1], atmo.sun_dir[2]));
    float cos_th = v3_dot(rd, sun_d);
    float phase = phase_dual_hg(cos_th);
    Spec6 sun_rad = {
        atmo.sun_rgb[0], atmo.sun_rgb[1], atmo.sun_rgb[2],
        atmo.sun_nir, atmo.sun_swir1 * 0.45f, atmo.sun_swir2 * 0.25f
    };
    Spec6 sky_fill = {
        atmo.sky_rgb[0] * 0.42f, atmo.sky_rgb[1] * 0.42f, atmo.sky_rgb[2] * 0.42f,
        atmo.sky_nir * 0.35f, 0.015f, 0.008f
    };

    const int STEPS = 8;
    float dt = span / (float)STEPS;
    float jitter = rng.next_f32();
    float sigma_scale = atmo.cloud_od / fmaxf(10.0f, atmo.cloud_thick_m);
    float T_cloud = atmo_temp_k(z0 + 0.65f * atmo.cloud_thick_m);
    float B_lw = planck_radiance_um(10.5f, T_cloud);
    float B_mw = planck_radiance_um(4.0f, T_cloud);

    for (int i = 0; i < STEPS && cm.T > 0.01f; ++i) {
        float t = t_enter + ((float)i + jitter) * dt;
        Vec3 sp = v3_add(ro, v3_mul(rd, t));
        float alt = cam_alt_m + rd.z * t;
        float d = cloud_density_at(sp, alt, atmo, time_s);
        if (d <= 1e-4f) continue;

        float seg_od = d * sigma_scale * dt;
        float step_T = __expf(-seg_od);
        float alpha = 1.0f - step_T;

        float sun_t = cloud_sun_transmittance(sp, alt, sun_d, atmo, time_s, 2);
        float powder = 1.0f - 0.55f * __expf(-2.0f * seg_od);
        float ms_boost = 0.5f * sun_t + 0.35f * sqrtf(sun_t) + 0.15f;
        Spec6 lit = s6_add(s6_scale(sun_rad, ms_boost * (0.45f + 2.2f * phase) * powder), sky_fill);
        cm.inscatter = s6_add(cm.inscatter, s6_scale(lit, cm.T * alpha));
        cm.lwir_emit += cm.T * alpha * B_lw;
        cm.mwir_emit += cm.T * alpha * B_mw;
        cm.T *= step_T;
    }
    return cm;
}

/* ============================================================================
 * Procedural Micro-Detail (All 12 MICRO_* Classes + Weathering + Water Waves)
 * ============================================================================ */

__device__ __forceinline__ void apply_micro_detail(
    const BigskyMaterial& mat,
    const BigskyInstanceDesc& inst,
    Vec3 pos, Vec3& n, Spec6& albedo, float& rough, float& temp_k,
    float time_s, const BigskyAtmoParams& atmo)
{
    uint32_t micro = mat.micro_detail;
    float strength = mat.bump_strength;
    float scale = (mat.bump_scale > 1e-3f) ? mat.bump_scale : 4.0f;

    Vec3 t, b;
    make_onb(n, t, b);

    if (micro == BIGSKY_MICRO_WATER_WAVE) {
        /* 6-component directional JONSWAP/Gerstner ocean/lake wave slope spectrum */
        const float kx[6] = { 0.42f, -0.31f,  0.88f,  1.45f, -2.10f,  3.80f};
        const float ky[6] = { 0.28f,  0.52f, -0.64f,  0.92f, -1.65f,  2.40f};
        const float amp[6]= { 0.048f, 0.036f, 0.022f, 0.014f, 0.008f, 0.0045f};
        const float spd[6]= { 2.1f,   2.5f,   3.4f,   4.3f,   5.2f,   6.8f};
        float dhdx = 0.0f, dhdy = 0.0f;
        float wind_boost = 0.6f + 0.08f * hypotf(atmo.cloud_wind_x, atmo.cloud_wind_y);
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            float ph = kx[w] * pos.x + ky[w] * pos.y - spd[w] * time_s;
            float c = __cosf(ph) * amp[w] * wind_boost;
            dhdx += kx[w] * c;
            dhdy += ky[w] * c;
        }
        n = v3_norm(v3(n.x - dhdx, n.y - dhdy, n.z));
    } else if (micro == BIGSKY_MICRO_BARK) {
        float n1 = noise3_dev(pos.x * scale * 2.5f, pos.y * scale * 2.5f, pos.z * scale * 0.45f, 101ull);
        float n2 = noise3_dev(pos.x * scale * 2.5f + 0.07f, pos.y * scale * 2.5f, pos.z * scale * 0.45f, 101ull);
        float n3 = noise3_dev(pos.x * scale * 2.5f, pos.y * scale * 2.5f + 0.07f, pos.z * scale * 0.45f, 101ull);
        float g1 = (n2 - n1) * 4.0f * strength;
        float g2 = (n3 - n1) * 4.0f * strength;
        n = v3_norm(v3_add(n, v3_add(v3_mul(t, g1), v3_mul(b, g2))));
        albedo = s6_scale(albedo, 0.80f + 0.40f * n1);
    } else if (micro == BIGSKY_MICRO_FOLIAGE) {
        float fn = noise3_dev(pos.x * 5.0f, pos.y * 5.0f, pos.z * 5.0f, 202ull);
        float gn = noise3_dev(pos.x * 13.0f, pos.y * 13.0f, pos.z * 13.0f, 303ull);
        n = v3_norm(v3_add(n, v3_add(v3_mul(t, (fn - 0.5f) * 0.55f), v3_mul(b, (gn - 0.5f) * 0.55f))));
        albedo = s6_scale(albedo, 0.82f + 0.36f * fn);
    } else if (micro == BIGSKY_MICRO_ROOF_SHINGLE) {
        float course = floorf(pos.z * 4.2f + pos.y * 1.2f);
        float frac = (pos.z * 4.2f + pos.y * 1.2f) - course;
        float tab = noise3_dev(floorf(pos.x * 3.0f + course * 0.5f), course, 0.0f, 404ull);
        float ridge = (frac < 0.14f) ? -0.35f : 0.05f;
        n = v3_norm(v3_add(n, v3_mul(b, ridge * strength)));
        albedo = s6_scale(albedo, 0.85f + 0.28f * tab);
    } else if (micro == BIGSKY_MICRO_CORRUGATED_METAL) {
        float rib = __cosf(pos.x * scale * 4.5f) * strength * 0.8f;
        n = v3_norm(v3_add(n, v3_mul(t, rib)));
    } else if (micro == BIGSKY_MICRO_URBAN_FACADE) {
        float bx = pos.x * 3.5f, bz = pos.z * 7.5f;
        float fx = bx - floorf(bx), fz = bz - floorf(bz);
        float mortar = (fx < 0.08f || fz < 0.10f) ? 1.0f : 0.0f;
        albedo = s6_scale(albedo, 1.0f - 0.25f * mortar);
        rough = clamp01(rough + 0.15f * mortar);
    } else if (micro == BIGSKY_MICRO_SNOW_SPARKLE) {
        float spk = noise3_dev(pos.x * 45.0f, pos.y * 45.0f, pos.z * 45.0f, 909ull);
        if (spk > 0.94f) {
            rough = fminf(rough, 0.06f);
        }
        float drift = noise3_dev(pos.x * 0.35f, pos.y * 0.35f, pos.z * 0.35f, 910ull);
        n = v3_norm(v3_add(n, v3_mul(t, (drift - 0.5f) * 0.18f)));
    } else if (micro == BIGSKY_MICRO_ASPHALT || micro == BIGSKY_MICRO_CONCRETE ||
               micro == BIGSKY_MICRO_SOIL_GRAVEL || micro == BIGSKY_MICRO_RUBBERED_TRACK) {
        float gr = noise3_dev(pos.x * scale * 2.0f, pos.y * scale * 2.0f, pos.z * scale * 2.0f, 505ull);
        float lg = noise3_dev(pos.x * 0.22f, pos.y * 0.22f, pos.z * 0.22f, 606ull);
        n = v3_norm(v3_add(n, v3_add(v3_mul(t, (gr - 0.5f) * 0.4f * strength),
                                     v3_mul(b, (lg - 0.5f) * 0.3f * strength))));
        albedo = s6_scale(albedo, 0.84f + 0.30f * (0.6f * lg + 0.4f * gr));
    }

    /* Instance tint (guard against zero-initialized default structs) */
    if (inst.tint_r > 0.0f || inst.tint_g > 0.0f || inst.tint_b > 0.0f) {
        albedo.r *= inst.tint_r;
        albedo.g *= inst.tint_g;
        albedo.b *= inst.tint_b;
    }

    /* Moisture darkening & wet specular sheen */
    float moist = clamp01(inst.moisture);
    if (moist > 0.001f) {
        float dark = 1.0f - moist * clamp01(mat.moisture_darkening) * 0.65f;
        albedo = s6_scale(albedo, dark);
        rough = fmaxf(0.05f, rough * (1.0f - 0.55f * moist));
    }

    /* Wildfire scorch charring & NIR vegetation red-edge collapse */
    float scorch = clamp01(inst.scorch);
    if (scorch > 0.001f) {
        Spec6 char_col = {0.032f, 0.030f, 0.028f, 0.048f, 0.065f, 0.075f};
        albedo = s6_lerp(albedo, char_col, scorch);
        rough = clamp01(rough + 0.25f * scorch);
    }

    /* Instance thermal override (e.g., wildfire ember / hot engine / snow-cooled) */
    if (inst.temp_k > 1.0f) {
        temp_k = inst.temp_k;
    }
}

/* ============================================================================
 * BSDF Evaluation & Sampling (GGX + Diffuse + Thin Foliage + Glass + Water)
 * ============================================================================ */

__device__ __forceinline__ float fresnel_schlick(float cos_theta, float f0) {
    float m = clamp01(1.0f - cos_theta);
    float m2 = m * m;
    return f0 + (1.0f - f0) * (m2 * m2 * m);
}

__device__ __forceinline__ float ggx_d(float ndoth, float alpha) {
    float a2 = alpha * alpha;
    float d = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(1e-7f, kPi * d * d);
}

__device__ __forceinline__ float ggx_g1(float ndotv, float alpha) {
    float a2 = alpha * alpha;
    return (2.0f * ndotv) / (ndotv + sqrtf(a2 + (1.0f - a2) * ndotv * ndotv));
}

__device__ __forceinline__ Spec6 eval_bsdf(
    const BigskyMaterial& mat, Spec6 albedo, Spec6 trans, float rough,
    Vec3 n, Vec3 wo, Vec3 wi)
{
    float ndotv = v3_dot(n, wo);
    float ndotl = v3_dot(n, wi);

    /* Thin foliage backside transmittance (translucent sunlit leaves/needles!) */
    if (ndotl <= 0.0f) {
        if (mat.mat_class == BIGSKY_MAT_CLASS_THIN_FOLIAGE && ndotv > 0.0f) {
            return s6_scale(trans, kInvPi * (-ndotl));
        }
        return s6_zero();
    }
    if (ndotv <= 1e-5f) return s6_zero();

    Vec3 h = v3_norm(v3_add(wo, wi));
    float ndoth = fmaxf(0.0f, v3_dot(n, h));
    float vdoth = fmaxf(0.0f, v3_dot(wo, h));

    float alpha = fmaxf(0.02f, rough * rough);
    float ior = (mat.ior > 1.0f) ? mat.ior : 1.5f;
    float f0_diel = (ior - 1.0f) / (ior + 1.0f);
    f0_diel *= f0_diel;

    float metal = clamp01(mat.metallic);
    float F_diel = fresnel_schlick(vdoth, f0_diel);
    float D = ggx_d(ndoth, alpha);
    float G = ggx_g1(ndotv, alpha) * ggx_g1(ndotl, alpha);
    float spec_geom = (D * G) / fmaxf(1e-5f, 4.0f * ndotv * ndotl);

    Spec6 F0 = s6_lerp(s6_splat(f0_diel), albedo, metal);
    float m5 = powf(clamp01(1.0f - vdoth), 5.0f);
    Spec6 F = {
        F0.r + (1.0f - F0.r) * m5, F0.g + (1.0f - F0.g) * m5, F0.b + (1.0f - F0.b) * m5,
        F0.nir + (1.0f - F0.nir) * m5, F0.swir1 + (1.0f - F0.swir1) * m5, F0.swir2 + (1.0f - F0.swir2) * m5
    };

    Spec6 spec = s6_scale(F, fminf(50.0f, spec_geom));
    Spec6 diff = s6_scale(albedo, kInvPi * (1.0f - metal) * (1.0f - F_diel));

    if (mat.mat_class == BIGSKY_MAT_CLASS_WATER) {
        /* Crisp specular sun glint + deep volume backscatter */
        return s6_scale(s6_add(spec, s6_scale(albedo, kInvPi * (1.0f - F_diel) * 0.45f)), ndotl);
    }
    if (mat.mat_class == BIGSKY_MAT_CLASS_THIN_GLASS) {
        return s6_scale(spec, ndotl);
    }

    /* Optional waxy cuticle / vehicle clearcoat */
    if (mat.coat_weight > 0.01f) {
        float ca = fmaxf(0.02f, mat.coat_roughness * mat.coat_roughness);
        float cD = ggx_d(ndoth, ca);
        float cG = ggx_g1(ndotv, ca) * ggx_g1(ndotl, ca);
        float cF = fresnel_schlick(vdoth, 0.04f) * mat.coat_weight;
        float coat = fminf(40.0f, cF * cD * cG / fmaxf(1e-5f, 4.0f * ndotv * ndotl));
        spec = s6_add(spec, s6_splat(coat));
    }

    return s6_scale(s6_add(diff, spec), ndotl);
}

__device__ __forceinline__ Vec3 sample_cosine_hemi(Vec3 n, DevRng& rng) {
    float u1 = rng.next_f32();
    float u2 = rng.next_f32();
    float r = sqrtf(u1);
    float phi = kTwoPi * u2;
    float x = r * __cosf(phi);
    float y = r * __sinf(phi);
    float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    Vec3 t, b;
    make_onb(n, t, b);
    return v3_norm(v3_add(v3_add(v3_mul(t, x), v3_mul(b, y)), v3_mul(n, z)));
}

__device__ __forceinline__ Vec3 sample_ggx_half(Vec3 n, float alpha, DevRng& rng) {
    float u1 = fminf(0.99999f, rng.next_f32());
    float u2 = rng.next_f32();
    float a2 = alpha * alpha;
    float cos_t = sqrtf((1.0f - u1) / (1.0f + (a2 - 1.0f) * u1));
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float phi = kTwoPi * u2;
    Vec3 t, b;
    make_onb(n, t, b);
    return v3_norm(v3_add(v3_add(v3_mul(t, sin_t * __cosf(phi)),
                                 v3_mul(b, sin_t * __sinf(phi))),
                          v3_mul(n, cos_t)));
}

/* ============================================================================
 * Camera Ray Generator (All 4 Lens Models + All 3 Shutter Modes + Micro-Jitter)
 * ============================================================================ */

__device__ __forceinline__ void undistort_brown_conrady(
    float xd, float yd, float k1, float k2, float p1, float p2, float k3,
    float& xu_out, float& yu_out)
{
    double x = (double)xd, y = (double)yd;
    for (int i = 0; i < 8; ++i) {
        double r2 = x * x + y * y;
        double f  = 1.0 + r2 * ((double)k1 + r2 * ((double)k2 + r2 * (double)k3));
        double u  = x * f + 2.0 * (double)p1 * x * y + (double)p2 * (r2 + 2.0 * x * x) - (double)xd;
        double v  = y * f + 2.0 * (double)p2 * x * y + (double)p1 * (r2 + 2.0 * y * y) - (double)yd;
        if (fabs(u) + fabs(v) < 1e-8) break;
        double df = 2.0 * ((double)k1 + r2 * (2.0 * (double)k2 + 3.0 * r2 * (double)k3));
        double a  = f + x * x * df + 2.0 * (double)p1 * y + 6.0 * (double)p2 * x;
        double b  = x * y * df + 2.0 * ((double)p1 * x + (double)p2 * y);
        double c  = f + y * y * df + 2.0 * (double)p2 * x + 6.0 * (double)p1 * y;
        double det = a * c - b * b;
        if (!(a > 0.0 && det > 1e-10)) break;
        x -= (c * u - b * v) / det;
        y -= (a * v - b * u) / det;
    }
    xu_out = (float)x;
    yu_out = (float)y;
}

__device__ __forceinline__ void generate_camera_ray(
    const BigskyCameraParams& cam, uint32_t px, uint32_t py, DevRng& rng,
    Vec3& ro_out, Vec3& rd_out, float& t_ray_out)
{
    float ux = (cam.spp > 1u) ? rng.next_f32() : 0.5f;
    float uy = (cam.spp > 1u) ? rng.next_f32() : 0.5f;
    float u_time = (cam.spp > 1u) ? rng.next_f32() : 0.5f;

    float w = (float)cam.width;
    float h = (float)cam.height;
    float row_frac = ((float)py + uy) / h;

    float dt_shutter = 0.0f;
    if (cam.shutter_mode == BIGSKY_SHUTTER_ROLLING) {
        dt_shutter = cam.exposure_s * (row_frac + (u_time - 0.5f) * 0.05f);
    } else if (cam.shutter_mode == BIGSKY_SHUTTER_PUSHBROOM_TDI) {
        dt_shutter = cam.exposure_s * row_frac;
    } else {
        dt_shutter = cam.exposure_s * (u_time - 0.5f);
    }
    t_ray_out = cam.time_s + dt_shutter;

    Vec3 cam_p = v3(cam.cam_pos[0] + cam.vel[0] * dt_shutter,
                    cam.cam_pos[1] + cam.vel[1] * dt_shutter,
                    cam.cam_pos[2] + cam.vel[2] * dt_shutter);
    Vec3 right = v3_norm(v3(cam.cam_right[0], cam.cam_right[1], cam.cam_right[2]));
    Vec3 up    = v3_norm(v3(cam.cam_up[0],    cam.cam_up[1],    cam.cam_up[2]));
    Vec3 fwd   = v3_norm(v3(cam.cam_fwd[0],   cam.cam_fwd[1],   cam.cam_fwd[2]));

    /* Platform micro-jitter perturbation (orbital reaction-wheel / gimbal PSD) */
    if (cam.jitter_urad > 0.0f) {
        float jrad = cam.jitter_urad * 1e-6f;
        float jx = jrad * (__sinf(37.0f * t_ray_out + 1.3f) * 0.6f + __cosf(113.0f * t_ray_out) * 0.4f);
        float jy = jrad * (__cosf(43.0f * t_ray_out + 2.7f) * 0.6f + __sinf(127.0f * t_ray_out) * 0.4f);
        fwd = v3_norm(v3_add(fwd, v3_add(v3_mul(right, jx), v3_mul(up, jy))));
        right = v3_norm(v3_cross(fwd, up));
        up = v3_cross(right, fwd);
    }

    float u = ((float)px + ux) / w - 0.5f;
    float v = 0.5f - ((float)py + uy) / h;
    float aspect = w / fmaxf(1.0f, h);

    if (cam.lens_model == BIGSKY_LENS_ORTHO) {
        float gsd = (cam.ortho_gsd_m > 0.0f) ? cam.ortho_gsd_m : 1.0f;
        float ox = ((float)px + ux - 0.5f * w) * gsd;
        float oy = (0.5f * h - ((float)py + uy)) * gsd;
        ro_out = v3_add(cam_p, v3_add(v3_mul(right, ox), v3_mul(up, oy)));
        rd_out = fwd;
    } else if (cam.lens_model == BIGSKY_LENS_FISHEYE) {
        float r_max = 0.5f * ((cam.vfov_rad > 1e-4f) ? cam.vfov_rad : 1.5707963f);
        float fx = 2.0f * u * aspect;
        float fy = 2.0f * v;
        float rad = hypotf(fx, fy);
        float theta = fminf(kPi * 0.99f, rad * r_max);
        float phi = atan2f(fy, fx);
        Vec3 radial = v3_add(v3_mul(right, __cosf(phi)), v3_mul(up, __sinf(phi)));
        ro_out = cam_p;
        rd_out = v3_norm(v3_add(v3_mul(fwd, __cosf(theta)), v3_mul(radial, __sinf(theta))));
    } else {
        float vfov = (cam.vfov_rad > 1e-4f) ? cam.vfov_rad : 0.78539816f;
        float tan_h = tanf(0.5f * vfov);
        float sx = 2.0f * u * aspect * tan_h;
        float sy = 2.0f * v * tan_h;
        if (cam.lens_model == BIGSKY_LENS_BROWN_CONRADY) {
            undistort_brown_conrady(sx, sy, cam.k1, cam.k2, cam.p1, cam.p2, cam.k3, sx, sy);
        }
        ro_out = cam_p;
        rd_out = v3_norm(v3_add(fwd, v3_add(v3_mul(right, sx), v3_mul(up, sy))));
    }
}

/* ============================================================================
 * Kernel 1: Full Multispectral + Thermal Path Tracer Kernel
 * ============================================================================ */

__global__ void trace_spectral_kernel(
    SceneGpuView sc,
    BigskyCameraParams cam,
    BigskyAtmoParams atmo,
    float* __restrict__ out_rgb,
    float* __restrict__ out_nir,
    float* __restrict__ out_swir1,
    float* __restrict__ out_swir2,
    float* __restrict__ out_mwir,
    float* __restrict__ out_lwir_k,
    float* __restrict__ out_albedo,
    float* __restrict__ out_normal,
    float* __restrict__ out_depth,
    uint32_t* __restrict__ out_sem_id,
    uint32_t* __restrict__ out_inst_id)
{
    uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= cam.width || py >= cam.height) return;
    uint64_t pix = (uint64_t)py * (uint64_t)cam.width + (uint64_t)px;

    uint32_t spp = (cam.spp > 0u) ? cam.spp : 1u;
    uint32_t max_b = (cam.max_bounces > 0u) ? cam.max_bounces : 1u;
    if (max_b > 8u) max_b = 8u;

    Vec3 sun_dir = v3_norm(v3(atmo.sun_dir[0], atmo.sun_dir[1], atmo.sun_dir[2]));
    Spec6 sun_rad = {
        fmaxf(0.0f, atmo.sun_rgb[0]), fmaxf(0.0f, atmo.sun_rgb[1]), fmaxf(0.0f, atmo.sun_rgb[2]),
        fmaxf(0.0f, atmo.sun_nir), fmaxf(0.0f, atmo.sun_swir1), fmaxf(0.0f, atmo.sun_swir2)
    };
    float R_e = (atmo.earth_radius_m > 1e5f) ? atmo.earth_radius_m : 6371008.7714f;

    Spec6 acc_spec = s6_zero();
    float acc_mwir = 0.0f;
    float acc_lwir = 0.0f;
    Vec3  acc_albedo = v3(0.0f, 0.0f, 0.0f);
    Vec3  acc_normal = v3(0.0f, 0.0f, 0.0f);
    float acc_depth = 0.0f;
    uint32_t prim_sem = BIGSKY_SEM_BACKGROUND;
    uint32_t prim_inst = 0u;

    for (uint32_t s = 0u; s < spp; ++s) {
        DevRng rng;
        rng.state = splitmix64_dev(cam.seed ^ (pix * 0x9e3779b97f4a7c15ull) ^ ((uint64_t)s * 0xbf58476d1ce4e5b9ull));

        Vec3 ro, rd;
        float t_ray;
        generate_camera_ray(cam, px, py, rng, ro, rd, t_ray);

        Spec6 throughput = s6_splat(1.0f);
        Spec6 L_sample = s6_zero();
        float L_mwir = 0.0f;
        float L_lwir = 0.0f;
        float thermal_weight = 1.0f;
        float cur_alt = cam.cam_alt_m;

        for (uint32_t bounce = 0u; bounce < max_b; ++bounce) {
            TraceHit hit = trace_closest(sc, ro, rd, 1e-4f, 1e20f);

            if (!hit.hit) {
                /* Ray escaped to sky / orbital limb / space */
                Spec6 env;
                if (bounce == 0u) {
                    AtmoSegment sky = eval_atmosphere(cur_alt, rd, -1.0f, atmo);
                    CloudMarch cm = march_clouds(ro, rd, 1e9f, cur_alt, atmo, t_ray, rng);
                    env = s6_add(s6_scale(sky.inscatter, cm.T), cm.inscatter);
                    float sun_cos = v3_dot(rd, sun_dir);
                    if (sun_cos > 0.999985f) {
                        env = s6_add(env, s6_scale(s6_mul(sun_rad, sky.T), cm.T * 12.0f));
                    }
                    L_mwir += thermal_weight * (cm.mwir_emit + cm.T * sky.L_mwir);
                    L_lwir += thermal_weight * (cm.lwir_emit + cm.T * sky.L_lwir);
                    acc_depth += 1e30f;
                    if (s == 0u) {
                        prim_sem = (cm.T < 0.5f) ? BIGSKY_SEM_CLOUD : BIGSKY_SEM_BACKGROUND;
                        prim_inst = 0u;
                    }
                } else {
                    /* Fast analytic hemisphere diffuse sky dome for indirect GI bounces
                     * (no solar lobe here so NEE direct sun is never double-counted) */
                    float up = clamp01(rd.z * 0.5f + 0.5f);
                    float horiz = 0.35f + 0.65f * up;
                    env = {
                        atmo.sky_rgb[0] * horiz,
                        atmo.sky_rgb[1] * horiz,
                        atmo.sky_rgb[2] * horiz,
                        atmo.sky_nir * horiz,
                        0.015f * horiz, 0.006f * horiz
                    };
                }
                L_sample = s6_add(L_sample, s6_mul(throughput, env));
                break;
            }

            /* Reconstruct world hit point, smooth normal, & material properties */
            const BigskyInstanceDesc& inst = sc.instances[hit.inst_idx];
            const BigskyTriPrim& tri = sc.tris[hit.tri_idx];

            Vec3 hit_p = v3_add(ro, v3_mul(rd, hit.t));
            float hit_alt = fmaxf(0.0f, cur_alt + rd.z * hit.t);

            float b0 = 1.0f - hit.u - hit.v;
            Vec3 n_loc = v3(
                b0 * tri.n0[0] + hit.u * tri.n1[0] + hit.v * tri.n2[0],
                b0 * tri.n0[1] + hit.u * tri.n1[1] + hit.v * tri.n2[1],
                b0 * tri.n0[2] + hit.u * tri.n1[2] + hit.v * tri.n2[2]);
            if (v3_len_sq(n_loc) < 1e-12f) {
                Vec3 e1 = v3(tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2]);
                Vec3 e2 = v3(tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2]);
                n_loc = v3_cross(e1, e2);
            }
            Vec3 n_world = v3_norm(mat4_inv_transpose_dir(inst.world_to_local, n_loc));
            if (v3_dot(n_world, rd) > 0.0f) {
                n_world = v3_mul(n_world, -1.0f);
            }

            uint32_t mat_id = (inst.mat_override != 0u && inst.mat_override != 0xFFFFFFFFu)
                              ? inst.mat_override : tri.mat_id;
            uint32_t sem_id = (inst.sem_override != 0u && inst.sem_override != 0xFFFFFFFFu)
                              ? inst.sem_override : tri.sem_id;
            const BigskyMaterial& mat = (mat_id < sc.n_mats) ? sc.mats[mat_id] : sc.mats[0];

            Spec6 albedo = mat16_to_spec6(mat.reflectance);
            Spec6 trans  = mat16_to_spec6(mat.transmittance);
            float rough  = clamp01(mat.roughness);
            float temp_k = (mat.base_temp_k > 1.0f) ? mat.base_temp_k : 294.0f;

            apply_micro_detail(mat, inst, hit_p, n_world, albedo, rough, temp_k, t_ray, atmo);

            /* Aerial perspective + intervening volumetric clouds on primary/long rays */
            AtmoSegment seg;
            CloudMarch cm;
            cm.T = 1.0f; cm.inscatter = s6_zero(); cm.lwir_emit = 0.0f; cm.mwir_emit = 0.0f;
            if (bounce == 0u || hit.t > 200.0f) {
                seg = eval_atmosphere(cur_alt, rd, hit.t, atmo);
                cm  = march_clouds(ro, rd, hit.t, cur_alt, atmo, t_ray, rng);
                Spec6 path_in = s6_add(s6_scale(seg.inscatter, cm.T), cm.inscatter);
                L_sample = s6_add(L_sample, s6_mul(throughput, path_in));
                throughput = s6_scale(s6_mul(throughput, seg.T), cm.T);

                L_mwir += thermal_weight * (cm.mwir_emit + cm.T * seg.L_mwir);
                L_lwir += thermal_weight * (cm.lwir_emit + cm.T * seg.L_lwir);
                thermal_weight *= cm.T;
            } else {
                seg.T_mwir = 1.0f;
                seg.T_lwir = 1.0f;
            }

            if (bounce == 0u) {
                acc_albedo = v3_add(acc_albedo, v3(albedo.r, albedo.g, albedo.b));
                acc_normal = v3_add(acc_normal, n_world);
                acc_depth += hit.t;
                if (s == 0u) {
                    prim_sem = (cm.T < 0.35f) ? BIGSKY_SEM_CLOUD : sem_id;
                    prim_inst = inst.instance_id;
                }
            }

            /* Exact Planck thermal emission (MWIR 4.0 um & LWIR 10.5 um) + ember glow */
            float emiss = clamp01((mat.thermal_emissivity > 0.0f) ? mat.thermal_emissivity : 0.94f);
            float B_mw = planck_radiance_um(4.0f, temp_k);
            float B_lw = planck_radiance_um(10.5f, temp_k);
            L_mwir += thermal_weight * seg.T_mwir * emiss * B_mw;
            L_lwir += thermal_weight * seg.T_lwir * emiss * B_lw;
            /* Downwelling sky LWIR reflected by low-emissivity surfaces (metals, water) */
            float sky_lw_ref = planck_radiance_um(10.5f, 255.0f);
            L_lwir += thermal_weight * seg.T_lwir * (1.0f - emiss) * sky_lw_ref;
            thermal_weight *= (1.0f - emiss) * seg.T_lwir;

            /* Incandescent active wildfire / hot ember visible+NIR+SWIR emission (charred scar + active flame ribbons) */
            if (mat.mat_class == BIGSKY_MAT_CLASS_EMISSIVE || temp_k > 650.0f) {
                float glow = fmaxf(0.0f, (temp_k - 600.0f) / 480.0f);
                float coarse = noise3_dev(hit_p.x * 0.035f, hit_p.y * 0.035f, 1.3f, 701ull);
                float fine = noise3_dev(hit_p.x * 0.18f, hit_p.y * 0.18f, t_ray * 3.0f, 777ull);
                float ribbon = 1.0f - fabsf(2.0f * coarse - 1.0f);
                float ft = clamp01((ribbon * 0.72f + fine * 0.35f - 0.42f) / 0.50f);
                float flame_mask = ft * ft * (3.0f - 2.0f * ft);
                float g2 = glow * glow * (0.06f + 1.35f * flame_mask * flame_mask);
                Spec6 em_s = {2.2f * g2, 0.42f * g2, 0.03f * g2, 2.8f * g2, 5.2f * g2, 6.8f * g2};
                L_sample = s6_add(L_sample, s6_mul(throughput, em_s));
            }

            /* Next-Event Estimation (Direct Sun + Cloud Shadow + Solar Transmittance) */
            Vec3 wo = v3_mul(rd, -1.0f);
            Vec3 ldir = sun_dir;
            if (spp > 1u) {
                /* Jitter across 0.53 deg solar disk */
                Vec3 st, sb;
                make_onb(sun_dir, st, sb);
                float r_s = 0.00465f * sqrtf(rng.next_f32());
                float phi_s = kTwoPi * rng.next_f32();
                ldir = v3_norm(v3_add(sun_dir, v3_add(v3_mul(st, r_s * __cosf(phi_s)),
                                                      v3_mul(sb, r_s * __sinf(phi_s)))));
            }
            float ndotl = v3_dot(n_world, ldir);
            bool can_see_sun = (ndotl > 0.0f) || (mat.mat_class == BIGSKY_MAT_CLASS_THIN_FOLIAGE);
            if (can_see_sun && ldir.z > -0.05f) {
                float eps_off = fmaxf(2e-4f, 1e-4f * hit.t);
                Vec3 sh_orig = v3_add(hit_p, v3_mul(n_world, (ndotl >= 0.0f) ? eps_off : -eps_off));
                if (!trace_occluded(sc, sh_orig, ldir, 1e-4f, 1e12f)) {
                    float c_sh = cloud_sun_transmittance(hit_p, hit_alt, ldir, atmo, t_ray, 3);
                    Spec6 T_sun = sun_transmittance_sphere(
                        hit_alt + atmo.datum_elev_m, ldir.z, R_e, atmo.haze_od);
                    Spec6 f_bsdf = eval_bsdf(mat, albedo, trans, rough, n_world, wo, ldir);
                    Spec6 direct = s6_scale(s6_mul(f_bsdf, s6_mul(sun_rad, T_sun)), c_sh);
                    L_sample = s6_add(L_sample, s6_mul(throughput, direct));
                }
            }

            if (bounce + 1u >= max_b) break;

            /* Sample indirect bounce direction */
            float eps_off = fmaxf(2e-4f, 1e-4f * hit.t);
            Vec3 next_dir;
            Spec6 weight;
            float ndotv = fmaxf(1e-4f, v3_dot(n_world, wo));
            float ior = (mat.ior > 1.0f) ? mat.ior : 1.5f;
            float f0 = (ior - 1.0f) / (ior + 1.0f);
            f0 *= f0;
            float F = fresnel_schlick(ndotv, f0);

            if (mat.mat_class == BIGSKY_MAT_CLASS_THIN_GLASS) {
                if (rng.next_f32() < F) {
                    next_dir = v3_reflect(rd, n_world);
                    weight = s6_splat(1.0f);
                    ro = v3_add(hit_p, v3_mul(n_world, eps_off));
                } else {
                    next_dir = rd;
                    weight = trans;
                    ro = v3_add(hit_p, v3_mul(n_world, -eps_off));
                }
            } else if (mat.mat_class == BIGSKY_MAT_CLASS_WATER) {
                float p_spec = clamp01(fmaxf(0.15f, F));
                if (rng.next_f32() < p_spec) {
                    Vec3 h = sample_ggx_half(n_world, fmaxf(0.02f, rough * rough), rng);
                    next_dir = v3_reflect(rd, h);
                    if (v3_dot(next_dir, n_world) <= 0.0f) break;
                    weight = s6_splat(F / p_spec);
                } else {
                    next_dir = sample_cosine_hemi(n_world, rng);
                    weight = s6_scale(albedo, (1.0f - F) / (1.0f - p_spec));
                }
                ro = v3_add(hit_p, v3_mul(n_world, eps_off));
            } else {
                float metal = clamp01(mat.metallic);
                float p_spec = fmaxf(0.05f, fminf(0.95f, fmaxf(metal, F)));
                if (rng.next_f32() < p_spec) {
                    float alpha = fmaxf(0.02f, rough * rough);
                    Vec3 h = sample_ggx_half(n_world, alpha, rng);
                    next_dir = v3_reflect(rd, h);
                    if (v3_dot(next_dir, n_world) <= 0.0f) break;
                    float vdoth = fmaxf(0.0f, v3_dot(wo, h));
                    float Fh = fresnel_schlick(vdoth, f0);
                    Spec6 F_spec = s6_lerp(s6_splat(Fh), albedo, metal);
                    weight = s6_scale(F_spec, 1.0f / p_spec);
                    ro = v3_add(hit_p, v3_mul(n_world, eps_off));
                } else if (mat.mat_class == BIGSKY_MAT_CLASS_THIN_FOLIAGE && rng.next_f32() < 0.32f) {
                    next_dir = sample_cosine_hemi(v3_mul(n_world, -1.0f), rng);
                    weight = s6_scale(trans, 1.0f / (0.32f * (1.0f - p_spec)));
                    ro = v3_add(hit_p, v3_mul(n_world, -eps_off));
                } else {
                    next_dir = sample_cosine_hemi(n_world, rng);
                    weight = s6_scale(albedo, (1.0f - metal) * (1.0f - F) / (1.0f - p_spec));
                    ro = v3_add(hit_p, v3_mul(n_world, eps_off));
                }
            }

            throughput = s6_mul(throughput, weight);
            rd = v3_norm(next_dir);
            cur_alt = hit_alt;

            /* Unbiased Russian Roulette after bounce 1 */
            if (bounce >= 1u) {
                float p_surv = fmaxf(0.05f, fminf(0.95f, s6_max(throughput)));
                if (rng.next_f32() > p_surv) break;
                throughput = s6_scale(throughput, 1.0f / p_surv);
            }
        }

        acc_spec = s6_add(acc_spec, L_sample);
        acc_mwir += L_mwir;
        acc_lwir += L_lwir;
    }

    float inv_spp = 1.0f / (float)spp;
    float r = safe_finite(acc_spec.r * inv_spp);
    float g = safe_finite(acc_spec.g * inv_spp);
    float b = safe_finite(acc_spec.b * inv_spp);
    float nir   = safe_finite(acc_spec.nir * inv_spp);
    float swir1 = safe_finite(acc_spec.swir1 * inv_spp);
    float swir2 = safe_finite(acc_spec.swir2 * inv_spp);
    float mwir  = safe_finite(acc_mwir * inv_spp);
    float lwir_rad = safe_finite(acc_lwir * inv_spp);
    float lwir_k = (lwir_rad > 1e-9f)
        ? safe_finite(inverse_planck_temp_k_um(10.5f, lwir_rad), 200.0f)
        : 0.0f;

    out_rgb[pix * 3u + 0u] = fmaxf(0.0f, r);
    out_rgb[pix * 3u + 1u] = fmaxf(0.0f, g);
    out_rgb[pix * 3u + 2u] = fmaxf(0.0f, b);
    out_nir[pix]           = fmaxf(0.0f, nir);
    out_swir1[pix]         = fmaxf(0.0f, swir1);
    out_swir2[pix]         = fmaxf(0.0f, swir2);
    out_mwir[pix]          = fmaxf(0.0f, mwir);
    out_lwir_k[pix]        = fmaxf(0.0f, lwir_k);

    out_albedo[pix * 3u + 0u] = safe_finite(acc_albedo.x * inv_spp);
    out_albedo[pix * 3u + 1u] = safe_finite(acc_albedo.y * inv_spp);
    out_albedo[pix * 3u + 2u] = safe_finite(acc_albedo.z * inv_spp);

    Vec3 n_avg = (v3_dot(acc_normal, acc_normal) > 1e-12f) ? v3_norm(acc_normal) : v3(0.0f, 0.0f, 1.0f);
    out_normal[pix * 3u + 0u] = safe_finite(n_avg.x);
    out_normal[pix * 3u + 1u] = safe_finite(n_avg.y);
    out_normal[pix * 3u + 2u] = safe_finite(n_avg.z, 1.0f);

    out_depth[pix]   = safe_finite(acc_depth * inv_spp, 1e30f);
    out_sem_id[pix]  = prim_sem;
    out_inst_id[pix] = prim_inst;
}

/* ============================================================================
 * Kernel 2: Spinning / Solid-State LiDAR Ray-Bundle Tracer
 * ============================================================================ */

__device__ __forceinline__ float sample_mat_refl_at_nm(const BigskyMaterial& mat, float nm) {
    const float wl[16] = {
        400.0f, 440.0f, 480.0f, 520.0f, 560.0f, 600.0f,
        640.0f, 680.0f, 720.0f, 780.0f, 850.0f, 950.0f,
        1610.0f, 2200.0f, 4000.0f, 10500.0f
    };
    if (nm <= wl[0]) return mat.reflectance[0];
    if (nm >= wl[15]) return mat.reflectance[15];
    for (int i = 0; i < 15; ++i) {
        if (nm <= wl[i + 1]) {
            float t = (nm - wl[i]) / (wl[i + 1] - wl[i]);
            return mat.reflectance[i] + (mat.reflectance[i + 1] - mat.reflectance[i]) * t;
        }
    }
    return mat.reflectance[10];
}

__global__ void lidar_trace_kernel(
    SceneGpuView sc,
    uint64_t n_rays,
    const float* __restrict__ ray_origins,
    const float* __restrict__ ray_dirs,
    float tmin,
    float tmax,
    float beam_wavelength_nm,
    float* __restrict__ out_range,
    float* __restrict__ out_intensity,
    uint32_t* __restrict__ out_sem_id,
    uint32_t* __restrict__ out_inst_id)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;

    Vec3 ro = v3(ray_origins[i * 3u + 0u], ray_origins[i * 3u + 1u], ray_origins[i * 3u + 2u]);
    Vec3 rd = v3_norm(v3(ray_dirs[i * 3u + 0u], ray_dirs[i * 3u + 1u], ray_dirs[i * 3u + 2u]));

    TraceHit hit = trace_closest(sc, ro, rd, tmin, tmax);
    if (!hit.hit) {
        out_range[i]     = -1.0f;
        out_intensity[i] = 0.0f;
        out_sem_id[i]    = BIGSKY_SEM_BACKGROUND;
        out_inst_id[i]   = 0u;
        return;
    }

    const BigskyInstanceDesc& inst = sc.instances[hit.inst_idx];
    const BigskyTriPrim& tri = sc.tris[hit.tri_idx];
    float b0 = 1.0f - hit.u - hit.v;
    Vec3 n_loc = v3(
        b0 * tri.n0[0] + hit.u * tri.n1[0] + hit.v * tri.n2[0],
        b0 * tri.n0[1] + hit.u * tri.n1[1] + hit.v * tri.n2[1],
        b0 * tri.n0[2] + hit.u * tri.n1[2] + hit.v * tri.n2[2]);
    if (v3_len_sq(n_loc) < 1e-12f) {
        Vec3 e1 = v3(tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2]);
        Vec3 e2 = v3(tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2]);
        n_loc = v3_cross(e1, e2);
    }
    Vec3 n_world = v3_norm(mat4_inv_transpose_dir(inst.world_to_local, n_loc));
    float cos_inc = fabsf(v3_dot(n_world, rd));

    uint32_t mat_id = (inst.mat_override != 0u && inst.mat_override != 0xFFFFFFFFu)
                      ? inst.mat_override : tri.mat_id;
    uint32_t sem_id = (inst.sem_override != 0u && inst.sem_override != 0xFFFFFFFFu)
                      ? inst.sem_override : tri.sem_id;
    const BigskyMaterial& mat = (mat_id < sc.n_mats) ? sc.mats[mat_id] : sc.mats[0];

    float refl = clamp01(sample_mat_refl_at_nm(mat, (beam_wavelength_nm > 100.0f) ? beam_wavelength_nm : 905.0f));
    /* Calibrated LiDAR retro-return: Lambertian + retro-specular + 2-way air extinction */
    float retro_spec = (mat.mat_class == BIGSKY_MAT_CLASS_WATER || mat.mat_class == BIGSKY_MAT_CLASS_CONDUCTOR)
                       ? powf(cos_inc, 24.0f) * (1.0f - clamp01(mat.roughness)) * 0.6f : 0.0f;
    float two_way_att = __expf(-2.0f * 4.5e-5f * hit.t);
    float intensity = clamp01((refl * cos_inc + retro_spec) * two_way_att);

    out_range[i]     = hit.t;
    out_intensity[i] = intensity;
    out_sem_id[i]    = sem_id;
    out_inst_id[i]   = inst.instance_id;
}

static SceneGpu* lookup_scene(uint64_t handle) {
    if (handle == 0u) return nullptr;
    std::lock_guard<std::mutex> lock(g_scene_map_mutex);
    auto it = g_scenes.find(handle);
    return (it != g_scenes.end()) ? it->second : nullptr;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C ABI Entrypoints (Device Info, Scene Cache, Kernel 1, Kernel 2)
 * ============================================================================ */

extern "C" {

int32_t bigsky_cuda_available(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_err("No CUDA device available", err);
        return 0;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        set_err("cudaGetDeviceProperties failed", err);
        return 0;
    }
    return 1;
}

int32_t bigsky_cuda_device_info(
    char*     name_out,
    uint64_t  name_cap,
    uint64_t* vram_bytes_out,
    int32_t*  sm_count_out)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_err("No CUDA device available", err);
        return -1;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        set_err("cudaGetDeviceProperties failed", err);
        return -2;
    }
    if (name_out && name_cap > 0u) {
        snprintf(name_out, (size_t)name_cap, "%s", prop.name);
    }
    if (vram_bytes_out) *vram_bytes_out = (uint64_t)prop.totalGlobalMem;
    if (sm_count_out)   *sm_count_out   = (int32_t)prop.multiProcessorCount;
    return 0;
}

void bigsky_cuda_sync(void) {
    (void)cudaDeviceSynchronize();
}

const char* bigsky_cuda_last_error(void) {
    return g_last_err;
}

uint64_t bigsky_cuda_scene_upload(
    const BigskyTriPrim*  tris,
    uint64_t              n_tris,
    const BigskyBvhNode*  blas_nodes,
    uint64_t              n_blas_nodes,
    const uint32_t*       blas_node_offsets,
    const uint32_t*       blas_tri_offsets,
    uint64_t              n_blases,
    const BigskyMaterial* mats,
    uint64_t              n_mats)
{
    if (!tris || n_tris == 0u || !blas_nodes || n_blas_nodes == 0u ||
        !blas_node_offsets || !blas_tri_offsets || n_blases == 0u) {
        set_err("Invalid null or empty BLAS input to bigsky_cuda_scene_upload");
        return 0u;
    }

    SceneGpu* sc = new (std::nothrow) SceneGpu();
    if (!sc) {
        set_err("Host allocation failed for SceneGpu");
        return 0u;
    }

    BigskyMaterial fallback_mat;
    memset(&fallback_mat, 0, sizeof(fallback_mat));
    for (int i = 0; i < 16; ++i) fallback_mat.reflectance[i] = 0.35f;
    fallback_mat.roughness = 0.72f;
    fallback_mat.ior = 1.5f;
    fallback_mat.thermal_emissivity = 0.94f;
    fallback_mat.base_temp_k = 294.0f;

    const BigskyMaterial* use_mats = (mats && n_mats > 0u) ? mats : &fallback_mat;
    uint64_t use_n_mats = (mats && n_mats > 0u) ? n_mats : 1u;

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&sc->d_tris, (size_t)n_tris * sizeof(BigskyTriPrim))) != cudaSuccess ||
        (err = cudaMalloc(&sc->d_blas_nodes, (size_t)n_blas_nodes * sizeof(BigskyBvhNode))) != cudaSuccess ||
        (err = cudaMalloc(&sc->d_blas_node_offsets, (size_t)n_blases * sizeof(uint32_t))) != cudaSuccess ||
        (err = cudaMalloc(&sc->d_blas_tri_offsets, (size_t)n_blases * sizeof(uint32_t))) != cudaSuccess ||
        (err = cudaMalloc(&sc->d_mats, (size_t)use_n_mats * sizeof(BigskyMaterial))) != cudaSuccess) {
        set_err("cudaMalloc failed in bigsky_cuda_scene_upload", err);
        sc->release_all();
        delete sc;
        return 0u;
    }

    if ((err = cudaMemcpy(sc->d_tris, tris, (size_t)n_tris * sizeof(BigskyTriPrim), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (err = cudaMemcpy(sc->d_blas_nodes, blas_nodes, (size_t)n_blas_nodes * sizeof(BigskyBvhNode), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (err = cudaMemcpy(sc->d_blas_node_offsets, blas_node_offsets, (size_t)n_blases * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (err = cudaMemcpy(sc->d_blas_tri_offsets, blas_tri_offsets, (size_t)n_blases * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (err = cudaMemcpy(sc->d_mats, use_mats, (size_t)use_n_mats * sizeof(BigskyMaterial), cudaMemcpyHostToDevice)) != cudaSuccess) {
        set_err("cudaMemcpy failed in bigsky_cuda_scene_upload", err);
        sc->release_all();
        delete sc;
        return 0u;
    }

    sc->n_tris       = n_tris;
    sc->n_blas_nodes = n_blas_nodes;
    sc->n_blases     = n_blases;
    sc->n_mats       = use_n_mats;

    uint64_t handle = g_next_scene_handle.fetch_add(1u);
    std::lock_guard<std::mutex> lock(g_scene_map_mutex);
    g_scenes[handle] = sc;
    return handle;
}

int32_t bigsky_cuda_scene_update_tlas(
    uint64_t                  scene_handle,
    const BigskyInstanceDesc* instances,
    uint64_t                  n_instances,
    const BigskyBvhNode*      tlas_nodes,
    uint64_t                  n_tlas_nodes,
    const uint32_t*           tlas_inst_indices,
    uint64_t                  n_tlas_indices)
{
    SceneGpu* sc = lookup_scene(scene_handle);
    if (!sc) {
        set_err("Invalid scene_handle in bigsky_cuda_scene_update_tlas");
        return -1;
    }
    std::lock_guard<std::mutex> lock(sc->op_mutex);
    cudaError_t err = cudaSuccess;

    if (n_instances > 0u) {
        if (!instances) return -2;
        if (n_instances > sc->cap_instances) {
            cudaFree(sc->d_instances);
            sc->d_instances = nullptr;
            sc->cap_instances = 0u;
            err = cudaMalloc(&sc->d_instances, (size_t)n_instances * sizeof(BigskyInstanceDesc));
            if (err != cudaSuccess) { set_err("cudaMalloc instances failed", err); return -3; }
            sc->cap_instances = n_instances;
        }
        err = cudaMemcpy(sc->d_instances, instances, (size_t)n_instances * sizeof(BigskyInstanceDesc),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { set_err("cudaMemcpy instances failed", err); return -4; }
    }
    sc->n_instances = n_instances;

    if (n_tlas_nodes > 0u && tlas_nodes) {
        if (n_tlas_nodes > sc->cap_tlas_nodes) {
            cudaFree(sc->d_tlas_nodes);
            sc->d_tlas_nodes = nullptr;
            sc->cap_tlas_nodes = 0u;
            err = cudaMalloc(&sc->d_tlas_nodes, (size_t)n_tlas_nodes * sizeof(BigskyBvhNode));
            if (err != cudaSuccess) { set_err("cudaMalloc tlas_nodes failed", err); return -5; }
            sc->cap_tlas_nodes = n_tlas_nodes;
        }
        err = cudaMemcpy(sc->d_tlas_nodes, tlas_nodes, (size_t)n_tlas_nodes * sizeof(BigskyBvhNode),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { set_err("cudaMemcpy tlas_nodes failed", err); return -6; }
        sc->n_tlas_nodes = n_tlas_nodes;
    } else {
        sc->n_tlas_nodes = 0u;
    }

    if (n_tlas_indices > 0u && tlas_inst_indices) {
        if (n_tlas_indices > sc->cap_tlas_indices) {
            cudaFree(sc->d_tlas_indices);
            sc->d_tlas_indices = nullptr;
            sc->cap_tlas_indices = 0u;
            err = cudaMalloc(&sc->d_tlas_indices, (size_t)n_tlas_indices * sizeof(uint32_t));
            if (err != cudaSuccess) { set_err("cudaMalloc tlas_indices failed", err); return -7; }
            sc->cap_tlas_indices = n_tlas_indices;
        }
        err = cudaMemcpy(sc->d_tlas_indices, tlas_inst_indices, (size_t)n_tlas_indices * sizeof(uint32_t),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { set_err("cudaMemcpy tlas_indices failed", err); return -8; }
        sc->n_tlas_indices = n_tlas_indices;
    } else {
        sc->n_tlas_indices = 0u;
    }
    return 0;
}

void bigsky_cuda_scene_free(uint64_t scene_handle) {
    if (scene_handle == 0u) return;
    SceneGpu* sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_scene_map_mutex);
        auto it = g_scenes.find(scene_handle);
        if (it != g_scenes.end()) {
            sc = it->second;
            g_scenes.erase(it);
        }
    }
    if (sc) {
        sc->release_all();
        delete sc;
    }
}

int32_t bigsky_cuda_trace_spectral(
    uint64_t                  scene_handle,
    const BigskyCameraParams* cam,
    const BigskyAtmoParams*   atmo,
    float*                    out_rgb,
    float*                    out_nir,
    float*                    out_swir1,
    float*                    out_swir2,
    float*                    out_mwir,
    float*                    out_lwir_k,
    float*                    out_albedo,
    float*                    out_normal,
    float*                    out_depth,
    uint32_t*                 out_sem_id,
    uint32_t*                 out_inst_id)
{
    SceneGpu* sc = lookup_scene(scene_handle);
    if (!sc || !cam || !atmo || cam->width == 0u || cam->height == 0u) {
        set_err("Invalid arguments to bigsky_cuda_trace_spectral");
        return -1;
    }

    uint64_t npix = (uint64_t)cam->width * (uint64_t)cam->height;
    std::lock_guard<std::mutex> lock(sc->op_mutex);
    if (!sc->ensure_pixels(npix)) {
        set_err("Failed to allocate GPU pixel output buffers");
        return -2;
    }

    dim3 block(16, 16);
    dim3 grid((cam->width + 15u) / 16u, (cam->height + 15u) / 16u);
    trace_spectral_kernel<<<grid, block>>>(
        sc->view(), *cam, *atmo,
        sc->d_rgb, sc->d_nir, sc->d_swir1, sc->d_swir2, sc->d_mwir, sc->d_lwir_k,
        sc->d_albedo, sc->d_normal, sc->d_depth, sc->d_sem_id, sc->d_inst_id);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        set_err("trace_spectral_kernel launch failed", err);
        return -3;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        set_err("trace_spectral_kernel sync failed", err);
        return -4;
    }

    size_t f1 = (size_t)npix * sizeof(float);
    size_t f3 = (size_t)npix * 3u * sizeof(float);
    size_t u1 = (size_t)npix * sizeof(uint32_t);

    if (out_rgb    && cudaMemcpy(out_rgb,    sc->d_rgb,     f3, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_nir    && cudaMemcpy(out_nir,    sc->d_nir,     f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_swir1  && cudaMemcpy(out_swir1,  sc->d_swir1,   f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_swir2  && cudaMemcpy(out_swir2,  sc->d_swir2,   f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_mwir   && cudaMemcpy(out_mwir,   sc->d_mwir,    f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_lwir_k && cudaMemcpy(out_lwir_k, sc->d_lwir_k,  f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_albedo && cudaMemcpy(out_albedo, sc->d_albedo,  f3, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_normal && cudaMemcpy(out_normal, sc->d_normal,  f3, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_depth  && cudaMemcpy(out_depth,  sc->d_depth,   f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_sem_id && cudaMemcpy(out_sem_id, sc->d_sem_id,  u1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_inst_id && cudaMemcpy(out_inst_id, sc->d_inst_id, u1, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    return 0;
}

int32_t bigsky_cuda_lidar_trace(
    uint64_t     scene_handle,
    uint64_t     n_rays,
    const float* ray_origins,
    const float* ray_dirs,
    float        tmin,
    float        tmax,
    float        beam_wavelength_nm,
    float*       out_range,
    float*       out_intensity,
    uint32_t*    out_sem_id,
    uint32_t*    out_inst_id)
{
    SceneGpu* sc = lookup_scene(scene_handle);
    if (!sc || n_rays == 0u || !ray_origins || !ray_dirs) {
        set_err("Invalid arguments to bigsky_cuda_lidar_trace");
        return -1;
    }

    std::lock_guard<std::mutex> lock(sc->op_mutex);
    if (!sc->ensure_lidar(n_rays)) {
        set_err("Failed to allocate GPU LiDAR buffers");
        return -2;
    }

    size_t f1 = (size_t)n_rays * sizeof(float);
    size_t f3 = (size_t)n_rays * 3u * sizeof(float);
    size_t u1 = (size_t)n_rays * sizeof(uint32_t);

    if (cudaMemcpy(sc->d_lidar_orig, ray_origins, f3, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(sc->d_lidar_dir, ray_dirs, f3, cudaMemcpyHostToDevice) != cudaSuccess) {
        set_err("cudaMemcpy H2D failed in bigsky_cuda_lidar_trace");
        return -3;
    }

    uint32_t threads = 256u;
    uint32_t blocks = (uint32_t)((n_rays + threads - 1u) / threads);
    lidar_trace_kernel<<<blocks, threads>>>(
        sc->view(), n_rays, sc->d_lidar_orig, sc->d_lidar_dir,
        tmin, tmax, beam_wavelength_nm,
        sc->d_lidar_range, sc->d_lidar_int, sc->d_lidar_sem, sc->d_lidar_inst);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("lidar_trace_kernel launch failed", err); return -4; }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { set_err("lidar_trace_kernel sync failed", err); return -5; }

    if (out_range     && cudaMemcpy(out_range,     sc->d_lidar_range, f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -6;
    if (out_intensity && cudaMemcpy(out_intensity, sc->d_lidar_int,   f1, cudaMemcpyDeviceToHost) != cudaSuccess) return -6;
    if (out_sem_id    && cudaMemcpy(out_sem_id,    sc->d_lidar_sem,   u1, cudaMemcpyDeviceToHost) != cudaSuccess) return -6;
    if (out_inst_id   && cudaMemcpy(out_inst_id,   sc->d_lidar_inst,  u1, cudaMemcpyDeviceToHost) != cudaSuccess) return -6;
    return 0;
}

} /* extern "C" */
