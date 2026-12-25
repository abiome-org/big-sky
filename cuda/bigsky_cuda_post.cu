#include "bigsky_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <mutex>
#include <vector>

namespace {

static constexpr int MAX_KERNEL_RADIUS = 64;

struct PostScratch {
    uint64_t cap = 0;
    float4*   d_buf0    = nullptr;
    float4*   d_buf1    = nullptr;
    float4*   d_native  = nullptr;
    float*    d_guide   = nullptr;
    float*    d_weights = nullptr;
    float*    d_rgb_out = nullptr;
    float*    d_nir_out = nullptr;
    uint8_t*  d_srgb    = nullptr;
    uint16_t* d_adc     = nullptr;

    void release() {
        cudaFree(d_buf0);    d_buf0 = nullptr;
        cudaFree(d_buf1);    d_buf1 = nullptr;
        cudaFree(d_native);  d_native = nullptr;
        cudaFree(d_guide);   d_guide = nullptr;
        cudaFree(d_weights); d_weights = nullptr;
        cudaFree(d_rgb_out); d_rgb_out = nullptr;
        cudaFree(d_nir_out); d_nir_out = nullptr;
        cudaFree(d_srgb);    d_srgb = nullptr;
        cudaFree(d_adc);     d_adc = nullptr;
        cap = 0;
    }

    bool ensure(uint64_t n) {
        if (n <= cap && d_buf0 != nullptr) return true;
        release();
        if (cudaMalloc(&d_buf0, (size_t)n * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&d_buf1, (size_t)n * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&d_native, (size_t)n * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&d_guide, (size_t)n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_weights, (size_t)(MAX_KERNEL_RADIUS + 1) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_rgb_out, (size_t)n * 3u * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_nir_out, (size_t)n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_srgb, (size_t)n * 3u * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&d_adc, (size_t)n * 4u * sizeof(uint16_t)) != cudaSuccess) {
            release();
            return false;
        }
        cap = n;
        return true;
    }
};

std::mutex g_post_mutex;
PostScratch g_post_scratch;

/* Exact Philox-4x32-10 bijection (Salmon et al. 2011) for deterministic GPU noise */
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, ctr.x);
        uint32_t lo0 = M0 * ctr.x;
        uint32_t hi1 = __umulhi(M1, ctr.z);
        uint32_t lo1 = M1 * ctr.z;
        uint4 next;
        next.x = hi1 ^ ctr.y ^ key.x;
        next.y = lo1;
        next.z = hi0 ^ ctr.w ^ key.y;
        next.w = lo0;
        ctr = next;
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_unit_f32(uint32_t u) {
    return (float)(u >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 box_muller_pair(uint32_t a, uint32_t b) {
    float u1 = fmaxf(1e-7f, u32_to_unit_f32(a));
    float u2 = u32_to_unit_f32(b);
    float rad = sqrtf(-2.0f * logf(u1));
    float ang = 6.28318530718f * u2;
    return make_float2(rad * cosf(ang), rad * sinf(ang));
}

__device__ __forceinline__ float clamp01(float x) {
    return fmaxf(0.0f, fminf(1.0f, x));
}

__device__ __forceinline__ float smoothstep_dev(float e0, float e1, float x) {
    float t = clamp01((x - e0) / fmaxf(1e-12f, e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ int reflect_idx(int p, int extent) {
    if (extent <= 1) return 0;
    if (p >= 0 && p < extent) return p;
    p = (p < 0 ? -1 - p : p) % (2 * extent);
    return (p < extent) ? p : (2 * extent - 1 - p);
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 f4_sub(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
__device__ __forceinline__ float4 f4_mul(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 f4_lerp(float4 a, float4 b, float t) {
    return make_float4(a.x + (b.x - a.x) * t,
                       a.y + (b.y - a.y) * t,
                       a.z + (b.z - a.z) * t,
                       a.w + (b.w - a.w) * t);
}

/* Pack planar/RGB3 + optional NIR into contiguous float4 buffer */
__global__ void pack_rgbn_kernel(
    uint64_t n, const float* __restrict__ rgb, const float* __restrict__ nir,
    float4* __restrict__ out)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = fmaxf(0.0f, rgb[i * 3u + 0u]);
    float g = fmaxf(0.0f, rgb[i * 3u + 1u]);
    float b = fmaxf(0.0f, rgb[i * 3u + 2u]);
    float ir = nir ? fmaxf(0.0f, nir[i]) : (0.299f * r + 0.587f * g + 0.114f * b);
    out[i] = make_float4(r, g, b, ir);
}

/* Separable 1D symmetric convolution with reflected boundaries and optional
 * panchromatic contrast-stopping guide (matches src/render/sensor.cpp!). */
__global__ void convolve_1d_kernel(
    int w, int h, int axis, int radius,
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    const float* __restrict__ weights,
    const float* __restrict__ guide)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int i = y * w + x;
    int extent = axis ? h : w;
    int stride = axis ? w : 1;
    int p = axis ? y : x;

    float4 center = src[i];
    float4 acc = f4_mul(center, weights[0]);
    float g_center = guide ? guide[i] : 0.0f;

    for (int j = 1; j <= radius; ++j) {
        float wj = weights[j];
        int q0 = reflect_idx(p - j, extent);
        int q1 = reflect_idx(p + j, extent);
        int k0 = i + (q0 - p) * stride;
        int k1 = i + (q1 - p) * stride;

        float4 s0 = src[k0];
        float4 s1 = src[k1];
        if (guide) {
            float g0 = guide[k0];
            float c0 = fabsf(g0 - g_center) / fmaxf(0.01f, g0 + g_center);
            float keep0 = smoothstep_dev(0.005f, 0.035f, c0);
            s0 = f4_lerp(s0, center, keep0);

            float g1 = guide[k1];
            float c1 = fabsf(g1 - g_center) / fmaxf(0.01f, g1 + g_center);
            float keep1 = smoothstep_dev(0.005f, 0.035f, c1);
            s1 = f4_lerp(s1, center, keep1);
        }
        acc = f4_add(acc, f4_mul(f4_add(s0, s1), wj));
    }
    dst[i] = acc;
}

__global__ void blend_adjacency_kernel(
    uint64_t n, float frac,
    const float4* __restrict__ orig,
    float4* __restrict__ inout_blurred)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    inout_blurred[i] = f4_lerp(orig[i], inout_blurred[i], frac);
}

__global__ void build_pan_guide_kernel(
    uint64_t n, float4 path_rad,
    const float4* __restrict__ ms,
    float* __restrict__ guide)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 s = f4_sub(ms[i], path_rad);
    float pan = 0.25f * (fmaxf(0.0f, s.x) + fmaxf(0.0f, s.y) + fmaxf(0.0f, s.z) + fmaxf(0.0f, s.w));
    guide[i] = pan;
}

/* Troy Sobotka AgX tone mapper (inset -> log2 -> 6th-order sigmoid -> outset) */
__device__ __forceinline__ float agx_sigmoid(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return  15.5f    * x4 * x2
          - 40.14f   * x4 * x
          + 31.96f   * x4
          -  6.868f  * x2 * x
          +  0.4298f * x2
          +  0.1191f * x
          -  0.00232f;
}

__device__ __forceinline__ float3 tonemap_agx(float3 c) {
    /* AgX inset matrix */
    float r = fmaxf(1e-10f, 0.84247906f * c.x + 0.07843360f * c.y + 0.07922375f * c.z);
    float g = fmaxf(1e-10f, 0.04232824f * c.x + 0.87846864f * c.y + 0.07916613f * c.z);
    float b = fmaxf(1e-10f, 0.04237565f * c.x + 0.07843360f * c.y + 0.87914297f * c.z);

    /* Log2 encode in [-12.47393, 4.026069] */
    const float min_ev = -12.47393f;
    const float inv_span = 1.0f / (4.026069f - min_ev);
    r = agx_sigmoid(clamp01((log2f(r) - min_ev) * inv_span));
    g = agx_sigmoid(clamp01((log2f(g) - min_ev) * inv_span));
    b = agx_sigmoid(clamp01((log2f(b) - min_ev) * inv_span));

    /* AgX outset matrix */
    float or_ =  1.19687900f * r - 0.09802088f * g - 0.09902974f * b;
    float og_ = -0.05289685f * r + 1.15190313f * g - 0.09896118f * b;
    float ob_ = -0.05297164f * r - 0.09804345f * g + 1.15107367f * b;

    /* Subtle punchy look curve (AgX base contrast) */
    or_ = powf(clamp01(or_), 1.08f);
    og_ = powf(clamp01(og_), 1.08f);
    ob_ = powf(clamp01(ob_), 1.08f);
    return make_float3(or_, og_, ob_);
}

__device__ __forceinline__ float maxar_curve_ch(float v) {
    v = fmaxf(0.0f, v);
    float mapped = (v * (2.25f * v + 0.12f)) / (v * (2.15f * v + 0.82f) + 0.06f);
    return clamp01(mapped);
}

/* Maxar commercial satellite imagery color profile */
__device__ __forceinline__ float3 tonemap_maxar(float3 c) {
    /* Subtle commercial EO toe + shoulder S-curve + vibrant chroma */
    float r = maxar_curve_ch(c.x * 1.12f);
    float g = maxar_curve_ch(c.y * 1.10f);
    float b = maxar_curve_ch(c.z * 1.06f);
    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float sat = 1.12f;
    r = clamp01(luma + (r - luma) * sat);
    g = clamp01(luma + (g - luma) * sat);
    b = clamp01(luma + (b - luma) * sat);
    return make_float3(r, g, b);
}

__device__ __forceinline__ float apply_detector_channel(
    float val, float max_r, float prnu_s, float gain, float read_noise_e,
    float levels, float g_shot, float g_prnu, uint16_t* dn_out)
{
    float v = fmaxf(0.0f, val) * (1.0f + prnu_s * g_prnu);
    float norm = v / max_r;
    if (gain > 0.0f) {
        float sig_e = fmaxf(0.0f, norm * gain);
        float sigma_e = sqrtf(sig_e + read_noise_e * read_noise_e);
        norm = fmaxf(0.0f, norm + (g_shot * sigma_e) / gain);
    }
    if (levels > 0.0f) {
        float q = floorf(clamp01(norm) * levels + 0.5f);
        if (dn_out) *dn_out = (uint16_t)q;
        return (q / levels) * max_r;
    } else {
        if (dn_out) *dn_out = (uint16_t)lrintf(clamp01(norm) * 65535.0f);
        return norm * max_r;
    }
}

__device__ __forceinline__ uint8_t linear_to_srgb_u8(float x) {
    x = clamp01(x);
    float s = (x <= 0.0031308f) ? (12.92f * x) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
    int v = (int)lrintf(clamp01(s) * 255.0f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/* Final stage: local-range-clamped MTF sharpening + Philox PRNU/Poisson/read noise +
 * 11..14-bit ADC quantization + AgX/Maxar/Maxar-Pan tone mapping. */
__global__ void detector_finalize_kernel(
    BigskySensorPostParams p,
    const float4* __restrict__ ms,
    const float4* __restrict__ native,
    float* __restrict__ out_rgb_lin,
    float* __restrict__ out_nir_lin,
    uint8_t* __restrict__ out_srgb_u8,
    uint16_t* __restrict__ out_adc_u16)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= (int)p.width || y >= (int)p.height) return;

    int w = (int)p.width;
    int h = (int)p.height;
    int i = y * w + x;
    float4 bands = ms[i];

    /* Local-range-clamped MTF compensation sharpening */
    if (p.sharpen_strength > 0.0f && native != nullptr) {
        int iL = (x > 0) ? (i - 1) : i;
        int iR = (x + 1 < w) ? (i + 1) : i;
        int iU = (y > 0) ? (i - w) : i;
        int iD = (y + 1 < h) ? (i + w) : i;

        float4 nC = native[i];
        float4 nL = native[iL], nR = native[iR], nU = native[iU], nD = native[iD];
        float4 lo = make_float4(
            fminf(nC.x, fminf(fminf(nL.x, nR.x), fminf(nU.x, nD.x))),
            fminf(nC.y, fminf(fminf(nL.y, nR.y), fminf(nU.y, nD.y))),
            fminf(nC.z, fminf(fminf(nL.z, nR.z), fminf(nU.z, nD.z))),
            fminf(nC.w, fminf(fminf(nL.w, nR.w), fminf(nU.w, nD.w))));
        float4 hi = make_float4(
            fmaxf(nC.x, fmaxf(fmaxf(nL.x, nR.x), fmaxf(nU.x, nD.x))),
            fmaxf(nC.y, fmaxf(fmaxf(nL.y, nR.y), fmaxf(nU.y, nD.y))),
            fmaxf(nC.z, fmaxf(fmaxf(nL.z, nR.z), fmaxf(nU.z, nD.z))),
            fmaxf(nC.w, fmaxf(fmaxf(nL.w, nR.w), fmaxf(nU.w, nD.w))));

        float4 nb = f4_mul(f4_add(f4_add(ms[iL], ms[iR]), f4_add(ms[iU], ms[iD])), 0.25f);
        float4 surf = make_float4(
            bands.x - p.path_rgb[0],
            bands.y - p.path_rgb[1],
            bands.z - p.path_rgb[2],
            bands.w - p.path_nir);
        float signal = 0.2126f * surf.x + 0.7152f * surf.y + 0.0722f * surf.z;
        float detail = 0.2126f * (bands.x - nb.x) + 0.7152f * (bands.y - nb.y) + 0.0722f * (bands.z - nb.z);
        float sh_gain = fmaxf(-0.5f, fminf(0.5f, p.sharpen_strength * detail / fmaxf(0.01f, signal)));
        bands = f4_add(bands, f4_mul(surf, sh_gain));
        bands.x = fmaxf(lo.x, fminf(hi.x, bands.x));
        bands.y = fmaxf(lo.y, fminf(hi.y, bands.y));
        bands.z = fmaxf(lo.z, fminf(hi.z, bands.z));
        bands.w = fmaxf(lo.w, fminf(hi.w, bands.w));
    }

    /* Deterministic Philox-4x32-10 PRNU + Poisson-shot + read noise */
    uint2 key = make_uint2((uint32_t)(p.seed & 0xFFFFFFFFu), (uint32_t)(p.seed >> 32));
    uint4 r_shot = philox4x32_10(make_uint4((uint32_t)i, 0x1337u, (uint32_t)x, (uint32_t)y), key);
    uint4 r_prnu = philox4x32_10(make_uint4((uint32_t)x, (uint32_t)y, 0x50F7u, 0xA5A5u), key);

    float2 n_rg = box_muller_pair(r_shot.x, r_shot.y);
    float2 n_bi = box_muller_pair(r_shot.z, r_shot.w);
    float2 pr_rg = box_muller_pair(r_prnu.x, r_prnu.y);
    float2 pr_bi = box_muller_pair(r_prnu.z, r_prnu.w);

    float prnu_s = fmaxf(0.0f, p.prnu_sigma);
    float gain = 0.0f;
    if (p.snr_ref > 0.0f) {
        float snr = p.snr_ref;
        float rd = fmaxf(0.0f, p.read_noise_e);
        gain = 0.5f * snr * (snr + hypotf(snr, 2.0f * rd)) / 0.30f;
    }

    float max_rgb = (p.max_radiance_rgb > 1e-6f) ? p.max_radiance_rgb : 1.0f;
    float max_nir = (p.max_radiance_nir > 1e-6f) ? p.max_radiance_nir : 1.0f;
    uint32_t bd = (p.bit_depth > 16u) ? 16u : p.bit_depth;
    float levels = (bd > 0u) ? (float)((1u << bd) - 1u) : 0.0f;

    uint16_t dn_r = 0, dn_g = 0, dn_b = 0, dn_n = 0;
    float r_det = apply_detector_channel(bands.x, max_rgb, prnu_s, gain, p.read_noise_e, levels, n_rg.x, pr_rg.x, &dn_r);
    float g_det = apply_detector_channel(bands.y, max_rgb, prnu_s, gain, p.read_noise_e, levels, n_rg.y, pr_rg.y, &dn_g);
    float b_det = apply_detector_channel(bands.z, max_rgb, prnu_s, gain, p.read_noise_e, levels, n_bi.x, pr_bi.x, &dn_b);
    float n_det = apply_detector_channel(bands.w, max_nir, prnu_s, gain, p.read_noise_e, levels, n_bi.y, pr_bi.y, &dn_n);

    if (out_rgb_lin) {
        out_rgb_lin[i * 3u + 0u] = r_det;
        out_rgb_lin[i * 3u + 1u] = g_det;
        out_rgb_lin[i * 3u + 2u] = b_det;
    }
    if (out_nir_lin) {
        out_nir_lin[i] = n_det;
    }
    if (out_adc_u16) {
        out_adc_u16[i * 4u + 0u] = dn_r;
        out_adc_u16[i * 4u + 1u] = dn_g;
        out_adc_u16[i * 4u + 2u] = dn_b;
        out_adc_u16[i * 4u + 3u] = dn_n;
    }
    if (out_srgb_u8) {
        float exp_g = (p.exposure_gain > 0.0f) ? p.exposure_gain : 1.0f;
        float3 col = make_float3(r_det * exp_g, g_det * exp_g, b_det * exp_g);
        float3 tm;
        if (p.tone_map_mode == BIGSKY_TONEMAP_AGX) {
            tm = tonemap_agx(col);
        } else if (p.tone_map_mode == BIGSKY_TONEMAP_MAXAR) {
            tm = tonemap_maxar(col);
        } else if (p.tone_map_mode == BIGSKY_TONEMAP_MAXAR_PAN) {
            float pan_v = (0.26f * r_det + 0.42f * g_det + 0.14f * b_det + 0.18f * n_det) * exp_g;
            float3 pv = tonemap_maxar(make_float3(pan_v, pan_v, pan_v));
            tm = make_float3(pv.y, pv.y, pv.y);
        } else {
            tm = make_float3(clamp01(col.x), clamp01(col.y), clamp01(col.z));
        }
        out_srgb_u8[i * 3u + 0u] = linear_to_srgb_u8(tm.x);
        out_srgb_u8[i * 3u + 1u] = linear_to_srgb_u8(tm.y);
        out_srgb_u8[i * 3u + 2u] = linear_to_srgb_u8(tm.z);
    }
}

/* Host helper: parity-normalized Nyquist-calibrated 1D Gaussian kernel (matches sensor.cpp) */
static std::vector<float> build_mtf_weights(float mtf, float pitch) {
    if (mtf >= 0.9999f) return {};
    mtf = fmaxf(1e-4f, fminf(0.9999f, mtf));
    float sigma = sqrtf(-2.0f * logf(mtf)) / 3.14159265359f * pitch;
    float response = powf(mtf, pitch * pitch);
    int radius = (int)ceilf(4.0f * sigma);
    if (radius < 1) radius = 1;
    if (radius > MAX_KERNEL_RADIUS) radius = MAX_KERNEL_RADIUS;

    std::vector<float> w((size_t)radius + 1u, 0.0f);
    float sum[2] = {0.0f, 0.0f};
    for (int i = 0; i <= radius; ++i) {
        w[(size_t)i] = expf(-0.5f * (float)(i * i - (i & 1)) / (sigma * sigma));
        sum[i & 1] += w[(size_t)i] * (i ? 2.0f : 1.0f);
    }
    for (int i = 0; i <= radius; ++i) {
        float target = 0.5f * (1.0f + ((i & 1) ? -response : response));
        w[(size_t)i] *= (sum[i & 1] > 1e-12f) ? (target / sum[i & 1]) : 0.0f;
    }
    return w;
}

static std::vector<float> build_gaussian_weights(float sigma) {
    if (sigma < 0.25f) return {};
    int radius = (int)ceilf(3.0f * sigma);
    if (radius < 1) radius = 1;
    if (radius > MAX_KERNEL_RADIUS) radius = MAX_KERNEL_RADIUS;
    std::vector<float> w((size_t)radius + 1u, 0.0f);
    float sum = 0.0f;
    for (int i = 0; i <= radius; ++i) {
        w[(size_t)i] = expf(-0.5f * (float)(i * i) / (sigma * sigma));
        sum += w[(size_t)i] * (i ? 2.0f : 1.0f);
    }
    for (int i = 0; i <= radius; ++i) w[(size_t)i] /= sum;
    return w;
}

static bool run_separable(
    int w, int h,
    const std::vector<float>& weights,
    float4* d_in_out, float4* d_tmp,
    float* d_weights, const float* d_guide)
{
    if (weights.empty()) return true;
    int radius = (int)weights.size() - 1;
    if (cudaMemcpy(d_weights, weights.data(), weights.size() * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    dim3 block(16, 16);
    dim3 grid((w + 15) / 16, (h + 15) / 16);
    convolve_1d_kernel<<<grid, block>>>(w, h, 0, radius, d_in_out, d_tmp, d_weights, d_guide);
    convolve_1d_kernel<<<grid, block>>>(w, h, 1, radius, d_tmp, d_in_out, d_weights, d_guide);
    return cudaGetLastError() == cudaSuccess;
}

} /* anonymous namespace */

extern "C" {

int32_t bigsky_cuda_sensor_post(
    const BigskySensorPostParams* params,
    const float*                  in_rgb,
    const float*                  in_nir,
    float*                        out_rgb_lin,
    float*                        out_nir_lin,
    uint8_t*                      out_srgb_u8,
    uint16_t*                     out_adc_u16)
{
    if (!params || !in_rgb || params->width == 0u || params->height == 0u) return -1;
    uint64_t n = (uint64_t)params->width * (uint64_t)params->height;
    int w = (int)params->width;
    int h = (int)params->height;

    std::lock_guard<std::mutex> lock(g_post_mutex);
    if (!g_post_scratch.ensure(n)) return -2;
    auto& sc = g_post_scratch;

    if (cudaMemcpy(sc.d_rgb_out, in_rgb, (size_t)n * 3u * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return -3;
    }
    if (in_nir) {
        if (cudaMemcpy(sc.d_nir_out, in_nir, (size_t)n * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return -3;
        }
    }

    uint32_t threads = 256u;
    uint32_t blocks1d = (uint32_t)((n + threads - 1u) / threads);
    pack_rgbn_kernel<<<blocks1d, threads>>>(n, sc.d_rgb_out, in_nir ? sc.d_nir_out : nullptr, sc.d_buf0);

    /* Stage 1: Atmospheric adjacency scatter */
    if (params->adjacency_frac > 1e-5f && params->adjacency_sigma_px >= 0.25f) {
        if (cudaMemcpy(sc.d_native, sc.d_buf0, (size_t)n * sizeof(float4),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            return -4;
        }
        auto adj_w = build_gaussian_weights(params->adjacency_sigma_px);
        if (!run_separable(w, h, adj_w, sc.d_buf0, sc.d_buf1, sc.d_weights, nullptr)) return -5;
        blend_adjacency_kernel<<<blocks1d, threads>>>(
            n, fminf(0.5f, params->adjacency_frac), sc.d_native, sc.d_buf0);
    }

    /* Save pre-MTF native buffer for range-clamped sharpening */
    if (params->sharpen_strength > 0.0f) {
        if (cudaMemcpy(sc.d_native, sc.d_buf0, (size_t)n * sizeof(float4),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            return -4;
        }
    }

    /* Stage 2: Native optical MTF / PSF */
    float mtf = (params->mtf_nyquist > 0.0f && params->mtf_nyquist <= 1.0f)
                ? params->mtf_nyquist : 1.0f;
    if (mtf < 0.9999f) {
        auto pan_w = build_mtf_weights(mtf, 1.0f);
        if (!run_separable(w, h, pan_w, sc.d_buf0, sc.d_buf1, sc.d_weights, nullptr)) return -5;
    }

    /* Stage 3: Guided pansharpening (when pansharpen_ratio > 1) */
    if (params->pansharpen_ratio > 1.01f && mtf < 0.9999f) {
        float pitch = fminf(16.0f, params->pansharpen_ratio);
        float4 path_rad = make_float4(
            params->path_rgb[0], params->path_rgb[1], params->path_rgb[2], params->path_nir);
        build_pan_guide_kernel<<<blocks1d, threads>>>(n, path_rad, sc.d_buf0, sc.d_guide);
        float residual = fminf(0.999f, mtf / powf(mtf, 1.0f / (pitch * pitch)));
        auto ms_w = build_mtf_weights(residual, pitch);
        if (!run_separable(w, h, ms_w, sc.d_buf0, sc.d_buf1, sc.d_weights, sc.d_guide)) return -5;
    }

    /* Stage 4: Sharpening + Philox PRNU/Poisson/read noise + ADC + AgX/Maxar tonemap */
    dim3 block2d(16, 16);
    dim3 grid2d((w + 15) / 16, (h + 15) / 16);
    detector_finalize_kernel<<<grid2d, block2d>>>(
        *params,
        sc.d_buf0,
        (params->sharpen_strength > 0.0f) ? sc.d_native : nullptr,
        out_rgb_lin ? sc.d_rgb_out : nullptr,
        out_nir_lin ? sc.d_nir_out : nullptr,
        out_srgb_u8 ? sc.d_srgb : nullptr,
        out_adc_u16 ? sc.d_adc : nullptr);

    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaDeviceSynchronize() != cudaSuccess) return -7;

    if (out_rgb_lin && cudaMemcpy(out_rgb_lin, sc.d_rgb_out, (size_t)n * 3u * sizeof(float),
                                  cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    if (out_nir_lin && cudaMemcpy(out_nir_lin, sc.d_nir_out, (size_t)n * sizeof(float),
                                  cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    if (out_srgb_u8 && cudaMemcpy(out_srgb_u8, sc.d_srgb, (size_t)n * 3u * sizeof(uint8_t),
                                  cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    if (out_adc_u16 && cudaMemcpy(out_adc_u16, sc.d_adc, (size_t)n * 4u * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
    return 0;
}

} /* extern "C" */
