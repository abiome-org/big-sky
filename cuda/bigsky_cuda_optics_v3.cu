#include "sierra_wave_optics.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <vector>

/* Wave-Optics Camera & Orbital Pushbroom Detector v3.
 *
 * The model, its units, and its calibration are documented once, in
 * `pkg/optics/wave_optics.blood`. Functions here keep the names used there and
 * must keep the same arithmetic: `cuda/test_wave_optics.c` and
 * `pkg/optics/wave_optics_tests.blood` check both against one probe table. */

namespace {

constexpr int   MAX_LEVELS        = 9;
constexpr int   MAX_KERNEL_RADIUS = 32;
constexpr int   TDI_SAMPLES       = 8;
constexpr int   MS_RATIO          = 4;
constexpr int   THERMAL_MODES     = 16;
constexpr int   WHEEL_MODES       = 12;
constexpr float MAX_RADIANCE      = 1048576.0f;
constexpr float SPIKE_AIRY_WIDTHS = 200.0f;
constexpr float BLACK_DN          = 64.0f;
constexpr float MS_WELL_GAIN      = 4.0f;
constexpr float PI_F              = 3.14159265358979323846f;
constexpr float TAU_F             = 6.28318530717958647692f;
constexpr float DEG_TO_RAD        = 0.01745329251994329577f;

#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__

/* ----------------------------------------------------------------------------
 * Small helpers
 * -------------------------------------------------------------------------- */

HD float4 splat(float v) { return make_float4(v, v, v, v); }
HD float4 add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
HD float4 mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
HD float4 scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
HD float4 lerp4(float4 a, float4 b, float t) {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                       a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}
HD float4 min4(float4 a, float4 b) {
    return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
}
HD float4 max4(float4 a, float4 b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}
HD float clampf(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }
HD float clamp01(float x) { return clampf(x, 0.0f, 1.0f); }
HD float smoothstepf(float e0, float e1, float x) {
    float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
HD float pan_of(float4 s) { return 0.25f * s.x + 0.35f * s.y + 0.25f * s.z + 0.15f * s.w; }

HD int reflect_idx(int p, int extent) {
    if (extent <= 1) return 0;
    if (p >= 0 && p < extent) return p;
    p = (p < 0 ? -1 - p : p) % (2 * extent);
    return (p < extent) ? p : (2 * extent - 1 - p);
}

/* Reflection about the edge photosite, which keeps the Bayer phase. */
HD int mirror_idx(int p, int extent) {
    if (extent <= 1) return 0;
    p = (p < 0 ? -p : p) % (2 * (extent - 1));
    return p < extent ? p : 2 * (extent - 1) - p;
}

/* Philox-4x32-10 (Salmon et al. 2011) */
HD uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

DEV float2 box_muller_pair(uint32_t a, uint32_t b) {
    float u1 = fmaxf(1e-7f, (float)(a >> 8) * (1.0f / 16777216.0f));
    float u2 = (float)(b >> 8) * (1.0f / 16777216.0f);
    float rad = sqrtf(-2.0f * logf(u1));
    return make_float2(rad * cosf(TAU_F * u2), rad * sinf(TAU_F * u2));
}

HD float disc_overlap(float s) {
    if (s <= 0.0f) return 1.0f;
    if (s >= 1.0f) return 0.0f;
    return (acosf(s) - s * sqrtf(fmaxf(0.0f, 1.0f - s * s))) * (2.0f / PI_F);
}

/* ----------------------------------------------------------------------------
 * Flux-conserving octave pyramid
 * -------------------------------------------------------------------------- */

HD int coarse(int n, int level) { return (n + (1 << level) - 1) >> level; }

/* Pixels of an n-pixel axis covered by cell i at `level`. */
HD float mass(int n, int level, int i) {
    int hi = (i + 1) << level;
    return (float)((hi < n ? hi : n) - (i << level));
}

struct PyrTaps {
    int first;
    float w[6];
};

DEV PyrTaps down_taps(int n, int level, int i) {
    int nf = coarse(n, level);
    int nc = coarse(n, level + 1);
    float mi = mass(n, level + 1, i);
    float left = (i > 0) ? 0.25f * fminf(mi, mass(n, level + 1, i - 1)) / mi : 0.0f;
    float right = (i + 1 < nc) ? 0.25f * fminf(mi, mass(n, level + 1, i + 1)) / mi : 0.0f;
    float share[3] = {left, 1.0f - left - right, right};
    PyrTaps t;
    t.first = 2 * i - 2;
    for (int k = 0; k < 3; ++k) {
        t.w[2 * k] = 0.0f;
        t.w[2 * k + 1] = 0.0f;
        if (share[k] <= 0.0f) continue;
        int cell = i + k - 1;
        float mc = mass(n, level + 1, cell);
        t.w[2 * k] = share[k] * mass(n, level, 2 * cell) / mc;
        if (2 * cell + 1 < nf) t.w[2 * k + 1] = share[k] * mass(n, level, 2 * cell + 1) / mc;
    }
    return t;
}

/* Parent cell, its nearer neighbour, and the neighbour's bilinear weight. */
DEV float up_taps(int n, int level, int j, int* i0, int* i1) {
    int i = j >> 1;
    bool odd = (j & 1) != 0;
    *i0 = i;
    *i1 = i;
    if (odd ? (i + 1 >= coarse(n, level + 1)) : (i == 0)) return 0.0f;
    float mj = mass(n, level, j);
    float across = mass(n, level, odd ? j + 1 : j - 1);
    *i1 = odd ? i + 1 : i - 1;
    return 0.25f * fminf(mj, across) / mj;
}

DEV float4 upsample_at(int w, int h, int level, const float4* __restrict__ c, int x, int y) {
    int x0, x1, y0, y1;
    float tx = up_taps(w, level, x, &x0, &x1);
    float ty = up_taps(h, level, y, &y0, &y1);
    int cw = coarse(w, level + 1);
    float4 a = lerp4(c[y0 * cw + x0], c[y0 * cw + x1], tx);
    float4 b = lerp4(c[y1 * cw + x0], c[y1 * cw + x1], tx);
    return lerp4(a, b, ty);
}

/* Share of radiance above the specular threshold. */
DEV float4 specular_excess(float4 s, float threshold) {
    float luma = 0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z;
    float over = luma - threshold;
    if (over <= 0.0f) return splat(0.0f);
    return scale(s, over * over / ((over + threshold) * luma));
}

#define PIXEL_OR_RETURN(W, H)                         \
    int x = blockIdx.x * blockDim.x + threadIdx.x;    \
    int y = blockIdx.y * blockDim.y + threadIdx.y;    \
    if (x >= (W) || y >= (H)) return

/* threshold > 0 reduces only the specular excess of `src`. */
__global__ void downsample_kernel(
    int w, int h, int level, float threshold,
    const float4* __restrict__ src, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(coarse(w, level + 1), coarse(h, level + 1));
    PyrTaps tx = down_taps(w, level, x);
    PyrTaps ty = down_taps(h, level, y);
    int fw = coarse(w, level);
    float4 acc = splat(0.0f);
    for (int j = 0; j < 6; ++j) {
        if (ty.w[j] <= 0.0f) continue;
        for (int i = 0; i < 6; ++i) {
            if (tx.w[i] <= 0.0f) continue;
            float4 s = src[(ty.first + j) * fw + tx.first + i];
            if (threshold > 0.0f) s = specular_excess(s, threshold);
            acc = add(acc, scale(s, tx.w[i] * ty.w[j]));
        }
    }
    dst[y * coarse(w, level + 1) + x] = acc;
}

/* dst = weight * own + upsampled coarser accumulation (NULL above the top level). */
__global__ void accumulate_kernel(
    int w, int h, int level, float4 weight,
    const float4* __restrict__ own, const float4* __restrict__ above, float4* __restrict__ dst)
{
    int lw = coarse(w, level);
    PIXEL_OR_RETURN(lw, coarse(h, level));
    float4 v = mul(own[y * lw + x], weight);
    if (above) v = add(v, upsample_at(w, h, level, above, x, y));
    dst[y * lw + x] = v;
}

/* Blends each pixel towards the light scattered in from around it. */
__global__ void adjacency_kernel(
    int w, int h, float4 weight0, float tau, float ref_dist,
    const float4* __restrict__ src, const float4* __restrict__ above,
    const float* __restrict__ depth, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float path = 1.0f;
    if (depth && ref_dist > 0.0f) path = depth[i] > 0.0f ? fminf(4.0f, depth[i] / ref_dist) : 0.0f;
    float t = -0.5f * tau * path;
    float4 q = make_float4(1.0f - expf(t * 0.8741f), 1.0f - expf(t),
                           1.0f - expf(t * 1.2439f), 1.0f - expf(t * 0.5678f));
    float4 around = mul(src[i], weight0);
    if (above) around = add(around, upsample_at(w, h, 0, above, x, y));
    dst[i] = add(src[i], mul(add(around, scale(src[i], -1.0f)), q));
}

/* ----------------------------------------------------------------------------
 * Aperture diffraction starburst
 * -------------------------------------------------------------------------- */

struct StreakTap {
    int ox, oy;
    float w00, w10, w01, w11;
    float4 gain;
};
struct StreakPass {
    StreakTap tap[4];
};

DEV float4 fetch0(const float4* __restrict__ src, int w, int h, int x, int y) {
    return (x < 0 || y < 0 || x >= w || y >= h) ? splat(0.0f) : src[y * w + x];
}

__global__ void streak_kernel(
    int w, int h, StreakPass pass, float share, bool accumulate,
    const float4* __restrict__ src, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    float4 acc = splat(0.0f);
    for (int s = 0; s < 4; ++s) {
        const StreakTap& t = pass.tap[s];
        int px = x + t.ox;
        int py = y + t.oy;
        float4 v = scale(fetch0(src, w, h, px, py), t.w00);
        v = add(v, scale(fetch0(src, w, h, px + 1, py), t.w10));
        v = add(v, scale(fetch0(src, w, h, px, py + 1), t.w01));
        v = add(v, scale(fetch0(src, w, h, px + 1, py + 1), t.w11));
        acc = add(acc, mul(v, t.gain));
    }
    acc = scale(acc, share);
    int i = y * w + x;
    dst[i] = accumulate ? add(dst[i], acc) : acc;
}

__global__ void starburst_apply_kernel(
    int w, int h, float threshold, float strength,
    const float4* __restrict__ spikes, float4* __restrict__ image)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float4 kept = add(image[i], scale(specular_excess(image[i], threshold), -strength));
    image[i] = add(kept, scale(upsample_at(w, h, 0, spikes, x, y), strength));
}

/* ----------------------------------------------------------------------------
 * Lens geometry and resampling
 * -------------------------------------------------------------------------- */

struct Geometry {
    int w, h, tdi, samples;
    float k1, k2, k3;
    float cx, cy, inv_f, mag, red, blue, shear;
    bool dispersed;
};

HD float undistort_ratio(float k1, float k2, float k3, float rd) {
    if (rd < 1e-4f) return 1.0f;
    float r = rd;
    for (int i = 0; i < 5; ++i) {
        float r2 = r * r;
        float f = r * (1.0f + r2 * (k1 + r2 * (k2 + r2 * k3))) - rd;
        float df = 1.0f + r2 * (3.0f * k1 + r2 * (5.0f * k2 + 7.0f * k3 * r2));
        r -= f / fmaxf(0.1f, df);
    }
    return r / rd;
}

DEV void catmull_rom(float t, float out[4]) {
    float t2 = t * t;
    float t3 = t2 * t;
    out[0] = 0.5f * (2.0f * t2 - t - t3);
    out[1] = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
    out[2] = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
    out[3] = 0.5f * (t3 - t2);
}

/* Limited to the two nearest values per axis, which keeps a glint from ringing dark
 * and stays continuous where a sample crosses a texel row or column. */
DEV float4 cubic(const float4 s[4], const float w[4]) {
    float4 acc = add(add(scale(s[0], w[0]), scale(s[1], w[1])), add(scale(s[2], w[2]), scale(s[3], w[3])));
    return min4(max4(s[1], s[2]), max4(min4(s[1], s[2]), acc));
}

DEV float4 resample(const float4* __restrict__ src, int w, int h, int x, int y, float dx, float dy) {
    float xf = floorf(dx);
    float yf = floorf(dy);
    float wx[4], wy[4];
    catmull_rom(dx - xf, wx);
    catmull_rom(dy - yf, wy);
    int bx = x + (int)xf - 1;
    int by = y + (int)yf - 1;
    float4 rows[4];
    for (int j = 0; j < 4; ++j) {
        const float4* row = src + reflect_idx(by + j, h) * w;
        float4 s[4];
        for (int i = 0; i < 4; ++i) s[i] = row[reflect_idx(bx + i, w)];
        rows[j] = cubic(s, wx);
    }
    return cubic(rows, wy);
}

/* `jitter` holds h + tdi cross-track offsets followed by as many along-track. */
__global__ void geometry_kernel(
    Geometry g, const float* __restrict__ jitter,
    const float4* __restrict__ src, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(g.w, g.h);
    float dx = (float)x - g.cx;
    float dy = (float)y - g.cy;
    float rd = sqrtf(dx * dx + dy * dy) * g.inv_f;
    float s = undistort_ratio(g.k1, g.k2, g.k3, rd) * g.mag;
    float mg = s - 1.0f;
    float mr = s * g.red - 1.0f;
    float mb = s * g.blue - 1.0f;
    float shear = g.shear * (((float)y + 0.5f) / (float)g.h - 0.5f);
    float4 acc = splat(0.0f);
    for (int k = 0; k < g.samples; ++k) {
        int line = y + (2 * k + 1) * g.tdi / (2 * g.samples);
        float ox = shear + jitter[line];
        float oy = jitter[g.h + g.tdi + line];
        float4 c = resample(src, g.w, g.h, x, y, dx * mg + ox, dy * mg + oy);
        if (g.dispersed) {
            float4 r = resample(src, g.w, g.h, x, y, dx * mr + ox, dy * mr + oy);
            float4 b = resample(src, g.w, g.h, x, y, dx * mb + ox, dy * mb + oy);
            c = make_float4(r.x, c.y, b.z, r.w);
        }
        acc = add(acc, c);
    }
    dst[y * g.w + x] = scale(acc, 1.0f / (float)g.samples);
}

struct BandKernel {
    int radius;
    float4 w[MAX_KERNEL_RADIUS + 1];
};

__global__ void convolve_kernel(
    int w, int h, bool vertical, BandKernel k,
    const float4* __restrict__ src, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    int p = vertical ? y : x;
    int extent = vertical ? h : w;
    int stride = vertical ? w : 1;
    float4 acc = mul(src[i], k.w[0]);
    for (int j = 1; j <= k.radius; ++j) {
        float4 a = src[i + (reflect_idx(p - j, extent) - p) * stride];
        float4 b = src[i + (reflect_idx(p + j, extent) - p) * stride];
        acc = add(acc, mul(add(a, b), k.w[j]));
    }
    dst[i] = acc;
}

__global__ void vignette_kernel(
    int w, int h, float inv_f, float natural, float mech, float4* __restrict__ image)
{
    PIXEL_OR_RETURN(w, h);
    float cx = 0.5f * (float)(w - 1);
    float cy = 0.5f * (float)(h - 1);
    float corner = fmaxf(1.0f, sqrtf(cx * cx + cy * cy));
    float dx = (float)x - cx;
    float dy = (float)y - cy;
    float r = sqrtf(dx * dx + dy * dy);
    float t = r * inv_f;
    float edge = fmaxf(0.0f, r / corner - 0.35f) / 0.65f;
    float v = powf(1.0f + t * t, -2.0f * natural) * disc_overlap(fmaxf(0.0f, mech) * edge);
    image[y * w + x] = scale(image[y * w + x], v);
}

/* ----------------------------------------------------------------------------
 * Detector
 * -------------------------------------------------------------------------- */

struct Detector {
    float full_scale, well_e, levels, read_e, dark_e, prnu;
    uint32_t frame, k0, k1;
};

DEV float4 normals(const Detector& d, int x, int y, uint32_t tag, uint32_t frame) {
    uint4 u = philox4x32_10((uint32_t)x, (uint32_t)y, tag, frame, d.k0, d.k1);
    float2 a = box_muller_pair(u.x, u.y);
    float2 b = box_muller_pair(u.z, u.w);
    return make_float4(a.x, a.y, b.x, b.y);
}

DEV float detect(const Detector& d, float value, float well_e, float z_shot, float z_read, float z_prnu) {
    float x = value / d.full_scale;
    if (well_e > 0.0f) {
        float e = fmaxf(0.0f, x * well_e * (1.0f + d.prnu * z_prnu));
        float lam = e + d.dark_e;
        float skew = (z_shot * z_shot - 1.0f) * (1.0f / 6.0f) * (lam / (lam + 1.0f));
        x = (e + sqrtf(lam) * z_shot + skew + d.read_e * z_read) / well_e;
    }
    if (d.levels > 0.0f) {
        x = clampf(floorf(x * d.levels + 0.5f), -BLACK_DN, d.levels) / d.levels;
    }
    return x * d.full_scale;
}

DEV float4 detect_bands(const Detector& d, float4 s, float well_e, float4 z, float4 r, float4 f) {
    return max4(splat(0.0f), make_float4(
        detect(d, s.x, well_e, z.x, r.x, f.x),
        detect(d, s.y, well_e, z.y, r.y, f.y),
        detect(d, s.z, well_e, z.z, r.z, f.z),
        detect(d, s.w, well_e, z.w, r.w, f.w)));
}

__global__ void mosaic_kernel(
    int w, int h, Detector d,
    const float4* __restrict__ src, float* __restrict__ raw, float* __restrict__ nir)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float4 s = src[i];
    float v = ((x ^ y) & 1) ? s.y : ((y & 1) ? s.z : s.x);
    float4 z = normals(d, x, y, 1u, d.frame);
    float4 f = normals(d, x, y, 3u, 0u);
    raw[i] = detect(d, v, d.well_e, z.x, z.y, f.x);
    nir[i] = detect(d, s.w, d.well_e, z.z, z.w, f.z);
}

DEV float within(float v, float a, float b) { return clampf(v, fminf(a, b), fmaxf(a, b)); }
DEV float within(float v, float a, float b, float c, float d) {
    return clampf(v, fminf(fminf(a, b), fminf(c, d)), fmaxf(fmaxf(a, b), fmaxf(c, d)));
}

__global__ void demosaic_kernel(
    int w, int h, const float* __restrict__ raw, const float* __restrict__ nir, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int l1 = mirror_idx(x - 1, w), l2 = mirror_idx(x - 2, w);
    int r1 = mirror_idx(x + 1, w), r2 = mirror_idx(x + 2, w);
    int u1 = mirror_idx(y - 1, h) * w, u2 = mirror_idx(y - 2, h) * w;
    int d1 = mirror_idx(y + 1, h) * w, d2 = mirror_idx(y + 2, h) * w;
    int row = y * w;
    float c = raw[row + x];
    float left = raw[row + l1], right = raw[row + r1];
    float up = raw[u1 + x], down = raw[d1 + x];
    float ul = raw[u1 + l1], ur = raw[u1 + r1], dl = raw[d1 + l1], dr = raw[d1 + r1];
    float h1 = left + right;
    float h2 = raw[row + l2] + raw[row + r2];
    float v1 = up + down;
    float v2 = raw[u2 + x] + raw[d2 + x];
    float diag = ul + ur + dl + dr;
    float r, g, b;
    if (((x ^ y) & 1) == 0) {
        g = within((4.0f * c + 2.0f * (h1 + v1) - (h2 + v2)) * 0.125f, left, right, up, down);
        float cross = within((6.0f * c + 2.0f * diag - 1.5f * (h2 + v2)) * 0.125f, ul, ur, dl, dr);
        r = (y & 1) ? cross : c;
        b = (y & 1) ? c : cross;
    } else {
        g = c;
        float along_row = within((5.0f * c + 4.0f * h1 - h2 - diag + 0.5f * v2) * 0.125f, left, right);
        float along_col = within((5.0f * c + 4.0f * v1 - v2 - diag + 0.5f * h2) * 0.125f, up, down);
        r = (y & 1) ? along_col : along_row;
        b = (y & 1) ? along_row : along_col;
    }
    dst[row + x] = max4(splat(0.0f), make_float4(r, g, b, nir[row + x]));
}

__global__ void coregistered_kernel(
    int w, int h, Detector d, const float4* __restrict__ src, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    dst[i] = detect_bands(d, src[i], d.well_e, normals(d, x, y, 1u, d.frame),
                          normals(d, x, y, 2u, d.frame), normals(d, x, y, 3u, 0u));
}

__global__ void pan_kernel(
    int w, int h, Detector d, const float4* __restrict__ src, float* __restrict__ pan)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float4 z = normals(d, x, y, 1u, d.frame);
    float4 f = normals(d, x, 0, 3u, 0u);
    pan[i] = fmaxf(0.0f, detect(d, pan_of(src[i]), d.well_e, z.x, z.y, f.x));
}

__global__ void multispectral_kernel(
    int w, int h, Detector d, const float4* __restrict__ soft, float4* __restrict__ ms)
{
    PIXEL_OR_RETURN(coarse(w, 2), coarse(h, 2));
    int y1 = min(h, (y + 1) * MS_RATIO);
    int x1 = min(w, (x + 1) * MS_RATIO);
    float4 acc = splat(0.0f);
    for (int j = y * MS_RATIO; j < y1; ++j)
        for (int i = x * MS_RATIO; i < x1; ++i) acc = add(acc, soft[j * w + i]);
    float area = mass(w, 2, x) * mass(h, 2, y);
    ms[y * coarse(w, 2) + x] = detect_bands(
        d, scale(acc, 1.0f / area), d.well_e * MS_WELL_GAIN,
        normals(d, x, y, 4u, d.frame), normals(d, x, y, 5u, d.frame), normals(d, x, 0, 6u, 0u));
}

__global__ void pansharpen_kernel(
    int w, int h, float4 path,
    const float* __restrict__ pan, const float4* __restrict__ ms, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int mw = coarse(w, 2);
    int mh = coarse(h, 2);
    float u = ((float)x + 0.5f) / (float)MS_RATIO - 0.5f;
    float v = ((float)y + 0.5f) / (float)MS_RATIO - 0.5f;
    float uf = floorf(u), vf = floorf(v);
    float tx = u - uf, ty = v - vf;
    float pv = pan[y * w + x];
    float4 acc = splat(0.0f);
    float total = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int kx = k & 1, ky = k >> 1;
        float4 s = ms[reflect_idx((int)vf + ky, mh) * mw + reflect_idx((int)uf + kx, mw)];
        float ps = pan_of(s);
        float contrast = fabsf(ps - pv) / fmaxf(0.01f, ps + pv);
        float wt = (kx ? tx : 1.0f - tx) * (ky ? ty : 1.0f - ty)
                 * (1.02f - smoothstepf(0.05f, 0.45f, contrast));
        acc = add(acc, scale(s, wt));
        total += wt;
    }
    float4 m = scale(acc, 1.0f / total);
    float path_pan = pan_of(path);
    float ratio = clampf((pv - path_pan) / fmaxf(1e-3f, pan_of(m) - path_pan), 0.0f, 4.0f);
    float4 surface = add(m, scale(path, -1.0f));
    dst[y * w + x] = max4(splat(0.0f), add(path, scale(surface, ratio)));
}

/* ----------------------------------------------------------------------------
 * Display encoding
 * -------------------------------------------------------------------------- */

DEV float agx_curve(float x) {
    float t = clamp01((log2f(fmaxf(1e-8f, x)) + 12.47393f) / 16.5f);
    return clamp01((((((15.5f * t - 40.14f) * t + 31.96f) * t - 6.868f) * t + 0.4298f) * t + 0.1191f) * t
                   - 0.00232f);
}

DEV float3 agx(float3 c, float warmth) {
    float r = agx_curve(0.842479f * c.x + 0.0784336f * c.y + 0.0792237f * c.z);
    float g = agx_curve(0.0423282f * c.x + 0.878469f * c.y + 0.0791661f * c.z);
    float b = agx_curve(0.0423757f * c.x + 0.0784336f * c.y + 0.879143f * c.z);
    float s = smoothstepf(0.55f, 1.0f, (r + g + b) * (1.0f / 3.0f));
    float tint = 4.0f * s * (1.0f - s) * clamp01(warmth);
    float out_r = clamp01(1.196879f * r - 0.098021f * g - 0.099030f * b);
    float out_g = clamp01(-0.0528969f * r + 1.151903f * g - 0.098961f * b);
    float out_b = clamp01(-0.0529716f * r - 0.0980435f * g + 1.151073f * b);
    return make_float3(powf(out_r, 2.2f), powf(out_g * (1.0f - 0.012f * tint), 2.2f),
                       powf(out_b * (1.0f - 0.060f * tint), 2.2f));
}

DEV float maxar_curve(float v) {
    v = fmaxf(0.0f, v);
    return clamp01((v * (2.25f * v + 0.12f)) / (v * (2.15f * v + 0.82f) + 0.06f));
}

DEV float3 maxar(float3 c) {
    float r = maxar_curve(c.x * 1.12f);
    float g = maxar_curve(c.y * 1.10f);
    float b = maxar_curve(c.z * 1.06f);
    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return make_float3(clamp01(luma + (r - luma) * 1.12f), clamp01(luma + (g - luma) * 1.12f),
                       clamp01(luma + (b - luma) * 1.12f));
}

DEV float natural_curve(float v) {
    v = fmaxf(0.0f, v);
    return clamp01(v / (1.0f + 0.65f * v));
}

DEV float srgb_encode(float x) {
    x = clamp01(x);
    return x <= 0.0031308f ? 12.92f * x : clamp01(1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
}

/* Same stops as `colorize_ndvi` in pkg/optics/encode.blood. */
DEV float3 ndvi_ramp(float ndvi) {
    const float r[7] = {0.08f, 0.22f, 0.56f, 0.86f, 0.58f, 0.16f, 0.03f};
    const float g[7] = {0.22f, 0.34f, 0.44f, 0.78f, 0.78f, 0.58f, 0.34f};
    const float b[7] = {0.62f, 0.52f, 0.30f, 0.32f, 0.22f, 0.14f, 0.08f};
    float pos = clamp01((ndvi + 1.0f) * 0.5f) * 6.0f;
    int i = min(5, (int)pos);
    float f = pos - (float)i;
    return make_float3(r[i] + (r[i + 1] - r[i]) * f, g[i] + (g[i + 1] - g[i]) * f,
                       b[i] + (b[i + 1] - b[i]) * f);
}

struct Display {
    uint32_t profile;
    float warmth, inv_exposure;
    float4 haze;
};

__global__ void encode_kernel(
    int w, int h, Display p, const float4* __restrict__ det,
    float* __restrict__ out_rgb, float* __restrict__ out_nir, uint8_t* __restrict__ out_srgb)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float4 s = det[i];
    if (out_rgb) {
        out_rgb[3 * i + 0] = s.x * p.inv_exposure;
        out_rgb[3 * i + 1] = s.y * p.inv_exposure;
        out_rgb[3 * i + 2] = s.z * p.inv_exposure;
    }
    if (out_nir) out_nir[i] = s.w * p.inv_exposure;
    if (!out_srgb) return;

    float4 c = max4(splat(0.0f), add(s, p.haze));
    float3 t;
    if (p.profile == BIGSKY_WAVE_COLOR_NDVI) {
        t = ndvi_ramp((c.w - c.x) / fmaxf(1e-6f, c.w + c.x));
    } else {
        if (p.profile == BIGSKY_WAVE_COLOR_MAXAR) {
            t = maxar(make_float3(c.x, c.y, c.z));
        } else if (p.profile == BIGSKY_WAVE_COLOR_MAXAR_PAN) {
            float v = maxar_curve(1.10f * pan_of(c));
            t = make_float3(v, v, v);
        } else if (p.profile == BIGSKY_WAVE_COLOR_AGX) {
            t = agx(make_float3(c.x, c.y, c.z), p.warmth);
        } else if (p.profile == BIGSKY_WAVE_COLOR_CIR) {
            t = make_float3(natural_curve(c.w), natural_curve(c.x), natural_curve(c.y));
        } else {
            t = make_float3(natural_curve(c.x), natural_curve(c.y), natural_curve(c.z));
        }
        t = make_float3(srgb_encode(t.x), srgb_encode(t.y), srgb_encode(t.z));
    }
    out_srgb[3 * i + 0] = (uint8_t)(t.x * 255.0f + 0.5f);
    out_srgb[3 * i + 1] = (uint8_t)(t.y * 255.0f + 0.5f);
    out_srgb[3 * i + 2] = (uint8_t)(t.z * 255.0f + 0.5f);
}

DEV float sanitize(float v) { return v > 0.0f ? fminf(v, MAX_RADIANCE) : 0.0f; }

__global__ void pack_kernel(
    int w, int h, float exposure,
    const float* __restrict__ rgb, const float* __restrict__ nir, float4* __restrict__ dst)
{
    PIXEL_OR_RETURN(w, h);
    int i = y * w + x;
    float r = sanitize(rgb[3 * i + 0] * exposure);
    float g = sanitize(rgb[3 * i + 1] * exposure);
    float b = sanitize(rgb[3 * i + 2] * exposure);
    float n = nir ? sanitize(nir[i] * exposure) : 0.299f * r + 0.587f * g + 0.114f * b;
    dst[i] = make_float4(r, g, b, n);
}

/* ----------------------------------------------------------------------------
 * Host-side kernel design
 * -------------------------------------------------------------------------- */

int pyramid_levels(int w, int h) {
    int m = std::min(w, h);
    int l = 0;
    while (l < MAX_LEVELS && (m >> l) >= 2) ++l;
    return l;
}

std::vector<float> psf_octaves(bool exponential, float scale_px, int levels) {
    std::vector<float> out((size_t)levels + 1);
    float g2 = fmaxf(1e-4f, scale_px * scale_px);
    float sum = 0.0f;
    for (int l = 0; l <= levels; ++l) {
        float s = fmaxf(0.75f, (float)((1u << (2 * l)) - 1u));
        float v;
        if (exponential) {
            float u = s / g2;
            v = u * sqrtf(u) * expf(-0.5f * u);
        } else {
            v = sqrtf(g2 / s) * expf(-0.5f * g2 / s);
        }
        out[(size_t)l] = v;
        sum += v;
    }
    if (!(sum > 1e-20f)) {
        out[0] = 1.0f;
        sum = 1.0f;
    }
    for (float& v : out) v /= sum;
    return out;
}

std::vector<float4> glare_weights(const BigskyWaveOpticsParams& p, int levels) {
    float pitch = fmaxf(1e-3f, p.pixel_pitch_um);
    std::vector<float> veil = psf_octaves(false, p.veil_halfwidth_um / pitch, levels);
    std::vector<float> hal = psf_octaves(true, p.halation_radius_um / pitch, levels);
    float v = clampf(p.veil_strength, 0.0f, 0.5f);
    float hr = clampf(p.halation_rgb[0], 0.0f, 0.4f);
    float hg = clampf(p.halation_rgb[1], 0.0f, 0.4f);
    float hb = clampf(p.halation_rgb[2], 0.0f, 0.4f);
    std::vector<float4> out((size_t)levels + 1);
    for (int l = 0; l <= levels; ++l) {
        float d = l == 0 ? 1.0f : 0.0f;
        float base = v * veil[(size_t)l];
        float r = d * (1.0f - v - hr) + base + hr * hal[(size_t)l];
        out[(size_t)l] = make_float4(r, d * (1.0f - v - hg) + base + hg * hal[(size_t)l],
                                     d * (1.0f - v - hb) + base + hb * hal[(size_t)l], r);
    }
    return out;
}

float4 spike_decay(const BigskyWaveOpticsParams& p) {
    float pitch = fmaxf(1e-3f, p.pixel_pitch_um);
    float len = 0.5f * SPIKE_AIRY_WIDTHS * fmaxf(0.5f, p.f_number) / pitch;
    return make_float4(expf(-1.0f / fmaxf(0.5f, len * 0.610f)), expf(-1.0f / fmaxf(0.5f, len * 0.550f)),
                       expf(-1.0f / fmaxf(0.5f, len * 0.465f)), expf(-1.0f / fmaxf(0.5f, len * 0.850f)));
}

StreakPass streak_taps(float dx, float dy, float4 decay, int pass) {
    int stride = 1 << (2 * pass);
    float4 a = decay;
    for (int k = 1; k < stride; k *= 2) a = mul(a, a);
    float4 one = splat(1.0f);
    float4 total = mul(add(one, a), add(one, mul(a, a)));
    float4 g = make_float4(1.0f / total.x, 1.0f / total.y, 1.0f / total.z, 1.0f / total.w);
    StreakPass out;
    for (int s = 0; s < 4; ++s) {
        float reach = (float)(s * stride);
        float x = -reach * dx;
        float y = -reach * dy;
        float xf = floorf(x), yf = floorf(y);
        float tx = x - xf, ty = y - yf;
        out.tap[s] = {(int)xf, (int)yf, (1.0f - tx) * (1.0f - ty), tx * (1.0f - ty),
                      (1.0f - tx) * ty, tx * ty, g};
        g = mul(g, a);
    }
    return out;
}

/* Appends `rows` line offsets for one axis. Double precision phasors keep this
 * identical to the Blood table to well under a micro-pixel. */
void jitter_table(const BigskyWaveOpticsParams& p, int rows, float rms_px, uint32_t axis,
                  std::vector<float>& out)
{
    std::vector<double> acc((size_t)rows, 0.0);
    const double tau = 6.28318530717958647692;
    double line_hz = p.line_rate_hz;
    if (rms_px != 0.0f && line_hz > 0.0) {
        double share = clamp01(p.thermal_fraction);
        double freq[THERMAL_MODES + WHEEL_MODES], amp[THERMAL_MODES + WHEEL_MODES];
        double thermal_sq = 0.0, wheel_sq = 0.0;
        for (int k = 0; k < THERMAL_MODES + WHEEL_MODES; ++k) {
            if (k < THERMAL_MODES) {
                double ratio = pow(200.0, (double)k / (double)(THERMAL_MODES - 1));
                freq[k] = 20.0 * ratio;
                amp[k] = 1.0 / sqrt(ratio);
                thermal_sq += 0.5 * amp[k] * amp[k];
            } else {
                int m = k - THERMAL_MODES;
                double harmonic = (double)(1 + m / 4);
                freq[k] = (double)p.wheel_hz * (1.0 + 0.07 * ((double)(m % 4) - 1.5)) * harmonic;
                amp[k] = 1.0 / harmonic;
                wheel_sq += 0.5 / (harmonic * harmonic);
            }
        }
        double scale_t = sqrt(share / thermal_sq) * (double)rms_px;
        double scale_w = sqrt((1.0 - share) / wheel_sq) * (double)rms_px;
        for (int j = 0; j < THERMAL_MODES + WHEEL_MODES; ++j) {
            uint32_t u = philox4x32_10((uint32_t)j, axis, 0x9177u, p.frame_index,
                                       (uint32_t)p.seed, (uint32_t)(p.seed >> 32)).x;
            double phase = (double)u * (tau / 4294967296.0);
            double step = tau * freq[j] / line_hz;
            double cs = cos(step), sn = sin(step);
            double a = amp[j] * (j < THERMAL_MODES ? scale_t : scale_w);
            double c = a * cos(phase), s = a * sin(phase);
            for (int y = 0; y < rows; ++y) {
                acc[(size_t)y] += s;
                double next = s * cs + c * sn;
                c = c * cs - s * sn;
                s = next;
            }
        }
    }
    for (double v : acc) out.push_back((float)v);
}

/* Parity-normalized Nyquist-calibrated Gaussian, as `build_mtf_weights` in Blood. */
std::vector<float> mtf_weights(float mtf_in, float pitch) {
    if (mtf_in >= 0.9999f) return {1.0f};
    float mtf = clampf(mtf_in, 1e-4f, 0.9999f);
    float sigma = sqrtf(-2.0f * logf(mtf)) / PI_F * pitch;
    float response = powf(mtf, pitch * pitch);
    int radius = std::min(MAX_KERNEL_RADIUS, std::max(1, (int)ceilf(4.0f * sigma)));
    std::vector<float> w((size_t)radius + 1);
    float sum[2] = {0.0f, 0.0f};
    float inv_2s2 = 0.5f / fmaxf(1e-8f, sigma * sigma);
    for (int i = 0; i <= radius; ++i) {
        w[(size_t)i] = expf(-(float)(i * i - (i & 1)) * inv_2s2);
        sum[i & 1] += w[(size_t)i] * (i ? 2.0f : 1.0f);
    }
    for (int i = 0; i <= radius; ++i) {
        float target = 0.5f * ((i & 1) ? 1.0f - response : 1.0f + response);
        w[(size_t)i] = sum[i & 1] > 1e-12f ? w[(size_t)i] * (target / sum[i & 1]) : 0.0f;
    }
    return w;
}

BandKernel band_kernel(const float mtf[4], float pitch) {
    BandKernel out;
    memset(&out, 0, sizeof(out));
    for (int b = 0; b < 4; ++b) {
        std::vector<float> w = mtf_weights(mtf[b], pitch);
        out.radius = std::max(out.radius, (int)w.size() - 1);
        for (size_t j = 0; j < w.size(); ++j) (&out.w[j].x)[b] = w[j];
    }
    return out;
}

void system_mtf(const BigskyWaveOpticsParams& p, float out[4]) {
    const float um[4] = {0.610f, 0.550f, 0.465f, 0.850f};
    for (int b = 0; b < 4; ++b) {
        float s = um[b] * fmaxf(0.0f, p.f_number) / (2.0f * fmaxf(1e-3f, p.pixel_pitch_um));
        out[b] = clampf(p.lens_mtf[b] * disc_overlap(s), 1e-4f, 1.0f);
    }
}

int spike_count(uint32_t blades) {
    if (blades < 3u) return 0;
    return (int)((blades & 1u) ? 2u * blades : blades);
}

Detector make_detector(const BigskyWaveOpticsParams& p) {
    uint32_t bits = std::min(16u, p.bit_depth);
    Detector d;
    d.full_scale = p.full_scale > 0.0f ? p.full_scale : 1.0f;
    d.well_e = p.full_well_e;
    d.levels = bits > 0u ? (float)((1u << bits) - 1u) : 0.0f;
    d.read_e = fmaxf(0.0f, p.read_noise_e);
    d.dark_e = fmaxf(0.0f, p.dark_current_e);
    d.prnu = fmaxf(0.0f, p.prnu_sigma);
    d.frame = p.frame_index;
    d.k0 = (uint32_t)p.seed;
    d.k1 = (uint32_t)(p.seed >> 32);
    return d;
}

/* ----------------------------------------------------------------------------
 * Device scratch memory and pipeline
 * -------------------------------------------------------------------------- */

struct DeviceBlock {
    uint8_t* base = nullptr;
    size_t cap = 0;

    bool ensure(size_t bytes) {
        if (bytes <= cap) return true;
        /* Kernels queued by an earlier device call may still be reading it. */
        cudaDeviceSynchronize();
        cudaFree(base);
        base = nullptr;
        cap = 0;
        if (cudaMalloc(&base, bytes) != cudaSuccess) return false;
        cap = bytes;
        return true;
    }
};

std::mutex g_mutex;
DeviceBlock g_scratch;
DeviceBlock g_io;

size_t aligned(size_t bytes) { return (bytes + 255u) & ~(size_t)255u; }

dim3 blocks(int w, int h) { return dim3((unsigned)(w + 15) / 16u, (unsigned)(h + 15) / 16u); }
const dim3 BLOCK(16, 16);

struct Pyramid {
    int levels = 0;
    float4* down[MAX_LEVELS + 1] = {};
    float4* acc[MAX_LEVELS + 1] = {};
};

/* Leaves the weighted sum of octaves 1.. in pyr.acc[1]; octave 0 is the caller's. */
void run_pyramid(int w, int h, const Pyramid& pyr, const float4* src, const std::vector<float4>& weights) {
    for (int l = 0; l < pyr.levels; ++l) {
        downsample_kernel<<<blocks(coarse(w, l + 1), coarse(h, l + 1)), BLOCK>>>(
            w, h, l, 0.0f, l ? pyr.down[l] : src, pyr.down[l + 1]);
    }
    for (int l = pyr.levels; l >= 1; --l) {
        accumulate_kernel<<<blocks(coarse(w, l), coarse(h, l)), BLOCK>>>(
            w, h, l, weights[(size_t)l], pyr.down[l], l < pyr.levels ? pyr.acc[l + 1] : nullptr, pyr.acc[l]);
    }
}

bool valid(const BigskyWaveOpticsParams* p, const float* rgb) {
    return p && rgb && p->width > 0u && p->height > 0u && p->width <= 32768u && p->height <= 32768u &&
           (uint64_t)p->width * p->height <= 0x7fffffffull / 4u && p->tdi_lines <= 4096u;
}

int32_t run_device(
    const BigskyWaveOpticsParams& p,
    const float* d_rgb, const float* d_nir, const float* d_depth,
    float* d_out_rgb, float* d_out_nir, uint8_t* d_out_srgb, float* out_kernel_ms)
{
    const int w = (int)p.width;
    const int h = (int)p.height;
    const size_t n = (size_t)w * (size_t)h;
    const size_t half = (size_t)coarse(w, 1) * (size_t)coarse(h, 1);
    const size_t quarter = (size_t)coarse(w, 2) * (size_t)coarse(h, 2);
    const int tdi = p.tdi_lines > 1u ? (int)p.tdi_lines : 0;

    Pyramid pyr;
    pyr.levels = pyramid_levels(w, h);
    size_t pyr_cells = 0;
    for (int l = 1; l <= pyr.levels; ++l) pyr_cells += (size_t)coarse(w, l) * (size_t)coarse(h, l);

    const size_t image_bytes = aligned(n * sizeof(float4));
    const size_t pyr_bytes = aligned(std::max<size_t>(1, pyr_cells) * sizeof(float4));
    const size_t half_bytes = aligned(half * sizeof(float4));
    const size_t plane_bytes = aligned(n * sizeof(float));
    const size_t ms_bytes = aligned(quarter * sizeof(float4));
    const size_t jitter_bytes = aligned(2 * (size_t)(h + tdi) * sizeof(float));
    if (!g_scratch.ensure(2 * image_bytes + 2 * pyr_bytes + 4 * half_bytes + 2 * plane_bytes +
                          ms_bytes + jitter_bytes)) {
        return -2;
    }
    uint8_t* at = g_scratch.base;
    auto take = [&at](size_t bytes) { uint8_t* q = at; at += bytes; return q; };
    float4* cur = (float4*)take(image_bytes);
    float4* alt = (float4*)take(image_bytes);
    float4* down = (float4*)take(pyr_bytes);
    float4* acc = (float4*)take(pyr_bytes);
    float4* excess = (float4*)take(half_bytes);
    float4* ping = (float4*)take(half_bytes);
    float4* pong = (float4*)take(half_bytes);
    float4* spikes = (float4*)take(half_bytes);
    float* plane0 = (float*)take(plane_bytes);
    float* plane1 = (float*)take(plane_bytes);
    float4* ms = (float4*)take(ms_bytes);
    float* d_jitter = (float*)take(jitter_bytes);
    for (int l = 1; l <= pyr.levels; ++l) {
        pyr.down[l] = down;
        pyr.acc[l] = acc;
        down += (size_t)coarse(w, l) * (size_t)coarse(h, l);
        acc += (size_t)coarse(w, l) * (size_t)coarse(h, l);
    }

    std::chrono::steady_clock::time_point t0;
    if (out_kernel_ms) {
        if (cudaDeviceSynchronize() != cudaSuccess) return -4;
        t0 = std::chrono::steady_clock::now();
    }

    const dim3 grid = blocks(w, h);
    const dim3 half_grid = blocks(coarse(w, 1), coarse(h, 1));
    const float4* above = pyr.levels > 0 ? pyr.acc[1] : nullptr;
    const float exposure = exp2f(p.exposure_ev);
    pack_kernel<<<grid, BLOCK>>>(w, h, exposure, d_rgb, d_nir, cur);

    if (p.tau_aerosol > 0.0f && p.adjacency_radius_m > 0.0f) {
        std::vector<float> o = psf_octaves(true, p.adjacency_radius_m / fmaxf(1e-3f, p.gsd_m), pyr.levels);
        std::vector<float4> weights;
        for (float v : o) weights.push_back(splat(v));
        run_pyramid(w, h, pyr, cur, weights);
        adjacency_kernel<<<grid, BLOCK>>>(
            w, h, weights[0], p.tau_aerosol, p.aerosol_ref_dist_m, cur, above, d_depth, alt);
        std::swap(cur, alt);
    }

    if (p.veil_strength > 0.0f || p.halation_rgb[0] + p.halation_rgb[1] + p.halation_rgb[2] > 0.0f) {
        std::vector<float4> weights = glare_weights(p, pyr.levels);
        run_pyramid(w, h, pyr, cur, weights);
        accumulate_kernel<<<grid, BLOCK>>>(w, h, 0, weights[0], cur, above, alt);
        std::swap(cur, alt);
    }

    const int spike_n = spike_count(p.blade_count);
    if (spike_n > 0 && p.starburst_strength > 0.0f && w >= 2 && h >= 2) {
        const int cw = coarse(w, 1);
        const int ch = coarse(h, 1);
        const float threshold = fmaxf(1e-3f, p.starburst_threshold);
        const float4 decay = spike_decay(p);
        const float share = 1.0f / (float)spike_n;
        const float first = p.blade_rotation_deg * DEG_TO_RAD + PI_F / (float)p.blade_count;
        downsample_kernel<<<half_grid, BLOCK>>>(w, h, 0, threshold, cur, excess);
        for (int k = 0; k < spike_n; ++k) {
            const float angle = first + TAU_F * (float)k * share;
            const float dx = cosf(angle);
            const float dy = sinf(angle);
            streak_kernel<<<half_grid, BLOCK>>>(cw, ch, streak_taps(dx, dy, decay, 0), 1.0f, false, excess, ping);
            streak_kernel<<<half_grid, BLOCK>>>(cw, ch, streak_taps(dx, dy, decay, 1), 1.0f, false, ping, pong);
            streak_kernel<<<half_grid, BLOCK>>>(cw, ch, streak_taps(dx, dy, decay, 2), share, k > 0, pong, spikes);
        }
        starburst_apply_kernel<<<grid, BLOCK>>>(
            w, h, threshold, clampf(p.starburst_strength, 0.0f, 0.5f), spikes, cur);
    }

    const float half_fov = 0.5f * clampf(p.vfov_deg, 1e-4f, 170.0f) * DEG_TO_RAD;
    const float inv_f = 1.0f / (0.5f * (float)h / tanf(half_fov));
    if (p.k1 != 0.0f || p.k2 != 0.0f || p.k3 != 0.0f || p.focus_breathing != 0.0f || p.ca_red_px != 0.0f ||
        p.ca_blue_px != 0.0f || p.rolling_shear_px != 0.0f || p.jitter_cross_px != 0.0f ||
        p.jitter_along_px != 0.0f) {
        std::vector<float> jitter;
        jitter.reserve(2 * (size_t)(h + tdi));
        jitter_table(p, h + tdi, p.jitter_cross_px, 0u, jitter);
        jitter_table(p, h + tdi, p.jitter_along_px, 1u, jitter);
        if (cudaMemcpy(d_jitter, jitter.data(), jitter.size() * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return -3;
        }
        Geometry g;
        g.w = w;
        g.h = h;
        g.tdi = tdi;
        g.samples = tdi > 0 ? TDI_SAMPLES : 1;
        g.k1 = p.k1;
        g.k2 = p.k2;
        g.k3 = p.k3;
        g.cx = 0.5f * (float)(w - 1);
        g.cy = 0.5f * (float)(h - 1);
        g.inv_f = inv_f;
        const float corner_px = fmaxf(1.0f, sqrtf(g.cx * g.cx + g.cy * g.cy));
        const float overscan = 1.0f / fmaxf(1.0f, undistort_ratio(p.k1, p.k2, p.k3, corner_px * inv_f));
        g.mag = overscan / (1.0f + p.focus_breathing);
        g.red = 1.0f - p.ca_red_px / corner_px;
        g.blue = 1.0f - p.ca_blue_px / corner_px;
        g.dispersed = p.ca_red_px != 0.0f || p.ca_blue_px != 0.0f;
        g.shear = p.rolling_shear_px;
        geometry_kernel<<<grid, BLOCK>>>(g, d_jitter, cur, alt);
        std::swap(cur, alt);
    }

    float sys[4];
    system_mtf(p, sys);
    const BandKernel psf = band_kernel(sys, 1.0f);
    if (psf.radius > 0) {
        convolve_kernel<<<grid, BLOCK>>>(w, h, false, psf, cur, alt);
        convolve_kernel<<<grid, BLOCK>>>(w, h, true, psf, alt, cur);
    }
    if (p.natural_vignette > 0.0f || p.mech_vignette > 0.0f) {
        vignette_kernel<<<grid, BLOCK>>>(w, h, inv_f, p.natural_vignette, p.mech_vignette, cur);
    }

    const Detector det = make_detector(p);
    const float4 path = scale(make_float4(p.path_rgb[0], p.path_rgb[1], p.path_rgb[2], p.path_nir), exposure);
    if (p.sensor_mode == BIGSKY_WAVE_SENSOR_BAYER) {
        mosaic_kernel<<<grid, BLOCK>>>(w, h, det, cur, plane0, plane1);
        demosaic_kernel<<<grid, BLOCK>>>(w, h, plane0, plane1, alt);
        std::swap(cur, alt);
    } else if (p.sensor_mode == BIGSKY_WAVE_SENSOR_PAN_MS) {
        pan_kernel<<<grid, BLOCK>>>(w, h, det, cur, plane0);
        float residual[4];
        for (int b = 0; b < 4; ++b) {
            residual[b] = clampf(
                p.ms_mtf[b] / (0.6533f * powf(sys[b], 1.0f / (float)(MS_RATIO * MS_RATIO))), 1e-4f, 1.0f);
        }
        const BandKernel ms_psf = band_kernel(residual, (float)MS_RATIO);
        convolve_kernel<<<grid, BLOCK>>>(w, h, false, ms_psf, cur, alt);
        convolve_kernel<<<grid, BLOCK>>>(w, h, true, ms_psf, alt, cur);
        multispectral_kernel<<<blocks(coarse(w, 2), coarse(h, 2)), BLOCK>>>(w, h, det, cur, ms);
        pansharpen_kernel<<<grid, BLOCK>>>(w, h, path, plane0, ms, alt);
        std::swap(cur, alt);
    } else {
        coregistered_kernel<<<grid, BLOCK>>>(w, h, det, cur, alt);
        std::swap(cur, alt);
    }

    Display disp;
    disp.profile = p.color_profile;
    disp.warmth = p.highlight_warmth;
    disp.inv_exposure = 1.0f / exposure;
    disp.haze = scale(path, -clamp01(p.atcor_strength));
    encode_kernel<<<grid, BLOCK>>>(w, h, disp, cur, d_out_rgb, d_out_nir, d_out_srgb);

    if (out_kernel_ms) {
        if (cudaDeviceSynchronize() != cudaSuccess) return -4;
        *out_kernel_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

} /* anonymous namespace */

extern "C" {

void bigsky_wave_optics_neutral(uint32_t width, uint32_t height, BigskyWaveOpticsParams* out) {
    if (!out) return;
    BigskyWaveOpticsParams p;
    memset(&p, 0, sizeof(p));
    p.width = width;
    p.height = height;
    p.sensor_mode = BIGSKY_WAVE_SENSOR_COREGISTERED;
    p.color_profile = BIGSKY_WAVE_COLOR_AGX;
    p.tdi_lines = 1u;
    p.vfov_deg = 40.0f;
    p.pixel_pitch_um = 8.0f;
    p.starburst_threshold = 6.0f;
    p.gsd_m = 1.0f;
    p.full_scale = 16.0f;
    for (int b = 0; b < 4; ++b) {
        p.lens_mtf[b] = 1.0f;
        p.ms_mtf[b] = 1.0f;
    }
    p.seed = 0x5e4a0003ull;
    *out = p;
}

int32_t bigsky_wave_optics_preset(
    uint32_t preset, uint32_t width, uint32_t height, BigskyWaveOpticsParams* out)
{
    if (!out) return -1;
    BigskyWaveOpticsParams p;
    bigsky_wave_optics_neutral(width, height, &p);
    const float h = fmaxf(1.0f, (float)height);
    auto set3 = [](float* d, float a, float b, float c) { d[0] = a; d[1] = b; d[2] = c; };
    auto set4 = [](float* d, float a, float b, float c, float e) { d[0] = a; d[1] = b; d[2] = c; d[3] = e; };
    switch (preset) {
    case BIGSKY_WAVE_PRESET_STREET_DSLR:
        p.sensor_mode = BIGSKY_WAVE_SENSOR_BAYER;
        p.bit_depth = 14u;
        p.blade_count = 7u;
        p.vfov_deg = 37.85f;
        p.pixel_pitch_um = 24000.0f / h;
        p.f_number = 4.0f;
        p.blade_rotation_deg = 12.0f;
        p.veil_strength = 0.018f;
        p.veil_halfwidth_um = 220.0f;
        p.halation_radius_um = 85.0f;
        set3(p.halation_rgb, 0.028f, 0.010f, 0.003f);
        p.starburst_strength = 0.022f;
        p.k1 = -0.035f;
        p.k2 = 0.008f;
        p.focus_breathing = 0.004f;
        p.ca_red_px = 0.7f;
        p.ca_blue_px = -0.55f;
        p.natural_vignette = 0.55f;
        p.mech_vignette = 0.10f;
        set4(p.lens_mtf, 0.46f, 0.52f, 0.42f, 0.36f);
        p.full_scale = 14.0f;
        p.full_well_e = 85000.0f;
        p.read_noise_e = 3.2f;
        p.dark_current_e = 0.6f;
        p.prnu_sigma = 0.004f;
        p.highlight_warmth = 0.6f;
        break;
    case BIGSKY_WAVE_PRESET_OBLIQUE_AERIAL:
        p.bit_depth = 14u;
        p.blade_count = 9u;
        p.vfov_deg = 28.07f;
        p.pixel_pitch_um = 40000.0f / h;
        p.f_number = 5.6f;
        p.blade_rotation_deg = 7.0f;
        p.veil_strength = 0.014f;
        p.veil_halfwidth_um = 420.0f;
        p.halation_radius_um = 90.0f;
        set3(p.halation_rgb, 0.005f, 0.003f, 0.002f);
        p.starburst_strength = 0.008f;
        p.k1 = -0.002f;
        p.ca_red_px = 0.15f;
        p.ca_blue_px = -0.12f;
        p.natural_vignette = 0.35f;
        set4(p.lens_mtf, 0.82f, 0.86f, 0.80f, 0.72f);
        p.gsd_m = 0.10f;
        p.tau_aerosol = 0.10f;
        p.adjacency_radius_m = 25.0f;
        p.aerosol_ref_dist_m = 1500.0f;
        p.full_scale = 14.0f;
        p.full_well_e = 100000.0f;
        p.read_noise_e = 4.0f;
        p.dark_current_e = 0.5f;
        p.prnu_sigma = 0.003f;
        p.highlight_warmth = 0.35f;
        break;
    case BIGSKY_WAVE_PRESET_ORBITAL_WORLDVIEW3:
        p.sensor_mode = BIGSKY_WAVE_SENSOR_PAN_MS;
        p.color_profile = BIGSKY_WAVE_COLOR_MAXAR;
        p.bit_depth = 11u;
        p.tdi_lines = 32u;
        p.gsd_m = 0.31f;
        p.vfov_deg = 0.31f * h / 617000.0f * 57.29578f;
        p.pixel_pitch_um = 8.0f;
        p.f_number = 14.5f;
        p.veil_strength = 0.008f;
        p.veil_halfwidth_um = 60.0f;
        set4(p.lens_mtf, 0.36f, 0.36f, 0.36f, 0.34f);
        p.line_rate_hz = 22600.0f;
        p.wheel_hz = 48.0f;
        p.jitter_cross_px = 0.22f;
        p.jitter_along_px = 0.15f;
        p.thermal_fraction = 0.35f;
        p.tau_aerosol = 0.14f;
        p.adjacency_radius_m = 55.0f;
        set4(p.ms_mtf, 0.28f, 0.30f, 0.32f, 0.24f);
        p.atcor_strength = 0.45f;
        p.full_scale = 2.0f;
        p.full_well_e = 120000.0f;
        p.read_noise_e = 12.0f;
        p.dark_current_e = 2.0f;
        p.prnu_sigma = 0.002f;
        break;
    case BIGSKY_WAVE_PRESET_DRONE_ROLLING_SHUTTER:
        p.sensor_mode = BIGSKY_WAVE_SENSOR_BAYER;
        p.bit_depth = 12u;
        p.blade_count = 6u;
        p.vfov_deg = 53.13f;
        p.pixel_pitch_um = 8800.0f / h;
        p.f_number = 2.8f;
        p.blade_rotation_deg = 18.0f;
        p.veil_strength = 0.028f;
        p.veil_halfwidth_um = 130.0f;
        p.halation_radius_um = 28.0f;
        set3(p.halation_rgb, 0.020f, 0.009f, 0.004f);
        p.starburst_strength = 0.018f;
        p.k1 = -0.10f;
        p.k2 = 0.02f;
        p.focus_breathing = 0.002f;
        p.ca_red_px = 1.4f;
        p.ca_blue_px = -1.2f;
        p.natural_vignette = 0.70f;
        p.mech_vignette = 0.16f;
        set4(p.lens_mtf, 0.42f, 0.48f, 0.38f, 0.32f);
        p.line_rate_hz = h / 0.016f;
        p.wheel_hz = 95.0f;
        p.jitter_cross_px = 0.35f;
        p.jitter_along_px = 0.25f;
        p.thermal_fraction = 0.30f;
        p.rolling_shear_px = 0.007f * h;
        p.full_scale = 10.0f;
        p.full_well_e = 30000.0f;
        p.read_noise_e = 5.5f;
        p.dark_current_e = 2.0f;
        p.prnu_sigma = 0.008f;
        p.highlight_warmth = 0.4f;
        break;
    default:
        return -1;
    }
    *out = p;
    return 0;
}

int32_t bigsky_cuda_apply_wave_optics_device(
    const BigskyWaveOpticsParams* params,
    const float* d_rgb, const float* d_nir, const float* d_depth,
    float* d_out_rgb_lin, float* d_out_nir_lin, uint8_t* d_out_srgb_u8, float* out_kernel_ms)
{
    if (!valid(params, d_rgb)) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    return run_device(*params, d_rgb, d_nir, d_depth, d_out_rgb_lin, d_out_nir_lin, d_out_srgb_u8, out_kernel_ms);
}

int32_t bigsky_cuda_apply_wave_optics(
    const BigskyWaveOpticsParams* params,
    const float* in_rgb, const float* in_nir, const float* in_depth,
    float* out_rgb_lin, float* out_nir_lin, uint8_t* out_srgb_u8, float* out_kernel_ms)
{
    if (!valid(params, in_rgb)) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    const size_t n = (size_t)params->width * (size_t)params->height;
    const size_t plane = aligned(n * sizeof(float));
    const size_t rgb = aligned(3 * n * sizeof(float));
    if (!g_io.ensure(rgb + 2 * plane + aligned(3 * n))) return -2;
    float* d_rgb = (float*)g_io.base;
    float* d_nir = (float*)(g_io.base + rgb);
    float* d_depth = (float*)(g_io.base + rgb + plane);
    uint8_t* d_srgb = g_io.base + rgb + 2 * plane;

    if (cudaMemcpy(d_rgb, in_rgb, 3 * n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (in_nir && cudaMemcpy(d_nir, in_nir, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;
    if (in_depth && cudaMemcpy(d_depth, in_depth, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -3;

    int32_t rc = run_device(*params, d_rgb, in_nir ? d_nir : nullptr, in_depth ? d_depth : nullptr,
                            out_rgb_lin ? d_rgb : nullptr, out_nir_lin ? d_nir : nullptr,
                            out_srgb_u8 ? d_srgb : nullptr, out_kernel_ms);
    if (rc != 0) return rc;

    if (out_rgb_lin &&
        cudaMemcpy(out_rgb_lin, d_rgb, 3 * n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_nir_lin &&
        cudaMemcpy(out_nir_lin, d_nir, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    if (out_srgb_u8 &&
        cudaMemcpy(out_srgb_u8, d_srgb, 3 * n, cudaMemcpyDeviceToHost) != cudaSuccess) return -5;
    /* Copies wait for the kernels, so a failed launch has surfaced by now. */
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -4;
}

} /* extern "C" */
