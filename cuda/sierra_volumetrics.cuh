#pragma once

/* ============================================================================
 * Volumetric Weather & Orbital Horizon (host + device)
 *
 * Mirrors pkg/atmo/volumetric_weather.blood and pkg/atmo/orbital_horizon.blood:
 * the same structs byte for byte and the same math term for term.
 *
 * - Cascaded cloud shadow + ambient map baked from SCloudGpuView, with an exact
 *   raymarch above cloud base
 * - Drainage-pooled valley mist, terrain/canopy shadow ceilings, god-ray march
 * - Heterogeneous smoke / dust / flame plume march with orange sun transmission
 * - Exact WGS84 quadric horizon: ring terrain mesh and forest instances
 *
 * Grids read plain pointers, so every sampler also runs on the host. On the device
 * the cloud map, plume, and curl field use hardware filtering when a texture is bound.
 * ============================================================================ */

#include "sierra_clouds_1to1.cuh"

#include <cstddef>

namespace sierra_cuda {

#define SV_HD __host__ __device__ __forceinline__
#define SV_FN __host__ __device__ inline

/* ============================================================================
 * Shared Lighting, Clear Air, & Segments
 * ============================================================================ */

static constexpr float kSolarAngularRadius     = 0.00462512f;
static constexpr int   kCloudShadowCascades    = 3;
static constexpr int   kCloudShadowBlock       = 8;
static constexpr int   kCloudShadowAmbientTaps = 48;
static constexpr int   kCloudShadowMaxKernel   = 6;
static constexpr float kCloudShadowMinSunZ     = 0.03f;
static constexpr float kGoldenAngle            = 2.39996323f;
static constexpr int   kFlameLutSize           = 64;
static constexpr float kFlameLutT0             = 900.0f;
static constexpr float kFlameLutT1             = 2200.0f;
static constexpr float kRayleighNorm           = 0.05968310366f;

struct VolumetricLight {
    SVec3 sun, sun_rgb, sky_rgb;
};

struct VolumetricSegment {
    SVec3 radiance{0.0f, 0.0f, 0.0f};
    SVec3 transmittance{1.0f, 1.0f, 1.0f};

    SV_HD VolumetricSegment over(const VolumetricSegment& far) const {
        VolumetricSegment s;
        s.radiance = radiance + transmittance * far.radiance;
        s.transmittance = transmittance * far.transmittance;
        return s;
    }
    SV_HD SVec3 apply(SVec3 background) const { return radiance + transmittance * background; }

    /* True once nothing behind can show through, rounding the remainder to zero. */
    SV_HD bool opaque() {
        if (fmaxf(transmittance.x, fmaxf(transmittance.y, transmittance.z)) >= 1e-3f) return false;
        transmittance = SVec3(0.0f);
        return true;
    }
};

SV_HD float vol_altitude(SVec3 p, float inv_2r) { return p.z + (p.x * p.x + p.y * p.y) * inv_2r; }
SV_HD SVec3 vol_exp3(SVec3 v) { return {expf(v.x), expf(v.y), expf(v.z)}; }
SV_HD SVec3 vol_along(SVec3 o, SVec3 d, float t) { return {o.x + d.x * t, o.y + d.y * t, o.z + d.z * t}; }
SV_HD SVec3 vol_mix(SVec3 a, SVec3 b, float t) { return a + (b - a) * t; }

SV_HD float vol_step_weight(float sigma, float len) {
    float tau = sigma * len;
    if (tau < 1e-3f) return len * (1.0f - 0.5f * tau);
    return (1.0f - expf(-tau)) / sigma;
}
SV_HD SVec3 vol_step_weight3(SVec3 s, float len) {
    return {vol_step_weight(s.x, len), vol_step_weight(s.y, len), vol_step_weight(s.z, len)};
}

SV_HD float vol_mean_exp(float z0, float z1, float inv_h) {
    float lo = fminf(z0, z1), hi = fmaxf(z0, z1);
    if (hi <= 0.0f) return 1.0f;
    float under = lo < 0.0f ? lo / (lo - hi) : 0.0f;
    float a = fmaxf(0.0f, lo) * inv_h;
    float b = hi * inv_h;
    float d = b - a;
    float mean = d < 1e-2f ? expf(-0.5f * (a + b)) : (expf(-a) - expf(-b)) / d;
    return under + (1.0f - under) * mean;
}

/* What one point of a medium does to a ray: extinction and in-scattered plus emitted source. */
struct MediumPoint {
    SVec3 sigma, src;
};

SV_HD void segment_extend(VolumetricSegment& seg, const MediumPoint& c, float ds) {
    seg.radiance += seg.transmittance * c.src * vol_step_weight3(c.sigma, ds);
    seg.transmittance *= vol_exp3(c.sigma * -ds);
}

/* March edges bunched toward the eye. */
SV_HD float mist_step_edge(uint32_t i, uint32_t n, float t0, float t1) {
    float u = (float)i / (float)n;
    return t0 + (t1 - t0) * u * sqrtf(u);
}

/* Exponential Rayleigh + Mie clear air. Zero both betas where sky_segment() already
 * supplies aerial perspective for the same ray. */
struct AerialMedium {
    SVec3 rayleigh;
    float inv_rayleigh_h;
    SVec3 mie;
    float inv_mie_h;
    float mie_ssa, mie_g_fwd, mie_g_back, mie_w_fwd;
    float inv_2r;

    __host__ static AerialMedium from_spec(const BigskySierraAtmoSpec& p) {
        auto depth = [](float nm) {
            float x = nm * nm * 1e-6f;
            return 0.0021520f * (1.0455996f - 341.29061f / x - 0.90230850f * x) /
                   (1.0f + 0.0027059889f / x - 85.968563f * x);
        };
        float ray_h = 8000.0f;
        float thin = expf(-p.site_elevation_m / ray_h) / ray_h;
        float aod = p.pbl_aod_550 / p.pbl_height_m;
        float a = -p.angstrom_alpha;
        AerialMedium m;
        m.rayleigh = SVec3{depth(610.0f), depth(550.0f), depth(465.0f)} * thin;
        m.inv_rayleigh_h = 1.0f / ray_h;
        m.mie = SVec3{powf(610.0f / 550.0f, a), 1.0f, powf(465.0f / 550.0f, a)} * aod;
        m.inv_mie_h = 1.0f / p.pbl_height_m;
        m.mie_ssa = p.ssa_550;
        m.mie_g_fwd = p.g_forward;
        m.mie_g_back = p.g_back;
        m.mie_w_fwd = p.forward_weight;
        m.inv_2r = (float)(1.0 / (2.0 * (6371000.0 + (double)p.site_elevation_m)));
        return m;
    }

    SV_FN VolumetricSegment segment(
        const VolumetricLight& light, SVec3 origin, SVec3 dir, float dist, float sun_tr, float ambient) const
    {
        float z0 = vol_altitude(origin, inv_2r);
        float z1 = vol_altitude(vol_along(origin, dir, dist), inv_2r);
        SVec3 r = rayleigh * vol_mean_exp(z0, z1, inv_rayleigh_h);
        SVec3 m = mie * vol_mean_exp(z0, z1, inv_mie_h);
        SVec3 sigma = r + m;
        float mu = dot(dir, light.sun);
        float ph_r = kRayleighNorm * (1.0f + mu * mu);
        float ph_m = cloud_dual_hg(mie_g_fwd, mie_g_back, mie_w_fwd, mu);
        SVec3 src = light.sun_rgb * sun_tr * (r * ph_r + m * (mie_ssa * ph_m))
                  + light.sky_rgb * ambient * (r + m * mie_ssa);
        VolumetricSegment s;
        s.radiance = src * vol_step_weight3(sigma, dist);
        s.transmittance = vol_exp3(sigma * -dist);
        return s;
    }
};

SV_HD float march_jitter(uint32_t px, uint32_t py, uint32_t frame) {
    float a = 0.06711056f * (float)(px & 4095u) + 0.00583715f * (float)(py & 4095u);
    float b = 52.9829189f * (a - floorf(a));
    float c = (b - floorf(b)) + 0.61803399f * (float)(frame & 1023u);
    return c - floorf(c);
}

SV_HD uint32_t vol_mix32(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

SV_HD float vol_hash3(int x, int y, int z, uint32_t seed) {
    uint32_t k = ((uint32_t)x * 0x8da6b343u) ^ ((uint32_t)y * 0xd8163841u) ^ ((uint32_t)z * 0xcb1ab31fu);
    return (float)(vol_mix32(k ^ seed) >> 8) * 5.9604644775390625e-8f;
}

SV_HD float vol_fade5(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

SV_FN float vol_noise3(SVec3 p, uint32_t seed) {
    float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    int x = (int)fx, y = (int)fy, z = (int)fz;
    float u = vol_fade5(p.x - fx), v = vol_fade5(p.y - fy), w = vol_fade5(p.z - fz);
    float a = lerpf(vol_hash3(x, y, z, seed), vol_hash3(x + 1, y, z, seed), u);
    float b = lerpf(vol_hash3(x, y + 1, z, seed), vol_hash3(x + 1, y + 1, z, seed), u);
    float c = lerpf(vol_hash3(x, y, z + 1, seed), vol_hash3(x + 1, y, z + 1, seed), u);
    float d = lerpf(vol_hash3(x, y + 1, z + 1, seed), vol_hash3(x + 1, y + 1, z + 1, seed), u);
    return lerpf(lerpf(a, b, v), lerpf(c, d, v), w);
}

SV_HD float vol_sun_scatter(float tau, float ph0, float ph1, float ph2, float gain) {
    float direct = expf(-tau);
    float deep = 0.66666667f * expf(-0.5f * tau) * ph1 + 0.33333333f * expf(-0.25f * tau) * ph2;
    return direct * ph0 + (1.0f - direct) * gain * deep;
}

/* ============================================================================
 * 1. Cloud Shadow Transmittance Map
 * ============================================================================ */

struct CloudShadowTexel {
    float sun_tr;
    float ambient;
};

struct CloudShadowSpec {
    SVec2    center;
    SVec2    wind_mps;
    float    z_ref;
    float    time_s;
    float    sun_to_sky;
    float    ground_albedo;
    float    half_extent_m[kCloudShadowCascades];
    uint32_t resolution;

    __host__ static CloudShadowSpec defaults() {
        CloudShadowSpec s;
        s.z_ref = 0.0f;
        s.time_s = 0.0f;
        s.sun_to_sky = 5.0f;
        s.ground_albedo = 0.14f;
        s.half_extent_m[0] = 8000.0f;
        s.half_extent_m[1] = 40000.0f;
        s.half_extent_m[2] = 0.0f;
        s.resolution = 512u;
        return s;
    }
};

struct CloudShadowCascade {
    SVec2    center;
    float    half_extent_m;
    float    texel_m;
    float    inv_texel;
    uint32_t offset;
    uint32_t resolution;
    uint32_t supersample;
};

struct CloudShadowHeader {
    SVec3    sun;
    float    z_ref;
    SVec2    slope;
    SVec2    wind_mps;
    float    time_s;
    float    ceiling_z;
    float    deck_z;
    float    inv_2r;
    float    sun_to_sky;
    float    ground_albedo;
    uint32_t cascade_count;
    uint32_t valid;
    CloudShadowCascade cascades[kCloudShadowCascades];

    __host__ static CloudShadowHeader plan(const SCloudGpuView& c, const CloudShadowSpec& spec) {
        CloudShadowHeader h{};
        h.valid = c.sun.z > kCloudShadowMinSunZ ? 1u : 0u;
        h.sun = c.sun;
        h.z_ref = spec.z_ref;
        if (h.valid) h.slope = {c.sun.x / c.sun.z, c.sun.y / c.sun.z};
        h.wind_mps = spec.wind_mps;
        h.time_s = spec.time_s;
        h.ceiling_z = c.has_cumulus ? c.base_z : c.cirrus_z - 0.5f * c.cirrus_thick;
        h.deck_z = c.has_cumulus ? c.base_z + 0.3f * c.thick : c.cirrus_z;
        h.inv_2r = c.inv_2r_f;
        h.sun_to_sky = spec.sun_to_sky;
        h.ground_albedo = saturate(spec.ground_albedo);
        uint32_t block = (uint32_t)kCloudShadowBlock;
        uint32_t res = std::max(block, spec.resolution / block * block);
        uint32_t offset = 0u;
        int k = 0;
        for (; k < kCloudShadowCascades && spec.half_extent_m[k] > 0.0f; ++k) {
            CloudShadowCascade& cas = h.cascades[k];
            cas.center = spec.center;
            cas.half_extent_m = spec.half_extent_m[k];
            cas.texel_m = 2.0f * cas.half_extent_m / (float)res;
            cas.inv_texel = 1.0f / cas.texel_m;
            cas.offset = offset;
            cas.resolution = res;
            cas.supersample = cas.texel_m > 0.35f * c.scale ? 2u : 1u;
            offset += res * res;
        }
        h.cascade_count = (uint32_t)k;
        return h;
    }
};

struct CloudShadowSample {
    float sun_tr  = 1.0f;
    float ambient = 1.0f;
    bool  valid   = false;
};

/* A world ray seen from the frame the cloud field drifts in. The shell correction is linear
 * along the ray, so it stays straight and meets every shell at its undrifted altitude. */
SV_HD void cloud_frame_ray(float inv_2r, SVec2 drift, SVec3& o, SVec3& d) {
    float lift = 2.0f * (o.x * drift.x + o.y * drift.y) - (drift.x * drift.x + drift.y * drift.y);
    float tilt = 2.0f * (d.x * drift.x + d.y * drift.y) * inv_2r;
    o = {o.x - drift.x, o.y - drift.y, o.z + lift * inv_2r};
    d = normalize(SVec3{d.x, d.y, d.z + tilt});
}

__device__ inline float cloud_sun_transmittance_at(
    const SCloudGpuView& c, SVec3 pos, SVec3 sun, SVec2 wind_mps, float time_s)
{
    cloud_frame_ray(c.inv_2r_f, wind_mps * time_s, pos, sun);
    return c.direct_transmittance(pos, sun);
}

__device__ inline float cloud_sun_transmittance_soft(
    const SCloudGpuView& c, SVec3 pos, SVec3 sun, SVec2 wind_mps, float time_s, uint32_t rays)
{
    SBasis b = SBasis::from_normal(sun);
    uint32_t n = rays > 0u ? rays : 1u;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float r = kSolarAngularRadius * sqrtf(((float)i + 0.5f) / (float)n);
        float phi = kGoldenAngle * (float)i;
        SVec3 d = normalize(b.to_world({r * cosf(phi), r * sinf(phi), 1.0f}));
        sum += cloud_sun_transmittance_at(c, pos, d, wind_mps, time_s);
    }
    return sum / (float)n;
}

SV_HD int vol_clamp_index(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

SV_FN float cloud_shadow_filter_texel(
    const float* raw, const CloudShadowHeader& h, const CloudShadowCascade& cas, uint32_t ix, uint32_t iy)
{
    float height = fmaxf(0.0f, h.deck_z - h.z_ref);
    float across = 0.5f * kSolarAngularRadius * height / h.sun.z * cas.inv_texel;
    float along = across / h.sun.z;
    int r = (int)ceilf(2.5f * along);
    if (r > kCloudShadowMaxKernel) r = kCloudShadowMaxKernel;
    float ia = 0.5f / (along * along + 1e-4f);
    float ic = 0.5f / (across * across + 1e-4f);
    float flat = sqrtf(h.sun.x * h.sun.x + h.sun.y * h.sun.y);
    float ax = flat > 1e-5f ? h.sun.x / flat : 1.0f;
    float ay = flat > 1e-5f ? h.sun.y / flat : 0.0f;
    int hi = (int)cas.resolution - 1;
    float sum = 0.0f, wsum = 0.0f;
    for (int dy = -r; dy <= r; ++dy) {
        const float* row = raw + (size_t)vol_clamp_index((int)iy + dy, hi) * cas.resolution;
        for (int dx = -r; dx <= r; ++dx) {
            float u = (float)dx * ax + (float)dy * ay;
            float v = (float)dy * ax - (float)dx * ay;
            float w = expf(-(u * u * ia + v * v * ic));
            sum += w * row[vol_clamp_index((int)ix + dx, hi)];
            wsum += w;
        }
    }
    return sum / wsum;
}

SV_FN SVec2 cloud_shadow_block(
    const float* raw, const CloudShadowHeader& h, const CloudShadowCascade& cas, uint32_t bx, uint32_t by)
{
    const uint32_t b = (uint32_t)kCloudShadowBlock;
    float sky = 0.0f, sun = 0.0f;
    for (uint32_t y = 0; y < b; ++y) {
        for (uint32_t x = 0; x < b; ++x) {
            float tr = raw[(size_t)(by * b + y) * cas.resolution + bx * b + x];
            float tau = -logf(fmaxf(tr, 1e-7f)) * h.sun.z;
            float diffuse = 1.0f / (1.0f + 0.75f * (1.0f - SCloudGpuView::kWaterGEff) * tau);
            sky += diffuse;
            sun += fmaxf(0.0f, diffuse - tr);
        }
    }
    float inv = 1.0f / (float)(b * b);
    return {sky * inv, sun * inv};
}

SV_FN SVec2 cloud_shadow_block_fetch(const SVec2* blocks, uint32_t n, float x, float y) {
    float hi = (float)n - 1.0f;
    float fx = clampf(x, 0.0f, hi), fy = clampf(y, 0.0f, hi);
    uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
    uint32_t x1 = x0 + 1u < n ? x0 + 1u : n - 1u;
    uint32_t y1 = y0 + 1u < n ? y0 + 1u : n - 1u;
    float tx = fx - (float)x0, ty = fy - (float)y0;
    SVec2 a = blocks[y0 * n + x0], b = blocks[y0 * n + x1];
    SVec2 c = blocks[y1 * n + x0], d = blocks[y1 * n + x1];
    return {lerpf(lerpf(a.x, b.x, tx), lerpf(c.x, d.x, tx), ty),
            lerpf(lerpf(a.y, b.y, tx), lerpf(c.y, d.y, tx), ty)};
}

SV_FN float cloud_shadow_ambient(
    const SVec2* blocks, const CloudShadowHeader& h, const CloudShadowCascade& cas, uint32_t bx, uint32_t by)
{
    uint32_t n = cas.resolution / (uint32_t)kCloudShadowBlock;
    float inv_block = cas.inv_texel / (float)kCloudShadowBlock;
    float height = fmaxf(1.0f, h.deck_z - h.z_ref);
    float sky = 0.0f, sun = 0.0f;
    for (int i = 0; i < kCloudShadowAmbientTaps; ++i) {
        float u = ((float)i + 0.5f) / (float)kCloudShadowAmbientTaps;
        float reach = height * sqrtf(u / (1.0f - u));
        float phi = kGoldenAngle * (float)i;
        SVec2 v = cloud_shadow_block_fetch(
            blocks, n,
            (float)bx + (reach * cosf(phi) - h.slope.x * height) * inv_block,
            (float)by + (reach * sinf(phi) - h.slope.y * height) * inv_block);
        sky += v.x;
        sun += v.y;
    }
    float inv = 1.0f / (float)kCloudShadowAmbientTaps;
    sky *= inv;
    sun *= inv;
    return (sky + h.sun_to_sky * sun) / (1.0f - h.ground_albedo * (1.0f - sky));
}

/* Map as shading code sees it: linear texels plus optional bilinear textures over them. */
struct CloudShadowView {
    CloudShadowHeader       hdr{};
    const CloudShadowTexel* texels = nullptr;
    cudaTextureObject_t     tex[kCloudShadowCascades] = {0, 0, 0};

    SV_FN CloudShadowTexel fetch(int k, float gx, float gy) const {
        const CloudShadowCascade& cas = hdr.cascades[k];
#ifdef __CUDA_ARCH__
        if (tex[k]) {
            float2 v = tex2D<float2>(tex[k], gx + 0.5f, gy + 0.5f);
            return {v.x, v.y};
        }
#endif
        float hi = (float)cas.resolution - 1.0f;
        float fx = clampf(gx, 0.0f, hi), fy = clampf(gy, 0.0f, hi);
        uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy, last = cas.resolution - 1u;
        uint32_t x1 = x0 < last ? x0 + 1u : last;
        const CloudShadowTexel* r0 = texels + cas.offset + (size_t)y0 * cas.resolution;
        const CloudShadowTexel* r1 = y0 < last ? r0 + cas.resolution : r0;
        float tx = fx - (float)x0, ty = fy - (float)y0;
        return {lerpf(lerpf(r0[x0].sun_tr, r0[x1].sun_tr, tx), lerpf(r1[x0].sun_tr, r1[x1].sun_tr, tx), ty),
                lerpf(lerpf(r0[x0].ambient, r0[x1].ambient, tx), lerpf(r1[x0].ambient, r1[x1].ambient, tx), ty)};
    }

    SV_FN CloudShadowSample sample(SVec3 pos, float time_s) const {
        CloudShadowSample out;
        if (!hdr.valid || vol_altitude(pos, hdr.inv_2r) > hdr.ceiling_z) return out;
        float dz = pos.z - hdr.z_ref;
        float dt = time_s - hdr.time_s;
        float x = pos.x - hdr.slope.x * dz - hdr.wind_mps.x * dt;
        float y = pos.y - hdr.slope.y * dz - hdr.wind_mps.y * dt;
        for (int k = 0; k < (int)hdr.cascade_count; ++k) {
            const CloudShadowCascade& cas = hdr.cascades[k];
            float gx = (x - cas.center.x + cas.half_extent_m) * cas.inv_texel - 0.5f;
            float gy = (y - cas.center.y + cas.half_extent_m) * cas.inv_texel - 0.5f;
            float n = (float)cas.resolution;
            float edge = fminf(fminf(gx, gy), n - 1.0f - fmaxf(gx, gy));
            if (edge < 0.0f) continue;
            CloudShadowTexel s = fetch(k, gx, gy);
            float fade = edge * 16.0f / n;
            if (fade < 1.0f && k + 1 < (int)hdr.cascade_count) {
                const CloudShadowCascade& nx = hdr.cascades[k + 1];
                CloudShadowTexel o = fetch(k + 1,
                    (x - nx.center.x + nx.half_extent_m) * nx.inv_texel - 0.5f,
                    (y - nx.center.y + nx.half_extent_m) * nx.inv_texel - 0.5f);
                s.sun_tr = lerpf(o.sun_tr, s.sun_tr, fade);
                s.ambient = lerpf(o.ambient, s.ambient, fade);
            }
            out.sun_tr = s.sun_tr;
            out.ambient = s.ambient;
            out.valid = true;
            return out;
        }
        return out;
    }

    /* The map where it holds, otherwise an exact raymarch: peaks above cloud base, aircraft,
     * and points outside every cascade. */
    __device__ inline CloudShadowSample visibility(const SCloudGpuView& c, SVec3 pos, float time_s) const {
        CloudShadowSample s = sample(pos, time_s);
        if (!s.valid) {
            s.sun_tr = cloud_sun_transmittance_at(c, pos, hdr.sun, hdr.wind_mps, time_s);
            s.valid = true;
        }
        return s;
    }
};

static __global__ void cloud_shadow_bake_kernel(SCloudGpuView c, CloudShadowHeader h, int k, float* raw) {
    const CloudShadowCascade& cas = h.cascades[k];
    uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= cas.resolution || iy >= cas.resolution) return;
    uint32_t n = cas.supersample;
    float sum = 0.0f;
    for (uint32_t s = 0; s < n * n; ++s) {
        float ux = (float)ix + ((float)(s % n) + 0.5f) / (float)n;
        float uy = (float)iy + ((float)(s / n) + 0.5f) / (float)n;
        SVec3 p{cas.center.x - cas.half_extent_m + ux * cas.texel_m,
                cas.center.y - cas.half_extent_m + uy * cas.texel_m, h.z_ref};
        sum += cloud_sun_transmittance_at(c, p, h.sun, h.wind_mps, h.time_s);
    }
    raw[(size_t)iy * cas.resolution + ix] = sum / (float)(n * n);
}

static __global__ void cloud_shadow_block_kernel(const float* raw, CloudShadowHeader h, int k, SVec2* blocks) {
    const CloudShadowCascade& cas = h.cascades[k];
    uint32_t n = cas.resolution / (uint32_t)kCloudShadowBlock;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n) blocks[i] = cloud_shadow_block(raw, h, cas, i % n, i / n);
}

static __global__ void cloud_shadow_ambient_kernel(const SVec2* blocks, CloudShadowHeader h, int k, SVec2* ambient) {
    const CloudShadowCascade& cas = h.cascades[k];
    uint32_t n = cas.resolution / (uint32_t)kCloudShadowBlock;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n) ambient[i] = {cloud_shadow_ambient(blocks, h, cas, i % n, i / n), 0.0f};
}

static __global__ void cloud_shadow_resolve_kernel(
    const float* raw, const SVec2* ambient, CloudShadowHeader h, int k, CloudShadowTexel* out)
{
    const CloudShadowCascade& cas = h.cascades[k];
    uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= cas.resolution || iy >= cas.resolution) return;
    uint32_t n = cas.resolution / (uint32_t)kCloudShadowBlock;
    float inv = 1.0f / (float)kCloudShadowBlock;
    SVec2 a = cloud_shadow_block_fetch(ambient, n, ((float)ix + 0.5f) * inv - 0.5f, ((float)iy + 0.5f) * inv - 0.5f);
    out[cas.offset + (size_t)iy * cas.resolution + ix] = {cloud_shadow_filter_texel(raw, h, cas, ix, iy), a.x};
}

/* Owns the map's device memory. bake() reuses it, so a per-frame bake allocates nothing. */
struct CloudShadowMap {
    CloudShadowView   view{};
    CloudShadowTexel* d_texels  = nullptr;
    float*            d_raw     = nullptr;
    SVec2*            d_blocks  = nullptr;
    SVec2*            d_ambient = nullptr;
    size_t            capacity  = 0;
    uint32_t          bound_resolution = 0;

    CloudShadowMap() = default;
    CloudShadowMap(const CloudShadowMap&) = delete;
    CloudShadowMap& operator=(const CloudShadowMap&) = delete;
    ~CloudShadowMap() { destroy(); }

    void destroy() {
        for (auto& t : view.tex) {
            if (t) cudaDestroyTextureObject(t);
            t = 0;
        }
        cudaFree(d_texels);
        cudaFree(d_raw);
        cudaFree(d_blocks);
        cudaFree(d_ambient);
        d_texels = nullptr;
        d_raw = nullptr;
        d_blocks = d_ambient = nullptr;
        capacity = 0;
        bound_resolution = 0;
        view = CloudShadowView{};
    }

    /* Queue the bake on the current device. Returns false when allocation or launch fails. */
    bool bake(const SCloudGpuView& c, const CloudShadowSpec& spec) {
        CloudShadowHeader h = CloudShadowHeader::plan(c, spec);
        if (!h.valid || h.cascade_count == 0u) {
            view.hdr = h;
            view.hdr.valid = 0u;
            return true;
        }
        uint32_t res = h.cascades[0].resolution;
        size_t layer = (size_t)res * res;
        size_t need = layer * h.cascade_count;
        if (need > capacity || res != bound_resolution) {
            destroy();
            size_t nb = layer / (size_t)(kCloudShadowBlock * kCloudShadowBlock);
            if (cudaMalloc(&d_texels, need * sizeof(CloudShadowTexel)) != cudaSuccess ||
                cudaMalloc(&d_raw, layer * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_blocks, nb * sizeof(SVec2)) != cudaSuccess ||
                cudaMalloc(&d_ambient, nb * sizeof(SVec2)) != cudaSuccess) {
                destroy();
                return false;
            }
            for (uint32_t k = 0; k < h.cascade_count; ++k) {
                cudaResourceDesc rd{};
                rd.resType = cudaResourceTypePitch2D;
                rd.res.pitch2D.devPtr = d_texels + h.cascades[k].offset;
                rd.res.pitch2D.desc = cudaCreateChannelDesc<float2>();
                rd.res.pitch2D.width = res;
                rd.res.pitch2D.height = res;
                rd.res.pitch2D.pitchInBytes = (size_t)res * sizeof(CloudShadowTexel);
                cudaTextureDesc td{};
                td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
                td.filterMode = cudaFilterModeLinear;
                td.readMode = cudaReadModeElementType;
                if (cudaCreateTextureObject(&view.tex[k], &rd, &td, nullptr) != cudaSuccess) {
                    destroy();
                    return false;
                }
            }
            capacity = need;
            bound_resolution = res;
        }
        view.hdr = h;
        view.texels = d_texels;
        int groups = (int)((res + 15u) / 16u);
        dim3 grid2(groups, groups), block2(16, 16);
        int nb = (int)(layer / (size_t)(kCloudShadowBlock * kCloudShadowBlock));
        for (int k = 0; k < (int)h.cascade_count; ++k) {
            cloud_shadow_bake_kernel<<<grid2, block2>>>(c, h, k, d_raw);
            cloud_shadow_block_kernel<<<(nb + 255) / 256, 256>>>(d_raw, h, k, d_blocks);
            cloud_shadow_ambient_kernel<<<(nb + 255) / 256, 256>>>(d_blocks, h, k, d_ambient);
            cloud_shadow_resolve_kernel<<<grid2, block2>>>(d_raw, d_ambient, h, k, d_texels);
        }
        return cudaGetLastError() == cudaSuccess;
    }
};

/* ============================================================================
 * 2a. Terrain & Canopy Sun Shadow Mask
 * ============================================================================ */

struct WeatherGrid2 {
    SVec2    min_xy;
    float    cell_m   = 0.0f;
    float    inv_cell = 0.0f;
    uint32_t cols     = 0u;
    uint32_t rows     = 0u;

    __host__ static WeatherGrid2 make(SVec2 min_xy, float cell_m, uint32_t cols, uint32_t rows) {
        WeatherGrid2 g;
        g.min_xy = min_xy;
        g.cell_m = cell_m;
        g.inv_cell = 1.0f / cell_m;
        g.cols = cols;
        g.rows = rows;
        return g;
    }
};

struct Grid2Tap {
    uint32_t i00, i10, i01, i11;
    float    tx, ty;

    SV_HD Grid2Tap(const WeatherGrid2& g, float x, float y) {
        float fx = clampf((x - g.min_xy.x) * g.inv_cell - 0.5f, 0.0f, (float)g.cols - 1.0f);
        float fy = clampf((y - g.min_xy.y) * g.inv_cell - 0.5f, 0.0f, (float)g.rows - 1.0f);
        uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
        uint32_t x1 = x0 + 1u < g.cols ? x0 + 1u : g.cols - 1u;
        uint32_t y1 = y0 + 1u < g.rows ? y0 + 1u : g.rows - 1u;
        i00 = y0 * g.cols + x0;
        i10 = y0 * g.cols + x1;
        i01 = y1 * g.cols + x0;
        i11 = y1 * g.cols + x1;
        tx = fx - (float)x0;
        ty = fy - (float)y0;
    }
    SV_HD float mix(float a, float b, float c, float d) const {
        return lerpf(lerpf(a, b, tx), lerpf(c, d, tx), ty);
    }
};

struct SunShadowTexel {
    float terrain_z, terrain_soft_m, canopy_z, canopy_tr;
};

struct SunShadowView {
    WeatherGrid2          grid;
    float                 canopy_depth_m = 1.0f;
    const SunShadowTexel* texels = nullptr;

    SV_FN float visibility(SVec3 pos) const {
        if (!texels) return 1.0f;
        float fx = (pos.x - grid.min_xy.x) * grid.inv_cell;
        float fy = (pos.y - grid.min_xy.y) * grid.inv_cell;
        if (fx < 0.0f || fy < 0.0f || fx > (float)grid.cols || fy > (float)grid.rows) return 1.0f;
        Grid2Tap t(grid, pos.x, pos.y);
        const SunShadowTexel a = texels[t.i00], b = texels[t.i10], c = texels[t.i01], d = texels[t.i11];
        float terrain_z = t.mix(a.terrain_z, b.terrain_z, c.terrain_z, d.terrain_z);
        float soft = t.mix(a.terrain_soft_m, b.terrain_soft_m, c.terrain_soft_m, d.terrain_soft_m);
        float canopy_z = t.mix(a.canopy_z, b.canopy_z, c.canopy_z, d.canopy_z);
        float canopy_tr = t.mix(a.canopy_tr, b.canopy_tr, c.canopy_tr, d.canopy_tr);
        float lit = smoothstep(terrain_z - soft, terrain_z + soft, pos.z);
        float above = saturate(1.0f - (canopy_z - pos.z) / canopy_depth_m);
        return lit * powf(fmaxf(canopy_tr, 1e-6f), 1.0f - above);
    }
};

/* Shadow ceiling of one cell. `canopy_h` may be null. */
SV_FN SunShadowTexel sun_shadow_texel(
    const WeatherGrid2& g, const float* ground, const float* canopy_h, float canopy_sigma,
    SVec3 sun, float max_z, uint32_t ix, uint32_t iy)
{
    float flat = sqrtf(sun.x * sun.x + sun.y * sun.y);
    float x = g.min_xy.x + ((float)ix + 0.5f) * g.cell_m;
    float y = g.min_xy.y + ((float)iy + 0.5f) * g.cell_m;
    size_t here = (size_t)iy * g.cols + ix;
    float z0 = ground[here];
    SunShadowTexel out{z0 - 1.0f, 1.0f, z0, 1.0f};
    if (canopy_h) out.canopy_z = z0 + canopy_h[here];
    if (flat < 1e-4f) {
        if (canopy_h) out.canopy_tr = expf(-canopy_sigma * canopy_h[here]);
        return out;
    }
    float ux = sun.x / flat, uy = sun.y / flat;
    float rise = fmaxf(1e-3f, sun.z / flat);
    float slant = sqrtf(1.0f + rise * rise);
    float leaf_path = 0.0f;
    float x_max = g.min_xy.x + (float)g.cols * g.cell_m;
    float y_max = g.min_xy.y + (float)g.rows * g.cell_m;
    for (int i = 0; i < 4096; ++i) {
        float s = g.cell_m * (float)i * (1.0f + 0.01f * (float)i);
        float ds = g.cell_m * (1.0f + 0.02f * (float)i);
        float px = x + ux * s, py = y + uy * s;
        float ray_z = z0 + 1.5f + s * rise;
        if (ray_z > max_z || px < g.min_xy.x || py < g.min_xy.y || px > x_max || py > y_max) break;
        Grid2Tap t(g, px, py);
        float h = t.mix(ground[t.i00], ground[t.i10], ground[t.i01], ground[t.i11]);
        if (i > 0 && h - s * rise > out.terrain_z) {
            out.terrain_z = h - s * rise;
            out.terrain_soft_m = fmaxf(1.0f, kSolarAngularRadius * s * slant * slant);
        }
        if (canopy_h) {
            float top = t.mix(canopy_h[t.i00], canopy_h[t.i10], canopy_h[t.i01], canopy_h[t.i11]);
            if (top > 0.5f) {
                out.canopy_z = fmaxf(out.canopy_z, h + top - s * rise);
                if (ray_z < h + top && ray_z >= h) leaf_path += ds * slant;
            }
        }
    }
    out.canopy_tr = expf(-canopy_sigma * leaf_path);
    return out;
}

/* Launch over cols * rows threads. */
static __global__ void sun_shadow_kernel(
    WeatherGrid2 g, const float* ground, const float* canopy_h, float canopy_sigma,
    SVec3 sun, float max_z, SunShadowTexel* out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.cols * g.rows)
        out[i] = sun_shadow_texel(g, ground, canopy_h, canopy_sigma, sun, max_z, i % g.cols, i / g.cols);
}

/* ============================================================================
 * 2b. Valley Mist Field
 * ============================================================================ */

struct MistColumn {
    float ground_z;
    float pool_m;
};

struct WeatherGrid3 {
    SVec3    origin;
    SVec3    cell;
    uint32_t nx = 0u, ny = 0u, nz = 0u;
};

struct WeatherAirCell {
    SVec3 velocity;
    float temperature_k;
};

struct ValleyMistVolume {
    WeatherGrid2 grid;
    WeatherGrid3 air_grid;
    uint32_t     has_air       = 0u;
    float        sigma_550     = 0.0035f;
    float        pool_ref_m    = 35.0f;
    float        falloff_m     = 18.0f;
    float        background    = 0.06f;
    float        lid_z         = 1.0e6f;
    float        lid_width_m   = 40.0f;
    float        patch_scale_m = 180.0f;
    float        patch_amount  = 0.45f;
    SVec2        wind_mps;
    float        flow_period_s = 90.0f;
    float        ssa           = 0.995f;
    float        g_fwd         = 0.78f;
    float        g_back        = -0.25f;
    float        w_fwd         = 0.74f;
    float        ms_gain       = 0.85f;
    uint32_t     seed          = 0x4d495354u;
};

struct PoolCell {
    float level, depth, total, scale;
};

SV_FN PoolCell mist_pool_cell(const WeatherGrid2& g, const float* ground, const float* pool, int x, int y) {
    int cx = vol_clamp_index(x, (int)g.cols - 1);
    int cy = vol_clamp_index(y, (int)g.rows - 1);
    int w = (int)g.cols;
    int i = cy * w + cx;
    PoolCell c;
    c.level = ground[i] + pool[i];
    c.depth = pool[i];
    auto flow = [&](int j) { return fmaxf(0.0f, c.level - (ground[j] + pool[j])); };
    c.total = flow(cx > 0 ? i - 1 : i) + flow(cx + 1 < w ? i + 1 : i)
            + flow(cy > 0 ? i - w : i) + flow(cy + 1 < (int)g.rows ? i + w : i);
    c.scale = c.total > 1e-9f ? fminf(0.2f, 0.9f * pool[i] / c.total) : 0.0f;
    return c;
}

SV_FN float mist_pool_step(
    const WeatherGrid2& g, const float* ground, const float* pool, float source_m, float loss, int x, int y)
{
    PoolCell c = mist_pool_cell(g, ground, pool, x, y);
    float gain = 0.0f;
    constexpr int off[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (int k = 0; k < 4; ++k) {
        int nx = x + off[k][0], ny = y + off[k][1];
        if (nx < 0 || ny < 0 || nx >= (int)g.cols || ny >= (int)g.rows) continue;
        PoolCell n = mist_pool_cell(g, ground, pool, nx, ny);
        gain += n.scale * fmaxf(0.0f, n.level - c.level);
    }
    return (c.depth + gain - c.scale * c.total) * (1.0f - loss) + source_m;
}

static __global__ void mist_pool_kernel(
    WeatherGrid2 g, const float* ground, const float* pool, float source_m, float loss, float* out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.cols * g.rows)
        out[i] = mist_pool_step(g, ground, pool, source_m, loss, (int)(i % g.cols), (int)(i / g.cols));
}

SV_FN float saturation_humidity(float temperature_k, float pressure_pa) {
    float c = temperature_k - 273.15f;
    float es = 610.94f * expf(17.625f * c / (c + 243.04f));
    return 0.622f * es / fmaxf(1.0f, pressure_pa - 0.378f * es);
}

struct MistSample {
    float sigma       = 0.0f;
    float depth_above = 0.0f;
};

SV_FN bool grid3_tap(const WeatherGrid3& g, SVec3 p, uint32_t idx[8], SVec3& t) {
    float fx = (p.x - g.origin.x) / g.cell.x;
    float fy = (p.y - g.origin.y) / g.cell.y;
    float fz = (p.z - g.origin.z) / g.cell.z;
    if (!(fx >= 0.0f && fy >= 0.0f && fz >= 0.0f && fx <= (float)g.nx && fy <= (float)g.ny && fz <= (float)g.nz))
        return false;
    float cx = clampf(fx - 0.5f, 0.0f, (float)g.nx - 1.0f);
    float cy = clampf(fy - 0.5f, 0.0f, (float)g.ny - 1.0f);
    float cz = clampf(fz - 0.5f, 0.0f, (float)g.nz - 1.0f);
    uint32_t x0 = (uint32_t)cx, y0 = (uint32_t)cy, z0 = (uint32_t)cz;
    uint32_t dx = x0 + 1u < g.nx ? 1u : 0u;
    uint32_t dy = y0 + 1u < g.ny ? g.nx : 0u;
    uint32_t dz = z0 + 1u < g.nz ? g.nx * g.ny : 0u;
    uint32_t i = (z0 * g.ny + y0) * g.nx + x0;
    for (int k = 0; k < 8; ++k)
        idx[k] = i + ((k & 1) ? dx : 0u) + ((k & 2) ? dy : 0u) + ((k & 4) ? dz : 0u);
    t = {cx - (float)x0, cy - (float)y0, cz - (float)z0};
    return true;
}

SV_HD SVec4 vol_mix4(const SVec4& a, const SVec4& b, float t) {
    return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t), lerpf(a.w, b.w, t)};
}

struct MistView {
    ValleyMistVolume  vol;
    const MistColumn* columns = nullptr;
    const SVec4*      air     = nullptr;   /* wind xyz, relative humidity w */

    SV_FN SVec4 air_at(SVec3 p) const {
        uint32_t i[8];
        SVec3 t;
        if (!vol.has_air || !grid3_tap(vol.air_grid, p, i, t)) return {vol.wind_mps.x, vol.wind_mps.y, 0.0f, 1.0f};
        SVec4 a = vol_mix4(vol_mix4(air[i[0]], air[i[1]], t.x), vol_mix4(air[i[2]], air[i[3]], t.x), t.y);
        SVec4 b = vol_mix4(vol_mix4(air[i[4]], air[i[5]], t.x), vol_mix4(air[i[6]], air[i[7]], t.x), t.y);
        return vol_mix4(a, b, t.z);
    }

    SV_FN float billow(SVec3 q) const {
        float s = 1.0f / vol.patch_scale_m;
        SVec3 a{q.x * s, q.y * s, q.z * s * 2.5f};
        SVec3 b{a.x * 2.9f + 7.3f, a.y * 2.9f - 3.1f, a.z * 2.9f + 1.7f};
        return 0.67f * vol_noise3(a, vol.seed) + 0.33f * vol_noise3(b, vol.seed ^ 0x9e3779b9u);
    }

    SV_FN MistSample sample(SVec3 p, float time_s) const {
        MistSample out;
        if (!columns || vol.sigma_550 <= 0.0f) return out;
        Grid2Tap t(vol.grid, p.x, p.y);
        const MistColumn a = columns[t.i00], b = columns[t.i10], c = columns[t.i01], d = columns[t.i11];
        float ground = t.mix(a.ground_z, b.ground_z, c.ground_z, d.ground_z);
        float pool = t.mix(a.pool_m, b.pool_m, c.pool_m, d.pool_m);
        float top = ground + pool;
        if (p.z > top + 10.0f * vol.falloff_m) return out;
        float n, humid = 1.0f;
        if (vol.has_air) {
            SVec4 w4 = air_at(p);
            SVec3 adv{w4.x, w4.y, w4.z};
            humid = w4.w;
            float ph = time_s / vol.flow_period_s;
            float f0 = ph - floorf(ph);
            float f1 = f0 + 0.5f - floorf(f0 + 0.5f);
            n = lerpf(billow(vol_along(p, adv, -(f0 - 0.5f) * vol.flow_period_s)),
                      billow(vol_along(p, adv, -(f1 - 0.5f) * vol.flow_period_s)),
                      fabsf(2.0f * f0 - 1.0f));
        } else {
            n = billow({p.x - vol.wind_mps.x * time_s, p.y - vol.wind_mps.y * time_s, p.z});
        }
        float swing = vol.patch_amount * (2.0f * n - 1.0f);
        float h = p.z - top - 2.0f * swing * vol.falloff_m;
        float fill = saturate(pool / vol.pool_ref_m);
        float decay = expf(-fmaxf(0.0f, h) / vol.falloff_m);
        float ground_fog = vol.background * expf(-fmaxf(0.0f, p.z - ground) / vol.falloff_m);
        float lid = 1.0f - smoothstep(vol.lid_z - vol.lid_width_m, vol.lid_z + vol.lid_width_m, p.z);
        float gate = vol.sigma_550 * lid * smoothstep(0.88f, 1.0f, humid);
        out.sigma = gate * (1.0f + swing) * fmaxf(fill * decay, ground_fog);
        out.depth_above = gate * (fill * (fmaxf(0.0f, -h) + vol.falloff_m * decay) + vol.falloff_m * ground_fog);
        return out;
    }

    struct Phase {
        float m0, m1, m2, rayleigh, mie;
    };

    SV_FN Phase phase(const AerialMedium& air_m, float mu) const {
        return {cloud_dual_hg(vol.g_fwd, vol.g_back, vol.w_fwd, mu),
                cloud_dual_hg(0.5f * vol.g_fwd, 0.5f * vol.g_back, vol.w_fwd, mu),
                cloud_dual_hg(0.25f * vol.g_fwd, 0.25f * vol.g_back, vol.w_fwd, mu),
                kRayleighNorm * (1.0f + mu * mu),
                cloud_dual_hg(air_m.mie_g_fwd, air_m.mie_g_back, air_m.mie_w_fwd, mu)};
    }

    /* Mist, haze, and Rayleigh air at `p`. `sun_tint` is what already filtered the sunlight. */
    SV_FN MediumPoint point(
        const AerialMedium& air_m, const VolumetricLight& light, const Phase& ph, const SunShadowView& mask,
        const CloudShadowSample& cloud, SVec3 p, float time_s, SVec3 sun_tint) const
    {
        MistSample m = sample(p, time_s);
        float z = fmaxf(0.0f, vol_altitude(p, air_m.inv_2r));
        SVec3 ray = air_m.rayleigh * expf(-z * air_m.inv_rayleigh_h);
        SVec3 mie = air_m.mie * expf(-z * air_m.inv_mie_h);
        float sun = cloud.sun_tr * mask.visibility(p);
        float beam = vol_sun_scatter(m.depth_above / fmaxf(light.sun.z, 0.08f), ph.m0, ph.m1, ph.m2, vol.ms_gain);
        float mist_scat = m.sigma * vol.ssa;
        SVec3 lit = SVec3(mist_scat * beam) + ray * ph.rayleigh + mie * (air_m.mie_ssa * ph.mie);
        SVec3 scat = SVec3(mist_scat) + ray + mie * air_m.mie_ssa;
        return {SVec3(m.sigma) + ray + mie,
                light.sun_rgb * sun_tint * sun * lit + light.sky_rgb * cloud.ambient * scat};
    }

    /* Mist, haze, and Rayleigh air together, testing terrain, canopy, and cloud shadow per step. */
    SV_FN VolumetricSegment march(
        const AerialMedium& air_m, const VolumetricLight& light, const SunShadowView& mask,
        const CloudShadowView& shadows, SVec3 origin, SVec3 dir, float t0, float t1,
        float time_s, float jitter, uint32_t steps) const
    {
        VolumetricSegment seg;
        if (t1 <= t0) return seg;
        Phase ph = phase(air_m, dot(dir, light.sun));
        float a = t0;
        for (uint32_t i = 0; i < steps; ++i) {
            float b = mist_step_edge(i + 1u, steps, t0, t1);
            SVec3 p = vol_along(origin, dir, a + (b - a) * jitter);
            segment_extend(seg, point(air_m, light, ph, mask, shadows.sample(p, time_s), p, time_s, SVec3(1.0f)), b - a);
            a = b;
        }
        return seg;
    }
};

/* ============================================================================
 * 3. Wildfire Smoke, Dust, & Flame Plumes
 * ============================================================================ */

struct PlumeVoxel {
    float smoke_density = 0.0f;
    float temperature_k = 0.0f;
    float soot_albedo   = 0.85f;
    float dust_density  = 0.0f;
    SVec3 velocity;
    float reserved      = 0.0f;
};

struct VolumetricPlumeGrid {
    WeatherGrid3 grid;
    float        ambient_k      = 293.0f;
    float        curl_period_m  = 1.0f;
    float        curl_amp_m     = 0.0f;
    float        curl_core_g_m3 = 0.4f;
    float        loft_mps       = 1.5f;
    float        flow_period_s  = 8.0f;
    uint32_t     sun_steps      = 8u;

    __host__ static VolumetricPlumeGrid for_grid(const WeatherGrid3& g, float ambient_k) {
        VolumetricPlumeGrid h;
        h.grid = g;
        h.ambient_k = ambient_k;
        h.curl_period_m = 9.0f * g.cell.x;
        h.curl_amp_m = 0.7f * g.cell.x;
        return h;
    }

    SV_FN bool span(SVec3 origin, SVec3 dir, float t_max, float& t0, float& t1) const {
        SVec3 lo = grid.origin;
        SVec3 hi{lo.x + grid.cell.x * (float)grid.nx, lo.y + grid.cell.y * (float)grid.ny,
                 lo.z + grid.cell.z * (float)grid.nz};
        float ix = 1.0f / (fabsf(dir.x) > 1e-9f ? dir.x : 1e-9f);
        float iy = 1.0f / (fabsf(dir.y) > 1e-9f ? dir.y : 1e-9f);
        float iz = 1.0f / (fabsf(dir.z) > 1e-9f ? dir.z : 1e-9f);
        float ax = (lo.x - origin.x) * ix, bx = (hi.x - origin.x) * ix;
        float ay = (lo.y - origin.y) * iy, by = (hi.y - origin.y) * iy;
        float az = (lo.z - origin.z) * iz, bz = (hi.z - origin.z) * iz;
        t0 = fmaxf(fmaxf(0.0f, fminf(ax, bx)), fmaxf(fminf(ay, by), fminf(az, bz)));
        t1 = fminf(fminf(t_max, fmaxf(ax, bx)), fminf(fmaxf(ay, by), fmaxf(az, bz)));
        return t1 > t0;
    }
};

struct PlumeCoeffs {
    SVec3 extinction, scattering, emission;
};

struct PlumeOptics {
    SVec3 smoke_ext;
    SVec3 black_abs;
    SVec3 brown_abs;
    SVec3 dust_ext;
    SVec3 dust_ssa;
    float g_fwd, g_back, w_fwd, ms_gain, powder;
    float flame_kappa, flame_start_k, flame_full_k, emission_gain;
    SVec3 flame_lut[kFlameLutSize];

    __host__ static PlumeOptics wildfire() {
        const float r = 610.0f / 550.0f, b = 465.0f / 550.0f, k = 4.4f;
        PlumeOptics o;
        o.smoke_ext = {k * powf(r, -1.6f), k, k * powf(b, -1.6f)};
        o.black_abs = {k * powf(r, -1.0f), k, k * powf(b, -1.0f)};
        o.brown_abs = {k * powf(r, -4.5f), k, k * powf(b, -4.5f)};
        o.dust_ext = {0.57f, 0.58f, 0.6f};
        o.dust_ssa = {0.97f, 0.93f, 0.81f};
        o.g_fwd = 0.66f;
        o.g_back = -0.2f;
        o.w_fwd = 0.84f;
        o.ms_gain = 0.9f;
        o.powder = 0.6f;
        o.flame_kappa = 0.4f;
        o.flame_start_k = 900.0f;
        o.flame_full_k = 1500.0f;
        o.emission_gain = 1.0f;
        for (int i = 0; i < kFlameLutSize; ++i) {
            float t = kFlameLutT0 + (kFlameLutT1 - kFlameLutT0) * (float)i / (float)(kFlameLutSize - 1);
            o.flame_lut[i] = vmax(blackbody_radiance_12(t).to_linear_srgb(), SVec3(0.0f));
        }
        return o;
    }

    SV_FN SVec3 flame_radiance(float temperature_k) const {
        if (temperature_k < kFlameLutT0) return SVec3(0.0f);
        const float last = (float)(kFlameLutSize - 1);
        float f = fminf(last, (temperature_k - kFlameLutT0) / (kFlameLutT1 - kFlameLutT0) * last);
        int i = (int)f;
        if (i > kFlameLutSize - 2) i = kFlameLutSize - 2;
        return vol_mix(flame_lut[i], flame_lut[i + 1], f - (float)i);
    }

    SV_FN PlumeCoeffs coeffs(const PlumeVoxel& s) const {
        SVec3 smoke = smoke_ext * s.smoke_density;
        SVec3 soot = vol_mix(black_abs, brown_abs, s.soot_albedo) * ((1.0f - s.soot_albedo) * s.smoke_density);
        SVec3 smoke_abs{fminf(smoke.x, soot.x), fminf(smoke.y, soot.y), fminf(smoke.z, soot.z)};
        SVec3 dust = dust_ext * s.dust_density;
        float flame = flame_kappa * smoothstep(flame_start_k, flame_full_k, s.temperature_k);
        PlumeCoeffs c;
        c.extinction = smoke + dust + SVec3(flame);
        c.scattering = (smoke - smoke_abs) + dust * dust_ssa;
        c.emission = SVec3(0.0f);
        if (s.temperature_k >= kFlameLutT0)
            c.emission = (smoke_abs + SVec3(flame)) * flame_radiance(s.temperature_k) * emission_gain;
        return c;
    }
};

struct PlumeView {
    VolumetricPlumeGrid hdr;
    const PlumeVoxel*   voxels   = nullptr;
    const SVec3*        curl     = nullptr;    /* 32^3, tiled */
    cudaTextureObject_t tex_mass = 0;          /* smoke, temperature, albedo, dust */
    cudaTextureObject_t tex_flow = 0;          /* velocity xyz */
    cudaTextureObject_t tex_curl = 0;

    SV_FN bool to_uvw(SVec3 p, SVec3& u) const {
        u = {(p.x - hdr.grid.origin.x) / hdr.grid.cell.x, (p.y - hdr.grid.origin.y) / hdr.grid.cell.y,
             (p.z - hdr.grid.origin.z) / hdr.grid.cell.z};
        return u.x >= 0.0f && u.y >= 0.0f && u.z >= 0.0f &&
               u.x <= (float)hdr.grid.nx && u.y <= (float)hdr.grid.ny && u.z <= (float)hdr.grid.nz;
    }

    /* `flow` false skips velocity, which only the displaced first tap needs. */
    SV_FN PlumeVoxel fetch(SVec3 p, bool flow = true) const {
        PlumeVoxel out;
        out.temperature_k = hdr.ambient_k;
#ifdef __CUDA_ARCH__
        if (tex_mass) {
            SVec3 u;
            if (!to_uvw(p, u)) return out;
            float4 m = tex3D<float4>(tex_mass, u.x, u.y, u.z);
            out.smoke_density = m.x;
            out.temperature_k = m.y;
            out.soot_albedo = m.z;
            out.dust_density = m.w;
            if (flow) {
                float4 v = tex3D<float4>(tex_flow, u.x, u.y, u.z);
                out.velocity = {v.x, v.y, v.z};
            }
            return out;
        }
#endif
        uint32_t i[8];
        SVec3 t;
        if (!grid3_tap(hdr.grid, p, i, t)) return out;
        out.smoke_density = out.temperature_k = out.soot_albedo = out.dust_density = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float w = ((k & 1) ? t.x : 1.0f - t.x) * ((k & 2) ? t.y : 1.0f - t.y) * ((k & 4) ? t.z : 1.0f - t.z);
            const PlumeVoxel& v = voxels[i[k]];
            out.smoke_density += w * v.smoke_density;
            out.temperature_k += w * v.temperature_k;
            out.soot_albedo += w * v.soot_albedo;
            out.dust_density += w * v.dust_density;
            if (flow) out.velocity += v.velocity * w;
        }
        return out;
    }

    SV_FN SVec3 curl_at(SVec3 uvw) const {
#ifdef __CUDA_ARCH__
        if (tex_curl) {
            float4 c = tex3D<float4>(tex_curl, uvw.x, uvw.y, uvw.z);
            return {c.x, c.y, c.z};
        }
#endif
        constexpr int N = SCloudGpuView::CN;
        float fx = uvw.x * (float)N - 0.5f, fy = uvw.y * (float)N - 0.5f, fz = uvw.z * (float)N - 0.5f;
        float bx = floorf(fx), by = floorf(fy), bz = floorf(fz);
        int x = (int)bx, y = (int)by, z = (int)bz;
        float tx = fx - bx, ty = fy - by, tz = fz - bz;
        SVec3 out(0.0f);
        for (int k = 0; k < 8; ++k) {
            int i = x + (k & 1), j = y + ((k >> 1) & 1), l = z + ((k >> 2) & 1);
            float w = ((k & 1) ? tx : 1.0f - tx) * ((k & 2) ? ty : 1.0f - ty) * ((k & 4) ? tz : 1.0f - tz);
            out += curl[((l & (N - 1)) * N + (j & (N - 1))) * N + (i & (N - 1))] * w;
        }
        return out;
    }

    SV_FN PlumeVoxel sample(SVec3 p, float time_s) const {
        PlumeVoxel base = fetch(p);
        if (hdr.curl_amp_m <= 0.0f) return base;
        SVec3 flow{base.velocity.x, base.velocity.y, base.velocity.z + hdr.loft_mps};
        float ph = time_s / hdr.flow_period_s;
        float f0 = ph - floorf(ph);
        float f1 = f0 + 0.5f - floorf(f0 + 0.5f);
        float inv = 1.0f / hdr.curl_period_m;
        SVec3 q0 = vol_along(p, flow, -(f0 - 0.5f) * hdr.flow_period_s) * inv;
        SVec3 q1 = vol_along(p, flow, -(f1 - 0.5f) * hdr.flow_period_s) * inv;
        SVec3 c = vol_mix(curl_at(q0) + curl_at(q0 * 3.1f) * 0.4f, curl_at(q1) + curl_at(q1 * 3.1f) * 0.4f,
                          fabsf(2.0f * f0 - 1.0f));
        float amp = hdr.curl_amp_m / (1.0f + (base.smoke_density + base.dust_density) / hdr.curl_core_g_m3);
        return fetch(vol_along(p, c, amp), false);
    }

    SV_FN SVec3 sun_depth(const PlumeOptics& o, SVec3 p, SVec3 sun) const {
        float t0, t1;
        if (!hdr.span(p, sun, 1e9f, t0, t1)) return SVec3(0.0f);
        float smoke = 0.0f, dust = 0.0f, n = (float)hdr.sun_steps;
        for (uint32_t i = 0; i < hdr.sun_steps; ++i) {
            float u0 = (float)i / n, u1 = (float)(i + 1u) / n;
            float a = t0 + (t1 - t0) * u0 * u0;
            float ds = t0 + (t1 - t0) * u1 * u1 - a;
            PlumeVoxel s = fetch(vol_along(p, sun, a + 0.5f * ds), false);
            smoke += s.smoke_density * ds;
            dust += s.dust_density * ds;
        }
        return o.smoke_ext * smoke + o.dust_ext * dust;
    }

    /* Direct sunlight left after the plume. Blue goes first, so thin smoke casts orange light. */
    SV_FN SVec3 sun_transmittance(const PlumeOptics& o, SVec3 p, SVec3 sun) const {
        return vol_exp3(-sun_depth(o, p, sun));
    }

    struct Phase {
        float p0, p1, p2, powder;
    };

    /* Powder darkening belongs to views away from the sun; forward views keep the silver lining. */
    SV_FN static Phase phase(const PlumeOptics& o, float mu) {
        return {cloud_dual_hg(o.g_fwd, o.g_back, o.w_fwd, mu),
                cloud_dual_hg(0.5f * o.g_fwd, 0.5f * o.g_back, o.w_fwd, mu),
                cloud_dual_hg(0.25f * o.g_fwd, 0.25f * o.g_back, o.w_fwd, mu),
                o.powder * saturate(0.5f - 0.5f * mu)};
    }

    /* Smoke, dust, and flame coefficients `c` lit through sun optical depth `tau`. */
    SV_FN static MediumPoint point(
        const PlumeOptics& o, const VolumetricLight& light, const Phase& ph, const PlumeCoeffs& c, SVec3 tau,
        float sun_tr, float ambient)
    {
        float edge = 1.0f - ph.powder * expf(-2.0f * tau.y);
        SVec3 beam = SVec3{vol_sun_scatter(tau.x, ph.p0, ph.p1, ph.p2, o.ms_gain),
                           vol_sun_scatter(tau.y, ph.p0, ph.p1, ph.p2, o.ms_gain),
                           vol_sun_scatter(tau.z, ph.p0, ph.p1, ph.p2, o.ms_gain)} * (sun_tr * edge);
        float shade = ambient * (0.3f + 0.7f * expf(-0.25f * tau.y));
        return {c.extinction, c.scattering * (light.sun_rgb * beam + light.sky_rgb * shade) + c.emission};
    }

    /* The plume alone. `sun_tr` and `ambient` carry cloud shadow into it. */
    SV_FN VolumetricSegment march(
        const PlumeOptics& o, const VolumetricLight& light, SVec3 origin, SVec3 dir, float t0, float t1,
        float sun_tr, float ambient, float time_s, float jitter, uint32_t steps) const
    {
        VolumetricSegment seg;
        if (t1 <= t0) return seg;
        Phase ph = phase(o, dot(dir, light.sun));
        float ds = (t1 - t0) / (float)steps;
        for (uint32_t i = 0; i < steps; ++i) {
            SVec3 p = vol_along(origin, dir, t0 + ((float)i + jitter) * ds);
            PlumeCoeffs c = o.coeffs(sample(p, time_s));
            if (c.extinction.y <= 1e-7f) continue;
            segment_extend(seg, point(o, light, ph, c, sun_depth(o, p, light.sun), sun_tr, ambient), ds);
            if (seg.opaque()) return seg;
        }
        return seg;
    }
};

/* One ray through mist, clear air, and a plume. The plume's box is stepped evenly `plume_steps`
 * times and holds both media; `mist_steps` are shared over the rest of the ray, at least four on
 * each side. Smoke tints the sunlight reaching the mist around it. */
SV_FN VolumetricSegment march_weather(
    const MistView& mist, const PlumeView& plume, const PlumeOptics& optics, const AerialMedium& air,
    const VolumetricLight& light, const SunShadowView& mask, const CloudShadowView& shadows,
    SVec3 origin, SVec3 dir, float dist, float time_s, float jitter, uint32_t mist_steps, uint32_t plume_steps)
{
    VolumetricSegment seg;
    float enter = dist, leave = dist, a, b;
    bool hit = plume.hdr.span(origin, dir, dist, a, b);
    if (hit) {
        enter = a;
        leave = b;
    }
    uint32_t share = mist_steps;
    if (hit) {
        share = (uint32_t)((float)mist_steps * enter / fmaxf(1.0f, enter + dist - leave));
        if (share > mist_steps) share = mist_steps;
    }
    uint32_t rest = mist_steps - share;
    uint32_t n0 = share > 4u ? share : 4u;
    uint32_t n1 = hit ? n0 + plume_steps : n0;
    uint32_t n2 = leave < dist ? n1 + (rest > 4u ? rest : 4u) : n1;
    float mu = dot(dir, light.sun);
    MistView::Phase mist_ph = mist.phase(air, mu);
    PlumeView::Phase plume_ph = PlumeView::phase(optics, mu);
    float box_ds = (leave - enter) / (float)(plume_steps > 0u ? plume_steps : 1u);
    for (uint32_t i = 0; i < n2; ++i) {
        bool inside = i >= n0 && i < n1;
        float t, ds = box_ds;
        if (inside) {
            t = enter + (float)(i - n0) * box_ds;
        } else if (i < n0) {
            t = mist_step_edge(i, n0, 0.0f, enter);
            ds = mist_step_edge(i + 1u, n0, 0.0f, enter) - t;
        } else {
            t = mist_step_edge(i - n1, n2 - n1, leave, dist);
            ds = mist_step_edge(i - n1 + 1u, n2 - n1, leave, dist) - t;
        }
        SVec3 p = vol_along(origin, dir, t + ds * jitter);
        SVec3 tau = plume.sun_depth(optics, p, light.sun);
        CloudShadowSample cloud = shadows.sample(p, time_s);
        MediumPoint c = mist.point(air, light, mist_ph, mask, cloud, p, time_s, vol_exp3(-tau));
        if (inside) {
            PlumeCoeffs k = optics.coeffs(plume.sample(p, time_s));
            if (k.extinction.y > 1e-7f) {
                MediumPoint q = PlumeView::point(optics, light, plume_ph, k, tau, cloud.sun_tr, cloud.ambient);
                c.sigma += q.sigma;
                c.src += q.src;
            }
        }
        segment_extend(seg, c, ds);
        if (seg.opaque()) return seg;
    }
    return seg;
}

/* The 32^3 curl field that both SCloudGpuView and the Blood builder use for this seed. */
__host__ inline std::vector<SVec3> plume_curl_lut(uint64_t seed) {
    constexpr int N = SCloudGpuView::CN;
    const uint64_t s0 = splitmix64(seed ^ 0x88889999aaaabbbbULL);
    const uint64_t s1 = splitmix64(seed ^ 0x9999aaaabbbbccccULL);
    const uint64_t s2 = splitmix64(seed ^ 0xaaaabbbbccccddddULL);
    std::vector<SVec3> pot((size_t)N * N * N), out(pot.size());
    const float inv = 1.0f / (float)N;
    for (int i = 0; i < N * N * N; ++i) {
        float u = ((float)(i % N) + 0.5f) * inv;
        float v = ((float)(i / N % N) + 0.5f) * inv;
        float w = ((float)(i / (N * N)) + 0.5f) * inv;
        pot[(size_t)i] = {cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s0),
                          cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s1),
                          cloud_tileable_perlin3_fbm(u, v, w, 4, 2, s2)};
    }
    auto at = [&](int x, int y, int z) -> const SVec3& {
        return pot[(size_t)(((z & (N - 1)) * N + (y & (N - 1))) * N + (x & (N - 1)))];
    };
    double rms = 0.0;
    for (int i = 0; i < N * N * N; ++i) {
        int x = i % N, y = i / N % N, z = i / (N * N);
        SVec3 dx = at(x + 1, y, z) - at(x - 1, y, z);
        SVec3 dy = at(x, y + 1, z) - at(x, y - 1, z);
        SVec3 dz = at(x, y, z + 1) - at(x, y, z - 1);
        SVec3 c{dy.z - dz.y, dz.x - dx.z, dx.y - dy.x};
        out[(size_t)i] = c;
        rms += (double)dot(c, c);
    }
    float scale = (float)(1.0 / fmax(1e-5, sqrt(rms / (double)out.size())));
    for (SVec3& c : out) c *= scale;
    return out;
}

/* Owns plume textures. update() refreshes voxels in place while the grid size holds. */
struct PlumeResources {
    PlumeView   view{};
    cudaArray_t arr_mass = nullptr;
    cudaArray_t arr_flow = nullptr;
    cudaArray_t arr_curl = nullptr;

    PlumeResources() = default;
    PlumeResources(const PlumeResources&) = delete;
    PlumeResources& operator=(const PlumeResources&) = delete;
    ~PlumeResources() { destroy(); }

    void destroy() {
        for (cudaTextureObject_t* t : {&view.tex_mass, &view.tex_flow, &view.tex_curl}) {
            if (*t) cudaDestroyTextureObject(*t);
            *t = 0;
        }
        for (cudaArray_t* a : {&arr_mass, &arr_flow, &arr_curl}) {
            if (*a) cudaFreeArray(*a);
            *a = nullptr;
        }
        view = PlumeView{};
    }

    static bool make_volume(cudaExtent size, bool wrap, cudaArray_t& arr, cudaTextureObject_t& tex) {
        cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
        if (cudaMalloc3DArray(&arr, &desc, size) != cudaSuccess) return false;
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = arr;
        cudaTextureDesc td{};
        for (auto& m : td.addressMode) m = wrap ? cudaAddressModeWrap : cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeElementType;
        td.normalizedCoords = wrap ? 1 : 0;
        return cudaCreateTextureObject(&tex, &rd, &td, nullptr) == cudaSuccess;
    }

    static bool copy_volume(const std::vector<float4>& src, cudaExtent size, cudaArray_t arr) {
        cudaMemcpy3DParms cp{};
        cp.srcPtr = make_cudaPitchedPtr((void*)src.data(), size.width * sizeof(float4), size.width, size.height);
        cp.dstArray = arr;
        cp.extent = size;
        cp.kind = cudaMemcpyHostToDevice;
        return cudaMemcpy3D(&cp) == cudaSuccess;
    }

    bool upload(const VolumetricPlumeGrid& hdr, const PlumeVoxel* voxels, const std::vector<SVec3>& curl) {
        destroy();
        constexpr int N = SCloudGpuView::CN;
        cudaExtent size = make_cudaExtent(hdr.grid.nx, hdr.grid.ny, hdr.grid.nz);
        cudaExtent cube = make_cudaExtent(N, N, N);
        std::vector<float4> c4(curl.size());
        for (size_t i = 0; i < curl.size(); ++i) c4[i] = make_float4(curl[i].x, curl[i].y, curl[i].z, 0.0f);
        view.hdr = hdr;
        if (curl.size() != (size_t)N * N * N || !make_volume(size, false, arr_mass, view.tex_mass) ||
            !make_volume(size, false, arr_flow, view.tex_flow) || !make_volume(cube, true, arr_curl, view.tex_curl) ||
            !copy_volume(c4, cube, arr_curl) || !update(voxels)) {
            destroy();
            return false;
        }
        return true;
    }

    bool update(const PlumeVoxel* voxels) {
        cudaExtent size = make_cudaExtent(view.hdr.grid.nx, view.hdr.grid.ny, view.hdr.grid.nz);
        size_t n = size.width * size.height * size.depth;
        std::vector<float4> mass(n), flow(n);
        for (size_t i = 0; i < n; ++i) {
            const PlumeVoxel& v = voxels[i];
            mass[i] = make_float4(v.smoke_density, v.temperature_k, v.soot_albedo, v.dust_density);
            flow[i] = make_float4(v.velocity.x, v.velocity.y, v.velocity.z, 0.0f);
        }
        return copy_volume(mass, size, arr_mass) && copy_volume(flow, size, arr_flow);
    }
};

/* ============================================================================
 * 4a. Exact WGS84 Curvature
 * ============================================================================ */

struct EarthLimb {
    double slope;
    double distance_m;
};

/* inv_rn x^2 + inv_rm y^2 + 2 c_yz y z + c_zz z^2 + 2 z = 0 in the tangent ENU frame. */
struct Wgs84Curvature {
    double inv_rn, inv_rm, c_yz, c_zz;

    SV_FN static Wgs84Curvature at(double lat_deg) {
        constexpr double A = 6378137.0, B = 6356752.3142451794975, E2 = 0.0066943799901413169961;
        double lat = lat_deg * 0.017453292519943295769;
        double s = sin(lat), c = cos(lat);
        double ia = 1.0 / (A * A), ib = 1.0 / (B * B);
        double support = A * sqrt(1.0 - E2 * s * s);
        return {ia * support, (s * s * ia + c * c * ib) * support, s * c * (ib - ia) * support,
                (c * c * ia + s * s * ib) * support};
    }
    SV_FN double drop_m(double x, double y) const {
        double q = inv_rn * x * x + inv_rm * y * y;
        double h = 1.0 + c_yz * y;
        return q / (h + sqrt(fmax(0.0, h * h - c_zz * q)));
    }
    SV_FN double osculating_drop_m(double x, double y) const { return 0.5 * (inv_rn * x * x + inv_rm * y * y); }

    SV_FN double ray_hit(SVec3d o, SVec3d d) const {
        double a = inv_rn * d.x * d.x + inv_rm * d.y * d.y + 2.0 * c_yz * d.y * d.z + c_zz * d.z * d.z;
        double b = inv_rn * o.x * d.x + inv_rm * o.y * d.y + c_yz * (o.y * d.z + o.z * d.y) + c_zz * o.z * d.z + d.z;
        double c = inv_rn * o.x * o.x + inv_rm * o.y * o.y + 2.0 * c_yz * o.y * o.z + c_zz * o.z * o.z + 2.0 * o.z;
        double disc = b * b - a * c;
        if (disc < 0.0 || b >= 0.0) return -1.0;
        return c / (-b + sqrt(disc));
    }

    SV_FN EarthLimb limb(double height_m, double ux, double uy) const {
        double h = fmax(0.0, height_m);
        double q = inv_rn * ux * ux + inv_rm * uy * uy;
        double e = c_yz * uy;
        double s = e * h - sqrt(q * h * (2.0 + c_zz * h));
        double a = q + 2.0 * e * s + c_zz * s * s;
        double b = s + h * (e + c_zz * s);
        return {s, -b / a * sqrt(1.0 + s * s)};
    }
};

/* ============================================================================
 * 4b. Horizon Species, Specification, & Records
 * ============================================================================ */

static constexpr int kHorizonMaxRings = 5;
static constexpr int kHorizonSpecies  = 28;

enum HorizonBiome : uint32_t {
    kBiomePacificNorthwest = 1u,
    kBiomeRockyMountains   = 2u,
    kBiomeSierraNevada     = 4u,
    kBiomeEastern          = 8u,
    kBiomeSouthwest        = 16u,
    kBiomeCaliforniaCoast  = 32u,
};

struct HorizonSpecies {
    float    height_typical_m, height_max_m, crown_ratio;
    float    elevation_min_m, elevation_max_m, moisture;
    float    reflectance[3];
    float    nir;
    uint32_t regions;
    uint32_t conifer;
};

/* Rows of HORIZON_SPECIES in pkg/atmo/orbital_horizon.blood, in order. */
SV_HD const HorizonSpecies& horizon_species(uint32_t id) {
    static constexpr HorizonSpecies table[kHorizonSpecies] = {
        {26.518f, 100.0f, 0.17f, 0.0f, 3200.0f, 0.56f, {0.05627f, 0.12946f, 0.04668f}, 0.31271f, 23u, 1u},
        {15.545f, 65.0f, 0.19f, 600.0f, 3000.0f, 0.35f, {0.05668f, 0.13134f, 0.04539f}, 0.30256f, 23u, 1u},
        {14.021f, 55.0f, 0.13f, 600.0f, 3650.0f, 0.66f, {0.05979f, 0.13879f, 0.04728f}, 0.31393f, 3u, 1u},
        {12.192f, 45.0f, 0.13f, 700.0f, 3650.0f, 0.68f, {0.0581f, 0.13408f, 0.04698f}, 0.3092f, 3u, 1u},
        {14.63f, 32.0f, 0.19f, 0.0f, 3500.0f, 0.62f, {0.06184f, 0.14604f, 0.04788f}, 0.46047f, 7u, 0u},
        {12.192f, 45.0f, 0.13f, 0.0f, 3700.0f, 0.43f, {0.06522f, 0.14784f, 0.04696f}, 0.3185f, 7u, 1u},
        {18.898f, 70.0f, 0.18f, 0.0f, 2200.0f, 0.82f, {0.07172f, 0.14064f, 0.05443f}, 0.30836f, 3u, 1u},
        {20.422f, 75.0f, 0.14f, 0.0f, 2200.0f, 0.85f, {0.05668f, 0.1305f, 0.04675f}, 0.3095f, 3u, 1u},
        {22.25f, 39.0f, 0.23f, 0.0f, 1100.0f, 0.82f, {0.05615f, 0.1323f, 0.0468f}, 0.46311f, 33u, 0u},
        {17.069f, 65.0f, 0.17f, 800.0f, 3300.0f, 0.49f, {0.05921f, 0.13712f, 0.04718f}, 0.31332f, 22u, 1u},
        {26.213f, 82.0f, 0.18f, 300.0f, 3100.0f, 0.5f, {0.0563f, 0.13043f, 0.04531f}, 0.29944f, 5u, 1u},
        {14.63f, 60.0f, 0.15f, 50.0f, 2900.0f, 0.43f, {0.07359f, 0.14546f, 0.05476f}, 0.30906f, 5u, 1u},
        {25.298f, 116.0f, 0.12f, 0.0f, 1000.0f, 0.83f, {0.05396f, 0.12252f, 0.04636f}, 0.31326f, 33u, 1u},
        {8.839f, 26.0f, 0.38f, 300.0f, 3200.0f, 0.22f, {0.07822f, 0.15576f, 0.05572f}, 0.3271f, 7u, 1u},
        {13.259f, 45.0f, 0.18f, 1000.0f, 3400.0f, 0.58f, {0.05897f, 0.13152f, 0.05442f}, 0.26951f, 2u, 1u},
        {4.877f, 16.0f, 0.39f, 1250.0f, 2650.0f, 0.23f, {0.05603f, 0.12567f, 0.04412f}, 0.29617f, 18u, 1u},
        {10.058f, 28.0f, 0.16f, 0.0f, 2000.0f, 0.72f, {0.05531f, 0.12649f, 0.04654f}, 0.30907f, 8u, 1u},
        {12.802f, 30.0f, 0.12f, 0.0f, 1700.0f, 0.85f, {0.06195f, 0.14389f, 0.04771f}, 0.31337f, 8u, 1u},
        {14.935f, 58.0f, 0.21f, 0.0f, 1700.0f, 0.55f, {0.05392f, 0.12411f, 0.04491f}, 0.2974f, 8u, 1u},
        {14.63f, 52.0f, 0.21f, 0.0f, 1800.0f, 0.78f, {0.05775f, 0.13334f, 0.04692f}, 0.30894f, 8u, 1u},
        {17.069f, 36.0f, 0.32f, 0.0f, 1800.0f, 0.68f, {0.05319f, 0.1333f, 0.04101f}, 0.51087f, 8u, 0u},
        {19.812f, 40.0f, 0.31f, 0.0f, 1700.0f, 0.61f, {0.05097f, 0.1282f, 0.04059f}, 0.51811f, 8u, 0u},
        {16.459f, 32.0f, 0.24f, 0.0f, 2100.0f, 0.63f, {0.06059f, 0.14345f, 0.04761f}, 0.46397f, 11u, 0u},
        {13.106f, 38.0f, 0.34f, 0.0f, 1700.0f, 0.66f, {0.04858f, 0.12169f, 0.0402f}, 0.51593f, 8u, 0u},
        {21.488f, 43.0f, 0.34f, 0.0f, 1700.0f, 0.55f, {0.07049f, 0.1513f, 0.05882f}, 0.58859f, 8u, 0u},
        {19.202f, 45.0f, 0.42f, 0.0f, 1450.0f, 0.5f, {0.07169f, 0.15427f, 0.05904f}, 0.58873f, 8u, 0u},
        {20.117f, 58.0f, 0.22f, 0.0f, 1700.0f, 0.65f, {0.05195f, 0.13071f, 0.04077f}, 0.51916f, 8u, 0u},
        {17.069f, 48.0f, 0.16f, 0.0f, 700.0f, 0.55f, {0.05553f, 0.12853f, 0.04518f}, 0.3025f, 8u, 1u},
    };
    return table[id];
}

/* Mesh plugin build/assets/<name>.so of each row. */
__host__ inline const char* horizon_species_asset(uint32_t id) {
    static const char* const names[kHorizonSpecies] = {
        "douglas_fir",
        "ponderosa_pine",
        "blue_spruce",
        "balsam_fir",
        "quaking_aspen",
        "lodgepole_pine",
        "western_redcedar",
        "eastern_hemlock",
        "red_alder",
        "white_fir",
        "sugar_pine",
        "incense_cedar",
        "coast_redwood",
        "western_juniper",
        "blue_spruce",
        "pinyon_pine",
        "balsam_fir",
        "black_spruce",
        "eastern_white_pine",
        "eastern_hemlock",
        "red_maple",
        "sugar_maple",
        "paper_birch",
        "american_beech",
        "northern_red_oak",
        "white_oak",
        "tuliptree",
        "loblolly_pine",
    };
    return names[id];
}

struct HorizonRing {
    float    r0 = 0.0f, r1 = 0.0f;
    uint32_t radial = 0u, azimuth = 0u, inner_azimuth = 0u;
    uint32_t first_vertex = 0u, first_index = 0u;
    float    instance_cell_m = 0.0f;
    uint32_t trees_per_instance = 0u;

    SV_HD uint32_t instance_side() const {
        return instance_cell_m <= 0.0f ? 0u : (uint32_t)ceilf(2.0f * r1 / instance_cell_m);
    }
};

struct HorizonVertex {
    SVec3 pos, normal, albedo;
    float canopy, snow, elevation_asl_m;
};

struct HorizonInstance {
    float    xf[12];
    uint32_t species;
    uint32_t ring;
    float    height_m;
    uint32_t seed;
};

struct HorizonClusterTree {
    SVec2 offset;
    float yaw;
    float scale;
};

struct HorizonSurface {
    SVec3 albedo;
    float canopy, snow, rock, moisture;
};

SV_FN SVec3 horizon_noise_d(float x, float y, int layer, uint32_t seed) {
    float fx = floorf(x), fy = floorf(y);
    int ix = (int)fx, iy = (int)fy;
    float tx = x - fx, ty = y - fy;
    float u = vol_fade5(tx), v = vol_fade5(ty);
    float du = 30.0f * tx * tx * (tx * (tx - 2.0f) + 1.0f);
    float dv = 30.0f * ty * ty * (ty * (ty - 2.0f) + 1.0f);
    float a = vol_hash3(ix, iy, layer, seed), b = vol_hash3(ix + 1, iy, layer, seed);
    float c = vol_hash3(ix, iy + 1, layer, seed), d = vol_hash3(ix + 1, iy + 1, layer, seed);
    float k = a - b - c + d;
    return {a + (b - a) * u + (c - a) * v + k * u * v, du * ((b - a) + k * v), dv * ((c - a) + k * u)};
}

SV_HD float horizon_noise(float x, float y, int layer, uint32_t seed) { return horizon_noise_d(x, y, layer, seed).x; }
SV_HD float horizon_cell(float r) { return fmaxf(4.0f, 0.0016f * r); }
SV_HD float horizon_merge(float r) { return smoothstep(13000.0f, 20000.0f, r); }

SV_FN float horizon_ridges(float px, float py, float octaves, uint32_t seed) {
    float gx = 0.0f, gy = 0.0f, sum = 0.0f, amp = 0.5f;
    for (int i = 0; (float)i < octaves; ++i) {
        SVec3 n = horizon_noise_d(px, py, i, seed);
        float s = 2.0f * n.x - 1.0f;
        float ridge = 1.0f - fabsf(s);
        /* The slope of the smooth noise: the ridge's own slope jumps at every crest. */
        gx += amp * 2.0f * n.y;
        gy += amp * 2.0f * n.z;
        float part = fminf(1.0f, octaves - (float)i);
        sum += part * amp * ridge * ridge / (1.0f + 0.7f * (gx * gx + gy * gy));
        float nx = 2.03f * (0.8f * px - 0.6f * py) + 17.3f;
        py = 2.03f * (0.6f * px + 0.8f * py) - 9.1f;
        px = nx;
        amp *= 0.5f;
    }
    return sum;
}

struct HorizonSpec {
    float    inv_rn, inv_rm, c_yz, c_zz;
    SVec2    hero_half;
    float    hero_edge_z;
    float    base_asl_m;
    float    relief_near_m, relief_mid_m, relief_far_m;
    float    ridge_scale_m;
    float    treeline_m, snowline_m;
    float    canopy_cover;
    float    moisture;
    float    north_sign;
    uint32_t biome;
    uint32_t seed;
    uint32_t ring_count;
    HorizonRing rings[kHorizonMaxRings];

    __host__ static HorizonSpec plan(
        double lat_deg, float base_asl_m, SVec2 hero_half, uint32_t biome, uint32_t seed, float detail, float outer_m)
    {
        Wgs84Curvature w = Wgs84Curvature::at(lat_deg);
        float lat = (float)fabs(lat_deg);
        HorizonSpec s{};
        s.inv_rn = (float)w.inv_rn;
        s.inv_rm = (float)w.inv_rm;
        s.c_yz = (float)w.c_yz;
        s.c_zz = (float)w.c_zz;
        s.hero_half = hero_half;
        s.hero_edge_z = 0.0f;
        s.base_asl_m = base_asl_m;
        s.relief_near_m = 160.0f;
        s.relief_mid_m = 650.0f;
        s.relief_far_m = 1500.0f;
        s.ridge_scale_m = 11000.0f;
        s.treeline_m = clampf(3500.0f - 110.0f * (lat - 39.0f), 300.0f, 4000.0f);
        s.snowline_m = clampf(3750.0f - 125.0f * (lat - 39.0f), 0.0f, 5200.0f);
        s.canopy_cover = 0.86f;
        s.moisture = 0.55f;
        s.north_sign = lat_deg >= 0.0 ? 1.0f : -1.0f;
        s.biome = biome;
        s.seed = seed;
        const float edges[6] = {fminf(hero_half.x, hero_half.y), 1000.0f, 5000.0f, 20000.0f, 80000.0f, outer_m};
        const float azimuths[5] = {1024.0f, 2048.0f, 2048.0f, 4096.0f, 4096.0f};
        const float cells[5] = {6.5f, 6.5f, 40.0f, 0.0f, 0.0f};
        const uint32_t trees[5] = {1u, 1u, 24u, 0u, 0u};
        float start = edges[0];
        uint32_t inner = 0u, verts = 0u, indices = 0u;
        for (int k = 0; k < kHorizonMaxRings; ++k) {
            float end = fminf(edges[k + 1], outer_m);
            if (end <= start * 1.001f) continue;
            uint32_t az = (uint32_t)exp2f(roundf(log2f(fmaxf(16.0f, azimuths[k] * detail))));
            uint32_t radial = std::max(1u, (uint32_t)ceilf(logf(end / start) * (float)az / kTwoPi));
            HorizonRing& r = s.rings[s.ring_count++];
            r.r0 = start;
            r.r1 = end;
            r.radial = radial;
            r.azimuth = az;
            r.inner_azimuth = inner;
            r.first_vertex = verts;
            r.first_index = indices;
            r.instance_cell_m = cells[k];
            r.trees_per_instance = trees[k];
            verts += (radial + 1u) * az;
            indices += radial * az * 6u;
            inner = az;
            start = end;
        }
        return s;
    }

    SV_HD uint32_t vertex_count() const {
        if (!ring_count) return 0u;
        const HorizonRing& r = rings[ring_count - 1u];
        return r.first_vertex + (r.radial + 1u) * r.azimuth;
    }
    SV_HD uint32_t index_count() const {
        if (!ring_count) return 0u;
        const HorizonRing& r = rings[ring_count - 1u];
        return r.first_index + r.radial * r.azimuth * 6u;
    }
    SV_HD uint64_t vram_bytes(uint64_t instances) const {
        uint64_t tris = index_count() / 3u;
        return (uint64_t)vertex_count() * sizeof(HorizonVertex) + tris * (12u + 64u)
             + instances * (sizeof(HorizonInstance) + 128u);
    }

    SV_HD float drop(float x, float y) const {
        float q = inv_rn * x * x + inv_rm * y * y;
        float h = 1.0f + c_yz * y;
        return q / (h + sqrtf(fmaxf(0.0f, h * h - c_zz * q)));
    }
    SV_HD SVec3 up(float x, float y) const {
        float z = -drop(x, y);
        return normalize(SVec3{inv_rn * x, inv_rm * y + c_yz * z, 1.0f + c_yz * y + c_zz * z});
    }
    SV_HD SVec3 curved_point(float x, float y, float height_m) const {
        return SVec3{x, y, -drop(x, y)} + up(x, y) * height_m;
    }
    SV_HD float hero_gap(float x, float y) const { return fmaxf(fabsf(x) - hero_half.x, fabsf(y) - hero_half.y); }

    SV_FN float elevation(float x, float y) const {
        float gap = hero_gap(x, y);
        if (gap <= 0.0f) return hero_edge_z;
        float r = sqrtf(x * x + y * y);
        float inv = 1.0f / ridge_scale_m;
        float u = x * inv, v = y * inv;
        float wx = u + 0.55f * (horizon_noise(0.7f * u + 3.1f, 0.7f * v - 1.7f, 40, seed) - 0.5f);
        float wy = v + 0.55f * (horizon_noise(0.7f * u - 8.4f, 0.7f * v + 5.2f, 41, seed) - 0.5f);
        float octaves = clampf(1.0f + log2f(ridge_scale_m / (2.5f * horizon_cell(r))) / 1.0214797f, 1.0f, 10.0f);
        float e = horizon_ridges(wx, wy, octaves, seed);
        float relief = relief_near_m + (relief_mid_m - relief_near_m) * smoothstep(2000.0f, 11000.0f, r)
                     + (relief_far_m - relief_mid_m) * smoothstep(13000.0f, 36000.0f, r);
        float massif = 0.55f + 0.9f * horizon_noise(0.31f * u + 11.0f, 0.31f * v + 4.0f, 42, seed);
        return hero_edge_z + smoothstep(0.0f, 2200.0f, gap) * relief * massif * (1.9f * e - 0.16f);
    }

    SV_FN SVec3 level_normal(float x, float y) const {
        float h = horizon_cell(sqrtf(x * x + y * y));
        float dx = elevation(x + h, y) - elevation(x - h, y);
        float dy = elevation(x, y + h) - elevation(x, y - h);
        return normalize(SVec3{-dx, -dy, 2.0f * h});
    }

    SV_FN float species_weight(uint32_t id, float x, float y, float asl, float m_site) const {
        const HorizonSpecies& sp = horizon_species(id);
        if (!(sp.regions & biome)) return 0.0f;
        float span = sp.elevation_max_m - sp.elevation_min_m;
        float e = (asl - 0.5f * (sp.elevation_max_m + sp.elevation_min_m)) / (0.6f * span);
        float band = expf(-e * e) * smoothstep(sp.elevation_min_m - 200.0f, sp.elevation_min_m + 50.0f, asl)
                   * (1.0f - smoothstep(sp.elevation_max_m - 150.0f, sp.elevation_max_m + 100.0f, asl));
        float m = (m_site - sp.moisture) * 4.5f;
        float stand = horizon_noise(x * 0.00083f, y * 0.00083f, 60 + (int)id, seed);
        return band * expf(-m * m) * (0.04f + stand * stand * stand);
    }

    SV_FN bool pick_species(float x, float y, float asl, float m_site, float pick, uint32_t& out) const {
        float w[kHorizonSpecies];
        float total = 0.0f;
        for (uint32_t id = 0; id < (uint32_t)kHorizonSpecies; ++id) {
            w[id] = species_weight(id, x, y, asl, m_site);
            total += w[id];
        }
        if (total <= 1e-9f) return false;
        float left = pick * total;
        out = 0u;
        for (uint32_t id = 0; id < (uint32_t)kHorizonSpecies; ++id) {
            if (w[id] <= 0.0f) continue;
            out = id;
            left -= w[id];
            if (left < 0.0f) break;
        }
        return true;
    }

    SV_FN SVec3 canopy_albedo(float x, float y, float asl, float m_site) const {
        SVec3 sum(0.0f);
        float total = 0.0f;
        for (uint32_t id = 0; id < (uint32_t)kHorizonSpecies; ++id) {
            const HorizonSpecies& sp = horizon_species(id);
            float w = species_weight(id, x, y, asl, m_site);
            float crown = sp.conifer ? 0.5f : 0.72f;
            sum += SVec3{sp.reflectance[0], sp.reflectance[1], sp.reflectance[2]} * (w * crown);
            total += w;
        }
        return total <= 1e-9f ? SVec3{0.03f, 0.06f, 0.024f} : sum * (1.0f / total);
    }

    SV_FN HorizonSurface surface(float x, float y, float height_m, SVec3 n) const {
        float asl = base_asl_m + height_m;
        float r = sqrtf(x * x + y * y);
        float steep = sqrtf(n.x * n.x + n.y * n.y) / fmaxf(1e-3f, n.z);
        float poleward = n.y * north_sign;
        float patch_n = horizon_noise(x * 0.0021f, y * 0.0021f, 50, seed);
        float broad = horizon_noise(x * 0.00038f, y * 0.00038f, 51, seed);
        HorizonSurface s;
        s.moisture = saturate(moisture + 0.5f * (broad - 0.5f) + 0.3f * poleward);
        float line = treeline_m - 260.0f * poleward + 240.0f * (patch_n - 0.5f);
        s.canopy = canopy_cover * smoothstep(0.12f, 0.34f, patch_n)
                 * (1.0f - smoothstep(line - 220.0f, line + 40.0f, asl)) * (1.0f - smoothstep(0.85f, 1.35f, steep));
        s.snow = smoothstep(snowline_m - 220.0f, snowline_m + 260.0f, asl + 420.0f * poleward + 300.0f * (patch_n - 0.5f))
               * (1.0f - smoothstep(1.0f, 1.75f, steep));
        s.rock = fmaxf(smoothstep(0.7f, 1.15f, steep),
                       smoothstep(treeline_m - 60.0f, treeline_m + 420.0f, asl + 160.0f * (broad - 0.5f)));
        SVec3 meadow = vol_mix({0.17f, 0.145f, 0.075f}, {0.075f, 0.105f, 0.036f}, s.moisture);
        SVec3 scree = vol_mix({0.25f, 0.235f, 0.215f}, {0.14f, 0.135f, 0.13f}, smoothstep(0.9f, 1.5f, steep));
        SVec3 ground = vol_mix(meadow, scree, s.rock);
        SVec3 floor_c = vol_mix(ground, {0.062f, 0.05f, 0.033f}, 0.8f);
        float merge = horizon_merge(r);
        SVec3 crowns = merge > 0.0f ? vol_mix(floor_c, canopy_albedo(x, y, asl, s.moisture), merge) : floor_c;
        float cell = horizon_cell(r);
        float fine = (horizon_noise(x * 0.016f, y * 0.016f, 52, seed) - 0.5f) * (1.0f - smoothstep(16.0f, 40.0f, cell));
        float coarse = horizon_noise(x * 0.0043f, y * 0.0043f, 53, seed) - 0.5f;
        SVec3 land = vol_mix(ground, crowns, s.canopy) * (1.0f + 0.55f * fine + 0.45f * coarse);
        s.albedo = vol_mix(land, {0.84f, 0.87f, 0.91f}, s.snow * (1.0f - 0.75f * s.canopy));
        return s;
    }

    SV_FN HorizonVertex vertex_at(float x, float y) const {
        float height = elevation(x, y);
        SVec3 n = level_normal(x, y);
        HorizonSurface surf = surface(x, y, height, n);
        float r = sqrtf(x * x + y * y);
        float crown = surf.canopy * horizon_merge(r) * (9.0f + 14.0f * horizon_noise(x * 0.011f, y * 0.011f, 54, seed));
        float sink = hero_gap(x, y) < 0.0f ? 3.0f : 0.0f;
        SVec3 u = up(x, y);
        HorizonVertex v;
        v.pos = curved_point(x, y, height + crown - sink);
        v.normal = normalize(SVec3{n.x + n.z * u.x, n.y + n.z * u.y, n.z * u.z - n.x * u.x - n.y * u.y});
        v.albedo = surf.albedo;
        v.canopy = surf.canopy;
        v.snow = surf.snow;
        v.elevation_asl_m = base_asl_m + height;
        return v;
    }

    SV_FN HorizonVertex rim_vertex(float r, uint32_t j, uint32_t azimuth) const {
        float a = kTwoPi * (float)(j % azimuth) / (float)azimuth;
        return vertex_at(r * cosf(a), r * sinf(a));
    }

    SV_FN HorizonVertex vertex(uint32_t k, uint32_t i) const {
        const HorizonRing& ring = rings[k];
        uint32_t row = i / ring.azimuth, j = i % ring.azimuth;
        if (row == 0u && ring.inner_azimuth > 0u && ring.inner_azimuth < ring.azimuth) {
            uint32_t step = ring.azimuth / ring.inner_azimuth;
            HorizonVertex a = rim_vertex(ring.r0, j / step, ring.inner_azimuth);
            if (j % step == 0u) return a;
            HorizonVertex b = rim_vertex(ring.r0, j / step + 1u, ring.inner_azimuth);
            float t = (float)(j % step) / (float)step;
            HorizonVertex v;
            v.pos = vol_mix(a.pos, b.pos, t);
            v.normal = normalize(vol_mix(a.normal, b.normal, t));
            v.albedo = vol_mix(a.albedo, b.albedo, t);
            v.canopy = lerpf(a.canopy, b.canopy, t);
            v.snow = lerpf(a.snow, b.snow, t);
            v.elevation_asl_m = lerpf(a.elevation_asl_m, b.elevation_asl_m, t);
            return v;
        }
        float r = row == ring.radial ? ring.r1
                                     : ring.r0 * powf(ring.r1 / ring.r0, (float)row / (float)ring.radial);
        return rim_vertex(r, j, ring.azimuth);
    }

    SV_HD uint32_t index(uint32_t k, uint32_t i) const {
        const HorizonRing& ring = rings[k];
        uint32_t quad = i / 6u, corner = i % 6u;
        uint32_t row = quad / ring.azimuth, j = quad % ring.azimuth;
        uint32_t out = (corner == 1u || corner == 2u || corner == 4u) ? 1u : 0u;
        uint32_t turn = (corner == 2u || corner == 4u || corner == 5u) ? 1u : 0u;
        return ring.first_vertex + (row + out) * ring.azimuth + (j + turn) % ring.azimuth;
    }

    SV_FN bool instance(uint32_t k, uint32_t ix, uint32_t iy, HorizonInstance& o) const {
        const HorizonRing& ring = rings[k];
        int cx = (int)ix, cy = (int)iy, salt = 1000 + 8 * (int)k;
        float x = ((float)ix + 0.08f + 0.84f * vol_hash3(cx, cy, salt, seed)) * ring.instance_cell_m - ring.r1;
        float y = ((float)iy + 0.08f + 0.84f * vol_hash3(cx, cy, salt + 1, seed)) * ring.instance_cell_m - ring.r1;
        float r = sqrtf(x * x + y * y);
        if (r < ring.r0 || r >= ring.r1 || hero_gap(x, y) <= 0.5f * ring.instance_cell_m) return false;
        float keep = vol_hash3(cx, cy, salt + 2, seed) / fmaxf(1e-6f, 1.0f - horizon_merge(r));
        if (keep >= canopy_cover) return false;
        float height = elevation(x, y);
        SVec3 n = level_normal(x, y);
        HorizonSurface surf = surface(x, y, height, n);
        if (keep >= surf.canopy) return false;
        float asl = base_asl_m + height;
        uint32_t id = 0u;
        if (!pick_species(x, y, asl, surf.moisture, vol_hash3(cx, cy, salt + 3, seed), id)) return false;
        const HorizonSpecies& sp = horizon_species(id);
        float vigor = 1.0f - 0.7f * smoothstep(treeline_m - 500.0f, treeline_m + 50.0f, asl);
        float draw = vol_hash3(cx, cy, salt + 4, seed);
        float tall = fminf(sp.height_max_m, sp.height_typical_m * (0.6f + 0.85f * draw) * vigor);
        float scale = tall / sp.height_typical_m;
        float yaw = kTwoPi * vol_hash3(cx, cy, salt + 5, seed);
        SVec3 u = up(x, y);
        SVec3 p = curved_point(x, y, height);
        float c = cosf(yaw), sn = sinf(yaw);
        float gx = ring.trees_per_instance > 1u ? -n.x / n.z : 0.0f;
        float gy = ring.trees_per_instance > 1u ? -n.y / n.z : 0.0f;
        const float xf[12] = {
            scale * c, -scale * sn, scale * u.x, p.x,
            scale * sn, scale * c, scale * u.y, p.y,
            scale * (c * (gx - u.x) + sn * (gy - u.y)), scale * (c * (gy - u.y) - sn * (gx - u.x)), scale * u.z, p.z};
        for (int q = 0; q < 12; ++q) o.xf[q] = xf[q];
        o.species = id;
        o.ring = k;
        o.height_m = tall;
        o.seed = vol_mix32(ix ^ (iy << 16) ^ seed);
        return true;
    }
};

SV_FN HorizonClusterTree horizon_cluster_tree(uint32_t i, uint32_t trees, float cell_m, uint32_t seed) {
    float u = ((float)i + 0.2f + 0.6f * vol_hash3((int)i, 0, 2000, seed)) / (float)trees;
    float r = 0.62f * cell_m * sqrtf(u);
    float a = kGoldenAngle * (float)i + 0.7f * vol_hash3((int)i, 1, 2000, seed);
    return {{r * cosf(a), r * sinf(a)}, kTwoPi * vol_hash3((int)i, 2, 2000, seed),
            0.7f + 0.5f * vol_hash3((int)i, 3, 2000, seed)};
}

SV_FN SVec3 horizon_shade(
    const HorizonVertex& v, const VolumetricLight& light, const AerialMedium& air,
    const CloudShadowSample& shadow, SVec3 eye)
{
    float facing = fmaxf(0.0f, dot(v.normal, light.sun)) * shadow.sun_tr * kInvPi;
    float dome = shadow.ambient * (0.5f + 0.5f * v.normal.z);
    SVec3 lit = v.albedo * (light.sun_rgb * facing + light.sky_rgb * dome);
    SVec3 ray = v.pos - eye;
    float dist = length(ray);
    return air.segment(light, eye, ray * (1.0f / fmaxf(1e-3f, dist)), dist, shadow.sun_tr, shadow.ambient).apply(lit);
}

static __global__ void horizon_vertex_kernel(HorizonSpec s, uint32_t k, HorizonVertex* out) {
    const HorizonRing& r = s.rings[k];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (r.radial + 1u) * r.azimuth) out[r.first_vertex + i] = s.vertex(k, i);
}

static __global__ void horizon_index_kernel(HorizonSpec s, uint32_t k, uint32_t* out) {
    const HorizonRing& r = s.rings[k];
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < r.radial * r.azimuth * 6u) out[r.first_index + i] = s.index(k, i);
}

/* Runs of 32 row-major cells. The first pass counts, the second writes from scanned offsets,
 * which keeps the order of the serial loop. */
static constexpr uint32_t kHorizonRun = 32u;

static __global__ void horizon_count_kernel(HorizonSpec s, uint32_t k, uint32_t runs, uint32_t* mask, uint32_t* count) {
    uint32_t run = blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) return;
    uint32_t side = s.rings[k].instance_side();
    uint32_t bits = 0u;
    HorizonInstance t;
    for (uint32_t c = 0; c < kHorizonRun; ++c) {
        uint32_t cell = run * kHorizonRun + c;
        if (cell < side * side && s.instance(k, cell % side, cell / side, t)) bits |= 1u << c;
    }
    mask[run] = bits;
    count[run] = (uint32_t)__popc(bits);
}

static __global__ void horizon_emit_kernel(
    HorizonSpec s, uint32_t k, uint32_t runs, const uint32_t* mask, const uint32_t* offset, HorizonInstance* out)
{
    uint32_t run = blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) return;
    uint32_t side = s.rings[k].instance_side();
    uint32_t at = offset[run];
    for (uint32_t bits = mask[run]; bits; bits &= bits - 1u) {
        uint32_t cell = run * kHorizonRun + (uint32_t)(__ffs((int)bits) - 1);
        HorizonInstance t;
        if (s.instance(k, cell % side, cell / side, t)) out[at++] = t;
    }
}

/* Owns the backdrop's device buffers: vertices, triangle indices, and instances. */
struct HorizonScene {
    HorizonSpec      spec{};
    HorizonVertex*   d_vertices  = nullptr;
    uint32_t*        d_indices   = nullptr;
    HorizonInstance* d_instances = nullptr;
    uint32_t         instance_count = 0u;
    uint32_t         ring_instances[kHorizonMaxRings] = {};

    HorizonScene() = default;
    HorizonScene(const HorizonScene&) = delete;
    HorizonScene& operator=(const HorizonScene&) = delete;
    ~HorizonScene() { destroy(); }

    void destroy() {
        cudaFree(d_vertices);
        cudaFree(d_indices);
        cudaFree(d_instances);
        d_vertices = nullptr;
        d_indices = nullptr;
        d_instances = nullptr;
        instance_count = 0u;
        for (uint32_t& n : ring_instances) n = 0u;
    }

    bool build(const HorizonSpec& s) {
        destroy();
        spec = s;
        if (!s.ring_count) return true;
        if (cudaMalloc(&d_vertices, (size_t)s.vertex_count() * sizeof(HorizonVertex)) != cudaSuccess ||
            cudaMalloc(&d_indices, (size_t)s.index_count() * sizeof(uint32_t)) != cudaSuccess) {
            destroy();
            return false;
        }
        struct Pass {
            uint32_t  runs    = 0u;
            uint32_t* mask    = nullptr;
            uint32_t* offsets = nullptr;
            ~Pass() {
                cudaFree(mask);
                cudaFree(offsets);
            }
        } pass[kHorizonMaxRings];
        for (uint32_t k = 0; k < s.ring_count; ++k) {
            const HorizonRing& r = s.rings[k];
            horizon_vertex_kernel<<<((r.radial + 1u) * r.azimuth + 255u) / 256u, 256>>>(s, k, d_vertices);
            horizon_index_kernel<<<(r.radial * r.azimuth * 6u + 255u) / 256u, 256>>>(s, k, d_indices);
            uint32_t side = r.instance_side();
            if (!side) continue;
            Pass& p = pass[k];
            p.runs = (side * side + kHorizonRun - 1u) / kHorizonRun;
            if (cudaMalloc(&p.mask, p.runs * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&p.offsets, p.runs * sizeof(uint32_t)) != cudaSuccess) {
                destroy();
                return false;
            }
            horizon_count_kernel<<<(p.runs + 255u) / 256u, 256>>>(s, k, p.runs, p.mask, p.offsets);
            std::vector<uint32_t> n(p.runs);
            if (cudaMemcpy(n.data(), p.offsets, p.runs * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                destroy();
                return false;
            }
            uint32_t first = instance_count;
            for (uint32_t& c : n) {
                uint32_t here = instance_count;
                instance_count += c;
                c = here;
            }
            ring_instances[k] = instance_count - first;
            if (cudaMemcpy(p.offsets, n.data(), p.runs * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                destroy();
                return false;
            }
        }
        if (instance_count > 0u) {
            if (cudaMalloc(&d_instances, (size_t)instance_count * sizeof(HorizonInstance)) != cudaSuccess) {
                destroy();
                return false;
            }
            for (uint32_t k = 0; k < s.ring_count; ++k) {
                const Pass& p = pass[k];
                if (p.runs)
                    horizon_emit_kernel<<<(p.runs + 255u) / 256u, 256>>>(s, k, p.runs, p.mask, p.offsets, d_instances);
            }
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }
};

/* Sizes asserted again by pkg/atmo/volumetric_weather_tests.blood. */
static_assert(sizeof(VolumetricLight) == 36, "VolumetricLight layout");
static_assert(sizeof(VolumetricSegment) == 24, "VolumetricSegment layout");
static_assert(sizeof(AerialMedium) == 52, "AerialMedium layout");
static_assert(sizeof(CloudShadowTexel) == 8, "CloudShadowTexel layout");
static_assert(sizeof(CloudShadowSpec) == 48, "CloudShadowSpec layout");
static_assert(sizeof(CloudShadowCascade) == 32, "CloudShadowCascade layout");
static_assert(sizeof(CloudShadowHeader) == 160, "CloudShadowHeader layout");
static_assert(sizeof(WeatherGrid2) == 24, "WeatherGrid2 layout");
static_assert(sizeof(WeatherGrid3) == 36, "WeatherGrid3 layout");
static_assert(sizeof(WeatherAirCell) == 16, "WeatherAirCell layout");
static_assert(sizeof(SunShadowTexel) == 16, "SunShadowTexel layout");
static_assert(sizeof(MistColumn) == 8, "MistColumn layout");
static_assert(sizeof(MistSample) == 8, "MistSample layout");
static_assert(sizeof(ValleyMistVolume) == 132, "ValleyMistVolume layout");
static_assert(sizeof(PlumeVoxel) == 32, "PlumeVoxel layout");
static_assert(sizeof(VolumetricPlumeGrid) == 64, "VolumetricPlumeGrid layout");
static_assert(sizeof(PlumeOptics) == 864, "PlumeOptics layout");
static_assert(sizeof(Wgs84Curvature) == 32, "Wgs84Curvature layout");
static_assert(sizeof(EarthLimb) == 16, "EarthLimb layout");
static_assert(sizeof(HorizonSpecies) == 48, "HorizonSpecies layout");
static_assert(sizeof(HorizonRing) == 36, "HorizonRing layout");
static_assert(sizeof(HorizonSpec) == 260, "HorizonSpec layout");
static_assert(sizeof(HorizonSurface) == 28, "HorizonSurface layout");
static_assert(sizeof(HorizonVertex) == 48, "HorizonVertex layout");
static_assert(sizeof(HorizonInstance) == 64, "HorizonInstance layout");
static_assert(sizeof(HorizonClusterTree) == 16, "HorizonClusterTree layout");
static_assert(offsetof(CloudShadowHeader, cascades) == 64, "CloudShadowHeader cascades");
static_assert(offsetof(PlumeOptics, flame_lut) == 96, "PlumeOptics flame_lut");
static_assert(offsetof(HorizonSpec, rings) == 80, "HorizonSpec rings");

#undef SV_HD
#undef SV_FN

}  // namespace sierra_cuda
