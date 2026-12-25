#pragma once

/* ============================================================================
 * Material micro-realism, refractive streambed optics & living micro-motion
 *
 * Device + host twin of three Blood modules:
 *   pkg/core/micro_materials_v2.blood   paint, road dust, emissives, foliage
 *   pkg/world/water_caustics.blood      absorption, cobbles, caustics, foam, puddles
 *   pkg/physics/living_motion.blood     wind sway, moving instances, ray time
 *
 * Both sides follow the same rules so results agree to float rounding:
 *   - periodic phases are u32 turns (2^32 = one cycle) advanced by integer
 *     frequency words per 1/65536 s tick: exact for hours of simulated time,
 *     where float seconds would lose the sub-frame phase within minutes;
 *   - transcendental functions are the shared polynomials below, never libm or
 *     the -use_fast_math intrinsics;
 *   - noise coordinates are one product, or go through mul_rn / add_rn, so FMA
 *     contraction cannot move a lookup.
 *
 * SVec4 colours are linear sRGB in xyz and 850 nm NIR in w.
 * Wave, gust and sway builders belong on the host; evaluators run anywhere.
 * ============================================================================ */

#include "sierra_material_1to1.cuh"

#include <string.h>

namespace sierra_cuda {
namespace micro_v2 {

#define MM_FN __host__ __device__ __forceinline__
#define MM_BIG __host__ __device__ inline

/* ============================================================================
 * Shared deterministic kernels
 * ============================================================================ */

static constexpr float kRadToTurns = 683565275.6f;           /* 2^32 / (2*pi) */
static constexpr float kTurnToRad = 1.4629180792671596e-9f; /* 2*pi / 2^32 */

MM_FN uint32_t tick_from_seconds(double t) {
    return (uint32_t)(int64_t)floor(t * 65536.0);
}

MM_FN float bits_to_float(uint32_t b) {
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

/* Correctly rounded steps for noise coordinates: contracting them into an FMA would
 * shift a lookup at 60 cells per metre by more than the parity budget. */
MM_FN float mul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
MM_FN float add_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

/* A float whose every operation is correctly rounded on the device too. It carries the
 * few chains whose result magnifies one unit in the last place past the parity budget:
 * cell sizes, flow axes, the caustic solve and times that are truncated to a tick. */
struct Rn {
    float v;
    MM_FN Rn(float x) : v(x) {}
    MM_FN friend Rn operator+(Rn a, Rn b) { return add_rn(a.v, b.v); }
    MM_FN friend Rn operator-(Rn a, Rn b) { return add_rn(a.v, -b.v); }
    MM_FN friend Rn operator*(Rn a, Rn b) { return mul_rn(a.v, b.v); }
    MM_FN friend Rn operator/(Rn a, Rn b) {
#ifdef __CUDA_ARCH__
        return __fdiv_rn(a.v, b.v);
#else
        return a.v / b.v;
#endif
    }
    MM_FN Rn& operator+=(Rn b) { return *this = *this + b; }
    MM_FN Rn& operator-=(Rn b) { return *this = *this - b; }
};
MM_FN Rn sqrt_rn(Rn a) {
#ifdef __CUDA_ARCH__
    return __fsqrt_rn(a.v);
#else
    return sqrtf(a.v);
#endif
}

MM_FN float sin_poly(float a) {
    Rn x = a, z = x * x;
    return (x + x * z * (-1.6666654611e-1f + z * (8.3321608736e-3f + z * -1.9515295891e-4f))).v;
}
MM_FN float cos_poly(float a) {
    Rn x = a, z = x * x;
    return (1.0f - 0.5f * z +
            z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f))).v;
}

/* Quadrant folding is integer arithmetic, so it never drifts with elapsed time. */
MM_FN float sin_turns(uint32_t phase) {
    uint32_t q = (phase + 0x20000000u) >> 30;
    float x = (float)(int32_t)(phase - (q << 30)) * kTurnToRad;
    float s = (q & 1u) ? cos_poly(x) : sin_poly(x);
    return (q & 2u) ? -s : s;
}
MM_FN float cos_turns(uint32_t phase) { return sin_turns(phase + 0x40000000u); }

/* sin for x in [0, pi/2]. */
MM_FN float sin_quarter(float x) {
    return x <= 0.78539816f ? sin_poly(x) : cos_poly(1.57079633f - x);
}

/* asin for x in [0, 1]. */
MM_FN float asin_unit(float x) {
    bool hi = x > 0.5f;
    float z = hi ? 0.5f * (1.0f - x) : x * x;
    float s = hi ? sqrtf(fmaxf(0.0f, z)) : x;
    float p = s + s * z * (1.6666752422e-1f + z * (7.4953002686e-2f + z * (4.5470025998e-2f +
              z * (2.4181311049e-2f + z * 4.2163199048e-2f))));
    return hi ? 1.57079633f - 2.0f * p : p;
}

/* exp(-x) for x >= 0. */
MM_FN float exp_neg(float x) {
    float a = clampf(x, 0.0f, 80.0f);
    float n = floorf(add_rn(mul_rn(a, 1.44269504f), 0.5f));
    Rn r = (Rn(n) * 0.693359375f - a) + Rn(n) * -2.12194440e-4f;
    Rn p = 1.0f + r + r * r * (0.5f + r * (1.6666665459e-1f + r * (4.1665795894e-2f +
              r * (8.3334519073e-3f + r * 1.3981999507e-3f))));
    return p.v * bits_to_float((127u - (uint32_t)n) << 23);
}
MM_FN SVec4 exp_neg4(SVec4 v) {
    return {exp_neg(v.x), exp_neg(v.y), exp_neg(v.z), exp_neg(v.w)};
}

/* Natural log for x > 0. */
MM_FN float ln_pos(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    float e = (float)((int32_t)(b >> 23) - 126);
    float m = bits_to_float((b & 0x007fffffu) | 0x3f000000u);
    if (m < 0.70710678f) {
        e -= 1.0f;
        m += m;
    }
    Rn r = m - 1.0f, z = r * r;
    Rn p = r * (3.3333331174e-1f + r * (-2.4999993993e-1f + r * (2.0000714765e-1f +
              r * (-1.6668057665e-1f + r * (1.4249322787e-1f + r * (-1.2420140846e-1f +
              r * (1.1676998740e-1f + r * (-1.1514610310e-1f + r * 7.0376836292e-2f))))))));
    return ((r + z * (p - 0.5f) + Rn(e) * -2.12194440e-4f) + Rn(e) * 0.693359375f).v;
}

MM_FN SVec4 add4(SVec4 a, SVec4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
MM_FN SVec4 mul4(SVec4 a, SVec4 b) { return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
MM_FN SVec4 scale4(SVec4 a, float s) { return {a.x * s, a.y * s, a.z * s, a.w * s}; }
MM_FN SVec4 lerp4(SVec4 a, SVec4 b, float t) {
    return {lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t), lerpf(a.w, b.w, t)};
}

MM_FN uint32_t hash_combine(uint32_t a, uint32_t b) {
    return mix_u32(a ^ (b * 0x9e3779b9u + 0x7f4a7c15u + (a << 6) + (a >> 2)));
}
MM_FN float hash_unit(uint32_t h) { return (float)(h >> 8) * (1.0f / 16777216.0f); }

MM_FN uint32_t cell_hash(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    return mix_u32(((uint32_t)x * 0x8da6b343u + (uint32_t)y * 0xd8163841u +
                    (uint32_t)z * 0xcb1ab31fu + 0x976ab375u) ^ seed);
}

struct VoronoiCell {
    uint32_t id;
    float    d1; /* distance to the nearest site, in cells */
    float    d2;
};

MM_BIG VoronoiCell voronoi3(SVec3 p, uint32_t seed) {
    float bx = floorf(p.x), by = floorf(p.y), bz = floorf(p.z);
    int32_t cx = (int32_t)bx, cy = (int32_t)by, cz = (int32_t)bz;
    float fx = p.x - bx, fy = p.y - by, fz = p.z - bz;
    float first = 16.0f, second = 16.0f;
    uint32_t id = 0u;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                uint32_t h = cell_hash(cx + x, cy + y, cz + z, seed);
                float dx = (float)x + ((float)(h & 1023u) + 0.5f) * 0.0009765625f - fx;
                float dy = (float)y + ((float)((h >> 10) & 1023u) + 0.5f) * 0.0009765625f - fy;
                float dz = (float)z + ((float)(h >> 22) + 0.5f) * 0.0009765625f - fz;
                float d = dx * dx + dy * dy + dz * dz;
                if (d < first) {
                    second = first;
                    first = d;
                    id = h;
                } else {
                    second = fminf(second, d);
                }
            }
    return {id, sqrtf(first), sqrtf(second)};
}

/* ============================================================================
 * Metallic-flake clearcoat paint with road dust
 * ============================================================================ */

struct ClearcoatPaint {
    SVec4    base_color;
    SVec4    flop_color;        /* colour the flakes turn to at grazing angles */
    float    metallic;          /* flake lobe share; the rest is pigment diffuse */
    float    flake_roughness;
    float    flake_scale;       /* flakes per metre */
    float    flake_density;
    float    flake_tilt;        /* tangent of the largest flake tilt */
    float    coat_ior;
    float    coat_roughness;    /* 0.03-0.08 for sound clearcoat */
    float    coat_weight;
    float    orange_peel_slope;
    float    orange_peel_scale; /* ripples per metre */
    uint32_t seed;
    uint32_t pad;
};

/* Vehicle frame: +x forward, +z up, origin on the ground under the body centre. */
struct VehicleGrime {
    float    amount;
    float    mud; /* 0 dry dust, 1 fresh wheel spray */
    float    wheelbase_m;
    float    wheel_radius_m;
    float    rear_x_m;
    uint32_t seed;
};

struct GrimeSample {
    float weight;
    float roughness;
    SVec4 albedo;
};

struct PaintPoint {
    SVec3 n_coat;
    SVec3 n_flake;
    SVec4 base;
    SVec4 flop;
    SVec4 dust_albedo;
    float metallic;
    float flake_alpha;
    float coat_alpha;
    float coat_f0;
    float coat_weight;
    float dust_weight;
    float dust_alpha;
};

struct PaintEval {
    SVec4 value; /* f * cos(theta_l) */
    float pdf;
};

struct PaintScatter {
    SVec3 dir;
    SVec4 weight; /* f * cos / pdf */
    float pdf;
};

MM_FN ClearcoatPaint paint_metallic(SVec4 base, uint32_t seed) {
    ClearcoatPaint p;
    p.base_color = base;
    p.flop_color = {base.x * 0.42f, base.y * 0.44f, base.z * 0.52f, base.w * 0.6f};
    p.metallic = 0.72f;
    p.flake_roughness = 0.42f;
    p.flake_scale = 1400.0f;
    p.flake_density = 0.62f;
    p.flake_tilt = 0.22f;
    p.coat_ior = 1.5f;
    p.coat_roughness = 0.045f;
    p.coat_weight = 1.0f;
    p.orange_peel_slope = 0.006f;
    p.orange_peel_scale = 180.0f;
    p.seed = seed;
    p.pad = 0u;
    return p;
}

MM_FN ClearcoatPaint paint_pearlescent(SVec4 base, SVec4 flop, uint32_t seed) {
    ClearcoatPaint p = paint_metallic(base, seed);
    p.flop_color = flop;
    p.metallic = 0.38f;
    p.flake_roughness = 0.36f;
    p.flake_density = 0.45f;
    p.flake_tilt = 0.14f;
    p.coat_roughness = 0.035f;
    return p;
}

MM_FN VehicleGrime grime_road_car(float amount, float mud, uint32_t seed) {
    return {amount, mud, 2.75f, 0.33f, -2.25f, seed};
}

MM_BIG GrimeSample grime_sample(const VehicleGrime& g, SVec3 p) {
    float n1 = gradient_noise(p * 5.0f);
    float n2 = gradient_noise(p * 31.0f);
    uint32_t h = hash_combine(g.seed, 0x67u);

    /* The dust line wanders a few centimetres and is gone by 0.55 m. `packed` is the
     * same ramp filled out for where spray and wake keep depositing. */
    float low = 1.0f - smoothstep(0.08f, 0.50f + 0.05f * n1, p.z);
    float packed = low * (2.0f - low);

    float half = 0.5f * g.wheelbase_m;
    float dxf = p.x - half, dxr = p.x + half;
    float dz = p.z - g.wheel_radius_m;
    float rf = sqrtf(dxf * dxf + dz * dz);
    float rr = sqrtf(dxr * dxr + dz * dz);
    float reach = 1.0f + 0.25f * n1;
    float arch_f = 1.0f - smoothstep(g.wheel_radius_m, g.wheel_radius_m + 0.22f * reach, rf);
    float arch_r = 1.0f - smoothstep(g.wheel_radius_m, g.wheel_radius_m + 0.30f * reach, rr);
    float arch = fmaxf(arch_f, arch_r);

    float tail = 1.0f - smoothstep(g.rear_x_m + 0.05f, g.rear_x_m + 0.45f, p.x);
    float heavy = fmaxf(arch, 0.8f * tail);
    float body = 0.62f * low + 0.38f * packed * heavy;

    VoronoiCell c = voronoi3(p * 42.0f, h);
    float drop_r = 0.12f + 0.30f * hash_unit(mix_u32(c.id));
    float splat = g.mud * packed * (0.35f + 0.65f * heavy) *
                  (1.0f - smoothstep(drop_r * 0.7f, drop_r, c.d1));

    float film = g.amount * body * (0.82f + 0.36f * n1 + 0.22f * n2);
    GrimeSample out;
    out.weight = clampf(fmaxf(film, splat * fminf(1.0f, g.amount * 1.4f)), 0.0f, 0.96f);
    out.roughness = clampf(0.90f - 0.13f * splat + 0.05f * n2, 0.75f, 0.92f);
    out.albedo = lerp4({0.262f, 0.216f, 0.162f, 0.345f}, {0.118f, 0.089f, 0.061f, 0.190f},
                       fmaxf(splat, 0.35f * g.mud));
    return out;
}

/* `footprint_m` is the pixel's width on the panel. Flakes and orange peel that
 * no longer resolve become roughness, so distant paint neither aliases nor
 * turns into a perfect mirror. */
MM_BIG PaintPoint paint_point(const ClearcoatPaint& paint, const VehicleGrime& grime,
                              SVec3 p, SVec3 n, float footprint_m) {
    SBasis b = SBasis::from_normal(n);
    float flake_vis = 1.0f - smoothstep(0.35f, 2.0f, footprint_m * paint.flake_scale);
    float peel_vis = 1.0f - smoothstep(0.25f, 1.0f, footprint_m * paint.orange_peel_scale);

    VoronoiCell c = voronoi3(p * paint.flake_scale, paint.seed);
    uint32_t h1 = mix_u32(c.id + 0x9e3779b9u);
    uint32_t h2 = mix_u32(h1 + 0x9e3779b9u);
    uint32_t h3 = mix_u32(h2 + 0x9e3779b9u);
    uint32_t h4 = mix_u32(h3 + 0x9e3779b9u);
    float present = hash_unit(h1) < paint.flake_density ? 1.0f : 0.0f;
    float cover = present * (1.0f - smoothstep(0.42f, 0.56f, c.d1)) * flake_vis;
    float tx = (hash_unit(h2) + hash_unit(h3) - 1.0f) * paint.flake_tilt * cover;
    float ty = (hash_unit(h3 ^ 0x5bd1e995u) + hash_unit(h4) - 1.0f) * paint.flake_tilt * cover;
    float gain = 1.0f + (0.55f * hash_unit(h4 ^ 0x5bd1e995u) - 0.20f) * cover;

    SVec3 q = p * paint.orange_peel_scale;
    float ox = gradient_noise(q) * paint.orange_peel_slope * peel_vis;
    float oy = gradient_noise(SVec3{q.y, q.z, q.x}) * paint.orange_peel_slope * peel_vis;

    /* Unresolved slopes widen the lobe: alpha^2 = alpha0^2 + 2 * variance, where
     * a flake tilt has variance tilt^2 / 6 per axis. */
    float fa = paint.flake_roughness * paint.flake_roughness;
    float ft = paint.flake_tilt * paint.flake_tilt * paint.flake_density * (1.0f - flake_vis) * 0.33333333f;
    float ca = paint.coat_roughness * paint.coat_roughness;
    float ct = paint.orange_peel_slope * paint.orange_peel_slope * (1.0f - peel_vis) * 0.16f;
    float f = (paint.coat_ior - 1.0f) / (paint.coat_ior + 1.0f);
    GrimeSample g = grime_sample(grime, p);

    PaintPoint out;
    out.n_coat = normalize(n + b.tangent * ox + b.bitangent * oy);
    out.n_flake = normalize(n + b.tangent * tx + b.bitangent * ty);
    SVec4 base = scale4(paint.base_color, gain);
    SVec4 flop = scale4(paint.flop_color, gain);
    out.base = {saturate(base.x), saturate(base.y), saturate(base.z), saturate(base.w)};
    out.flop = {saturate(flop.x), saturate(flop.y), saturate(flop.z), saturate(flop.w)};
    out.dust_albedo = g.albedo;
    out.metallic = saturate(paint.metallic);
    out.flake_alpha = clampf(sqrtf(fa * fa + ft), 0.02f, 1.0f);
    out.coat_alpha = clampf(sqrtf(ca * ca + ct), 0.001f, 1.0f);
    out.coat_f0 = f * f;
    out.coat_weight = saturate(paint.coat_weight);
    out.dust_weight = g.weight;
    out.dust_alpha = g.roughness * g.roughness;
    return out;
}

MM_FN float schlick_weight(float c) {
    float m = 1.0f - saturate(c);
    float m2 = m * m;
    return m2 * m2 * m;
}

struct GgxTerm {
    float value; /* D * G2 / (4 cos_v): the lobe times cos_l, without Fresnel */
    float pdf;   /* visible-normal sampling density */
};

/* |n x h|^2 replaces 1 - (n.h)^2: at alpha = 0.001 the subtraction would leave no
 * significant bits exactly where the highlight peaks. */
MM_FN GgxTerm ggx_term(SVec3 n, SVec3 v, SVec3 l, SVec3 h, float alpha) {
    float nv = dot(n, v), nl = dot(n, l);
    if (nv <= 0.0f || nl <= 0.0f) return {0.0f, 0.0f};
    float a2 = alpha * alpha;
    float c = dot(n, h);
    float s2 = length_sq(cross(n, h));
    float e = c * c * a2 + s2;
    float d = kInvPi * a2 / (e * e);
    float gv = 2.0f * nv / (nv + sqrtf(a2 + (1.0f - a2) * nv * nv));
    float gl = 2.0f * nl / (nl + sqrtf(a2 + (1.0f - a2) * nl * nl));
    float pdf = d * gv / (4.0f * nv);
    return {pdf * gl, pdf};
}

struct PaintLobes {
    float coat;
    float flake;
    float dust;
    float diffuse;
};

MM_FN PaintLobes paint_lobes(const PaintPoint& pt) {
    float clean = 1.0f - pt.dust_weight;
    PaintLobes p;
    p.coat = clean * 0.25f * pt.coat_weight;
    p.flake = (clean - p.coat) * pt.metallic * 0.85f;
    p.dust = pt.dust_weight * 0.10f;
    p.diffuse = 1.0f - p.coat - p.flake - p.dust;
    return p;
}

/* The layer transmits (1 - F(v)) (1 - F(l)), which keeps the stack reciprocal and
 * at most unit albedo. Dust replaces the whole stack by area. */
MM_BIG PaintEval paint_eval(const PaintPoint& pt, SVec3 v, SVec3 l) {
    float nv = dot(pt.n_coat, v), nl = dot(pt.n_coat, l);
    if (nv <= 0.0f || nl <= 0.0f) return {{0.0f, 0.0f, 0.0f, 0.0f}, 0.0f};
    SVec3 h = normalize(v + l);
    float vh = dot(v, h);
    float fh = schlick_weight(vh);
    PaintLobes p = paint_lobes(pt);
    float clean = 1.0f - pt.dust_weight;
    float cos_pdf = nl * kInvPi;

    GgxTerm coat = ggx_term(pt.n_coat, v, l, h, pt.coat_alpha);
    float coat_value = pt.coat_weight * (pt.coat_f0 + (1.0f - pt.coat_f0) * fh) * coat.value;
    float tv = 1.0f - pt.coat_weight * (pt.coat_f0 + (1.0f - pt.coat_f0) * schlick_weight(nv));
    float tl = 1.0f - pt.coat_weight * (pt.coat_f0 + (1.0f - pt.coat_f0) * schlick_weight(nl));
    float t = tv * tl;

    float graze = 1.0f - 0.5f * (nv + nl);
    SVec4 color = lerp4(pt.base, pt.flop, saturate(graze * graze * 1.6f));
    GgxTerm flake = ggx_term(pt.n_flake, v, l, h, pt.flake_alpha);
    SVec4 metal_f = lerp4(color, {1.0f, 1.0f, 1.0f, 1.0f}, fh);
    SVec4 under = add4(scale4(metal_f, pt.metallic * flake.value),
                       scale4(color, (1.0f - pt.metallic) * cos_pdf));

    GgxTerm dust = ggx_term(pt.n_coat, v, l, h, pt.dust_alpha);
    float dv = 1.0f - (0.04f + 0.96f * schlick_weight(nv));
    float dl = 1.0f - (0.04f + 0.96f * schlick_weight(nl));
    float dust_spec = (0.04f + 0.96f * fh) * dust.value;

    SVec4 value = scale4(under, clean * t);
    value = add4(value, scale4(pt.dust_albedo, pt.dust_weight * dv * dl * cos_pdf));
    float white = clean * coat_value + pt.dust_weight * dust_spec;
    value = add4(value, {white, white, white, white});
    float pdf = p.coat * coat.pdf + p.flake * flake.pdf + p.dust * dust.pdf + p.diffuse * cos_pdf;
    return {value, pdf};
}

/* Visible GGX normal by spherical-cap sampling (Dupuy & Benyoub 2023). */
MM_FN SVec3 ggx_visible_normal(SVec3 n, SVec3 v, float alpha, float u1, float u2) {
    SBasis b = SBasis::from_normal(n);
    SVec3 w = b.to_local(v);
    SVec3 ws = normalize(SVec3{w.x * alpha, w.y * alpha, w.z});
    uint32_t phi = (uint32_t)(u1 * 4294967296.0f);
    float z = (1.0f - u2) * (1.0f + ws.z) - ws.z;
    float s = sqrtf(saturate(1.0f - z * z));
    SVec3 c = SVec3{s * cos_turns(phi), s * sin_turns(phi), z} + ws;
    return b.to_world(normalize(SVec3{c.x * alpha, c.y * alpha, fmaxf(0.0f, c.z)}));
}

/* u in [0, 1)^3. A zero pdf marks a rejected direction. */
MM_BIG PaintScatter paint_sample(const PaintPoint& pt, SVec3 v, SVec3 u) {
    PaintLobes p = paint_lobes(pt);
    SVec3 l;
    if (u.x < p.coat + p.flake + p.dust) {
        bool is_coat = u.x < p.coat;
        bool is_flake = !is_coat && u.x < p.coat + p.flake;
        SVec3 n = is_flake ? pt.n_flake : pt.n_coat;
        float a = is_coat ? pt.coat_alpha : (is_flake ? pt.flake_alpha : pt.dust_alpha);
        SVec3 h = ggx_visible_normal(n, v, a, u.y, u.z);
        l = h * (2.0f * dot(v, h)) - v;
    } else {
        SBasis b = SBasis::from_normal(pt.n_coat);
        uint32_t phi = (uint32_t)(u.y * 4294967296.0f);
        float r = sqrtf(u.z);
        l = b.to_world({r * cos_turns(phi), r * sin_turns(phi), sqrtf(1.0f - u.z)});
    }
    PaintEval e = paint_eval(pt, v, l);
    if (e.pdf <= 0.0f) return {l, {0.0f, 0.0f, 0.0f, 0.0f}, 0.0f};
    return {l, scale4(e.value, 1.0f / e.pdf), e.pdf};
}

/* Collapses the stack onto the renderer's single-coat surface record. */
MM_BIG void paint_to_surface(const PaintPoint& pt, SEvaluatedSurface& s) {
    float w = pt.dust_weight;
    SVec4 c = lerp4(pt.base, pt.dust_albedo, w);
    s.albedo = c.xyz();
    s.nir_reflectance = c.w;
    s.transmittance = {0.0f, 0.0f, 0.0f};
    s.nir_transmittance = 0.0f;
    s.metallic = pt.metallic * (1.0f - w);
    s.roughness = lerpf(sqrtf(pt.flake_alpha), sqrtf(pt.dust_alpha), w);
    s.coat_weight = pt.coat_weight * (1.0f - w);
    s.coat_roughness = lerpf(sqrtf(pt.coat_alpha), sqrtf(pt.dust_alpha), w);
    s.bump_normal = pt.n_coat;
    s.mat_class = BIGSKY_SIERRA_MAT_CLASS_OPAQUE_DIELECTRIC;
}

/* ============================================================================
 * Emissive fixtures
 * ============================================================================ */

/* Unit-luminance linear sRGB of a blackbody (Kim et al. 2002 locus fit), 1667-25000 K. */
MM_BIG SVec3 cct_to_linear_rgb(float kelvin) {
    float t = clampf(kelvin, 1667.0f, 25000.0f);
    float i = 1000.0f / t;
    float x = t < 4000.0f
        ? 0.179910f + i * (0.8776956f + i * (-0.2343589f + i * -0.2661239f))
        : 0.240390f + i * (0.2226347f + i * (2.1070379f + i * -3.0258469f));
    float y;
    if (t < 2222.0f)      y = -0.20219683f + x * (2.18555832f + x * (-1.34811020f + x * -1.1063814f));
    else if (t < 4000.0f) y = -0.16748867f + x * (2.09137015f + x * (-1.37418593f + x * -0.9549476f));
    else                  y = -0.37001483f + x * (3.75112997f + x * (-5.87338670f + x * 3.0817580f));
    float cx = x / y;
    float cz = (1.0f - x - y) / y;
    SVec3 rgb{
        fmaxf(0.0f, 3.2404542f * cx - 1.5371385f - 0.4985314f * cz),
        fmaxf(0.0f, -0.9692660f * cx + 1.8760108f + 0.0415560f * cz),
        fmaxf(0.0f, 0.0556434f * cx - 0.2040259f + 1.0572252f * cz)
    };
    return rgb * (1.0f / luminance(rgb));
}

enum FixtureKind : uint32_t {
    kHeadlightLed = 0u,
    kHeadlightHalogen = 1u,
    kTaillight = 2u,
    kBrakeLight = 3u,
    kTurnSignal = 4u,
    kPoliceLightbar = 5u,
    kStreetlampHps = 6u,
    kStreetlampLed = 7u
};

/* Low beam: a hot spot 1.2 degrees below the horizon, a wide foreground lobe and
 * a sharp cutoff above. h and v are tangents off the optical axis. */
MM_BIG float low_beam(float h, float v) {
    float a = h * 8.5f, b = (v + 0.021f) * 26.0f;
    float c = h * 2.3f, d = (v + 0.050f) * 10.0f;
    float lobe = 0.78f * exp_neg(a * a + b * b) + 0.22f * exp_neg(c * c + d * d);
    return lobe * (1.0f - 0.985f * smoothstep(-0.008f, 0.014f, v));
}

/* Batwing road distribution over c = cos(angle from nadir), peak near 62 degrees. */
MM_FN float street_distribution(float c, float cut_lo, float cut_hi) {
    float w = c - 0.47f;
    float wing = fmaxf(0.0f, 1.0f - w * w * 3.5714286f);
    return (0.55f + 0.45f * wing) * smoothstep(cut_lo, cut_hi, c);
}

/* Red on the left half, blue on the right, three pulses each, neighbouring
 * segments out of step. Returns (red, blue) in [0, 1]. */
MM_FN SVec2 lightbar_state(uint32_t tick, uint32_t segment, uint32_t instance_id) {
    uint32_t t = (tick >> 6) + (mix_u32(instance_id) & 1023u) + (segment & 1u) * 64u;
    uint32_t c = t % 768u;
    bool right = (segment & 7u) >= 4u;
    bool on = (c < 384u) != right && ((c >> 6) & 1u) == 0u;
    return right ? SVec2{0.0f, on ? 1.0f : 0.0f} : SVec2{on ? 1.0f : 0.0f, 0.0f};
}

/* Luminous intensity in candela, as linear RGB plus NIR in the renderer's
 * D65-relative scale. Fixture frame: +x along the optical axis, +z up; street
 * lamps aim down -z. NIR is a blackbody ratio for halogen and the 819 nm sodium
 * doublet for HPS; white LEDs emit none. */
MM_BIG SVec4 fixture_intensity(uint32_t kind, SVec3 dir, uint32_t tick,
                               uint32_t segment, uint32_t instance_id) {
    const SVec4 dark{0.0f, 0.0f, 0.0f, 0.0f};
    if (kind == kStreetlampHps || kind == kStreetlampLed) {
        bool hps = kind == kStreetlampHps;
        /* 9500 lm semi-cutoff over 5.0961862, 9000 lm full cutoff over 4.6024811:
         * the divisors are 2*pi times the integral of each distribution. */
        float cd = hps ? 1864.139f * street_distribution(-dir.z, -0.02f, 0.17f)
                       : 1955.467f * street_distribution(-dir.z, 0.0872f, 0.2588f);
        SVec3 rgb = cct_to_linear_rgb(hps ? 2100.0f : 4000.0f);
        return scale4(SVec4(rgb, hps ? 0.40f : 0.0f), cd);
    }
    if (dir.x <= 1e-3f) return dark;
    float h = dir.y / dir.x, v = dir.z / dir.x;
    if (kind == kHeadlightLed) return scale4(SVec4(cct_to_linear_rgb(5500.0f), 0.0f), 28000.0f * low_beam(h, v));
    if (kind == kHeadlightHalogen) return scale4(SVec4(cct_to_linear_rgb(3200.0f), 3.76f), 18000.0f * low_beam(h, v));

    float a = h * 1.55f, b = v * 3.0f;
    float lens = exp_neg(a * a + b * b);
    /* Unit-luminance sRGB of 630 nm, 590 nm and 465 nm LEDs after gamut clipping. */
    const SVec4 red{4.7036689f, 0.0f, 0.0f, 0.0f};
    const SVec4 amber{2.8290000f, 0.5572000f, 0.0f, 0.0f};
    const SVec4 blue{0.0f, 0.0f, 13.8504155f, 0.0f};
    if (kind == kTaillight) return scale4(red, 8.0f * lens);
    if (kind == kBrakeLight) return scale4(red, 120.0f * lens);
    if (kind == kTurnSignal) {
        /* 90 flashes per minute, half duty. */
        bool on = ((tick * 98304u + mix_u32(instance_id)) >> 31) == 0u;
        return on ? scale4(amber, 320.0f * lens) : dark;
    }
    if (kind == kPoliceLightbar) {
        SVec2 s = lightbar_state(tick, segment, instance_id);
        return add4(scale4(red, 900.0f * lens * s.x), scale4(blue, 420.0f * lens * s.y));
    }
    return dark;
}

/* Stiles-Holladay veiling luminance (cd/m^2) of a source seen `cos_to_source` off
 * the view ray, held constant inside 0.25 degrees. */
MM_FN SVec4 lens_bloom(SVec4 intensity_cd, float distance_m, float cos_to_source) {
    if (cos_to_source <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    float d2 = fmaxf(0.01f, distance_m * distance_m);
    float theta2 = fmaxf(0.0625f, 2.0f * fmaxf(0.0f, 1.0f - cos_to_source) * 3282.80635f);
    return scale4(intensity_cd, 10.0f / (d2 * theta2));
}

/* Lit room behind a window by analytic box intersection. `uv_m` is metres across
 * the facade, `dir` the view ray in the facade frame (x right, y up, z inward).
 * Returns luminance in cd/m^2. */
MM_BIG SVec4 window_interior(SVec2 uv_m, SVec3 dir, SVec2 room_m, float depth_m,
                             float lit_fraction, uint32_t seed) {
    const SVec4 dark{0.0f, 0.0f, 0.0f, 0.0f};
    float cx = floorf(uv_m.x / room_m.x), cy = floorf(uv_m.y / room_m.y);
    uint32_t h = cell_hash((int32_t)cx, (int32_t)cy, 0, seed);
    if (hash_unit(h) >= lit_fraction || dir.z <= 1e-4f) return dark;
    uint32_t h1 = mix_u32(h + 0x9e3779b9u);
    uint32_t h2 = mix_u32(h1 + 0x9e3779b9u);
    uint32_t h3 = mix_u32(h2 + 0x9e3779b9u);
    float px = uv_m.x - cx * room_m.x, py = uv_m.y - cy * room_m.y;

    float tz = depth_m / dir.z;
    float tx = fabsf(dir.x) > 1e-6f ? ((dir.x > 0.0f ? room_m.x : 0.0f) - px) / dir.x : 1e9f;
    float ty = fabsf(dir.y) > 1e-6f ? ((dir.y > 0.0f ? room_m.y : 0.0f) - py) / dir.y : 1e9f;
    float t = fminf(tz, fminf(tx, ty));

    /* A furniture card at mid-depth gives nearer parallax than the back wall. */
    float tm = 0.62f * depth_m / dir.z;
    float fx = px + dir.x * tm, fy = py + dir.y * tm;
    float left = room_m.x * 0.7f * hash_unit(h1);
    float top = 0.45f + 0.75f * hash_unit(h2);
    bool furniture = tm < t && fx > left && fx < left + 0.45f * room_m.x && fy < top;
    if (furniture) t = tm;

    SVec3 hit{px + dir.x * t, py + dir.y * t, dir.z * t};
    SVec4 paint = lerp4({0.62f, 0.55f, 0.45f, 0.60f}, {0.50f, 0.54f, 0.55f, 0.56f}, hash_unit(h3));
    float ny = 0.0f, albedo = 1.0f;
    if (furniture) albedo = 0.22f;
    else if (t == ty) { ny = dir.y > 0.0f ? -1.0f : 1.0f; albedo = dir.y > 0.0f ? 1.25f : 0.42f; }

    /* One ceiling luminaire plus the room's own interreflection. */
    SVec3 lamp{0.5f * room_m.x - hit.x, room_m.y - 0.25f - hit.y, 0.5f * depth_m - hit.z};
    float r2 = fmaxf(0.12f, length_sq(lamp));
    float facing = ny != 0.0f ? fmaxf(0.0f, ny * lamp.y) / sqrtf(r2) : 0.55f;
    float lumens = 900.0f + 1400.0f * hash_unit(h1 ^ 0x5bd1e995u);
    float lux = lumens * 0.0795774715f * facing / r2 + lumens * 0.010f;
    float cct = 2700.0f + 500.0f * hash_unit(h2 ^ 0x5bd1e995u);
    return mul4(scale4(SVec4(cct_to_linear_rgb(cct), 0.0f), lux * kInvPi * albedo), paint);
}

/* ============================================================================
 * Biological foliage variation
 * ============================================================================ */

struct LeafSite {
    uint32_t instance_id;
    uint32_t branch_id;
    SVec3    leaf_pos; /* tree-local metres */
    float    crown_up; /* 0 crown base, 1 crown top */
    float    south;    /* -1 north side, 1 south side */
    float    edge;     /* 0 midrib or needle base, 1 margin or tip */
};

struct LeafClimate {
    float season; /* 0 midsummer, 0.35 first autumn tips, 1 leaf fall */
    float dust;
    float moisture;
};

struct LeafOptics {
    SVec4 reflectance;
    SVec4 transmittance;
    float roughness;
    float coat_weight;
    float coat_roughness;
    float chlorophyll; /* ug / cm^2 */
    float senescence;
    float dust;
};

/* Beer-Lambert leaf: pigment load sets a single-scattering survival per band, which
 * mesophyll structure splits into reflection and transmission. */
MM_BIG LeafOptics leaf_optics(const LeafSite& s, const LeafClimate& c) {
    uint32_t ht = mix_u32(s.instance_id ^ 0x1eafu);
    uint32_t hb = hash_combine(ht, s.branch_id);
    int32_t lx = (int32_t)floorf(s.leaf_pos.x * 64.0f);
    int32_t ly = (int32_t)floorf(s.leaf_pos.y * 64.0f);
    int32_t lz = (int32_t)floorf(s.leaf_pos.z * 64.0f);
    uint32_t hl = cell_hash(lx, ly, lz, hb);
    float ut = hash_unit(ht) - 0.5f, ub = hash_unit(hb) - 0.5f, ul = hash_unit(hl) - 0.5f;
    float patch = gradient_noise(s.leaf_pos * 0.75f);
    float up = saturate(s.crown_up), south = 0.5f + 0.5f * clampf(s.south, -1.0f, 1.0f);

    float drive = 0.42f * up + 0.26f * south + 0.20f * (ub + 0.5f) + 0.12f * (ul + 0.5f) + 0.10f * patch;
    float onset = 1.25f - 1.35f * c.season;
    float turn = smoothstep(onset, onset + 0.45f, drive + 0.25f * ut);
    float sen = saturate(turn * (0.55f + 0.90f * saturate(s.edge)));

    float cab = clampf(44.0f + 16.0f * ut + 12.0f * ub + 8.0f * ul + 9.0f * patch - 6.0f * up * south, 12.0f, 75.0f);
    float live = cab * (1.0f - 0.94f * sen);
    float car = 9.0f - 3.0f * sen;
    float brown = sen * sen * (0.35f + 0.5f * (ul + 0.5f));
    float wet = saturate(c.moisture);

    SVec4 depth{
        live * 0.058f + brown * 0.35f,
        live * 0.033f + car * 0.012f + brown * 0.90f,
        live * 0.075f + car * 0.200f + brown * 1.60f,
        live * 0.0002f + brown * 0.12f + wet * 0.05f
    };
    SVec4 keep = exp_neg4(depth);
    float nir_share = 0.36f + 0.0025f * live;
    SVec4 refl{0.028f + 0.46f * keep.x, 0.028f + 0.46f * keep.y, 0.028f + 0.46f * keep.z, 0.028f + nir_share * keep.w};
    SVec4 trans{0.42f * keep.x, 0.42f * keep.y, 0.42f * keep.z, (0.90f - nir_share) * keep.w};

    float coat = saturate(c.dust) * (0.55f + 0.45f * up) * (0.7f + 0.6f * (ul + 0.5f));
    float film = fminf(0.55f, 0.42f * coat);
    LeafOptics out;
    out.reflectance = lerp4(refl, {0.285f, 0.235f, 0.172f, 0.360f}, film);
    out.transmittance = scale4(trans, 1.0f - film);
    out.roughness = clampf(0.46f - 0.24f * wet + 0.42f * film + 0.12f * sen, 0.18f, 0.92f);
    out.coat_weight = (0.35f + 0.45f * wet) * (1.0f - 1.6f * film) * (1.0f - 0.5f * sen);
    out.coat_roughness = clampf(0.30f - 0.20f * wet + 0.60f * film, 0.08f, 0.80f);
    out.chlorophyll = live;
    out.senescence = sen;
    out.dust = film;
    return out;
}

MM_BIG void leaf_to_surface(const LeafOptics& o, SEvaluatedSurface& s) {
    s.albedo = o.reflectance.xyz();
    s.nir_reflectance = o.reflectance.w;
    s.transmittance = o.transmittance.xyz();
    s.nir_transmittance = o.transmittance.w;
    s.roughness = o.roughness;
    s.coat_weight = o.coat_weight;
    s.coat_roughness = o.coat_roughness;
    s.metallic = 0.0f;
    s.mat_class = BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE;
}

/* Direct sun reaching the ground through a crown, relative to open sky. Every gap
 * projects a pinhole image of the sun, 1/107 of the crown height across. The
 * mean over the ground is the Beer-Lambert gap fraction exp(-0.5 LAI / mu);
 * the shade between flecks carries light transmitted by the leaves.
 * `sway_m` moves the pattern with the canopy. */
MM_BIG SVec4 canopy_sunfleck(SVec2 ground_m, SVec2 sway_m, float crown_height_m, float lai,
                             float sun_mu, SVec4 leaf_transmittance, uint32_t seed) {
    float mu = clampf(sun_mu, 0.1f, 1.0f);
    float tau = (Rn(0.5f) * fmaxf(0.0f, lai) / mu).v;
    float gap = clampf(exp_neg(tau), 0.004f, 0.90f);
    float r = fmaxf(0.015f, (Rn(crown_height_m) * 0.0093f / mu * 0.9f).v);

    /* Two discs per cell of kernel area 0.4 pi r^2, with the cell sized to leave
     * 1 - gap uncovered. The cubic is the measured difference between two stratified
     * discs per cell and the Poisson law 1 - exp(-density). */
    Rn want = -ln_pos(1.0f - gap);
    Rn density = want * (1.0f + want * (-0.1555913f + want * 0.0266084f));
    float inv_cell = (sqrt_rn(density / 2.5132742f) / r).v;
    float x = mul_rn(ground_m.x - sway_m.x, inv_cell), y = mul_rn(ground_m.y - sway_m.y, inv_cell);
    float bx = floorf(x), by = floorf(y);
    float fx = x - bx, fy = y - by;
    float inv_r2 = 1.0f / (r * r * inv_cell * inv_cell);
    float shade = 1.0f;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i)
            for (int k = 0; k < 2; ++k) {
                uint32_t h = cell_hash((int32_t)bx + i, (int32_t)by + j, k, seed);
                float dx = (float)i + (float)(h & 65535u) * 1.52587890625e-5f - fx;
                float dy = (float)j + (float)(h >> 16) * 1.52587890625e-5f - fy;
                float q = 1.0f - (dx * dx + dy * dy) * inv_r2;
                if (q > 0.0f) shade *= 1.0f - q * sqrtf(q);
            }
    float fleck = 1.0f - shade;
    float layers = 0.5f * exp_neg(0.35f * tau);
    SVec4 glow = scale4(leaf_transmittance, shade * layers);
    return {fleck + glow.x, fleck + glow.y, fleck + glow.z, fleck + glow.w};
}

/* ============================================================================
 * Water column: absorption, backscatter, refraction
 * ============================================================================ */

static constexpr float kWaterEta = 0.75018755f; /* 1 / 1.333 */
static constexpr float kRefractSlope = 0.24981245f; /* 1 - 1 / 1.333 */

struct WaterOptics {
    SVec4 extinction;  /* absorption + backscatter, 1/m */
    SVec4 deep_albedo; /* irradiance reflectance of an infinitely deep column */
};

/* `turbidity` 0 clear creek .. 1 flood-brown; `tannin` 0 .. 1 tea-stained. */
MM_BIG WaterOptics water_optics(float turbidity, float tannin) {
    float t = saturate(turbidity), h = saturate(tannin);
    SVec4 a{0.42f + 1.20f * t + 0.04f * h, 0.068f + 2.20f * t + 0.14f * h,
            0.038f + 4.00f * t + 0.42f * h, 4.5f + 0.90f * t};
    SVec4 bb{0.0035f + 1.40f * t, 0.0055f + 1.15f * t, 0.0072f + 0.80f * t, 0.0012f + 0.55f * t};
    SVec4 k = add4(a, bb);
    return {k, {0.33f * bb.x / k.x, 0.33f * bb.y / k.y, 0.33f * bb.z / k.z, 0.33f * bb.w / k.w}};
}

MM_FN SVec4 water_transmittance(const WaterOptics& w, float path_m) {
    return exp_neg4(scale4(w.extinction, fmaxf(0.0f, path_m)));
}

/* Bed reflectance seen from just under the surface; `path_m` is down plus up. */
MM_FN SVec4 water_column(const WaterOptics& w, SVec4 bed, float path_m) {
    SVec4 t = water_transmittance(w, path_m);
    return {lerpf(w.deep_albedo.x, bed.x, t.x), lerpf(w.deep_albedo.y, bed.y, t.y),
            lerpf(w.deep_albedo.z, bed.z, t.z), lerpf(w.deep_albedo.w, bed.w, t.w)};
}

/* Snell refraction of a unit ray travelling down into the water. */
MM_FN SVec3 refract_into_water(SVec3 d, SVec3 n) {
    float ci = fmaxf(0.0f, -dot(d, n));
    float ct = sqrtf(1.0f - kWaterEta * kWaterEta * (1.0f - ci * ci));
    return normalize(d * kWaterEta + n * (kWaterEta * ci - ct));
}

/* Unpolarized air-to-water Fresnel reflectance. */
MM_FN float water_fresnel(float cos_i) {
    float ci = saturate(cos_i);
    float ct = sqrtf(1.0f - kWaterEta * kWaterEta * (1.0f - ci * ci));
    float a = (kWaterEta * ci - ct) / (kWaterEta * ci + ct);
    float b = (ci - kWaterEta * ct) / (ci + kWaterEta * ct);
    return 0.5f * (a * a + b * b);
}

/* ============================================================================
 * Submerged cobbles, gravel bars, wet shoreline
 * ============================================================================ */

struct StreambedSample {
    SVec4    albedo; /* dry */
    SVec3    normal;
    float    height_m; /* above the mean bed */
    float    roughness;
    float    sand;
    uint32_t stone_id; /* 0 on sand and gravel */
};

MM_FN SVec4 stone_palette(uint32_t h) {
    float u = hash_unit(h);
    float v = 0.72f + 0.50f * hash_unit(mix_u32(h + 0x9e3779b9u));
    SVec4 c = u < 0.38f ? SVec4{0.255f, 0.248f, 0.232f, 0.290f}   /* granite */
            : u < 0.60f ? SVec4{0.300f, 0.245f, 0.180f, 0.350f}   /* quartzite */
            : u < 0.78f ? SVec4{0.085f, 0.086f, 0.090f, 0.110f}   /* basalt */
            : u < 0.90f ? SVec4{0.215f, 0.128f, 0.078f, 0.300f}   /* iron-stained */
                        : SVec4{0.140f, 0.158f, 0.132f, 0.200f};  /* greenstone */
    return scale4(c, v);
}

/* Three sizes of rounded, flattened stones (32, 14 and 6 cm cells) over sandy gravel.
 * `sandiness` 0 clean cobble riffle .. 1 point bar. */
MM_BIG StreambedSample streambed_sample(SVec2 p, float sandiness, uint32_t seed) {
    constexpr float cells_per_m[3] = {3.125f, 7.0f, 16.0f};
    constexpr float presence[3] = {0.62f, 0.78f, 0.88f};
    float bar = gradient_noise({mul_rn(p.x, 0.22f), mul_rn(p.y, 0.22f), 0.5f});
    float sand = smoothstep(-0.15f, 0.25f, bar + 0.9f * saturate(sandiness) - 0.45f);
    float grit = gradient_noise({mul_rn(p.x, 55.0f), mul_rn(p.y, 55.0f), 1.5f});

    StreambedSample out;
    float g = 1.0f + 0.35f * grit;
    out.albedo = {0.225f * g, 0.188f * g, 0.138f * g, 0.290f * g};
    out.normal = {0.0f, 0.0f, 1.0f};
    out.height_m = 0.004f * grit;
    out.roughness = 0.88f;
    out.sand = sand;
    out.stone_id = 0u;

    float sx = 0.0f, sy = 0.0f;
    for (int layer = 0; layer < 3; ++layer) {
        float sc = cells_per_m[layer];
        float x = mul_rn(p.x, sc), y = mul_rn(p.y, sc);
        float bx = floorf(x), by = floorf(y);
        float fx = x - bx, fy = y - by;
        float keep = presence[layer] * (1.0f - (layer == 2 ? 0.55f : 0.97f) * sand);
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                uint32_t h = cell_hash((int32_t)bx + i, (int32_t)by + j, layer, seed);
                uint32_t h1 = mix_u32(h + 0x9e3779b9u);
                if (hash_unit(h1) >= keep) continue;
                uint32_t h2 = mix_u32(h1 + 0x9e3779b9u);
                float dx = fx - ((float)i + 0.2f + 0.6f * (float)(h & 1023u) * 0.0009765625f);
                float dy = fy - ((float)j + 0.2f + 0.6f * (float)((h >> 10) & 1023u) * 0.0009765625f);
                float rx = 0.34f + 0.22f * (float)(h >> 22) * 0.0009765625f;
                float ry = rx * (0.62f + 0.38f * hash_unit(h2));
                float c = cos_turns(h2), s = sin_turns(h2);
                float u = (dx * c + dy * s) / rx, v = (dy * c - dx * s) / ry;
                float q = u * u + v * v;
                if (q >= 1.0f) continue;
                float dome = sqrtf(1.0f - q);
                float rise = 0.60f * ry;
                float height = (rise * dome - 0.14f * rx) / sc;
                if (height <= out.height_m) continue;
                float k = rise / fmaxf(dome, 0.22f);
                float gu = k * u / rx, gv = k * v / ry;
                sx = gu * c - gv * s;
                sy = gu * s + gv * c;
                out.height_m = height;
                out.stone_id = h | 1u;
                out.albedo = scale4(stone_palette(h2), 1.0f + 0.16f * grit);
                out.roughness = 0.62f + 0.16f * hash_unit(h1 ^ 0x5bd1e995u);
            }
    }
    out.normal = normalize(SVec3{sx, sy, 1.0f});
    return out;
}

/* Water filling the pores darkens a rough surface, and dark stones the most. */
MM_FN SVec4 wet_albedo(SVec4 dry, float wetness) {
    float w = saturate(wetness);
    return {dry.x * lerpf(1.0f, 0.46f + 0.40f * dry.x, w), dry.y * lerpf(1.0f, 0.46f + 0.40f * dry.y, w),
            dry.z * lerpf(1.0f, 0.46f + 0.40f * dry.z, w), dry.w * lerpf(1.0f, 0.40f + 0.30f * dry.w, w)};
}

/* 1 below the waterline, then a splash band that dries out within 0.25 m above it. */
MM_BIG float shoreline_wetness(float above_water_m, SVec2 p) {
    if (above_water_m <= 0.0f) return 1.0f;
    float n = gradient_noise({mul_rn(p.x, 3.1f), mul_rn(p.y, 3.1f), 2.5f});
    return 1.0f - smoothstep(0.02f, 0.20f + 0.05f * clampf(n, -1.0f, 1.0f), above_water_m);
}

struct StreambedHit {
    StreambedSample bed;
    SVec2 xy;
    float path_m;    /* water path along the refracted view ray */
    float fresnel;   /* surface reflectance */
    float cos_water; /* refracted ray against vertical */
};

/* View ray `d` (unit, downward) entering at `p`, `depth_m` above the mean bed. Two
 * height corrections put the hit on the stone rather than on the plane below it. */
MM_BIG StreambedHit streambed_refracted_hit(SVec2 p, SVec3 d, SVec3 n, float depth_m,
                                            float sandiness, uint32_t seed) {
    StreambedHit out;
    SVec3 t = refract_into_water(d, n);
    out.fresnel = water_fresnel(-dot(d, n));
    out.cos_water = fmaxf(0.05f, -t.z);
    float path = depth_m / out.cos_water;
    for (int i = 0; i < 2; ++i) {
        out.bed = streambed_sample({p.x + t.x * path, p.y + t.y * path}, sandiness, seed);
        path = fmaxf(0.0f, depth_m - out.bed.height_m) / out.cos_water;
    }
    out.xy = {p.x + t.x * path, p.y + t.y * path};
    out.path_m = path;
    out.bed = streambed_sample(out.xy, sandiness, seed);
    return out;
}

/* ============================================================================
 * Animated surface waves and the caustics they focus
 * ============================================================================ */

/* Two layers: 0-3 are gravity ripples riding the current, 4-7 capillary ripples
 * crossing them. Components 2-5 carry most of the curvature and so draw the web. */
struct CausticWaves {
    float    kx[8];
    float    ky[8];
    float    k[8];
    float    amp_m[8];
    int32_t  kx_word[8]; /* phase turns per 1/1024 m */
    int32_t  ky_word[8];
    uint32_t omega_word[8]; /* phase turns per tick */
    uint32_t phase0[8];
};

MM_BIG CausticWaves caustic_waves(SVec2 flow_mps, float chop, uint32_t seed) {
    constexpr float wavelength[8] = {0.75f, 0.52f, 0.36f, 0.27f, 0.21f, 0.16f, 0.12f, 0.085f};
    constexpr float slope[8] = {0.040f, 0.045f, 0.085f, 0.095f, 0.095f, 0.085f, 0.022f, 0.008f};
    /* Headings off downstream, in turns. */
    constexpr float heading[8] = {0.02f, -0.09f, 0.13f, -0.24f, 0.01f, 0.37f, -0.33f, 0.44f};
    float speed = sqrtf(flow_mps.x * flow_mps.x + flow_mps.y * flow_mps.y);
    float ux = speed > 1e-4f ? flow_mps.x / speed : 1.0f;
    float uy = speed > 1e-4f ? flow_mps.y / speed : 0.0f;
    CausticWaves w;
    for (int i = 0; i < 8; ++i) {
        uint32_t h = hash_combine(seed, (uint32_t)i);
        float turn = heading[i] + 0.06f * (hash_unit(h) - 0.5f);
        uint32_t a = (uint32_t)(int32_t)(turn * 4294967296.0f);
        float c = cos_turns(a), s = sin_turns(a);
        float k = 6.28318531f / wavelength[i];
        float kx = k * (ux * c - uy * s), ky = k * (uy * c + ux * s);
        /* Gravity-capillary dispersion in clean water, plus Doppler drift. */
        float omega = sqrtf(k * (9.81f + 7.2e-5f * k * k)) + kx * flow_mps.x + ky * flow_mps.y;
        w.kx[i] = kx;
        w.ky[i] = ky;
        w.k[i] = k;
        w.amp_m[i] = chop * slope[i] / k;
        w.kx_word[i] = (int32_t)(kx * 667544.21f); /* 2^32 / (2 pi 1024) */
        w.ky_word[i] = (int32_t)(ky * 667544.21f);
        w.omega_word[i] = (uint32_t)(int32_t)(omega * 10430.378f); /* 2^32 / (2 pi 65536) */
        w.phase0[i] = mix_u32(h);
    }
    return w;
}

/* Integer phase of wave `i` at a 1/1024 m lattice corner; the residual is float. */
MM_FN uint32_t wave_corner(const CausticWaves& w, int i, int32_t ix, int32_t iy, uint32_t tick) {
    return (uint32_t)w.kx_word[i] * (uint32_t)ix + (uint32_t)w.ky_word[i] * (uint32_t)iy -
           w.omega_word[i] * tick + w.phase0[i];
}

struct WaveSurface {
    float height_m;
    SVec2 slope;
};

MM_BIG WaveSurface wave_surface(const CausticWaves& w, SVec2 p, uint32_t tick) {
    float qx = p.x * 1024.0f, qy = p.y * 1024.0f;
    float bx = floorf(qx), by = floorf(qy);
    float rx = (qx - bx) * 0.0009765625f, ry = (qy - by) * 0.0009765625f;
    WaveSurface out{0.0f, {0.0f, 0.0f}};
    for (int i = 0; i < 8; ++i) {
        uint32_t ph = wave_corner(w, i, (int32_t)bx, (int32_t)by, tick) +
                      (uint32_t)(int32_t)((w.kx[i] * rx + w.ky[i] * ry) * kRadToTurns);
        float c = cos_turns(ph) * w.amp_m[i];
        out.height_m += sin_turns(ph) * w.amp_m[i];
        out.slope.x += c * w.kx[i];
        out.slope.y += c * w.ky[i];
    }
    return out;
}

/* Sun irradiance on a submerged bed relative to a flat surface.
 *
 * A surface of height h sends light entering at x to the bed at x + f grad h(x),
 * so the bed at X receives 1 / det(I + f Hess h) from the x that solves
 * x + f grad h(x) = X. Holding f below the first fold keeps that map one to one,
 * which makes the area mean exactly 1 however bright the web gets, and makes the
 * Newton solve the minimum of a convex function.
 *
 * `sun_slope` is the horizontal drift per metre of depth of the refracted sun ray,
 * `scatter` the backscatter or turbidity extinction (1/m) that blurs the web, and
 * `sun_visibility` 0 on a shaded bank. */
MM_BIG float sun_caustic(const CausticWaves& w, SVec2 bed, float depth_m, SVec2 sun_slope,
                         float scatter, float sun_visibility, uint32_t tick) {
    if (depth_m <= 0.0f || sun_visibility <= 0.0f) return 1.0f;
    float amp[8];
    Rn sum = 0.0f, cos2 = 0.0f, sin2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        /* The sun's half-degree disc blurs ripples too fine for this depth. */
        Rn kx = w.kx[i], ky = w.ky[i], k = w.k[i];
        Rn b = k * depth_m * 0.0035f;
        Rn a = Rn(w.amp_m[i]) * exp_neg((0.5f * b * b).v);
        amp[i] = a.v;
        sum += a * k * k;
        cos2 += a * (kx * kx - ky * ky);
        sin2 += 2.0f * a * kx * ky;
    }
    /* No direction can curve more than this, whatever the phases. */
    Rn curvature = 0.5f * (sum + sqrt_rn(cos2 * cos2 + sin2 * sin2));
    Rn throw_m = Rn(depth_m) * kRefractSlope;
    Rn bend = throw_m * curvature * 1.1363636f;
    Rn f = throw_m / sqrt_rn(1.0f + bend * bend); /* f * curvature < 0.88 */

    float qx = mul_rn(add_rn(bed.x, -mul_rn(depth_m, sun_slope.x)), 1024.0f);
    float qy = mul_rn(add_rn(bed.y, -mul_rn(depth_m, sun_slope.y)), 1024.0f);
    float bx = floorf(qx), by = floorf(qy);
    float rx = (qx - bx) * 0.0009765625f, ry = (qy - by) * 0.0009765625f;
    uint32_t corner[8];
    for (int i = 0; i < 8; ++i) corner[i] = wave_corner(w, i, (int32_t)bx, (int32_t)by, tick);

    Rn ox = 0.0f, oy = 0.0f, det = 1.0f;
    for (int step = 0; step < 6; ++step) {
        Rn gx = 0.0f, gy = 0.0f, hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
        for (int i = 0; i < 8; ++i) {
            /* Half turns fit a signed word up to a full cycle of offset either way. */
            Rn kx = w.kx[i], ky = w.ky[i];
            float t = clampf((kx * (rx + ox) + ky * (ry + oy)).v, -6.0f, 6.0f);
            uint32_t ph = corner[i] + ((uint32_t)(int32_t)(t * (0.5f * kRadToTurns)) << 1);
            Rn c = amp[i] * cos_turns(ph);
            Rn s = amp[i] * sin_turns(ph);
            gx += c * kx;
            gy += c * ky;
            hxx -= s * kx * kx;
            hxy -= s * kx * ky;
            hyy -= s * ky * ky;
        }
        Rn a = 1.0f + f * hxx, b = f * hxy, d = 1.0f + f * hyy;
        det = a * d - b * b;
        if (step == 5) break;
        Rn ex = ox + f * gx, ey = oy + f * gy;
        ox -= (d * ex - b * ey) / det;
        oy -= (a * ey - b * ex) / det;
    }
    float contrast = saturate(sun_visibility) * exp_neg(fmaxf(0.0f, scatter) * depth_m) *
                     (1.0f - 0.92f * smoothstep(1.2f, 4.0f, depth_m));
    return 1.0f + (1.0f / det.v - 1.0f) * contrast;
}

/* Refracted horizontal drift per metre of depth for a unit vector towards the sun. */
MM_FN SVec2 sun_water_slope(SVec3 to_sun) {
    Rn sx = -to_sun.x * kWaterEta, sy = -to_sun.y * kWaterEta;
    Rn inv = 1.0f / sqrt_rn(fmaxf(0.1f, (1.0f - sx * sx - sy * sy).v));
    return {(sx * inv).v, (sy * inv).v};
}

/* ============================================================================
 * Riffle foam
 * ============================================================================ */

struct FoamInput {
    SVec2 flow_mps;
    float depth_m;
    float rock_protrusion; /* stone height over water depth */
    float shore_distance_m;
};

MM_BIG VoronoiCell voronoi2(float x, float y, uint32_t seed) {
    float bx = floorf(x), by = floorf(y);
    float fx = x - bx, fy = y - by;
    float first = 16.0f, second = 16.0f;
    uint32_t id = 0u;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            uint32_t h = cell_hash((int32_t)bx + i, (int32_t)by + j, 0, seed);
            float dx = (float)i + (float)(h & 65535u) * 1.52587890625e-5f - fx;
            float dy = (float)j + (float)(h >> 16) * 1.52587890625e-5f - fy;
            float d = dx * dx + dy * dy;
            if (d < first) {
                second = first;
                first = d;
                id = h;
            } else {
                second = fminf(second, d);
            }
        }
    return {id, sqrtf(first), sqrtf(second)};
}

/* How hard the water is breaking, 0..1: near-critical flow, stones piercing a fast
 * sheet, and pulses against the bank. */
MM_BIG float foam_energy(const FoamInput& in, SVec2 p, uint32_t tick) {
    float speed = sqrtf(in.flow_mps.x * in.flow_mps.x + in.flow_mps.y * in.flow_mps.y);
    float froude = speed / sqrtf(9.81f * fmaxf(0.01f, in.depth_m));
    /* A film of a few millimetres is held smooth by bed friction. */
    float rapid = smoothstep(0.55f, 1.15f, froude) * smoothstep(0.008f, 0.050f, in.depth_m);
    float rock = saturate(in.rock_protrusion) * smoothstep(0.25f, 0.90f, speed);
    uint32_t pulse = tick * 36045u + (uint32_t)(int32_t)(gradient_noise({mul_rn(p.x, 0.7f), mul_rn(p.y, 0.7f), 3.5f}) * 1.0e9f);
    float shore = (1.0f - smoothstep(0.0f, 0.35f, in.shore_distance_m)) *
                  smoothstep(0.10f, 0.60f, speed) * (0.55f + 0.45f * sin_turns(pulse));
    return 1.0f - (1.0f - rapid) * (1.0f - 0.85f * rock) * (1.0f - 0.5f * shore);
}

/* Foam cover in [0, 1]. Two copies of the pattern drift with the current and
 * cross-fade every second, so a sheared flow field never winds them up. */
MM_BIG float riffle_foam(const FoamInput& in, SVec2 p, uint32_t tick, uint32_t seed) {
    float energy = foam_energy(in, p, tick);
    if (energy <= 0.0f) return 0.0f;
    Rn fx = in.flow_mps.x, fy = in.flow_mps.y;
    Rn speed = sqrt_rn(fx * fx + fy * fy);
    float ux = speed.v > 1e-4f ? (fx / speed).v : 1.0f;
    float uy = speed.v > 1e-4f ? (fy / speed).v : 0.0f;
    float sum = 0.0f;
    for (uint32_t layer = 0u; layer < 2u; ++layer) {
        uint32_t t = tick + layer * 65536u;
        uint32_t s = hash_combine(seed + layer, t >> 17);
        float age = (float)(t & 131071u) * 7.62939453125e-6f;
        float weight = 1.0f - fabsf(2.0f * age - 1.0f);
        float seconds = 2.0f * age - 1.0f;
        float x = add_rn(p.x, -mul_rn(in.flow_mps.x, seconds));
        float y = add_rn(p.y, -mul_rn(in.flow_mps.y, seconds));
        float along = add_rn(mul_rn(x, ux), mul_rn(y, uy));
        float across = add_rn(mul_rn(y, ux), -mul_rn(x, uy));
        VoronoiCell streak = voronoi2(mul_rn(along, 2.4f), mul_rn(across, 9.0f), s);
        VoronoiCell bubble = voronoi2(mul_rn(x, 46.0f), mul_rn(y, 46.0f), s ^ 0x5bd1e995u);
        float body = saturate(1.0f - streak.d1);
        float cover = smoothstep(0.92f - 0.62f * energy, 1.22f - 0.62f * energy, body);
        float lace = 1.0f - smoothstep(0.02f, 0.30f, bubble.d2 - bubble.d1);
        /* Dense foam is a closed raft; thinning foam breaks into bubble walls. */
        sum += weight * cover * lerpf(lace, 1.0f, cover * energy);
    }
    return saturate(sum);
}

/* ============================================================================
 * Post-rain puddles
 * ============================================================================ */

struct PuddleSample {
    float film_m;       /* standing water */
    float pool;         /* 0 bare texture .. 1 unbroken mirror */
    float damp;         /* pore wetness, wider than the pool */
    float albedo_scale;
    float roughness;
    float reflectance;  /* Fresnel at the given view cosine */
    SVec3 normal;
};

/* `wetness` 0 dry .. 1 just rained. `n` is the paving normal, `waves` supplies the
 * wind ripples, scaled down by the thin film. */
MM_BIG PuddleSample road_puddle(const CausticWaves& waves, SVec2 p, SVec3 n, SVec3 view,
                                float wetness, float wind_mps, float dry_roughness, uint32_t tick) {
    float w = saturate(wetness);
    float sag = gradient_noise({mul_rn(p.x, 0.31f), mul_rn(p.y, 0.31f), 5.5f}) +
                0.35f * gradient_noise({mul_rn(p.x, 1.3f), mul_rn(p.y, 1.3f), 6.5f});
    float grain = gradient_noise({mul_rn(p.x, 90.0f), mul_rn(p.y, 90.0f), 7.5f});
    /* Ponds need near-level paving: 1 % crossfall holds water, 5 % sheds it. */
    float level = smoothstep(0.9985f, 0.99995f, n.z);
    float fill = (w * 0.95f - 1.15f - sag) * level;
    float film = fmaxf(0.0f, fill * 0.018f + grain * 0.0006f);

    PuddleSample out;
    out.film_m = film * smoothstep(0.0f, 0.25f, w);
    out.pool = smoothstep(0.0002f, 0.0016f, out.film_m);
    out.damp = saturate(fmaxf(smoothstep(-0.45f, 0.05f, fill) * smoothstep(0.0f, 0.25f, w),
                              smoothstep(0.45f, 1.0f, w)));
    WaveSurface r = wave_surface(waves, p, tick);
    float ripple = 0.045f * saturate(wind_mps * 0.125f) * smoothstep(0.0006f, 0.0050f, out.film_m);
    SVec3 mirror = normalize(SVec3{-r.slope.x * ripple, -r.slope.y * ripple, 1.0f});
    out.normal = normalize(lerp(n, mirror, out.pool));
    out.albedo_scale = lerpf(1.0f, 0.44f, out.damp);
    out.roughness = lerpf(lerpf(dry_roughness, dry_roughness * 0.55f, out.damp), 0.015f, out.pool);
    out.reflectance = water_fresnel(dot(out.normal, view)) * out.pool;
    return out;
}

/* The film becomes the renderer's smooth coat over darkened asphalt. */
MM_BIG void puddle_to_surface(const PuddleSample& q, SEvaluatedSurface& s) {
    s.albedo *= q.albedo_scale;
    s.nir_reflectance *= lerpf(1.0f, 0.36f, q.damp);
    s.roughness = q.roughness;
    s.coat_weight = fmaxf(s.coat_weight * (1.0f - q.pool), q.pool);
    s.coat_roughness = q.roughness;
    s.bump_normal = normalize(lerp(s.bump_normal, q.normal, q.pool));
}

/* ============================================================================
 * Wind sway
 * ============================================================================ */

/* Four gust fronts advected downwind. Word units as in CausticWaves. */
struct GustField {
    float    dir_x;
    float    dir_y;
    float    speed_mps;
    float    intensity; /* gust amplitude over mean load */
    float    amp[4];
    int32_t  kx_word[4];
    int32_t  ky_word[4];
    uint32_t omega_word[4];
    uint32_t phase0[4];
};

/* Build once per scene: rebuilding for a new wind restarts the fronts. Time-varying
 * wind belongs in the `local_wind` given to the evaluators. */
MM_BIG GustField gust_field(SVec3 wind, float intensity, uint32_t seed) {
    constexpr float wavelength[4] = {120.0f, 63.0f, 34.0f, 17.0f};
    constexpr float heading[4] = {0.0f, 0.035f, -0.055f, 0.085f};
    constexpr float amp[4] = {0.40f, 0.28f, 0.20f, 0.12f};
    float speed = sqrtf(wind.x * wind.x + wind.y * wind.y);
    GustField g;
    g.dir_x = speed > 1e-4f ? wind.x / speed : 1.0f;
    g.dir_y = speed > 1e-4f ? wind.y / speed : 0.0f;
    g.speed_mps = speed;
    g.intensity = intensity;
    for (int i = 0; i < 4; ++i) {
        uint32_t a = (uint32_t)(int32_t)(heading[i] * 4294967296.0f);
        float c = cos_turns(a), s = sin_turns(a);
        float turns = 1.0f / wavelength[i];
        float kx = turns * (g.dir_x * c - g.dir_y * s);
        float ky = turns * (g.dir_y * c + g.dir_x * s);
        g.amp[i] = amp[i];
        g.kx_word[i] = (int32_t)(kx * 4194304.0f);
        g.ky_word[i] = (int32_t)(ky * 4194304.0f);
        g.omega_word[i] = (uint32_t)(int32_t)(turns * c * speed * 65536.0f);
        g.phase0[i] = mix_u32(seed + (uint32_t)i * 0x9e3779b9u);
    }
    return g;
}

/* (along, across) gust in [-1, 1] at a ground position. */
MM_BIG SVec2 gust_at(const GustField& g, float x, float y, uint32_t tick) {
    uint32_t ix = (uint32_t)(int32_t)floorf(x * 1024.0f);
    uint32_t iy = (uint32_t)(int32_t)floorf(y * 1024.0f);
    float along = 0.0f, across = 0.0f;
    for (int i = 0; i < 4; ++i) {
        uint32_t ph = (uint32_t)g.kx_word[i] * ix + (uint32_t)g.ky_word[i] * iy -
                      g.omega_word[i] * tick + g.phase0[i];
        along += g.amp[i] * sin_turns(ph);
        across += g.amp[i] * cos_turns(ph + ph);
    }
    return {along, across};
}

/* 48 bytes. Frequency words are Hz * 65536. */
struct SwayInstance {
    SVec3    pos;
    float    height_m;
    float    compliance;  /* tip deflection per metre of height per (m/s)^2 */
    float    max_lean;    /* tip deflection limit as a fraction of height */
    float    crown_radius_m;
    float    shed_width_m; /* bluff width that sheds the vortices */
    uint32_t trunk_word;
    uint32_t branch_word;
    uint32_t flutter_word;
    uint32_t phase;
};

MM_BIG SwayInstance sway_tree(SVec3 pos, float height_m, float crown_radius_m, uint32_t instance_id) {
    uint32_t h = mix_u32(instance_id ^ 0x73a9u);
    uint32_t h1 = mix_u32(h + 0x9e3779b9u);
    uint32_t h2 = mix_u32(h1 + 0x9e3779b9u);
    float tall = saturate((height_m - 4.0f) * 0.03125f);
    SwayInstance s;
    s.pos = pos;
    s.height_m = height_m;
    s.compliance = 3.2e-4f + 2.4e-4f * hash_unit(h1);
    s.max_lean = 0.22f;
    s.crown_radius_m = crown_radius_m;
    s.shed_width_m = 0.30f + 0.5f * crown_radius_m;
    s.trunk_word = 32768u - (uint32_t)(tall * 12288.0f) - (h & 4095u);      /* 0.25-0.50 Hz */
    s.branch_word = 52429u + h1 % 61440u;                                   /* 0.80-1.74 Hz */
    s.flutter_word = 196608u + h2 % 311296u;                                /* 3.0-7.75 Hz */
    s.phase = h2;
    return s;
}

MM_BIG SwayInstance sway_shrub(SVec3 pos, float height_m, uint32_t instance_id) {
    SwayInstance s = sway_tree(pos, height_m, 0.5f * height_m, instance_id);
    s.compliance *= 6.0f;
    s.max_lean = 0.35f;
    s.trunk_word = 58982u + (s.phase & 32767u); /* 0.9-1.4 Hz */
    return s;
}

MM_BIG SwayInstance sway_grass(SVec3 pos, float height_m, uint32_t instance_id) {
    SwayInstance s = sway_tree(pos, height_m, 0.0f, instance_id);
    s.compliance *= 40.0f;
    s.max_lean = 0.70f;
    s.shed_width_m = 0.02f;
    s.trunk_word = 78643u + (s.phase & 65535u); /* 1.2-2.2 Hz */
    return s;
}

/* Which part of a plant moves: `rel` is the rest position from the base. */
struct SwayVertex {
    SVec3    rel;
    uint32_t branch_id;
    float    branch; /* 0 on the trunk .. 1 at the branch tip */
    float    leaf;   /* 0 on wood .. 1 at the leaf tip */
};

/* Horizontal deflection of the top of the stem. */
MM_BIG SVec2 sway_tip(const SwayInstance& s, const GustField& g, SVec2 wind, uint32_t tick) {
    float speed = sqrtf(wind.x * wind.x + wind.y * wind.y);
    float inv = 1.0f / fmaxf(speed, 1e-3f);
    float dx = wind.x * inv, dy = wind.y * inv;
    SVec2 gust = gust_at(g, s.pos.x, s.pos.y, tick);
    /* Crowns streamline: drag grows as U^2 in light air and as U in a gale. */
    float load = speed * speed / (1.0f + speed * 0.0833333333f);
    float raw = s.height_m * s.compliance * load;
    float reach = raw / (1.0f + raw / (s.max_lean * s.height_m));

    uint32_t ph = tick * s.trunk_word + (s.phase >> 3);
    float push = 1.0f + g.intensity * gust.x;
    float along = reach * (0.52f * push + 0.24f * sin_turns(ph) * (0.6f + 0.4f * push));

    /* Shedding at St = 0.2 locks onto the nearest of the stem's first harmonics. */
    float ratio = 0.2f * speed * 65536.0f / (s.shed_width_m * (float)s.trunk_word);
    float shed = 0.0f;
    for (uint32_t n = 1u; n <= 3u; ++n) {
        float off = (ratio / (float)n - 1.0f) * 3.0f;
        shed += sin_turns(ph * n + (s.phase << 7)) / ((float)n * (1.0f + off * off));
    }
    float across = reach * (0.13f * cos_turns(ph + (s.phase >> 5)) + 0.16f * g.intensity * gust.y + 0.15f * shed);
    return {dx * along - dy * across, dy * along + dx * across};
}

/* Displacement of one vertex: cantilever trunk, then branch, then leaf. */
MM_BIG SVec3 sway_displacement(const SwayInstance& s, const GustField& g, SVec2 wind,
                               const SwayVertex& v, uint32_t tick) {
    SVec2 tip = sway_tip(s, g, wind, tick);
    float speed = sqrtf(wind.x * wind.x + wind.y * wind.y);
    float inv = 1.0f / fmaxf(speed, 1e-3f);
    float dx = wind.x * inv, dy = wind.y * inv;
    float z = saturate(v.rel.z / s.height_m);
    float shape = 0.5f * z * z * (3.0f - z);
    float ox = tip.x * shape, oy = tip.y * shape;
    /* The stem keeps its length, so a tip-loaded cantilever drops 0.6 d^2 / z. */
    float oz = -0.6f * (ox * ox + oy * oy) / fmaxf(v.rel.z, 0.1f * s.height_m);

    if (v.branch > 0.0f) {
        uint32_t hb = hash_combine(s.phase, v.branch_id);
        uint32_t ph = tick * (s.branch_word + (hb & 4095u)) + hb;
        SVec2 gust = gust_at(g, s.pos.x + v.rel.x, s.pos.y + v.rel.y, tick);
        float a = s.crown_radius_m * 0.016f * speed / (1.0f + speed * 0.1f) *
                  (0.75f + 0.5f * g.intensity * gust.x) * v.branch * v.branch;
        float sn = sin_turns(ph), cs = cos_turns(ph + (hb >> 2));
        ox += a * (0.55f * sn * dx - 0.40f * cs * dy);
        oy += a * (0.55f * sn * dy + 0.40f * cs * dx);
        oz += a * 0.75f * cs;
        if (v.leaf > 0.0f) {
            /* 1.7 cycles per metre of phase spreads flutter without tearing a blade. */
            uint32_t qx = (uint32_t)(int32_t)floorf(v.rel.x * 1024.0f);
            uint32_t qy = (uint32_t)(int32_t)floorf(v.rel.y * 1024.0f);
            uint32_t qz = (uint32_t)(int32_t)floorf(v.rel.z * 1024.0f);
            uint32_t pl = tick * (s.flutter_word + (hb & 16383u)) + hb +
                          qx * 7130316u + qy * 6291456u + qz * 5452595u;
            float f = 0.010f * speed / (1.0f + speed * 0.15f) * v.leaf;
            ox += f * sin_turns(pl);
            oy += f * cos_turns(pl + 0x15555555u);
            oz += f * 0.8f * sin_turns(pl + pl);
        }
    }
    return {ox, oy, oz};
}

/* ============================================================================
 * Moving instances and ray time
 * ============================================================================ */

struct MQuat {
    float w, x, y, z;
};

MM_FN MQuat quat_mul(MQuat a, MQuat b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
MM_FN MQuat quat_normalize(MQuat q) {
    float inv = 1.0f / sqrtf(fmaxf(1e-20f, q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z));
    return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}
MM_FN SVec3 quat_rotate(MQuat q, SVec3 v) {
    SVec3 u{q.x, q.y, q.z};
    SVec3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

/* Shortest-arc slerp. The angle comes from the chord, which stays accurate for the
 * sub-degree rotations of a single frame where acos(dot) has no bits left. */
MM_BIG MQuat quat_slerp(MQuat a, MQuat b, float t) {
    float d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    float sg = d < 0.0f ? -1.0f : 1.0f;
    float ew = sg * b.w - a.w, ex = sg * b.x - a.x, ey = sg * b.y - a.y, ez = sg * b.z - a.z;
    float chord = sqrtf(ew * ew + ex * ex + ey * ey + ez * ez);
    float wa = 1.0f - t, wb = t;
    if (chord > 1e-4f) {
        float omega = 2.0f * asin_unit(fminf(1.0f, 0.5f * chord));
        float inv = 1.0f / sin_quarter(omega);
        wa = sin_quarter((1.0f - t) * omega) * inv;
        wb = sin_quarter(t * omega) * inv;
    }
    wb *= sg;
    return quat_normalize({wa * a.w + wb * b.w, wa * a.x + wb * b.x, wa * a.y + wb * b.y, wa * a.z + wb * b.z});
}

/* Rotation by the world-frame vector `r` (radians), |r| <= pi. */
MM_BIG MQuat quat_from_rotation(SVec3 r) {
    float half = 0.5f * length(r);
    float k = half > 1e-4f ? 0.5f * sin_quarter(half) / half : 0.5f;
    float c = sin_quarter(1.57079633f - half);
    return quat_normalize({c, r.x * k, r.y * k, r.z * k});
}

enum MotionKind : uint32_t {
    kMotionVehicle = 0u,
    kMotionPedestrian = 1u,
    kMotionSway = 2u /* whole plant leaning rigidly between its two poses */
};

/* 112 bytes. `0` is shutter open, `1` the end of the frame interval. */
struct MotionInstance {
    SVec3    pos0;
    uint32_t kind;
    MQuat    rot0;
    SVec3    pos1;
    uint32_t instance_id;
    MQuat    rot1;
    SVec3    lin_vel; /* world, m/s */
    uint32_t cycle_phase; /* wheel angle or stride phase at pos0, in turns */
    SVec3    ang_vel; /* world, rad/s */
    int32_t  cycle_word; /* turns per tick */
    float    dt_s;
    uint32_t dt_ticks;
    uint32_t tick0;
    float    size_m; /* wheel radius, or pedestrian leg length */
};

struct MotionPose {
    SVec3    pos;
    MQuat    rot;
    uint32_t cycle_phase;
    uint32_t tick;
};

MM_BIG void motion_project(MotionInstance& m) {
    /* Midpoint heading keeps a turning car on its arc. */
    SVec3 half = m.ang_vel * (0.5f * m.dt_s);
    SVec3 v = quat_rotate(quat_from_rotation(half), m.lin_vel);
    m.pos1 = m.pos0 + v * m.dt_s;
    m.rot1 = quat_normalize(quat_mul(quat_from_rotation(m.ang_vel * m.dt_s), m.rot0));
}

MM_BIG MotionInstance motion_vehicle(SVec3 pos, MQuat rot, SVec3 lin_vel, SVec3 ang_vel,
                                     float wheel_radius_m, float dt_s, uint32_t tick, uint32_t instance_id) {
    MotionInstance m;
    m.pos0 = pos;
    m.kind = kMotionVehicle;
    m.rot0 = rot;
    m.instance_id = instance_id;
    m.lin_vel = lin_vel;
    m.cycle_phase = mix_u32(instance_id);
    m.ang_vel = ang_vel;
    float forward = dot(quat_rotate(rot, SVec3{1.0f, 0.0f, 0.0f}), lin_vel);
    m.cycle_word = (int32_t)(forward / wheel_radius_m * 10430.378f);
    m.dt_s = dt_s;
    m.dt_ticks = (uint32_t)(dt_s * 65536.0f + 0.5f);
    m.tick0 = tick;
    m.size_m = wheel_radius_m;
    motion_project(m);
    return m;
}

MM_BIG MotionInstance motion_pedestrian(SVec3 pos, MQuat rot, SVec3 lin_vel, SVec3 ang_vel,
                                        float leg_m, float dt_s, uint32_t tick, uint32_t instance_id) {
    MotionInstance m = motion_vehicle(pos, rot, lin_vel, ang_vel, leg_m, dt_s, tick, instance_id);
    m.kind = kMotionPedestrian;
    /* A stride (two steps) lengthens with speed: 0.9 leg + 0.55 s * v. */
    float speed = length(lin_vel);
    m.cycle_word = (int32_t)(speed / (0.9f * leg_m + 0.55f * speed) * 65536.0f);
    return m;
}

/* Rotation that tilts +z onto the chord from the base to a deflected tip. */
MM_FN MQuat sway_lean(SVec2 tip, float height_m) {
    SVec3 a = normalize(SVec3{tip.x, tip.y, height_m});
    return quat_normalize({1.0f + a.z, -a.y, a.x, 0.0f});
}

/* A whole plant as a motion instance, for renderers that move instances rather than
 * vertices. */
MM_BIG MotionInstance motion_sway(const SwayInstance& s, const GustField& g, SVec2 wind,
                                  float dt_s, uint32_t tick, uint32_t instance_id) {
    MotionInstance m;
    m.pos0 = s.pos;
    m.kind = kMotionSway;
    m.pos1 = s.pos;
    m.instance_id = instance_id;
    m.lin_vel = {0.0f, 0.0f, 0.0f};
    m.cycle_phase = 0u;
    m.ang_vel = {0.0f, 0.0f, 0.0f};
    m.cycle_word = 0;
    m.dt_s = dt_s;
    m.dt_ticks = (uint32_t)(dt_s * 65536.0f + 0.5f);
    m.tick0 = tick;
    m.size_m = s.height_m;
    m.rot0 = sway_lean(sway_tip(s, g, wind, tick), s.height_m);
    m.rot1 = sway_lean(sway_tip(s, g, wind, tick + m.dt_ticks), s.height_m);
    return m;
}

/* Advance a vehicle or pedestrian by one frame interval. */
MM_BIG void motion_step(MotionInstance& m) {
    m.lin_vel = quat_rotate(quat_from_rotation(m.ang_vel * m.dt_s), m.lin_vel);
    m.pos0 = m.pos1;
    m.rot0 = m.rot1;
    m.cycle_phase += (uint32_t)m.cycle_word * m.dt_ticks;
    m.tick0 += m.dt_ticks;
    motion_project(m);
}

/* Pose at ray time t in [0, 1]. The tick feeds the sway, wave and flasher
 * evaluators, so everything in the frame samples the same instant. */
MM_BIG MotionPose motion_pose(const MotionInstance& m, float t_ray) {
    float t = saturate(t_ray);
    uint32_t sub = (uint32_t)(t * (float)m.dt_ticks);
    MotionPose p;
    p.pos = lerp(m.pos0, m.pos1, t);
    p.rot = quat_slerp(m.rot0, m.rot1, t);
    p.cycle_phase = m.cycle_phase + (uint32_t)m.cycle_word * sub;
    p.tick = m.tick0 + sub;
    return p;
}

/* Object to world at a ray time; the inverse takes a world ray to the instance. */
MM_FN SVec3 pose_point(const MotionPose& p, SVec3 local) { return p.pos + quat_rotate(p.rot, local); }
MM_FN SVec3 pose_inverse_dir(const MotionPose& p, SVec3 d) {
    return quat_rotate({p.rot.w, -p.rot.x, -p.rot.y, -p.rot.z}, d);
}
MM_FN SVec3 pose_inverse_point(const MotionPose& p, SVec3 world) { return pose_inverse_dir(p, world - p.pos); }

/* Bounds of the whole interval for a body of bounding radius `radius_m`. */
MM_FN void motion_bounds(const MotionInstance& m, float radius_m, SVec3& lo, SVec3& hi) {
    lo = vmin(m.pos0, m.pos1) - SVec3(radius_m);
    hi = vmax(m.pos0, m.pos1) + SVec3(radius_m);
}

/* Joint angles (radians) and body offsets (metres) of a walking figure. */
struct GaitPose {
    float hip_left;
    float hip_right;
    float knee_left;
    float knee_right;
    float shoulder_left;
    float shoulder_right;
    float bob_m;
    float lateral_m;
};

MM_BIG GaitPose gait_pose(uint32_t phase, float leg_m) {
    float s = sin_turns(phase), c = cos_turns(phase);
    GaitPose g;
    g.hip_left = 0.42f * s;
    g.hip_right = -0.42f * s;
    /* The knee folds while its leg swings forward. */
    g.knee_left = 0.08f + 0.90f * fmaxf(0.0f, c) * fmaxf(0.0f, c);
    g.knee_right = 0.08f + 0.90f * fmaxf(0.0f, -c) * fmaxf(0.0f, -c);
    g.shoulder_left = -0.34f * s;
    g.shoulder_right = 0.34f * s;
    /* Highest at mid-stance, when both legs pass, twice per stride. */
    g.bob_m = leg_m * 0.022f * cos_turns(phase + phase);
    g.lateral_m = leg_m * 0.020f * c;
    return g;
}

/* Global shutter: sample `index` of `spp`, jittered by u, over the exposure. */
MM_FN float global_shutter_time(uint32_t index, uint32_t spp, float u, float exposure_frac) {
    return saturate(((Rn((float)(index % spp)) + u) / (float)spp * exposure_frac).v);
}

/* Rolling shutter: each row starts later by its share of the readout. */
MM_FN float rolling_shutter_time(float row, float height, float readout_frac, float exposure_frac, float u) {
    return saturate((Rn(row) / height * readout_frac + Rn(exposure_frac) * u).v);
}

#undef MM_FN
#undef MM_BIG

static_assert(sizeof(ClearcoatPaint) == 80, "ClearcoatPaint matches Blood");
static_assert(sizeof(VehicleGrime) == 24, "VehicleGrime matches Blood");
static_assert(sizeof(LeafSite) == 32, "LeafSite matches Blood");
static_assert(sizeof(CausticWaves) == 256, "CausticWaves matches Blood");
static_assert(sizeof(GustField) == 96, "GustField matches Blood");
static_assert(sizeof(SwayInstance) == 48, "SwayInstance matches Blood");
static_assert(sizeof(MotionInstance) == 112, "MotionInstance matches Blood");

} // namespace micro_v2
} // namespace sierra_cuda
