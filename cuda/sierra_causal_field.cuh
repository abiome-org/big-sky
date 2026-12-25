#pragma once

/* ============================================================================
 * BigSky Causal History Field: C11 / CUDA consumer side
 *
 * Structs are byte-for-byte `physics.CausalFieldHeader` (32 B), `physics.CausalCell`
 * (64 B) and `physics.CausalSurface` (32 B). `bigsky_causal_sample` and
 * `bigsky_causal_apply` repeat the statements of `sample_causal_field` and
 * `apply_causal_weathering` in `pkg/physics/causal_weathering.blood` in the same
 * order, using only operations IEEE 754 rounds exactly (+ - * / sqrt, floor), so
 * both sides return the same bits. `-use_fast_math` and nvcc's default `-fmad=true`
 * give that up: results then agree to rounding error only.
 *
 * Layout: right-handed Z-up metres, north-up rows. Node (col, row) sits at
 * (origin_x + col * cell_m, origin_y - row * cell_m), so row 0 is the north edge,
 * matching `SierraDemGrid`, `SierraTerrainRaster` and `SierraTerrainEventField`.
 * ============================================================================ */

#include <math.h>
#include <stdint.h>

/* Clang fuses a * b + c by default, which changes the rounding. */
#ifdef __clang__
#pragma float_control(push)
#pragma clang fp contract(off)
#endif

#ifdef __CUDACC__
#define BIGSKY_CAUSAL_FN static __host__ __device__ __forceinline__
#else
#define BIGSKY_CAUSAL_FN static inline
#endif

/* Header flags */
#define BIGSKY_CAUSAL_HAS_HYDRO   1u
#define BIGSKY_CAUSAL_HAS_SOLAR   2u
#define BIGSKY_CAUSAL_HAS_TRAFFIC 4u

/* `mat_class` accepts the raw SIERRA_MAT_CLASS_* values 0..4 or these finer classes. */
#define BIGSKY_CAUSAL_SURFACE_SOIL       16u
#define BIGSKY_CAUSAL_SURFACE_ASPHALT    17u
#define BIGSKY_CAUSAL_SURFACE_MASONRY    18u
#define BIGSKY_CAUSAL_SURFACE_TIMBER     19u
#define BIGSKY_CAUSAL_SURFACE_ROOF       20u
#define BIGSKY_CAUSAL_SURFACE_GRASS      21u
#define BIGSKY_CAUSAL_SURFACE_ROAD_PAINT 22u

typedef struct BigskyCausalVec3 {
    float x, y, z;
} BigskyCausalVec3;

/* 32 bytes, matches physics.CausalFieldHeader */
typedef struct BigskyCausalFieldHeader {
    float    origin_x;
    float    origin_y;
    float    cell_m;
    uint32_t nx;
    uint32_t ny;
    float    min_z;
    float    max_z;
    uint32_t flags;
} BigskyCausalFieldHeader;

/* 64 bytes, matches physics.CausalCell */
typedef struct BigskyCausalCell {
    float soil_moisture;
    float flow_accum;
    float puddle_depth;
    float insolation_24h;
    float sky_occlusion;
    float moss_factor;
    float thermal_inertia_k;
    float road_wear;
    float oil_grime;
    float crack_density;
    float bed_change_m;
    float litter;
    float lane_offset_m;
    float lane_width_m;
    float lane_weight;
    float pole_y;
} BigskyCausalCell;

/* 32 bytes, matches physics.CausalSurface */
typedef struct BigskyCausalSurface {
    BigskyCausalVec3 albedo;
    float roughness;
    float nir;
    float coat_weight;
    float coat_roughness;
    float thermal_offset_k;
} BigskyCausalSurface;

/* ---------------------------------------------------------------------------
 * Scalar helpers
 * --------------------------------------------------------------------------- */

BIGSKY_CAUSAL_FN float bigsky_causal_sat(float x) {
    return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f;
}

BIGSKY_CAUSAL_FN float bigsky_causal_lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

BIGSKY_CAUSAL_FN float bigsky_causal_step(float e0, float e1, float x) {
    const float t = bigsky_causal_sat((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

BIGSKY_CAUSAL_FN float bigsky_causal_abs(float x) { return x < 0.0f ? -x : x; }
BIGSKY_CAUSAL_FN float bigsky_causal_max(float a, float b) { return a > b ? a : b; }

BIGSKY_CAUSAL_FN BigskyCausalVec3 bigsky_causal_mix3(BigskyCausalVec3 a, float x, float y, float z, float t) {
    BigskyCausalVec3 r;
    r.x = bigsky_causal_lerp(a.x, x, t);
    r.y = bigsky_causal_lerp(a.y, y, t);
    r.z = bigsky_causal_lerp(a.z, z, t);
    return r;
}

BIGSKY_CAUSAL_FN BigskyCausalVec3 bigsky_causal_scale3(BigskyCausalVec3 a, float s) {
    BigskyCausalVec3 r;
    r.x = a.x * s;
    r.y = a.y * s;
    r.z = a.z * s;
    return r;
}

BIGSKY_CAUSAL_FN uint32_t bigsky_causal_hash2(uint32_t x, uint32_t y) {
    uint32_t h = x * 0x8da6b343u + y * 0xd8163841u + 0x976ab375u;
    h = ((h >> 16) ^ h) * 0x45d9f3bu;
    h = ((h >> 16) ^ h) * 0x45d9f3bu;
    return (h >> 16) ^ h;
}

BIGSKY_CAUSAL_FN float bigsky_causal_corner(uint32_t x, uint32_t y) {
    return (float)(bigsky_causal_hash2(x, y) >> 8) * (1.0f / 16777216.0f);
}

/* Value noise in [0, 1). */
BIGSKY_CAUSAL_FN float bigsky_causal_noise(float px, float py) {
    const float bx = floorf(px);
    const float by = floorf(py);
    const uint32_t cx = (uint32_t)(int32_t)bx;
    const uint32_t cy = (uint32_t)(int32_t)by;
    const float fx = px - bx;
    const float fy = py - by;
    const float u = fx * fx * (3.0f - 2.0f * fx);
    const float v = fy * fy * (3.0f - 2.0f * fy);
    const float a = bigsky_causal_lerp(bigsky_causal_corner(cx, cy), bigsky_causal_corner(cx + 1u, cy), u);
    const float b = bigsky_causal_lerp(bigsky_causal_corner(cx, cy + 1u), bigsky_causal_corner(cx + 1u, cy + 1u), u);
    return bigsky_causal_lerp(a, b, v);
}

/* ---------------------------------------------------------------------------
 * Road detail finer than a field cell
 * --------------------------------------------------------------------------- */

/* Distance in metres from the nearest lane centre. */
BIGSKY_CAUSAL_FN float bigsky_causal_lane_distance(float lane_offset_m, float lane_width_m) {
    const float w = bigsky_causal_max(lane_width_m, 1.0f);
    return bigsky_causal_abs(lane_offset_m - w * floorf(lane_offset_m / w + 0.5f));
}

/* Tyre contact profile: 1 at 0.85 m either side of the lane centre. */
BIGSKY_CAUSAL_FN float bigsky_causal_wheel_track(float lane_distance_m) {
    return 1.0f - bigsky_causal_step(0.10f, 0.46f, bigsky_causal_abs(lane_distance_m - 0.85f));
}

/* Sump-drip strip midway between the two wheel paths. */
BIGSKY_CAUSAL_FN float bigsky_causal_oil_strip(float lane_distance_m) {
    return 1.0f - bigsky_causal_step(0.10f, 0.44f, lane_distance_m);
}

/* Tar-sealed alligator cracking: coverage of sealant along Voronoi cell edges. */
BIGSKY_CAUSAL_FN float bigsky_causal_alligator(float wx, float wy, float density) {
    if (density <= 0.0f) return 0.0f;
    const float patch = 0.7f * bigsky_causal_noise(wx * 0.31f + 17.3f, wy * 0.31f - 9.1f) +
                        0.3f * bigsky_causal_noise(wx * 1.1f, wy * 1.1f);
    const float zone = bigsky_causal_step(1.0f - density, 1.18f - density, patch);
    if (zone <= 0.0f) return 0.0f;
    const float qx = wx * 3.4f;
    const float qy = wy * 3.4f;
    const float bx = floorf(qx);
    const float by = floorf(qy);
    const uint32_t cx = (uint32_t)(int32_t)bx;
    const uint32_t cy = (uint32_t)(int32_t)by;
    const float fx = qx - bx;
    const float fy = qy - by;
    float best = 8.0f;
    float ax = 0.0f;
    float ay = 0.0f;
    int32_t hx = 0;
    int32_t hy = 0;
    for (int32_t j = -1; j <= 1; ++j) {
        for (int32_t i = -1; i <= 1; ++i) {
            const uint32_t h = bigsky_causal_hash2(cx + (uint32_t)i, cy + (uint32_t)j);
            const float dx = (float)i + (float)(h & 65535u) * (1.0f / 65536.0f) - fx;
            const float dy = (float)j + (float)(h >> 16) * (1.0f / 65536.0f) - fy;
            const float d = dx * dx + dy * dy;
            if (d < best) {
                best = d;
                ax = dx;
                ay = dy;
                hx = i;
                hy = j;
            }
        }
    }
    float edge = 8.0f;
    for (int32_t j = hy - 2; j <= hy + 2; ++j) {
        for (int32_t i = hx - 2; i <= hx + 2; ++i) {
            if (i != hx || j != hy) {
                const uint32_t h = bigsky_causal_hash2(cx + (uint32_t)i, cy + (uint32_t)j);
                const float dx = (float)i + (float)(h & 65535u) * (1.0f / 65536.0f) - fx;
                const float dy = (float)j + (float)(h >> 16) * (1.0f / 65536.0f) - fy;
                const float ex = dx - ax;
                const float ey = dy - ay;
                const float len = sqrtf(ex * ex + ey * ey);
                if (len > 1e-5f) {
                    const float d = (0.5f * (ax + dx) * ex + 0.5f * (ay + dy) * ey) / len;
                    if (d < edge) edge = d;
                }
            }
        }
    }
    const float metres = edge / 3.4f + 0.006f * bigsky_causal_noise(wx * 23.0f, wy * 23.0f);
    return zone * (1.0f - bigsky_causal_step(0.013f, 0.021f, metres));
}

/* ---------------------------------------------------------------------------
 * Classification and sampling
 * --------------------------------------------------------------------------- */

/* Causal surface class of a SierraMaterial from its id, mat_class, micro_detail and flags. */
BIGSKY_CAUSAL_FN uint32_t bigsky_causal_surface_class(uint32_t id, uint32_t mat_class, uint32_t micro, uint32_t flags) {
    if ((flags & 8u) != 0u) return BIGSKY_CAUSAL_SURFACE_ROAD_PAINT;
    if (id == 25u || id == 26u || (flags & 2u) != 0u) return BIGSKY_CAUSAL_SURFACE_GRASS;
    if (mat_class != 0u) return mat_class;
    if (micro == 14u) return BIGSKY_CAUSAL_SURFACE_ASPHALT;
    if (micro == 10u || micro == 11u) return BIGSKY_CAUSAL_SURFACE_SOIL;
    if (micro == 2u || micro == 16u || micro == 20u) return BIGSKY_CAUSAL_SURFACE_TIMBER;
    if (micro == 13u || micro == 15u || micro == 17u) return BIGSKY_CAUSAL_SURFACE_ROOF;
    if ((micro >= 4u && micro <= 7u) || micro == 18u || micro == 19u || micro == 22u) {
        return BIGSKY_CAUSAL_SURFACE_MASONRY;
    }
    return 0u;
}

BIGSKY_CAUSAL_FN BigskyCausalCell bigsky_causal_mix_cell(BigskyCausalCell a, BigskyCausalCell b, float t) {
    BigskyCausalCell r;
    r.soil_moisture = bigsky_causal_lerp(a.soil_moisture, b.soil_moisture, t);
    r.flow_accum = bigsky_causal_lerp(a.flow_accum, b.flow_accum, t);
    r.puddle_depth = bigsky_causal_lerp(a.puddle_depth, b.puddle_depth, t);
    r.insolation_24h = bigsky_causal_lerp(a.insolation_24h, b.insolation_24h, t);
    r.sky_occlusion = bigsky_causal_lerp(a.sky_occlusion, b.sky_occlusion, t);
    r.moss_factor = bigsky_causal_lerp(a.moss_factor, b.moss_factor, t);
    r.thermal_inertia_k = bigsky_causal_lerp(a.thermal_inertia_k, b.thermal_inertia_k, t);
    r.road_wear = bigsky_causal_lerp(a.road_wear, b.road_wear, t);
    r.oil_grime = bigsky_causal_lerp(a.oil_grime, b.oil_grime, t);
    r.crack_density = bigsky_causal_lerp(a.crack_density, b.crack_density, t);
    r.bed_change_m = bigsky_causal_lerp(a.bed_change_m, b.bed_change_m, t);
    r.litter = bigsky_causal_lerp(a.litter, b.litter, t);
    r.lane_offset_m = bigsky_causal_lerp(a.lane_offset_m, b.lane_offset_m, t);
    r.lane_width_m = bigsky_causal_lerp(a.lane_width_m, b.lane_width_m, t);
    r.lane_weight = bigsky_causal_lerp(a.lane_weight, b.lane_weight, t);
    r.pole_y = bigsky_causal_lerp(a.pole_y, b.pole_y, t);
    return r;
}

/* Bilinear sample at a world position, clamped to the field's edge. Needs nx, ny >= 2. */
BIGSKY_CAUSAL_FN BigskyCausalCell bigsky_causal_sample(const BigskyCausalFieldHeader* h,
                                                       const BigskyCausalCell* cells, float wx, float wy) {
    const float mx = (float)(h->nx - 1u);
    const float my = (float)(h->ny - 1u);
    float gx = (wx - h->origin_x) / h->cell_m;
    float gy = (h->origin_y - wy) / h->cell_m;
    gx = gx > 0.0f ? (gx < mx ? gx : mx) : 0.0f;
    gy = gy > 0.0f ? (gy < my ? gy : my) : 0.0f;
    uint32_t ix = (uint32_t)gx;
    uint32_t iy = (uint32_t)gy;
    if (ix > h->nx - 2u) ix = h->nx - 2u;
    if (iy > h->ny - 2u) iy = h->ny - 2u;
    const float fx = gx - (float)ix;
    const float fy = gy - (float)iy;
    const uint64_t i = (uint64_t)iy * (uint64_t)h->nx + (uint64_t)ix;
    const uint64_t s = i + (uint64_t)h->nx;
    return bigsky_causal_mix_cell(bigsky_causal_mix_cell(cells[i], cells[i + 1u], fx),
                                  bigsky_causal_mix_cell(cells[s], cells[s + 1u], fx), fy);
}

/* ---------------------------------------------------------------------------
 * Shading perturbation
 * --------------------------------------------------------------------------- */

BIGSKY_CAUSAL_FN BigskyCausalSurface bigsky_causal_apply(BigskyCausalVec3 base_albedo, float base_roughness,
                                                         float base_nir, uint32_t mat_class,
                                                         BigskyCausalVec3 n, BigskyCausalCell c,
                                                         float wx, float wy) {
    BigskyCausalSurface s;
    s.albedo = base_albedo;
    s.roughness = base_roughness;
    s.nir = base_nir;
    s.coat_weight = 0.0f;
    s.coat_roughness = 0.12f;
    s.thermal_offset_k = c.thermal_inertia_k;
    /* Metal, foliage, glass and water keep their own response. */
    if (mat_class >= 1u && mat_class <= 4u) return s;

    const float up = bigsky_causal_sat(n.z);
    const float poleward = n.y * c.pole_y;
    const float moist = bigsky_causal_sat(c.soil_moisture);
    const float sun = bigsky_causal_sat(c.insolation_24h);
    const float broad = bigsky_causal_noise(wx * 0.43f, wy * 0.43f);
    /* Two octaves on rotated lattices, so patch edges do not line up with the world axes. */
    const float fine = 0.6f * bigsky_causal_noise(4.1f * wx + 3.3f * wy, 4.1f * wy - 3.3f * wx) +
                       0.4f * bigsky_causal_noise(15.7f * wx - 9.2f * wy, 15.7f * wy + 9.2f * wx);
    const float lum = 0.2126f * s.albedo.x + 0.7152f * s.albedo.y + 0.0722f * s.albedo.z;

    float porosity = 0.6f;
    float moss_gain = 0.5f;

    if (mat_class == BIGSKY_CAUSAL_SURFACE_GRASS) {
        porosity = 0.3f;
        moss_gain = 0.0f;
        const float vigor = bigsky_causal_sat(0.9f * moist + 0.35f * bigsky_causal_sat(c.sky_occlusion) +
                                              0.25f * (1.0f - sun) + 0.24f * (broad - 0.5f));
        const float golden = 0.85f * (1.0f - bigsky_causal_step(0.22f, 0.52f, vigor)) *
                             bigsky_causal_step(0.45f, 0.85f, sun);
        const float lush = 0.7f * bigsky_causal_step(0.48f, 0.86f, vigor);
        s.albedo = bigsky_causal_mix3(s.albedo, 1.62f * lum, 1.16f * lum, 0.50f * lum, golden);
        s.albedo = bigsky_causal_mix3(s.albedo, 0.47f * lum, 1.09f * lum, 0.36f * lum, lush);
        s.nir = s.nir * (1.0f - 0.14f * golden + 0.06f * lush);
        s.roughness = s.roughness + 0.1f * golden;
    } else if (mat_class == BIGSKY_CAUSAL_SURFACE_TIMBER) {
        porosity = 0.8f;
        moss_gain = 0.55f;
        const float bleach = 0.75f * sun * bigsky_causal_sat(0.25f * up + 0.9f * bigsky_causal_sat(-poleward)) *
                             (0.7f + 0.3f * broad);
        s.albedo = bigsky_causal_mix3(s.albedo, 1.42f * lum, 1.36f * lum, 1.24f * lum, bleach);
        s.nir = s.nir * (1.0f - 0.1f * bleach);
        s.roughness = s.roughness + 0.08f * bleach;
    } else if (mat_class == BIGSKY_CAUSAL_SURFACE_SOIL) {
        porosity = 1.0f;
        moss_gain = 0.45f;
        const float rill = bigsky_causal_max(bigsky_causal_sat(-c.bed_change_m * 50.0f),
                                             0.6f * bigsky_causal_step(0.55f, 0.9f, c.flow_accum));
        const float bar = 0.8f * bigsky_causal_sat(c.bed_change_m * 50.0f) * bigsky_causal_step(0.35f, 0.65f, fine + 0.3f * broad);
        s.albedo = bigsky_causal_scale3(s.albedo, 1.0f - 0.26f * rill);
        s.nir = s.nir * (1.0f - 0.2f * rill);
        s.albedo = bigsky_causal_mix3(s.albedo, 0.185f, 0.162f, 0.134f, bar);
        s.nir = bigsky_causal_lerp(s.nir, 0.219f, bar);
    } else if (mat_class == BIGSKY_CAUSAL_SURFACE_ASPHALT || mat_class == BIGSKY_CAUSAL_SURFACE_ROAD_PAINT) {
        porosity = 0.75f;
        moss_gain = 0.18f;
        const float lane = bigsky_causal_sat(c.lane_weight);
        const float d = bigsky_causal_lane_distance(c.lane_offset_m, c.lane_width_m);
        const float wear = bigsky_causal_sat(c.road_wear * bigsky_causal_lerp(1.0f, 0.45f + 1.1f * bigsky_causal_wheel_track(d), lane));
        const float oil = bigsky_causal_sat((c.oil_grime - c.litter) *
                                            bigsky_causal_lerp(1.0f, 0.4f + 1.3f * bigsky_causal_oil_strip(d), lane));
        if (mat_class == BIGSKY_CAUSAL_SURFACE_ROAD_PAINT) {
            porosity = 0.3f;
            const float fade = 0.88f * bigsky_causal_sat(wear * (0.75f + 0.7f * fine));
            s.albedo = bigsky_causal_mix3(s.albedo, 0.062f, 0.061f, 0.059f, fade);
            s.nir = bigsky_causal_lerp(s.nir, 0.065f, fade);
            s.roughness = bigsky_causal_lerp(s.roughness, 0.86f, fade);
        } else {
            s.albedo = bigsky_causal_scale3(s.albedo, 1.0f + 0.1f * wear);
            s.nir = s.nir * (1.0f + 0.1f * wear);
            s.roughness = s.roughness - 0.26f * wear;
        }
        const float stain = 1.0f - 0.42f * oil * (0.7f + 0.6f * fine);
        s.albedo = bigsky_causal_scale3(s.albedo, stain);
        s.nir = s.nir * stain;
        s.roughness = s.roughness - 0.12f * oil;
        const float tar = 0.92f * bigsky_causal_alligator(wx, wy, bigsky_causal_sat(c.crack_density));
        s.albedo = bigsky_causal_mix3(s.albedo, 0.021f, 0.020f, 0.019f, tar);
        s.nir = bigsky_causal_lerp(s.nir, 0.022f, tar);
        s.roughness = bigsky_causal_lerp(s.roughness, 0.42f, tar);
    } else if (mat_class == BIGSKY_CAUSAL_SURFACE_ROOF) {
        moss_gain = 1.0f;
        const float streak = 1.0f - 0.45f * bigsky_causal_sat(c.oil_grime) * (0.75f + 0.5f * fine);
        s.albedo = bigsky_causal_scale3(s.albedo, streak);
        s.nir = s.nir * streak;
    } else if (mat_class == BIGSKY_CAUSAL_SURFACE_MASONRY) {
        porosity = 0.7f;
        moss_gain = 1.0f;
    }

    /* Blown leaves and grit lie on hard, upward-facing ground. */
    if (mat_class == BIGSKY_CAUSAL_SURFACE_ASPHALT || mat_class == BIGSKY_CAUSAL_SURFACE_ROAD_PAINT ||
        mat_class == BIGSKY_CAUSAL_SURFACE_MASONRY) {
        const float litter = bigsky_causal_sat(c.litter);
        const float drift = 0.9f * up * bigsky_causal_step(1.0f - litter, 1.25f - litter, 0.6f * fine + 0.4f * broad);
        s.albedo = bigsky_causal_mix3(s.albedo, 0.112f, 0.071f, 0.036f, drift);
        s.nir = bigsky_causal_lerp(s.nir, 0.205f, drift);
        s.roughness = bigsky_causal_lerp(s.roughness, 0.93f, drift);
    }

    /* Moss on the shaded, poleward side; a paler lichen fringe around each patch on hard surfaces. */
    const float moss = moss_gain * bigsky_causal_sat(c.moss_factor) *
                       bigsky_causal_sat(0.45f + 0.9f * poleward + 0.25f * up);
    if (moss > 0.0f) {
        const float growth = 0.45f * broad + 0.55f * fine;
        const float cover = bigsky_causal_step(1.0f - moss, 1.3f - moss, growth);
        const float halo = bigsky_causal_step(0.88f - moss, 1.1f - moss, growth) * bigsky_causal_sat(4.0f * moss);
        const float lichen = mat_class == BIGSKY_CAUSAL_SURFACE_SOIL ? 0.0f : 0.4f * bigsky_causal_sat(halo - cover);
        s.albedo = bigsky_causal_mix3(s.albedo, 0.155f, 0.163f, 0.118f, lichen);
        s.nir = bigsky_causal_lerp(s.nir, 0.29f, lichen);
        s.albedo = bigsky_causal_mix3(s.albedo, 0.064f, 0.083f, 0.029f, 0.88f * cover);
        s.nir = bigsky_causal_lerp(s.nir, 0.355f, 0.88f * cover);
        s.roughness = bigsky_causal_lerp(s.roughness, 0.95f, 0.88f * cover);
    }

    /* Pore water darkens; free water fills the surface and mirrors the sky. */
    const float level = bigsky_causal_step(0.9f, 0.97f, n.z);
    const float puddle = level * bigsky_causal_step(0.002f, 0.008f, c.puddle_depth);
    const float shore = 0.8f * level * bigsky_causal_sat(c.puddle_depth * 500.0f);
    const float soaked = bigsky_causal_step(0.35f, 0.95f, moist) * bigsky_causal_lerp(0.35f, 1.0f, up);
    const float wet = bigsky_causal_max(soaked, bigsky_causal_max(shore, puddle));
    s.albedo = bigsky_causal_scale3(s.albedo, 1.0f - 0.55f * porosity * wet);
    s.nir = s.nir * (1.0f - 0.62f * porosity * wet);
    s.roughness = bigsky_causal_lerp(s.roughness, 0.15f, 0.85f * wet * wet);
    s.roughness = bigsky_causal_lerp(s.roughness, 0.08f, puddle);
    s.coat_weight = puddle;
    s.coat_roughness = bigsky_causal_lerp(0.12f, 0.02f, puddle);

    s.albedo.x = bigsky_causal_sat(s.albedo.x);
    s.albedo.y = bigsky_causal_sat(s.albedo.y);
    s.albedo.z = bigsky_causal_sat(s.albedo.z);
    s.nir = bigsky_causal_sat(s.nir);
    s.roughness = s.roughness > 0.08f ? (s.roughness < 1.0f ? s.roughness : 1.0f) : 0.08f;
    return s;
}

#ifdef __clang__
#pragma float_control(pop)
#endif
