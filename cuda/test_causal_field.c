/* Standalone check of cuda/sierra_causal_field.cuh: ABI, sampling, shading invariants, and
 * bit-for-bit agreement with pkg/physics/causal_weathering.blood.
 *
 *   cc -std=c11 -O3 -Wall -Wextra -Werror -Icuda cuda/test_causal_field.c -lm
 */
#include "sierra_causal_field.cuh"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* The parity inputs are computed here, so they need the header's unfused rounding too. */
#ifdef __clang__
#pragma clang fp contract(off)
#endif

_Static_assert(sizeof(BigskyCausalFieldHeader) == 32, "CausalFieldHeader is 32 bytes");
_Static_assert(offsetof(BigskyCausalFieldHeader, cell_m) == 8, "cell_m offset");
_Static_assert(offsetof(BigskyCausalFieldHeader, nx) == 12, "nx offset");
_Static_assert(offsetof(BigskyCausalFieldHeader, min_z) == 20, "min_z offset");
_Static_assert(offsetof(BigskyCausalFieldHeader, flags) == 28, "flags offset");
_Static_assert(sizeof(BigskyCausalCell) == 64, "CausalCell is 64 bytes");
_Static_assert(offsetof(BigskyCausalCell, puddle_depth) == 8, "puddle_depth offset");
_Static_assert(offsetof(BigskyCausalCell, thermal_inertia_k) == 24, "thermal_inertia_k offset");
_Static_assert(offsetof(BigskyCausalCell, crack_density) == 36, "crack_density offset");
_Static_assert(offsetof(BigskyCausalCell, lane_offset_m) == 48, "lane_offset_m offset");
_Static_assert(offsetof(BigskyCausalCell, pole_y) == 60, "pole_y offset");
_Static_assert(sizeof(BigskyCausalSurface) == 32, "CausalSurface is 32 bytes");
_Static_assert(offsetof(BigskyCausalSurface, roughness) == 12, "roughness offset");
_Static_assert(offsetof(BigskyCausalSurface, thermal_offset_k) == 28, "thermal_offset_k offset");

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

/* Hash asserted by `causal_shading_bits_match_cuda_header` in
 * pkg/physics/causal_weathering_tests.blood over the same field and samples. */
static const uint64_t kParityHash = 12978793193146186817ull;

static const BigskyCausalVec3 kUp = {0.0f, 0.0f, 1.0f};
static const BigskyCausalVec3 kGrey = {0.2f, 0.19f, 0.16f};

static int near_f(float a, float b, float tol) { return fabsf(a - b) <= tol; }

static uint64_t hash_floats(uint64_t h, const void* data, size_t bytes) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < bytes; i += 4) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        h = (h ^ (uint64_t)w) * 0x100000001b3ull;
    }
    return h;
}

static void parity_field(BigskyCausalFieldHeader* h, BigskyCausalCell cells[63]) {
    const BigskyCausalFieldHeader header = {-5.25f, 4.5f, 1.5f, 9u, 7u, 0.0f, 1.0f, 7u};
    *h = header;
    for (uint32_t i = 0; i < 63u; ++i) {
        float v[15];
        for (uint32_t j = 0; j < 15u; ++j) v[j] = (float)((i * 37u + j * 53u + i * j * 11u) % 97u) / 96.0f;
        BigskyCausalCell c;
        c.soil_moisture = v[0];
        c.flow_accum = v[1];
        c.puddle_depth = 0.02f * v[2] - 0.01f;
        c.insolation_24h = v[3];
        c.sky_occlusion = v[4];
        c.moss_factor = v[5];
        c.thermal_inertia_k = 40.0f * v[6] - 8.0f;
        c.road_wear = v[7];
        c.oil_grime = v[8];
        c.crack_density = v[9];
        c.bed_change_m = 0.1f * v[10] - 0.05f;
        c.litter = v[11] * v[8];
        c.lane_offset_m = 8.0f * v[12] - 4.0f;
        c.lane_width_m = 2.5f + v[13];
        c.lane_weight = v[14];
        c.pole_y = i % 2u == 0u ? 1.0f : -1.0f;
        cells[i] = c;
    }
}

static int test_bits_match_blood(void) {
    static const BigskyCausalVec3 normals[5] = {
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.6f, 0.8f}, {0.0f, -0.6f, 0.8f}, {-0.8f, 0.6f, 0.0f}, {0.28f, 0.0f, 0.96f}};
    static const uint32_t classes[8] = {0u, 16u, 17u, 18u, 19u, 20u, 21u, 22u};
    BigskyCausalFieldHeader header;
    BigskyCausalCell cells[63];
    parity_field(&header, cells);
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t q = 0; q < 8192u; ++q) {
        const float wx = -8.0f + 0.137f * (float)(q % 128u);
        const float wy = 7.0f - 0.219f * (float)(q / 128u);
        const BigskyCausalCell c = bigsky_causal_sample(&header, cells, wx, wy);
        h = hash_floats(h, &c, sizeof c);
        const float tone = (float)(q % 61u) / 60.0f;
        const BigskyCausalVec3 base = {0.6f * tone, 0.5f * tone, 0.4f * tone};
        const BigskyCausalSurface s = bigsky_causal_apply(base, 0.3f + 0.7f * tone, 0.5f * tone, classes[q % 8u],
                                                          normals[(q / 8u) % 5u], c, wx, wy);
        const float out[8] = {s.albedo.x, s.albedo.y, s.albedo.z, s.roughness,
                              s.nir, s.coat_weight, s.coat_roughness, s.thermal_offset_k};
        CHECK(s.albedo.x >= 0.0f && s.albedo.x <= 1.0f && s.nir >= 0.0f && s.nir <= 1.0f, "reflectance in [0, 1]");
        CHECK(s.roughness >= 0.08f && s.roughness <= 1.0f, "roughness in [0.08, 1]");
        h = hash_floats(h, out, sizeof out);
    }
    if (h != kParityHash) {
        fprintf(stderr, "[FAIL] parity hash %llu, Blood has %llu\n", (unsigned long long)h,
                (unsigned long long)kParityHash);
        return 1;
    }
    printf("[PASS] 8192 samples match Blood bit for bit\n");
    return 0;
}

static int test_sampling(void) {
    const BigskyCausalFieldHeader h = {10.0f, 22.0f, 2.0f, 2u, 2u, 0.0f, 0.0f, 0u};
    BigskyCausalCell cells[4];
    memset(cells, 0, sizeof cells);
    for (int i = 0; i < 4; ++i) {
        cells[i].soil_moisture = (float)i;
        cells[i].pole_y = 1.0f;
    }
    CHECK(bigsky_causal_sample(&h, cells, 10.0f, 22.0f).soil_moisture == 0.0f, "north-west node");
    CHECK(bigsky_causal_sample(&h, cells, 12.0f, 22.0f).soil_moisture == 1.0f, "north-east node");
    CHECK(bigsky_causal_sample(&h, cells, 10.0f, 20.0f).soil_moisture == 2.0f, "south-west node");
    CHECK(bigsky_causal_sample(&h, cells, 11.0f, 21.0f).soil_moisture == 1.5f, "centre is the mean");
    CHECK(bigsky_causal_sample(&h, cells, 500.0f, -500.0f).soil_moisture == 3.0f, "clamps past the edge");
    CHECK(bigsky_causal_sample(&h, cells, 11.3f, 20.9f).pole_y == 1.0f, "constants survive interpolation");
    printf("[PASS] bilinear sampling\n");
    return 0;
}

static int test_shading(void) {
    BigskyCausalCell none;
    memset(&none, 0, sizeof none);
    none.pole_y = 1.0f;
    BigskyCausalCell soaked = none;
    soaked.soil_moisture = 1.0f;
    BigskyCausalCell flooded = none;
    flooded.puddle_depth = 0.02f;
    BigskyCausalCell shallow = none;
    shallow.puddle_depth = 0.002f;
    const BigskyCausalVec3 wall = {1.0f, 0.0f, 0.0f};

    for (uint32_t cls = BIGSKY_CAUSAL_SURFACE_SOIL; cls <= BIGSKY_CAUSAL_SURFACE_ROAD_PAINT; ++cls) {
        const BigskyCausalSurface dry = bigsky_causal_apply(kGrey, 0.85f, 0.2f, cls, kUp, none, 4.2f, 1.0f);
        CHECK(near_f(dry.albedo.x, kGrey.x, 1e-6f) && near_f(dry.roughness, 0.85f, 1e-6f), "no history, no change");
        CHECK(dry.coat_weight == 0.0f, "dry ground has no water film");
        const BigskyCausalSurface wet = bigsky_causal_apply(kGrey, 0.85f, 0.2f, cls, kUp, soaked, 4.2f, 1.0f);
        CHECK(wet.roughness < 0.3f && wet.nir < dry.nir, "wet ground is smoother and darker in NIR");
        const BigskyCausalSurface pool = bigsky_causal_apply(kGrey, 0.85f, 0.2f, cls, kUp, flooded, 4.2f, 1.0f);
        CHECK(pool.coat_weight == 1.0f && near_f(pool.coat_roughness, 0.02f, 1e-6f), "a puddle is a mirror");
        CHECK(near_f(pool.roughness, 0.08f, 1e-6f), "puddle bed roughness");
        CHECK(bigsky_causal_apply(kGrey, 0.85f, 0.2f, cls, kUp, shallow, 4.2f, 1.0f).coat_weight == 0.0f,
              "2 mm of water is not a mirror yet");
        CHECK(bigsky_causal_apply(kGrey, 0.85f, 0.2f, cls, wall, flooded, 4.2f, 1.0f).coat_weight == 0.0f,
              "no puddle on a wall");
    }
    const BigskyCausalSurface mud =
        bigsky_causal_apply(kGrey, 0.85f, 0.2f, BIGSKY_CAUSAL_SURFACE_SOIL, kUp, soaked, 4.2f, 1.0f);
    CHECK(near_f(mud.albedo.x, 0.45f * kGrey.x, 1e-5f), "saturated soil keeps 45% of its albedo");

    for (uint32_t raw = 1u; raw <= 4u; ++raw) {
        const BigskyCausalSurface s = bigsky_causal_apply(kGrey, 0.03f, 0.2f, raw, kUp, flooded, 4.2f, 1.0f);
        CHECK(s.albedo.x == kGrey.x && s.roughness == 0.03f && s.coat_weight == 0.0f,
              "metal, foliage, glass and water pass through");
    }

    CHECK(bigsky_causal_wheel_track(0.85f) == 1.0f && bigsky_causal_wheel_track(0.0f) == 0.0f, "wheel path at 0.85 m");
    CHECK(bigsky_causal_oil_strip(0.0f) == 1.0f && bigsky_causal_oil_strip(0.85f) == 0.0f, "drips between the wheels");
    CHECK(near_f(bigsky_causal_lane_distance(3.6f + 0.85f, 3.6f), 0.85f, 1e-5f), "lanes repeat across the road");
    CHECK(bigsky_causal_alligator(3.0f, 5.0f, 0.0f) == 0.0f, "sound pavement has no cracks");
    printf("[PASS] shading invariants\n");
    return 0;
}

int main(void) {
    if (test_sampling() != 0) return 1;
    if (test_shading() != 0) return 1;
    if (test_bits_match_blood() != 0) return 1;
    printf("=== CAUSAL FIELD HEADER VERIFIED ===\n");
    return 0;
}
