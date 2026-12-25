/* Standalone checks and benchmark for the wave-optics camera on the GPU.
 *
 *   nvcc -O3 -arch=sm_86 -use_fast_math -Icuda -c cuda/bigsky_cuda_optics_v3.cu -o optics.o
 *   cc -std=c11 -O2 -Wall -Wextra -Icuda -c cuda/test_wave_optics.c -o test.o
 *   nvcc optics.o test.o -lm -o test_wave_optics
 */
#include "sierra_wave_optics.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (!(cond)) {                                            \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                         \
            fputc('\n', stderr);                                  \
            return 1;                                             \
        }                                                         \
    } while (0)

static void* xalloc(size_t bytes) {
    void* p = calloc(1, bytes);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static double band_sum(const float* rgb, size_t n, int band) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += rgb[3 * i + (size_t)band];
    return acc;
}

/* ============================================================================
 * Parity with Blood: the scene and table of `pkg/optics/wave_optics_tests.blood`
 * ============================================================================ */

#define SCENE_W 97u
#define SCENE_H 61u

static const uint32_t PROBE_X[8] = {0, 96, 30, 33, 48, 13, 70, 81};
static const uint32_t PROBE_Y[8] = {0, 60, 20, 22, 30, 41, 45, 9};

/* Per preset, per probe: detected R, G, B, NIR. */
static const float PROBES[128] = {
    0.44956505f, 0.38944176f, 0.37222052f, 0.4580246f,
    0.03988077f, 0.07462539f, 0.021753147f, 0.297293f,
    3.4128273f, 3.0188537f, 0.889462f, 3.3125207f,
    0.06888497f, 0.13776994f, 0.0447148f, 0.5172415f,
    0.014502098f, 0.016919114f, 0.035046738f, 0.01933613f,
    0.24404307f, 0.50953734f, 0.8483727f, 0.54866266f,
    2.0076342f, 1.9867874f, 0.8483727f, 1.7027881f,
    0.028399942f, 0.064050935f, 0.029004196f, 0.12810187f,
    0.50999045f, 0.4664842f, 0.42056084f, 0.53295213f,
    0.11239126f, 0.18731876f, 0.17281666f, 0.43868846f,
    8.774978f, 11.494122f, 19.79899f, 7.9072695f,
    0.100306176f, 0.1619401f, 0.1172253f, 0.5148245f,
    0.049548835f, 0.070093475f, 0.14381248f, 0.025378672f,
    0.24170163f, 0.36496946f, 0.6066711f, 0.6090881f,
    0.7069773f, 0.54745424f, 1.324525f, 0.88221097f,
    0.064050935f, 0.11118275f, 0.0592169f, 0.37584603f,
    0.65134346f, 0.6145634f, 0.6184202f, 0.63182026f,
    0.12393449f, 0.20409793f, 0.19189626f, 0.48045743f,
    1.724554f, 2.226326f, 3.871689f, 2.1435409f,
    0.17263277f, 0.22483154f, 0.3336592f, 0.1699131f,
    0.09581477f, 0.111403055f, 0.1469289f, 0.10005103f,
    0.79561067f, 1.026443f, 1.4021838f, 0.4730121f,
    1.7809483f, 2.236639f, 3.9649026f, 1.9514797f,
    0.15272826f, 0.20217036f, 0.23268318f, 0.30450583f,
    0.2659205f, 0.21757135f, 0.17612916f, 0.27282754f,
    0.024174592f, 0.04403229f, 0.013814053f, 0.16922213f,
    0.17267564f, 1.0356222f, 2.5769682f, 0.5283875f,
    0.079430796f, 0.14159404f, 0.051802695f, 0.49039885f,
    0.017267564f, 0.017267564f, 0.037988644f, 0.024174592f,
    0.037988644f, 0.10015188f, 0.52148044f, 0.3211767f,
    0.079430796f, 0.85992473f, 4.406035f, 0.13814051f,
    0.0034535131f, 0.021584455f, 0.020721078f, 0.010360539f,
};

static void scene(uint32_t w, uint32_t h, float* rgb, float* nir, float* depth) {
    static const float R[4] = {0.75f, 0.0125f, 0.0625f, 3.5f};
    static const float G[4] = {0.6875f, 0.015625f, 0.125f, 4.5f};
    static const float B[4] = {0.625f, 0.03125f, 0.03125f, 7.0f};
    static const float N[4] = {0.75f, 0.0125f, 0.5f, 1.5f};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t k = (x / 9u + y / 7u) % 4u;
            uint32_t u = x * 374761393u + y * 668265263u;
            u = (u ^ (u >> 13)) * 1274126177u;
            u ^= u >> 16;
            float gain = 0.75f + 0.5f * ((float)(u & 1023u) / 1024.0f);
            if ((x == 30u && y == 20u) || (x == 70u && y == 44u)) gain = 900.0f;
            size_t i = (size_t)y * w + x;
            rgb[3 * i + 0] = R[k] * gain;
            rgb[3 * i + 1] = G[k] * gain;
            rgb[3 * i + 2] = B[k] * gain;
            nir[i] = N[k] * gain;
            depth[i] = k == 3u ? 0.0f : 40.0f * (float)(y + 1u);
        }
    }
}

static const char* const PRESET_NAME[4] = {
    "StreetDSLR", "ObliqueAerial", "OrbitalWorldView3", "DroneRollingShutter"};

static int test_blood_parity(void) {
    const size_t n = SCENE_W * SCENE_H;
    float* rgb = xalloc(n * 3 * sizeof(float));
    float* nir = xalloc(n * sizeof(float));
    float* depth = xalloc(n * sizeof(float));
    float* out = xalloc(n * 3 * sizeof(float));
    float* out_nir = xalloc(n * sizeof(float));
    scene(SCENE_W, SCENE_H, rgb, nir, depth);
    for (uint32_t k = 0; k < 4u; ++k) {
        BigskyWaveOpticsParams p;
        CHECK(bigsky_wave_optics_preset(k, SCENE_W, SCENE_H, &p) == 0, "preset %u", k);
        p.exposure_ev = -0.5f;
        p.path_rgb[0] = 0.01f;
        p.path_rgb[1] = 0.015f;
        p.path_rgb[2] = 0.025f;
        p.path_nir = 0.005f;
        int32_t rc = bigsky_cuda_apply_wave_optics(&p, rgb, nir, depth, out, out_nir, NULL, NULL);
        CHECK(rc == 0, "%s returned %d", PRESET_NAME[k], rc);
        float step = p.full_scale / (float)((1u << p.bit_depth) - 1u) * exp2f(0.5f);
        float worst = 0.0f;
        for (int i = 0; i < 8; ++i) {
            size_t at = (size_t)PROBE_Y[i] * SCENE_W + PROBE_X[i];
            for (int b = 0; b < 4; ++b) {
                float got = b < 3 ? out[3 * at + (size_t)b] : out_nir[at];
                float want = PROBES[(k * 8u + (uint32_t)i) * 4u + (uint32_t)b];
                float err = fabsf(got - want);
                worst = fmaxf(worst, err);
                CHECK(err <= 1.01f * step + 1e-4f * want, "%s probe %d band %d: GPU %.8g, Blood %.8g",
                      PRESET_NAME[k], i, b, got, want);
            }
        }
        printf("  %-20s 32 probes, worst |GPU - Blood| = %.2g (ADC step %.2g)\n",
               PRESET_NAME[k], worst, step);
    }
    free(rgb); free(nir); free(depth); free(out); free(out_nir);
    return 0;
}

/* ============================================================================
 * Physics
 * ============================================================================ */

static int test_neutral_identity(void) {
    enum { W = 23, H = 17, N = W * H };
    float in[3 * N], out[3 * N];
    uint8_t srgb[3 * N];
    for (int i = 0; i < 3 * N; ++i) in[i] = 0.0005f * (float)(i * (i % 7));
    BigskyWaveOpticsParams p;
    bigsky_wave_optics_neutral(W, H, &p);
    CHECK(bigsky_cuda_apply_wave_optics(&p, in, NULL, NULL, out, NULL, srgb, NULL) == 0, "neutral run");
    CHECK(memcmp(in, out, sizeof(in)) == 0, "neutral camera changed the radiance");

    /* A blown highlight goes to white; middle grey lands on the AgX
     * pivot, 0.18^(1/2.4) = 0.49 of the display signal. */
    const float grey[6] = {0.18f, 0.18f, 0.18f, 500.0f, 480.0f, 5.0f};
    bigsky_wave_optics_neutral(2, 1, &p);
    CHECK(bigsky_cuda_apply_wave_optics(&p, grey, NULL, NULL, NULL, NULL, srgb, NULL) == 0, "grey run");
    CHECK(srgb[0] >= 122 && srgb[0] <= 130 && srgb[0] == srgb[1], "18%% grey encodes to %u", srgb[0]);
    CHECK(srgb[3] >= 250 && srgb[5] >= 245, "yellow glint clips to %u %u %u", srgb[3], srgb[4], srgb[5]);
    return 0;
}

static int test_energy_conservation(void) {
    static const uint32_t SIZES[5][2] = {{97, 61}, {128, 72}, {33, 2}, {1280, 720}, {1919, 1079}};
    for (int s = 0; s < 5; ++s) {
        uint32_t w = SIZES[s][0], h = SIZES[s][1];
        size_t n = (size_t)w * h;
        float* in = xalloc(n * 3 * sizeof(float));
        float* out = xalloc(n * 3 * sizeof(float));
        for (size_t i = 0; i < 3 * n; ++i) in[i] = 0.05f;
        for (int b = 0; b < 3; ++b) {
            in[3 * (n - 1) + (size_t)b] = 4000.0f;
            in[3 * (w / 3u) + (size_t)b] = 700.0f;
            in[3 * ((size_t)(h / 2u) * w + w / 2u) + (size_t)b] = 5000.0f;
        }
        BigskyWaveOpticsParams p;
        bigsky_wave_optics_neutral(w, h, &p);
        p.veil_strength = 0.2f;
        p.veil_halfwidth_um = 60.0f;
        p.halation_radius_um = 25.0f;
        p.halation_rgb[0] = 0.2f;
        p.halation_rgb[1] = 0.1f;
        p.halation_rgb[2] = 0.05f;
        p.tau_aerosol = 0.4f;
        p.adjacency_radius_m = 12.0f;
        CHECK(bigsky_cuda_apply_wave_optics(&p, in, NULL, NULL, out, NULL, NULL, NULL) == 0, "scatter run");
        double worst = 0.0;
        for (int b = 0; b < 3; ++b) {
            worst = fmax(worst, fabs(band_sum(out, n, b) / band_sum(in, n, b) - 1.0));
        }
        CHECK(worst < 5e-6, "%ux%u scatter changes flux by %.2g", w, h, worst);
        CHECK(out[3 * (n - 1)] < 3000.0f, "scatter did not move the corner light");
        printf("  %4ux%-4u adjacency + veil + halation: flux error %.1e\n", w, h, worst);
        free(in); free(out);
    }

    /* Starburst from a central glint, all of whose spikes stay in the frame. */
    enum { W = 512, H = 512, N = W * H };
    float* in = xalloc(3 * N * sizeof(float));
    float* out = xalloc(3 * N * sizeof(float));
    for (int i = 0; i < 3 * N; ++i) in[i] = 0.1f;
    for (int y = 255; y < 257; ++y)
        for (int x = 255; x < 257; ++x)
            for (int b = 0; b < 3; ++b) in[3 * (y * W + x) + b] = 5000.0f;
    BigskyWaveOpticsParams p;
    bigsky_wave_optics_neutral(W, H, &p);
    p.blade_count = 7u;
    p.f_number = 4.0f;
    p.pixel_pitch_um = 24.0f;
    p.starburst_strength = 0.05f;
    CHECK(bigsky_cuda_apply_wave_optics(&p, in, NULL, NULL, out, NULL, NULL, NULL) == 0, "starburst run");
    double err = fabs(band_sum(out, N, 0) / band_sum(in, N, 0) - 1.0);
    CHECK(err < 1e-4, "starburst changes flux by %.2g", err);
    /* 7 blades give 14 spikes: count rising half-maximum crossings on a ring. */
    float ring[720];
    float peak = 0.0f;
    for (int i = 0; i < 720; ++i) {
        double a = 6.283185307179586 * i / 720.0;
        double x = 255.5 + 44.0 * cos(a), y = 255.5 + 44.0 * sin(a);
        int x0 = (int)x, y0 = (int)y;
        double tx = x - x0, ty = y - y0;
        const float* q = &out[3 * (y0 * W + x0)];
        ring[i] = (float)((q[0] * (1 - tx) + q[3] * tx) * (1 - ty) +
                          (q[3 * W] * (1 - tx) + q[3 * W + 3] * tx) * ty) - 0.1f;
        peak = fmaxf(peak, ring[i]);
    }
    int spikes = 0;
    for (int i = 0; i < 720; ++i) spikes += ring[i] < 0.5f * peak && ring[(i + 1) % 720] >= 0.5f * peak;
    CHECK(spikes == 14, "7 blades show %d spikes", spikes);
    printf("  7-blade starburst: %d spikes, flux error %.1e\n", spikes, err);
    free(in); free(out);
    return 0;
}

static int test_photon_transfer(void) {
    enum { W = 512, H = 512, N = W * H };
    float* in = xalloc(3 * N * sizeof(float));
    float* out = xalloc(3 * N * sizeof(float));
    BigskyWaveOpticsParams p;
    bigsky_wave_optics_neutral(W, H, &p);
    p.full_scale = 10.0f;
    p.full_well_e = 20000.0f;
    p.read_noise_e = 6.0f;
    p.dark_current_e = 4.0f;
    static const float LEVEL[3] = {0.02f, 0.2f, 2.0f};
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 3 * N; ++i) in[i] = LEVEL[k];
        CHECK(bigsky_cuda_apply_wave_optics(&p, in, NULL, NULL, out, NULL, NULL, NULL) == 0, "noise run");
        double mean = band_sum(out, N, 1) / N, var = 0.0;
        for (int i = 0; i < N; ++i) var += (out[3 * i + 1] - mean) * (out[3 * i + 1] - mean);
        double sd = sqrt(var / N) * 2000.0;
        double want = sqrt(LEVEL[k] * 2000.0 + 4.0 + 36.0);
        CHECK(fabs(mean / LEVEL[k] - 1.0) < 0.01, "level %g has mean %g", LEVEL[k], mean);
        CHECK(fabs(sd / want - 1.0) < 0.02, "level %g: noise %.2f e-, theory %.2f e-", LEVEL[k], sd, want);
        printf("  %6.0f e-: noise %.2f e-, theory %.2f e-\n", LEVEL[k] * 2000.0, sd, want);
    }
    free(in); free(out);
    return 0;
}

static int test_arguments(void) {
    float px[3] = {1.0f, 1.0f, 1.0f}, out[3];
    BigskyWaveOpticsParams p;
    CHECK(bigsky_wave_optics_preset(4u, 1, 1, &p) == -1, "unknown preset accepted");
    for (uint32_t k = 0; k < 4u; ++k) {
        CHECK(bigsky_wave_optics_preset(k, 1, 1, &p) == 0, "preset %u", k);
        CHECK(bigsky_cuda_apply_wave_optics(&p, px, NULL, NULL, out, NULL, NULL, NULL) == 0, "1x1 frame");
        CHECK(out[0] >= 0.0f && out[0] < 20.0f, "1x1 frame gives %g", out[0]);
    }
    CHECK(bigsky_cuda_apply_wave_optics(NULL, px, NULL, NULL, out, NULL, NULL, NULL) == -1, "NULL params");
    CHECK(bigsky_cuda_apply_wave_optics(&p, NULL, NULL, NULL, out, NULL, NULL, NULL) == -1, "NULL radiance");
    p.width = 0u;
    CHECK(bigsky_cuda_apply_wave_optics(&p, px, NULL, NULL, out, NULL, NULL, NULL) == -1, "empty frame");
    return 0;
}

/* ============================================================================
 * Benchmark
 * ============================================================================ */

static int compare_float(const void* a, const void* b) {
    float x = *(const float*)a, y = *(const float*)b;
    return (x > y) - (x < y);
}

/* Budgets are checked on the fastest run, which other work on the GPU does not slow down. */
static int time_ms(const BigskyWaveOpticsParams* p, const float* rgb, const float* nir,
                   const float* depth, uint8_t* srgb, float* fastest, float* median)
{
    enum { WARMUP = 5, RUNS = 41 };
    float ms[RUNS];
    for (int i = -WARMUP; i < RUNS; ++i) {
        float t = 0.0f;
        int32_t rc = bigsky_cuda_apply_wave_optics(p, rgb, nir, depth, NULL, NULL, srgb, &t);
        CHECK(rc == 0, "benchmark returned %d", rc);
        if (i >= 0) ms[i] = t;
    }
    qsort(ms, RUNS, sizeof(float), compare_float);
    *fastest = ms[0];
    *median = ms[RUNS / 2];
    return 0;
}

static int benchmark(uint32_t w, uint32_t h, float budget_ms) {
    size_t n = (size_t)w * h;
    float* rgb = xalloc(n * 3 * sizeof(float));
    float* nir = xalloc(n * sizeof(float));
    float* depth = xalloc(n * sizeof(float));
    uint8_t* srgb = xalloc(n * 3);
    scene(w, h, rgb, nir, depth);
    float fastest, median;
    for (uint32_t k = 0; k < 4u; ++k) {
        BigskyWaveOpticsParams p;
        bigsky_wave_optics_preset(k, w, h, &p);
        if (time_ms(&p, rgb, nir, depth, srgb, &fastest, &median)) return 1;
        printf("  %4ux%-4u %-20s fastest %.2f ms, median %.2f ms\n", w, h, PRESET_NAME[k], fastest, median);
        CHECK(fastest < budget_ms, "over the %.1f ms budget", budget_ms);
    }

    /* Veil, halation, and the 18-spike worst case, over a bare pack + encode. */
    BigskyWaveOpticsParams p;
    bigsky_wave_optics_preset(BIGSKY_WAVE_PRESET_STREET_DSLR, w, h, &p);
    BigskyWaveOpticsParams glare;
    bigsky_wave_optics_neutral(w, h, &glare);
    float bare;
    if (time_ms(&glare, rgb, nir, depth, srgb, &bare, &median)) return 1;
    glare.pixel_pitch_um = p.pixel_pitch_um;
    glare.f_number = p.f_number;
    glare.blade_count = 9u;
    glare.veil_strength = p.veil_strength;
    glare.veil_halfwidth_um = p.veil_halfwidth_um;
    glare.halation_radius_um = p.halation_radius_um;
    memcpy(glare.halation_rgb, p.halation_rgb, sizeof(p.halation_rgb));
    glare.starburst_strength = p.starburst_strength;
    if (time_ms(&glare, rgb, nir, depth, srgb, &fastest, &median)) return 1;
    printf("  %4ux%-4u glare + 9-blade spikes: %.2f ms\n", w, h, fastest - bare);
    CHECK(fastest - bare < 0.4f * budget_ms, "glare is over its share of the budget");
    free(rgb); free(nir); free(depth); free(srgb);
    return 0;
}

int main(void) {
    struct { const char* name; int (*run)(void); } tests[] = {
        {"arguments", test_arguments},
        {"neutral camera", test_neutral_identity},
        {"parity with Blood", test_blood_parity},
        {"energy conservation", test_energy_conservation},
        {"photon transfer", test_photon_transfer},
    };
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
        printf("%s\n", tests[i].name);
        if (tests[i].run()) return 1;
    }
    printf("GPU time, without host transfers\n");
    if (benchmark(1280u, 720u, 5.0f) || benchmark(1920u, 1080u, 11.25f)) return 1;
    printf("all wave-optics checks passed\n");
    return 0;
}
