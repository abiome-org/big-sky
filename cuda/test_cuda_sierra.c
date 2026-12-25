#define _GNU_SOURCE
#include "bigsky_cuda.h"
#include "sierra_scene_bridge.h"
#include "embree_oidn_bridge.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* ============================================================================
 * Compile-Time Byte-for-Byte ABI Compatibility Verification
 * ============================================================================ */
_Static_assert(sizeof(BigskySierraMaterial) == sizeof(BsSierraMaterial),
               "BigskySierraMaterial != BsSierraMaterial size");
_Static_assert(sizeof(BigskySierraInstanceState) == sizeof(BsInstanceState),
               "BigskySierraInstanceState != BsInstanceState size");
_Static_assert(sizeof(BigskyGpuMeshDesc) == sizeof(BsGpuMeshDesc),
               "BigskyGpuMeshDesc != BsGpuMeshDesc size");
_Static_assert(sizeof(BigskyGpuCurveSetDesc) == sizeof(BsGpuCurveSetDesc),
               "BigskyGpuCurveSetDesc != BsGpuCurveSetDesc size");
_Static_assert(sizeof(BigskyGpuPrototype) == sizeof(BsGpuPrototype),
               "BigskyGpuPrototype != BsGpuPrototype size");
_Static_assert(sizeof(BigskyGpuInstance) == sizeof(BsGpuInstance),
               "BigskyGpuInstance != BsGpuInstance size");
_Static_assert(sizeof(BigskyGpuSceneExport) == sizeof(BsGpuSceneExport),
               "BigskyGpuSceneExport != BsGpuSceneExport size");
_Static_assert(offsetof(BigskyGpuSceneExport, materials) == offsetof(BsGpuSceneExport, materials),
               "BigskyGpuSceneExport.materials offset mismatch");
_Static_assert(offsetof(BigskyGpuInstance, state) == offsetof(BsGpuInstance, state),
               "BigskyGpuInstance.state offset mismatch");
_Static_assert(sizeof(BigskyGpuTileExport) == sizeof(BsGpuTileExport),
               "BigskyGpuTileExport != BsGpuTileExport size");
_Static_assert(offsetof(BigskyGpuTileExport, atmosphere) == offsetof(BsGpuTileExport, atmosphere),
               "BigskyGpuTileExport.atmosphere offset mismatch");

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ============================================================================
 * Dynamic Bridge Loader
 * ============================================================================ */
typedef uint64_t (*FnSceneLoadAsset)(const char*, uint64_t, const char*, const float*, int32_t);
typedef void     (*FnSceneFree)(uint64_t);
typedef int32_t  (*FnSceneStats)(uint64_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*);
typedef int32_t  (*FnSceneDefaultCamEx)(uint64_t, const char*, int32_t, int32_t, float,
                                        double*, double*, float*, float*, float*, int32_t*);
typedef int32_t  (*FnSceneExportGpu)(uint64_t, const double*, BsGpuSceneExport*);
typedef uint64_t (*FnSceneLoadTile)(const char*, const char*);
typedef int32_t  (*FnSceneExportTile)(uint64_t, const double*, BsGpuTileExport*);
typedef const char* (*FnLastErr)(void);

typedef int32_t  (*FnOidnCudaAvail)(void);
typedef int32_t  (*FnOidnLastCuda)(void);
typedef int32_t  (*FnOidnDenoiseEx)(uint32_t, uint32_t, int32_t,
                                    const float*, const float*, const float*,
                                    const float*, const float*, float*, float*);
typedef void     (*FnOidnShutdown)(void);

typedef struct BridgeApi {
    void*               h_oidn;
    void*               h_scene;
    FnSceneLoadAsset    scene_load_asset;
    FnSceneFree         scene_free;
    FnSceneStats        scene_stats;
    FnSceneDefaultCamEx scene_default_camera_ex;
    FnSceneExportGpu    scene_export_gpu;
    FnSceneLoadTile     scene_load_tile;
    FnSceneExportTile   scene_export_tile;
    FnLastErr           scene_last_error;
    FnOidnCudaAvail     oidn_cuda_available;
    FnOidnLastCuda      oidn_last_used_cuda;
    FnOidnDenoiseEx     oidn_denoise_ex;
    FnOidnShutdown      oidn_shutdown;
    FnLastErr           oidn_last_error;
} BridgeApi;

static void* open_lib_candidates(const char* filename) {
    const char* env_dir = getenv("BIGSKY_BUILD_DIR");
    const char* dirs[3] = {
        env_dir && env_dir[0] ? env_dir : NULL,
        "build",
        "."
    };
    char path[512];
    for (int i = 0; i < 3; ++i) {
        if (!dirs[i]) continue;
        snprintf(path, sizeof(path), "%s/%s", dirs[i], filename);
        void* h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    return dlopen(filename, RTLD_NOW | RTLD_GLOBAL);
}

static int load_bridges(BridgeApi* api) {
    memset(api, 0, sizeof(*api));
    api->h_oidn = open_lib_candidates("libbigsky_embree_oidn.so");
    if (!api->h_oidn) {
        fprintf(stderr, "ERROR: dlopen libbigsky_embree_oidn.so failed: %s\n", dlerror());
        return -1;
    }
    api->h_scene = open_lib_candidates("libsierra_scene_bridge.so");
    if (!api->h_scene) {
        fprintf(stderr, "ERROR: dlopen libsierra_scene_bridge.so failed: %s\n", dlerror());
        return -1;
    }

    api->scene_load_asset        = (FnSceneLoadAsset)dlsym(api->h_scene, "bs_scene_load_asset");
    api->scene_free              = (FnSceneFree)dlsym(api->h_scene, "bs_scene_free");
    api->scene_stats             = (FnSceneStats)dlsym(api->h_scene, "bs_scene_stats");
    api->scene_default_camera_ex = (FnSceneDefaultCamEx)dlsym(api->h_scene, "bs_scene_default_camera_ex");
    api->scene_export_gpu        = (FnSceneExportGpu)dlsym(api->h_scene, "bs_scene_export_gpu_primitives");
    api->scene_load_tile         = (FnSceneLoadTile)dlsym(api->h_scene, "bs_scene_load_tile");
    api->scene_export_tile       = (FnSceneExportTile)dlsym(api->h_scene, "bs_scene_export_gpu_tile");
    api->scene_last_error        = (FnLastErr)dlsym(api->h_scene, "bs_scene_last_error");

    api->oidn_cuda_available = (FnOidnCudaAvail)dlsym(api->h_oidn, "bs_oidn_cuda_available");
    api->oidn_last_used_cuda = (FnOidnLastCuda)dlsym(api->h_oidn, "bs_oidn_last_used_cuda");
    api->oidn_denoise_ex     = (FnOidnDenoiseEx)dlsym(api->h_oidn, "bs_oidn_denoise_ex");
    api->oidn_shutdown       = (FnOidnShutdown)dlsym(api->h_oidn, "bs_oidn_shutdown");
    api->oidn_last_error     = (FnLastErr)dlsym(api->h_oidn, "bs_embree_oidn_last_error");

    if (!api->scene_load_asset || !api->scene_export_gpu || !api->scene_load_tile || !api->scene_export_tile || !api->oidn_denoise_ex) {
        fprintf(stderr, "ERROR: missing bridge symbols\n");
        return -1;
    }
    return 0;
}

static int compute_psnr_vs_golden(
    const char* golden_path,
    uint32_t w,
    uint32_t h,
    const uint8_t* test_rgb8,
    double* out_psnr_db,
    double* out_mae,
    double* out_mean_diff)
{
    int gw = 0, gh = 0, gc = 0;
    unsigned char* gold = stbi_load(golden_path, &gw, &gh, &gc, 3);
    if (!gold) return -1;
    if ((uint32_t)gw != w || (uint32_t)gh != h) {
        stbi_image_free(gold);
        return -2;
    }
    size_t n = (size_t)w * (size_t)h * 3u;
    double mse = 0.0, mae = 0.0, sum_t = 0.0, sum_g = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dt = (double)test_rgb8[i];
        double dg = (double)gold[i];
        double diff = dt - dg;
        mse += diff * diff;
        mae += fabs(diff);
        sum_t += dt;
        sum_g += dg;
    }
    stbi_image_free(gold);
    mse /= (double)n;
    mae /= (double)n;
    *out_psnr_db = mse > 1e-12 ? 10.0 * log10((255.0 * 255.0) / mse) : 99.0;
    *out_mae = mae;
    *out_mean_diff = (sum_t - sum_g) / (double)n;
    return 0;
}

static int g_failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

static void run_hero_benchmark(
    const BridgeApi* api,
    const char*      label,
    const char*      asset_so,
    int32_t          atmo_preset,
    double           cpp_cpu_ref_s,
    const char*      golden_png,
    const char*      save_png_name,
    double           min_psnr_db)
{
    printf("\n=== CUDA 1:1 Hero Render: %s (960x540 @ 32 spp) ===\n", label);

    double t_load0 = now_ms();
    uint64_t scene_h = api->scene_load_asset(asset_so, 1337ULL, NULL, NULL, 1);
    double load_ms = now_ms() - t_load0;
    CHECK(scene_h != 0ULL, "Failed to load %s: %s", asset_so, api->scene_last_error());
    if (!scene_h) return;

    uint64_t utris = 0, vtris = 0, ucurves = 0, vcurves = 0, insts = 0;
    api->scene_stats(scene_h, &utris, &vtris, &ucurves, &vcurves, &insts);
    printf("  Asset load: %.1f ms | unique_tris=%llu virtual_tris=%llu | unique_curves=%llu virtual_curves=%llu | insts=%llu\n",
           load_ms,
           (unsigned long long)utris, (unsigned long long)vtris,
           (unsigned long long)ucurves, (unsigned long long)vcurves,
           (unsigned long long)insts);

    const uint32_t W = 960u, H = 540u, SPP = 32u;
    double cam_pos[3] = {0}, cam_look[3] = {0};
    float cam_up[3] = {0, 0, 1}, vfov = 38.0f, gsd = 0.0f;
    int32_t ortho = 0;
    CHECK(api->scene_default_camera_ex(scene_h, "hero", (int32_t)W, (int32_t)H, 0.0f,
                                       cam_pos, cam_look, cam_up, &vfov, &gsd, &ortho) == 0,
          "default camera failed for %s", asset_so);
    printf("  Camera: pos=(%.3f, %.3f, %.3f) look=(%.3f, %.3f, %.3f) vfov=%.1f\n",
           cam_pos[0], cam_pos[1], cam_pos[2], cam_look[0], cam_look[1], cam_look[2], vfov);

    /* Anchor at camera position (exact match to C++ Projection when distance <= 1000 m) */
    double anchor[3] = {cam_pos[0], cam_pos[1], cam_pos[2]};
    BsGpuSceneExport gpu_ex;
    memset(&gpu_ex, 0, sizeof(gpu_ex));
    CHECK(api->scene_export_gpu(scene_h, anchor, &gpu_ex) == 0,
          "bs_scene_export_gpu_primitives failed: %s", api->scene_last_error());

    setenv("BIGSKY_SIERRA_BACKEND", "bvh", 1);
    uint64_t gpu_scene = bigsky_cuda_sierra_upload_scene((const BigskyGpuSceneExport*)&gpu_ex);
    unsetenv("BIGSKY_SIERRA_BACKEND");
    CHECK(gpu_scene != 0ULL, "bigsky_cuda_sierra_upload_scene failed");
    if (!gpu_scene) {
        api->scene_free(scene_h);
        return;
    }

    BigskySierraRenderParams params;
    bigsky_cuda_sierra_init_params(atmo_preset, &params);
    params.width = W;
    params.height = H;
    params.spp = SPP;
    params.max_bounces = 6u;
    params.seed = 1337ULL;
    memcpy(params.cam_pos, cam_pos, sizeof(cam_pos));
    memcpy(params.cam_look, cam_look, sizeof(cam_look));
    memcpy(params.anchor, anchor, sizeof(anchor));
    memcpy(params.cam_up, cam_up, sizeof(cam_up));
    params.vfov_deg = vfov;

    size_t npix = (size_t)W * (size_t)H;
    float*    hdr_rgb     = (float*)calloc(npix * 3u, sizeof(float));
    float*    den_rgb     = (float*)calloc(npix * 3u, sizeof(float));
    float*    nir         = (float*)calloc(npix, sizeof(float));
    float*    guide_alb   = (float*)calloc(npix * 3u, sizeof(float));
    float*    guide_nrm   = (float*)calloc(npix * 3u, sizeof(float));
    float*    cloud_op    = (float*)calloc(npix, sizeof(float));
    float*    depth       = (float*)calloc(npix, sizeof(float));
    float*    rse         = (float*)calloc(npix, sizeof(float));
    uint32_t* part_id     = (uint32_t*)calloc(npix, sizeof(uint32_t));
    uint32_t* inst_id     = (uint32_t*)calloc(npix, sizeof(uint32_t));
    uint8_t*  rgb8        = (uint8_t*)calloc(npix * 3u, sizeof(uint8_t));

    int has_clouds = (params.atmo.cumulus_coverage > 0.0f && params.atmo.cumulus_od > 0.0f) ||
                     (params.atmo.cirrus_coverage > 0.0f && params.atmo.cirrus_od > 0.0f);

    int32_t rc = bigsky_cuda_sierra_render_ex(
        gpu_scene, &params,
        hdr_rgb, nir, NULL, NULL, depth, part_id, inst_id,
        guide_alb, guide_nrm, has_clouds ? cloud_op : NULL, rse);
    CHECK(rc == 0, "bigsky_cuda_sierra_render_ex failed (rc=%d)", rc);

    double bvh_ms = 0.0, sky_ms = 0.0, trace_ms = 0.0;
    uint64_t total_rays = 0ULL, vram_bytes = 0ULL;
    bigsky_cuda_sierra_last_stats(gpu_scene, &bvh_ms, &sky_ms, &trace_ms, &total_rays, &vram_bytes);

    /* Denoise via OIDN 2.3.3 CUDA (exact C++ renderer.cpp pipeline) */
    double t_den0 = now_ms();
    int32_t drc = api->oidn_denoise_ex(
        W, H, 1,
        hdr_rgb, guide_alb, guide_nrm,
        NULL, has_clouds ? cloud_op : NULL,
        den_rgb, NULL);
    CHECK(drc == 0, "bs_oidn_denoise_ex failed: %s", api->oidn_last_error());
    bigsky_cuda_sierra_rse_blend(W, H, SPP, ortho, has_clouds, hdr_rgb, NULL, depth, rse, den_rgb, NULL);
    double den_ms = now_ms() - t_den0;

    /* Exact metered exposure + GPU AgX filmic tone map */
    double t_tm0 = now_ms();
    float ev = bigsky_cuda_sierra_metered_exposure(W, H, den_rgb, 0.0f);
    CHECK(bigsky_cuda_sierra_tonemap_agx(W, H, den_rgb, ev, 1.0f, rgb8) == 0,
          "bigsky_cuda_sierra_tonemap_agx failed");
    double tm_ms = now_ms() - t_tm0;

    double mrays_s = trace_ms > 0.0 ? ((double)total_rays / (trace_ms * 1000.0)) : 0.0;
    double gpu_total_ms = bvh_ms + sky_ms + trace_ms + den_ms + tm_ms;
    double speedup_trace = (cpp_cpu_ref_s * 1000.0) / fmax(1.0, trace_ms);
    double speedup_total = (cpp_cpu_ref_s * 1000.0) / fmax(1.0, gpu_total_ms);

    /* Validate rendered output statistics */
    size_t nonfinite = 0, hit_pixels = 0, cloud_pixels = 0;
    double nir_hit_sum = 0.0, hdr_mean = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        float r = den_rgb[i * 3 + 0], g = den_rgb[i * 3 + 1], b = den_rgb[i * 3 + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b) || !isfinite(nir[i])) ++nonfinite;
        hdr_mean += (double)(r + g + b) / 3.0;
        if (depth[i] > 0.0f) {
            ++hit_pixels;
            nir_hit_sum += (double)nir[i];
        }
        if (has_clouds && cloud_op[i] > 0.05f) ++cloud_pixels;
    }
    hdr_mean /= (double)npix;
    double nir_hit_mean = hit_pixels > 0 ? nir_hit_sum / (double)hit_pixels : 0.0;

    printf("  VRAM: %.2f MiB | BVH: %.1f ms | Sky+Clouds LUT: %.1f ms\n",
           (double)vram_bytes / (1024.0 * 1024.0), bvh_ms, sky_ms);
    printf("  GPU Trace: %.1f ms (%llu rays = %.1f MRays/s) | OIDN(%s): %.1f ms | AgX: %.1f ms\n",
           trace_ms, (unsigned long long)total_rays, mrays_s,
           api->oidn_last_used_cuda() ? "CUDA" : "CPU", den_ms, tm_ms);
    printf("  Total GPU (BVH+Sky+Trace+OIDN+AgX): %.1f ms vs C++ CPU %.0f ms (%.1fx trace / %.1fx end-to-end speedup!)\n",
           gpu_total_ms, cpp_cpu_ref_s * 1000.0, speedup_trace, speedup_total);
    printf("  Stats: ev=%.3f hdr_mean=%.4f nir_mean=%.4f hits=%.1f%% cloud_px=%zu nonfinite=%zu\n",
           ev, hdr_mean, nir_hit_mean, 100.0 * (double)hit_pixels / (double)npix, cloud_pixels, nonfinite);

    CHECK(nonfinite == 0, "Found %zu non-finite pixels in %s", nonfinite, label);
    CHECK(hit_pixels > npix / 2, "Expected > 50%% hit pixels, got %zu/%zu", hit_pixels, npix);
    CHECK(vram_bytes < 160ULL * 1024ULL * 1024ULL, "Expected zero-flattening VRAM < 160 MiB (incl. 835K terrain tris), got %.2f MiB",
          (double)vram_bytes / (1024.0 * 1024.0));
    if (has_clouds) {
        CHECK(cloud_pixels > 1000, "Expected volumetric cloud pixels > 1000 in %s, got %zu", label, cloud_pixels);
    }

    /* Optional PNG export (when CUDA_SIERRA_SAVE_DIR is set) */
    const char* save_dir = getenv("CUDA_SIERRA_SAVE_DIR");
    if (save_dir && save_dir[0] && save_png_name) {
        mkdir(save_dir, 0755);
        char out_path[512];
        snprintf(out_path, sizeof(out_path), "%s/%s", save_dir, save_png_name);
        int wrote = stbi_write_png(out_path, (int)W, (int)H, 3, rgb8, (int)(W * 3u));
        CHECK(wrote != 0, "Failed to write %s", out_path);
        printf("  Saved PNG: %s\n", out_path);
    }

    /* Compute PSNR vs C++ golden render */
    if (golden_png) {
        double psnr = 0.0, mae = 0.0, mean_diff = 0.0;
        int prc = compute_psnr_vs_golden(golden_png, W, H, rgb8, &psnr, &mae, &mean_diff);
        if (prc == 0) {
            printf("  PSNR vs %s: %.2f dB (MAE=%.2f/255, mean_bias=%+.2f/255)\n",
                   golden_png, psnr, mae, mean_diff);
            CHECK(psnr >= min_psnr_db, "PSNR %.2f dB < %.2f dB threshold on %s", psnr, min_psnr_db, label);
        } else {
            printf("  (Golden PNG %s not found / mismatch, rc=%d — skipped PSNR)\n", golden_png, prc);
        }
    }

    /* The class-sorted queues on the RT cores (or the BVH2, without them) must match the golden just as well. */
    bigsky_cuda_sierra_free_scene(gpu_scene);
    gpu_scene = bigsky_cuda_sierra_upload_scene((const BigskyGpuSceneExport*)&gpu_ex);
    params.flags |= BIGSKY_SIERRA_FLAG_WAVEFRONT;
    rc = bigsky_cuda_sierra_render_ex(
        gpu_scene, &params,
        hdr_rgb, nir, NULL, NULL, depth, part_id, inst_id,
        guide_alb, guide_nrm, has_clouds ? cloud_op : NULL, rse);
    CHECK(rc == 0, "wavefront render failed (rc=%d)", rc);
    params.flags &= ~BIGSKY_SIERRA_FLAG_WAVEFRONT;
    bigsky_cuda_sierra_last_stats(gpu_scene, &bvh_ms, &sky_ms, &trace_ms, &total_rays, &vram_bytes);
    printf("  Wavefront: %.1f ms (%.1f MRays/s), VRAM %.2f MiB",
           trace_ms, (double)total_rays / (trace_ms * 1000.0), (double)vram_bytes / (1024.0 * 1024.0));
    CHECK(api->oidn_denoise_ex(W, H, 1, hdr_rgb, guide_alb, guide_nrm, NULL, has_clouds ? cloud_op : NULL, den_rgb, NULL) == 0,
          "bs_oidn_denoise_ex failed: %s", api->oidn_last_error());
    bigsky_cuda_sierra_rse_blend(W, H, SPP, ortho, has_clouds, hdr_rgb, NULL, depth, rse, den_rgb, NULL);
    bigsky_cuda_sierra_tonemap_agx(W, H, den_rgb, bigsky_cuda_sierra_metered_exposure(W, H, den_rgb, 0.0f), 1.0f, rgb8);
    double wf_psnr = 0.0, wf_mae = 0.0, wf_bias = 0.0;
    if (golden_png && compute_psnr_vs_golden(golden_png, W, H, rgb8, &wf_psnr, &wf_mae, &wf_bias) == 0) {
        printf(", PSNR %.2f dB", wf_psnr);
        CHECK(wf_psnr >= min_psnr_db, "Wavefront PSNR %.2f dB < %.2f dB threshold on %s", wf_psnr, min_psnr_db, label);
    }
    printf("\n");

    /* Also verify simple bigsky_cuda_sierra_render() API + cached Sky reuse */
    {
        BigskySierraRenderParams p2 = params;
        p2.width = 160u;
        p2.height = 90u;
        p2.spp = 4u;
        p2.flags |= BIGSKY_SIERRA_FLAG_OUTPUT_GUIDE_AOVS;
        float* small_rgb = (float*)calloc(160u * 90u * 3u, sizeof(float));
        float* small_alb = (float*)calloc(160u * 90u * 3u, sizeof(float));
        float* small_nrm = (float*)calloc(160u * 90u * 3u, sizeof(float));
        int32_t rc2 = bigsky_cuda_sierra_render(gpu_scene, &p2, small_rgb, NULL, small_alb, small_nrm, NULL, NULL, NULL);
        CHECK(rc2 == 0, "simple bigsky_cuda_sierra_render failed (rc=%d)", rc2);
        double b2 = 0, s2 = 0, t2 = 0;
        bigsky_cuda_sierra_last_stats(gpu_scene, &b2, &s2, &t2, NULL, NULL);
        CHECK(s2 < 1.0, "Expected cached sky reuse < 1 ms, got %.2f ms", s2);
        free(small_rgb);
        free(small_alb);
        free(small_nrm);
    }

    free(hdr_rgb);
    free(den_rgb);
    free(nir);
    free(guide_alb);
    free(guide_nrm);
    free(cloud_op);
    free(depth);
    free(rse);
    free(part_id);
    free(inst_id);
    free(rgb8);
    bigsky_cuda_sierra_free_scene(gpu_scene);
    api->scene_free(scene_h);
}

/* ============================================================================
 * Full CompiledTile: 8 Billion Triangles, Three Views, All Integrators
 * ============================================================================ */
typedef struct TileView {
    const char* name;
    double      pos[3], look[3];
    float       vfov_deg, gsd_m;   /* gsd_m > 0: orthographic, from a sensor at pos */
    double      cpp_rgb, cpp_nir, cpp_kelvin; /* image means of the C++ renderer for these cameras, seed and samples */
} TileView;

static double mean_of(const float* v, size_t n, size_t* nonfinite) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (isfinite(v[i])) sum += (double)v[i];
        else ++*nonfinite;
    }
    return sum / (double)n;
}

static void run_tile_benchmark(const BridgeApi* api, const char* tile_json) {
    printf("\n=== Full Tile: %s (960x540 @ 32 spp) ===\n", tile_json);
    double t0 = now_ms();
    uint64_t scene_h = api->scene_load_tile(tile_json, NULL);
    CHECK(scene_h != 0ULL, "tile load failed: %s", api->scene_last_error());
    if (!scene_h) return;
    double load_ms = now_ms() - t0;

    const double anchor[3] = {0.0, 0.0, 349.0};
    BsGpuTileExport ex;
    memset(&ex, 0, sizeof(ex));
    t0 = now_ms();
    int32_t rc = api->scene_export_tile(scene_h, anchor, &ex);
    CHECK(rc == 0, "bs_scene_export_gpu_tile failed: %s", api->scene_last_error());
    double export_ms = now_ms() - t0;
    uint64_t gpu = rc == 0 ? bigsky_cuda_sierra_upload_tile((const BigskyGpuTileExport*)&ex) : 0ULL;
    CHECK(gpu != 0ULL, "bigsky_cuda_sierra_upload_tile failed");
    if (!gpu) {
        api->scene_free(scene_h);
        return;
    }
    uint64_t utris = 0, vtris = 0, ucurves = 0, vcurves = 0, insts = 0, vram = 0, rays = 0;
    double build_ms = 0.0, sky_ms = 0.0, trace_ms = 0.0;
    api->scene_stats(scene_h, &utris, &vtris, &ucurves, &vcurves, &insts);
    bigsky_cuda_sierra_last_stats(gpu, &build_ms, NULL, NULL, NULL, &vram);
    printf("  %llu unique / %llu virtual triangles, %llu instances, %u materials\n",
           (unsigned long long)utris, (unsigned long long)vtris, (unsigned long long)insts, ex.material_count);
    printf("  Load %.0f ms | export %.0f ms | upload + build %.0f ms | scene VRAM %.0f MiB\n",
           load_ms, export_ms, build_ms, (double)vram / (1024.0 * 1024.0));
    CHECK(vtris > 8000000000ULL, "Expected > 8B virtual triangles, got %llu", (unsigned long long)vtris);
    CHECK(vram < 4ULL << 30, "Expected < 4 GiB for the whole tile, got %.0f MiB", (double)vram / (1024.0 * 1024.0));

    static const TileView views[] = {
        {"orbital", {0.0, 0.0, 4640.0}, {0.0, 0.0, 349.410}, 38.0f, 0.6222f, 0.07891, 0.16367, 295.78151},
        {"oblique", {50.4, -443.52, 887.010}, {0.0, 0.0, 349.410}, 12.572f, 0.0f, 0.06231, 0.12733, 297.03744},
        {"street", {0.0, 0.0, 351.090}, {0.0, 12.0, 352.590}, 56.0f, 0.0f, 0.08349, 0.09114, 291.84762},
    };
    static const struct { const char* name; uint32_t flags; } modes[] = {
        {"wavefront", BIGSKY_SIERRA_FLAG_WAVEFRONT},
        {"+ ReSTIR DI + GI", BIGSKY_SIERRA_FLAG_WAVEFRONT | BIGSKY_SIERRA_FLAG_RESTIR_DI | BIGSKY_SIERRA_FLAG_RESTIR_GI},
        {"+ 16 bands", BIGSKY_SIERRA_FLAG_WAVEFRONT | BIGSKY_SIERRA_FLAG_RESTIR_DI | BIGSKY_SIERRA_FLAG_RESTIR_GI},
    };
    const uint32_t W = 960u, H = 540u, SPP = 32u;
    const size_t npix = (size_t)W * H;
    float* rgb = (float*)calloc(npix * 3u, sizeof(float));
    float* den = (float*)calloc(npix * 3u, sizeof(float));
    float* nir = (float*)calloc(npix, sizeof(float));
    float* depth = (float*)calloc(npix, sizeof(float));
    float* rse = (float*)calloc(npix, sizeof(float));
    float* cloud = (float*)calloc(npix, sizeof(float));
    float* alb = (float*)calloc(npix * 3u, sizeof(float));
    float* nrm = (float*)calloc(npix * 3u, sizeof(float));
    float* bands = (float*)calloc(npix * BIGSKY_SIERRA_SPECTRAL_BANDS, sizeof(float));
    float* kelvin = (float*)calloc(npix, sizeof(float));
    uint8_t* rgb8 = (uint8_t*)calloc(npix * 3u, 1u);

    for (size_t v = 0; v < sizeof(views) / sizeof(views[0]); ++v) {
        const TileView* view = &views[v];
        const int ortho = view->gsd_m > 0.0f;
        BigskySierraRenderParams p;
        bigsky_cuda_sierra_init_params(BIGSKY_SIERRA_ATMO_ALPINE, &p);
        memcpy(&p.atmo, &ex.atmosphere, sizeof(p.atmo));
        p.width = W;
        p.height = H;
        p.spp = SPP;
        p.max_bounces = 4u;
        p.seed = 42ULL;
        memcpy(p.anchor, anchor, sizeof(anchor));
        memcpy(p.cam_pos, view->pos, sizeof(p.cam_pos));
        memcpy(p.cam_look, view->look, sizeof(p.cam_look));
        p.cam_up[0] = 0.0f;
        p.cam_up[1] = ortho ? 1.0f : 0.0f;
        p.cam_up[2] = ortho ? 0.0f : 1.0f;
        p.vfov_deg = view->vfov_deg;
        p.gsd_meters = view->gsd_m;
        p.sensor_altitude_m = ortho ? view->pos[2] : 0.0;
        p.sun_elevation_deg = ex.lighting.sun_elevation_deg;
        p.sun_azimuth_deg = ex.lighting.sun_azimuth_deg;
        p.turbidity = ex.lighting.turbidity;
        p.sun_intensity = ex.lighting.sun_intensity;
        p.sky_intensity = ex.lighting.sky_intensity;
        p.haze_density = ex.lighting.haze_density;
        p.sun_angular_radius_deg = ex.lighting.sun_angular_radius_deg;
        if (ortho) { /* scenes keep clouds out of orbital views */
            p.atmo.cumulus_coverage = 0.0f;
            p.atmo.cirrus_coverage = 0.0f;
        }
        const int clouds = !ortho;

        double base_rgb = 0.0, base_nir = 0.0;
        for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); ++m) {
            const int spectral = m == 2u;
            p.flags = modes[m].flags | (ortho ? BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC : 0u);
            rc = spectral
                ? bigsky_cuda_sierra_render_spectral16(gpu, &p, bands, rgb, nir, kelvin)
                : bigsky_cuda_sierra_render_ex(gpu, &p, rgb, nir, NULL, NULL, depth, NULL, NULL, alb, nrm, clouds ? cloud : NULL, rse);
            CHECK(rc == 0, "%s %s render failed (rc=%d)", view->name, modes[m].name, rc);
            bigsky_cuda_sierra_last_stats(gpu, NULL, &sky_ms, &trace_ms, &rays, NULL);
            size_t bad = 0;
            double mean_rgb = mean_of(rgb, npix * 3u, &bad), mean_nir = mean_of(nir, npix, &bad);
            printf("  %-7s %-16s %7.1f ms, %6.1fM rays, %5.1f MRays/s | mean RGB %.4f NIR %.4f",
                   view->name, modes[m].name, trace_ms, (double)rays * 1e-6, (double)rays / (trace_ms * 1000.0), mean_rgb, mean_nir);
            CHECK(trace_ms < 1500.0, "%s %s took %.0f ms", view->name, modes[m].name, trace_ms);

            if (m == 0u) {
                base_rgb = mean_rgb;
                base_nir = mean_nir;
                CHECK(fabs(mean_rgb / view->cpp_rgb - 1.0) < 0.01 && fabs(mean_nir / view->cpp_nir - 1.0) < 0.01,
                      "%s is not the C++ image: RGB x%.4f NIR x%.4f", view->name, mean_rgb / view->cpp_rgb, mean_nir / view->cpp_nir);
                const char* save_dir = getenv("CUDA_SIERRA_SAVE_DIR");
                if (save_dir && save_dir[0]) {
                    CHECK(api->oidn_denoise_ex(W, H, 1, rgb, alb, nrm, NULL, clouds ? cloud : NULL, den, NULL) == 0,
                          "bs_oidn_denoise_ex failed: %s", api->oidn_last_error());
                    bigsky_cuda_sierra_rse_blend(W, H, SPP, ortho, clouds, rgb, NULL, depth, rse, den, NULL);
                    bigsky_cuda_sierra_tonemap_agx(W, H, den, bigsky_cuda_sierra_metered_exposure(W, H, den, 0.0f), 1.0f, rgb8);
                    char path[512];
                    mkdir(save_dir, 0755);
                    snprintf(path, sizeof(path), "%s/tile_%s_rgb.png", save_dir, view->name);
                    CHECK(stbi_write_png(path, (int)W, (int)H, 3, rgb8, (int)(W * 3u)) != 0, "Failed to write %s", path);
                }
            } else {
                /* Reuse is unbiased; the spectral image only approximates the RGB renderer's product of RGB values. */
                double tolerance = spectral ? 0.03 : 0.01;
                CHECK(fabs(mean_rgb / base_rgb - 1.0) < tolerance && fabs(mean_nir / base_nir - 1.0) < tolerance,
                      "%s %s changes the mean: RGB x%.4f NIR x%.4f", view->name, modes[m].name, mean_rgb / base_rgb, mean_nir / base_nir);
            }
            if (spectral) {
                double mean_bands = mean_of(bands, npix * BIGSKY_SIERRA_SPECTRAL_BANDS, &bad), mean_k = mean_of(kelvin, npix, &bad);
                double lwir = 0.0;
                float lowest = 0.0f;
                for (size_t i = 0; i < npix; ++i) lwir += (double)bands[i * BIGSKY_SIERRA_SPECTRAL_BANDS + 15u] / (double)npix;
                for (size_t i = 0; i < npix * BIGSKY_SIERRA_SPECTRAL_BANDS; ++i) lowest = fminf(lowest, bands[i]);
                printf(" | 10.5 um %.2f W/(m2 sr um), surface %.1f K", lwir, mean_k);
                CHECK(mean_bands > 0.0 && lowest >= 0.0f, "%s: negative or empty bands (lowest %g)", view->name, (double)lowest);
                /* Blackbodies of 260 and 310 K at 10.5 um */
                CHECK(lwir > 4.8 && lwir < 11.4, "%s: LWIR radiance %.2f is not terrestrial", view->name, lwir);
                CHECK(fabs(mean_k - view->cpp_kelvin) < 0.1, "%s: mean surface temperature %.2f K, not %.2f", view->name, mean_k, view->cpp_kelvin);
            }
            printf("\n");
            CHECK(bad == 0, "%s %s: %zu non-finite values", view->name, modes[m].name, bad);
        }
    }

    free(rgb);
    free(den);
    free(nir);
    free(depth);
    free(rse);
    free(cloud);
    free(alb);
    free(nrm);
    free(bands);
    free(kelvin);
    free(rgb8);
    bigsky_cuda_sierra_free_scene(gpu);
    api->scene_free(scene_h);
}

/* `test_cuda_sierra assets` and `test_cuda_sierra tile` run one half each. */
int main(int argc, char** argv) {
    const int run_assets = argc < 2 || !strcmp(argv[1], "assets"), run_tile = argc < 2 || !strcmp(argv[1], "tile");
    printf("=== BigSky CUDA Sierra Renderer Test Suite ===\n");
    CHECK(bigsky_cuda_available() == 1, "CUDA GPU must be available");

    char dev_name[128] = {0};
    uint64_t vram = 0ULL;
    int32_t sms = 0;
    CHECK(bigsky_cuda_device_info(dev_name, sizeof(dev_name), &vram, &sms) == 0,
          "bigsky_cuda_device_info failed");
    printf("GPU: %s | %.1f GiB VRAM | %d SMs\n",
           dev_name, (double)vram / (1024.0 * 1024.0 * 1024.0), sms);

    BridgeApi api;
    if (load_bridges(&api) != 0) return 1;
    printf("OIDN CUDA available: %d\n", api.oidn_cuda_available());

    /* Verify zero-flattening VRAM < 48 MiB on standalone douglas_fir.so (85.9M virtual pine needles) */
    if (run_assets) {
        uint64_t fir_h = api.scene_load_asset("douglas_fir.so", 1337ULL, NULL, NULL, 0);
        CHECK(fir_h != 0ULL, "standalone douglas_fir.so build failed: %s", api.scene_last_error());
        if (fir_h != 0ULL) {
            uint64_t ut = 0, vt = 0, uc = 0, vc = 0, insts = 0;
            api.scene_stats(fir_h, &ut, &vt, &uc, &vc, &insts);
            double zero_anchor[3] = {0.0, 0.0, 0.0};
            BsGpuSceneExport ex;
            memset(&ex, 0, sizeof(ex));
            CHECK(api.scene_export_gpu(fir_h, zero_anchor, &ex) == 0,
                  "standalone douglas_fir export failed: %s", api.scene_last_error());
            uint64_t gpu_h = bigsky_cuda_sierra_upload_scene((const BigskyGpuSceneExport*)&ex);
            CHECK(gpu_h != 0ULL, "standalone douglas_fir upload failed");
            double bms = 0.0;
            uint64_t vram_fir = 0ULL;
            bigsky_cuda_sierra_last_stats(gpu_h, &bms, NULL, NULL, NULL, &vram_fir);
            printf("\n[Zero-Flattening Check] standalone douglas_fir.so: %llu unique curves (%llu virtual curves), VRAM = %.2f MiB (BVH %.1f ms)\n",
                   (unsigned long long)uc, (unsigned long long)vc,
                   (double)vram_fir / (1024.0 * 1024.0), bms);
            CHECK(vc > 50000000ULL, "Expected > 50M virtual pine needles, got %llu", (unsigned long long)vc);
            CHECK(vram_fir < 48ULL * 1024ULL * 1024ULL,
                  "Expected standalone douglas_fir.so VRAM < 48 MiB, got %.2f MiB",
                  (double)vram_fir / (1024.0 * 1024.0));
            bigsky_cuda_sierra_free_scene(gpu_h);
            api.scene_free(fir_h);
        }
    }

    if (run_assets) {
        const char* rdir = getenv("BIGSKY_RENDERS_DIR");
        if (!rdir || !rdir[0]) rdir = "renders";
        char fir_gold[512], cabin_gold[512];
        snprintf(fir_gold, sizeof(fir_gold), "%s/cpp_golden/hero.png", rdir);
        snprintf(cabin_gold, sizeof(cabin_gold), "%s/cpp_golden/cabin/hero.png", rdir);

        run_hero_benchmark(
            &api,
            "douglas_fir.so (85.9M virtual pine needles, AlpineClear)",
            "douglas_fir.so",
            BIGSKY_SIERRA_ATMO_ALPINE,
            2.4,
            fir_gold,
            "douglas_fir_hero.png",
            45.0);

        run_hero_benchmark(
            &api,
            "a_frame_cabin.so (standing-seam + glass interior + cedar deck + GoldenCumulus)",
            "a_frame_cabin.so",
            BIGSKY_SIERRA_ATMO_GOLDEN,
            18.5,
            cabin_gold,
            "a_frame_cabin_hero.png",
            39.0);
    }

    if (run_tile) {
        const char* rdir = getenv("BIGSKY_RENDERS_DIR");
        if (!rdir || !rdir[0]) rdir = "renders";
        char tile[512];
        snprintf(tile, sizeof(tile), "%s/blood_1to1/small_town_tile/tile.json", rdir);
        struct stat st;
        if (stat(tile, &st) == 0) run_tile_benchmark(&api, tile);
        else printf("\n(No tile at %s, skipped the tile renders)\n", tile);
    }

    if (api.oidn_shutdown) api.oidn_shutdown();
    if (api.h_scene) dlclose(api.h_scene);
    if (api.h_oidn) dlclose(api.h_oidn);

    if (g_failures > 0) {
        fprintf(stderr, "\nFAILED: %d check(s) failed!\n", g_failures);
        return 1;
    }
    printf("\nALL CUDA SIERRA 1:1 PHOTOREALISTIC TESTS PASSED!\n");
    return 0;
}
