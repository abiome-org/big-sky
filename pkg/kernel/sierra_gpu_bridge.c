#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../cuda/bigsky_cuda.h"
#include "../../cuda/sierra_wave_optics.h"
#include "../../c_bridge/sierra_scene_bridge.h"
#include "../../c_bridge/embree_oidn_bridge.h"

/* ============================================================================
 * BigSky Unified CUDA Sierra & Extended Realism CLI Bridge
 *
 * Lazily dlopens `libbigsky_cuda.so`, `libsierra_scene_bridge.so`, and
 * `libbigsky_embree_oidn.so` so `build/bigsky render-sierra --gpu [--ultra]`
 * and `build/bigsky render-tile --gpu [--ultra]` execute the full GPU
 * pipeline (OptiX RT + Wavefront + ReSTIR DI/GI + Causal History + Cloud
 * Shadows/Valley Mist + Micro-Materials/Caustics + OIDN-CUDA + Wave-Optics v3).
 * ============================================================================ */

typedef struct BigskyGpuSierraViewParams {
    uint32_t width;
    uint32_t height;
    uint32_t spp;
    uint32_t max_bounces;
    uint64_t seed;
    double   cam_pos[3];
    double   cam_look[3];
    double   anchor[3];
    float    cam_up[3];
    float    vfov_deg;
    float    gsd_meters;
    float    aperture_radius;
    float    focus_dist;
    uint32_t pad_focus;
    double   sensor_altitude_m;
    int32_t  atmo_preset;
    int32_t  has_sun_elev;
    float    sun_elev_deg;
    int32_t  has_sun_azim;
    float    sun_azim_deg;
    int32_t  has_turbidity;
    float    turbidity;
    float    site_elevation_m;
    double   datum_z_m;
    uint32_t sierra_flags;
    int32_t  use_ultra;
    int32_t  wave_optics_preset; /* -1=AgX only, 0=StreetDSLR, 1=ObliqueAerial, 2=OrbitalWorldView3, 3=Drone */
    uint32_t wave_color_profile; /* BIGSKY_WAVE_COLOR_* */
    int32_t  use_oidn;
    int32_t  has_exposure_ev;
    float    exposure_ev;
    float    contrast;
    float    ultra_time_s;
    float    ultra_puddle_wetness;
    float    ultra_cloud_shadows;
    float    ultra_valley_mist;
    float    ultra_foliage_season;
    uint32_t pad0;
} BigskyGpuSierraViewParams;

_Static_assert(sizeof(BigskyGpuSierraViewParams) == 232, "BigskyGpuSierraViewParams must be 232 bytes");

typedef int32_t  (*fn_bs_export_gpu_t)(uint64_t, const double*, BsGpuSceneExport*);
typedef int32_t  (*fn_bs_export_tile_t)(uint64_t, const double*, BsGpuTileExport*);
typedef void     (*fn_bs_free_tile_export_t)(BsGpuTileExport*);
typedef int32_t  (*fn_bs_oidn_denoise_ex_t)(
    uint32_t, uint32_t, int32_t,
    const float*, const float*, const float*,
    const float*, const float*,
    float*, float*);
typedef int32_t  (*fn_bs_oidn_last_cuda_t)(void);

typedef int32_t  (*fn_cuda_avail_t)(void);
typedef void     (*fn_sierra_init_params_t)(int32_t, BigskySierraRenderParams*);
typedef uint64_t (*fn_sierra_upload_scene_t)(const BigskyGpuSceneExport*);
typedef uint64_t (*fn_sierra_upload_tile_t)(const BigskyGpuTileExport*);
typedef void     (*fn_sierra_free_scene_t)(uint64_t);
typedef int32_t  (*fn_sierra_render_ex_t)(
    uint64_t, const BigskySierraRenderParams*,
    float*, float*, float*, float*, float*, uint32_t*, uint32_t*,
    float*, float*, float*, float*);
typedef float    (*fn_sierra_meter_ev_t)(uint32_t, uint32_t, const float*, float);
typedef int32_t  (*fn_sierra_rse_blend_t)(
    uint32_t, uint32_t, uint32_t, int32_t, int32_t,
    const float*, const float*, const float*, const float*, float*, float*);
typedef int32_t  (*fn_sierra_tonemap_agx_t)(uint32_t, uint32_t, const float*, float, float, uint8_t*);
typedef int32_t  (*fn_sierra_last_stats_t)(uint64_t, double*, double*, double*, uint64_t*, uint64_t*);
typedef void     (*fn_sierra_ultra_defaults_t)(BigskySierraUltraConfig*);
typedef int32_t  (*fn_sierra_set_ultra_t)(uint64_t, const BigskySierraUltraConfig*, const void*);
typedef int32_t  (*fn_wave_preset_t)(uint32_t, uint32_t, uint32_t, BigskyWaveOpticsParams*);
typedef int32_t  (*fn_wave_apply_t)(
    const BigskyWaveOpticsParams*, const float*, const float*, const float*,
    float*, float*, uint8_t*, float*);

static _Atomic int g_sgpu_state = 0; /* 0=uninit, 1=initing, 2=unavail, 3=ready */
static fn_bs_export_gpu_t         g_sg_export_gpu = NULL;
static fn_bs_export_tile_t        g_sg_export_tile = NULL;
static fn_bs_free_tile_export_t   g_sg_free_tile_export = NULL;
static fn_bs_oidn_denoise_ex_t    g_sg_oidn_denoise = NULL;
static fn_bs_oidn_last_cuda_t     g_sg_oidn_last_cuda = NULL;
static fn_cuda_avail_t            g_sg_cuda_avail = NULL;
static fn_sierra_init_params_t    g_sg_init_params = NULL;
static fn_sierra_upload_scene_t   g_sg_upload_scene = NULL;
static fn_sierra_upload_tile_t    g_sg_upload_tile = NULL;
static fn_sierra_free_scene_t     g_sg_free_scene = NULL;
static fn_sierra_render_ex_t      g_sg_render_ex = NULL;
static fn_sierra_meter_ev_t       g_sg_meter_ev = NULL;
static fn_sierra_rse_blend_t      g_sg_rse_blend = NULL;
static fn_sierra_tonemap_agx_t    g_sg_tonemap_agx = NULL;
static fn_sierra_last_stats_t     g_sg_last_stats = NULL;
static fn_sierra_ultra_defaults_t g_sg_ultra_defaults = NULL;
static fn_sierra_set_ultra_t      g_sg_set_ultra = NULL;
static fn_wave_preset_t           g_sg_wave_preset = NULL;
static fn_wave_apply_t            g_sg_wave_apply = NULL;

static double sgpu_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void* sgpu_dlopen_lib(const char* env_var, const char* soname) {
    if (env_var) {
        const char* p = getenv(env_var);
        if (p && p[0]) {
            void* h = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (h) return h;
        }
    }
    Dl_info info;
    if (dladdr((const void*)&sgpu_dlopen_lib, &info) && info.dli_fname) {
        const char* slash = strrchr(info.dli_fname, '/');
        if (slash) {
            size_t d = (size_t)(slash - info.dli_fname);
            char buf[1024];
            if (d + strlen(soname) + 4 < sizeof(buf)) {
                memcpy(buf, info.dli_fname, d);
                snprintf(buf + d, sizeof(buf) - d, "/%s", soname);
                void* h = dlopen(buf, RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    char rel[256];
    snprintf(rel, sizeof(rel), "./build/%s", soname);
    void* h = dlopen(rel, RTLD_LAZY | RTLD_LOCAL);
    if (h) return h;
    const char* bdir = getenv("BIGSKY_BUILD_DIR");
    if (bdir && bdir[0]) {
        char custom[512];
        snprintf(custom, sizeof(custom), "%s/%s", bdir, soname);
        h = dlopen(custom, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    return dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
}

static int ensure_sgpu_loaded(void) {
    int st = atomic_load_explicit(&g_sgpu_state, memory_order_acquire);
    if (st == 3) return 1;
    if (st == 2) return 0;

    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_sgpu_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        void* h_cuda   = sgpu_dlopen_lib("BIGSKY_CUDA_LIB", "libbigsky_cuda.so");
        void* h_scene  = sgpu_dlopen_lib("BIGSKY_SCENE_BRIDGE_LIB", "libsierra_scene_bridge.so");
        void* h_embree = sgpu_dlopen_lib("BIGSKY_EMBREE_BRIDGE_LIB", "libbigsky_embree_oidn.so");
        int ok = 0;
        if (h_cuda && h_scene) {
            g_sg_export_gpu       = (fn_bs_export_gpu_t)dlsym(h_scene, "bs_scene_export_gpu_primitives");
            g_sg_export_tile      = (fn_bs_export_tile_t)dlsym(h_scene, "bs_scene_export_gpu_tile");
            g_sg_free_tile_export = (fn_bs_free_tile_export_t)dlsym(h_scene, "bs_scene_free_gpu_tile_export");
            if (h_embree) {
                g_sg_oidn_denoise   = (fn_bs_oidn_denoise_ex_t)dlsym(h_embree, "bs_oidn_denoise_ex");
                g_sg_oidn_last_cuda = (fn_bs_oidn_last_cuda_t)dlsym(h_embree, "bs_oidn_last_used_cuda");
            }
            g_sg_cuda_avail     = (fn_cuda_avail_t)dlsym(h_cuda, "bigsky_cuda_available");
            g_sg_init_params    = (fn_sierra_init_params_t)dlsym(h_cuda, "bigsky_cuda_sierra_init_params");
            g_sg_upload_scene   = (fn_sierra_upload_scene_t)dlsym(h_cuda, "bigsky_cuda_sierra_upload_scene");
            g_sg_upload_tile    = (fn_sierra_upload_tile_t)dlsym(h_cuda, "bigsky_cuda_sierra_upload_tile");
            g_sg_free_scene     = (fn_sierra_free_scene_t)dlsym(h_cuda, "bigsky_cuda_sierra_free_scene");
            g_sg_render_ex      = (fn_sierra_render_ex_t)dlsym(h_cuda, "bigsky_cuda_sierra_render_ex");
            g_sg_meter_ev       = (fn_sierra_meter_ev_t)dlsym(h_cuda, "bigsky_cuda_sierra_metered_exposure");
            g_sg_rse_blend      = (fn_sierra_rse_blend_t)dlsym(h_cuda, "bigsky_cuda_sierra_rse_blend");
            g_sg_tonemap_agx    = (fn_sierra_tonemap_agx_t)dlsym(h_cuda, "bigsky_cuda_sierra_tonemap_agx");
            g_sg_last_stats     = (fn_sierra_last_stats_t)dlsym(h_cuda, "bigsky_cuda_sierra_last_stats");
            g_sg_ultra_defaults = (fn_sierra_ultra_defaults_t)dlsym(h_cuda, "bigsky_cuda_sierra_ultra_defaults");
            g_sg_set_ultra      = (fn_sierra_set_ultra_t)dlsym(h_cuda, "bigsky_cuda_sierra_set_ultra");
            g_sg_wave_preset    = (fn_wave_preset_t)dlsym(h_cuda, "bigsky_wave_optics_preset");
            g_sg_wave_apply     = (fn_wave_apply_t)dlsym(h_cuda, "bigsky_cuda_apply_wave_optics");

            if (g_sg_cuda_avail && g_sg_cuda_avail() == 1 &&
                g_sg_export_gpu && g_sg_upload_scene && g_sg_render_ex && g_sg_free_scene) {
                ok = 1;
            }
        }
        atomic_store_explicit(&g_sgpu_state, ok ? 3 : 2, memory_order_release);
        return ok;
    }
    while ((st = atomic_load_explicit(&g_sgpu_state, memory_order_acquire)) == 1) {}
    return st == 3;
}

int32_t bigsky_gpu_sierra_ready(void) {
    return ensure_sgpu_loaded() ? 1 : 0;
}

uint64_t bigsky_gpu_sierra_upload_from_scene(
    uint64_t      scene_h,
    int32_t       is_tile,
    const double* anchor,
    uint64_t      n_anchor)
{
    if (!ensure_sgpu_loaded() || scene_h == 0ULL) return 0ULL;
    double anc[3] = {0.0, 0.0, 0.0};
    if (anchor && n_anchor >= 3ULL) {
        anc[0] = anchor[0]; anc[1] = anchor[1]; anc[2] = anchor[2];
    }
    if (is_tile && g_sg_export_tile && g_sg_upload_tile && g_sg_free_tile_export) {
        BsGpuTileExport tex;
        memset(&tex, 0, sizeof(tex));
        if (g_sg_export_tile(scene_h, anc, &tex) != 0) return 0ULL;
        uint64_t h = g_sg_upload_tile((const BigskyGpuTileExport*)&tex);
        g_sg_free_tile_export(&tex);
        return h;
    }
    BsGpuSceneExport ex;
    memset(&ex, 0, sizeof(ex));
    if (g_sg_export_gpu(scene_h, anc, &ex) != 0) return 0ULL;
    return g_sg_upload_scene((const BigskyGpuSceneExport*)&ex);
}

void bigsky_gpu_sierra_free(uint64_t gpu_scene) {
    if (gpu_scene != 0ULL && ensure_sgpu_loaded() && g_sg_free_scene) {
        g_sg_free_scene(gpu_scene);
    }
}

int32_t bigsky_gpu_sierra_render_view(
    uint64_t                        gpu_scene,
    const BigskyGpuSierraViewParams* vp_arr,
    uint64_t                        n_vp,
    float*                          out_rgb_hdr,
    uint64_t                        n_rgb,
    float*                          out_nir,
    uint64_t                        n_nir,
    float*                          out_depth,
    uint64_t                        n_depth,
    uint8_t*                        out_srgb_u8,
    uint64_t                        n_srgb,
    double*                         out_stats,
    uint64_t                        n_stats)
{
    if (!ensure_sgpu_loaded() || gpu_scene == 0ULL || !vp_arr || n_vp < 1ULL) return -1;
    const BigskyGpuSierraViewParams* vp = &vp_arr[0];
    uint64_t npix = (uint64_t)vp->width * (uint64_t)vp->height;
    if (npix == 0ULL) return -2;

    if (vp->use_ultra && g_sg_ultra_defaults && g_sg_set_ultra) {
        BigskySierraUltraConfig ucfg;
        g_sg_ultra_defaults(&ucfg);
        if (vp->ultra_time_s > 0.0f) ucfg.time_s = vp->ultra_time_s;
        if (vp->ultra_puddle_wetness >= 0.0f) ucfg.puddle_wetness = vp->ultra_puddle_wetness;
        if (vp->ultra_cloud_shadows >= 0.0f) ucfg.cloud_shadow_strength = vp->ultra_cloud_shadows;
        if (vp->ultra_valley_mist >= 0.0f) ucfg.valley_mist_strength = vp->ultra_valley_mist;
        if (vp->ultra_foliage_season >= 0.0f) ucfg.foliage_season = vp->ultra_foliage_season;
        g_sg_set_ultra(gpu_scene, &ucfg, NULL);
    }

    BigskySierraRenderParams rp;
    g_sg_init_params(vp->atmo_preset, &rp);
    rp.width = vp->width;
    rp.height = vp->height;
    rp.spp = vp->spp;
    rp.max_bounces = vp->max_bounces;
    rp.seed = vp->seed;
    memcpy(rp.cam_pos, vp->cam_pos, sizeof(rp.cam_pos));
    memcpy(rp.cam_look, vp->cam_look, sizeof(rp.cam_look));
    memcpy(rp.anchor, vp->anchor, sizeof(rp.anchor));
    memcpy(rp.cam_up, vp->cam_up, sizeof(rp.cam_up));
    rp.vfov_deg = vp->vfov_deg > 0.0f ? vp->vfov_deg : 38.0f;
    rp.gsd_meters = vp->gsd_meters;
    rp.aperture_radius = vp->aperture_radius;
    rp.focus_dist = vp->focus_dist;
    rp.sensor_altitude_m = vp->sensor_altitude_m;
    if (vp->has_sun_elev) rp.sun_elevation_deg = vp->sun_elev_deg;
    if (vp->has_sun_azim) rp.sun_azimuth_deg = vp->sun_azim_deg;
    if (vp->has_turbidity) rp.turbidity = vp->turbidity;
    if (vp->site_elevation_m != 0.0f) rp.atmo.site_elevation_m = vp->site_elevation_m;
    if (vp->datum_z_m != 0.0) rp.atmo.datum_z_m = vp->datum_z_m;
    rp.flags = vp->sierra_flags;
    if (vp->use_ultra) rp.flags |= BIGSKY_SIERRA_FLAG_REALISM_ULTRA;

    /* Match C++ sierra_tile: orthographic orbital views look cleanly down at the ground
     * without overhead cloud obstruction, while the CloudShadowMap still projects
     * drifting cumulus shadows onto the terrain below. */
    if ((rp.flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC) != 0u) {
        rp.atmo.cumulus_coverage = 0.0f;
        rp.atmo.cumulus_od = 0.0f;
        rp.atmo.cirrus_coverage = 0.0f;
        rp.atmo.cirrus_od = 0.0f;
    }

    int has_clouds = (rp.atmo.cumulus_coverage > 0.0f && rp.atmo.cumulus_od > 0.0f) ||
                     (rp.atmo.cirrus_coverage > 0.0f && rp.atmo.cirrus_od > 0.0f);
    int ortho = (rp.flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC) != 0u ? 1 : 0;

    float* raw_rgb    = (float*)calloc((size_t)npix * 3u, sizeof(float));
    float* den_rgb    = (float*)calloc((size_t)npix * 3u, sizeof(float));
    float* raw_nir    = (float*)calloc((size_t)npix, sizeof(float));
    float* den_nir    = (float*)calloc((size_t)npix, sizeof(float));
    float* guide_alb  = (float*)calloc((size_t)npix * 3u, sizeof(float));
    float* guide_nrm  = (float*)calloc((size_t)npix * 3u, sizeof(float));
    float* cloud_op   = has_clouds ? (float*)calloc((size_t)npix, sizeof(float)) : NULL;
    float* depth_buf  = (float*)calloc((size_t)npix, sizeof(float));
    float* rse_buf    = (float*)calloc((size_t)npix, sizeof(float));
    uint8_t* tmp_srgb = (uint8_t*)calloc((size_t)npix * 3u, sizeof(uint8_t));
    if (!raw_rgb || !den_rgb || !raw_nir || !den_nir || !guide_alb || !guide_nrm || !depth_buf || !rse_buf || !tmp_srgb) {
        free(raw_rgb); free(den_rgb); free(raw_nir); free(den_nir);
        free(guide_alb); free(guide_nrm); free(cloud_op); free(depth_buf); free(rse_buf); free(tmp_srgb);
        return -3;
    }

    int32_t rc = g_sg_render_ex(
        gpu_scene, &rp,
        raw_rgb, raw_nir, NULL, NULL, depth_buf, NULL, NULL,
        guide_alb, guide_nrm, cloud_op, rse_buf);
    if (rc != 0) {
        free(raw_rgb); free(den_rgb); free(raw_nir); free(den_nir);
        free(guide_alb); free(guide_nrm); free(cloud_op); free(depth_buf); free(rse_buf); free(tmp_srgb);
        return -10 + rc;
    }

    double bvh_ms = 0.0, sky_ms = 0.0, trace_ms = 0.0;
    uint64_t total_rays = 0ULL, vram_bytes = 0ULL;
    if (g_sg_last_stats) {
        g_sg_last_stats(gpu_scene, &bvh_ms, &sky_ms, &trace_ms, &total_rays, &vram_bytes);
    }

    double t_den0 = sgpu_now_ms();
    if (vp->use_oidn && g_sg_oidn_denoise) {
        int32_t drc = g_sg_oidn_denoise(
            vp->width, vp->height, 1,
            raw_rgb, guide_alb, guide_nrm,
            raw_nir, cloud_op,
            den_rgb, den_nir);
        if (drc == 0 && g_sg_rse_blend) {
            g_sg_rse_blend(vp->width, vp->height, vp->spp, ortho, has_clouds,
                           raw_rgb, raw_nir, depth_buf, rse_buf, den_rgb, den_nir);
        } else if (drc != 0) {
            memcpy(den_rgb, raw_rgb, (size_t)npix * 3u * sizeof(float));
            memcpy(den_nir, raw_nir, (size_t)npix * sizeof(float));
        }
    } else {
        memcpy(den_rgb, raw_rgb, (size_t)npix * 3u * sizeof(float));
        memcpy(den_nir, raw_nir, (size_t)npix * sizeof(float));
    }
    double oidn_ms = sgpu_now_ms() - t_den0;

    float ev = vp->has_exposure_ev
        ? vp->exposure_ev
        : (g_sg_meter_ev ? g_sg_meter_ev(vp->width, vp->height, den_rgb, 0.0f) : 0.0f);

    double t_opt0 = sgpu_now_ms();
    float* final_rgb_lin = den_rgb;
    float* final_nir_lin = den_nir;
    float* opt_rgb_lin = NULL;
    float* opt_nir_lin = NULL;
    if (vp->wave_optics_preset >= 0 && g_sg_wave_preset && g_sg_wave_apply) {
        BigskyWaveOpticsParams wop;
        if (g_sg_wave_preset((uint32_t)vp->wave_optics_preset, vp->width, vp->height, &wop) == 0) {
            wop.exposure_ev = ev;
            wop.vfov_deg = rp.vfov_deg;
            if (rp.gsd_meters > 0.0f) wop.gsd_m = rp.gsd_meters;
            wop.seed = rp.seed ^ 0x7a7e0b71ULL;
            if (vp->wave_color_profile <= BIGSKY_WAVE_COLOR_NDVI) {
                wop.color_profile = vp->wave_color_profile;
            }
            /* BigSky's path tracer already integrates full spherical atmospheric path radiance
             * & aerosol scatter, so keep Wave-Optics camera optical effects subtle & crisp
             * without double-lifting blacks on aerial/orbital shots. */
            if (vp->wave_optics_preset == (int32_t)BIGSKY_WAVE_PRESET_ORBITAL_WORLDVIEW3) {
                /* Estimate TOA Rayleigh+Mie path radiance via dark-object 1st percentile
                 * (matching BigSky's satellite atmospheric correction so shadows stay crisp
                 * while keeping WorldView-3 adjacency scatter, pushbroom MTF, & PRNU). */
                uint32_t stride = (uint32_t)(npix > 8192ULL ? (npix / 4096ULL) : 1ULL);
                float dark_r = 1e9f, dark_g = 1e9f, dark_b = 1e9f, dark_n = 1e9f;
                float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
                uint32_t cnt = 0u;
                for (uint64_t k = 0; k < npix; k += stride) {
                    if (depth_buf[k] <= 0.0f) continue;
                    float r = den_rgb[k * 3u + 0u], g = den_rgb[k * 3u + 1u], b = den_rgb[k * 3u + 2u];
                    float n = den_nir[k];
                    if (r > 0.0f && r < dark_r) dark_r = r;
                    if (g > 0.0f && g < dark_g) dark_g = g;
                    if (b > 0.0f && b < dark_b) dark_b = b;
                    if (n > 0.0f && n < dark_n) dark_n = n;
                    sum_r += r; sum_g += g; sum_b += b;
                    cnt++;
                }
                if (cnt > 16u && dark_r < 1e8f) {
                    wop.path_rgb[0] = dark_r * 0.92f;
                    wop.path_rgb[1] = dark_g * 0.92f;
                    wop.path_rgb[2] = dark_b * 0.92f;
                    wop.path_nir    = dark_n * 0.80f;
                    wop.atcor_strength = 0.90f;
                    /* Re-meter exposure after path-radiance subtraction for rich midtones */
                    float mean_corr = (0.2126f * (sum_r / (float)cnt - wop.path_rgb[0] * 0.90f) +
                                       0.7152f * (sum_g / (float)cnt - wop.path_rgb[1] * 0.90f) +
                                       0.0722f * (sum_b / (float)cnt - wop.path_rgb[2] * 0.90f));
                    if (mean_corr > 1e-4f) {
                        wop.exposure_ev = log2f(0.18f / mean_corr);
                    }
                }
                wop.tau_aerosol = 0.11f;
                wop.veil_strength *= 0.25f;
                wop.color_profile = (vp->wave_color_profile <= BIGSKY_WAVE_COLOR_NDVI)
                    ? vp->wave_color_profile : BIGSKY_WAVE_COLOR_NATURAL;
                wop.highlight_warmth = 0.02f;
            } else if (vp->wave_optics_preset == (int32_t)BIGSKY_WAVE_PRESET_OBLIQUE_AERIAL) {
                wop.tau_aerosol = 0.06f;
                wop.veil_strength *= 0.30f;
            } else if (vp->wave_optics_preset == (int32_t)BIGSKY_WAVE_PRESET_STREET_DSLR) {
                wop.veil_strength *= 0.65f;
                wop.halation_rgb[0] *= 0.70f;
                wop.halation_rgb[1] *= 0.70f;
                wop.halation_rgb[2] *= 0.70f;
            }
            opt_rgb_lin = (float*)calloc((size_t)npix * 3u, sizeof(float));
            opt_nir_lin = (float*)calloc((size_t)npix, sizeof(float));
            float kms = 0.0f;
            if (opt_rgb_lin && opt_nir_lin &&
                g_sg_wave_apply(&wop, den_rgb, den_nir, depth_buf,
                                opt_rgb_lin, opt_nir_lin, tmp_srgb, &kms) == 0) {
                final_rgb_lin = opt_rgb_lin;
                final_nir_lin = opt_nir_lin;
            } else if (g_sg_tonemap_agx) {
                g_sg_tonemap_agx(vp->width, vp->height, den_rgb, ev,
                                 vp->contrast > 0.0f ? vp->contrast : 1.0f, tmp_srgb);
            }
        }
    } else if (g_sg_tonemap_agx) {
        g_sg_tonemap_agx(vp->width, vp->height, den_rgb, ev,
                         vp->contrast > 0.0f ? vp->contrast : 1.0f, tmp_srgb);
    }
    double optics_ms = sgpu_now_ms() - t_opt0;

    if (out_rgb_hdr && n_rgb >= npix * 3ULL) {
        memcpy(out_rgb_hdr, final_rgb_lin, (size_t)npix * 3u * sizeof(float));
    }
    if (out_nir && n_nir >= npix) {
        memcpy(out_nir, final_nir_lin, (size_t)npix * sizeof(float));
    }
    if (out_depth && n_depth >= npix) {
        memcpy(out_depth, depth_buf, (size_t)npix * sizeof(float));
    }
    if (out_srgb_u8 && n_srgb >= npix * 3ULL) {
        memcpy(out_srgb_u8, tmp_srgb, (size_t)npix * 3u * sizeof(uint8_t));
    }
    if (out_stats && n_stats >= 8ULL) {
        out_stats[0] = bvh_ms;
        out_stats[1] = sky_ms;
        out_stats[2] = trace_ms;
        out_stats[3] = oidn_ms;
        out_stats[4] = optics_ms;
        out_stats[5] = (double)total_rays;
        out_stats[6] = (double)vram_bytes;
        out_stats[7] = (double)ev;
    }

    free(opt_rgb_lin);
    free(opt_nir_lin);
    free(raw_rgb); free(den_rgb); free(raw_nir); free(den_nir);
    free(guide_alb); free(guide_nrm); free(cloud_op); free(depth_buf); free(rse_buf); free(tmp_srgb);
    return 0;
}
