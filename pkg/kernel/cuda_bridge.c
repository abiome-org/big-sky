#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* ============================================================================
 * BigSky Lazy-dlopen CUDA Bridge (`libbigsky_cuda.so`)
 *
 * Matches `cuda/bigsky_cuda.h` 1:1 while adapting Blood's `(ptr, uint64_t len)`
 * slice FFI convention safely with bounds validation and `BIGSKY_CUDA=auto|1|0`.
 * ============================================================================ */

typedef struct BigskyBvhNode {
    float    min[3];
    float    max[3];
    uint32_t left_first;
    uint32_t right_child;
    uint32_t prim_count;
    uint32_t pad;
} BigskyBvhNode;

typedef struct BigskyTriPrim {
    float    v0[3];
    float    v1[3];
    float    v2[3];
    float    n0[3];
    float    n1[3];
    float    n2[3];
    float    uv0[2];
    float    uv1[2];
    float    uv2[2];
    uint32_t mat_id;
    uint32_t sem_id;
} BigskyTriPrim;

typedef struct BigskyInstanceDesc {
    uint32_t blas_id;
    uint32_t instance_id;
    uint32_t mat_override;
    uint32_t sem_override;
    float    local_to_world[16];
    float    world_to_local[16];
    float    tint_r;
    float    tint_g;
    float    tint_b;
    float    scorch;
    float    temp_k;
    float    moisture;
    uint32_t flags;
    uint32_t pad;
} BigskyInstanceDesc;

typedef struct BigskyMaterial {
    uint32_t id;
    uint32_t mat_class;
    uint32_t micro_detail;
    uint32_t flags;
    float    reflectance[16];
    float    transmittance[16];
    float    roughness;
    float    metallic;
    float    ior;
    float    coat_weight;
    float    coat_roughness;
    float    bump_strength;
    float    bump_scale;
    float    moisture_darkening;
    float    subsurface;
    float    thermal_emissivity;
    float    thermal_inertia;
    float    combustibility;
    float    base_temp_k;
} BigskyMaterial;

typedef struct BigskyCameraParams {
    uint32_t width;
    uint32_t height;
    uint32_t spp;
    uint32_t max_bounces;
    float    cam_pos[3];
    float    cam_right[3];
    float    cam_up[3];
    float    cam_fwd[3];
    float    vfov_rad;
    float    ortho_gsd_m;
    float    cam_alt_m;
    uint32_t shutter_mode;
    float    exposure_s;
    float    vel[3];
    float    jitter_urad;
    uint32_t lens_model;
    float    k1;
    float    k2;
    float    p1;
    float    p2;
    float    k3;
    float    time_s;
    uint64_t seed;
} BigskyCameraParams;

typedef struct BigskyAtmoParams {
    float    sun_dir[3];
    float    haze_od;
    float    sun_rgb[3];
    float    sun_nir;
    float    sun_swir1;
    float    sun_swir2;
    float    sky_rgb[3];
    float    sky_nir;
    float    cloud_cov;
    float    cloud_alt_m;
    float    cloud_thick_m;
    float    cloud_scale_m;
    float    cloud_od;
    float    cloud_wind_x;
    float    cloud_wind_y;
    float    earth_radius_m;
    float    datum_elev_m;
    uint32_t flags;
    uint64_t cloud_seed;
} BigskyAtmoParams;

typedef struct BigskyHydroFireParams {
    uint32_t nx;
    uint32_t ny;
    uint32_t n_substeps;
    uint32_t boundary_mode;
    float    dx_m;
    float    dt_s;
    float    gravity;
    float    manning_n;
    float    rainfall_mps;
    float    infil_mps;
    float    erosion_rate;
    float    deposition_rate;
    float    wind_x;
    float    wind_y;
    float    ambient_temp_k;
    float    ignition_temp_k;
    float    rothermel_base_ros;
    float    heat_transfer_k;
    float    cooling_rate;
    float    extinguish_depth_m;
} BigskyHydroFireParams;

typedef struct BigskyMicroEntityParams {
    float    dt_s;
    float    time_s;
    float    wind_x;
    float    wind_y;
    float    wind_z;
    float    gust_amp;
    float    gust_freq_hz;
    float    ambient_temp_k;
    float    fire_x;
    float    fire_y;
    float    fire_radius_m;
    float    domain_half_extent_m;
    uint32_t n_substeps;
    uint32_t pad;
    uint64_t seed;
} BigskyMicroEntityParams;

typedef struct BigskySensorPostParams {
    uint32_t width;
    uint32_t height;
    uint32_t bit_depth;
    uint32_t tone_map_mode;
    float    mtf_nyquist;
    float    pansharpen_ratio;
    float    sharpen_strength;
    float    adjacency_frac;
    float    adjacency_sigma_px;
    float    snr_ref;
    float    read_noise_e;
    float    prnu_sigma;
    float    exposure_gain;
    float    path_rgb[3];
    float    path_nir;
    float    max_radiance_rgb;
    float    max_radiance_nir;
    uint32_t pad;
    uint64_t seed;
} BigskySensorPostParams;

_Static_assert(sizeof(BigskyBvhNode) == 40, "BigskyBvhNode must be 40 bytes");
_Static_assert(sizeof(BigskyTriPrim) == 104, "BigskyTriPrim must be 104 bytes");
_Static_assert(sizeof(BigskyInstanceDesc) == 176, "BigskyInstanceDesc must be 176 bytes");
_Static_assert(sizeof(BigskyMaterial) == 196, "BigskyMaterial must be 196 bytes");
_Static_assert(sizeof(BigskyCameraParams) == 136, "BigskyCameraParams must be 136 bytes");
_Static_assert(sizeof(BigskyAtmoParams) == 104, "BigskyAtmoParams must be 104 bytes");
_Static_assert(sizeof(BigskyHydroFireParams) == 80, "BigskyHydroFireParams must be 80 bytes");
_Static_assert(sizeof(BigskyMicroEntityParams) == 64, "BigskyMicroEntityParams must be 64 bytes");
_Static_assert(sizeof(BigskySensorPostParams) == 88, "BigskySensorPostParams must be 88 bytes");

typedef int32_t     (*fn_cuda_available_t)(void);
typedef int32_t     (*fn_cuda_device_info_t)(char*, uint64_t, uint64_t*, int32_t*);
typedef void        (*fn_cuda_sync_t)(void);
typedef const char* (*fn_cuda_last_error_t)(void);
typedef uint64_t    (*fn_cuda_scene_upload_t)(
    const BigskyTriPrim*, uint64_t,
    const BigskyBvhNode*, uint64_t,
    const uint32_t*, const uint32_t*, uint64_t,
    const BigskyMaterial*, uint64_t
);
typedef int32_t     (*fn_cuda_scene_update_tlas_t)(
    uint64_t,
    const BigskyInstanceDesc*, uint64_t,
    const BigskyBvhNode*, uint64_t,
    const uint32_t*, uint64_t
);
typedef void        (*fn_cuda_scene_free_t)(uint64_t);
typedef int32_t     (*fn_cuda_trace_spectral_t)(
    uint64_t, const BigskyCameraParams*, const BigskyAtmoParams*,
    float*, float*, float*, float*, float*, float*,
    float*, float*, float*, uint32_t*, uint32_t*
);
typedef int32_t     (*fn_cuda_lidar_trace_t)(
    uint64_t, uint64_t, const float*, const float*, float, float, float,
    float*, float*, uint32_t*, uint32_t*
);
typedef int32_t     (*fn_cuda_hydro_fire_step_t)(
    const BigskyHydroFireParams*,
    float*, float*, float*, float*, float*, float*,
    float*, float*, float*, float*, float*
);
typedef int32_t     (*fn_cuda_micro_entities_step_t)(
    uint64_t, const BigskyMicroEntityParams*,
    float*, float*, float*, float*, float*, float*,
    float*, float*, float*, float*, float*, const uint32_t*, float*
);
typedef uint64_t    (*fn_cuda_micro_upload_t)(
    uint64_t,
    const float*, const float*, const float*,
    const float*, const float*, const float*,
    const float*, const float*, const float*,
    const float*, const float*, const uint32_t*, const float*
);
typedef int32_t     (*fn_cuda_micro_step_resident_t)(uint64_t, const BigskyMicroEntityParams*);
typedef int32_t     (*fn_cuda_micro_download_t)(
    uint64_t,
    float*, float*, float*, float*, float*, float*,
    float*, float*, float*, float*, float*, float*
);
typedef void        (*fn_cuda_micro_free_t)(uint64_t);
typedef int32_t     (*fn_cuda_sensor_post_t)(
    const BigskySensorPostParams*,
    const float*, const float*,
    float*, float*, uint8_t*, uint16_t*
);

static _Atomic int g_cuda_init_state = 0; /* 0=uninit, 1=initing, 2=unavailable, 3=ready */
static void* g_cuda_dl = NULL;

static fn_cuda_available_t           g_fn_avail = NULL;
static fn_cuda_device_info_t         g_fn_device_info = NULL;
static fn_cuda_sync_t                g_fn_sync = NULL;
static fn_cuda_last_error_t          g_fn_last_error = NULL;
static fn_cuda_scene_upload_t        g_fn_scene_upload = NULL;
static fn_cuda_scene_update_tlas_t   g_fn_scene_update_tlas = NULL;
static fn_cuda_scene_free_t          g_fn_scene_free = NULL;
static fn_cuda_trace_spectral_t      g_fn_trace_spectral = NULL;
static fn_cuda_lidar_trace_t         g_fn_lidar_trace = NULL;
static fn_cuda_hydro_fire_step_t     g_fn_hydro_fire_step = NULL;
static fn_cuda_micro_entities_step_t g_fn_micro_step = NULL;
static fn_cuda_micro_upload_t        g_fn_micro_upload = NULL;
static fn_cuda_micro_step_resident_t g_fn_micro_step_resident = NULL;
static fn_cuda_micro_download_t      g_fn_micro_download = NULL;
static fn_cuda_micro_free_t          g_fn_micro_free = NULL;
static fn_cuda_sensor_post_t         g_fn_sensor_post = NULL;

/* Returns: 0 = forced CPU (BIGSKY_CUDA=0), 1 = auto, 2 = forced GPU (BIGSKY_CUDA=1) */
static int read_cuda_mode(void) {
    const char* env = getenv("BIGSKY_CUDA");
    if (!env || !env[0]) return 1;
    if (strcmp(env, "0") == 0 || strcasecmp(env, "off") == 0 || strcasecmp(env, "cpu") == 0) return 0;
    if (strcmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "gpu") == 0) return 2;
    return 1;
}

static void* try_dlopen_cuda(void) {
    /* 1. $BIGSKY_CUDA_LIB */
    const char* env_lib = getenv("BIGSKY_CUDA_LIB");
    if (env_lib && env_lib[0]) {
        void* h = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    /* 2. Alongside the loaded binary (dladdr) */
    Dl_info info;
    if (dladdr((const void*)&try_dlopen_cuda, &info) && info.dli_fname) {
        const char* slash = strrchr(info.dli_fname, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - info.dli_fname);
            char path[1024];
            if (dir_len + 32 < sizeof(path)) {
                memcpy(path, info.dli_fname, dir_len);
                strcpy(path + dir_len, "/libbigsky_cuda.so");
                void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    /* 3. ./build/libbigsky_cuda.so */
    void* h = dlopen("./build/libbigsky_cuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (h) return h;
    /* 4. Standard dynamic linker search */
    return dlopen("libbigsky_cuda.so", RTLD_LAZY | RTLD_LOCAL);
}

static int ensure_cuda_loaded(void) {
    int st = atomic_load_explicit(&g_cuda_init_state, memory_order_acquire);
    if (st == 3) return 1;
    if (st == 2) return 0;

    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_cuda_init_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        void* h = try_dlopen_cuda();
        int ok = 0;
        if (h) {
            g_fn_avail               = (fn_cuda_available_t)dlsym(h, "bigsky_cuda_available");
            g_fn_device_info         = (fn_cuda_device_info_t)dlsym(h, "bigsky_cuda_device_info");
            g_fn_sync                = (fn_cuda_sync_t)dlsym(h, "bigsky_cuda_sync");
            g_fn_last_error          = (fn_cuda_last_error_t)dlsym(h, "bigsky_cuda_last_error");
            g_fn_scene_upload        = (fn_cuda_scene_upload_t)dlsym(h, "bigsky_cuda_scene_upload");
            g_fn_scene_update_tlas   = (fn_cuda_scene_update_tlas_t)dlsym(h, "bigsky_cuda_scene_update_tlas");
            g_fn_scene_free          = (fn_cuda_scene_free_t)dlsym(h, "bigsky_cuda_scene_free");
            g_fn_trace_spectral      = (fn_cuda_trace_spectral_t)dlsym(h, "bigsky_cuda_trace_spectral");
            g_fn_lidar_trace         = (fn_cuda_lidar_trace_t)dlsym(h, "bigsky_cuda_lidar_trace");
            g_fn_hydro_fire_step     = (fn_cuda_hydro_fire_step_t)dlsym(h, "bigsky_cuda_hydro_fire_step");
            g_fn_micro_step          = (fn_cuda_micro_entities_step_t)dlsym(h, "bigsky_cuda_micro_entities_step");
            g_fn_micro_upload        = (fn_cuda_micro_upload_t)dlsym(h, "bigsky_cuda_micro_upload");
            g_fn_micro_step_resident = (fn_cuda_micro_step_resident_t)dlsym(h, "bigsky_cuda_micro_step_resident");
            g_fn_micro_download      = (fn_cuda_micro_download_t)dlsym(h, "bigsky_cuda_micro_download");
            g_fn_micro_free          = (fn_cuda_micro_free_t)dlsym(h, "bigsky_cuda_micro_free");
            g_fn_sensor_post         = (fn_cuda_sensor_post_t)dlsym(h, "bigsky_cuda_sensor_post");

            if (g_fn_avail && g_fn_avail() == 1) {
                g_cuda_dl = h;
                ok = 1;
            }
        }
        atomic_store_explicit(&g_cuda_init_state, ok ? 3 : 2, memory_order_release);
        return ok;
    }
    while ((st = atomic_load_explicit(&g_cuda_init_state, memory_order_acquire)) == 1) {
        /* wait for one-time lazy dlopen */
    }
    return st == 3;
}

static uint64_t min_u64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

/* ============================================================================
 * Exported Blood FFI Functions (`bigsky_gpu_*`)
 * ============================================================================ */

int32_t bigsky_gpu_mode(void) {
    return (int32_t)read_cuda_mode();
}

int32_t bigsky_gpu_available(void) {
    if (read_cuda_mode() == 0) return 0;
    return ensure_cuda_loaded() ? 1 : 0;
}

int32_t bigsky_gpu_device_info(
    uint8_t* name_out, uint64_t name_cap,
    uint64_t* vram_out, uint64_t n_vram,
    int32_t* sm_out, uint64_t n_sm
) {
    if (read_cuda_mode() == 0) return -10;
    if (!ensure_cuda_loaded() || !g_fn_device_info) return -11;
    uint64_t vram = 0;
    int32_t sm = 0;
    char tmp_name[256];
    tmp_name[0] = '\0';
    char* dst = (name_out && name_cap > 0) ? (char*)name_out : tmp_name;
    uint64_t cap = (name_out && name_cap > 0) ? name_cap : (uint64_t)sizeof(tmp_name);
    int32_t rc = g_fn_device_info(dst, cap, &vram, &sm);
    if (rc != 0) return rc;
    if (vram_out && n_vram >= 1) vram_out[0] = vram;
    if (sm_out && n_sm >= 1) sm_out[0] = sm;
    if (name_out && name_cap > 0) {
        return (int32_t)strnlen((const char*)name_out, (size_t)name_cap);
    }
    return 0;
}

void bigsky_gpu_sync(void) {
    if (read_cuda_mode() == 0) return;
    if (ensure_cuda_loaded() && g_fn_sync) {
        g_fn_sync();
    }
}

int32_t bigsky_gpu_last_error(uint8_t* out_buf, uint64_t cap) {
    if (!ensure_cuda_loaded() || !g_fn_last_error) return 0;
    const char* msg = g_fn_last_error();
    if (!msg) return 0;
    size_t len = strlen(msg);
    if (!out_buf || cap == 0) return (int32_t)len;
    size_t copy_n = len < (size_t)(cap - 1) ? len : (size_t)(cap - 1);
    if (copy_n > 0) memcpy(out_buf, msg, copy_n);
    out_buf[copy_n] = 0;
    return (int32_t)copy_n;
}

uint64_t bigsky_gpu_scene_upload(
    const BigskyTriPrim* tris, uint64_t n_tris,
    const BigskyBvhNode* blas_nodes, uint64_t n_blas_nodes,
    const uint32_t* blas_node_offsets, uint64_t n_node_off,
    const uint32_t* blas_tri_offsets, uint64_t n_tri_off,
    const BigskyMaterial* mats, uint64_t n_mats
) {
    if (read_cuda_mode() == 0) return 0;
    if (!ensure_cuda_loaded() || !g_fn_scene_upload) return 0;
    uint64_t n_blases = min_u64(n_node_off, n_tri_off);
    return g_fn_scene_upload(
        tris, n_tris,
        blas_nodes, n_blas_nodes,
        blas_node_offsets, blas_tri_offsets, n_blases,
        mats, n_mats
    );
}

int32_t bigsky_gpu_scene_update_tlas(
    uint64_t scene_handle,
    const BigskyInstanceDesc* instances, uint64_t n_instances,
    const BigskyBvhNode* tlas_nodes, uint64_t n_tlas_nodes,
    const uint32_t* tlas_inst_indices, uint64_t n_tlas_indices
) {
    if (read_cuda_mode() == 0) return -10;
    if (!ensure_cuda_loaded() || !g_fn_scene_update_tlas) return -11;
    return g_fn_scene_update_tlas(
        scene_handle,
        instances, n_instances,
        tlas_nodes, n_tlas_nodes,
        tlas_inst_indices, n_tlas_indices
    );
}

void bigsky_gpu_scene_free(uint64_t scene_handle) {
    if (scene_handle == 0) return;
    if (ensure_cuda_loaded() && g_fn_scene_free) {
        g_fn_scene_free(scene_handle);
    }
}

int32_t bigsky_gpu_trace_spectral(
    uint64_t scene_handle,
    const BigskyCameraParams* cam, uint64_t n_cam,
    const BigskyAtmoParams* atmo, uint64_t n_atmo,
    float* out_rgb, uint64_t n_rgb,
    float* out_nir, uint64_t n_nir,
    float* out_swir1, uint64_t n_swir1,
    float* out_swir2, uint64_t n_swir2,
    float* out_mwir, uint64_t n_mwir,
    float* out_lwir_k, uint64_t n_lwir_k,
    float* out_albedo, uint64_t n_albedo,
    float* out_normal, uint64_t n_normal,
    float* out_depth, uint64_t n_depth,
    uint32_t* out_sem_id, uint64_t n_sem_id,
    uint32_t* out_inst_id, uint64_t n_inst_id
) {
    if (read_cuda_mode() == 0) return -10;
    if (!cam || n_cam < 1 || !atmo || n_atmo < 1) return -2;
    if (!ensure_cuda_loaded() || !g_fn_trace_spectral) return -11;
    uint64_t npx = (uint64_t)cam[0].width * (uint64_t)cam[0].height;
    if (npx == 0) return 0;
    return g_fn_trace_spectral(
        scene_handle,
        &cam[0],
        &atmo[0],
        (out_rgb && n_rgb >= npx * 3ULL) ? out_rgb : NULL,
        (out_nir && n_nir >= npx) ? out_nir : NULL,
        (out_swir1 && n_swir1 >= npx) ? out_swir1 : NULL,
        (out_swir2 && n_swir2 >= npx) ? out_swir2 : NULL,
        (out_mwir && n_mwir >= npx) ? out_mwir : NULL,
        (out_lwir_k && n_lwir_k >= npx) ? out_lwir_k : NULL,
        (out_albedo && n_albedo >= npx * 3ULL) ? out_albedo : NULL,
        (out_normal && n_normal >= npx * 3ULL) ? out_normal : NULL,
        (out_depth && n_depth >= npx) ? out_depth : NULL,
        (out_sem_id && n_sem_id >= npx) ? out_sem_id : NULL,
        (out_inst_id && n_inst_id >= npx) ? out_inst_id : NULL
    );
}

int32_t bigsky_gpu_lidar_trace(
    uint64_t scene_handle,
    const float* ray_origins, uint64_t n_orig,
    const float* ray_dirs, uint64_t n_dirs,
    float tmin,
    float tmax,
    float beam_wavelength_nm,
    float* out_range, uint64_t n_range,
    float* out_intensity, uint64_t n_intensity,
    uint32_t* out_sem_id, uint64_t n_sem,
    uint32_t* out_inst_id, uint64_t n_inst
) {
    if (read_cuda_mode() == 0) return -10;
    if (!ensure_cuda_loaded() || !g_fn_lidar_trace) return -11;
    uint64_t n_rays = min_u64(n_orig, n_dirs) / 3ULL;
    if (n_rays == 0) return 0;
    return g_fn_lidar_trace(
        scene_handle,
        n_rays,
        ray_origins,
        ray_dirs,
        tmin,
        tmax,
        beam_wavelength_nm,
        (out_range && n_range >= n_rays) ? out_range : NULL,
        (out_intensity && n_intensity >= n_rays) ? out_intensity : NULL,
        (out_sem_id && n_sem >= n_rays) ? out_sem_id : NULL,
        (out_inst_id && n_inst >= n_rays) ? out_inst_id : NULL
    );
}

int32_t bigsky_gpu_hydro_fire_step(
    const BigskyHydroFireParams* params, uint64_t n_params,
    float* depth, uint64_t n_depth,
    float* mom_x, uint64_t n_mx,
    float* mom_y, uint64_t n_my,
    float* bed_z, uint64_t n_bed,
    float* sediment, uint64_t n_sed,
    float* foam, uint64_t n_foam,
    float* fuel_kg_m2, uint64_t n_fuel,
    float* moisture, uint64_t n_moist,
    float* temp_k, uint64_t n_temp,
    float* burn_frac, uint64_t n_burn,
    float* flame_intensity, uint64_t n_flame
) {
    if (read_cuda_mode() == 0) return -10;
    if (!params || n_params < 1) return -2;
    if (!ensure_cuda_loaded() || !g_fn_hydro_fire_step) return -11;
    uint64_t n_cells = (uint64_t)params[0].nx * (uint64_t)params[0].ny;
    if (n_cells == 0) return 0;
    return g_fn_hydro_fire_step(
        &params[0],
        (depth && n_depth >= n_cells) ? depth : NULL,
        (mom_x && n_mx >= n_cells) ? mom_x : NULL,
        (mom_y && n_my >= n_cells) ? mom_y : NULL,
        (bed_z && n_bed >= n_cells) ? bed_z : NULL,
        (sediment && n_sed >= n_cells) ? sediment : NULL,
        (foam && n_foam >= n_cells) ? foam : NULL,
        (fuel_kg_m2 && n_fuel >= n_cells) ? fuel_kg_m2 : NULL,
        (moisture && n_moist >= n_cells) ? moisture : NULL,
        (temp_k && n_temp >= n_cells) ? temp_k : NULL,
        (burn_frac && n_burn >= n_cells) ? burn_frac : NULL,
        (flame_intensity && n_flame >= n_cells) ? flame_intensity : NULL
    );
}

int32_t bigsky_gpu_micro_entities_step(
    const BigskyMicroEntityParams* params, uint64_t n_params,
    float* x, uint64_t nx,
    float* y, uint64_t ny,
    float* z, uint64_t nz,
    float* vx, uint64_t nvx,
    float* vy, uint64_t nvy,
    float* vz, uint64_t nvz,
    float* yaw, uint64_t nyaw,
    float* sway_x, uint64_t nsx,
    float* sway_y, uint64_t nsy,
    float* temp_k, uint64_t ntk,
    float* scorch, uint64_t nsc,
    const uint32_t* kind, uint64_t nkd,
    float* phase, uint64_t nph
) {
    if (read_cuda_mode() == 0) return -10;
    if (!params || n_params < 1) return -2;
    if (!ensure_cuda_loaded() || !g_fn_micro_step) return -11;
    uint64_t n = nx;
    n = min_u64(n, ny);
    n = min_u64(n, nz);
    n = min_u64(n, nvx);
    n = min_u64(n, nvy);
    n = min_u64(n, nvz);
    n = min_u64(n, nyaw);
    n = min_u64(n, nsx);
    n = min_u64(n, nsy);
    n = min_u64(n, ntk);
    n = min_u64(n, nsc);
    n = min_u64(n, nkd);
    n = min_u64(n, nph);
    if (n == 0) return 0;
    return g_fn_micro_step(
        n, &params[0],
        x, y, z, vx, vy, vz, yaw, sway_x, sway_y, temp_k, scorch, kind, phase
    );
}

uint64_t bigsky_gpu_micro_upload(
    const float* x, uint64_t nx,
    const float* y, uint64_t ny,
    const float* z, uint64_t nz,
    const float* vx, uint64_t nvx,
    const float* vy, uint64_t nvy,
    const float* vz, uint64_t nvz,
    const float* yaw, uint64_t nyaw,
    const float* sway_x, uint64_t nsx,
    const float* sway_y, uint64_t nsy,
    const float* temp_k, uint64_t ntk,
    const float* scorch, uint64_t nsc,
    const uint32_t* kind, uint64_t nkd,
    const float* phase, uint64_t nph
) {
    if (read_cuda_mode() == 0) return 0;
    if (!ensure_cuda_loaded() || !g_fn_micro_upload) return 0;
    uint64_t n = nx;
    n = min_u64(n, ny);
    n = min_u64(n, nz);
    n = min_u64(n, nvx);
    n = min_u64(n, nvy);
    n = min_u64(n, nvz);
    n = min_u64(n, nyaw);
    n = min_u64(n, nsx);
    n = min_u64(n, nsy);
    n = min_u64(n, ntk);
    n = min_u64(n, nsc);
    n = min_u64(n, nkd);
    n = min_u64(n, nph);
    if (n == 0) return 0;
    return g_fn_micro_upload(
        n, x, y, z, vx, vy, vz, yaw, sway_x, sway_y, temp_k, scorch, kind, phase
    );
}

int32_t bigsky_gpu_micro_step_resident(
    uint64_t micro_handle,
    const BigskyMicroEntityParams* params, uint64_t n_params
) {
    if (read_cuda_mode() == 0) return -10;
    if (!params || n_params < 1) return -2;
    if (!ensure_cuda_loaded() || !g_fn_micro_step_resident) return -11;
    return g_fn_micro_step_resident(micro_handle, &params[0]);
}

int32_t bigsky_gpu_micro_download(
    uint64_t micro_handle,
    float* x, uint64_t nx,
    float* y, uint64_t ny,
    float* z, uint64_t nz,
    float* vx, uint64_t nvx,
    float* vy, uint64_t nvy,
    float* vz, uint64_t nvz,
    float* yaw, uint64_t nyaw,
    float* sway_x, uint64_t nsx,
    float* sway_y, uint64_t nsy,
    float* temp_k, uint64_t ntk,
    float* scorch, uint64_t nsc,
    float* phase, uint64_t nph
) {
    if (read_cuda_mode() == 0) return -10;
    if (!ensure_cuda_loaded() || !g_fn_micro_download) return -11;
    return g_fn_micro_download(
        micro_handle,
        (x && nx > 0) ? x : NULL,
        (y && ny > 0) ? y : NULL,
        (z && nz > 0) ? z : NULL,
        (vx && nvx > 0) ? vx : NULL,
        (vy && nvy > 0) ? vy : NULL,
        (vz && nvz > 0) ? vz : NULL,
        (yaw && nyaw > 0) ? yaw : NULL,
        (sway_x && nsx > 0) ? sway_x : NULL,
        (sway_y && nsy > 0) ? sway_y : NULL,
        (temp_k && ntk > 0) ? temp_k : NULL,
        (scorch && nsc > 0) ? scorch : NULL,
        (phase && nph > 0) ? phase : NULL
    );
}

void bigsky_gpu_micro_free(uint64_t micro_handle) {
    if (micro_handle == 0) return;
    if (ensure_cuda_loaded() && g_fn_micro_free) {
        g_fn_micro_free(micro_handle);
    }
}

int32_t bigsky_gpu_sensor_post(
    const BigskySensorPostParams* params, uint64_t n_params,
    const float* in_rgb, uint64_t n_in_rgb,
    const float* in_nir, uint64_t n_in_nir,
    float* out_rgb_lin, uint64_t n_out_rgb_lin,
    float* out_nir_lin, uint64_t n_out_nir_lin,
    uint8_t* out_srgb_u8, uint64_t n_out_srgb,
    uint16_t* out_adc_u16, uint64_t n_out_adc
) {
    if (read_cuda_mode() == 0) return -10;
    if (!params || n_params < 1) return -2;
    if (!ensure_cuda_loaded() || !g_fn_sensor_post) return -11;
    uint64_t npx = (uint64_t)params[0].width * (uint64_t)params[0].height;
    if (npx == 0) return 0;
    if (!in_rgb || n_in_rgb < npx * 3ULL) return -2;
    return g_fn_sensor_post(
        &params[0],
        in_rgb,
        (in_nir && n_in_nir >= npx) ? in_nir : NULL,
        (out_rgb_lin && n_out_rgb_lin >= npx * 3ULL) ? out_rgb_lin : NULL,
        (out_nir_lin && n_out_nir_lin >= npx) ? out_nir_lin : NULL,
        (out_srgb_u8 && n_out_srgb >= npx * 3ULL) ? out_srgb_u8 : NULL,
        (out_adc_u16 && n_out_adc >= npx * 4ULL) ? out_adc_u16 : NULL
    );
}
