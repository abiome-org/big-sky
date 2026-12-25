#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * BigSky Lazy-dlopen Embree 4.4.0 + OIDN 2.3.3 + Sierra Scene Bridge Wrapper
 *
 * Loads `libbigsky_embree_oidn.so` and `libsierra_scene_bridge.so` on first use
 * via 5-step dlopen search, registers `bs_scene_get_desc` with Embree via
 * `bs_embree_register_scene_provider`, and adapts Blood's `(ptr, len)` slice
 * FFI ABI with zero per-ray heap allocation.
 * ============================================================================ */

typedef struct BsEmbreeHit {
    uint32_t hit;
    uint32_t inside;
    float    distance;
    float    offset;
    float    pos[3];
    float    geom_normal[3];
    float    local_pos[3];
    float    shade_normal[3];
    float    tangent[3];
    float    uv[2];
    float    attrs[8];
    uint32_t mat_idx;
    uint32_t part_id;
    uint32_t instance_id;
    float    tint_scale[3];
    float    nir_scale;
    float    inst_weathering;
    float    inst_moisture;
    float    inst_scorch;
    float    inst_snow;
    float    inst_char_temp_k;
    float    measured_rgbnir[4];
    float    albedo_blend;
    uint32_t is_curve;
    uint32_t has_tex;
    float    tex_albedo[3];
    float    tex_nir;
    float    tex_roughness;
    float    tex_metallic;
    float    tex_ao;
    float    tex_opacity;
    float    tex_emission[3];
    float    tex_tangent_normal[3];
    uint32_t tex_flags;
    uint32_t edge_mat_idx;
    float    edge_weight;
    float    burn_sev;
    float    ash_cover;
    float    debris_cover;
    float    hail_cover;
    float    snow_cover;
    float    wheel_track;
    uint32_t is_paving;
} BsEmbreeHit;

_Static_assert(sizeof(BsEmbreeHit) == 288, "BsEmbreeHit must be 288 bytes");

typedef struct BsSierraMaterial {
    uint32_t id;
    uint32_t mat_class;
    uint32_t micro_detail;
    uint32_t flags;
    float    reflectance[12];
    float    transmittance[12];
    float    roughness;
    float    roughness_variation;
    float    ior;
    float    metallic;
    float    coat_weight;
    float    coat_roughness;
    float    bump_strength;
    float    bump_scale;
    float    weathering_tint[3];
    float    moisture_darkening;
    float    thermal_emissivity;
    float    density_kg_m3;
    float    specific_heat_j_kgk;
    float    combustibility;
    float    anisotropy;
    float    subsurface;
    int32_t  tex_idx;
    uint32_t pad;
} BsSierraMaterial;

_Static_assert(sizeof(BsSierraMaterial) == 192, "BsSierraMaterial must be 192 bytes");

typedef int32_t (*fn_bs_scene_get_desc_t)(uint64_t, void*);
typedef void (*fn_bs_embree_register_provider_t)(fn_bs_scene_get_desc_t);
typedef uint64_t (*fn_bs_embree_device_new_t)(void);
typedef void (*fn_bs_embree_device_free_t)(uint64_t);
typedef uint64_t (*fn_bs_embree_scene_from_sierra_t)(uint64_t, uint64_t, const double*, int32_t);
typedef void (*fn_bs_embree_scene_free_t)(uint64_t);
typedef void (*fn_bs_embree_scene_bounds_t)(uint64_t, float*, float*);
typedef void (*fn_bs_embree_scene_counts_t)(uint64_t, uint64_t*, uint64_t*);
typedef int32_t (*fn_bs_embree_intersect1_t)(uint64_t, const float*, const float*, float, float, BsEmbreeHit*);
typedef int32_t (*fn_bs_embree_occluded1_t)(uint64_t, const float*, const float*, float, float);
typedef int32_t (*fn_bs_oidn_cuda_avail_t)(void);
typedef int32_t (*fn_bs_oidn_last_cuda_t)(void);
typedef int32_t (*fn_bs_oidn_denoise_ex_t)(
    uint32_t, uint32_t, int32_t,
    const float*, const float*, const float*,
    const float*, const float*,
    float*, float*);
typedef void (*fn_bs_oidn_shutdown_t)(void);
typedef const char* (*fn_bs_last_error_t)(void);

typedef uint64_t (*fn_bs_scene_load_asset_t)(const char*, uint64_t, const char*, const float*, int32_t);
typedef uint64_t (*fn_bs_scene_load_tile_t)(const char*, const char*);
typedef void (*fn_bs_scene_free_t)(uint64_t);
typedef uint64_t (*fn_bs_scene_mat_count_t)(uint64_t);
typedef int32_t (*fn_bs_scene_copy_mats_t)(uint64_t, void*, uint64_t);
typedef int32_t (*fn_bs_scene_default_cam_ex_t)(
    uint64_t, const char*, int32_t, int32_t, float,
    double*, double*, float*, float*, float*, int32_t*);
typedef int32_t (*fn_bs_scene_stats_t)(
    uint64_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*);

static _Atomic int g_embree_init_state = 0; /* 0=uninit, 1=initing, 2=unavailable, 3=ready */
static void* g_embree_dl = NULL;
static void* g_scene_dl = NULL;

static fn_bs_embree_register_provider_t g_eb_register_provider = NULL;
static fn_bs_embree_device_new_t        g_eb_device_new = NULL;
static fn_bs_embree_device_free_t       g_eb_device_free = NULL;
static fn_bs_embree_scene_from_sierra_t g_eb_scene_from_sierra = NULL;
static fn_bs_embree_scene_free_t        g_eb_scene_free = NULL;
static fn_bs_embree_scene_bounds_t      g_eb_scene_bounds = NULL;
static fn_bs_embree_scene_bounds_t      g_eb_backdrop_bounds = NULL;
static fn_bs_embree_scene_counts_t      g_eb_scene_counts = NULL;
static fn_bs_embree_intersect1_t        g_eb_intersect1 = NULL;
static fn_bs_embree_occluded1_t         g_eb_occluded1 = NULL;
static fn_bs_oidn_cuda_avail_t          g_eb_oidn_cuda_avail = NULL;
static fn_bs_oidn_last_cuda_t           g_eb_oidn_last_cuda = NULL;
static fn_bs_oidn_denoise_ex_t          g_eb_oidn_denoise_ex = NULL;
static fn_bs_oidn_shutdown_t            g_eb_oidn_shutdown = NULL;
static fn_bs_last_error_t               g_eb_last_error = NULL;

static fn_bs_scene_get_desc_t           g_sc_get_desc = NULL;
static fn_bs_scene_load_asset_t         g_sc_load_asset = NULL;
static fn_bs_scene_load_tile_t          g_sc_load_tile = NULL;
static fn_bs_scene_free_t               g_sc_free = NULL;
static fn_bs_scene_mat_count_t          g_sc_mat_count = NULL;
static fn_bs_scene_copy_mats_t          g_sc_copy_mats = NULL;
static fn_bs_scene_default_cam_ex_t     g_sc_default_cam_ex = NULL;
static fn_bs_scene_stats_t              g_sc_stats = NULL;
static fn_bs_last_error_t               g_sc_last_error = NULL;

static void* try_dlopen_lib(const char* env_var, const char* lib_name) {
    /* 1. Explicit environment override */
    if (env_var) {
        const char* env_lib = getenv(env_var);
        if (env_lib && env_lib[0]) {
            void* h = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL);
            if (h) return h;
        }
    }
    /* 2. Alongside the loaded binary (dladdr) */
    Dl_info info;
    if (dladdr((const void*)&try_dlopen_lib, &info) && info.dli_fname) {
        const char* slash = strrchr(info.dli_fname, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - info.dli_fname);
            size_t name_len = strlen(lib_name);
            char path[1024];
            if (dir_len + 1 + name_len + 1 < sizeof(path)) {
                memcpy(path, info.dli_fname, dir_len);
                path[dir_len] = '/';
                memcpy(path + dir_len + 1, lib_name, name_len + 1);
                void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    /* 3. ./build/<lib_name> */
    {
        char path[512];
        snprintf(path, sizeof(path), "./build/%s", lib_name);
        void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    /* 4. Bare dynamic linker search */
    return dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
}

static int ensure_embree_loaded(void) {
    int st = atomic_load_explicit(&g_embree_init_state, memory_order_acquire);
    if (st == 3) return 1;
    if (st == 2) return 0;

    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_embree_init_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        void* he = try_dlopen_lib("BIGSKY_EMBREE_BRIDGE_LIB", "libbigsky_embree_oidn.so");
        void* hs = try_dlopen_lib("BIGSKY_SCENE_BRIDGE_LIB", "libsierra_scene_bridge.so");
        int ok = 0;
        if (he && hs) {
            g_eb_register_provider = (fn_bs_embree_register_provider_t)dlsym(he, "bs_embree_register_scene_provider");
            g_eb_device_new        = (fn_bs_embree_device_new_t)dlsym(he, "bs_embree_device_new");
            g_eb_device_free       = (fn_bs_embree_device_free_t)dlsym(he, "bs_embree_device_free");
            g_eb_scene_from_sierra = (fn_bs_embree_scene_from_sierra_t)dlsym(he, "bs_embree_scene_from_sierra_handle");
            g_eb_scene_free        = (fn_bs_embree_scene_free_t)dlsym(he, "bs_embree_scene_free");
            g_eb_scene_bounds      = (fn_bs_embree_scene_bounds_t)dlsym(he, "bs_embree_scene_bounds");
            g_eb_backdrop_bounds   = (fn_bs_embree_scene_bounds_t)dlsym(he, "bs_embree_scene_backdrop_bounds");
            g_eb_scene_counts      = (fn_bs_embree_scene_counts_t)dlsym(he, "bs_embree_scene_counts");
            g_eb_intersect1        = (fn_bs_embree_intersect1_t)dlsym(he, "bs_embree_intersect1");
            g_eb_occluded1         = (fn_bs_embree_occluded1_t)dlsym(he, "bs_embree_occluded1");
            g_eb_oidn_cuda_avail   = (fn_bs_oidn_cuda_avail_t)dlsym(he, "bs_oidn_cuda_available");
            g_eb_oidn_last_cuda    = (fn_bs_oidn_last_cuda_t)dlsym(he, "bs_oidn_last_used_cuda");
            g_eb_oidn_denoise_ex   = (fn_bs_oidn_denoise_ex_t)dlsym(he, "bs_oidn_denoise_ex");
            g_eb_oidn_shutdown     = (fn_bs_oidn_shutdown_t)dlsym(he, "bs_oidn_shutdown");
            g_eb_last_error        = (fn_bs_last_error_t)dlsym(he, "bs_embree_oidn_last_error");

            g_sc_get_desc          = (fn_bs_scene_get_desc_t)dlsym(hs, "bs_scene_get_desc");
            g_sc_load_asset        = (fn_bs_scene_load_asset_t)dlsym(hs, "bs_scene_load_asset");
            g_sc_load_tile         = (fn_bs_scene_load_tile_t)dlsym(hs, "bs_scene_load_tile");
            g_sc_free              = (fn_bs_scene_free_t)dlsym(hs, "bs_scene_free");
            g_sc_mat_count         = (fn_bs_scene_mat_count_t)dlsym(hs, "bs_scene_material_count");
            g_sc_copy_mats         = (fn_bs_scene_copy_mats_t)dlsym(hs, "bs_scene_copy_materials");
            g_sc_default_cam_ex    = (fn_bs_scene_default_cam_ex_t)dlsym(hs, "bs_scene_default_camera_ex");
            g_sc_stats             = (fn_bs_scene_stats_t)dlsym(hs, "bs_scene_stats");
            g_sc_last_error        = (fn_bs_last_error_t)dlsym(hs, "bs_scene_last_error");

            if (g_eb_register_provider && g_sc_get_desc && g_eb_intersect1 &&
                g_eb_occluded1 && g_eb_scene_from_sierra && g_sc_load_asset && g_sc_load_tile) {
                g_eb_register_provider(g_sc_get_desc);
                g_embree_dl = he;
                g_scene_dl = hs;
                ok = 1;
            }
        }
        atomic_store_explicit(&g_embree_init_state, ok ? 3 : 2, memory_order_release);
        return ok;
    }
    while ((st = atomic_load_explicit(&g_embree_init_state, memory_order_acquire)) == 1) {
        /* wait for one-time lazy dlopen */
    }
    return st == 3;
}

static char* slice_to_cstr(const uint8_t* ptr, uint64_t len, char* stack_buf, size_t stack_cap, int* need_free) {
    *need_free = 0;
    if (!ptr || len == 0) return NULL;
    if ((size_t)len < stack_cap) {
        memcpy(stack_buf, ptr, (size_t)len);
        stack_buf[len] = '\0';
        return stack_buf;
    }
    char* heap = (char*)malloc((size_t)len + 1);
    if (!heap) return NULL;
    memcpy(heap, ptr, (size_t)len);
    heap[len] = '\0';
    *need_free = 1;
    return heap;
}

static int32_t copy_cstr_out(const char* src, uint8_t* out_buf, uint64_t cap) {
    if (!src || !out_buf || cap == 0) return 0;
    size_t len = strlen(src);
    if (len >= (size_t)cap) len = (size_t)cap - 1;
    memcpy(out_buf, src, len);
    out_buf[len] = '\0';
    return (int32_t)len;
}

/* ============================================================================
 * Exported Blood FFI Functions (`bs_ffi_*`, authorized by `"bs_*"` in package.blood)
 * ============================================================================ */

int32_t bs_ffi_available(void) {
    return ensure_embree_loaded() ? 1 : 0;
}

uint64_t bs_ffi_embree_device_new(void) {
    if (!ensure_embree_loaded() || !g_eb_device_new) return 0;
    return g_eb_device_new();
}

void bs_ffi_embree_device_free(uint64_t dev) {
    if (!ensure_embree_loaded() || !g_eb_device_free) return;
    g_eb_device_free(dev);
}

uint64_t bs_ffi_embree_scene_from_sierra_handle(
    uint64_t dev,
    uint64_t sierra_scene_handle,
    double anchor_x,
    double anchor_y,
    double anchor_z,
    int32_t enable_visibility_filter)
{
    if (!ensure_embree_loaded() || !g_eb_scene_from_sierra) return 0;
    double anchor[3] = {anchor_x, anchor_y, anchor_z};
    return g_eb_scene_from_sierra(dev, sierra_scene_handle, anchor, enable_visibility_filter);
}

void bs_ffi_embree_scene_free(uint64_t embree_scene) {
    if (!ensure_embree_loaded() || !g_eb_scene_free) return;
    g_eb_scene_free(embree_scene);
}

void bs_ffi_embree_scene_bounds(
    uint64_t embree_scene,
    float* out_min3, uint64_t n_min,
    float* out_max3, uint64_t n_max)
{
    if (!ensure_embree_loaded() || !g_eb_scene_bounds) return;
    if (!out_min3 || n_min < 3 || !out_max3 || n_max < 3) return;
    g_eb_scene_bounds(embree_scene, out_min3, out_max3);
}

void bs_ffi_embree_scene_backdrop_bounds(
    uint64_t embree_scene,
    float* out_min3, uint64_t n_min,
    float* out_max3, uint64_t n_max)
{
    if (!ensure_embree_loaded() || !g_eb_backdrop_bounds) return;
    if (!out_min3 || n_min < 3 || !out_max3 || n_max < 3) return;
    g_eb_backdrop_bounds(embree_scene, out_min3, out_max3);
}

void bs_ffi_embree_scene_counts(
    uint64_t embree_scene,
    uint64_t* out_counts2, uint64_t n_counts)
{
    if (!ensure_embree_loaded() || !g_eb_scene_counts) return;
    if (!out_counts2 || n_counts < 2) return;
    uint64_t root_i = 0, child_i = 0;
    g_eb_scene_counts(embree_scene, &root_i, &child_i);
    out_counts2[0] = root_i;
    out_counts2[1] = child_i;
}

int32_t bs_ffi_embree_intersect1(
    uint64_t embree_scene,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float tnear, float tfar,
    BsEmbreeHit* out_hit, uint64_t out_len)
{
    if (!out_hit || out_len == 0) return -1;
    if (!ensure_embree_loaded() || !g_eb_intersect1) {
        memset(out_hit, 0, sizeof(*out_hit));
        return -1;
    }
    float orig[3] = {ox, oy, oz};
    float dir[3] = {dx, dy, dz};
    return g_eb_intersect1(embree_scene, orig, dir, tnear, tfar, out_hit);
}

int32_t bs_ffi_embree_occluded1(
    uint64_t embree_scene,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float tnear, float tfar)
{
    if (!ensure_embree_loaded() || !g_eb_occluded1) return 0;
    float orig[3] = {ox, oy, oz};
    float dir[3] = {dx, dy, dz};
    return g_eb_occluded1(embree_scene, orig, dir, tnear, tfar);
}

int32_t bs_ffi_oidn_cuda_available(void) {
    if (!ensure_embree_loaded() || !g_eb_oidn_cuda_avail) return 0;
    return g_eb_oidn_cuda_avail();
}

int32_t bs_ffi_oidn_last_used_cuda(void) {
    if (!ensure_embree_loaded() || !g_eb_oidn_last_cuda) return 0;
    return g_eb_oidn_last_cuda();
}

int32_t bs_ffi_oidn_denoise_ex(
    uint32_t width,
    uint32_t height,
    int32_t use_cuda,
    const float* color_rgb, uint64_t color_len,
    const float* albedo_rgb, uint64_t albedo_len,
    const float* normal_xyz, uint64_t normal_len,
    const float* nir_opt, uint64_t nir_len,
    const float* cloud_op_opt, uint64_t cloud_op_len,
    float* out_rgb, uint64_t out_rgb_len,
    float* out_nir_opt, uint64_t out_nir_len)
{
    if (!ensure_embree_loaded() || !g_eb_oidn_denoise_ex) return -1;
    uint64_t pixels = (uint64_t)width * (uint64_t)height;
    if (pixels == 0 || !color_rgb || color_len < pixels * 3u || !out_rgb || out_rgb_len < pixels * 3u) {
        return -1;
    }
    const float* alb_p = (albedo_rgb && albedo_len >= pixels * 3u) ? albedo_rgb : NULL;
    const float* nrm_p = (normal_xyz && normal_len >= pixels * 3u) ? normal_xyz : NULL;
    const float* nir_p = (nir_opt && nir_len >= pixels && out_nir_opt && out_nir_len >= pixels) ? nir_opt : NULL;
    float* out_nir_p   = nir_p ? out_nir_opt : NULL;
    const float* cld_p = (cloud_op_opt && cloud_op_len >= pixels) ? cloud_op_opt : NULL;
    return g_eb_oidn_denoise_ex(
        width, height, use_cuda,
        color_rgb, alb_p, nrm_p,
        nir_p, cld_p,
        out_rgb, out_nir_p);
}

void bs_ffi_oidn_shutdown(void) {
    if (!ensure_embree_loaded() || !g_eb_oidn_shutdown) return;
    g_eb_oidn_shutdown();
}

uint64_t bs_ffi_scene_load_asset(
    const uint8_t* path_ptr, uint64_t path_len,
    uint64_t seed,
    const uint8_t* kv_ptr, uint64_t kv_len,
    const float* env7_ptr, uint64_t env7_len,
    int32_t with_terrain_hint)
{
    if (!ensure_embree_loaded() || !g_sc_load_asset) return 0;
    char pbuf[512];
    char kvbuf[512];
    int nf_p = 0, nf_kv = 0;
    char* path_c = slice_to_cstr(path_ptr, path_len, pbuf, sizeof(pbuf), &nf_p);
    if (!path_c) return 0;
    char* kv_c = slice_to_cstr(kv_ptr, kv_len, kvbuf, sizeof(kvbuf), &nf_kv);
    const float* env_p = (env7_ptr && env7_len >= 7u) ? env7_ptr : NULL;
    uint64_t h = g_sc_load_asset(path_c, seed, kv_c, env_p, with_terrain_hint);
    if (nf_p) free(path_c);
    if (nf_kv) free(kv_c);
    return h;
}

uint64_t bs_ffi_scene_load_tile(
    const uint8_t* tile_ptr, uint64_t tile_len,
    const uint8_t* know_ptr, uint64_t know_len)
{
    if (!ensure_embree_loaded() || !g_sc_load_tile) return 0;
    char tbuf[512];
    char kbuf[512];
    int nf_t = 0, nf_k = 0;
    char* tile_c = slice_to_cstr(tile_ptr, tile_len, tbuf, sizeof(tbuf), &nf_t);
    if (!tile_c) return 0;
    char* know_c = slice_to_cstr(know_ptr, know_len, kbuf, sizeof(kbuf), &nf_k);
    uint64_t h = g_sc_load_tile(tile_c, know_c);
    if (nf_t) free(tile_c);
    if (nf_k) free(know_c);
    return h;
}

void bs_ffi_scene_free(uint64_t handle) {
    if (!ensure_embree_loaded() || !g_sc_free) return;
    g_sc_free(handle);
}

uint64_t bs_ffi_scene_material_count(uint64_t handle) {
    if (!ensure_embree_loaded() || !g_sc_mat_count) return 0;
    return g_sc_mat_count(handle);
}

int32_t bs_ffi_scene_copy_materials(
    uint64_t handle,
    BsSierraMaterial* out_mats, uint64_t max_mats)
{
    if (!ensure_embree_loaded() || !g_sc_copy_mats) return -1;
    if (!out_mats || max_mats == 0) return 0;
    return g_sc_copy_mats(handle, (void*)out_mats, max_mats);
}

int32_t bs_ffi_scene_default_camera_ex(
    uint64_t handle,
    const uint8_t* view_ptr, uint64_t view_len,
    int32_t width,
    int32_t height,
    float vfov_override_deg,
    double* out_pos_look6, uint64_t n_pl,
    float* out_up_vfov_gsd5, uint64_t n_uvg,
    int32_t* out_ortho1, uint64_t n_o)
{
    if (!ensure_embree_loaded() || !g_sc_default_cam_ex) return -1;
    if (!out_pos_look6 || n_pl < 6 || !out_up_vfov_gsd5 || n_uvg < 5 || !out_ortho1 || n_o < 1) {
        return -1;
    }
    char vbuf[64];
    int nf_v = 0;
    char* view_c = slice_to_cstr(view_ptr, view_len, vbuf, sizeof(vbuf), &nf_v);
    double pos[3] = {0, 0, 0};
    double look[3] = {0, 0, 0};
    float up[3] = {0, 0, 1};
    float vfov = 38.0f;
    float gsd = 0.0f;
    int32_t ortho = 0;
    int32_t rc = g_sc_default_cam_ex(
        handle, view_c, width, height, vfov_override_deg,
        pos, look, up, &vfov, &gsd, &ortho);
    if (nf_v) free(view_c);
    if (rc != 0) return rc;
    out_pos_look6[0] = pos[0];
    out_pos_look6[1] = pos[1];
    out_pos_look6[2] = pos[2];
    out_pos_look6[3] = look[0];
    out_pos_look6[4] = look[1];
    out_pos_look6[5] = look[2];
    out_up_vfov_gsd5[0] = up[0];
    out_up_vfov_gsd5[1] = up[1];
    out_up_vfov_gsd5[2] = up[2];
    out_up_vfov_gsd5[3] = vfov;
    out_up_vfov_gsd5[4] = gsd;
    out_ortho1[0] = ortho;
    return 0;
}

int32_t bs_ffi_scene_stats(uint64_t handle, uint64_t* out_stats5, uint64_t n_stats) {
    if (!ensure_embree_loaded() || !g_sc_stats) return -1;
    if (!out_stats5 || n_stats < 5) return -1;
    return g_sc_stats(
        handle,
        &out_stats5[0],
        &out_stats5[1],
        &out_stats5[2],
        &out_stats5[3],
        &out_stats5[4]);
}

int32_t bs_ffi_last_error(uint8_t* out_buf, uint64_t cap) {
    if (!ensure_embree_loaded()) {
        return copy_cstr_out("libbigsky_embree_oidn.so or libsierra_scene_bridge.so not loaded", out_buf, cap);
    }
    const char* se = g_sc_last_error ? g_sc_last_error() : "";
    if (se && se[0]) return copy_cstr_out(se, out_buf, cap);
    const char* ee = g_eb_last_error ? g_eb_last_error() : "";
    return copy_cstr_out(ee ? ee : "", out_buf, cap);
}
