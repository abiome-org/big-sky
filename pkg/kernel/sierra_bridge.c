#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * BigSky Lazy-dlopen Sierra 475-Asset Bridge (`libsierra_asset_bridge.so`)
 *
 * Matches `c_bridge/sierra_asset_bridge.h` 1:1 while adapting Blood's
 * `(ptr, uint64_t len)` slice FFI convention and safely NUL-terminating paths.
 * ============================================================================ */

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

typedef struct SierraFlatMesh {
    uint64_t             tri_count;
    const BigskyTriPrim* tris;
    float                bounds_min[3];
    float                bounds_max[3];
    double               estimated_mass_kg;
    uint64_t             mesh_tri_count;
    uint64_t             curve_tri_count;
    uint32_t             part_count;
    uint32_t             flags;
} SierraFlatMesh;

_Static_assert(sizeof(BigskyTriPrim) == 104, "BigskyTriPrim must be 104 bytes");

typedef int32_t     (*fn_sierra_available_t)(void);
typedef int32_t     (*fn_sierra_default_assets_dir_t)(char*, uint64_t);
typedef int32_t     (*fn_sierra_count_assets_t)(const char*);
typedef int32_t     (*fn_sierra_list_assets_t)(const char*, char*, uint64_t);
typedef int32_t     (*fn_sierra_probe_asset_t)(const char*, char*, uint64_t);
typedef uint64_t    (*fn_sierra_generate_t)(
    const char*, uint64_t, float, float, float, float, float, float, const char*
);
typedef uint64_t    (*fn_sierra_tri_count_t)(uint64_t);
typedef int32_t     (*fn_sierra_copy_tris_t)(
    uint64_t,
    float*, float*, float*,
    float*, float*, float*,
    float*, float*, float*,
    uint32_t*, uint32_t*, uint64_t
);
typedef int32_t     (*fn_sierra_copy_interleaved_t)(uint64_t, void*, uint64_t);
typedef int32_t     (*fn_sierra_view_flat_mesh_t)(uint64_t, SierraFlatMesh*);
typedef int32_t     (*fn_sierra_get_bounds_t)(uint64_t, float*, float*, double*);
typedef int32_t     (*fn_sierra_get_asset_meta_t)(uint64_t, char*, uint64_t);
typedef void        (*fn_sierra_free_t)(uint64_t);
typedef int32_t     (*fn_sierra_knowledge_counts_t)(const char*, int32_t*, int32_t*);
typedef int32_t     (*fn_sierra_knowledge_list_json_t)(const char*, char*, uint64_t);
typedef const char* (*fn_sierra_last_error_t)(void);

static _Atomic int g_sierra_init_state = 0; /* 0=uninit, 1=initing, 2=unavailable, 3=ready */
static void* g_sierra_dl = NULL;

static fn_sierra_available_t           g_sb_avail = NULL;
static fn_sierra_default_assets_dir_t  g_sb_default_dir = NULL;
static fn_sierra_count_assets_t        g_sb_count = NULL;
static fn_sierra_list_assets_t         g_sb_list = NULL;
static fn_sierra_probe_asset_t         g_sb_probe = NULL;
static fn_sierra_generate_t            g_sb_generate = NULL;
static fn_sierra_tri_count_t           g_sb_tri_count = NULL;
static fn_sierra_copy_tris_t           g_sb_copy_tris = NULL;
static fn_sierra_copy_interleaved_t    g_sb_copy_interleaved = NULL;
static fn_sierra_view_flat_mesh_t      g_sb_view_flat = NULL;
static fn_sierra_get_bounds_t          g_sb_get_bounds = NULL;
static fn_sierra_get_asset_meta_t      g_sb_get_meta = NULL;
static fn_sierra_free_t                g_sb_free = NULL;
static fn_sierra_knowledge_counts_t    g_sb_know_counts = NULL;
static fn_sierra_knowledge_list_json_t g_sb_know_mats = NULL;
static fn_sierra_knowledge_list_json_t g_sb_know_species = NULL;
static fn_sierra_last_error_t          g_sb_last_error = NULL;

static void* try_dlopen_sierra(void) {
    /* 1. $BIGSKY_SIERRA_BRIDGE_LIB */
    const char* env_lib = getenv("BIGSKY_SIERRA_BRIDGE_LIB");
    if (env_lib && env_lib[0]) {
        void* h = dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    /* 2. Alongside the loaded binary (dladdr) */
    Dl_info info;
    if (dladdr((const void*)&try_dlopen_sierra, &info) && info.dli_fname) {
        const char* slash = strrchr(info.dli_fname, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - info.dli_fname);
            char path[1024];
            if (dir_len + 40 < sizeof(path)) {
                memcpy(path, info.dli_fname, dir_len);
                strcpy(path + dir_len, "/libsierra_asset_bridge.so");
                void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    /* 3. ./build/libsierra_asset_bridge.so */
    void* h = dlopen("./build/libsierra_asset_bridge.so", RTLD_LAZY | RTLD_LOCAL);
    if (h) return h;
    /* 4. Standard dynamic linker search */
    return dlopen("libsierra_asset_bridge.so", RTLD_LAZY | RTLD_LOCAL);
}

static int ensure_sierra_loaded(void) {
    int st = atomic_load_explicit(&g_sierra_init_state, memory_order_acquire);
    if (st == 3) return 1;
    if (st == 2) return 0;

    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_sierra_init_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        void* h = try_dlopen_sierra();
        int ok = 0;
        if (h) {
            g_sb_avail            = (fn_sierra_available_t)dlsym(h, "sierra_bridge_available");
            g_sb_default_dir      = (fn_sierra_default_assets_dir_t)dlsym(h, "sierra_bridge_default_assets_dir");
            g_sb_count            = (fn_sierra_count_assets_t)dlsym(h, "sierra_bridge_count_assets");
            g_sb_list             = (fn_sierra_list_assets_t)dlsym(h, "sierra_bridge_list_assets");
            g_sb_probe            = (fn_sierra_probe_asset_t)dlsym(h, "sierra_bridge_probe_asset");
            g_sb_generate         = (fn_sierra_generate_t)dlsym(h, "sierra_bridge_generate");
            g_sb_tri_count        = (fn_sierra_tri_count_t)dlsym(h, "sierra_bridge_tri_count");
            g_sb_copy_tris        = (fn_sierra_copy_tris_t)dlsym(h, "sierra_bridge_copy_tris");
            g_sb_copy_interleaved = (fn_sierra_copy_interleaved_t)dlsym(h, "sierra_bridge_copy_interleaved_tris");
            g_sb_view_flat        = (fn_sierra_view_flat_mesh_t)dlsym(h, "sierra_bridge_view_flat_mesh");
            g_sb_get_bounds       = (fn_sierra_get_bounds_t)dlsym(h, "sierra_bridge_get_bounds");
            g_sb_get_meta         = (fn_sierra_get_asset_meta_t)dlsym(h, "sierra_bridge_get_asset_meta");
            g_sb_free             = (fn_sierra_free_t)dlsym(h, "sierra_bridge_free");
            g_sb_know_counts      = (fn_sierra_knowledge_counts_t)dlsym(h, "sierra_bridge_knowledge_counts");
            g_sb_know_mats        = (fn_sierra_knowledge_list_json_t)dlsym(h, "sierra_bridge_knowledge_list_materials_json");
            g_sb_know_species     = (fn_sierra_knowledge_list_json_t)dlsym(h, "sierra_bridge_knowledge_list_species_json");
            g_sb_last_error       = (fn_sierra_last_error_t)dlsym(h, "sierra_bridge_last_error");

            if (g_sb_avail && g_sb_avail() == 1) {
                g_sierra_dl = h;
                ok = 1;
            }
        }
        atomic_store_explicit(&g_sierra_init_state, ok ? 3 : 2, memory_order_release);
        return ok;
    }
    while ((st = atomic_load_explicit(&g_sierra_init_state, memory_order_acquire)) == 1) {
        /* wait for one-time lazy dlopen */
    }
    return st == 3;
}

/* Safely NUL-terminate a Blood `[u8]` slice. Returns NULL when empty. */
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

/* ============================================================================
 * Exported Blood FFI Functions (`bigsky_sierra_*`)
 * ============================================================================ */

int32_t bigsky_sierra_available(void) {
    return ensure_sierra_loaded() ? 1 : 0;
}

int32_t bigsky_sierra_default_assets_dir(uint8_t* out_path, uint64_t cap) {
    if (!ensure_sierra_loaded() || !g_sb_default_dir) return -1;
    return g_sb_default_dir((out_path && cap > 0) ? (char*)out_path : NULL, cap);
}

int32_t bigsky_sierra_count_assets(const uint8_t* dir_ptr, uint64_t dir_len) {
    if (!ensure_sierra_loaded() || !g_sb_count) return -1;
    char sbuf[512];
    int nf = 0;
    char* dir_c = slice_to_cstr(dir_ptr, dir_len, sbuf, sizeof(sbuf), &nf);
    int32_t rc = g_sb_count(dir_c);
    if (nf) free(dir_c);
    return rc;
}

int32_t bigsky_sierra_list_assets(
    const uint8_t* dir_ptr, uint64_t dir_len,
    uint8_t* out_json, uint64_t cap
) {
    if (!ensure_sierra_loaded() || !g_sb_list) return -1;
    char sbuf[512];
    int nf = 0;
    char* dir_c = slice_to_cstr(dir_ptr, dir_len, sbuf, sizeof(sbuf), &nf);
    int32_t rc = g_sb_list(dir_c, (out_json && cap > 0) ? (char*)out_json : NULL, cap);
    if (nf) free(dir_c);
    return rc;
}

int32_t bigsky_sierra_probe_asset(
    const uint8_t* path_ptr, uint64_t path_len,
    uint8_t* out_json, uint64_t cap
) {
    if (!ensure_sierra_loaded() || !g_sb_probe) return -1;
    char sbuf[512];
    int nf = 0;
    char* path_c = slice_to_cstr(path_ptr, path_len, sbuf, sizeof(sbuf), &nf);
    if (!path_c) return -1;
    int32_t rc = g_sb_probe(path_c, (out_json && cap > 0) ? (char*)out_json : NULL, cap);
    if (nf) free(path_c);
    return rc;
}

uint64_t bigsky_sierra_generate(
    const uint8_t* path_ptr, uint64_t path_len,
    uint64_t seed,
    float age,
    float moisture,
    float weathering,
    float burn_severity,
    float snow_load,
    float season,
    const uint8_t* params_ptr, uint64_t params_len
) {
    if (!ensure_sierra_loaded() || !g_sb_generate) return 0;
    char pbuf[512];
    char kvbuf[512];
    int nf_p = 0;
    int nf_kv = 0;
    char* path_c = slice_to_cstr(path_ptr, path_len, pbuf, sizeof(pbuf), &nf_p);
    if (!path_c) return 0;
    char* kv_c = slice_to_cstr(params_ptr, params_len, kvbuf, sizeof(kvbuf), &nf_kv);
    uint64_t handle = g_sb_generate(
        path_c, seed, age, moisture, weathering, burn_severity, snow_load, season, kv_c
    );
    if (nf_p) free(path_c);
    if (nf_kv) free(kv_c);
    return handle;
}

uint64_t bigsky_sierra_tri_count(uint64_t handle) {
    if (!ensure_sierra_loaded() || !g_sb_tri_count) return 0;
    return g_sb_tri_count(handle);
}

int32_t bigsky_sierra_copy_interleaved_tris(
    uint64_t handle,
    BigskyTriPrim* out_tris, uint64_t max_tris
) {
    if (!ensure_sierra_loaded() || !g_sb_copy_interleaved) return -1;
    if (!out_tris || max_tris == 0) return 0;
    return g_sb_copy_interleaved(handle, (void*)out_tris, max_tris);
}

int32_t bigsky_sierra_copy_tris(
    uint64_t handle,
    float* out_v0, uint64_t nv0,
    float* out_v1, uint64_t nv1,
    float* out_v2, uint64_t nv2,
    float* out_n0, uint64_t nn0,
    float* out_n1, uint64_t nn1,
    float* out_n2, uint64_t nn2,
    float* out_uv0, uint64_t nuv0,
    float* out_uv1, uint64_t nuv1,
    float* out_uv2, uint64_t nuv2,
    uint32_t* out_mat_id, uint64_t nmat,
    uint32_t* out_sem_id, uint64_t nsem,
    uint64_t max_tris
) {
    if (!ensure_sierra_loaded() || !g_sb_copy_tris) return -1;
    if (max_tris == 0) return 0;
    return g_sb_copy_tris(
        handle,
        (out_v0 && nv0 >= max_tris * 3ULL) ? out_v0 : NULL,
        (out_v1 && nv1 >= max_tris * 3ULL) ? out_v1 : NULL,
        (out_v2 && nv2 >= max_tris * 3ULL) ? out_v2 : NULL,
        (out_n0 && nn0 >= max_tris * 3ULL) ? out_n0 : NULL,
        (out_n1 && nn1 >= max_tris * 3ULL) ? out_n1 : NULL,
        (out_n2 && nn2 >= max_tris * 3ULL) ? out_n2 : NULL,
        (out_uv0 && nuv0 >= max_tris * 2ULL) ? out_uv0 : NULL,
        (out_uv1 && nuv1 >= max_tris * 2ULL) ? out_uv1 : NULL,
        (out_uv2 && nuv2 >= max_tris * 2ULL) ? out_uv2 : NULL,
        (out_mat_id && nmat >= max_tris) ? out_mat_id : NULL,
        (out_sem_id && nsem >= max_tris) ? out_sem_id : NULL,
        max_tris
    );
}

int32_t bigsky_sierra_get_bounds(
    uint64_t handle,
    float* out_min3, uint64_t n_min,
    float* out_max3, uint64_t n_max,
    double* out_mass_kg, uint64_t n_mass
) {
    if (!ensure_sierra_loaded() || !g_sb_get_bounds) return -1;
    return g_sb_get_bounds(
        handle,
        (out_min3 && n_min >= 3ULL) ? out_min3 : NULL,
        (out_max3 && n_max >= 3ULL) ? out_max3 : NULL,
        (out_mass_kg && n_mass >= 1ULL) ? out_mass_kg : NULL
    );
}

int32_t bigsky_sierra_get_asset_meta(uint64_t handle, uint8_t* out_json, uint64_t cap) {
    if (!ensure_sierra_loaded() || !g_sb_get_meta) return -1;
    return g_sb_get_meta(handle, (out_json && cap > 0) ? (char*)out_json : NULL, cap);
}

void bigsky_sierra_free(uint64_t handle) {
    if (handle == 0) return;
    if (ensure_sierra_loaded() && g_sb_free) {
        g_sb_free(handle);
    }
}

int32_t bigsky_sierra_knowledge_counts(
    const uint8_t* dir_ptr, uint64_t dir_len,
    int32_t* out_mat_count, uint64_t n_mat,
    int32_t* out_species_count, uint64_t n_sp
) {
    if (!ensure_sierra_loaded() || !g_sb_know_counts) return -1;
    char sbuf[512];
    int nf = 0;
    char* dir_c = slice_to_cstr(dir_ptr, dir_len, sbuf, sizeof(sbuf), &nf);
    int32_t rc = g_sb_know_counts(
        dir_c,
        (out_mat_count && n_mat >= 1ULL) ? out_mat_count : NULL,
        (out_species_count && n_sp >= 1ULL) ? out_species_count : NULL
    );
    if (nf) free(dir_c);
    return rc;
}

int32_t bigsky_sierra_knowledge_list_materials_json(
    const uint8_t* dir_ptr, uint64_t dir_len,
    uint8_t* out_json, uint64_t cap
) {
    if (!ensure_sierra_loaded() || !g_sb_know_mats) return -1;
    char sbuf[512];
    int nf = 0;
    char* dir_c = slice_to_cstr(dir_ptr, dir_len, sbuf, sizeof(sbuf), &nf);
    int32_t rc = g_sb_know_mats(dir_c, (out_json && cap > 0) ? (char*)out_json : NULL, cap);
    if (nf) free(dir_c);
    return rc;
}

int32_t bigsky_sierra_knowledge_list_species_json(
    const uint8_t* dir_ptr, uint64_t dir_len,
    uint8_t* out_json, uint64_t cap
) {
    if (!ensure_sierra_loaded() || !g_sb_know_species) return -1;
    char sbuf[512];
    int nf = 0;
    char* dir_c = slice_to_cstr(dir_ptr, dir_len, sbuf, sizeof(sbuf), &nf);
    int32_t rc = g_sb_know_species(dir_c, (out_json && cap > 0) ? (char*)out_json : NULL, cap);
    if (nf) free(dir_c);
    return rc;
}

int32_t bigsky_sierra_last_error(uint8_t* out_buf, uint64_t cap) {
    if (!ensure_sierra_loaded() || !g_sb_last_error) return 0;
    const char* msg = g_sb_last_error();
    if (!msg) return 0;
    size_t len = strlen(msg);
    if (!out_buf || cap == 0) return (int32_t)len;
    size_t copy_n = len < (size_t)(cap - 1) ? len : (size_t)(cap - 1);
    if (copy_n > 0) memcpy(out_buf, msg, copy_n);
    out_buf[copy_n] = 0;
    return (int32_t)copy_n;
}
