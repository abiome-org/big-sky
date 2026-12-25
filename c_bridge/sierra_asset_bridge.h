#ifndef SIERRA_ASSET_BRIDGE_H
#define SIERRA_ASSET_BRIDGE_H

/*
 * BigSky Sierra Asset C11 ABI Bridge
 *
 * Pure C11 header (zero C++ ABI leakage) exposing BigSky's compiled C++20
 * procedural 3D asset plugins (build/assets/<name>.so) and knowledge/ indices
 * directly to the Blood Simulation Kernel (via `extern service` + lazy dlopen)
 * and the optional CUDA GPU backend.
 *
 * Coordinate convention: right-handed, Z-up, local meters, anchored at z = 0.
 * Material and semantic IDs match pkg/core/spectrum.blood 1:1.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Blood Kernel Material IDs (matches pkg/core/spectrum.blood MAT_* 1:1)
 * -------------------------------------------------------------------------- */
#define SIERRA_MAT_DEFAULT             0u
#define SIERRA_MAT_SIERRA_SOIL         1u
#define SIERRA_MAT_SIERRA_GRANITE      2u
#define SIERRA_MAT_PINE_BARK           3u
#define SIERRA_MAT_PINE_NEEDLE_LIVE    4u
#define SIERRA_MAT_PINE_NEEDLE_DRY     5u
#define SIERRA_MAT_LIVE_GRASS          6u
#define SIERRA_MAT_DRY_GRASS           7u
#define SIERRA_MAT_OCEAN_WATER         8u
#define SIERRA_MAT_RIVER_WATER         9u
#define SIERRA_MAT_ASPHALT             10u
#define SIERRA_MAT_CONCRETE            11u
#define SIERRA_MAT_BRICK_WALL          12u
#define SIERRA_MAT_ROOF_SHINGLE        13u
#define SIERRA_MAT_STANDING_SEAM_STEEL 14u
#define SIERRA_MAT_ARCHITECTURAL_GLASS 15u
#define SIERRA_MAT_SNOW_FRESH          16u
#define SIERRA_MAT_ACTIVE_FIRE_EMBER   17u
#define SIERRA_MAT_CHARRED_TIMBER      18u
#define SIERRA_MAT_VEHICLE_PAINT_WHITE 19u
#define SIERRA_MAT_VEHICLE_PAINT_RED   20u
#define SIERRA_MAT_SOLAR_PANEL         21u
#define SIERRA_MAT_SPACECRAFT_MLI_GOLD 22u
#define SIERRA_MAT_RUNWAY_PAINT        23u
#define SIERRA_MAT_CARBON_FIBER        24u
#define SIERRA_MAT_KERB_RED_WHITE      25u
#define SIERRA_MAT_MAX                 25u

/* --------------------------------------------------------------------------
 * Blood Kernel Semantic IDs (matches pkg/core/spectrum.blood SEM_* 1:1)
 * -------------------------------------------------------------------------- */
#define SIERRA_SEM_BACKGROUND          0u
#define SIERRA_SEM_TERRAIN_GROUND      1u
#define SIERRA_SEM_TERRAIN_ROCK        2u
#define SIERRA_SEM_TERRAIN_GRASS       3u
#define SIERRA_SEM_WATER_SURFACE       4u
#define SIERRA_SEM_ROAD_SURFACE        5u
#define SIERRA_SEM_BUILDING_WALL       6u
#define SIERRA_SEM_BUILDING_ROOF       7u
#define SIERRA_SEM_BUILDING_GLASS      8u
#define SIERRA_SEM_BUILDING_SOLAR      9u
#define SIERRA_SEM_TREE_WOOD           10u
#define SIERRA_SEM_TREE_FOLIAGE        11u
#define SIERRA_SEM_SHRUB               12u
#define SIERRA_SEM_INFRASTRUCTURE      13u
#define SIERRA_SEM_VEHICLE             14u
#define SIERRA_SEM_AIRCRAFT            15u
#define SIERRA_SEM_SPACECRAFT          16u
#define SIERRA_SEM_TRACK_SURFACE       17u
#define SIERRA_SEM_TRACK_KERB          18u
#define SIERRA_SEM_CLOUD               19u
#define SIERRA_SEM_FIRE_SMOKE          20u
#define SIERRA_SEM_LIFE                21u
#define SIERRA_SEM_MAX                 21u

/* --------------------------------------------------------------------------
 * Exact 104-byte Interleaved Triangle Primitive
 * Matches world.TriPrim (@repr(C)) and cuda BigskyTriPrim byte-for-byte.
 * -------------------------------------------------------------------------- */
#define SIERRA_BRIDGE_TRIPRIM_BYTES 104u

typedef struct BigskyTriPrim {
    float v0[3];     /* offset   0 */
    float v1[3];     /* offset  12 */
    float v2[3];     /* offset  24 */
    float n0[3];     /* offset  36 */
    float n1[3];     /* offset  48 */
    float n2[3];     /* offset  60 */
    float uv0[2];    /* offset  72 */
    float uv1[2];    /* offset  80 */
    float uv2[2];    /* offset  88 */
    uint32_t mat_id; /* offset  96 (SIERRA_MAT_*) */
    uint32_t sem_id; /* offset 100 (SIERRA_SEM_*) */
} BigskyTriPrim;

/* Read-only zero-copy view over a generated asset handle (valid until free). */
typedef struct SierraFlatMesh {
    uint64_t tri_count;
    const BigskyTriPrim* tris;
    float bounds_min[3];
    float bounds_max[3];
    double estimated_mass_kg;
    uint64_t mesh_tri_count;
    uint64_t curve_tri_count;
    uint32_t part_count;
    uint32_t flags;
} SierraFlatMesh;

/* --------------------------------------------------------------------------
 * Availability & Asset Plugin Discovery
 * -------------------------------------------------------------------------- */

/* Returns 1 when the bridge library and libsierra_core runtime are available. */
int32_t sierra_bridge_available(void);

/*
 * Writes the resolved default assets directory into out_path.
 * Search order:
 *   1. $BIGSKY_ASSETS_DIR
 *   2. ./build/assets
 *   3. <dir_of_libsierra_asset_bridge.so>/assets
 *   3. <bridge_dir>/assets (or ./assets)
 * Returns string length (excluding NUL) on success, required size (incl. NUL)
 * if out_path == NULL or cap == 0, or -1 if no directory exists / cap too small.
 */
int32_t sierra_bridge_default_assets_dir(char* out_path, uint64_t cap);

/*
 * Counts compiled `.so` asset plugins inside assets_dir.
 * If assets_dir is NULL or empty, auto-discovers the default assets directory.
 * Returns count >= 0 on success, or -1 on error.
 */
int32_t sierra_bridge_count_assets(const char* assets_dir);

/*
 * Writes a compact JSON array of discovered `.so` asset plugins into out_json:
 *   [{"name":"...","category":"...","description":"...","path":"..."},...]
 * If assets_dir is NULL or empty, uses the auto-discovered default directory.
 * For plugins already cached via probe/generate, category & description reflect
 * live AssetPluginInfo; unloaded plugins report stem as name and absolute path
 * without paying dlopen overhead for all 475 plugins.
 * If out_json == NULL or cap == 0, returns required buffer size (incl. NUL).
 * Otherwise returns bytes written (excl. NUL) on success, or -1 on error.
 */
int32_t sierra_bridge_list_assets(const char* assets_dir, char* out_json, uint64_t cap);

/*
 * Loads (and caches) a single asset `.so` plugin and writes its AssetPluginInfo
 * as compact JSON: {"api_version":2,"name":"...","category":"...","description":"...","path":"..."}
 * Accepts either a full/relative `.so` path or a bare plugin name (e.g. "a_frame_cabin").
 */
int32_t sierra_bridge_probe_asset(const char* so_path, char* out_json, uint64_t cap);

/* --------------------------------------------------------------------------
 * Procedural Asset Generation & Flat Triangle Extraction
 * -------------------------------------------------------------------------- */

/*
 * Generates and flattens a procedural BigSky asset from `so_path`.
 *
 * - Caches loaded `.so` handles in a thread-safe map for O(1) repeated spawns.
 * - Accepts full `.so` paths or bare asset names (resolved against default dir).
 * - Parses optional `params_kv` ("key=val;key2=val2") into sierra::AssetParams.
 *   Optional bridge control keys:
 *     bridge_include_curves=0|1   (default 1)
 *     bridge_max_curve_tris=<N>   (default 120000)
 *     bridge_max_tris=<N>         (default 650000; 0 = uncapped, decimates large instance groups >= 16)
 *     bridge_strip_ground=0|1     (default 0)
 *     wind_damage=<0..1>          (forwarded to sierra::EnvState::wind_damage)
 * - Flattens all meshes, recursive two-level prototypes/instances, and curves
 *   (tessellating/decimating curves into finite thin ribbons/prisms) with
 *   normalized smooth vertex normals, UVs, mapped MAT_* & SEM_* IDs, and AABB.
 *
 * Returns opaque non-zero handle on success, or 0 on failure (see last_error).
 */
uint64_t sierra_bridge_generate(
    const char* so_path,
    uint64_t seed,
    float age,
    float moisture,
    float weathering,
    float burn_severity,
    float snow_load,
    float season,
    const char* params_kv);

/* Returns flattened triangle count for `handle` (0 if handle invalid). */
uint64_t sierra_bridge_tri_count(uint64_t handle);

/*
 * Copies up to `max_tris` triangles into flat SoA output buffers.
 * Any individual channel pointer may be NULL to skip copying that channel.
 * Buffer layouts when non-NULL:
 *   out_v0..out_n2 : 3 floats per triangle (x, y, z)
 *   out_uv0..out_uv2: 2 floats per triangle (u, v)
 *   out_mat_id, out_sem_id: 1 uint32_t per triangle
 * Returns number of triangles copied (>= 0), or -1 on invalid handle.
 */
int32_t sierra_bridge_copy_tris(
    uint64_t handle,
    float* out_v0,
    float* out_v1,
    float* out_v2,
    float* out_n0,
    float* out_n1,
    float* out_n2,
    float* out_uv0,
    float* out_uv1,
    float* out_uv2,
    uint32_t* out_mat_id,
    uint32_t* out_sem_id,
    uint64_t max_tris);

/*
 * Copies up to `max_tris` exact 104-byte BigskyTriPrim structs into `out_tri_prims`,
 * matching pkg/world TriPrim and cuda BigskyTriPrim with zero conversion overhead.
 * Returns number of triangles copied (>= 0), or -1 on error.
 */
int32_t sierra_bridge_copy_interleaved_tris(
    uint64_t handle,
    void* out_tri_prims,
    uint64_t max_tris);

/*
 * Populates a zero-copy read-only SierraFlatMesh view for `handle`.
 * Pointer in `out_view->tris` remains valid until `sierra_bridge_free(handle)`.
 * Returns 0 on success, -1 on error.
 */
int32_t sierra_bridge_view_flat_mesh(uint64_t handle, SierraFlatMesh* out_view);

/*
 * Retrieves tight AABB bounds (min3, max3) and estimated mass (kg).
 * Any output pointer may be NULL. Returns 0 on success, -1 on invalid handle.
 */
int32_t sierra_bridge_get_bounds(
    uint64_t handle,
    float* out_min3,
    float* out_max3,
    double* out_mass_kg);

/*
 * Writes compact JSON metadata for a generated handle:
 *   {"name":"...","category":"...","tri_count":N,"mesh_tri_count":M,
 *    "curve_tri_count":C,"part_count":P,"mass_kg":...,"bounds_min":[...],"bounds_max":[...]}
 */
int32_t sierra_bridge_get_asset_meta(uint64_t handle, char* out_json, uint64_t cap);

/* Releases all memory associated with `handle` (safe no-op for 0). */
void sierra_bridge_free(uint64_t handle);

/* --------------------------------------------------------------------------
 * Knowledge Library Index Bridge (knowledge/materials & knowledge/plants)
 * -------------------------------------------------------------------------- */

/*
 * Queries counts of materials and plant species in BigSky's knowledge/ directory.
 * If knowledge_dir is NULL or empty, auto-discovers knowledge/.
 * Returns 0 on success, -1 on error.
 */
int32_t sierra_bridge_knowledge_counts(
    const char* knowledge_dir,
    int32_t* out_material_count,
    int32_t* out_species_count);

/*
 * Writes compact JSON array of calibrated knowledge/ materials mapped to MAT_*.
 * Supports size-query when out_json == NULL or cap == 0.
 */
int32_t sierra_bridge_knowledge_list_materials_json(
    const char* knowledge_dir,
    char* out_json,
    uint64_t cap);

/*
 * Writes compact JSON array of botanical species profiles from knowledge/plants/.
 * Supports size-query when out_json == NULL or cap == 0.
 */
int32_t sierra_bridge_knowledge_list_species_json(
    const char* knowledge_dir,
    char* out_json,
    uint64_t cap);

/* --------------------------------------------------------------------------
 * Diagnostics
 * -------------------------------------------------------------------------- */

/* Returns thread-local NUL-terminated error message ("" when no error). */
const char* sierra_bridge_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* SIERRA_ASSET_BRIDGE_H */
