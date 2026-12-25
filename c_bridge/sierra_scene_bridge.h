#ifndef SIERRA_SCENE_BRIDGE_H
#define SIERRA_SCENE_BRIDGE_H

/*
 * BigSky Zero-Loss AssetGeometry & CompiledTile Scene Bridge (C11 ABI)
 *
 * Pure C11 header exposing BigSky's 475 compiled C++20 asset plugins
 * (build/assets/<name>.so), TerrainHint inspection patches + scattered grass
 * curves (matching src/cli/main.cpp 1:1), and full CompiledTile loading
 * (sierra::compile_tile) WITHOUT flattening CurveSets or losing any
 * SurfaceAttrs, InstanceState, TerrainRaster, TerrainEventField,
 * MaterialTextures, or custom PhysicalMaterials.
 *
 * Pair with embree_oidn_bridge.h (build/libbigsky_embree_oidn.so) for
 * two-level Embree 4.4.0 raytracing and Intel OIDN 2.3.3 CUDA/CPU denoising.
 */

#include "embree_oidn_bridge.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Exact 192-byte @repr(C) SierraMaterial
 * Matches pkg/core/sierra_material.blood SierraMaterial byte-for-byte!
 * -------------------------------------------------------------------------- */
#define BS_SIERRA_MATERIAL_BYTES 192u

/* Material name-predicate & texture flags (matches core.SIERRA_MAT_FLAG_*) */
#define BS_SIERRA_MAT_FLAG_GRAVEL        (1u << 0) /* name contains "gravel" */
#define BS_SIERRA_MAT_FLAG_GROUND_SUFFIX (1u << 1) /* name ends with "/ground" */
#define BS_SIERRA_MAT_FLAG_STANDING_SEAM (1u << 2) /* name starts with "standing_seam_" */
#define BS_SIERRA_MAT_FLAG_ROAD_PAINT    (1u << 3) /* name == "road_paint" or "edge_paint" */
#define BS_SIERRA_MAT_FLAG_SOLAR_PANEL   (1u << 4) /* name == "solar_panel" */
#define BS_SIERRA_MAT_FLAG_HAS_TEXTURES  (1u << 5) /* PhysicalMaterial::textures != nullptr */

typedef struct BsSierraMaterial {
    uint32_t id;                  /* offset   0: global material index in unified table */
    uint32_t mat_class;           /* offset   4: BS_MAT_CLASS_* (0..4) */
    uint32_t micro_detail;        /* offset   8: BS_MICRO_* (0..23) */
    uint32_t flags;               /* offset  12: BS_SIERRA_MAT_FLAG_* */
    float    reflectance[12];     /* offset  16: Spectrum12 (400..950 nm) */
    float    transmittance[12];   /* offset  64: Spectrum12 (400..950 nm) */
    float    roughness;           /* offset 112 */
    float    roughness_variation; /* offset 116 */
    float    ior;                 /* offset 120 */
    float    metallic;            /* offset 124 */
    float    coat_weight;         /* offset 128 */
    float    coat_roughness;      /* offset 132 */
    float    bump_strength;       /* offset 136 */
    float    bump_scale;          /* offset 140 */
    float    weathering_tint[3];  /* offset 144 */
    float    moisture_darkening;  /* offset 156 */
    float    thermal_emissivity;  /* offset 160 */
    float    density_kg_m3;       /* offset 164 */
    float    specific_heat_j_kgk; /* offset 168 */
    float    combustibility;      /* offset 172 */
    float    anisotropy;          /* offset 176 */
    float    subsurface;          /* offset 180 */
    int32_t  tex_idx;             /* offset 184: >= 0 if MaterialTextures attached, else -1 */
    uint32_t pad;                 /* offset 188: 0 */
} BsSierraMaterial;

#if defined(__cplusplus)
static_assert(sizeof(BsSierraMaterial) == BS_SIERRA_MATERIAL_BYTES, "BsSierraMaterial must be 192 bytes");
static_assert(sizeof(BsInstanceState) == 48, "BsInstanceState must be 48 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BsSierraMaterial) == BS_SIERRA_MATERIAL_BYTES, "BsSierraMaterial must be 192 bytes");
_Static_assert(sizeof(BsInstanceState) == 48, "BsInstanceState must be 48 bytes");
#endif

/* --------------------------------------------------------------------------
 * Multi-Asset Placement Spec (for bs_scene_load_assets)
 * -------------------------------------------------------------------------- */
typedef struct BsAssetPlacementSpec {
    const char*  so_path;    /* full/relative .so path or bare name (e.g. "douglas_fir") */
    double       pos[3];     /* world position in meters */
    float        rot_deg;    /* yaw rotation around +Z in degrees */
    uint32_t     pad0;
    const char*  params_kv;  /* optional per-asset "k=v;k2=v2" override (NULL => shared) */
    const float* env7;       /* optional per-asset env7 override (NULL => shared) */
} BsAssetPlacementSpec;

/* --------------------------------------------------------------------------
 * Flat GPU-Upload Export Structures (for CUDA Backend)
 * -------------------------------------------------------------------------- */
typedef struct BsGpuMeshDesc {
    uint64_t vert_start;
    uint64_t vert_count;
    uint64_t tri_start;
    uint64_t tri_count;
    uint32_t default_material;
    uint32_t default_part;
    uint32_t has_normals;
    uint32_t has_tangents;
    uint32_t has_uvs;
    uint32_t has_attrs;
    uint32_t has_vertex_albedo;
    uint32_t has_face_materials;
    uint32_t has_face_parts;
    uint32_t double_sided;
    float    albedo_blend;
    uint32_t pad0;
} BsGpuMeshDesc;

typedef struct BsGpuCurveSetDesc {
    uint64_t vert_start;
    uint64_t vert_count;
    uint64_t seg_start;
    uint64_t seg_count;
    uint32_t material;
    uint32_t part;
    uint32_t curve_type; /* BS_CURVE_FLAT_LINEAR or BS_CURVE_ROUND_BSPLINE */
    uint32_t has_tints;
    uint32_t has_v;
    uint32_t pad0;
} BsGpuCurveSetDesc;

typedef struct BsGpuPrototype {
    uint32_t mesh_start;
    uint32_t mesh_count;
    uint32_t curve_start;
    uint32_t curve_count;
    uint32_t child_inst_start;
    uint32_t child_inst_count;
} BsGpuPrototype;

typedef struct BsGpuInstance {
    uint32_t        proto_idx;
    uint32_t        custom_mat_offset;
    uint32_t        custom_mat_count;
    uint32_t        is_backdrop;
    float           xf[16];     /* row-major 4x4 local->world (or local->parent) */
    float           inv_xf[16]; /* row-major 4x4 affine inverse */
    BsInstanceState state;      /* 48 bytes */
} BsGpuInstance;

typedef struct BsGpuSceneExport {
    /* Flat contiguous mesh vertex arrays */
    uint64_t        total_mesh_verts;
    const float*    positions;          /* [total_mesh_verts * 3] */
    const float*    normals;            /* [total_mesh_verts * 3] (default 0,0,1 where absent) */
    const float*    tangents;           /* [total_mesh_verts * 3] (default 1,0,0 where absent) */
    const float*    uvs;                /* [total_mesh_verts * 2] (default 0,0 where absent) */
    const float*    attrs;              /* [total_mesh_verts * 8] (ALL 8 SurfaceAttrs!) */
    const float*    vertex_albedo;      /* [total_mesh_verts * 4] (default 0 where absent) */

    /* Flat contiguous mesh triangle arrays */
    uint64_t        total_mesh_tris;
    const uint32_t* tri_indices;        /* [total_mesh_tris * 3] (local to mesh vert_start) */
    const uint32_t* tri_face_materials; /* [total_mesh_tris] (local material ID) */
    const uint16_t* tri_face_parts;     /* [total_mesh_tris] (PartId) */

    /* Flat contiguous CurveSet arrays (ZERO flattening!) */
    uint64_t        total_curve_verts;
    const float*    curve_vertices;     /* [total_curve_verts * 4] (x, y, z, radius) */
    const float*    curve_tints;        /* [total_curve_verts] */
    const float*    curve_v;            /* [total_curve_verts] */
    uint64_t        total_curve_segs;
    const uint32_t* curve_indices;      /* [total_curve_segs] (local to curve vert_start) */

    /* Two-level prototype + instance hierarchy */
    uint32_t                  mesh_count;
    const BsGpuMeshDesc*      meshes;
    uint32_t                  curve_set_count;
    const BsGpuCurveSetDesc*  curve_sets;
    uint32_t                  prototype_count;
    const BsGpuPrototype*     prototypes;
    uint32_t                  child_instance_count;
    const BsGpuInstance*      child_instances;
    uint32_t                  root_instance_count;
    const BsGpuInstance*      root_instances;

    /* Unified 192-byte SierraMaterial table */
    uint32_t                  material_count;
    uint32_t                  scene_mat_count;
    const BsSierraMaterial*   materials;
} BsGpuSceneExport;

/* --------------------------------------------------------------------------
 * Full CompiledTile GPU Export
 *
 * Geometry stays in its per-mesh source arrays (no dense host copy); everything
 * is owned by the scene handle. Beyond BsGpuSceneExport it carries terrain
 * rasters, event fields, material textures and the tile's lighting.
 * -------------------------------------------------------------------------- */
#define BS_GPU_NO_INDEX 0xffffffffu

typedef struct BsGpuTileMesh {
    const float*    positions;        /* [vert_count * 3] */
    const float*    normals;          /* [vert_count * 3] or NULL */
    const float*    tangents;         /* [vert_count * 3] or NULL */
    const float*    uvs;              /* [vert_count * 2] or NULL */
    const float*    attrs;            /* [vert_count * 8] or NULL */
    const float*    vertex_albedo;    /* [vert_count * 4] or NULL */
    const uint32_t* indices;          /* [tri_count * 3] */
    const uint32_t* face_materials;   /* [tri_count] or NULL */
    const uint16_t* face_parts;       /* [tri_count] or NULL */
    uint64_t        vert_count;
    uint64_t        tri_count;
    uint32_t        default_material;
    uint32_t        default_part;
    uint32_t        double_sided;
    float           albedo_blend;
    uint32_t        raster_idx;       /* index into rasters, or BS_GPU_NO_INDEX */
    uint32_t        event_field_idx;  /* index into event_fields, or BS_GPU_NO_INDEX */
} BsGpuTileMesh;

typedef struct BsGpuTileCurveSet {
    const float*    vertices;         /* [vert_count * 4] (x, y, z, radius) */
    const uint32_t* indices;          /* [seg_count] */
    const float*    tints;            /* [vert_count] or NULL */
    const float*    v;                /* [vert_count] or NULL */
    uint64_t        vert_count;
    uint64_t        seg_count;
    uint32_t        material;
    uint32_t        part;
    uint32_t        curve_type;       /* BS_CURVE_FLAT_LINEAR or BS_CURVE_ROUND_BSPLINE */
    uint32_t        event_field_idx;  /* index into event_fields, or BS_GPU_NO_INDEX */
} BsGpuTileCurveSet;

/* MaterialTextures are arbitrary C++ functions of UV. Each is baked once into the
 * square pages that the scene's triangles touch. A page stores
 * BS_GPU_TEXTURE_PAGE_TEXELS^2 texels, of which the outer ring repeats its neighbours
 * so that bilinear filtering stays inside the page. */
#define BS_GPU_TEXTURE_PAGE_TEXELS 64u

typedef struct BsGpuBakedTexture {
    float    uv_min[2];
    float    page_uv;                 /* UV extent of a page's 62 x 62 interior texels */
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t page_table_start;        /* page_table[start + y * grid_w + x], BS_GPU_NO_INDEX where unbaked */
    uint32_t flags;                   /* BS_TEX_FLAG_* */
    uint32_t extra_offset;            /* extra page = page - extra_offset, or BS_GPU_NO_INDEX */
} BsGpuBakedTexture;

/* Fractions of one, packed little endian */
typedef struct BsGpuTexel {
    uint16_t albedo_nir[4];           /* IEEE half */
    int16_t  normal_xy[2];            /* tangent-space normal, snorm16 */
    uint16_t roughness;               /* unorm16 */
    uint16_t metallic;                /* unorm16 */
} BsGpuTexel;

typedef struct BsGpuTexelExtra {
    uint16_t emission_ao[4];          /* IEEE half */
} BsGpuTexelExtra;

/* sierra::SunSkySpec without its AtmosphereSpec */
typedef struct BsGpuTileLighting {
    float sun_elevation_deg;
    float sun_azimuth_deg;
    float turbidity;
    float sun_intensity;
    float sky_intensity;
    float haze_density;
    float sun_angular_radius_deg;
    uint32_t pad0;
} BsGpuTileLighting;

#define BS_GPU_ATMOSPHERE_SCALARS 33u

/* sierra::AtmosphereSpec, laid out as BigskySierraAtmoSpec in cuda/bigsky_cuda.h */
typedef struct BsGpuTileAtmosphere {
    uint32_t legacy_turbidity;
    float    site_elevation_m;
    double   datum_z_m;
    float    surface_albedo[12];
    float    scalars[BS_GPU_ATMOSPHERE_SCALARS]; /* ozone_du .. cumulus_od in declaration order */
    uint32_t pad0;
    uint64_t cloud_seed;
    float    cloud_wind_x_m;
    float    cloud_wind_y_m;
    float    adjacency_strength;
    float    adjacency_radius_m;
} BsGpuTileAtmosphere;

typedef struct BsGpuTileExport {
    uint32_t                       mesh_count;
    uint32_t                       curve_set_count;
    const BsGpuTileMesh*           meshes;
    const BsGpuTileCurveSet*       curve_sets;

    uint32_t                       prototype_count;
    uint32_t                       child_instance_count;
    const BsGpuPrototype*          prototypes;
    const BsGpuInstance*           child_instances;
    uint32_t                       root_instance_count;   /* scene roots, then backdrop roots */
    uint32_t                       raster_count;
    const BsGpuInstance*           root_instances;
    const BsTerrainRasterDesc*     rasters;               /* materials[] are IDs local to the instance's library */
    uint32_t                       event_field_count;
    uint32_t                       material_count;
    const BsTerrainEventFieldDesc* event_fields;
    const BsSierraMaterial*        materials;
    uint32_t                       scene_mat_count;
    uint32_t                       texture_count;
    const int32_t*                 material_textures;     /* [material_count] index into textures, or -1 */
    const BsGpuBakedTexture*       textures;
    const uint32_t*                page_table;
    const BsGpuTexel*              texels;                /* [page_count * 64 * 64] */
    const BsGpuTexelExtra*         extra_texels;          /* [extra_page_count * 64 * 64] */
    uint32_t                       page_table_count;
    uint32_t                       page_count;
    uint32_t                       extra_page_count;
    uint32_t                       is_tile;               /* 0 when the handle came from bs_scene_load_asset(s) */

    uint64_t                       seed;                  /* tile seed (0 for assets) */
    double                         anchor[3];
    double                         bounds_min[2];         /* tile footprint in world metres */
    double                         bounds_max[2];
    BsGpuTileLighting              lighting;
    BsGpuTileAtmosphere            atmosphere;
    uint32_t                       clouds_in_orbital;     /* 0: clear the clouds for orbital views, as sierra_tile does */
    uint32_t                       pad0;
} BsGpuTileExport;

/* --------------------------------------------------------------------------
 * Scene Loading & Lifetime API
 * -------------------------------------------------------------------------- */

/*
 * Loads a single compiled BigSky asset plugin (.so or bare asset name) with
 * exact SurfaceAttrs baking, optional TerrainHint inspection terrain patch +
 * scattered grass curves (1:1 match to src/cli/main.cpp), and unified
 * zero-loss BsSierraMaterial table.
 *
 *   so_path:           Full/relative .so path or bare name ("douglas_fir", "a_frame_cabin.so").
 *   seed:              Root deterministic seed (uses Seed::from_u64(seed).child("asset", 0)).
 *   params_kv:         Optional "key=val;key2=val2" plugin parameters (NULL/empty => defaults).
 *   env7:              Optional 7 floats matching sierra::EnvState field order:
 *                        [0] age, [1] moisture, [2] weathering, [3] burn_severity,
 *                        [4] wind_damage, [5] snow_load, [6] season
 *                      (NULL => EnvState defaults).
 *   with_terrain_hint: Non-zero to build the exact TerrainHint inspection terrain & grass.
 *
 * Returns opaque non-zero SierraSceneHandle on success, or 0 on failure.
 */
uint64_t bs_scene_load_asset(
    const char* so_path,
    uint64_t seed,
    const char* params_kv,
    const float* env7,
    int32_t with_terrain_hint);

/*
 * Loads one or more compiled BigSky assets with per-asset world positions,
 * Z-yaw rotations, optional per-asset params/env overrides, and optional
 * TerrainHint inspection ground patch (exact match to src/cli/main.cpp).
 *
 * Returns opaque non-zero SierraSceneHandle on success, or 0 on failure.
 */
uint64_t bs_scene_load_assets(
    const BsAssetPlacementSpec* specs,
    uint32_t count,
    uint64_t seed,
    const char* shared_params_kv,
    const float* shared_env7,
    int32_t with_terrain_hint);

/*
 * Compiles and loads a full BigSky Real2Sim / procedural world tile via
 * sierra::compile_tile(tile_json_path, knowledge).
 *   knowledge_dir: Optional path to knowledge/ directory (NULL/empty => auto-discover).
 *
 * Returns opaque non-zero SierraSceneHandle on success, or 0 on failure.
 */
uint64_t bs_scene_load_tile(const char* tile_json_path, const char* knowledge_dir);

/* Releases all memory associated with a SierraSceneHandle (safe no-op for 0).
 * Free any Embree scenes referencing this handle BEFORE calling bs_scene_free(). */
void bs_scene_free(uint64_t handle);

/* --------------------------------------------------------------------------
 * Unified Material Table, Camera Framing, Stats, & Zero-Copy Descriptors
 * -------------------------------------------------------------------------- */

/* Returns total count of materials in the unified table (0 on invalid handle). */
uint64_t bs_scene_material_count(uint64_t handle);

/*
 * Copies up to `max_mats` 192-byte BsSierraMaterial structs into `out_sierra_mats`.
 * Returns number of materials copied (>= 0), or -1 on error.
 */
int32_t bs_scene_copy_materials(uint64_t handle, void* out_sierra_mats, uint64_t max_mats);

/*
 * Returns the exact default camera for `view_name`:
 *   - For assets (1:1 match to src/cli/main.cpp frame()):
 *       "hero" (default), "closeup", "oblique", "nadir"
 *   - For tiles (1:1 match to src/cli/sierra_tile.cpp camera_for()):
 *       "orbital" (alias "nadir"), "oblique" (alias "hero"), "street" (alias "closeup")
 * Any output pointer may be NULL.
 * Returns 0 on success, -1 on error.
 */
int32_t bs_scene_default_camera(
    uint64_t handle,
    const char* view_name,
    double* out_pos3,
    double* out_look3,
    float* out_vfov_deg,
    float* out_gsd_m,
    int32_t* out_ortho);

/* Extended camera framing with explicit viewport width/height and optional vfov override (> 0). */
int32_t bs_scene_default_camera_ex(
    uint64_t handle,
    const char* view_name,
    int32_t width,
    int32_t height,
    float vfov_override_deg,
    double* out_pos3,
    double* out_look3,
    float* out_up3,
    float* out_vfov_deg,
    float* out_gsd_m,
    int32_t* out_ortho);

/*
 * Reports exact scene geometry & instancing statistics (matching compute_asset_stats):
 *   out_unique_tris, out_virtual_tris, out_unique_curves, out_virtual_curves, out_instances
 * Any output pointer may be NULL. Returns 0 on success, -1 on invalid handle.
 */
int32_t bs_scene_stats(
    uint64_t handle,
    uint64_t* out_unique_tris,
    uint64_t* out_virtual_tris,
    uint64_t* out_unique_curves,
    uint64_t* out_virtual_curves,
    uint64_t* out_instances);

/*
 * Populates a zero-copy pure-C11 BsSceneDesc view used by embree_oidn_bridge.
 * Pointers remain valid until bs_scene_free(handle).
 * Returns 0 on success, -1 on invalid handle.
 */
int32_t bs_scene_get_desc(uint64_t handle, BsSceneDesc* out_desc);

/*
 * Samples PhysicalMaterial::textures for global material index `global_mat_idx`
 * at (u, v). Thread-safe and lock-free.
 * Returns 0 on success, -1 if material has no textures or handle is invalid.
 */
int32_t bs_scene_sample_texture(
    uint64_t handle,
    uint32_t global_mat_idx,
    float u,
    float v,
    BsTextureSample* out_sample);

/*
 * Exports flat zero-loss GPU-upload buffers (all Mesh vertices + ALL 8 SurfaceAttrs,
 * CurveSets without flattening, two-level prototypes + instances rebased to
 * anchor_xyz, and unified 192-byte BsSierraMaterial table) for the CUDA backend.
 * Pointers in *out_export remain valid until bs_scene_free(handle) or a subsequent
 * call to bs_scene_export_gpu_primitives on the same handle.
 * Returns 0 on success, -1 on error.
 */
int32_t bs_scene_export_gpu_primitives(
    uint64_t handle,
    const double* anchor_xyz,
    BsGpuSceneExport* out_export);

/*
 * Exports a scene for bigsky_cuda_sierra_upload_tile(). Works for compiled tiles
 * and for assets. Instances are rebased to anchor_xyz (NULL => origin).
 * Pointers remain valid until bs_scene_free(handle) or the next call on the handle.
 * Returns 0 on success, -1 on error.
 */
int32_t bs_scene_export_gpu_tile(
    uint64_t handle,
    const double* anchor_xyz,
    BsGpuTileExport* out_export);

/* Returns thread-local NUL-terminated error message ("" when no error). */
const char* bs_scene_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* SIERRA_SCENE_BRIDGE_H */
