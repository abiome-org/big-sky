#ifndef BIGSKY_EMBREE_OIDN_BRIDGE_H
#define BIGSKY_EMBREE_OIDN_BRIDGE_H

/*
 * BigSky Zero-Loss Embree 4.4.0 + Intel OIDN 2.3.3 C11 Bridge
 *
 * Pure C11 ABI (zero C++ ABI leakage) designed for Blood `extern service`
 * and C/CUDA consumers. Builds BigSky's exact two-level Embree 4.4.0
 * PrototypeScene + children proxy hierarchy (triangles + FlatLinear /
 * RoundBSpline CurveSets with ZERO flattening!) and provides Intel OIDN
 * 2.3.3 HDR denoising on CUDA with automatic CPU fallback.
 *
 * Coordinate convention: right-handed, Z-up, local meters, world transforms
 * rebased from double -> float relative to caller-supplied anchor_xyz.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Texture Sample Flags (matches sierra::TextureSample boolean flags 1:1)
 * -------------------------------------------------------------------------- */
#define BS_TEX_FLAG_ALBEDO    (1u << 0)
#define BS_TEX_FLAG_NIR       (1u << 1)
#define BS_TEX_FLAG_NORMAL    (1u << 2)
#define BS_TEX_FLAG_ROUGHNESS (1u << 3)
#define BS_TEX_FLAG_METALLIC  (1u << 4)
#define BS_TEX_FLAG_AO        (1u << 5)
#define BS_TEX_FLAG_EMISSION  (1u << 6)

/* MaterialClass enum values (matches sierra::MaterialClass 1:1) */
#define BS_MAT_CLASS_OPAQUE_DIELECTRIC 0u
#define BS_MAT_CLASS_CONDUCTOR         1u
#define BS_MAT_CLASS_THIN_FOLIAGE      2u
#define BS_MAT_CLASS_THIN_GLASS        3u
#define BS_MAT_CLASS_WATER             4u

/* MicroDetailType enum values (matches sierra::MicroDetailType 1:1) */
#define BS_MICRO_NONE              0u
#define BS_MICRO_BARK_FISSURE      1u
#define BS_MICRO_WOOD_GRAIN        2u
#define BS_MICRO_FOLIAGE_NEEDLE    3u
#define BS_MICRO_BRICK_MASONRY     4u
#define BS_MICRO_LIME_MORTAR       5u
#define BS_MICRO_CONCRETE_CAST     6u
#define BS_MICRO_GRANITE_MINERAL   7u
#define BS_MICRO_CORRUGATED_METAL  8u
#define BS_MICRO_RUSTED_METAL      9u
#define BS_MICRO_SOIL_GRAVEL       10u
#define BS_MICRO_FOREST_DUFF       11u
#define BS_MICRO_WATER_RIPPLE      12u
#define BS_MICRO_SHINGLE_ROOF      13u
#define BS_MICRO_ASPHALT_PAVING    14u
#define BS_MICRO_MEMBRANE_ROOF     15u
#define BS_MICRO_CLAPBOARD_SIDING  16u
#define BS_MICRO_CEDAR_SHAKE       17u
#define BS_MICRO_STUCCO_TROWEL     18u
#define BS_MICRO_STONE_VENEER      19u
#define BS_MICRO_BOARD_AND_BATTEN  20u
#define BS_MICRO_SNOW_SPARKLE      21u
#define BS_MICRO_RUNNING_BOND_BRICK 22u
#define BS_MICRO_WATER_FLOW        23u

/* Builtin material count (matches sierra::BuiltinMaterial::BuiltinCount) */
#define BS_BUILTIN_MATERIAL_COUNT  30u

/* CurveSet::CurveType values */
#define BS_CURVE_FLAT_LINEAR       0u
#define BS_CURVE_ROUND_BSPLINE     1u

/* --------------------------------------------------------------------------
 * Exact 288-byte @repr(C) Embree Ray Hit Record (Zero Implicit Padding)
 *
 * Read directly by Blood without heap allocations. Every field is 4-byte
 * aligned (uint32_t / float) for identical layout on C11, C++20, and Blood.
 * -------------------------------------------------------------------------- */
#define BS_EMBREE_HIT_BYTES 288u

typedef struct BsEmbreeHit {
    uint32_t hit;                   /* offset   0: 1 if hit, 0 if miss */
    uint32_t inside;                /* offset   4: 1 if ray hit backface (dot(ng, dir) > 0) */
    float    distance;              /* offset   8: parametric ray hit distance (m) */
    float    offset;                /* offset  12: robust self-intersection bias along geom_normal */
    float    pos[3];                /* offset  16: anchor-relative hit position (m) */
    float    geom_normal[3];        /* offset  28: front-facing geometric unit normal */
    float    local_pos[3];          /* offset  40: prototype-local hit position (m) */
    float    shade_normal[3];       /* offset  52: interpolated shading unit normal */
    float    tangent[3];            /* offset  64: orthonormalized world-space tangent */
    float    uv[2];                 /* offset  76: interpolated surface or curve UV */
    float    attrs[8];              /* offset  84: [curvature, ao, height_above_ground, sky_exposure,
                                                   drip_factor, moisture, color_jitter, wear] */
    uint32_t mat_idx;               /* offset 116: global index into unified scene material table */
    uint32_t part_id;               /* offset 120: semantic / asset PartId (after overrides & terrain) */
    uint32_t instance_id;           /* offset 124: instance ID (0 on backdrop) */
    float    tint_scale[3];         /* offset 128: combined InstanceState tint_scale RGB */
    float    nir_scale;             /* offset 140: combined InstanceState nir_scale */
    float    inst_weathering;       /* offset 144: combined InstanceState weathering */
    float    inst_moisture;         /* offset 148: combined InstanceState moisture (+ event wetness/track) */
    float    inst_scorch;           /* offset 152: combined InstanceState scorch (+ event burn_severity) */
    float    inst_snow;             /* offset 156: combined InstanceState snow (+ event snow_depth/track) */
    float    inst_char_temp_k;      /* offset 160: combined InstanceState char_temp_k (0 on paving) */
    float    measured_rgbnir[4];    /* offset 164: sampled TerrainRaster / vertex_albedo / binder RGB+NIR */
    float    albedo_blend;          /* offset 180: blend weight for measured_rgbnir */
    uint32_t is_curve;              /* offset 184: 1 if hit CurveSet, 0 if hit triangle Mesh */
    uint32_t has_tex;               /* offset 188: 1 if MaterialTextures was sampled */
    float    tex_albedo[3];         /* offset 192: sampled texture linear RGB */
    float    tex_nir;               /* offset 204: sampled texture 850 nm NIR */
    float    tex_roughness;         /* offset 208: sampled texture roughness */
    float    tex_metallic;          /* offset 212: sampled texture metallic */
    float    tex_ao;                /* offset 216: sampled texture AO */
    float    tex_opacity;           /* offset 220: sampled texture opacity */
    float    tex_emission[3];       /* offset 224: sampled texture emission RGB */
    float    tex_tangent_normal[3]; /* offset 236: sampled tangent-space normal */
    uint32_t tex_flags;             /* offset 248: BS_TEX_FLAG_* bitmask */
    uint32_t edge_mat_idx;          /* offset 252: global mat_idx of adjacent terrain landcover edge */
    float    edge_weight;           /* offset 256: terrain boundary blend weight [0, 0.5] */
    float    burn_sev;              /* offset 260: TerrainEventField burn severity (with +-4m verge on paving) */
    float    ash_cover;             /* offset 264: TerrainEventField ash cover */
    float    debris_cover;          /* offset 268: TerrainEventField debris cover */
    float    hail_cover;            /* offset 272: TerrainEventField hail cover */
    float    snow_cover;            /* offset 276: TerrainEventField snow cover (post wheel-track) */
    float    wheel_track;           /* offset 280: paving snow wheel-track mask */
    uint32_t is_paving;             /* offset 284: 1 if event-field hit is asphalt/concrete paving */
} BsEmbreeHit;

#if defined(__cplusplus)
static_assert(sizeof(BsEmbreeHit) == BS_EMBREE_HIT_BYTES, "BsEmbreeHit must be 288 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BsEmbreeHit) == BS_EMBREE_HIT_BYTES, "BsEmbreeHit must be 288 bytes");
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 Zero-Copy Scene Descriptor (shared between scene & embree bridges)
 * -------------------------------------------------------------------------- */

typedef struct BsTextureSample {
    float    albedo[3];
    float    nir;
    float    roughness;
    float    metallic;
    float    ao;
    float    opacity;
    float    emission[3];
    float    tangent_normal[3];
    uint32_t flags; /* BS_TEX_FLAG_* */
} BsTextureSample;

typedef int32_t (*BsSampleTextureFn)(
    const void* scene_user_ptr,
    uint32_t global_mat_idx,
    float u,
    float v,
    BsTextureSample* out_sample);

typedef struct BsMaterialMeta {
    uint32_t mat_class;    /* BS_MAT_CLASS_* */
    uint32_t micro_detail; /* BS_MICRO_* */
    float    base_rgb[3];  /* reflectance.to_linear_srgb() */
    float    base_nir;     /* reflectance.nir_850nm() */
    uint32_t has_textures; /* 1 if material carries MaterialTextures */
    uint32_t flags;
} BsMaterialMeta;

typedef struct BsTerrainRasterDesc {
    float          min_xy[2];
    float          max_xy[2];
    int32_t        albedo_rows;
    int32_t        albedo_cols;
    int32_t        landcover_rows;
    int32_t        landcover_cols;
    int32_t        moisture_rows;
    int32_t        moisture_cols;
    const float*   albedo_rgbnir; /* [albedo_rows * albedo_cols * 4] or NULL */
    const uint8_t* landcover;     /* [landcover_rows * landcover_cols] or NULL */
    const float*   moisture;      /* [moisture_rows * moisture_cols] or NULL */
    uint32_t       materials[15]; /* local MaterialId per landcover class 0..14 */
} BsTerrainRasterDesc;

typedef struct BsTerrainEventFieldDesc {
    float        min_xy[2];
    float        max_xy[2];
    int32_t      rows;
    int32_t      cols;
    const float* burn_severity;
    const float* fireline_intensity_kw_m;
    const float* char_temp_k;
    const float* ash_cover;
    const float* wetness;
    const float* snow_depth_m;
    const float* hail_cover;
    const float* debris_cover;
} BsTerrainEventFieldDesc;

typedef struct BsMeshDesc {
    const float*    positions;      /* [vertex_count * 3] */
    const float*    normals;        /* [vertex_count * 3] or NULL */
    const float*    tangents;       /* [vertex_count * 3] or NULL */
    const float*    uvs;            /* [vertex_count * 2] or NULL */
    const float*    attrs;          /* [vertex_count * 8] (SurfaceAttrs) or NULL */
    const float*    vertex_albedo;  /* [vertex_count * 4] or NULL */
    const uint32_t* indices;        /* [tri_count * 3] */
    const uint32_t* face_materials; /* [tri_count] or NULL */
    const uint16_t* face_parts;     /* [tri_count] or NULL */
    uint64_t        vertex_count;
    uint64_t        tri_count;
    uint32_t        default_material;
    uint16_t        default_part;
    uint8_t         double_sided;
    uint8_t         pad0;
    float           albedo_blend;
    const BsTerrainRasterDesc*     terrain_raster; /* NULL if none */
    const BsTerrainEventFieldDesc* event_field;    /* NULL if none */
} BsMeshDesc;

typedef struct BsCurveSetDesc {
    const float*    vertices;     /* [vertex_count * 4] (x, y, z, radius) */
    const uint32_t* indices;      /* [segment_count] */
    const float*    vertex_tints; /* [vertex_count] or NULL */
    const float*    vertex_v;     /* [vertex_count] or NULL */
    uint64_t        vertex_count;
    uint64_t        segment_count;
    uint32_t        material;
    uint16_t        part;
    uint8_t         curve_type;   /* BS_CURVE_FLAT_LINEAR or BS_CURVE_ROUND_BSPLINE */
    uint8_t         pad0;
    const BsTerrainEventFieldDesc* event_field; /* NULL if none */
} BsCurveSetDesc;

typedef struct BsInstanceState {
    uint32_t instance_id;
    uint32_t part_override;
    uint32_t material_override;
    float    tint_scale[3];
    float    nir_scale;
    float    weathering;
    float    moisture;
    float    scorch;
    float    snow;
    float    char_temp_k;
} BsInstanceState;

typedef struct BsProtoDesc {
    uint32_t mesh_start;
    uint32_t mesh_count;
    uint32_t curve_start;
    uint32_t curve_count;
    uint32_t child_start;
    uint32_t child_count;
} BsProtoDesc;

typedef struct BsChildPlacement {
    uint32_t        proto_idx; /* guaranteed child_count == 0 */
    float           xf[16];    /* row-major 4x4 local transform */
    BsInstanceState state;
} BsChildPlacement;

typedef struct BsRootPlacement {
    uint32_t        proto_idx;
    double          world_xf[16];      /* row-major 4x4 double world transform */
    BsInstanceState state;
    uint32_t        custom_mat_offset; /* global index where custom material ID 30 starts */
    uint32_t        custom_mat_count;  /* number of custom entries (>= 30) in this library */
} BsRootPlacement;

typedef struct BsSceneDesc {
    const BsMaterialMeta*   materials;           /* unified table [material_count] */
    uint32_t                material_count;      /* total entries in unified table */
    uint32_t                scene_mat_count;     /* entries belonging to scene.materials [0..scene_mat_count) */

    const BsMeshDesc*       meshes;
    uint32_t                mesh_count;
    const BsCurveSetDesc*   curves;
    uint32_t                curve_count;

    const BsProtoDesc*      prototypes;
    uint32_t                prototype_count;
    const BsChildPlacement* child_placements;
    uint32_t                child_placement_count;

    const BsRootPlacement*  root_placements;
    uint32_t                root_placement_count;
    const BsRootPlacement*  backdrop_placements;
    uint32_t                backdrop_placement_count;

    BsSampleTextureFn       sample_texture_fn;   /* optional callback for MaterialTextures */
    const void*             scene_user_ptr;      /* opaque pointer passed to sample_texture_fn */
} BsSceneDesc;

/* Provider callback type used by libsierra_scene_bridge.so to register itself */
typedef int32_t (*BsSceneGetDescFn)(uint64_t sierra_scene_handle, BsSceneDesc* out_desc);

/* Registers the scene descriptor provider (called automatically by libsierra_scene_bridge.so). */
void bs_embree_register_scene_provider(BsSceneGetDescFn fn);

/* --------------------------------------------------------------------------
 * Embree 4.4.0 Two-Level Raytracer Bridge
 * -------------------------------------------------------------------------- */

/* Creates a new Embree 4.4.0 RTCDevice. Returns non-zero handle or 0 on error. */
uint64_t bs_embree_device_new(void);

/* Releases an Embree device created by bs_embree_device_new (safe no-op for 0). */
void bs_embree_device_free(uint64_t dev);

/*
 * Builds an Embree 4.4.0 two-level PrototypeScene + children proxy hierarchy
 * directly from a pure-C11 BsSceneDesc, rebasing world placements relative to
 * anchor_xyz (NULL => {0, 0, 0}).
 *
 * IMPORTANT: The underlying geometry buffers referenced by `desc` must remain
 * alive (i.e., keep the SierraSceneHandle alive) until bs_embree_scene_free().
 *
 * Returns non-zero Embree scene handle on success, or 0 on error.
 */
uint64_t bs_embree_scene_from_desc(
    uint64_t dev,
    const BsSceneDesc* desc,
    const double* anchor_xyz,
    int32_t enable_visibility_filter);

/*
 * Builds the exact same Embree 4.4.0 two-level PrototypeScene + children proxy
 * hierarchy directly from a SierraSceneHandle loaded by libsierra_scene_bridge.so.
 * If dev == 0, creates an internal device owned by the returned scene.
 * anchor_xyz may be NULL (defaults to {0, 0, 0}).
 *
 * Returns non-zero Embree scene handle on success, or 0 on error.
 */
uint64_t bs_embree_scene_from_sierra_handle(
    uint64_t dev,
    uint64_t sierra_scene_handle,
    const double* anchor_xyz,
    int32_t enable_visibility_filter);

/* Releases all Embree scenes and host metadata associated with embree_scene. */
void bs_embree_scene_free(uint64_t embree_scene);

/* Retrieves the anchor-relative AABB of the root scene (excluding backdrop). */
void bs_embree_scene_bounds(uint64_t embree_scene, float* out_min3, float* out_max3);

/* Retrieves the anchor-relative AABB of the backdrop scene ({0,0,0} if none). */
void bs_embree_scene_backdrop_bounds(uint64_t embree_scene, float* out_min3, float* out_max3);

/* Reports physical Embree root placement count and shared child placement count. */
void bs_embree_scene_counts(
    uint64_t embree_scene,
    uint64_t* out_root_instances,
    uint64_t* out_child_instances);

/*
 * Traces a single closest-hit ray (lock-free, thread-safe across all cores).
 * Returns 1 on hit (populating *out_hit), 0 on miss (zeroing out_hit->hit),
 * or -1 on invalid arguments.
 */
int32_t bs_embree_intersect1(
    uint64_t embree_scene,
    const float* orig3,
    const float* dir3,
    float tnear,
    float tfar,
    BsEmbreeHit* out_hit);

/*
 * Fast shadow/occlusion ray using native Embree rtcOccluded1 with two-level
 * children proxy support (lock-free, thread-safe).
 * Returns 1 if occluded, 0 if clear, or -1 on invalid arguments.
 */
int32_t bs_embree_occluded1(
    uint64_t embree_scene,
    const float* orig3,
    const float* dir3,
    float tnear,
    float tfar);

/*
 * Traces an 8-ray packet using native Embree rtcIntersect8 (lock-free, thread-safe).
 *   valid8:    [8] non-zero for active lanes (NULL => all 8 lanes active)
 *   orig24:    [8 * 3] interleaved xyz origins
 *   dir24:     [8 * 3] interleaved xyz directions
 *   tnear8:    [8] near distances (NULL => all 0.0f)
 *   tfar8:     [8] far distances  (NULL => all +inf)
 *   out_hits8: [8] output BsEmbreeHit structs
 * Returns number of lanes that hit (0..8), or -1 on invalid arguments.
 */
int32_t bs_embree_intersect8(
    uint64_t embree_scene,
    const int32_t* valid8,
    const float* orig24,
    const float* dir24,
    const float* tnear8,
    const float* tfar8,
    BsEmbreeHit* out_hits8);

/*
 * Tests an 8-ray shadow packet using native Embree rtcOccluded8 (lock-free, thread-safe).
 * Writes 1 (occluded) or 0 (clear) into out_occluded8[0..7] when non-NULL.
 * Returns number of occluded active lanes (0..8), or -1 on invalid arguments.
 */
int32_t bs_embree_occluded8(
    uint64_t embree_scene,
    const int32_t* valid8,
    const float* orig24,
    const float* dir24,
    const float* tnear8,
    const float* tfar8,
    int32_t* out_occluded8);

/*
 * Visibility silhouette query matching World::projected_instances() in scene.hpp.
 * Requires the scene to have been created with enable_visibility_filter = 1.
 * Writes up to max_ids unique non-zero instance IDs intersected along the ray
 * through all occluders. Returns number of unique IDs found (>= 0), or -1 on error.
 */
int32_t bs_embree_projected_instances(
    uint64_t embree_scene,
    const float* orig3,
    const float* dir3,
    uint32_t* out_ids,
    uint32_t max_ids);

/* --------------------------------------------------------------------------
 * Intel OIDN 2.3.3 Denoiser (CUDA with Automatic CPU Fallback)
 * -------------------------------------------------------------------------- */

/* Returns 1 if an OIDN CUDA device is supported on this machine, 0 otherwise. */
int32_t bs_oidn_cuda_available(void);

/* Returns 1 if the most recent bs_oidn_denoise call executed on CUDA, 0 if CPU. */
int32_t bs_oidn_last_used_cuda(void);

/*
 * Denoises a linear HDR RGB image (and optional 850 nm NIR channel sharing guides)
 * using BigSky's exact OIDN 2.3.3 pipeline (renderer.cpp:562-612):
 *   1. Prefilter albedo (in-place on device buffer; never mutates caller albedo_rgb).
 *   2. Execute RT HDR filter with cleanAux=true (and albedo/normal guides if provided).
 *   3. If nir_opt != NULL && out_nir_opt != NULL, denoise single-channel NIR with
 *      the same cleaned guides.
 *
 * Buffers are tightly packed float arrays (3 floats/pixel for RGB/albedo/normal,
 * 1 float/pixel for NIR). out_rgb may safely alias color_rgb; out_nir_opt may
 * safely alias nir_opt. If use_cuda != 0 and CUDA is unavailable, falls back
 * transparently to CPU.
 *
 * Returns 0 on success, -1 on error (inspect bs_embree_oidn_last_error()).
 */
int32_t bs_oidn_denoise(
    uint32_t width,
    uint32_t height,
    int32_t use_cuda,
    const float* color_rgb,
    const float* albedo_rgb,
    const float* normal_xyz,
    const float* nir_opt,
    float* out_rgb,
    float* out_nir_opt);

/*
 * Extended OIDN denoiser also supporting optional per-pixel cloud_opacity_opt
 * [width * height] in [0, 1] to prefilter and blend cloud normals identically
 * to renderer.cpp:586-590.
 */
int32_t bs_oidn_denoise_ex(
    uint32_t width,
    uint32_t height,
    int32_t use_cuda,
    const float* color_rgb,
    const float* albedo_rgb,
    const float* normal_xyz,
    const float* nir_opt,
    const float* cloud_opacity_opt,
    float* out_rgb,
    float* out_nir_opt);

/* Releases cached OIDN devices, filters, and buffers (optional cleanup at exit). */
void bs_oidn_shutdown(void);

/* --------------------------------------------------------------------------
 * Diagnostics
 * -------------------------------------------------------------------------- */

/* Returns thread-local NUL-terminated error message ("" when no error). */
const char* bs_embree_oidn_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* BIGSKY_EMBREE_OIDN_BRIDGE_H */
