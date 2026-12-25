#ifndef BIGSKY_CUDA_H
#define BIGSKY_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * BigSky Optional CUDA Acceleration Library — C11 ABI
 *
 * All geometry, BVH, instance, and material structs match `pkg/core` and
 * `pkg/world` `@repr(C)` layouts byte-for-byte (row-major Mat4f, Z-up ENU).
 * ============================================================================ */

/* Material classes (matches pkg/core/spectrum.blood MAT_CLASS_*) */
#define BIGSKY_MAT_CLASS_DIELECTRIC    0u
#define BIGSKY_MAT_CLASS_CONDUCTOR     1u
#define BIGSKY_MAT_CLASS_THIN_FOLIAGE  2u
#define BIGSKY_MAT_CLASS_THIN_GLASS    3u
#define BIGSKY_MAT_CLASS_WATER         4u
#define BIGSKY_MAT_CLASS_EMISSIVE      5u
#define BIGSKY_MAT_CLASS_SNOW_ICE      6u

/* Procedural micro-detail kinds (matches pkg/core/spectrum.blood MICRO_*) */
#define BIGSKY_MICRO_NONE              0u
#define BIGSKY_MICRO_BARK              1u
#define BIGSKY_MICRO_FOLIAGE           2u
#define BIGSKY_MICRO_WATER_WAVE        3u
#define BIGSKY_MICRO_ASPHALT           4u
#define BIGSKY_MICRO_CONCRETE          5u
#define BIGSKY_MICRO_ROOF_SHINGLE      6u
#define BIGSKY_MICRO_CORRUGATED_METAL  7u
#define BIGSKY_MICRO_SOIL_GRAVEL       8u
#define BIGSKY_MICRO_SNOW_SPARKLE      9u
#define BIGSKY_MICRO_URBAN_FACADE     10u
#define BIGSKY_MICRO_RUBBERED_TRACK   11u

/* Key semantic IDs (matches pkg/core/spectrum.blood SEM_*) */
#define BIGSKY_SEM_BACKGROUND          0u
#define BIGSKY_SEM_CLOUD              19u
#define BIGSKY_SEM_FIRE_SMOKE         20u

/* Shutter modes */
#define BIGSKY_SHUTTER_GLOBAL          0u
#define BIGSKY_SHUTTER_ROLLING         1u
#define BIGSKY_SHUTTER_PUSHBROOM_TDI   2u

/* Lens models */
#define BIGSKY_LENS_PINHOLE            0u
#define BIGSKY_LENS_ORTHO              1u
#define BIGSKY_LENS_BROWN_CONRADY      2u
#define BIGSKY_LENS_FISHEYE            3u

/* Atmosphere flags */
#define BIGSKY_ATMO_FLAG_NO_CLOUDS     (1u << 0)
#define BIGSKY_ATMO_FLAG_FLAT_SKY      (1u << 1)

/* Micro-entity kinds (matches pkg/core/fields.blood MICRO_ENTITY_*) */
#define BIGSKY_MICRO_ENTITY_TREE       1u
#define BIGSKY_MICRO_ENTITY_VEHICLE    2u
#define BIGSKY_MICRO_ENTITY_EMBER      3u
#define BIGSKY_MICRO_ENTITY_VESSEL     4u
#define BIGSKY_MICRO_ENTITY_AIRCRAFT   5u
#define BIGSKY_MICRO_ENTITY_PEDESTRIAN 6u

/* Post-processing tone map modes */
#define BIGSKY_TONEMAP_LINEAR          0u
#define BIGSKY_TONEMAP_AGX             1u
#define BIGSKY_TONEMAP_MAXAR           2u
#define BIGSKY_TONEMAP_MAXAR_PAN       3u

/* ============================================================================
 * Shared C-ABI Geometry, BVH, Instance, & Material Structs (1:1 with Blood)
 * ============================================================================ */

/* 40 bytes — matches world.BvhNode */
typedef struct BigskyBvhNode {
    float    min[3];
    float    max[3];
    uint32_t left_first;
    uint32_t right_child;
    uint32_t prim_count;
    uint32_t pad;
} BigskyBvhNode;

/* 104 bytes — matches world.TriPrim */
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

/* 176 bytes — matches world.InstanceDesc (row-major Mat4f matching core.Mat4f) */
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

/* 196 bytes — matches core.PhysicalMaterial */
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

/* 136 bytes — zero implicit padding */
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
    uint32_t shutter_mode;   /* 0=global, 1=rolling, 2=pushbroom_tdi */
    float    exposure_s;
    float    vel[3];
    float    jitter_urad;
    uint32_t lens_model;     /* 0=pinhole, 1=ortho, 2=brown_conrady, 3=fisheye */
    float    k1;
    float    k2;
    float    p1;
    float    p2;
    float    k3;
    float    time_s;
    uint64_t seed;
} BigskyCameraParams;

/* 104 bytes — zero implicit padding */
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
    uint32_t flags;          /* BIGSKY_ATMO_FLAG_* */
    uint64_t cloud_seed;
} BigskyAtmoParams;

/* 80 bytes — zero implicit padding */
typedef struct BigskyHydroFireParams {
    uint32_t nx;
    uint32_t ny;
    uint32_t n_substeps;
    uint32_t boundary_mode;       /* 0=reflective (exact volume conservation), 1=open outflow */
    float    dx_m;
    float    dt_s;
    float    gravity;             /* m/s^2, default 9.80665 */
    float    manning_n;           /* Manning roughness, e.g. 0.035 */
    float    rainfall_mps;        /* m/s uniform rainfall source */
    float    infil_mps;           /* m/s uniform infiltration sink */
    float    erosion_rate;        /* Exner bed erosion coeff */
    float    deposition_rate;     /* Exner sediment settling coeff */
    float    wind_x;              /* m/s 10m wind X */
    float    wind_y;              /* m/s 10m wind Y */
    float    ambient_temp_k;      /* K, e.g. 295.0 */
    float    ignition_temp_k;     /* K, e.g. 560.0 */
    float    rothermel_base_ros;  /* m/s base no-wind no-slope spread rate */
    float    heat_transfer_k;     /* radiative/convective neighbor coupling */
    float    cooling_rate;        /* 1/s thermal cooling */
    float    extinguish_depth_m;  /* m water depth suppressing wildfire */
} BigskyHydroFireParams;

/* 64 bytes — zero implicit padding */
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

/* 88 bytes — zero implicit padding */
typedef struct BigskySensorPostParams {
    uint32_t width;
    uint32_t height;
    uint32_t bit_depth;           /* 0=no ADC clamp, 11..14 typical satellite ADC */
    uint32_t tone_map_mode;       /* BIGSKY_TONEMAP_* */
    float    mtf_nyquist;         /* 0 < mtf <= 1 */
    float    pansharpen_ratio;    /* >= 1.0 (e.g. 1.0 native, 4.0 4:1 pan:MS) */
    float    sharpen_strength;    /* 0..1 MTF compensation */
    float    adjacency_frac;      /* 0..0.5 atmospheric adjacency scatter fraction */
    float    adjacency_sigma_px;  /* Gaussian sigma in pixels */
    float    snr_ref;             /* SNR at 0.30 reflectance (0 = noiseless) */
    float    read_noise_e;        /* RMS read noise in electrons */
    float    prnu_sigma;          /* fixed-pattern PRNU 1-sigma (e.g. 0.005) */
    float    exposure_gain;       /* linear exposure scale prior to tone mapping */
    float    path_rgb[3];         /* atmospheric path radiance for guided chroma */
    float    path_nir;
    float    max_radiance_rgb;    /* ADC full-scale RGB radiance (default 1.0) */
    float    max_radiance_nir;    /* ADC full-scale NIR radiance (default 1.0) */
    uint32_t pad;
    uint64_t seed;                /* deterministic Philox-4x32-10 seed */
} BigskySensorPostParams;

/* Compile-time ABI layout verification */
#if defined(__cplusplus)
static_assert(sizeof(BigskyBvhNode) == 40, "BigskyBvhNode must be 40 bytes");
static_assert(sizeof(BigskyTriPrim) == 104, "BigskyTriPrim must be 104 bytes");
static_assert(sizeof(BigskyInstanceDesc) == 176, "BigskyInstanceDesc must be 176 bytes");
static_assert(sizeof(BigskyMaterial) == 196, "BigskyMaterial must be 196 bytes");
static_assert(sizeof(BigskyCameraParams) == 136, "BigskyCameraParams must be 136 bytes");
static_assert(sizeof(BigskyAtmoParams) == 104, "BigskyAtmoParams must be 104 bytes");
static_assert(sizeof(BigskyHydroFireParams) == 80, "BigskyHydroFireParams must be 80 bytes");
static_assert(sizeof(BigskyMicroEntityParams) == 64, "BigskyMicroEntityParams must be 64 bytes");
static_assert(sizeof(BigskySensorPostParams) == 88, "BigskySensorPostParams must be 88 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BigskyBvhNode) == 40, "BigskyBvhNode must be 40 bytes");
_Static_assert(sizeof(BigskyTriPrim) == 104, "BigskyTriPrim must be 104 bytes");
_Static_assert(sizeof(BigskyInstanceDesc) == 176, "BigskyInstanceDesc must be 176 bytes");
_Static_assert(sizeof(BigskyMaterial) == 196, "BigskyMaterial must be 196 bytes");
_Static_assert(sizeof(BigskyCameraParams) == 136, "BigskyCameraParams must be 136 bytes");
_Static_assert(sizeof(BigskyAtmoParams) == 104, "BigskyAtmoParams must be 104 bytes");
_Static_assert(sizeof(BigskyHydroFireParams) == 80, "BigskyHydroFireParams must be 80 bytes");
_Static_assert(sizeof(BigskyMicroEntityParams) == 64, "BigskyMicroEntityParams must be 64 bytes");
_Static_assert(sizeof(BigskySensorPostParams) == 88, "BigskySensorPostParams must be 88 bytes");
#endif

/* ============================================================================
 * Device Probe & Diagnostics
 * ============================================================================ */

/* Returns 1 if a CUDA GPU is available and ready, 0 otherwise. */
int32_t bigsky_cuda_available(void);

/* Queries primary CUDA device name, total VRAM bytes, and SM count.
 * Returns 0 on success, non-zero on failure. */
int32_t bigsky_cuda_device_info(
    char*     name_out,
    uint64_t  name_cap,
    uint64_t* vram_bytes_out,
    int32_t*  sm_count_out
);

/* Synchronizes the current CUDA device (useful for host-side timing). */
void bigsky_cuda_sync(void);

/* Returns thread-safe last CUDA error description string (empty string if none). */
const char* bigsky_cuda_last_error(void);

/* ============================================================================
 * Scene Cache Management (Persistent Static BLAS + Fast Per-Frame TLAS)
 * ============================================================================ */

/* Uploads static BLAS geometry, BVH nodes, offsets, and material library to VRAM.
 * Returns non-zero opaque handle on success, 0 on failure. */
uint64_t bigsky_cuda_scene_upload(
    const BigskyTriPrim*  tris,
    uint64_t              n_tris,
    const BigskyBvhNode*  blas_nodes,
    uint64_t              n_blas_nodes,
    const uint32_t*       blas_node_offsets,
    const uint32_t*       blas_tri_offsets,
    uint64_t              n_blases,
    const BigskyMaterial* mats,
    uint64_t              n_mats
);

/* Updates per-frame instances and TLAS BVH in VRAM (reuses buffers when capacity suffices).
 * Returns 0 on success, non-zero on failure. */
int32_t bigsky_cuda_scene_update_tlas(
    uint64_t                  scene_handle,
    const BigskyInstanceDesc* instances,
    uint64_t                  n_instances,
    const BigskyBvhNode*      tlas_nodes,
    uint64_t                  n_tlas_nodes,
    const uint32_t*           tlas_inst_indices,
    uint64_t                  n_tlas_indices
);

/* Frees all VRAM associated with `scene_handle`. Safe to call with 0. */
void bigsky_cuda_scene_free(uint64_t scene_handle);

/* ============================================================================
 * Kernel 1: Multispectral Orbital-to-Millimeter Path Tracer
 * ============================================================================ */

/* Traces `cam->width * cam->height` pixels at `cam->spp` samples/pixel across
 * VIS (RGB), NIR (850 nm), SWIR-1 (1610 nm), SWIR-2 (2200 nm), MWIR (4.0 um),
 * and LWIR (10.5 um brightness temperature in K), plus AOVs.
 * Any output pointer may be NULL to skip downloading that channel.
 * Returns 0 on success, non-zero on error. */
int32_t bigsky_cuda_trace_spectral(
    uint64_t                  scene_handle,
    const BigskyCameraParams* cam,
    const BigskyAtmoParams*   atmo,
    float*                    out_rgb,      /* [w * h * 3] */
    float*                    out_nir,      /* [w * h] */
    float*                    out_swir1,    /* [w * h] */
    float*                    out_swir2,    /* [w * h] */
    float*                    out_mwir,     /* [w * h] W/(m^2 sr um) */
    float*                    out_lwir_k,   /* [w * h] Brightness Temp (K) */
    float*                    out_albedo,   /* [w * h * 3] */
    float*                    out_normal,   /* [w * h * 3] */
    float*                    out_depth,    /* [w * h] meters (1e30 on miss) */
    uint32_t*                 out_sem_id,   /* [w * h] */
    uint32_t*                 out_inst_id   /* [w * h] */
);

/* ============================================================================
 * Kernel 2: Spinning / Solid-State LiDAR Ray-Bundle Tracer
 * ============================================================================ */

/* Traces `n_rays` arbitrary LiDAR rays against `scene_handle`.
 * On miss: `out_range[i] = -1.0f`, `out_intensity[i] = 0.0f`,
 *          `out_sem_id[i] = 0`, `out_inst_id[i] = 0`.
 * Returns 0 on success, non-zero on error. */
int32_t bigsky_cuda_lidar_trace(
    uint64_t     scene_handle,
    uint64_t     n_rays,
    const float* ray_origins,        /* [n_rays * 3] */
    const float* ray_dirs,           /* [n_rays * 3] */
    float        tmin,
    float        tmax,
    float        beam_wavelength_nm, /* e.g. 905.0 or 1550.0 */
    float*       out_range,          /* [n_rays] */
    float*       out_intensity,      /* [n_rays] */
    uint32_t*    out_sem_id,         /* [n_rays] */
    uint32_t*    out_inst_id         /* [n_rays] */
);

/* ============================================================================
 * Kernel 3: Coupled 2D Shallow-Water Hydro-Erosion + Rothermel Wildfire Solver
 * ============================================================================ */

/* Steps `nx * ny` SoA fields in-place for `params->n_substeps` completely on GPU.
 * Hydro arrays (`depth, mom_x, mom_y, bed_z, sediment, foam`) and/or wildfire
 * arrays (`fuel_kg_m2, moisture, temp_k, burn_frac, flame_intensity`) may be
 * NULL independently if only one subsystem is active.
 * Returns 0 on success, non-zero on error. */
int32_t bigsky_cuda_hydro_fire_step(
    const BigskyHydroFireParams* params,
    float* depth,
    float* mom_x,
    float* mom_y,
    float* bed_z,
    float* sediment,
    float* foam,
    float* fuel_kg_m2,
    float* moisture,
    float* temp_k,
    float* burn_frac,
    float* flame_intensity
);

/* ============================================================================
 * Kernel 4: Granular Micro-Entity SoA Swarm Solver (1M+ Entities in < 1 ms)
 * ============================================================================ */

/* Direct host-SoA convenience wrapper: uploads, steps `n_substeps` on GPU,
 * and copies updated state back to host arrays. Returns 0 on success. */
int32_t bigsky_cuda_micro_entities_step(
    uint64_t                       n_entities,
    const BigskyMicroEntityParams* params,
    float*                         x,
    float*                         y,
    float*                         z,
    float*                         vx,
    float*                         vy,
    float*                         vz,
    float*                         yaw,
    float*                         sway_x,
    float*                         sway_y,
    float*                         temp_k,
    float*                         scorch,
    const uint32_t*                kind,
    float*                         phase
);

/* Persistent VRAM micro-entity swarm API (eliminates PCIe copies per step). */
uint64_t bigsky_cuda_micro_upload(
    uint64_t        n_entities,
    const float*    x,
    const float*    y,
    const float*    z,
    const float*    vx,
    const float*    vy,
    const float*    vz,
    const float*    yaw,
    const float*    sway_x,
    const float*    sway_y,
    const float*    temp_k,
    const float*    scorch,
    const uint32_t* kind,
    const float*    phase
);

int32_t bigsky_cuda_micro_step_resident(
    uint64_t                       micro_handle,
    const BigskyMicroEntityParams* params
);

int32_t bigsky_cuda_micro_download(
    uint64_t micro_handle,
    float*   x,
    float*   y,
    float*   z,
    float*   vx,
    float*   vy,
    float*   vz,
    float*   yaw,
    float*   sway_x,
    float*   sway_y,
    float*   temp_k,
    float*   scorch,
    float*   phase
);

void bigsky_cuda_micro_free(uint64_t micro_handle);

/* ============================================================================
 * Kernel 5: GPU Optics & Detector v2 Post-Processing
 * ============================================================================ */

/* Runs atmospheric adjacency scatter, Nyquist-calibrated separable MTF/PSF,
 * guided pansharpening, local-range-clamped sharpening, deterministic
 * Philox-4x32-10 Poisson-shot + read + PRNU noise, 11..14-bit ADC quantization,
 * and AgX / Maxar / Maxar-Pan tone mapping entirely on GPU.
 * Any output pointer may be NULL to skip producing/copying that buffer.
 * Returns 0 on success, non-zero on error. */
int32_t bigsky_cuda_sensor_post(
    const BigskySensorPostParams* params,
    const float*                  in_rgb,       /* [w * h * 3] */
    const float*                  in_nir,       /* [w * h] (optional) */
    float*                        out_rgb_lin,  /* [w * h * 3] (optional) */
    float*                        out_nir_lin,  /* [w * h] (optional) */
    uint8_t*                      out_srgb_u8,  /* [w * h * 3] (optional) */
    uint16_t*                     out_adc_u16   /* [w * h * 4] RGBN (optional) */
);

/* ============================================================================
 * Kernel 6: BigSky Sierra Path Tracer (CUDA / OptiX)
 *
 * Exact 1:1 port of src/core/material.cpp, src/render/bsdf.hpp,
 * src/render/atmosphere.cpp, plugins/science/science_plugin.cpp clouds,
 * and src/render/renderer.cpp (two-level instanced triangles + native
 * FlatLinear / RoundBSpline curves + all 8 SurfaceAttrs + AgX tone map).
 *
 * All GPU scene export structs match c_bridge/sierra_scene_bridge.h
 * (BsGpuSceneExport, BsSierraMaterial, BsInstanceState) byte-for-byte.
 * ============================================================================ */

/* Sierra MaterialClass (matches sierra::MaterialClass 1:1) */
#define BIGSKY_SIERRA_MAT_CLASS_OPAQUE_DIELECTRIC 0u
#define BIGSKY_SIERRA_MAT_CLASS_CONDUCTOR         1u
#define BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE      2u
#define BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS        3u
#define BIGSKY_SIERRA_MAT_CLASS_WATER             4u

/* Sierra MicroDetailType (matches sierra::MicroDetailType 1:1, 0..23) */
#define BIGSKY_SIERRA_MICRO_NONE                  0u
#define BIGSKY_SIERRA_MICRO_BARK_FISSURE          1u
#define BIGSKY_SIERRA_MICRO_WOOD_GRAIN            2u
#define BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE        3u
#define BIGSKY_SIERRA_MICRO_BRICK_MASONRY         4u
#define BIGSKY_SIERRA_MICRO_LIME_MORTAR           5u
#define BIGSKY_SIERRA_MICRO_CONCRETE_CAST         6u
#define BIGSKY_SIERRA_MICRO_GRANITE_MINERAL       7u
#define BIGSKY_SIERRA_MICRO_CORRUGATED_METAL      8u
#define BIGSKY_SIERRA_MICRO_RUSTED_METAL          9u
#define BIGSKY_SIERRA_MICRO_SOIL_GRAVEL           10u
#define BIGSKY_SIERRA_MICRO_FOREST_DUFF           11u
#define BIGSKY_SIERRA_MICRO_WATER_RIPPLE          12u
#define BIGSKY_SIERRA_MICRO_SHINGLE_ROOF          13u
#define BIGSKY_SIERRA_MICRO_ASPHALT_PAVING        14u
#define BIGSKY_SIERRA_MICRO_MEMBRANE_ROOF         15u
#define BIGSKY_SIERRA_MICRO_CLAPBOARD_SIDING      16u
#define BIGSKY_SIERRA_MICRO_CEDAR_SHAKE           17u
#define BIGSKY_SIERRA_MICRO_STUCCO_TROWEL         18u
#define BIGSKY_SIERRA_MICRO_STONE_VENEER          19u
#define BIGSKY_SIERRA_MICRO_BOARD_AND_BATTEN      20u
#define BIGSKY_SIERRA_MICRO_SNOW_SPARKLE          21u
#define BIGSKY_SIERRA_MICRO_RUNNING_BOND_BRICK    22u
#define BIGSKY_SIERRA_MICRO_WATER_FLOW            23u

/* Material name-predicate & texture flags (matches BS_SIERRA_MAT_FLAG_*) */
#define BIGSKY_SIERRA_MAT_FLAG_GRAVEL             (1u << 0)
#define BIGSKY_SIERRA_MAT_FLAG_GROUND_SUFFIX      (1u << 1)
#define BIGSKY_SIERRA_MAT_FLAG_STANDING_SEAM      (1u << 2)
#define BIGSKY_SIERRA_MAT_FLAG_ROAD_PAINT         (1u << 3)
#define BIGSKY_SIERRA_MAT_FLAG_SOLAR_PANEL        (1u << 4)
#define BIGSKY_SIERRA_MAT_FLAG_HAS_TEXTURES       (1u << 5)

#define BIGSKY_SIERRA_BUILTIN_MAT_COUNT           30u

/* Curve types (matches BS_CURVE_*) */
#define BIGSKY_SIERRA_CURVE_FLAT_LINEAR           0u
#define BIGSKY_SIERRA_CURVE_ROUND_BSPLINE         1u

/* Atmosphere presets (matches sierra::AtmospherePreset 0..8) */
#define BIGSKY_SIERRA_ATMO_LEGACY                 0
#define BIGSKY_SIERRA_ATMO_ALPINE                 1
#define BIGSKY_SIERRA_ATMO_RURAL                  2
#define BIGSKY_SIERRA_ATMO_INVERSION              3
#define BIGSKY_SIERRA_ATMO_SMOKE                  4
#define BIGSKY_SIERRA_ATMO_CLOUDY                 5
#define BIGSKY_SIERRA_ATMO_FOG                    6
#define BIGSKY_SIERRA_ATMO_MARINE                 7
#define BIGSKY_SIERRA_ATMO_GOLDEN                 8

/* Sierra render flags */
#define BIGSKY_SIERRA_FLAG_OUTPUT_GUIDE_AOVS      (1u << 0)
#define BIGSKY_SIERRA_FLAG_VIGNETTE               (1u << 1)
#define BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC           (1u << 2)
#define BIGSKY_SIERRA_FLAG_DISABLE_AIR_EXP        (1u << 3)
/* Shades in queues sorted by material and traces on the RT cores when the driver offers them.
 * The environment variable BIGSKY_SIERRA_BACKEND (optix, bvh or auto) overrides the choice of
 * traverser. Tiles always use the RT cores if they can. */
#define BIGSKY_SIERRA_FLAG_WAVEFRONT              (1u << 4)
/* Lets neighbouring pixels share the light that reaches their first surface. DI shares sky light and samples
 * glowing triangles directly; GI shares light bounced off other surfaces. Combine them for both. */
#define BIGSKY_SIERRA_FLAG_RESTIR_DI              (1u << 5)
#define BIGSKY_SIERRA_FLAG_RESTIR_GI              (1u << 6)
/* Traces 16 spectral bands, four to a path, and derives RGB and NIR from them. Needs 4 or more samples per pixel. */
#define BIGSKY_SIERRA_FLAG_SPECTRAL16             (1u << 7)
/* Enables extended physical realism features (causal surface weathering & puddles,
 * tile-wide 3D drifting cloud shadows & valley mist crepuscular scattering, automotive
 * clearcoat/emissives, biological foliage variation, and refractive streambed caustics
 * & riffle foam). Off by default so standard renders match the C++ reference engine. */
#define BIGSKY_SIERRA_FLAG_REALISM_ULTRA          (1u << 8)
#define BIGSKY_SIERRA_SPECTRAL_BANDS              16u

/* 192 bytes — matches BsSierraMaterial byte-for-byte */
typedef struct BigskySierraMaterial {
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
} BigskySierraMaterial;

/* 48 bytes — matches BsInstanceState byte-for-byte */
typedef struct BigskySierraInstanceState {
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
} BigskySierraInstanceState;

/* Matches BsGpuMeshDesc byte-for-byte */
typedef struct BigskyGpuMeshDesc {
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
} BigskyGpuMeshDesc;

/* Matches BsGpuCurveSetDesc byte-for-byte */
typedef struct BigskyGpuCurveSetDesc {
    uint64_t vert_start;
    uint64_t vert_count;
    uint64_t seg_start;
    uint64_t seg_count;
    uint32_t material;
    uint32_t part;
    uint32_t curve_type;
    uint32_t has_tints;
    uint32_t has_v;
    uint32_t pad0;
} BigskyGpuCurveSetDesc;

/* Matches BsGpuPrototype byte-for-byte */
typedef struct BigskyGpuPrototype {
    uint32_t mesh_start;
    uint32_t mesh_count;
    uint32_t curve_start;
    uint32_t curve_count;
    uint32_t child_inst_start;
    uint32_t child_inst_count;
} BigskyGpuPrototype;

/* Matches BsGpuInstance byte-for-byte */
typedef struct BigskyGpuInstance {
    uint32_t                  proto_idx;
    uint32_t                  custom_mat_offset;
    uint32_t                  custom_mat_count;
    uint32_t                  is_backdrop;
    float                     xf[16];
    float                     inv_xf[16];
    BigskySierraInstanceState state;
} BigskyGpuInstance;

/* Matches BsGpuSceneExport byte-for-byte */
typedef struct BigskyGpuSceneExport {
    uint64_t        total_mesh_verts;
    const float*    positions;
    const float*    normals;
    const float*    tangents;
    const float*    uvs;
    const float*    attrs;
    const float*    vertex_albedo;

    uint64_t        total_mesh_tris;
    const uint32_t* tri_indices;
    const uint32_t* tri_face_materials;
    const uint16_t* tri_face_parts;

    uint64_t        total_curve_verts;
    const float*    curve_vertices;
    const float*    curve_tints;
    const float*    curve_v;
    uint64_t        total_curve_segs;
    const uint32_t* curve_indices;

    uint32_t                    mesh_count;
    const BigskyGpuMeshDesc*    meshes;
    uint32_t                    curve_set_count;
    const BigskyGpuCurveSetDesc* curve_sets;
    uint32_t                    prototype_count;
    const BigskyGpuPrototype*   prototypes;
    uint32_t                    child_instance_count;
    const BigskyGpuInstance*    child_instances;
    uint32_t                    root_instance_count;
    const BigskyGpuInstance*    root_instances;

    uint32_t                    material_count;
    uint32_t                    scene_mat_count;
    const BigskySierraMaterial* materials;
} BigskyGpuSceneExport;

/* Exact mirror of sierra::AtmosphereSpec */
typedef struct BigskySierraAtmoSpec {
    uint32_t legacy_turbidity;
    float    site_elevation_m;
    double   datum_z_m;
    float    surface_albedo[12];
    float    ozone_du;
    float    pwv_g_cm2;
    float    pbl_height_m;
    float    pbl_aod_550;
    float    angstrom_alpha;
    float    ssa_550;
    float    ssa_spectral_slope;
    float    g_forward;
    float    g_back;
    float    forward_weight;
    float    tropo_aod_550;
    float    tropo_scale_height_m;
    float    strato_aod_550;
    float    lofted_aod_550;
    float    lofted_altitude_m;
    float    lofted_thickness_m;
    float    lofted_angstrom;
    float    lofted_ssa_550;
    float    lofted_g_forward;
    float    fog_extinction_550;
    float    fog_top_z_m;
    float    fog_falloff_m;
    float    fog_g_forward;
    float    fog_patchiness;
    float    cirrus_od;
    float    cirrus_altitude_m;
    float    cirrus_coverage;
    float    cirrus_scale_m;
    float    cumulus_coverage;
    float    cumulus_altitude_m;
    float    cumulus_thickness_m;
    float    cumulus_scale_m;
    float    cumulus_od;
    uint32_t pad0;
    uint64_t cloud_seed;
    float    cloud_wind_x_m;
    float    cloud_wind_y_m;
    float    adjacency_strength;
    float    adjacency_radius_m;
} BigskySierraAtmoSpec;

/* Full tile export: mirrors BsGpuTileExport and its members from c_bridge/sierra_scene_bridge.h.
 * Geometry is read from per-mesh source arrays during upload and not retained. */
#define BIGSKY_GPU_NO_INDEX 0xffffffffu

/* Matches BsTerrainRasterDesc byte-for-byte */
typedef struct BigskyGpuTerrainRaster {
    float          min_xy[2];
    float          max_xy[2];
    int32_t        albedo_rows;
    int32_t        albedo_cols;
    int32_t        landcover_rows;
    int32_t        landcover_cols;
    int32_t        moisture_rows;
    int32_t        moisture_cols;
    const float*   albedo_rgbnir;
    const uint8_t* landcover;
    const float*   moisture;
    uint32_t       materials[15];
} BigskyGpuTerrainRaster;

/* Matches BsTerrainEventFieldDesc byte-for-byte */
typedef struct BigskyGpuEventField {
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
} BigskyGpuEventField;

typedef struct BigskyGpuTileMesh {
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
    uint32_t        raster_idx;       /* index into rasters, or BIGSKY_GPU_NO_INDEX */
    uint32_t        event_field_idx;  /* index into event_fields, or BIGSKY_GPU_NO_INDEX */
} BigskyGpuTileMesh;

typedef struct BigskyGpuTileCurveSet {
    const float*    vertices;         /* [vert_count * 4] (x, y, z, radius) */
    const uint32_t* indices;          /* [seg_count] */
    const float*    tints;            /* [vert_count] or NULL */
    const float*    v;                /* [vert_count] or NULL */
    uint64_t        vert_count;
    uint64_t        seg_count;
    uint32_t        material;
    uint32_t        part;
    uint32_t        curve_type;       /* BIGSKY_SIERRA_CURVE_FLAT_LINEAR or BIGSKY_SIERRA_CURVE_ROUND_BSPLINE */
    uint32_t        event_field_idx;  /* index into event_fields, or BIGSKY_GPU_NO_INDEX */
} BigskyGpuTileCurveSet;

/* MaterialTextures are arbitrary C++ functions of UV. Each is baked once into the
 * square pages that the scene's triangles touch. A page stores
 * BIGSKY_GPU_TEXTURE_PAGE_TEXELS^2 texels, of which the outer ring repeats its neighbours
 * so that bilinear filtering stays inside the page. */
#define BIGSKY_GPU_TEXTURE_PAGE_TEXELS 64u

#define BIGSKY_GPU_TEX_FLAG_ALBEDO     (1u << 0)
#define BIGSKY_GPU_TEX_FLAG_NIR        (1u << 1)
#define BIGSKY_GPU_TEX_FLAG_NORMAL     (1u << 2)
#define BIGSKY_GPU_TEX_FLAG_ROUGHNESS  (1u << 3)
#define BIGSKY_GPU_TEX_FLAG_METALLIC   (1u << 4)
#define BIGSKY_GPU_TEX_FLAG_AO         (1u << 5)
#define BIGSKY_GPU_TEX_FLAG_EMISSION   (1u << 6)

typedef struct BigskyGpuBakedTexture {
    float    uv_min[2];
    float    page_uv;                 /* UV extent of a page's 62 x 62 interior texels */
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t page_table_start;        /* page_table[start + y * grid_w + x], BIGSKY_GPU_NO_INDEX where unbaked */
    uint32_t flags;                   /* BIGSKY_GPU_TEX_FLAG_* */
    uint32_t extra_offset;            /* extra page = page - extra_offset, or BIGSKY_GPU_NO_INDEX */
} BigskyGpuBakedTexture;

/* Fractions of one, packed little endian */
typedef struct BigskyGpuTexel {
    uint16_t albedo_nir[4];           /* IEEE half */
    int16_t  normal_xy[2];            /* tangent-space normal, snorm16 */
    uint16_t roughness;               /* unorm16 */
    uint16_t metallic;                /* unorm16 */
} BigskyGpuTexel;

typedef struct BigskyGpuTexelExtra {
    uint16_t emission_ao[4];          /* IEEE half */
} BigskyGpuTexelExtra;

/* sierra::SunSkySpec without its AtmosphereSpec */
typedef struct BigskyGpuTileLighting {
    float sun_elevation_deg;
    float sun_azimuth_deg;
    float turbidity;
    float sun_intensity;
    float sky_intensity;
    float haze_density;
    float sun_angular_radius_deg;
    uint32_t pad0;
} BigskyGpuTileLighting;

typedef struct BigskyGpuTileExport {
    uint32_t                           mesh_count;
    uint32_t                           curve_set_count;
    const BigskyGpuTileMesh*           meshes;
    const BigskyGpuTileCurveSet*       curve_sets;

    uint32_t                           prototype_count;
    uint32_t                           child_instance_count;
    const BigskyGpuPrototype*          prototypes;
    const BigskyGpuInstance*           child_instances;
    uint32_t                           root_instance_count;  /* scene roots, then backdrop roots */
    uint32_t                           raster_count;
    const BigskyGpuInstance*           root_instances;
    const BigskyGpuTerrainRaster*      rasters;              /* materials[] are IDs local to the instance's library */
    uint32_t                           event_field_count;
    uint32_t                           material_count;
    const BigskyGpuEventField*         event_fields;
    const BigskySierraMaterial*        materials;
    uint32_t                           scene_mat_count;
    uint32_t                           texture_count;
    const int32_t*                     material_textures;    /* [material_count] index into textures, or -1 */
    const BigskyGpuBakedTexture*       textures;
    const uint32_t*                    page_table;
    const BigskyGpuTexel*              texels;               /* [page_count * 64 * 64] */
    const BigskyGpuTexelExtra*         extra_texels;         /* [extra_page_count * 64 * 64] */
    uint32_t                           page_table_count;
    uint32_t                           page_count;
    uint32_t                           extra_page_count;
    uint32_t                           is_tile;              /* 0 for plain asset scenes */

    uint64_t                           seed;                 /* tile seed (0 for assets) */
    double                             anchor[3];
    double                             bounds_min[2];        /* tile footprint in world metres */
    double                             bounds_max[2];
    BigskyGpuTileLighting              lighting;
    BigskySierraAtmoSpec               atmosphere;
    uint32_t                           clouds_in_orbital;    /* 0: clear the clouds for orbital views, as sierra_tile does */
    uint32_t                           pad0;
} BigskyGpuTileExport;

/* Full camera, lighting, and atmosphere configuration for 1:1 Sierra GPU rendering */
typedef struct BigskySierraRenderParams {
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
    float    pixel_aspect;
    double   sensor_altitude_m;
    float    sun_elevation_deg;
    float    sun_azimuth_deg;
    float    turbidity;
    float    sun_intensity;
    float    sky_intensity;
    float    haze_density;
    float    sun_angular_radius_deg;
    uint32_t flags;
    BigskySierraAtmoSpec atmo;
} BigskySierraRenderParams;

#if defined(__cplusplus)
static_assert(sizeof(BigskySierraMaterial) == 192, "BigskySierraMaterial must be 192 bytes");
static_assert(sizeof(BigskySierraInstanceState) == 48, "BigskySierraInstanceState must be 48 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(BigskySierraMaterial) == 192, "BigskySierraMaterial must be 192 bytes");
_Static_assert(sizeof(BigskySierraInstanceState) == 48, "BigskySierraInstanceState must be 48 bytes");
#endif

/* Initializes BigskySierraRenderParams to exact C++ defaults for `atmo_preset`
 * (BIGSKY_SIERRA_ATMO_LEGACY .. BIGSKY_SIERRA_ATMO_GOLDEN; Golden sets sun_elevation_deg = 6). */
void bigsky_cuda_sierra_init_params(
    int32_t                   atmo_preset,
    BigskySierraRenderParams* out_params
);

/* Builds two-level GPU SAH BVHs (triangles + native FlatLinear/RoundBSpline curves,
 * zero flattening!) and uploads the exported scene to GPU VRAM.
 * Returns opaque non-zero handle on success, 0 on failure. */
uint64_t bigsky_cuda_sierra_upload_scene(
    const BigskyGpuSceneExport* exported_scene
);

/* Uploads a complete tile (or asset) from bs_scene_export_gpu_tile: unflattened prototypes, all flat
 * and nested instances, terrain rasters, event fields and baked textures. The export can be
 * released afterwards. Render with params->anchor equal to the export's anchor.
 * Returns a scene handle for the same functions as bigsky_cuda_sierra_upload_scene, 0 on failure. */
uint64_t bigsky_cuda_sierra_upload_tile(
    const BigskyGpuTileExport* exported_tile
);

/* Frees all GPU VRAM and host caches associated with `handle`. Safe to call with 0. */
void bigsky_cuda_sierra_free_scene(uint64_t handle);

/* Traces a full photorealistic Sierra frame on CUDA GPU.
 * Any output pointer may be NULL to skip downloading that buffer.
 * Returns 0 on success, non-zero on error. */
int32_t bigsky_cuda_sierra_render(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_rgb_hdr,   /* [w * h * 3] linear HDR RGB */
    float*                          out_nir,       /* [w * h] 850 nm NIR */
    float*                          out_albedo,    /* [w * h * 3] albedo AOV */
    float*                          out_normal,    /* [w * h * 3] normal AOV */
    float*                          out_depth,     /* [w * h] meters (0 on miss) */
    uint32_t*                       out_part_id,   /* [w * h] PartId */
    uint32_t*                       out_inst_id    /* [w * h] InstanceId */
);

/* Extended render API also returning denoiser guide buffers (seeing through glass/water
 * and compositing volumetric cloud guides) and per-pixel luminance RSE. */
int32_t bigsky_cuda_sierra_render_ex(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_rgb_hdr,       /* [w * h * 3] */
    float*                          out_nir,           /* [w * h] */
    float*                          out_albedo,        /* [w * h * 3] */
    float*                          out_normal,        /* [w * h * 3] */
    float*                          out_depth,         /* [w * h] */
    uint32_t*                       out_part_id,       /* [w * h] */
    uint32_t*                       out_inst_id,       /* [w * h] */
    float*                          out_guide_albedo,  /* [w * h * 3] OIDN guide albedo */
    float*                          out_guide_normal,  /* [w * h * 3] OIDN guide normal */
    float*                          out_cloud_opacity, /* [w * h] OIDN cloud opacity */
    float*                          out_rse            /* [w * h] luminance std error */
);

/* Renders 16 spectral bands with four hero wavelengths per path. `out_radiance16` is the radiance at the camera in
 * W / (m^2 sr um), [w * h * 16], at 400, 440, 480, 520, 560, 600, 640, 680, 720, 780, 850, 950, 1610, 2200, 4000 and
 * 10500 nm. Mirrored glints of the sun are compressed as in RGB. The other outputs may be NULL: RGB (CIE 1931 to
 * linear sRGB) and 850 nm in the renderer's units, and the surface temperature as the thermal camera averages it over
 * a pixel, in kelvin. Takes BIGSKY_SIERRA_FLAG_* like bigsky_cuda_sierra_render(), but never reuses the previous frame.
 * Needs params->spp >= 4. Returns 0 on success. */
int32_t bigsky_cuda_sierra_render_spectral16(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_radiance16,
    float*                          out_rgb_hdr,
    float*                          out_nir,
    float*                          out_thermal_k
);

/* Lets ReSTIR also reuse the previous frame of this scene. `world_to_clip` is that frame's row-major view-projection
 * matrix (x right, y up, both -1..1 across the image after dividing by w); set it before every frame. The history is
 * dropped by itself when the resolution, anchor, sun or atmosphere changes. NULL turns it off, the default.
 * Returns 0 on success. */
int32_t bigsky_cuda_sierra_set_previous_view_proj(
    uint64_t     gpu_scene,
    const double world_to_clip[16]
);

/* Exact 1:1 port of src/cli/lens.hpp metered_exposure() (stops EV).
 * Pass incident_lum = 0.0f when unknown (exact match to sierra_render CLI). */
float bigsky_cuda_sierra_metered_exposure(
    uint32_t     w,
    uint32_t     h,
    const float* hdr_rgb,
    float        incident_lum
);

/* Exact 1:1 port of src/render/renderer.cpp RSE post-denoise detail restoration
 * (for spp >= 24). Modifies io_denoised_rgb (and optional io_denoised_nir_opt) in place. */
int32_t bigsky_cuda_sierra_rse_blend(
    uint32_t     w,
    uint32_t     h,
    uint32_t     spp,
    int32_t      orthographic,
    int32_t      has_clouds,
    const float* raw_hdr_rgb,
    const float* raw_nir_opt,
    const float* depth,
    const float* rse,
    float*       io_denoised_rgb,
    float*       io_denoised_nir_opt
);

/* Exact 1:1 GPU AgX filmic tone map + contrast + sRGB encoding matching
 * src/cli/main.cpp save() + src/render/renderer.cpp agx()/srgb().
 * contrast = 1.0f applies no contrast curve. Returns 0 on success. */
int32_t bigsky_cuda_sierra_tonemap_agx(
    uint32_t     w,
    uint32_t     h,
    const float* hdr_rgb,
    float        exposure_ev,
    float        contrast,
    uint8_t*     out_rgb8
);

/* Reports timing, ray count, and VRAM footprint from the most recent upload/render. */
int32_t bigsky_cuda_sierra_last_stats(
    uint64_t  gpu_scene,
    double*   out_bvh_ms,
    double*   out_sky_ms,
    double*   out_trace_ms,
    uint64_t* out_total_rays,
    uint64_t* out_vram_bytes
);

/* Configuration for BIGSKY_SIERRA_FLAG_REALISM_ULTRA (extended GPU shading & volumetrics). */
typedef struct BigskySierraUltraConfig {
    float    time_s;
    float    causal_strength;        /* 0..1 causal surface weathering, moss, wear, puddles */
    float    cloud_shadow_strength;  /* 0..1 tile-wide 3D drifting cumulus shadows */
    float    valley_mist_strength;   /* 0..1 valley mist & crepuscular scattering */
    float    micro_materials;        /* 0..1 clearcoat, foliage variation, water caustics */
    float    puddle_wetness;         /* 0..1 post-rain asphalt puddle fill */
    float    foliage_season;         /* 0..1 canopy seasonal variation (0=summer, 0.25=late summer) */
    float    wind_mps;               /* ambient wind speed (m/s) for cloud drift & capillary waves */
    uint32_t causal_nx;              /* optional caller-supplied CausalHistoryField width (0=auto) */
    uint32_t causal_ny;              /* optional caller-supplied CausalHistoryField height */
    float    causal_origin_x;
    float    causal_origin_y;
    float    causal_cell_m;
    float    mist_top_z_m;           /* valley mist scale ceiling above site_elevation_m */
    float    mist_extinction;        /* peak valley mist extinction (1/m) */
    uint32_t pad0;
} BigskySierraUltraConfig;

/* Populates physically calibrated defaults for BIGSKY_SIERRA_FLAG_REALISM_ULTRA. */
void bigsky_cuda_sierra_ultra_defaults(BigskySierraUltraConfig* out_cfg);

/* Configures ultra-realism parameters on a GPU scene and optionally uploads a
 * pre-baked BigskyCausalCell[causal_nx * causal_ny] grid from Blood's
 * physics.bake_causal_history() (pass NULL to auto-bake from scene rasters on GPU).
 * Returns 0 on success. */
int32_t bigsky_cuda_sierra_set_ultra(
    uint64_t                       gpu_scene,
    const BigskySierraUltraConfig* cfg,
    const void*                    causal_cells_opt
);

#ifdef __cplusplus
}
#endif

#endif /* BIGSKY_CUDA_H */
