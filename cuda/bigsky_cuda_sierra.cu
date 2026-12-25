/* ============================================================================
 * BigSky CUDA / OptiX Wavefront Path Tracer
 * (cuda/bigsky_cuda_sierra.cu)
 *
 * High-Performance Ampere (sm_86) Architecture:
 *  - Parallel top-level balanced binned-SAH 64-byte child-AABB BVH2 builder
 *    (16 B uint4 GpuTriLeaf, 32 B GpuFlatSeg, 64 B GpuRoundSeg, max_leaf=1
 *     TLAS & Mid-TLAS, hot 64 B GpuInstanceXform split from cold shade state)
 *  - __constant__ c_sierra_scene & c_sierra_sky (zero local-mem struct copies!)
 *  - Pop-less near-child BVH2 traversal on bank-conflict-free __shared__ stack
 *    with vectorized __ldg float4 node loads and Opaque-First AnyHit shadows
 *    (+ flat world-space GpuGlassTri transmittance pass when ThinGlass present)
 *  - Wavefront-compacted 56-bounce Perlin-Worley multi-scattering clouds
 *    (zero warp tail, 100% active cloud photon warps, zero register spills!)
 *  - Exact 1:1 parity with src/core/material.cpp, src/render/bsdf.hpp,
 *    src/render/atmosphere.cpp, plugins/science/science_plugin.cpp,
 *    src/render/scene.hpp (incl. Embree 4 FlatLinear t >= 2r), renderer.cpp
 * ============================================================================ */

#include "bigsky_cuda.h"
#include "sierra_material_1to1.cuh"
#include "sierra_bsdf_1to1.cuh"
#ifndef SIERRA_OPTIX_PROGRAMS
#include "sierra_clouds_1to1.cuh"
#include "sierra_causal_field.cuh"
#include "sierra_volumetrics.cuh"
#include "sierra_micro_materials_v2.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef SIERRA_OPTIX_PROGRAMS
/* This file's OptiX programs (sierra_optix_rt.cuh) as PTX, which build_cuda.sh links in */
extern "C" const char kSierraOptixPtx[], kSierraOptixPtxEnd[];
#endif

namespace sierra_cuda {
namespace {

/* ============================================================================
 * 1. Cache-Line-Aligned GPU BVH2 & Split Hot/Cold Primitive Accelerators
 * ============================================================================ */

/* Empty child convention: child == -1 && count == 0.
 * Leaf child convention:  count > 0  && leaf_start == (uint32_t)(~child).
 * Internal child:         count == 0 && child >= 0. */
struct alignas(64) GpuBvhNode {
    float    l_min[3];
    float    l_max[3];
    float    r_min[3];
    float    r_max[3];
    int32_t  left;
    int32_t  right;
    uint32_t left_count;
    uint32_t right_count;
};
static_assert(sizeof(GpuBvhNode) == 64, "GpuBvhNode must be 64 bytes");

/* Hot 16 B triangle leaf (1 single uint4 __ldg load; i0..i2 already offset by vert_start!)
 * flags bit 31: thin glass in at least one instance (1-cycle opaque-first shadow skip!)
 * Packed scenes also keep the part in bits 20..30 and the local material in bits 0..19. */
struct alignas(16) GpuTriLeaf {
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t flags;
};

/* Cold triangle metadata (read ONLY on hit inside wf_shade_kernel!) */
struct GpuTriMeta {
    uint32_t mesh_idx;
    uint32_t prim_id;
};

/* Hot contiguous FlatLinear needle/grass segment (32 B = 2 float4 __ldg loads) */
struct alignas(16) GpuFlatSeg {
    float4 p0; /* x, y, z, r0 */
    float4 p1; /* x, y, z, r1 */
};

/* Hot contiguous RoundBSpline twig/wire segment pre-converted to Bezier (64 B) */
struct alignas(16) GpuRoundSeg {
    float4 b0;
    float4 b1;
    float4 b2;
    float4 b3;
};

struct GpuCurveMeta {
    uint32_t curve_idx;
    uint32_t seg_id;
};

/* World-space ThinGlass triangle for fast Opaque-First AnyHit shadow filtering */
struct alignas(16) GpuGlassTri {
    float4 v0_ior;      /* xyz = v0, w = ior */
    float4 e1_nir;      /* xyz = v1 - v0, w = nir_transmittance */
    float4 e2_pad;      /* xyz = v2 - v0, w = 0 */
    float4 tr_rgb_pad;  /* xyz = tinted linear RGB transmittance, w = 0 */
};

struct GpuProtoBvh {
    int32_t tri_root;
    int32_t flat_root;
    int32_t round_root;
    int32_t child_root;
};

/* HOT traversal instance data (64 B = ONE single cache line = 4 float4 __ldg loads!) */
struct alignas(64) GpuInstanceXform {
    float4   inv0;      /* row 0 of inv_xf */
    float4   inv1;      /* row 1 of inv_xf */
    float4   inv2;      /* row 2 of inv_xf */
    uint32_t proto_idx;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(GpuInstanceXform) == 64, "GpuInstanceXform must be 64 bytes");

/* COLD shading instance data (read ONLY on hit inside wf_shade_kernel!) */
struct GpuInstanceShade {
    float                     xf[12];
    uint32_t                  custom_mat_offset;
    uint32_t                  custom_mat_count;
    uint32_t                  is_backdrop;
    uint32_t                  proto_idx;
    BigskySierraInstanceState state;
};

/* Top-level TLAS leaf (8 B = 1 uint2 __ldg load!)
 * packed_root:
 *   bits 29..31 == 0 -> whole prototype (uses protos[xform.proto_idx])
 *   bits 29..31 == 1 -> tri_bvh sub-tree at node (packed_root & 0x1fffffff)
 *   bits 29..31 == 2 -> flat_bvh sub-tree at node (packed_root & 0x1fffffff)
 *   bits 29..31 == 3 -> round_bvh sub-tree at node (packed_root & 0x1fffffff)
 *   bits 29..31 == 4 -> child_bvh octant sub-tree at node (packed_root & 0x1fffffff) */
struct alignas(8) GpuTlasLeaf {
    uint32_t inst_idx;
    uint32_t packed_root;
};

struct GpuMeshDescDev {
    uint64_t vert_start;
    uint64_t tri_start;
    uint32_t default_material;
    uint32_t default_part;
    uint32_t flags; /* bit0:normals, bit1:tangents, bit2:uvs, bit3:attrs, bit4:vert_albedo, bit5:double_sided */
    float    albedo_blend;
};

struct GpuCurveSetDescDev {
    uint64_t vert_start;
    uint64_t seg_start;
    uint32_t material;
    uint32_t part;
    uint32_t curve_type;
    uint32_t flags; /* bit0:tints, bit1:v */
    uint32_t event_field_idx;
    uint32_t pad0;
};

/* Tile meshes keep only the vertex attributes they have. An attribute of vertex i
 * is at base + i, modulo 2^32; BIGSKY_GPU_NO_INDEX marks an absent one. */
struct GpuPackedMesh {
    uint32_t vert_start;
    uint32_t normal_base;
    uint32_t tangent_base;
    uint32_t uv_base;
    uint32_t attr_base;
    uint32_t albedo_base;
    uint32_t raster_idx;
    uint32_t event_field_idx;
    float    albedo_blend;
};

/* Tile-only scene data. Rasters and event fields hold device pointers. */
struct GpuPackedView {
    const uint2*                  proto_meshes;   /* first mesh, mesh count */
    const GpuPackedMesh*          meshes;
    const uint32_t*               normals;        /* octahedral snorm16 */
    const uint32_t*               tangents;       /* octahedral snorm16 */
    const float2*                 uvs;
    const uint4*                  attrs;          /* 8 halves in SurfaceAttrs order */
    const uint2*                  vertex_albedo;  /* 4 halves */
    const BigskyGpuTerrainRaster* rasters;
    const BigskyGpuEventField*    event_fields;
    const BigskyGpuBakedTexture*  textures;
    const uint32_t*               page_table;
    const BigskyGpuTexel*         texels;
    const BigskyGpuTexelExtra*    extra_texels;
};

struct SierraSceneGpuView {
    const GpuBvhNode*         bvh_nodes;
    int32_t                   root_tlas_root;
    const GpuTlasLeaf*        root_tlas_leaves;

    int32_t                   macro_tlas_root;
    const GpuTlasLeaf*        macro_tlas_leaves;

    int32_t                   backdrop_tlas_root;
    const GpuTlasLeaf*        backdrop_tlas_leaves;

    const uint32_t*           child_bvh_indices;

    const GpuTriLeaf*         tri_leaves;
    const GpuTriMeta*         tri_meta;

    const GpuFlatSeg*         flat_accel;
    const GpuCurveMeta*       flat_meta;

    const GpuRoundSeg*        round_accel;
    const GpuCurveMeta*       round_meta;

    const GpuProtoBvh*        protos;
    const GpuInstanceXform*   root_xforms;
    const GpuInstanceShade*   root_shades;
    const GpuInstanceXform*   child_xforms;
    const GpuInstanceShade*   child_shades;

    const GpuGlassTri*        glass_tris;
    uint32_t                  glass_tri_count;
    int32_t                   glass_fast_path; /* 1 if all glass tris fit in glass_tris[] */
    float                     glass_min[3];
    float                     glass_max[3];

    const GpuMeshDescDev*     meshes;
    const float*              positions;
    const float*              normals;
    const float*              tangents;
    const float*              uvs;
    const float*              attrs;
    const float*              vertex_albedo;
    const uint32_t*           tri_face_materials;
    const uint16_t*           tri_face_parts;

    const GpuCurveSetDescDev* curve_sets;
    const float4*             curve_vertices;
    const float*              curve_tints;
    const float*              curve_v;
    const uint32_t*           curve_indices;

    const BigskySierraMaterial* materials;
    uint32_t                    material_count;
    uint32_t                    scene_mat_count;
    int32_t                     has_thin_glass;
    int32_t                     has_water;

    const uint2*                flat_insts;  /* RT-core instance -> root, nested child or -1 */
    int32_t                     packed;
    GpuPackedView               tile;
};

#ifndef SIERRA_OPTIX_PROGRAMS
/* Device view for BIGSKY_SIERRA_FLAG_REALISM_ULTRA (weathering, volumetrics, micro-materials).
 * Kept in its own __constant__ slot so SierraSceneGpuView stays byte-identical
 * between host/device shading and SIERRA_OPTIX_PROGRAMS PTX. */
struct SierraUltraGpuView {
    int32_t                 enabled;
    float                   time_s;
    float                   causal_strength;
    float                   cloud_shadow_strength;
    float                   valley_mist_strength;
    float                   micro_materials;
    float                   puddle_wetness;
    float                   foliage_season;
    float                   wind_mps;
    float                   mist_top_z_m;
    float                   mist_extinction;
    uint32_t                tick;
    BigskyCausalFieldHeader causal_hdr;
    const BigskyCausalCell* causal_cells;
    CloudShadowView         cloud_shadow;
    micro_v2::CausticWaves  waves;
    SVec3                   sun_dir;
    SVec3                   sun_rgb;
    SVec3                   sky_rgb;
    float                   site_elev_m;
};

/* Constant-memory resident scene, sky, & ultra views (ZERO local stack copies, hardware broadcast!) */
static __constant__ SierraSceneGpuView c_sierra_scene;
alignas(16) static __constant__ uint8_t c_sierra_sky_bytes[sizeof(SSkyGpuView)];
alignas(16) static __constant__ uint8_t c_sierra_ultra_bytes[sizeof(SierraUltraGpuView)];
__device__ __forceinline__ const SSkyGpuView& c_sierra_sky() {
    return *reinterpret_cast<const SSkyGpuView*>(c_sierra_sky_bytes);
}
__device__ __forceinline__ const SierraUltraGpuView& c_sierra_ultra() {
    return *reinterpret_cast<const SierraUltraGpuView*>(c_sierra_ultra_bytes);
}
#endif

struct SierraProjectionDev {
    SBasis  axes;
    SVec3   cam_rel;
    SVec2   center;
    SVec2   scale;
    float   focus;
    float   aperture_radius;
    float   standoff;
    float   advance;
    float   eye_offset;
    int32_t orthographic;
    int32_t vignette;
    int32_t width;
    int32_t height;
};

struct RawHit {
    float    t;
    float    u;
    float    v;
    float    ngx, ngy, ngz; /* round curves only */
    int32_t  root_inst;
    int32_t  child_inst;
    uint32_t geom_idx; /* tri: leaf index into tri_leaves/tri_meta; curve: curve_idx */
    uint32_t prim_id;  /* tri: unused (read via tri_meta); curve: seg_id */
    uint8_t  hit_type; /* 0=none, 1=tri, 2=flat curve, 3=round curve */
    uint8_t  is_backdrop;
    uint16_t pad0;
};

/* A sun ray, whose c is a reflected weight still to be multiplied by the sun's irradiance.
 * With kDomeRay in path_idx it is a sky ray and c multiplies the radiance of the dome. */
struct ShadowRayItem {
    enum : uint32_t { kDomeRay = 0x80000000u };
    float    ox, oy, oz;
    float    dx, dy, dz;
    float    cr, cg, cb, cnir;
    uint32_t path_idx;
    float    limit;
};

struct AirExpItem {
    float    ox, oy, oz;
    float    sun_x, sun_y, sun_z;
    float    sky_x, sky_y, sky_z;
    float    ar, ag, ab, anir;
    uint32_t path_idx;
};

/* Compact 64 B active cloud photon for wavefront multi-scattering walk */
struct alignas(16) CloudWalkItem {
    float4   pos_wnir;  /* xyz = scatter point p, w = throughput_nir */
    float4   dir_pad;   /* xyz = scatter direction w, w = 0 */
    float4   wrgb_pad;  /* xyz = throughput_rgb, w = 0 */
    uint64_t rng_state;
    uint32_t path_idx;
    uint32_t pad0;
};

struct WaterPathState {
    float   albedo_r, albedo_g, albedo_b, albedo_nir;
    float   trans_r, trans_g, trans_b, trans_nir;
    float   surf_x, surf_y, surf_z;
    float   norm_x, norm_y, norm_z;
    float   ior, silt;
    int32_t entry_bounce;
    int32_t underwater;
};

struct UnderwaterSunItem {
    SVec3    sun;
    SLight   weight;  /* path weight * BSDF * MIS * Fresnel * cosine ratio */
    uint32_t path_idx;
};

enum : uint32_t { kCounters = 10u };

struct SpectralNode;
struct RestirSurface;
struct RestirSample;
struct RestirLight;
struct GpuEmitter;

/* Buffers of sierra_restir.cuh; `surfaces` is null when ReSTIR is off */
struct RestirBuffers {
    RestirSurface*       surfaces;      /* [path] first surface */
    RestirSample*        samples;       /* [path] light that arrives there */
    float4*              base;          /* [path] light that it had before */
    uint32_t*            neighbors;     /* [slots][path] */
    uint32_t*            visible;       /* [path] bit 2k: neighbour k's sample from here, 2k+1: the reverse */
    RestirLight*         lights;
    RestirLight*         chosen;
    RestirSurface*       history_surfaces; /* [pixel] previous frame */
    RestirSample*        history_samples;
    RestirSurface*       next_surfaces;
    RestirSample*        next_samples;
    const GpuEmitter*    emitters;
    const float*         emitter_cdf;
    uint32_t             emitter_count;
    float                emitter_power;
    uint32_t             slots;
    int32_t              share_surface; /* GI */
    float                previous_clip[16];
};

struct WavefrontBuffers {
    uint32_t        max_paths;
    float4*         ray_orig_skip;
    float4*         ray_dir_pdf;
    float4*         ray_eye_strat;
    float4*         weight;
    float4*         result;
    float4*         clarity_falloff;
    float4*         depth_uv;
    uint64_t*       rng_state;
    uint32_t*       pixel_idx;
    uint32_t*       path_flags;
    RawHit*         raw_hits;
    WaterPathState* water;

    /* Per-path primary AOV buffers for 100% race-free, atomic-free multi-sample batching */
    float4*         p_albedo_part;
    float4*         p_normal_inst;
    float4*         p_guide_albedo;
    float4*         p_guide_normal;
    float4*         p_cam_dir_flags;

    uint32_t*       active_q;
    uint32_t*       next_q;
    uint32_t*       hit_q;
    uint32_t*       miss_q;
    ShadowRayItem*  shadow_q;
    ShadowRayItem*  cloud_sun_q;
    AirExpItem*     air_exp_q;
    CloudWalkItem*  walk_q;
    CloudWalkItem*  walk_next_q;

    /* counters:
     * [0]=n_hit, [1]=n_miss, [2]=n_shadow, [3]=n_next,
     * [4]=n_cloud_sun, [5]=n_air_exp, [6]=n_walk_wave, [7]=n_walk_next,
     * [8]=n_dome, [9]=n_water_sun (kCounters in all) */
    uint32_t*           counters;
    uint32_t*           bin_offsets; /* 64-bin ray coherence sort histogram/offsets */
    unsigned long long* total_rays;

    float*    acc_rgb;
    float*    acc_nir;
    float*    acc_albedo;
    float*    acc_normal;
    float*    acc_guide_albedo;
    float*    acc_guide_normal;
    float*    out_depth;
    uint32_t* out_part_id;
    uint32_t* out_inst_id;
    float*    out_cloud_op;
    float*    out_rse;
    float*    best_d;
    double*   lum_sum;
    double*   lum_sq;
    uint8_t*  mirror_flag;
    float3*   sel_eye;
    float3*   sel_dir;
    double*   lwir_sum;    /* thermal window radiance, tiles only */

    float4*   shadow_vis;  /* [shadow_q] transmittance along each shadow ray */
    float*    air_vis;     /* [air_exp_q] */
    uint32_t  max_shadow;
    uint32_t  max_walk;

    /* Second ray per path for sky light that shading asks for (water and ReSTIR DI) */
    float4*   dome_orig;
    float4*   dome_dir;
    float4*   dome_weight;
    uint64_t* dome_rng;
    uint32_t* dome_flags;  /* all zero */
    uint32_t* dome_q;

    /* Sun light refracted into water: ray up to the surface */
    UnderwaterSunItem* water_q;
    float4*   water_orig;
    float4*   water_dir;
    RawHit*   water_hits;
    uint32_t* water_pid_q;

    RestirBuffers restir;

    /* Spectral frames (sierra_spectral16.cuh): the light channels hold bands {hero, hero + 4, hero + 8, hero + 12}. */
    int32_t             hero;           /* -1 in RGB and NIR frames */
    const SpectralNode* spectral_nodes;
    float*              acc_spectral;   /* [pixel][16] */
};

#ifndef SIERRA_OPTIX_PROGRAMS

/* ============================================================================
 * 2. Fast Multi-Threaded Depth-Balanced Binned-SAH BVH2 Builder
 * ============================================================================ */

struct HostAabb {
    float mn[3];
    float mx[3];

    static HostAabb empty() {
        return {{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}};
    }
    bool valid() const { return mn[0] <= mx[0] && mn[1] <= mx[1] && mn[2] <= mx[2]; }
    void expand_pt(float x, float y, float z) {
        if (x < mn[0]) mn[0] = x; if (x > mx[0]) mx[0] = x;
        if (y < mn[1]) mn[1] = y; if (y > mx[1]) mx[1] = y;
        if (z < mn[2]) mn[2] = z; if (z > mx[2]) mx[2] = z;
    }
    void expand(const HostAabb& o) {
        if (!o.valid()) return;
        for (int a = 0; a < 3; ++a) {
            if (o.mn[a] < mn[a]) mn[a] = o.mn[a];
            if (o.mx[a] > mx[a]) mx[a] = o.mx[a];
        }
    }
    float half_area() const {
        if (!valid()) return 0.0f;
        float dx = mx[0] - mn[0];
        float dy = mx[1] - mn[1];
        float dz = mx[2] - mn[2];
        return dx * dy + dy * dz + dz * dx;
    }
    HostAabb transformed(const float m[16]) const {
        if (!valid()) return empty();
        HostAabb out = empty();
        for (int i = 0; i < 8; ++i) {
            float x = (i & 1) ? mx[0] : mn[0];
            float y = (i & 2) ? mx[1] : mn[1];
            float z = (i & 4) ? mx[2] : mn[2];
            out.expand_pt(
                m[0] * x + m[1] * y + m[2]  * z + m[3],
                m[4] * x + m[5] * y + m[6]  * z + m[7],
                m[8] * x + m[9] * y + m[10] * z + m[11]
            );
        }
        return out;
    }
};

struct SahPrim {
    HostAabb box;
    float    c[3];
    uint32_t orig_idx;
};

struct BvhBuilder {
    static constexpr int kBins = 16;

    std::vector<GpuBvhNode>* nodes;
    std::vector<SahPrim>*    prims;
    uint32_t                 leaf_base;
    int                      max_leaf;
    int                      max_depth;
    int                      sah_depth;
    bool                     allow_unbalanced_sah = false;

    static void splice_subtree(std::vector<GpuBvhNode>& dst, const std::vector<GpuBvhNode>& sub,
                               int32_t dst_slot)
    {
        if (sub.empty()) return;
        /* sub[0] goes into dst[dst_slot]; sub[1..] appended at base_off - 1 */
        int32_t tail_base = (int32_t)dst.size() - 1;
        auto remap = [&](int32_t child, uint32_t cnt) -> int32_t {
            if (cnt > 0u || child < 0) return child;
            return child == 0 ? dst_slot : (child + tail_base);
        };
        GpuBvhNode root = sub[0];
        root.left  = remap(root.left,  root.left_count);
        root.right = remap(root.right, root.right_count);
        dst[dst_slot] = root;
        dst.reserve(dst.size() + sub.size() - 1u);
        for (size_t i = 1; i < sub.size(); ++i) {
            GpuBvhNode n = sub[i];
            n.left  = remap(n.left,  n.left_count);
            n.right = remap(n.right, n.right_count);
            dst.push_back(n);
        }
    }

    int32_t build(uint32_t start, uint32_t count, HostAabb& out_box, int par_depth = 0) {
        out_box = HostAabb::empty();
        if (count == 0u) return -1;

        HostAabb cbox = HostAabb::empty();
        for (uint32_t i = start; i < start + count; ++i) {
            out_box.expand((*prims)[i].box);
            cbox.expand_pt((*prims)[i].c[0], (*prims)[i].c[1], (*prims)[i].c[2]);
        }

        if ((int)count <= max_leaf) {
            int32_t root_idx = (int32_t)nodes->size();
            GpuBvhNode node{};
            for (int a = 0; a < 3; ++a) {
                node.l_min[a] = out_box.mn[a];
                node.l_max[a] = out_box.mx[a];
                node.r_min[a] = 0.0f;
                node.r_max[a] = 0.0f;
            }
            node.left        = ~(int32_t)(leaf_base + start);
            node.left_count  = count;
            node.right       = -1;
            node.right_count = 0u;
            nodes->push_back(node);
            return root_idx;
        }

        int32_t root_idx = (int32_t)nodes->size();
        nodes->push_back(GpuBvhNode{});
        build_internal(root_idx, start, count, out_box, cbox, 0, par_depth);
        return root_idx;
    }

    void build_internal(int32_t node_idx, uint32_t start, uint32_t count,
                        const HostAabb& bounds, const HostAabb& cbox, int depth, int par_depth)
    {
        uint32_t mid = start + (count >> 1);
        bool used_sah = false;

        if (depth < sah_depth) {
            float best_cost = 1e30f;
            int best_axis = -1;
            int best_split = -1;

            struct Bin {
                HostAabb box;
                uint32_t cnt;
            };

            for (int axis = 0; axis < 3; ++axis) {
                float ext = cbox.mx[axis] - cbox.mn[axis];
                if (ext <= 1e-7f) continue;
                float inv_ext = (float)kBins / ext;

                Bin bins[kBins];
                for (int b = 0; b < kBins; ++b) {
                    bins[b].box = HostAabb::empty();
                    bins[b].cnt = 0u;
                }
                for (uint32_t i = start; i < start + count; ++i) {
                    int b = (int)(((*prims)[i].c[axis] - cbox.mn[axis]) * inv_ext);
                    if (b < 0) b = 0; else if (b >= kBins) b = kBins - 1;
                    bins[b].box.expand((*prims)[i].box);
                    bins[b].cnt++;
                }

                HostAabb right_box[kBins];
                uint32_t right_cnt[kBins];
                HostAabb rb = HostAabb::empty();
                uint32_t rc = 0u;
                for (int b = kBins - 1; b >= 1; --b) {
                    rb.expand(bins[b].box);
                    rc += bins[b].cnt;
                    right_box[b] = rb;
                    right_cnt[b] = rc;
                }

                HostAabb lb = HostAabb::empty();
                uint32_t lc = 0u;
                for (int b = 0; b < kBins - 1; ++b) {
                    lb.expand(bins[b].box);
                    lc += bins[b].cnt;
                    uint32_t r_c = right_cnt[b + 1];
                    if (lc == 0u || r_c == 0u) continue;
                    float cost = (float)lc * lb.half_area() + (float)r_c * right_box[b + 1].half_area();
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_axis = axis;
                        best_split = b + 1;
                    }
                }
            }

            if (best_axis >= 0) {
                float ext = cbox.mx[best_axis] - cbox.mn[best_axis];
                float inv_ext = (float)kBins / ext;
                auto it = std::partition(prims->begin() + start, prims->begin() + start + count,
                    [&](const SahPrim& sp) {
                        int b = (int)((sp.c[best_axis] - cbox.mn[best_axis]) * inv_ext);
                        if (b < 0) b = 0; else if (b >= kBins) b = kBins - 1;
                        return b < best_split;
                    });
                uint32_t split_pos = (uint32_t)(it - prims->begin());
                uint32_t lc = split_pos - start;
                uint32_t rc = count - lc;
                if (lc > 0u && rc > 0u && (allow_unbalanced_sah || !(count > 256u && std::min(lc, rc) * 32u < count))) {
                    mid = split_pos;
                    used_sah = true;
                }
            }
        }

        if (!used_sah) {
            int axis = 0;
            float e0 = bounds.mx[0] - bounds.mn[0];
            float e1 = bounds.mx[1] - bounds.mn[1];
            float e2 = bounds.mx[2] - bounds.mn[2];
            if (e1 > e0 && e1 >= e2) axis = 1;
            else if (e2 > e0 && e2 > e1) axis = 2;
            std::nth_element(prims->begin() + start, prims->begin() + mid, prims->begin() + start + count,
                [axis](const SahPrim& a, const SahPrim& b) { return a.c[axis] < b.c[axis]; });
        }

        uint32_t l_cnt = mid - start;
        uint32_t r_cnt = count - l_cnt;
        HostAabb l_box = HostAabb::empty(), l_cbox = HostAabb::empty();
        for (uint32_t i = start; i < mid; ++i) {
            l_box.expand((*prims)[i].box);
            l_cbox.expand_pt((*prims)[i].c[0], (*prims)[i].c[1], (*prims)[i].c[2]);
        }
        HostAabb r_box = HostAabb::empty(), r_cbox = HostAabb::empty();
        for (uint32_t i = mid; i < start + count; ++i) {
            r_box.expand((*prims)[i].box);
            r_cbox.expand_pt((*prims)[i].c[0], (*prims)[i].c[1], (*prims)[i].c[2]);
        }

        int32_t l_child = -1, r_child = -1;
        uint32_t l_leaf = 0u, r_leaf = 0u;
        int eff_max_leaf = (depth >= max_depth) ? (int)count : max_leaf;

        if ((int)l_cnt <= eff_max_leaf) {
            l_child = ~(int32_t)(leaf_base + start);
            l_leaf = l_cnt;
        } else {
            l_child = (int32_t)nodes->size();
            nodes->push_back(GpuBvhNode{});
        }

        if ((int)r_cnt <= eff_max_leaf) {
            r_child = ~(int32_t)(leaf_base + mid);
            r_leaf = r_cnt;
        } else {
            r_child = (int32_t)nodes->size();
            nodes->push_back(GpuBvhNode{});
        }

        {
            GpuBvhNode& node = (*nodes)[node_idx];
            for (int a = 0; a < 3; ++a) {
                node.l_min[a] = l_box.mn[a];
                node.l_max[a] = l_box.mx[a];
                node.r_min[a] = r_box.mn[a];
                node.r_max[a] = r_box.mx[a];
            }
            node.left = l_child;
            node.right = r_child;
            node.left_count = l_leaf;
            node.right_count = r_leaf;
        }

        /* Parallelize top splits on large meshes (e.g. 835K terrain tris) across CPU cores! */
        if (par_depth > 0 && l_leaf == 0u && r_leaf == 0u && count >= 16384u) {
            std::vector<GpuBvhNode> sub_l, sub_r;
            sub_l.reserve(l_cnt / 2u + 8u);
            sub_r.reserve(r_cnt / 2u + 8u);
            sub_l.push_back(GpuBvhNode{});
            sub_r.push_back(GpuBvhNode{});

            auto fut_r = std::async(std::launch::async, [&]() {
                BvhBuilder br{&sub_r, prims, leaf_base, max_leaf, max_depth, sah_depth, allow_unbalanced_sah};
                br.build_internal(0, mid, r_cnt, r_box, r_cbox, depth + 1, par_depth - 1);
            });
            BvhBuilder bl{&sub_l, prims, leaf_base, max_leaf, max_depth, sah_depth, allow_unbalanced_sah};
            bl.build_internal(0, start, l_cnt, l_box, l_cbox, depth + 1, par_depth - 1);
            fut_r.get();

            splice_subtree(*nodes, sub_l, l_child);
            splice_subtree(*nodes, sub_r, r_child);
        } else {
            if (l_leaf == 0u) build_internal(l_child, start, l_cnt, l_box, l_cbox, depth + 1, 0);
            if (r_leaf == 0u) build_internal(r_child, mid, r_cnt, r_box, r_cbox, depth + 1, 0);
        }
    }
};

#endif /* SIERRA_OPTIX_PROGRAMS */

/* ============================================================================
 * 3. Unified Zero-Call, Zero-Spill __shared__-Stack BVH2 Traversal State Machine
 * ============================================================================ */

#ifndef SIERRA_OPTIX_PROGRAMS
constexpr int kWfBlockThreads = 128;
constexpr int kSmemStackCap   = 48; /* 48 * 128 * 4 = 24 KB/block -> 4 blocks = 96 KB <= 100 KB on sm_86 */

__device__ __forceinline__ SVec3 mat4_point(const float m[12], SVec3 p) {
    return {
        m[0] * p.x + m[1] * p.y + m[2]  * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6]  * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
    };
}

__device__ __forceinline__ SVec3 mat4_vec(const float m[12], SVec3 v) {
    return {
        m[0] * v.x + m[1] * v.y + m[2]  * v.z,
        m[4] * v.x + m[5] * v.y + m[6]  * v.z,
        m[8] * v.x + m[9] * v.y + m[10] * v.z
    };
}

__device__ __forceinline__ void xform_ray_inv(
    const GpuInstanceXform* xf_arr, int32_t idx, SVec3 orig, SVec3 dir,
    SVec3& o_out, SVec3& d_out, uint32_t& out_proto)
{
    const float4* ptr = reinterpret_cast<const float4*>(xf_arr + idx);
    float4 r0 = __ldg(ptr + 0);
    float4 r1 = __ldg(ptr + 1);
    float4 r2 = __ldg(ptr + 2);
    uint4  r3 = __ldg(reinterpret_cast<const uint4*>(ptr + 3));
    o_out = {
        r0.x * orig.x + r0.y * orig.y + r0.z * orig.z + r0.w,
        r1.x * orig.x + r1.y * orig.y + r1.z * orig.z + r1.w,
        r2.x * orig.x + r2.y * orig.y + r2.z * orig.z + r2.w
    };
    d_out = {
        r0.x * dir.x + r0.y * dir.y + r0.z * dir.z,
        r1.x * dir.x + r1.y * dir.y + r1.z * dir.z,
        r2.x * dir.x + r2.y * dir.y + r2.z * dir.z
    };
    out_proto = r3.x;
}

#endif

__device__ __forceinline__ void mat34_mul(const float a[12], const float b[12], float out[12]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 4 + c] = a[r * 4 + 0] * b[0 * 4 + c] +
                             a[r * 4 + 1] * b[1 * 4 + c] +
                             a[r * 4 + 2] * b[2 * 4 + c];
        }
        out[r * 4 + 3] = a[r * 4 + 0] * b[3] + a[r * 4 + 1] * b[7] + a[r * 4 + 2] * b[11] + a[r * 4 + 3];
    }
}

__device__ __forceinline__ SVec3 transform_normal(const float m[12], SVec3 n) {
    SVec3 x{m[0], m[4], m[8]};
    SVec3 y{m[1], m[5], m[9]};
    SVec3 z{m[2], m[6], m[10]};
    SVec3 c = cross(y, z);
    SVec3 res = c * n.x + cross(z, x) * n.y + cross(x, y) * n.z;
    return normalize(dot(x, c) < 0.0f ? -res : res);
}

#ifndef SIERRA_OPTIX_PROGRAMS
__device__ __forceinline__ SVec3 safe_inv_dir(SVec3 d) {
    return {
        fabsf(d.x) > 1e-12f ? (1.0f / d.x) : copysignf(1e12f, d.x),
        fabsf(d.y) > 1e-12f ? (1.0f / d.y) : copysignf(1e12f, d.y),
        fabsf(d.z) > 1e-12f ? (1.0f / d.z) : copysignf(1e12f, d.z)
    };
}

__device__ __forceinline__ void load_bvh_node(
    const GpuBvhNode* nodes, int32_t idx,
    float4& q0, float4& q1, float4& q2, int4& q3)
{
    const float4* p = reinterpret_cast<const float4*>(nodes + idx);
    q0 = __ldg(p + 0); /* l_min.xyz, l_max.x */
    q1 = __ldg(p + 1); /* l_max.yz,  r_min.xy */
    q2 = __ldg(p + 2); /* r_min.z,   r_max.xyz */
    q3 = __ldg(reinterpret_cast<const int4*>(p + 3)); /* left, right, left_count, right_count */
}

__device__ __forceinline__ float slab_hit_fma(
    float mnx, float mny, float mnz, float mxx, float mxy, float mxz,
    SVec3 inv_d, SVec3 neg_o_inv, float tmin, float tmax)
{
    float tx0 = fmaf(mnx, inv_d.x, neg_o_inv.x);
    float tx1 = fmaf(mxx, inv_d.x, neg_o_inv.x);
    float ty0 = fmaf(mny, inv_d.y, neg_o_inv.y);
    float ty1 = fmaf(mxy, inv_d.y, neg_o_inv.y);
    float tz0 = fmaf(mnz, inv_d.z, neg_o_inv.z);
    float tz1 = fmaf(mxz, inv_d.z, neg_o_inv.z);

    float t0 = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), tmin));
    float t1 = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fminf(fmaxf(tz0, tz1), tmax));
    return t0 <= t1 * 1.00000024f ? t0 : 1e35f;
}

__device__ __forceinline__ float slab_hit_f(
    float mnx, float mny, float mnz, float mxx, float mxy, float mxz,
    SVec3 orig, SVec3 inv_d, float tmin, float tmax)
{
    SVec3 neg_o_inv{-orig.x * inv_d.x, -orig.y * inv_d.y, -orig.z * inv_d.z};
    return slab_hit_fma(mnx, mny, mnz, mxx, mxy, mxz, inv_d, neg_o_inv, tmin, tmax);
}

#endif

__device__ __forceinline__ bool intersect_flat_seg(
    const GpuFlatSeg* segs, uint32_t idx, SVec3 o, SVec3 d, float inv_d2, float tmin, float tmax,
    float& out_t, float& out_u, float& out_v)
{
    const float4* p = reinterpret_cast<const float4*>(segs + idx);
    float4 p0 = __ldg(p + 0);
    float4 p1 = __ldg(p + 1);
    SVec3 T{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    SVec3 U{p0.x - o.x, p0.y - o.y, p0.z - o.z};
    SVec3 W_raw = cross(d, T);
    float w2 = dot(W_raw, W_raw);
    if (w2 <= 1e-22f) return false;
    float inv_w2 = 1.0f / w2;
    float u = dot(W_raw, cross(U, d)) * inv_w2;
    if (u < 0.0f || u > 1.0f) return false;
    float r = p0.w + u * (p1.w - p0.w);
    if (r <= 0.0f) return false;
    float v = -dot(U, W_raw) * sqrtf(inv_w2) / r;
    if (fabsf(v) > 1.0f) return false;
    float t = dot(U + T * u, d) * inv_d2;
    /* Exact Intel Embree 4 RTC_GEOMETRY_TYPE_FLAT_LINEAR_CURVE rule: t * |d| >= 2 * r */
    if (t <= tmin || t >= tmax || t * t < 4.0f * r * r * inv_d2) return false;
    out_t = t;
    out_u = u;
    out_v = v;
    return true;
}

__device__ __noinline__ bool intersect_round_seg(
    const GpuRoundSeg& seg, SVec3 o, SVec3 d, float tmin, float tmax,
    float& out_t, float& out_u, SVec3& out_ng_local)
{
    float d2 = dot(d, d);
    if (d2 <= 1e-24f) return false;
    float d_len = sqrtf(d2);
    float inv_dlen = 1.0f / d_len;
    SVec3 d_hat = d * inv_dlen;
    float z_min = tmin * d_len;
    float z_max = tmax * d_len;

    SBasis rb = SBasis::from_normal(d_hat);
    auto to_ray = [&](float4 p) -> float4 {
        SVec3 q{p.x - o.x, p.y - o.y, p.z - o.z};
        return make_float4(dot(q, rb.tangent), dot(q, rb.bitangent), dot(q, d_hat), p.w);
    };

    float4 q0 = to_ray(seg.b0);
    float4 q1 = to_ray(seg.b1);
    float4 q2 = to_ray(seg.b2);
    float4 q3 = to_ray(seg.b3);

    float mnx = fminf(fminf(q0.x - q0.w, q1.x - q1.w), fminf(q2.x - q2.w, q3.x - q3.w));
    float mxx = fmaxf(fmaxf(q0.x + q0.w, q1.x + q1.w), fmaxf(q2.x + q2.w, q3.x + q3.w));
    if (mxx < 0.0f || mnx > 0.0f) return false;
    float mny = fminf(fminf(q0.y - q0.w, q1.y - q1.w), fminf(q2.y - q2.w, q3.y - q3.w));
    float mxy = fmaxf(fmaxf(q0.y + q0.w, q1.y + q1.w), fmaxf(q2.y + q2.w, q3.y + q3.w));
    if (mxy < 0.0f || mny > 0.0f) return false;
    float mnz = fminf(fminf(q0.z - q0.w, q1.z - q1.w), fminf(q2.z - q2.w, q3.z - q3.w));
    float mxz = fmaxf(fmaxf(q0.z + q0.w, q1.z + q1.w), fmaxf(q2.z + q2.w, q3.z + q3.w));
    if (mxz < z_min || mnz > z_max) return false;

    /* Solve near the curve: at 700 m the quadratic below would lose a 6 mm cable to rounding. */
    const float z_ref = 0.5f * (mnz + mxz);
    q0.z -= z_ref; q1.z -= z_ref; q2.z -= z_ref; q3.z -= z_ref;
    z_min -= z_ref;
    z_max -= z_ref;

    auto eval_q = [&](float u) -> float4 {
        float v = 1.0f - u;
        float w0 = v * v * v, w1 = 3.0f * v * v * u, w2 = 3.0f * v * u * u, w3 = u * u * u;
        return make_float4(
            w0 * q0.x + w1 * q1.x + w2 * q2.x + w3 * q3.x,
            w0 * q0.y + w1 * q1.y + w2 * q2.y + w3 * q3.y,
            w0 * q0.z + w1 * q1.z + w2 * q2.z + w3 * q3.z,
            w0 * q0.w + w1 * q1.w + w2 * q2.w + w3 * q3.w
        );
    };

    float best_z = z_max;
    float best_u = -1.0f;
    float4 a = q0;
    for (int k = 0; k < 4; ++k) {
        float u0 = (float)k * 0.25f;
        float u1 = (float)(k + 1) * 0.25f;
        float4 b = (k == 3) ? q3 : eval_q(u1);

        if (fmaxf(a.x + a.w, b.x + b.w) >= 0.0f && fminf(a.x - a.w, b.x - b.w) <= 0.0f &&
            fmaxf(a.y + a.w, b.y + b.w) >= 0.0f && fminf(a.y - a.w, b.y - b.w) <= 0.0f) {
            float vx = b.x - a.x, vy = b.y - a.y, vz = b.z - a.z, dr = b.w - a.w;
            float denom = vx * vx + vy * vy + vz * vz - dr * dr;
            if (denom > 1e-12f) {
                float inv_den = 1.0f / denom;
                float s0 = -(a.x * vx + a.y * vy + a.z * vz - a.w * dr) * inv_den;
                float s1 = vz * inv_den;
                float p0x = a.x + s0 * vx, p1x = s1 * vx;
                float p0y = a.y + s0 * vy, p1y = s1 * vy;
                float p0z = a.z + s0 * vz, p1z = s1 * vz - 1.0f;
                float r0  = a.w + s0 * dr, r1  = s1 * dr;
                float A = p1x * p1x + p1y * p1y + p1z * p1z - r1 * r1;
                float B = p0x * p1x + p0y * p1y + p0z * p1z - r0 * r1;
                float C = p0x * p0x + p0y * p0y + p0z * p0z - r0 * r0;
                float disc = B * B - A * C;
                if (disc >= 0.0f && fabsf(A) > 1e-12f) {
                    float sd = sqrtf(disc);
                    float invA = 1.0f / A;
                    float z0 = (-B - sd) * invA;
                    float z1 = (-B + sd) * invA;
                    if (z0 > z1) { float tmp = z0; z0 = z1; z1 = tmp; }
                    float z_cand = (z0 > z_min) ? z0 : z1;
                    if (z_cand > z_min && z_cand < best_z) {
                        float s = s0 + s1 * z_cand;
                        if (s >= 0.0f && s <= 1.0f) {
                            best_z = z_cand;
                            best_u = u0 + s * (u1 - u0);
                        }
                    }
                }
            }
            float d2_a = a.x * a.x + a.y * a.y;
            if (d2_a <= a.w * a.w) {
                float dz = sqrtf(fmaxf(0.0f, a.w * a.w - d2_a));
                float z_sph = a.z - dz;
                if (z_sph <= z_min) z_sph = a.z + dz;
                if (z_sph > z_min && z_sph < best_z) { best_z = z_sph; best_u = u0; }
            }
            if (k == 3) {
                float d2_b = b.x * b.x + b.y * b.y;
                if (d2_b <= b.w * b.w) {
                    float dz = sqrtf(fmaxf(0.0f, b.w * b.w - d2_b));
                    float z_sph = b.z - dz;
                    if (z_sph <= z_min) z_sph = b.z + dz;
                    if (z_sph > z_min && z_sph < best_z) { best_z = z_sph; best_u = 1.0f; }
                }
            }
        }
        a = b;
    }
    if (best_u < 0.0f) return false;
    float4 cp = eval_q(best_u);
    out_t = (best_z + z_ref) * inv_dlen;
    out_u = best_u;
    out_ng_local = normalize(rb.tangent * -cp.x + rb.bitangent * -cp.y + d_hat * (best_z - cp.z));
    return true;
}

/* ============================================================================
 * Instance State, Materials & Glass Shared by Both Traversers
 * ============================================================================ */

__device__ __forceinline__ float ray_epsilon(SVec3 p) {
    return fmaxf(2e-6f, 6.0f * 1.1920929e-7f * max_component(abs_v(p)));
}

#ifndef SIERRA_OPTIX_PROGRAMS
__device__ __forceinline__ BigskySierraInstanceState combine_inst_state(
    BigskySierraInstanceState base, const BigskySierraInstanceState& child)
{
    if (child.instance_id) base.instance_id = child.instance_id;
    if (child.part_override) base.part_override = child.part_override;
    if (child.material_override) base.material_override = child.material_override;
    base.tint_scale[0] *= child.tint_scale[0];
    base.tint_scale[1] *= child.tint_scale[1];
    base.tint_scale[2] *= child.tint_scale[2];
    base.nir_scale *= child.nir_scale;
    base.weathering = saturate(base.weathering + child.weathering);
    base.moisture = saturate(base.moisture + child.moisture);
    base.scorch = saturate(base.scorch + child.scorch);
    base.snow = saturate(base.snow + child.snow);
    if (child.char_temp_k > base.char_temp_k) base.char_temp_k = child.char_temp_k;
    return base;
}
#endif

__host__ __device__ __forceinline__ uint32_t resolve_global_mat(
    uint32_t local_id, uint32_t custom_offset, uint32_t custom_count,
    uint32_t scene_mat_count, uint32_t material_count)
{
    if (custom_count > 0u && local_id >= BIGSKY_SIERRA_BUILTIN_MAT_COUNT &&
        (local_id - BIGSKY_SIERRA_BUILTIN_MAT_COUNT) < custom_count) {
        uint32_t idx = custom_offset + (local_id - BIGSKY_SIERRA_BUILTIN_MAT_COUNT);
        return idx < material_count ? idx : 0u;
    }
    return local_id < scene_mat_count ? local_id : 0u;
}

__device__ __forceinline__ uint32_t raw_hit_global_mat(const SierraSceneGpuView& sc, const RawHit& rh) {
    const GpuInstanceShade& rinst = sc.root_shades[rh.root_inst];
    uint32_t local_mat = rinst.state.material_override;
    if (rh.child_inst >= 0) {
        uint32_t co = sc.child_shades[rh.child_inst].state.material_override;
        if (co) local_mat = co;
    }
    if (!local_mat) {
        if (rh.hit_type != 1u) {
            local_mat = sc.curve_sets[rh.geom_idx].material;
        } else if (sc.packed) {
            local_mat = sc.tri_leaves[rh.geom_idx].flags & 0xfffffu;
        } else {
            GpuTriMeta tm = sc.tri_meta[rh.geom_idx];
            local_mat = sc.tri_face_materials[sc.meshes[tm.mesh_idx].tri_start + tm.prim_id];
        }
    }
    return resolve_global_mat(local_mat, rinst.custom_mat_offset, rinst.custom_mat_count,
                              sc.scene_mat_count, sc.material_count);
}

__device__ __forceinline__ SVec3 load_position(const SierraSceneGpuView& sc, uint32_t i) {
    const float* p = sc.positions + (uint64_t)i * 3ULL;
    return {p[0], p[1], p[2]};
}

__device__ __forceinline__ SVec3 triangle_normal(const SierraSceneGpuView& sc, const GpuTriLeaf& tl) {
    SVec3 v0 = load_position(sc, tl.i0);
    return cross(load_position(sc, tl.i1) - v0, load_position(sc, tl.i2) - v0);
}

/* Light passed by the thin glass at `rh`, and the point where a ray goes on behind it.
 * False when the surface there is not thin glass. */
__device__ inline bool thin_glass_pane(
    const SierraSceneGpuView& sc, const RawHit& rh, SVec3 ray_orig, SVec3 ray_dir, SLight& passed, SVec3& beyond)
{
    if (rh.hit_type != 1u) return false;
    const BigskySierraMaterial& mat = sc.materials[raw_hit_global_mat(sc, rh)];
    if (mat.mat_class != BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) return false;
    const GpuInstanceShade& rinst = sc.root_shades[rh.root_inst];
    float xf_buf[12];
    const float* xf = rinst.xf;
    SVec3 tint{rinst.state.tint_scale[0], rinst.state.tint_scale[1], rinst.state.tint_scale[2]};
    if (rh.child_inst >= 0) {
        const GpuInstanceShade& cinst = sc.child_shades[rh.child_inst];
        mat34_mul(rinst.xf, cinst.xf, xf_buf);
        xf = xf_buf;
        tint *= SVec3{cinst.state.tint_scale[0], cinst.state.tint_scale[1], cinst.state.tint_scale[2]};
    }
    SVec3 ng = transform_normal(xf, triangle_normal(sc, sc.tri_leaves[rh.geom_idx]));
    bool inside = dot(ng, ray_dir) > 0.0f;
    SVec3 n = inside ? -ng : ng;
    SVec3 pos = ray_orig + ray_dir * rh.t;
    SVec3 magnitude = abs_v(pos) + abs_v(SVec3{xf[3], xf[7], xf[11]});
    beyond = pos - n * fmaxf(2e-6f, 1.1920929e-7f * (3.0f * dot(abs_v(ng), magnitude) + rh.t));
    SEvaluatedSurface s{};
    s.mat_class = BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS;
    s.ior = mat.ior;
    s.bump_normal = n;
    s.transmittance = clamp(spectrum12_to_linear_srgb(mat.transmittance) * tint, 0.0f, 1.0f);
    s.nir_transmittance = saturate(mat.transmittance[10]);
    SInterface pane = eval_interface(s, n, inside, -ray_dir);
    passed = pane.filter * (1.0f - pane.reflection);
    return true;
}

} // namespace
} // namespace sierra_cuda

#include "sierra_optix_rt.cuh"

#ifndef SIERRA_OPTIX_PROGRAMS
namespace sierra_cuda {
namespace {

/* Unified single-loop BVH2 traversal control opcodes (bit 31 = 1 -> control, 0 -> node_idx) */
constexpr int32_t kModeRootTlas    = 0;
constexpr int32_t kModeChildTlas   = 1;
constexpr int32_t kModeTriBlas     = 2;
constexpr int32_t kModeFlatBlas    = 3;
constexpr int32_t kModeRoundBlas   = 4;

constexpr int32_t kCtrlOpShift     = 28;
constexpr int32_t kCtrlPayloadMask = 0x0fffffff;
constexpr int32_t kOpPopToRoot     = 0;
constexpr int32_t kOpPopToChild    = 1;
constexpr int32_t kOpVisitRootLeaf = 2;
constexpr int32_t kOpVisitChildLeaf= 3;
constexpr int32_t kOpEnterTri      = 4;
constexpr int32_t kOpEnterFlat     = 5;
constexpr int32_t kOpEnterRound    = 6;
constexpr int32_t kOpEnterChildTlas= 7;

__device__ __forceinline__ int32_t make_ctrl(int32_t op, int32_t payload) {
    return (int32_t)(0x80000000u | ((uint32_t)(op & 7) << kCtrlOpShift) | ((uint32_t)payload & (uint32_t)kCtrlPayloadMask));
}

/* Traversal stack in shared memory. Entries beyond kSmemStackCap, which only scenes the size of a
 * tile reach, go to local memory. */
struct TraversalStack {
    static constexpr int kSpill = 80;
    int32_t* smem;
    int32_t* spill;
    uint32_t tid;
    int      sp;

    __device__ __forceinline__ void push(int32_t v) {
        if (sp < kSmemStackCap) smem[sp * kWfBlockThreads + tid] = v;
        else if (sp < kSmemStackCap + kSpill) spill[sp - kSmemStackCap] = v;
        ++sp;
    }
    __device__ __forceinline__ int32_t pop() {
        --sp;
        return sp < kSmemStackCap ? smem[sp * kWfBlockThreads + tid] : spill[sp - kSmemStackCap];
    }
};

/* 3-Level + Top-Level Subtree-Chunked BVH2 Traversal (single-pass structured CFG):
 * - NO outer pass loop and NO lp loop around AnyHit `return true` (preserves full Ampere warp reconvergence!)
 * - Templated <AnyHit, SkipGlass, HasRound>: HasRound=false -> 100% leaf kernel, 0 spills! */
template <bool AnyHit, bool SkipGlass>
__device__ inline bool traverse_unified_one(
    int32_t tlas_root, const GpuTlasLeaf* tlas_leaves,
    uint8_t is_bg, SVec3 w_o, SVec3 w_d, float tmin, float& tbest, RawHit& best,
    int32_t* smem_stack)
{
    if (tlas_root < 0) return false;
    int32_t spill[TraversalStack::kSpill];
    TraversalStack stack{smem_stack, spill, threadIdx.x, 0};
    const GpuBvhNode* nodes = c_sierra_scene.bvh_nodes;
    const uint2* leaves_u2 = reinterpret_cast<const uint2*>(tlas_leaves);

    const SVec3 w_inv = safe_inv_dir(w_d);
    SVec3 r_o = w_o, r_d = w_d, r_inv = w_inv;
    SVec3 cur_o = w_o, cur_d = w_d, cur_inv = w_inv;
    SVec3 cur_noi{-w_o.x * w_inv.x, -w_o.y * w_inv.y, -w_o.z * w_inv.z};
    float cur_inv_d2 = 1.0f;
    int32_t cur_ri = -1, cur_ci = -1;
    int32_t cur_mode = kModeRootTlas;
    int32_t cur = tlas_root;

    auto push_proto_roots = [&](const GpuProtoBvh& pb, int32_t pop_ctrl, bool allow_child) -> bool {
        int n = (pb.tri_root >= 0 ? 1 : 0) + (pb.flat_root >= 0 ? 1 : 0) +
                (pb.round_root >= 0 ? 1 : 0) + (allow_child && pb.child_root >= 0 ? 1 : 0);
        if (n == 0) return false;
        stack.push(pop_ctrl);
        if (pb.round_root >= 0) stack.push(make_ctrl(kOpEnterRound, pb.round_root));
        if constexpr (AnyHit) {
            if (pb.tri_root >= 0) stack.push(make_ctrl(kOpEnterTri, pb.tri_root));
            if (pb.flat_root >= 0) stack.push(make_ctrl(kOpEnterFlat, pb.flat_root));
            if (allow_child && pb.child_root >= 0) stack.push(make_ctrl(kOpEnterChildTlas, pb.child_root));
        } else {
            if (allow_child && pb.child_root >= 0) stack.push(make_ctrl(kOpEnterChildTlas, pb.child_root));
            if (pb.flat_root >= 0) stack.push(make_ctrl(kOpEnterFlat, pb.flat_root));
            if (pb.tri_root >= 0) stack.push(make_ctrl(kOpEnterTri, pb.tri_root));
        }
        return true;
    };

    auto enter_root_leaf = [&](uint32_t leaf_idx) {
        uint2 lf = __ldg(leaves_u2 + leaf_idx);
        uint32_t inst = lf.x;
        uint32_t packed = lf.y;
        uint32_t kind = packed >> 29;
        uint32_t rproto_idx;
        xform_ray_inv(c_sierra_scene.root_xforms, (int32_t)inst, w_o, w_d, r_o, r_d, rproto_idx);
        r_inv = safe_inv_dir(r_d);
        if (kind != 0u) {
            int32_t node = (int32_t)(packed & 0x1fffffffu);
            int32_t enter_op = (kind == 1u) ? kOpEnterTri
                             : (kind == 2u ? kOpEnterFlat
                             : (kind == 3u ? kOpEnterRound : kOpEnterChildTlas));
            stack.push(make_ctrl(kOpPopToRoot, 0));
            stack.push(make_ctrl(enter_op, node));
            cur_o = r_o; cur_d = r_d; cur_inv = r_inv;
            cur_noi = {-r_o.x * r_inv.x, -r_o.y * r_inv.y, -r_o.z * r_inv.z};
            cur_ri = (int32_t)inst; cur_ci = -1;
        } else {
            GpuProtoBvh pb = c_sierra_scene.protos[rproto_idx];
            if (push_proto_roots(pb, make_ctrl(kOpPopToRoot, 0), true)) {
                cur_o = r_o; cur_d = r_d; cur_inv = r_inv;
                cur_noi = {-r_o.x * r_inv.x, -r_o.y * r_inv.y, -r_o.z * r_inv.z};
                cur_ri = (int32_t)inst; cur_ci = -1;
            }
        }
    };

    auto enter_child_leaf = [&](int32_t cinst) {
        SVec3 c_o, c_d;
        uint32_t cproto_idx;
        xform_ray_inv(c_sierra_scene.child_xforms, cinst, r_o, r_d, c_o, c_d, cproto_idx);
        GpuProtoBvh pb = c_sierra_scene.protos[cproto_idx];
        if (push_proto_roots(pb, make_ctrl(kOpPopToChild, 0), false)) {
            cur_o = c_o; cur_d = c_d;
            cur_inv = safe_inv_dir(c_d);
            cur_noi = {-c_o.x * cur_inv.x, -c_o.y * cur_inv.y, -c_o.z * cur_inv.z};
            cur_ci = cinst;
        }
    };

    auto test_blas_leaf = [&](uint32_t start, uint32_t count) -> bool {
        if (cur_mode == kModeTriBlas) {
            const uint4* leaves = reinterpret_cast<const uint4*>(c_sierra_scene.tri_leaves);
            const float* pos = c_sierra_scene.positions;
            for (uint32_t k = 0; k < count; ++k) {
                uint32_t leaf_i = start + k;
                uint4 tri = __ldg(leaves + leaf_i);
                if constexpr (SkipGlass) {
                    if (tri.w & 0x80000000u) continue;
                }
                const float* p0 = pos + (uint64_t)tri.x * 3ULL;
                const float* p1 = pos + (uint64_t)tri.y * 3ULL;
                const float* p2 = pos + (uint64_t)tri.z * 3ULL;
                SVec3 v0{__ldg(p0 + 0), __ldg(p0 + 1), __ldg(p0 + 2)};
                SVec3 e1{__ldg(p1 + 0) - v0.x, __ldg(p1 + 1) - v0.y, __ldg(p1 + 2) - v0.z};
                SVec3 e2{__ldg(p2 + 0) - v0.x, __ldg(p2 + 1) - v0.y, __ldg(p2 + 2) - v0.z};
                SVec3 pvec = cross(cur_d, e2);
                float det = dot(e1, pvec);
                if (fabsf(det) < 1e-12f) continue;
                float inv_det = 1.0f / det;
                SVec3 tvec = cur_o - v0;
                float u = dot(tvec, pvec) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                SVec3 qvec = cross(tvec, e1);
                float v = dot(cur_d, qvec) * inv_det;
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = dot(e2, qvec) * inv_det;
                if (t > tmin && t < tbest) {
                    if constexpr (AnyHit) return true;
                    tbest = t;
                    best.t = t; best.u = u; best.v = v;
                    best.root_inst = cur_ri; best.child_inst = cur_ci;
                    best.geom_idx = leaf_i; best.prim_id = 0u;
                    best.hit_type = 1u; best.is_backdrop = is_bg;
                }
            }
        } else if (cur_mode == kModeFlatBlas) {
            const GpuFlatSeg* segs = c_sierra_scene.flat_accel;
            for (uint32_t k = 0; k < count; ++k) {
                float t, u, v;
                if (intersect_flat_seg(segs, start + k, cur_o, cur_d, cur_inv_d2, tmin, tbest, t, u, v)) {
                    if constexpr (AnyHit) return true;
                    tbest = t;
                    GpuCurveMeta meta = c_sierra_scene.flat_meta[start + k];
                    best.t = t; best.u = u; best.v = v;
                    best.root_inst = cur_ri; best.child_inst = cur_ci;
                    best.geom_idx = meta.curve_idx; best.prim_id = meta.seg_id;
                    best.hit_type = 2u; best.is_backdrop = is_bg;
                }
            }
        } else {
            for (uint32_t k = 0; k < count; ++k) {
                float t, u;
                SVec3 ng_l;
                if (intersect_round_seg(c_sierra_scene.round_accel[start + k], cur_o, cur_d, tmin, tbest, t, u, ng_l)) {
                    if constexpr (AnyHit) return true;
                    tbest = t;
                    GpuCurveMeta meta = c_sierra_scene.round_meta[start + k];
                    best.t = t; best.u = u; best.v = 0.0f;
                    best.ngx = ng_l.x; best.ngy = ng_l.y; best.ngz = ng_l.z;
                    best.root_inst = cur_ri; best.child_inst = cur_ci;
                    best.geom_idx = meta.curve_idx; best.prim_id = meta.seg_id;
                    best.hit_type = 3u; best.is_backdrop = is_bg;
                }
            }
        }
        return false;
    };

    for (;;) {
        float4 q0, q1, q2;
        int4 q3;
        load_bvh_node(nodes, cur, q0, q1, q2, q3);
        int32_t l_idx = q3.x, r_idx = q3.y;
        uint32_t l_cnt = (uint32_t)q3.z, r_cnt = (uint32_t)q3.w;

        bool has_l = (l_cnt > 0u || l_idx >= 0);
        bool has_r = (r_cnt > 0u || r_idx >= 0);
        float tl = has_l ? slab_hit_fma(q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, cur_inv, cur_noi, tmin, tbest) : 1e35f;
        float tr = has_r ? slab_hit_fma(q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, cur_inv, cur_noi, tmin, tbest) : 1e35f;
        bool hl = (tl < tbest);
        bool hr = (tr < tbest);

        if (cur_mode >= kModeTriBlas) {
            if (hl && hr && tr < tl) {
                if (r_cnt > 0u) {
                    if (test_blas_leaf((uint32_t)(~r_idx), r_cnt)) return true;
                    hr = false;
                    hl = (tl < tbest);
                }
                if (hl && l_cnt > 0u) {
                    if (test_blas_leaf((uint32_t)(~l_idx), l_cnt)) return true;
                    hl = false;
                }
            } else {
                if (hl && l_cnt > 0u) {
                    if (test_blas_leaf((uint32_t)(~l_idx), l_cnt)) return true;
                    hl = false;
                    hr = (tr < tbest);
                }
                if (hr && r_cnt > 0u) {
                    if (test_blas_leaf((uint32_t)(~r_idx), r_cnt)) return true;
                    hr = false;
                }
            }

            if (hl && hr) {
                if (tl < tr) {
                    stack.push(r_idx);
                    cur = l_idx;
                } else {
                    stack.push(l_idx);
                    cur = r_idx;
                }
                continue;
            } else if (hl) {
                cur = l_idx;
                continue;
            } else if (hr) {
                cur = r_idx;
                continue;
            }
        } else if (hl || hr) {
            int32_t near_idx, far_idx;
            uint32_t near_cnt, far_cnt;
            bool has_far = (hl && hr);
            if (hl && (!hr || tl <= tr)) {
                near_idx = l_idx; near_cnt = l_cnt;
                far_idx  = r_idx; far_cnt  = r_cnt;
            } else {
                near_idx = r_idx; near_cnt = r_cnt;
                far_idx  = l_idx; far_cnt  = l_cnt;
            }
            bool is_root = (cur_mode == kModeRootTlas);
            int32_t visit_op = is_root ? kOpVisitRootLeaf : kOpVisitChildLeaf;

            if (has_far) {
                if (far_cnt > 0u) {
                    uint32_t fstart = (uint32_t)(~far_idx);
                    for (uint32_t k = 0; k < far_cnt; ++k) {
                        int32_t fpay = is_root ? (int32_t)(fstart + k)
                                               : (int32_t)__ldg(c_sierra_scene.child_bvh_indices + fstart + k);
                        stack.push(make_ctrl(visit_op, fpay));
                    }
                } else {
                    stack.push(far_idx);
                }
            }

            if (near_cnt == 0u) {
                cur = near_idx;
                continue;
            } else {
                uint32_t nstart = (uint32_t)(~near_idx);
                for (uint32_t k = 1u; k < near_cnt; ++k) {
                    int32_t npay = is_root ? (int32_t)(nstart + k)
                                           : (int32_t)__ldg(c_sierra_scene.child_bvh_indices + nstart + k);
                    stack.push(make_ctrl(visit_op, npay));
                }
                if (is_root) {
                    enter_root_leaf(nstart);
                } else {
                    enter_child_leaf((int32_t)__ldg(c_sierra_scene.child_bvh_indices + nstart));
                }
            }
        }

        for (;;) {
            if (stack.sp == 0) return false;
            int32_t entry = stack.pop();
            if (entry >= 0) {
                cur = entry;
                break;
            }
            int32_t op = (entry >> kCtrlOpShift) & 7;
            int32_t payload = entry & kCtrlPayloadMask;
            if (op == kOpPopToRoot) {
                cur_o = w_o; cur_d = w_d; cur_inv = w_inv;
                cur_noi = {-w_o.x * w_inv.x, -w_o.y * w_inv.y, -w_o.z * w_inv.z};
                cur_ri = -1; cur_ci = -1;
                cur_mode = kModeRootTlas;
            } else if (op == kOpPopToChild) {
                cur_o = r_o; cur_d = r_d; cur_inv = r_inv;
                cur_noi = {-r_o.x * r_inv.x, -r_o.y * r_inv.y, -r_o.z * r_inv.z};
                cur_ci = -1;
                cur_mode = kModeChildTlas;
            } else if (op == kOpVisitRootLeaf) {
                enter_root_leaf((uint32_t)payload);
            } else if (op == kOpVisitChildLeaf) {
                enter_child_leaf(payload);
            } else if (op == kOpEnterTri) {
                cur_mode = kModeTriBlas;
                cur = payload;
                break;
            } else if (op == kOpEnterFlat) {
                float d2 = dot(cur_d, cur_d);
                if (d2 > 1e-24f) {
                    cur_inv_d2 = 1.0f / d2;
                    cur_mode = kModeFlatBlas;
                    cur = payload;
                    break;
                }
            } else if (op == kOpEnterChildTlas) {
                cur_mode = kModeChildTlas;
                cur = payload;
                break;
            } else {
                cur_mode = kModeRoundBlas;
                cur = payload;
                break;
            }
        }
    }
}

__device__ inline bool trace_closest(
    SVec3 orig, SVec3 dir, float tmin, float tmax, RawHit& out_hit, int32_t* smem_stack)
{
    out_hit.hit_type = 0u;
    float tbest = tmax;
    traverse_unified_one<false, false>(
        c_sierra_scene.root_tlas_root, c_sierra_scene.root_tlas_leaves, 0u, orig, dir, tmin, tbest, out_hit, smem_stack);
    if (c_sierra_scene.macro_tlas_root >= 0) {
        traverse_unified_one<false, false>(
            c_sierra_scene.macro_tlas_root, c_sierra_scene.macro_tlas_leaves, 0u, orig, dir, tmin, tbest, out_hit, smem_stack);
    }
    if (c_sierra_scene.backdrop_tlas_root >= 0) {
        traverse_unified_one<false, false>(
            c_sierra_scene.backdrop_tlas_root, c_sierra_scene.backdrop_tlas_leaves, 1u, orig, dir, tmin, tbest, out_hit, smem_stack);
    }
    return out_hit.hit_type != 0u;
}

template <bool SkipGlass>
__device__ inline bool trace_occluded(
    SVec3 orig, SVec3 dir, float tmin, float tmax, int32_t* smem_stack)
{
    RawHit dummy{};
    float tbest = tmax;
    if (traverse_unified_one<true, SkipGlass>(
            c_sierra_scene.root_tlas_root, c_sierra_scene.root_tlas_leaves, 0u, orig, dir, tmin, tbest, dummy, smem_stack))
        return true;
    if (c_sierra_scene.macro_tlas_root >= 0 &&
        traverse_unified_one<true, SkipGlass>(
            c_sierra_scene.macro_tlas_root, c_sierra_scene.macro_tlas_leaves, 0u, orig, dir, tmin, tbest, dummy, smem_stack))
        return true;
    if (c_sierra_scene.backdrop_tlas_root >= 0 &&
        traverse_unified_one<true, SkipGlass>(
            c_sierra_scene.backdrop_tlas_root, c_sierra_scene.backdrop_tlas_leaves, 1u, orig, dir, tmin, tbest, dummy, smem_stack))
        return true;
    return false;
}

/* ============================================================================
 * 4. Hit Resolution & Surface Evaluation (Shading Kernel Only!)
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * Tile Surfaces: Terrain Rasters, Event Fields & Baked Textures
 * (Exact ports of sample_terrain, deposits and World::intersect in
 * src/render/scene.hpp, and of the texture paths in src/core/material.cpp)
 * ------------------------------------------------------------------------- */

struct SurfacePoint {
    SVec3         local{};
    SVec3         normal{};
    SVec3         tangent{};
    SVec2         uv{};
    SSurfaceAttrs attrs = SSurfaceAttrs::defaults();
    uint32_t      material = 0u; /* local to the instance's library */
    uint32_t      part = 0u;
};

struct SGroundEdge {
    uint32_t material = 0u;
    float    weight = 0.0f;
};

__device__ __forceinline__ float bilinear_grid(const float* grid, int rows, int cols, float x, float y) {
    int x0 = (int)x, y0 = (int)y;
    int x1 = min(x0 + 1, cols - 1), y1 = min(y0 + 1, rows - 1);
    const float* a = grid + (size_t)y0 * cols;
    const float* b = grid + (size_t)y1 * cols;
    return lerpf(lerpf(a[x0], a[x1], x - x0), lerpf(b[x0], b[x1], x - x0), y - y0);
}

/* Blended coverage of the 15 land cover classes around (x, y) */
__device__ inline void landcover_weights(const BigskyGpuTerrainRaster& r, float x, float y, float w[15]) {
    x = clampf(x, 0.0f, (float)(r.landcover_cols - 1));
    y = clampf(y, 0.0f, (float)(r.landcover_rows - 1));
    int i = (int)x, j = (int)y;
    int k = min(i + 1, r.landcover_cols - 1), l = min(j + 1, r.landcover_rows - 1);
    x -= i;
    y -= j;
    for (int c = 0; c < 15; ++c) w[c] = 0.0f;
    const uint8_t* a = r.landcover + (size_t)j * r.landcover_cols;
    const uint8_t* b = r.landcover + (size_t)l * r.landcover_cols;
    w[a[i]] += (1.0f - x) * (1.0f - y);
    w[a[k]] += x * (1.0f - y);
    w[b[i]] += (1.0f - x) * y;
    w[b[k]] += x * y;
}

__device__ __noinline__ SVec4 sample_terrain(
    const BigskyGpuTerrainRaster& r, SVec3 world, SurfacePoint& s, float blend, SGroundEdge& edge, bool relief)
{
    float spanx = r.max_xy[0] - r.min_xy[0], spany = r.max_xy[1] - r.min_xy[1];
    float u = saturate((world.x - r.min_xy[0]) / spanx);
    float v = saturate((r.max_xy[1] - world.y) / spany);
    SVec3 q{world.x, world.y, 0.0f};
    uint32_t part = 0u;
    float free = 1.0f;
    if (r.landcover) {
        float w[15];
        float x = u * (r.landcover_cols - 1), y = v * (r.landcover_rows - 1);
        landcover_weights(r, x, y, w);
        float fixed_cover = w[4] + w[5] + w[14];
        if (fixed_cover >= 0.5f) {
            part = w[4] > w[5] ? 4u : 5u;
            if (w[14] > w[part]) part = 14u;
        }
        free = 1.0f - smoothstep(0.08f, 0.5f, fixed_cover);
        if (!part) {
            if (fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3])) < 1.0f) {
                auto warp = [&](float z) {
                    return 0.53f * fbm(q * 2.1f + SVec3(z), 3) + 0.15f * gradient_noise(q * 37.0f + SVec3(z));
                };
                SVec2 offset{warp(7.0f), warp(23.0f)};
                if (relief) {
                    auto ragged = [&](float z, float size) {
                        float d = 0.15f * gradient_noise(q * 2.5f + SVec3(z)) + 0.06f * gradient_noise(q * 8.3f + SVec3(z))
                                + 0.02f * gradient_noise(q * 33.0f + SVec3(z));
                        return clampf(d / size, -0.2f, 0.2f);
                    };
                    offset += SVec2{ragged(41.0f, spanx / (r.landcover_cols - 1)),
                                    ragged(59.0f, spany / (r.landcover_rows - 1))};
                }
                landcover_weights(r, x + free * offset.x, y + free * offset.y, w);
            }
            uint32_t next = 0u;
            for (uint32_t id = 1u; id <= 3u; ++id) {
                if (w[id] > w[part]) {
                    next = part;
                    part = id;
                } else if (next == part || w[id] > w[next]) {
                    next = id;
                }
            }
            if (part && next && w[next] > 0.0f) {
                float lead = w[part] - w[next], width = 0.48f;
                if (relief) {
                    float relative = 0.42f * gradient_noise(q * 6.7f + SVec3(5.0f))
                                   + 0.34f * gradient_noise(q * 19.0f + SVec3(9.0f))
                                   + 0.24f * gradient_noise(q * 57.0f);
                    lead += free * (part < next ? relative : -relative);
                    width = 0.11f;
                    if (lead < 0.0f) {
                        uint32_t t = part;
                        part = next;
                        next = t;
                        lead = -lead;
                    }
                }
                edge.material = r.materials[next];
                edge.weight = 0.5f * (1.0f - smoothstep(0.0f, width, lead));
            }
        }
    }
    SVec4 albedo{};
    if (r.albedo_rgbnir && blend > 0.0f) {
        float x = u * (r.albedo_cols - 1), y = v * (r.albedo_rows - 1);
        if (relief && part <= 3u && s.part <= 3u && free > 0.0f) {
            auto jitter = [&](float z) {
                return free * (0.42f * gradient_noise(q * 2.3f + SVec3(z)) + 0.34f * gradient_noise(q * 7.9f + SVec3(z))
                               + 0.26f * gradient_noise(q * 29.0f + SVec3(z)));
            };
            x = clampf(x + jitter(71.0f), 0.0f, (float)(r.albedo_cols - 1));
            y = clampf(y + jitter(83.0f), 0.0f, (float)(r.albedo_rows - 1));
        }
        int x0 = (int)x, y0 = (int)y;
        int x1 = min(x0 + 1, r.albedo_cols - 1), y1 = min(y0 + 1, r.albedo_rows - 1);
        float fx = x - x0, fy = y - y0;
        const float4* grid = reinterpret_cast<const float4*>(r.albedo_rgbnir);
        const float4* a = grid + (size_t)y0 * r.albedo_cols;
        const float4* b = grid + (size_t)y1 * r.albedo_cols;
        float4 p00 = a[x0], p10 = a[x1], p01 = b[x0], p11 = b[x1];
        auto mix = [&](float c00, float c10, float c01, float c11) {
            return lerpf(lerpf(c00, c10, fx), lerpf(c01, c11, fx), fy);
        };
        albedo = {mix(p00.x, p10.x, p01.x, p11.x), mix(p00.y, p10.y, p01.y, p11.y),
                  mix(p00.z, p10.z, p01.z, p11.z), mix(p00.w, p10.w, p01.w, p11.w)};
        if (!part && s.part == 1u && albedo.w - albedo.x > 0.36f * (albedo.w + albedo.x)) part = 3u;
    }
    if (part && part < 15u) {
        s.part = part;
        s.material = r.materials[part];
    }
    if (r.moisture)
        s.attrs.moisture = fmaxf(s.attrs.moisture, bilinear_grid(r.moisture, r.moisture_rows, r.moisture_cols,
                                                                 u * (r.moisture_cols - 1), v * (r.moisture_rows - 1)));
    return albedo;
}

__device__ __forceinline__ float sample_event(const BigskyGpuEventField& f, const float* grid, SVec2 xy) {
    if (!grid) return 0.0f;
    float u = (xy.x - f.min_xy[0]) / (f.max_xy[0] - f.min_xy[0]) * (f.cols - 1);
    float v = (f.max_xy[1] - xy.y) / (f.max_xy[1] - f.min_xy[1]) * (f.rows - 1);
    return bilinear_grid(grid, f.rows, f.cols, clampf(u, 0.0f, (float)(f.cols - 1)), clampf(v, 0.0f, (float)(f.rows - 1)));
}

__device__ __noinline__ float wheel_tracks(SVec2 uv, SVec3 world, float depth) {
    if (uv.y < 0.5f || depth <= 0.0f || depth >= 0.14f) return 0.0f;
    float u = uv.x + 0.027f * gradient_noise(world * 0.37f);
    float distance = fminf(fabsf(u - 0.46f), fabsf(u - 0.74f));
    float grit = gradient_noise(world * 27.0f);
    return (1.0f - smoothstep(0.034f, 0.086f, distance + 0.033f * grit))
         * smoothstep(0.0f, 0.01f, depth) * (1.0f - smoothstep(0.085f, 0.14f, depth));
}

/* Applies the event field to the instance state. Returns the wheel track cover of snowy pavement. */
__device__ __noinline__ float apply_event_state(
    const BigskyGpuEventField& f, SVec3 world, SVec2 uv, bool paving, BigskySierraInstanceState& state)
{
    SVec2 xy{world.x, world.y}, front = xy;
    if (f.fireline_intensity_kw_m && sample_event(f, f.char_temp_k, xy) > 350.0f) {
        float dx = (f.max_xy[0] - f.min_xy[0]) / (f.cols - 1), dy = (f.max_xy[1] - f.min_xy[1]) / (f.rows - 1);
        SVec3 q{xy.x * 2.0f, xy.y * 2.0f, 0.0f};
        front += SVec2{fbm(q, 4), fbm(q + SVec3(19.0f), 4)} * fminf(0.85f, 0.62f * fminf(dx, dy));
    }
    state.scorch = fmaxf(state.scorch, sample_event(f, f.burn_severity, front));
    state.char_temp_k = fmaxf(state.char_temp_k, sample_event(f, f.char_temp_k, front));
    state.moisture = fmaxf(state.moisture, sample_event(f, f.wetness, xy));
    float depth = sample_event(f, f.snow_depth_m, xy);
    state.snow = fmaxf(state.snow, saturate(depth / 0.035f));
    float track = 0.0f;
    if (paving) {
        state.char_temp_k = 0.0f;
        if (depth > 0.0f) {
            track = wheel_tracks(uv, world, depth);
            state.snow *= 1.0f - 0.975f * track;
            state.moisture = fmaxf(state.moisture, 0.8f * track);
        }
    }
    return track;
}

__device__ __noinline__ void event_deposits(
    SEvaluatedSurface& s, const BigskyGpuEventField& f, SVec3 world, SVec2 uv, bool paving, float track, float burn, float snow)
{
    if (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER || s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) return;
    SVec2 xy{world.x, world.y};
    auto cover = [&](float amount, SVec3 rgb, float nir, float roughness, float temperature) {
        float c = saturate(amount), keep = 1.0f - c;
        s.albedo = lerp(s.albedo, rgb, c);
        s.nir_reflectance = lerpf(s.nir_reflectance, nir, c);
        s.roughness = lerpf(s.roughness, roughness, c);
        s.coat_weight *= keep;
        s.metallic *= keep;
        s.transmittance *= keep;
        s.nir_transmittance *= keep;
        s.emission *= keep;
        s.nir_emission *= keep;
        s.thermal_k = lerpf(s.thermal_k, temperature, c);
    };
    float ash = sample_event(f, f.ash_cover, xy);
    float debris = sample_event(f, f.debris_cover, xy);
    float hail = sample_event(f, f.hail_cover, xy);
    if (track > 0.0f) {
        float salt = smoothstep(0.32f, 0.56f, gradient_noise(world * 55.0f));
        cover(track * salt, {0.36f, 0.33f, 0.28f}, 0.32f, 0.72f, 273.0f);
    }
    if (paving && f.burn_severity) {
        float edge = uv.y > 0.5f ? smoothstep(0.68f, 0.99f, uv.x) : 0.5f;
        const SVec2 around[4] = {{4.0f, 0.0f}, {-4.0f, 0.0f}, {0.0f, 4.0f}, {0.0f, -4.0f}};
        for (SVec2 o : around) burn = fmaxf(burn, sample_event(f, f.burn_severity, xy + o));
        float soot = smoothstep(0.08f, 0.65f, burn) * (1.0f - snow);
        cover(soot * (0.48f + 0.46f * edge), {0.023f, 0.021f, 0.019f}, 0.026f, 0.94f, 295.0f);
        ash = fmaxf(ash, soot * (0.05f + 0.34f * edge));
    } else if (burn > 0.04f) {
        float carbon = clampf(0.024f + 0.024f * fbm(world * 1.7f, 3), 0.018f, 0.032f);
        float c = smoothstep(0.04f, 0.42f, burn) * (1.0f - snow);
        s.albedo = lerp(s.albedo, SVec3{1.0f, 0.94f, 0.89f} * carbon, c);
        s.nir_reflectance = lerpf(s.nir_reflectance, carbon, c);
        s.roughness = lerpf(s.roughness, 0.95f, c);
        s.coat_weight *= 1.0f - c;
        s.transmittance *= 1.0f - c;
        s.nir_transmittance *= 1.0f - c;
    }
    if (ash > 0.0f && snow < 1.0f) {
        SVec3 wind{0.8f * world.x + 0.6f * world.y, 0.8f * world.y - 0.6f * world.x, world.z};
        float eddy = fbm(world * 0.92f, 3);
        float drift = fbm(wind * SVec3{0.48f, 2.3f, 1.0f} + SVec3(eddy), 4) + 0.52f * eddy
                    + 0.21f * gradient_noise(world * 16.0f);
        float powder = smoothstep(0.3f, 0.73f, ash + drift) * saturate(ash * 6.0f);
        cover(powder * (1.0f - snow), {0.46f, 0.44f, 0.41f}, 0.43f, 0.95f, 295.0f);
    }
    if (debris > 0.0f)
        cover(debris * (1.0f + 2.0f * fbm(world * SVec3{8.0f, 25.0f, 9.0f}, 3)), {0.088f, 0.052f, 0.026f}, 0.12f, 0.88f, 291.0f);
    if (hail > 0.0f) {
        float radius = 0.6f * sqrtf(saturate(hail));
        float d = worley_noise(world * 46.0f).x;
        cover(1.0f - smoothstep(radius, radius + 0.06f, d), {0.77f, 0.82f, 0.87f}, 0.65f, 0.28f, 273.0f);
    }
}

__device__ __forceinline__ float load_half(const uint16_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

/* Evaluates a material whose MaterialTextures were baked. The evaluator takes the
 * texture through the constants it replaces, so the texel is written into a copy of the
 * material: its colour as a spectrum with the same linear sRGB and 850 nm values. */
__device__ __noinline__ SEvaluatedSurface evaluate_textured_material(
    const GpuPackedView& tile, const BigskyGpuBakedTexture& tex, BigskySierraMaterial mat, SVec3 world, SVec3 geom,
    SurfacePoint s, const BigskySierraInstanceState& state, SVec4 measured, float blend)
{
    float px = (s.uv.x - tex.uv_min[0]) / tex.page_uv, py = (s.uv.y - tex.uv_min[1]) / tex.page_uv;
    int gx = min(max((int)floorf(px), 0), (int)tex.grid_w - 1), gy = min(max((int)floorf(py), 0), (int)tex.grid_h - 1);
    uint32_t page = tile.page_table[tex.page_table_start + (uint32_t)gy * tex.grid_w + (uint32_t)gx];
    SVec3 emission{};
    if (page != BIGSKY_GPU_NO_INDEX) {
        constexpr int kTexels = (int)BIGSKY_GPU_TEXTURE_PAGE_TEXELS;
        float tx = saturate(px - gx) * (kTexels - 2) + 0.5f, ty = saturate(py - gy) * (kTexels - 2) + 0.5f;
        int x0 = (int)tx, y0 = (int)ty;
        float fx = tx - x0, fy = ty - y0;
        const float w[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
        SVec3 albedo{};
        float nir = 0.0f, nx = 0.0f, ny = 0.0f, roughness = 0.0f, metallic = 0.0f, ao = 0.0f;
        for (int k = 0; k < 4; ++k) {
            size_t at = (size_t)(y0 + (k >> 1)) * kTexels + (size_t)(x0 + (k & 1));
            const BigskyGpuTexel& t = tile.texels[(size_t)page * kTexels * kTexels + at];
            albedo += SVec3{load_half(t.albedo_nir), load_half(t.albedo_nir + 1), load_half(t.albedo_nir + 2)} * w[k];
            nir += load_half(t.albedo_nir + 3) * w[k];
            nx += t.normal_xy[0] * (w[k] / 32767.0f);
            ny += t.normal_xy[1] * (w[k] / 32767.0f);
            roughness += t.roughness * (w[k] / 65535.0f);
            metallic += t.metallic * (w[k] / 65535.0f);
            if (tex.extra_offset != BIGSKY_GPU_NO_INDEX) {
                const BigskyGpuTexelExtra& e = tile.extra_texels[(size_t)(page - tex.extra_offset) * kTexels * kTexels + at];
                emission += SVec3{load_half(e.emission_ao), load_half(e.emission_ao + 1), load_half(e.emission_ao + 2)} * w[k];
                ao += load_half(e.emission_ao + 3) * w[k];
            }
        }
        if (tex.flags & BIGSKY_GPU_TEX_FLAG_ALBEDO) {
            if (!(tex.flags & BIGSKY_GPU_TEX_FLAG_NIR))
                nir = mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE
                    ? clampf(0.35f + 0.35f * albedo.y, 0.20f, 0.65f)
                    : clampf(luminance(albedo) * 1.08f, 0.02f, 0.92f);
            for (float& r : mat.reflectance) r = 0.0f;
            mat.reflectance[1] = dot(albedo, SVec3{0.0564234f, 0.0246330f, 1.6654647f});
            mat.reflectance[3] = dot(albedo, SVec3{-0.2465917f, 2.0242281f, 0.2134380f});
            mat.reflectance[5] = dot(albedo, SVec3{1.2876237f, 0.8035560f, -0.0270355f});
            mat.reflectance[10] = nir;
        }
        if (tex.flags & BIGSKY_GPU_TEX_FLAG_NORMAL) {
            SVec3 t = s.tangent - s.normal * dot(s.normal, s.tangent);
            t = length_sq(t) > 1e-8f ? normalize(t) : SBasis::from_normal(s.normal).tangent;
            SVec3 tn = normalize(t * nx + cross(s.normal, t) * ny + s.normal * sqrtf(fmaxf(0.0f, 1.0f - nx * nx - ny * ny)));
            if (dot(tn, geom) * dot(s.normal, geom) > 0.0f) s.normal = tn;
        }
        if (tex.flags & BIGSKY_GPU_TEX_FLAG_ROUGHNESS) mat.roughness = roughness;
        if (tex.flags & BIGSKY_GPU_TEX_FLAG_METALLIC) mat.metallic = metallic;
        if (tex.flags & BIGSKY_GPU_TEX_FLAG_AO) s.attrs.ao *= saturate(ao);
        if (!(tex.flags & BIGSKY_GPU_TEX_FLAG_EMISSION)) emission = SVec3{};
    }
    SEvaluatedSurface out = evaluate_surface_material(mat, world, s.local, geom, s.normal, s.tangent, s.uv, s.attrs,
                                                      state, measured, blend);
    float exposed = 1.0f - saturate(state.snow * saturate(s.attrs.sky_exposure) * smoothstep(0.08f, 0.75f, geom.z));
    out.emission += vmax(emission, SVec3(0.0f)) * exposed;
    out.nir_emission += luminance(vmax(emission, SVec3(0.0f))) * 0.5f * exposed;
    return out;
}

constexpr uint32_t kZeroDirection = 0x80008000u; /* outside the snorm16 range of directions */

__device__ __forceinline__ SVec3 load_oct32(const uint32_t* arr, uint32_t i) {
    uint32_t p = arr[i];
    if (p == kZeroDirection) return {};
    float x = (float)(int16_t)(p & 0xffffu) / 32767.0f, y = (float)(int16_t)(p >> 16) / 32767.0f;
    SVec3 n{x, y, 1.0f - fabsf(x) - fabsf(y)};
    float t = fmaxf(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return normalize(n);
}

/* The mesh of prototype `proto` that owns vertex `vertex` */
__device__ __forceinline__ const GpuPackedMesh& packed_mesh(const GpuPackedView& tile, uint32_t proto, uint32_t vertex) {
    uint2 range = tile.proto_meshes[proto];
    uint32_t lo = range.x, hi = range.x + range.y;
    while (hi - lo > 1u) {
        uint32_t mid = (lo + hi) >> 1;
        if (tile.meshes[mid].vert_start <= vertex) lo = mid;
        else hi = mid;
    }
    return tile.meshes[lo];
}

struct SierraHit {
    SVec3             position;
    SVec3             normal;
    SEvaluatedSurface surface;
    float             distance;
    float             offset;
    uint32_t          part;
    uint32_t          instance_id;
    uint32_t          material; /* index into the scene's materials */
    bool              inside;
};

/* Packed selects the tile layout, with terrain rasters, event fields and textures. */
template <bool Packed>
__device__ __noinline__ void resolve_sierra_hit(
    SVec3d scene_anchor,
    SVec3 ray_orig,
    SVec3 ray_dir,
    const RawHit& rh,
    SierraHit& hit)
{
    const SierraSceneGpuView& sc = c_sierra_scene;
    const GpuInstanceShade& rinst = sc.root_shades[rh.root_inst];
    float xf_buf[12];
    const float* xf = rinst.xf;
    BigskySierraInstanceState state = rinst.state;
    uint32_t proto = rinst.proto_idx;
    if (rh.child_inst >= 0) {
        const GpuInstanceShade& cinst = sc.child_shades[rh.child_inst];
        mat34_mul(rinst.xf, cinst.xf, xf_buf);
        xf = xf_buf;
        state = combine_inst_state(state, cinst.state);
        proto = cinst.proto_idx;
    }

    hit.distance = rh.t;
    hit.position = ray_orig + ray_dir * rh.t;

    SVec3 ng{};
    SurfacePoint s;
    SVec4 measured{};
    float blend = 0.0f;
    uint32_t raster_idx = BIGSKY_GPU_NO_INDEX, field_idx = BIGSKY_GPU_NO_INDEX;
    float swell = 0.0f; /* how far a smooth backdrop bulges above its facets */

    if (rh.hit_type == 1u) {
        GpuTriLeaf tl = sc.tri_leaves[rh.geom_idx];
        ng = transform_normal(xf, triangle_normal(sc, tl));
        const uint32_t vi[3] = {tl.i0, tl.i1, tl.i2};
        const float w[3] = {1.0f - rh.u - rh.v, rh.u, rh.v};
        for (int k = 0; k < 3; ++k) s.local += load_position(sc, vi[k]) * w[k];
        hit.position = mat4_point(xf, s.local);
        s.normal = ng;

        if constexpr (Packed) {
            const GpuPackedView& tile = sc.tile;
            const GpuPackedMesh& m = packed_mesh(tile, proto, tl.i0);
            s.material = tl.flags & 0xfffffu;
            s.part = (tl.flags >> 20) & 0x7ffu;
            raster_idx = m.raster_idx;
            field_idx = m.event_field_idx;
            blend = saturate(m.albedo_blend);
            if (m.normal_base != BIGSKY_GPU_NO_INDEX) {
                SVec3 n_in{};
                for (int k = 0; k < 3; ++k) {
                    SVec3 n = load_oct32(tile.normals, m.normal_base + vi[k]);
                    n_in += n * w[k];
                    if (rh.is_backdrop && raster_idx != BIGSKY_GPU_NO_INDEX)
                        swell += w[k] * fmaxf(0.0f, dot(load_position(sc, vi[k]) - s.local, n));
                }
                if (length_sq(n_in) > 1e-12f) s.normal = transform_normal(xf, n_in);
            }
            if (m.tangent_base != BIGSKY_GPU_NO_INDEX) {
                SVec3 t_in{};
                for (int k = 0; k < 3; ++k) t_in += load_oct32(tile.tangents, m.tangent_base + vi[k]) * w[k];
                s.tangent = mat4_vec(xf, t_in);
            }
            if (m.uv_base != BIGSKY_GPU_NO_INDEX) {
                for (int k = 0; k < 3; ++k) {
                    float2 uv = tile.uvs[m.uv_base + vi[k]];
                    s.uv += SVec2{uv.x, uv.y} * w[k];
                }
            }
            if (m.attr_base != BIGSKY_GPU_NO_INDEX) {
                float a[8] = {};
                for (int k = 0; k < 3; ++k) {
                    uint4 packed = tile.attrs[m.attr_base + vi[k]];
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&packed);
                    for (int c = 0; c < 8; ++c) a[c] += load_half(h + c) * w[k];
                }
                s.attrs = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
            }
            if (m.albedo_base != BIGSKY_GPU_NO_INDEX) {
                float c[4] = {};
                for (int k = 0; k < 3; ++k) {
                    uint2 packed = tile.vertex_albedo[m.albedo_base + vi[k]];
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&packed);
                    for (int j = 0; j < 4; ++j) c[j] += load_half(h + j) * w[k];
                }
                measured = {c[0], c[1], c[2], c[3]};
            } else if (raster_idx == BIGSKY_GPU_NO_INDEX || !tile.rasters[raster_idx].albedo_rgbnir) {
                blend = 0.0f;
            }
        } else {
            GpuTriMeta tm = sc.tri_meta[rh.geom_idx];
            const GpuMeshDescDev& m = sc.meshes[tm.mesh_idx];
            uint64_t gtri = m.tri_start + (uint64_t)tm.prim_id;
            uint64_t i0 = tl.i0, i1 = tl.i1, i2 = tl.i2;
            float a = w[0], b = w[1], c = w[2];
            s.material = sc.tri_face_materials[gtri];
            s.part = (uint32_t)sc.tri_face_parts[gtri];
            auto load3 = [](const float* arr, uint64_t i) -> SVec3 {
                return {arr[i * 3ULL + 0ULL], arr[i * 3ULL + 1ULL], arr[i * 3ULL + 2ULL]};
            };
            if ((m.flags & 1u) && sc.normals) {
                SVec3 n_in = load3(sc.normals, i0) * a + load3(sc.normals, i1) * b + load3(sc.normals, i2) * c;
                if (length_sq(n_in) > 1e-12f) s.normal = transform_normal(xf, n_in);
            }
            if ((m.flags & 2u) && sc.tangents) {
                SVec3 t_in = load3(sc.tangents, i0) * a + load3(sc.tangents, i1) * b + load3(sc.tangents, i2) * c;
                s.tangent = mat4_vec(xf, t_in);
            }
            if ((m.flags & 4u) && sc.uvs) {
                s.uv = {
                    sc.uvs[i0 * 2ULL] * a + sc.uvs[i1 * 2ULL] * b + sc.uvs[i2 * 2ULL] * c,
                    sc.uvs[i0 * 2ULL + 1ULL] * a + sc.uvs[i1 * 2ULL + 1ULL] * b + sc.uvs[i2 * 2ULL + 1ULL] * c
                };
            }
            if ((m.flags & 8u) && sc.attrs) {
                const float* a0 = sc.attrs + i0 * 8ULL;
                const float* a1 = sc.attrs + i1 * 8ULL;
                const float* a2 = sc.attrs + i2 * 8ULL;
                auto attr = [&](int k) { return a0[k] * a + a1[k] * b + a2[k] * c; };
                s.attrs = {attr(0), attr(1), attr(2), attr(3), attr(4), attr(5), attr(6), attr(7)};
            }
            if ((m.flags & 16u) && sc.vertex_albedo) {
                const float* v0 = sc.vertex_albedo + i0 * 4ULL;
                const float* v1 = sc.vertex_albedo + i1 * 4ULL;
                const float* v2 = sc.vertex_albedo + i2 * 4ULL;
                measured = {
                    v0[0] * a + v1[0] * b + v2[0] * c,
                    v0[1] * a + v1[1] * b + v2[1] * c,
                    v0[2] * a + v1[2] * b + v2[2] * c,
                    v0[3] * a + v1[3] * b + v2[3] * c
                };
                blend = saturate(m.albedo_blend);
            }
        }
    } else {
        const GpuCurveSetDescDev& cset = sc.curve_sets[rh.geom_idx];
        bool ribbon = (rh.hit_type == 2u);
        float u = saturate(rh.u);
        float v = 1.0f - u;
        float w[4], dw[4];
        if (ribbon) {
            w[0] = v; w[1] = u; w[2] = 0.0f; w[3] = 0.0f;
            dw[0] = -1.0f; dw[1] = 1.0f; dw[2] = 0.0f; dw[3] = 0.0f;
        } else {
            w[0] = v * v * v / 6.0f;
            w[1] = (4.0f - 6.0f * u * u + 3.0f * u * u * u) / 6.0f;
            w[2] = (4.0f - 6.0f * v * v + 3.0f * v * v * v) / 6.0f;
            w[3] = u * u * u / 6.0f;
            dw[0] = -0.5f * v * v;
            dw[1] = 1.5f * u * u - 2.0f * u;
            dw[2] = 2.0f * v - 1.5f * v * v;
            dw[3] = 0.5f * u * u;
        }
        s.material = cset.material;
        s.part = cset.part;
        field_idx = cset.event_field_idx;
        uint64_t base_v = cset.vert_start + (uint64_t)sc.curve_indices[cset.seg_start + (uint64_t)rh.prim_id];
        float radius = 0.0f;
        float tint_acc = 0.0f;
        float v_acc = 0.0f;
        uint32_t n_cp = ribbon ? 2u : 4u;
        for (uint32_t j = 0; j < n_cp; ++j) {
            uint64_t idx = base_v + (uint64_t)j;
            float4 p = sc.curve_vertices[idx];
            s.local += SVec3{p.x, p.y, p.z} * w[j];
            s.tangent += SVec3{p.x, p.y, p.z} * dw[j];
            radius += p.w * w[j];
            if ((cset.flags & 1u) && sc.curve_tints) tint_acc += sc.curve_tints[idx] * w[j];
            if ((cset.flags & 2u) && sc.curve_v)     v_acc += sc.curve_v[idx] * w[j];
        }
        s.attrs.color_jitter = tint_acc;
        s.uv.y = ((cset.flags & 2u) && sc.curve_v) ? v_acc : u;

        if (ribbon) {
            SVec3 view = -ray_dir;
            SVec3 x{xf[0], xf[4], xf[8]};
            SVec3 y{xf[1], xf[5], xf[9]};
            SVec3 z{xf[2], xf[6], xf[10]};
            SVec3 local_view{dot(cross(y, z), view), dot(cross(z, x), view), dot(cross(x, y), view)};
            if (dot(cross(x, y), z) < 0.0f) local_view = -local_view;
            SVec3 side = normalize(cross(s.tangent, local_view));
            ng = transform_normal(xf, cross(side, s.tangent));
            s.local += side * (rh.v * radius);
            s.uv.x = 0.5f * (rh.v + 1.0f);
        } else {
            SVec3 radial = normalize(SVec3{rh.ngx, rh.ngy, rh.ngz});
            ng = transform_normal(xf, radial);
            SBasis frame = SBasis::from_normal(s.tangent);
            s.uv.x = atan2f(dot(radial, frame.bitangent), dot(radial, frame.tangent)) / kTwoPi + 0.5f;
            s.local += radial * radius;
        }
        s.tangent = mat4_vec(xf, s.tangent);
        s.normal = ng;
        if (ribbon && length_sq(s.local) > 1e-8f) {
            SVec3 dome = normalize(mat4_vec(xf, s.local) + SVec3{0.0f, 0.0f, 0.35f});
            if (dot(dome, ng) > -0.3f) s.normal = normalize(ng + dome * 0.42f);
        }
        s.attrs.height_above_ground = s.local.z;
    }

    hit.inside = dot(ng, ray_dir) > 0.0f;
    hit.normal = hit.inside ? -ng : ng;

    SVec3 translation{xf[3], xf[7], xf[11]};
    SVec3 magnitude = abs_v(hit.position) + abs_v(translation);
    hit.offset = fmaxf(2e-6f, 1.1920929e-7f * (3.0f * dot(abs_v(ng), magnitude) + hit.distance));

    if (dot(s.normal, hit.normal) < 0.0f) s.normal = -s.normal;
    if constexpr (Packed) {
        /* The facets of the backdrop are metres wide: light it as the curved surface they stand for. */
        if (rh.is_backdrop && raster_idx != BIGSKY_GPU_NO_INDEX && dot(s.normal, ray_dir) < 0.0f) {
            hit.offset += swell;
            hit.normal = normalize(s.normal);
        }
    }
    s.tangent -= s.normal * dot(s.normal, s.tangent);
    s.tangent = length_sq(s.tangent) < 1e-12f ? SBasis::from_normal(s.normal).tangent : normalize(s.tangent);

    SVec3 world = (scene_anchor + SVec3d(hit.position)).to_float();
    SGroundEdge edge;
    if constexpr (Packed) {
        if (raster_idx != BIGSKY_GPU_NO_INDEX) {
            const BigskyGpuTerrainRaster& r = sc.tile.rasters[raster_idx];
            bool relief = false;
            for (int i = 1; i <= 3; ++i)
                relief |= sc.materials[r.materials[i] < sc.scene_mat_count ? r.materials[i] : 0u].micro_detail != BIGSKY_SIERRA_MICRO_NONE;
            measured = sample_terrain(r, world, s, blend, edge, relief);
        }
    }

    hit.instance_id = rh.is_backdrop ? 0u : state.instance_id;
    hit.part = state.part_override ? state.part_override : s.part;

    uint32_t local_id = state.material_override ? state.material_override : s.material;
    uint32_t global_mat = resolve_global_mat(local_id, rinst.custom_mat_offset, rinst.custom_mat_count,
                                             sc.scene_mat_count, sc.material_count);
    const BigskySierraMaterial& mat = sc.materials[global_mat];
    hit.material = global_mat;

    if (s.part == 5u && mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING && s.uv.y > 0.5f) {
        float top_w = smoothstep(0.64f, 0.98f, fabsf(dot(s.normal, ray_dir)));
        SVec3 rgb = lerp(spectrum12_to_linear_srgb(mat.reflectance), measured.xyz(), blend);
        float nir = lerpf(mat.reflectance[10], measured.w, blend);
        float grey = clampf(0.047f + 0.052f * luminance(rgb), 0.048f, 0.072f);
        SVec3 binder = lerp(SVec3(grey), clamp(rgb, 0.048f, 0.072f), 0.16f);
        measured = SVec4(lerp(binder, rgb, top_w), lerpf(1.04f * grey, nir, top_w));
        blend = 1.0f;
    }

    if constexpr (Packed) {
        const BigskyGpuEventField* field = nullptr;
        bool paving = mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING ||
                      mat.micro_detail == BIGSKY_SIERRA_MICRO_CONCRETE_CAST;
        float track = 0.0f;
        if (field_idx != BIGSKY_GPU_NO_INDEX) {
            field = sc.tile.event_fields + field_idx;
            if (world.x < field->min_xy[0] || world.x > field->max_xy[0] ||
                world.y < field->min_xy[1] || world.y > field->max_xy[1]) field = nullptr;
            else track = apply_event_state(*field, world, s.uv, paving, state);
        }
        auto evaluate = [&](const BigskySierraMaterial& m) -> SEvaluatedSurface {
            if (m.tex_idx >= 0)
                return evaluate_textured_material(sc.tile, sc.tile.textures[m.tex_idx], m, world, hit.normal, s,
                                                  state, measured, blend);
            return evaluate_surface_material(m, world, s.local, hit.normal, s.normal, s.tangent, s.uv, s.attrs,
                                             state, measured, blend);
        };
        /* Both materials of a ground edge go through one loop, so that the evaluator is instantiated once. */
        uint32_t other = edge.weight > 0.0f && !state.material_override
            ? resolve_global_mat(edge.material, rinst.custom_mat_offset, rinst.custom_mat_count,
                                 sc.scene_mat_count, sc.material_count)
            : BIGSKY_GPU_NO_INDEX;
        for (uint32_t id = global_mat, k = 0u; id != BIGSKY_GPU_NO_INDEX && k < 2u; id = other, ++k) {
            SEvaluatedSurface e = evaluate(sc.materials[id]);
            if (k == 0u) {
                hit.surface = e;
                continue;
            }
            SEvaluatedSurface& a = hit.surface;
            a.albedo = lerp(a.albedo, e.albedo, edge.weight);
            a.nir_reflectance = lerpf(a.nir_reflectance, e.nir_reflectance, edge.weight);
            a.bump_normal = normalize(lerp(a.bump_normal, e.bump_normal, edge.weight));
            a.roughness = lerpf(a.roughness, e.roughness, edge.weight);
            a.ior = lerpf(a.ior, e.ior, edge.weight);
        }
        if (field) event_deposits(hit.surface, *field, world, s.uv, paving, track, state.scorch, state.snow);
    } else {
        hit.surface = evaluate_surface_material(mat, world, s.local, hit.normal, s.normal, s.tangent,
                                                s.uv, s.attrs, state, measured, blend);
    }

    /* Extended physical shading (causal weathering & micro-materials): opt-in via BIGSKY_SIERRA_FLAG_REALISM_ULTRA */
    if (c_sierra_ultra().enabled) {
        const SierraUltraGpuView& uv = c_sierra_ultra();
        BigskyCausalCell cell{};
        bool have_cell = false;
        if (uv.causal_strength > 0.0f && uv.causal_cells && uv.causal_hdr.nx >= 2u && uv.causal_hdr.ny >= 2u) {
            cell = bigsky_causal_sample(&uv.causal_hdr, uv.causal_cells, world.x, world.y);
            have_cell = true;
            uint32_t ccls = bigsky_causal_surface_class(mat.id, mat.mat_class, mat.micro_detail, mat.flags);
            BigskyCausalSurface cs = bigsky_causal_apply(
                {hit.surface.albedo.x, hit.surface.albedo.y, hit.surface.albedo.z},
                hit.surface.roughness,
                hit.surface.nir_reflectance,
                ccls,
                {hit.surface.bump_normal.x, hit.surface.bump_normal.y, hit.surface.bump_normal.z},
                cell,
                world.x,
                world.y);
            float w = clampf(uv.causal_strength, 0.0f, 1.0f);
            hit.surface.albedo = lerp(hit.surface.albedo, SVec3{cs.albedo.x, cs.albedo.y, cs.albedo.z}, w);
            hit.surface.roughness = lerpf(hit.surface.roughness, cs.roughness, w);
            hit.surface.nir_reflectance = lerpf(hit.surface.nir_reflectance, cs.nir, w);
            if (cs.coat_weight > 0.0f) {
                hit.surface.coat_weight = fmaxf(hit.surface.coat_weight, cs.coat_weight * w);
                hit.surface.coat_roughness = lerpf(hit.surface.coat_roughness, cs.coat_roughness, cs.coat_weight * w);
            }
            hit.surface.thermal_k += cs.thermal_offset_k * w;
        }

        if (uv.micro_materials > 0.0f) {
            float mw = clampf(uv.micro_materials, 0.0f, 1.0f);
            /* Post-rain mirror puddles on upward-facing road asphalt / concrete */
            bool paving_mat = (mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING ||
                               mat.micro_detail == BIGSKY_SIERRA_MICRO_CONCRETE_CAST);
            if (paving_mat && uv.puddle_wetness > 0.0f && hit.normal.z > 0.94f && !rh.is_backdrop) {
                float pw = uv.puddle_wetness * (have_cell ? (0.65f + 0.65f * cell.soil_moisture) : 0.85f);
                if (have_cell) pw += 18.0f * cell.puddle_depth;
                pw = clampf(pw, 0.0f, 1.0f);
                micro_v2::PuddleSample ps = micro_v2::road_puddle(
                    uv.waves, {world.x, world.y}, hit.normal, -ray_dir, pw, uv.wind_mps, hit.surface.roughness, uv.tick);
                if (ps.damp > 1e-3f || ps.pool > 1e-3f) {
                    SEvaluatedSurface wet_s = hit.surface;
                    micro_v2::puddle_to_surface(ps, wet_s);
                    hit.surface.albedo = lerp(hit.surface.albedo, wet_s.albedo, mw);
                    hit.surface.nir_reflectance = lerpf(hit.surface.nir_reflectance, wet_s.nir_reflectance, mw);
                    hit.surface.roughness = lerpf(hit.surface.roughness, wet_s.roughness, mw);
                    hit.surface.coat_weight = lerpf(hit.surface.coat_weight, wet_s.coat_weight, mw);
                    hit.surface.coat_roughness = lerpf(hit.surface.coat_roughness, wet_s.coat_roughness, mw);
                    hit.surface.bump_normal = normalize(lerp(hit.surface.bump_normal, wet_s.bump_normal, mw));
                }
            }

            /* Automotive metallic-flake clearcoat + lower-fender road dust */
            if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_OPAQUE_DIELECTRIC &&
                mat.coat_weight >= 0.35f && !rh.is_backdrop) {
                micro_v2::ClearcoatPaint paint = micro_v2::paint_metallic(
                    {hit.surface.albedo.x, hit.surface.albedo.y, hit.surface.albedo.z, hit.surface.nir_reflectance},
                    hit.instance_id ^ 0x51e4u);
                micro_v2::VehicleGrime grime = micro_v2::grime_road_car(
                    0.50f * mw, 0.30f, hit.instance_id ^ 0x9123u);
                micro_v2::PaintPoint pt = micro_v2::paint_point(
                    paint, grime, s.local, hit.surface.bump_normal, fmaxf(0.002f, hit.distance * 0.0012f));
                SEvaluatedSurface auto_s = hit.surface;
                micro_v2::paint_to_surface(pt, auto_s);
                hit.surface.albedo = lerp(hit.surface.albedo, auto_s.albedo, 0.65f * mw);
                hit.surface.roughness = lerpf(hit.surface.roughness, auto_s.roughness, 0.65f * mw);
                hit.surface.metallic = lerpf(hit.surface.metallic, auto_s.metallic, 0.65f * mw);
                hit.surface.coat_weight = lerpf(hit.surface.coat_weight, auto_s.coat_weight, 0.75f * mw);
                hit.surface.coat_roughness = lerpf(hit.surface.coat_roughness, auto_s.coat_roughness, 0.75f * mw);
                hit.surface.bump_normal = normalize(lerp(hit.surface.bump_normal, auto_s.bump_normal, 0.60f * mw));
            }

            /* Per-tree / per-branch biological foliage variation
             * Modulates multiplicatively around BigSky's calibrated species reflectance
             * so crimson ornamentals, dark conifers, and bright sycamores keep their
             * exact botanical identity while gaining rich leaf/branch/crown diversity. */
            if (hit.surface.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
                micro_v2::LeafSite lsite{};
                lsite.instance_id = hit.instance_id;
                lsite.branch_id = hit.part;
                lsite.leaf_pos = s.local;
                lsite.crown_up = clampf(s.attrs.height_above_ground * 0.08f, 0.0f, 1.0f);
                lsite.south = clampf(-hit.normal.y, -1.0f, 1.0f);
                lsite.edge = clampf(s.uv.y, 0.0f, 1.0f);
                micro_v2::LeafClimate lclim{uv.foliage_season, 0.10f, have_cell ? (0.12f + 0.30f * cell.soil_moisture) : 0.16f};
                micro_v2::LeafOptics lo = micro_v2::leaf_optics(lsite, lclim);
                float chl_norm = clampf((lo.chlorophyll - 44.0f) / 30.0f, -1.0f, 1.0f);
                float warm_tip = lo.senescence * 0.35f;
                SVec3 mod_rgb{
                    1.0f - 0.12f * chl_norm + 0.28f * warm_tip,
                    1.0f + 0.09f * chl_norm + 0.10f * warm_tip,
                    1.0f - 0.14f * chl_norm - 0.22f * warm_tip};
                float fw = 0.75f * mw;
                hit.surface.albedo = clamp(hit.surface.albedo * lerp(SVec3(1.0f), mod_rgb, fw), 0.005f, 0.85f);
                hit.surface.nir_reflectance = clampf(hit.surface.nir_reflectance * (1.0f + 0.10f * chl_norm * fw), 0.02f, 0.85f);
                hit.surface.transmittance = clamp(hit.surface.transmittance * lerp(SVec3(1.0f), mod_rgb, fw), 0.002f, 0.75f);
                hit.surface.roughness = lerpf(hit.surface.roughness, lo.roughness, 0.30f * mw);
                hit.surface.coat_weight = lerpf(hit.surface.coat_weight, lo.coat_weight, 0.25f * mw);
            }

            /* Refractive creek capillary waves, riffle foam & depth optics */
            if (hit.surface.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) {
                micro_v2::WaveSurface ws = micro_v2::wave_surface(uv.waves, {world.x, world.y}, uv.tick);
                SVec3 wave_n = normalize(SVec3{
                    hit.surface.bump_normal.x - ws.slope.x * 0.35f * mw,
                    hit.surface.bump_normal.y - ws.slope.y * 0.35f * mw,
                    hit.surface.bump_normal.z});
                hit.surface.bump_normal = wave_n;
                micro_v2::FoamInput fin{};
                fin.flow_mps = {0.72f, 0.28f};
                fin.depth_m = 0.28f;
                fin.rock_protrusion = clampf(0.45f * (0.5f - s.attrs.curvature), 0.0f, 1.0f);
                fin.shore_distance_m = clampf(0.45f * (1.0f - s.attrs.ao), 0.02f, 1.0f);
                float foam = micro_v2::riffle_foam(fin, {world.x, world.y}, uv.tick, 77u);
                hit.surface.coat_weight = fmaxf(hit.surface.coat_weight, 0.72f * foam * mw);
            }
        }
    }

    SVec3& bn = hit.surface.bump_normal;
    if (dot(bn, ray_dir) >= -1e-5f || dot(bn, hit.normal) <= 0.0f) bn = hit.normal;
}

/* ============================================================================
 * 5. Warp-Aggregated Queue Push Helper
 * ============================================================================ */

__device__ __forceinline__ uint32_t warp_alloc_slot(uint32_t* counter, bool active) {
    unsigned mask = __ballot_sync(0xffffffffu, active);
    if (!active) return 0u;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(counter, (uint32_t)__popc(mask));
    base = __shfl_sync(mask, base, leader);
    unsigned lower_mask = (1u << lane) - 1u;
    return base + (uint32_t)__popc(mask & lower_mask);
}

/* Scale for a sample whose brightest channel is `peak`, above 64 */
__device__ __forceinline__ float compress_glint(float peak) {
    return (64.0f + 32.0f * log1pf((peak - 64.0f) / 32.0f)) / peak;
}

#include "sierra_spectral16.cuh"

/* Light scattered into a stretch of clear air, and what gets through it */
__device__ __forceinline__ void segment_air(const WavefrontBuffers& wf, SVec3 from, SVec3 dir, float dist, SLight& airlight, SLight& through) {
    const SSkyGpuView& sky = c_sierra_sky();
    if (wf.hero >= 0) {
        spectral_air(sky, wf.spectral_nodes, wf.hero, sky.anchor + SVec3d(from), dir, dist, airlight, through);
    } else if (!sky.p.legacy_turbidity) {
        sky.finite_segment(sky.anchor + SVec3d(from), dir, dist, airlight, through);
    } else if (sky.haze_density > 0.0f && dist > 0.0f) {
        through = attenuation(SLight({0.86f, 1.0f, 1.24f}, 0.65f) * (sky.haze_density * dist));
        airlight = (SLight(1.0f) - through) * (sky.air * 0.65f + sky.clear_dome(sky.anchor + SVec3d(from), dir) * 0.35f);
    }
}

#include "sierra_wavefront.cuh"
#include "sierra_restir.cuh"

/* ============================================================================
 * 6. Wavefront Path Tracer Kernels (High Ampere Occupancy, ZERO Spills!)
 * ============================================================================ */

__device__ __forceinline__ void aim_camera_ray(
    const SierraProjectionDev& proj, int x, int y, float u, float v, SVec2 lens,
    SVec3& origin, SVec3& dir, SVec3& eye, float& skipped, float& falloff)
{
    SVec3 at = proj.axes.tangent * (((float)x + u - proj.center.x) * proj.scale.x)
             + proj.axes.bitangent * ((proj.center.y - (float)y - v) * proj.scale.y);
    falloff = (proj.vignette && !proj.orthographic) ? (1.0f / square(1.0f + length_sq(at))) : 1.0f;
    origin = proj.cam_rel - proj.axes.normal * proj.standoff;
    dir = proj.axes.normal;
    skipped = 0.0f;
    if (proj.orthographic) {
        origin += at;
    } else {
        if (lens.x != 0.0f || lens.y != 0.0f) {
            SVec3 shift = proj.axes.tangent * lens.x + proj.axes.bitangent * lens.y;
            origin += shift;
            at -= shift / proj.focus;
        }
        origin += at * proj.advance;
        dir += at;
        skipped = proj.advance * length(dir);
        dir = normalize(dir);
    }
    eye = origin - dir * (skipped + proj.eye_offset);
}

__global__ void wf_clear_accum_kernel(WavefrontBuffers wf, uint64_t npix) {
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i >= npix) return;
    wf.acc_rgb[i * 3ULL + 0ULL] = 0.0f;
    wf.acc_rgb[i * 3ULL + 1ULL] = 0.0f;
    wf.acc_rgb[i * 3ULL + 2ULL] = 0.0f;
    wf.acc_nir[i] = 0.0f;
    wf.acc_albedo[i * 3ULL + 0ULL] = 0.0f;
    wf.acc_albedo[i * 3ULL + 1ULL] = 0.0f;
    wf.acc_albedo[i * 3ULL + 2ULL] = 0.0f;
    wf.acc_normal[i * 3ULL + 0ULL] = 0.0f;
    wf.acc_normal[i * 3ULL + 1ULL] = 0.0f;
    wf.acc_normal[i * 3ULL + 2ULL] = 0.0f;
    wf.acc_guide_albedo[i * 3ULL + 0ULL] = 0.0f;
    wf.acc_guide_albedo[i * 3ULL + 1ULL] = 0.0f;
    wf.acc_guide_albedo[i * 3ULL + 2ULL] = 0.0f;
    wf.acc_guide_normal[i * 3ULL + 0ULL] = 0.0f;
    wf.acc_guide_normal[i * 3ULL + 1ULL] = 0.0f;
    wf.acc_guide_normal[i * 3ULL + 2ULL] = 0.0f;
    wf.out_depth[i] = 0.0f;
    wf.out_part_id[i] = 0u;
    wf.out_inst_id[i] = 0u;
    wf.out_cloud_op[i] = 0.0f;
    wf.out_rse[i] = 0.0f;
    wf.best_d[i] = 2.0f;
    wf.lum_sum[i] = 0.0;
    wf.lum_sq[i] = 0.0;
    if (wf.lwir_sum) wf.lwir_sum[i] = 0.0;
    wf.mirror_flag[i] = 0u;
    wf.sel_eye[i] = make_float3(0.0f, 0.0f, 0.0f);
    wf.sel_dir[i] = make_float3(0.0f, 0.0f, 1.0f);
}

/* Kernel 1: Generate 8x4 tile-coherent camera rays for a batch of `wave_k` samples. Sample k of the wave lies in
 * column (first_column + k * column_stride) of the pixel's total_spp. */
__global__ void wf_generate_rays_kernel(
    WavefrontBuffers    wf,
    SierraProjectionDev proj,
    uint32_t            sample_start,
    uint32_t            wave_k,
    uint32_t            total_spp,
    uint32_t            first_column,
    uint32_t            column_stride,
    uint64_t            root_seed,
    int32_t             has_water)
{
    uint32_t k = blockIdx.z;
    if (k >= wave_k) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tiles_x = ((uint32_t)proj.width + 7u) >> 3;
    uint32_t tile_id = tid >> 5;
    uint32_t local_id = tid & 31u;
    uint32_t tx = tile_id % tiles_x;
    uint32_t ty = tile_id / tiles_x;
    int x = (int)((tx << 3) + (local_id & 7u));
    int y = (int)((ty << 2) + (local_id >> 3));
    if (x >= proj.width || y >= proj.height) return;

    uint32_t npix = (uint32_t)((size_t)proj.width * (size_t)proj.height);
    uint32_t pix = (uint32_t)((size_t)y * (size_t)proj.width + (size_t)x);
    uint32_t pid = k * npix + pix;
    uint32_t slot = warp_alloc_slot(&wf.counters[3], true);
    uint32_t sample_idx = sample_start + k;

    SSeed seed = SSeed::from_u64(root_seed).child("pixel", (uint64_t)pix);
    SRng jitter(seed);
    float shift_x = jitter.uniform();
    float shift_y = jitter.uniform();
    float shift   = jitter.uniform();

    float u = shift_x + (float)(first_column + k * column_stride) / (float)total_spp;
    float v = shift_y + radical_inverse(sample_idx);
    u -= floorf(u);
    v -= floorf(v);

    SRng rng(seed.child((uint64_t)sample_idx));
    SVec2 lens{0.0f, 0.0f};
    if (proj.aperture_radius > 0.0f && !proj.orthographic) {
        lens = rng.disk() * proj.aperture_radius;
    }

    SVec3 origin, dir, eye;
    float skipped = 0.0f, falloff = 1.0f;
    aim_camera_ray(proj, x, y, u, v, lens, origin, dir, eye, skipped, falloff);

    float stratum = shift + 0.61803399f * (float)sample_idx;
    stratum -= floorf(stratum);

    wf.ray_orig_skip[pid]   = make_float4(origin.x, origin.y, origin.z, skipped);
    wf.ray_dir_pdf[pid]     = make_float4(dir.x, dir.y, dir.z, 0.0f);
    wf.ray_eye_strat[pid]   = make_float4(eye.x, eye.y, eye.z, stratum);
    wf.weight[pid]          = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    wf.result[pid]          = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wf.clarity_falloff[pid] = make_float4(1.0f, 1.0f, 1.0f, falloff);
    wf.depth_uv[pid]        = make_float4(0.0f, u, v, 0.0f);
    wf.rng_state[pid]       = rng.state;
    wf.pixel_idx[pid]       = pix;
    wf.path_flags[pid]      = 0u;
    wf.p_albedo_part[pid]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wf.p_normal_inst[pid]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wf.p_guide_albedo[pid]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wf.p_guide_normal[pid]  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    wf.p_cam_dir_flags[pid] = make_float4(dir.x, dir.y, dir.z, 0.0f);
    if (has_water && wf.water) {
        wf.water[pid].underwater = 0;
        wf.water[pid].entry_bounce = -1;
    }
    wf.active_q[slot] = pid;
}

/* Fast 64-Bin Bounce Ray Coherence Sorting (groups sky-escaping & same-octant/region rays!) */
__device__ __forceinline__ uint32_t ray_coherence_bin(float4 orig, float4 dir) {
    uint32_t oct = (dir.x >= 0.0f ? 1u : 0u) | (dir.y >= 0.0f ? 2u : 0u) | (dir.z >= 0.0f ? 4u : 0u);
    uint32_t steep = (dir.z > 0.35f) ? 8u : 0u;
    uint32_t ox = ((uint32_t)((int)floorf(orig.x * 0.125f)) & 1u) << 4;
    uint32_t oy = ((uint32_t)((int)floorf(orig.y * 0.125f)) & 1u) << 5;
    return oct | steep | ox | oy;
}

__global__ void wf_bin_count_kernel(WavefrontBuffers wf, uint32_t n_active) {
    __shared__ uint32_t s_hist[64];
    if (threadIdx.x < 64) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_active) {
        uint32_t pid = wf.active_q[idx];
        uint32_t bin = ray_coherence_bin(wf.ray_orig_skip[pid], wf.ray_dir_pdf[pid]);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 64 && s_hist[threadIdx.x] > 0u) {
        atomicAdd(&wf.bin_offsets[threadIdx.x], s_hist[threadIdx.x]);
    }
}

__global__ void wf_bin_prefix_kernel(uint32_t* bin_offsets) {
    if (threadIdx.x != 0) return;
    uint32_t sum = 0u;
    for (int i = 0; i < 64; ++i) {
        uint32_t c = bin_offsets[i];
        bin_offsets[i] = sum;
        sum += c;
    }
}

__global__ void wf_bin_scatter_kernel(WavefrontBuffers wf, uint32_t n_active) {
    __shared__ uint32_t s_hist[64];
    __shared__ uint32_t s_base[64];
    if (threadIdx.x < 64) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pid = 0u, bin = 0u, local_off = 0u;
    if (idx < n_active) {
        pid = wf.active_q[idx];
        bin = ray_coherence_bin(wf.ray_orig_skip[pid], wf.ray_dir_pdf[pid]);
        local_off = atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 64 && s_hist[threadIdx.x] > 0u) {
        s_base[threadIdx.x] = atomicAdd(&wf.bin_offsets[threadIdx.x], s_hist[threadIdx.x]);
    }
    __syncthreads();
    if (idx < n_active) {
        wf.next_q[s_base[bin] + local_off] = pid;
    }
}

/* Kernel 2: 3-Level + Subtree-Chunked BVH Closest-Hit Traversal */
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_intersect_kernel(
    WavefrontBuffers wf,
    uint32_t         n_active,
    uint32_t         bounce)
{
    __shared__ int32_t s_stack[kSmemStackCap * kWfBlockThreads];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_active);
    uint32_t pid = 0u;
    bool found = false;

    if (valid) {
        pid = wf.active_q[idx];
        float4 os = wf.ray_orig_skip[pid];
        float4 dp = wf.ray_dir_pdf[pid];
        SVec3 orig{os.x, os.y, os.z};
        SVec3 dir{dp.x, dp.y, dp.z};
        RawHit rh{};
        found = trace_closest(orig, dir, bounce == 0u ? 0.0f : ray_epsilon(orig), 1e30f, rh, s_stack);
        if (found) wf.raw_hits[pid] = rh;
    }

    uint32_t hit_slot = warp_alloc_slot(&wf.counters[0], valid && found);
    if (valid && found) wf.hit_q[hit_slot] = pid;

    uint32_t miss_slot = warp_alloc_slot(&wf.counters[1], valid && !found);
    if (valid && !found) wf.miss_q[miss_slot] = pid;

    unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
    if ((threadIdx.x & 31) == 0 && valid_mask) {
        atomicAdd(wf.total_rays, (unsigned long long)__popc(valid_mask));
    }
}

/* Kernel 3a: Compacted Clear-Sky Miss Kernel (ZERO per-pixel races!) */
__global__ void wf_miss_clear_kernel(
    WavefrontBuffers wf,
    uint32_t         n_miss,
    uint32_t         bounce)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_miss) return;
    uint32_t pid = wf.miss_q[idx];
    if (wf.path_flags[pid] & 2u) return;

    float4 os = wf.ray_orig_skip[pid];
    float4 dp = wf.ray_dir_pdf[pid];
    float4 es = wf.ray_eye_strat[pid];
    float4 w4 = wf.weight[pid];
    SVec3 orig{os.x, os.y, os.z};
    SVec3 dir{dp.x, dp.y, dp.z};
    SVec3 eye = (bounce == 0u) ? SVec3{es.x, es.y, es.z} : orig;
    SLight weight{{w4.x, w4.y, w4.z}, w4.w};
    float previous_pdf = dp.w;

    const SSkyGpuView& sky = c_sierra_sky();
    SVec3d world = sky.anchor + SVec3d(eye);
    SLight contrib = sky.clear_dome(world, dir);
    if (sky.on_disk(dir)) {
        float mis = previous_pdf > 0.0f ? power_weight(previous_pdf, sky.pdf) : 1.0f;
        contrib += sky.clear_direct(world) * (sky.pdf * mis);
    }
    contrib *= weight;

    float4 r4 = wf.result[pid];
    wf.result[pid] = make_float4(r4.x + contrib.rgb.x, r4.y + contrib.rgb.y,
                                 r4.z + contrib.rgb.z, r4.w + contrib.nir);
}

/* Cold helper so wf_miss_clouds_primary_kernel never inlines cumulus_tr_det for 0.005% sun-disk pixels */
__device__ __noinline__ SLight eval_sky_direct_cold(SVec3 eye, SVec3 dir) {
    return c_sierra_sky().sky_direct(eye, dir);
}

/* Kernel 3b: Wavefront Cloud Stage 1 — Clear Sky + Cirrus + Coupled Cumulus First Scatter
 * (Single-copy cirrus/cumulus stages, 168 regs -> ZERO spills!) */
__global__ __launch_bounds__(kWfBlockThreads, 3) void wf_miss_clouds_primary_kernel(
    WavefrontBuffers wf,
    uint32_t         n_miss,
    uint32_t         bounce)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_miss);
    bool emit_walk = false;
    CloudWalkItem witem{};

    if (valid) {
        uint32_t pid = wf.miss_q[idx];
        if ((wf.path_flags[pid] & 2u) == 0u) {
            float4 os = wf.ray_orig_skip[pid];
            float4 dp = wf.ray_dir_pdf[pid];
            float4 es = wf.ray_eye_strat[pid];
            float4 w4 = wf.weight[pid];
            SVec3 orig{os.x, os.y, os.z};
            SVec3 dir{dp.x, dp.y, dp.z};
            SVec3 eye = (bounce == 0u) ? SVec3{es.x, es.y, es.z} : orig;
            SLight weight{{w4.x, w4.y, w4.z}, w4.w};
            float previous_pdf = dp.w;

            const SSkyGpuView& sky = c_sierra_sky();
            SRng rng(SSeed{wf.rng_state[pid]});
            SVec3d world = sky.anchor + SVec3d(eye);
            SVec3 cpos{eye.x, eye.y, (float)world.z};
            SVec3 d = normalize(dir);
            SLight clear = sky.clear_dome(world, dir);

            /* Single-copy 2-stage composition (cirrus first if looking down, cumulus first if looking up) */
            SVec3 nonwalk_rgb{};
            float nonwalk_nir = 0.0f;
            float tr = 1.0f;
            float cum_pre_tr = 1.0f;
            float cum_scatter_prob = 0.0f;
            SVec3 cum_hit_pos{};
            bool has_cum_walk = false;

            bool down = (d.z < 0.0f);
            for (int st = 0; st < 2; ++st) {
                if (tr <= 1e-4f) break;
                bool do_cirrus = (st == 0) ? down : !down;
                if (do_cirrus) {
                    if (sky.clouds.has_cirrus) {
                        SVec3 lr{}; float ln = 0.0f, ltr = 1.0f;
                        sky.clouds.eval_cirrus(cpos, d, 1e30f, &rng, lr, ln, ltr);
                        nonwalk_rgb += lr * tr;
                        nonwalk_nir += ln * tr;
                        tr *= ltr;
                    }
                } else {
                    if (sky.clouds.has_cumulus) {
                        cum_pre_tr = tr;
                        float cum_tr = 1.0f;
                        has_cum_walk = sky.clouds.eval_cumulus_first_scatter(
                            cpos, d, 1e30f, rng, cum_tr, cum_hit_pos, cum_scatter_prob);
                        tr *= cum_tr;
                    }
                }
            }

            /* Apply below-cloud atmospheric dome split (exact Sky::dome parity!) */
            SLight near_tr(1.0f);
            SLight contrib{};
            if (sky.below_cloud.data != nullptr && world.z < (double)sky.below_cloud_z && dir.z > -0.02f) {
                SLight near_path{};
                sky.below_cloud_dome(world, dir, near_path, near_tr);
                SLight far_sky{vmax(clear.rgb - near_path.rgb, SVec3(0.0f)), fmaxf(0.0f, clear.nir - near_path.nir)};
                contrib = {
                    near_path.rgb + near_tr.rgb * nonwalk_rgb + far_sky.rgb * tr,
                    near_path.nir + near_tr.nir * nonwalk_nir + far_sky.nir * tr
                };
            } else {
                contrib = {
                    nonwalk_rgb + clear.rgb * tr,
                    nonwalk_nir + clear.nir * tr
                };
            }

            if (sky.on_disk(dir)) {
                float mis = previous_pdf > 0.0f ? power_weight(previous_pdf, sky.pdf) : 1.0f;
                contrib += eval_sky_direct_cold(eye, dir) * (sky.pdf * mis);
            }
            contrib *= weight;

            float4 r4 = wf.result[pid];
            wf.result[pid] = make_float4(r4.x + contrib.rgb.x, r4.y + contrib.rgb.y,
                                         r4.z + contrib.rgb.z, r4.w + contrib.nir);
            wf.rng_state[pid] = rng.state;

            if (has_cum_walk) {
                float s_prob = cum_pre_tr * cum_scatter_prob;
                SVec3 wrgb = weight.rgb * near_tr.rgb * (s_prob * SCloudGpuView::kWaterAlbRgb);
                float wnir = weight.nir * near_tr.nir * (s_prob * SCloudGpuView::kWaterAlbNir);
                if (fmaxf(max_component(wrgb), wnir) > 1e-8f) {
                    witem.pos_wnir  = make_float4(cum_hit_pos.x, cum_hit_pos.y, cum_hit_pos.z, wnir);
                    witem.dir_pad   = make_float4(d.x, d.y, d.z, 0.0f);
                    witem.wrgb_pad  = make_float4(wrgb.x, wrgb.y, wrgb.z, 0.0f);
                    witem.rng_state = rng.state;
                    witem.path_idx  = pid;
                    witem.pad0      = 0u;
                    emit_walk = true;
                }
            }
        }
    }

    uint32_t wslot = warp_alloc_slot(&wf.counters[6], emit_walk);
    if (emit_walk && wslot < wf.max_walk) wf.walk_q[wslot] = witem;
}

/* Kernel 3c-a: High-Occupancy Split Cloud Walk Phase A — Sun NEE + Phase Sample + RR (6 blocks/SM!) */
__global__ __launch_bounds__(kWfBlockThreads, 6) void wf_cloud_walk_nee_kernel(
    WavefrontBuffers wf,
    uint32_t         n_walk,
    int              cb)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_walk) return;

    CloudWalkItem item = wf.walk_q[idx];
    SVec3 p{item.pos_wnir.x, item.pos_wnir.y, item.pos_wnir.z};
    SVec3 w{item.dir_pad.x, item.dir_pad.y, item.dir_pad.z};
    SVec3 thr_rgb{item.wrgb_pad.x, item.wrgb_pad.y, item.wrgb_pad.z};
    float thr_nir = item.pos_wnir.w;
    SRng rng(SSeed{item.rng_state});

    SVec3 add_rgb{};
    float add_nir = 0.0f;
    bool alive = c_sierra_sky().clouds.step_cumulus_walk_nee(
        cb, p, w, thr_rgb, thr_nir, rng, add_rgb, add_nir);

    if (add_rgb.x > 0.0f || add_rgb.y > 0.0f || add_rgb.z > 0.0f || add_nir > 0.0f) {
        add_result(wf, item.path_idx, {add_rgb, add_nir});
    }

    if (cb >= 20) {
        wf.walk_q[idx].pos_wnir.w = thr_nir;
        wf.walk_q[idx].wrgb_pad   = make_float4(thr_rgb.x, thr_rgb.y, thr_rgb.z, 0.0f);
    }
    wf.walk_q[idx].dir_pad   = make_float4(w.x, w.y, w.z, alive ? 1.0f : -1.0f);
    wf.walk_q[idx].rng_state = rng.state;
}

/* Kernel 3c-b: High-Occupancy Split Cloud Walk Phase B — Woodcock Free-Flight + Compaction (5 blocks/SM, 0 spills!) */
__global__ __launch_bounds__(kWfBlockThreads, 5) void wf_cloud_walk_scatter_kernel(
    WavefrontBuffers wf,
    uint32_t         n_walk,
    int              cb)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_walk);
    bool keep = false;
    CloudWalkItem out_item{};

    if (valid) {
        CloudWalkItem item = wf.walk_q[idx];
        if (item.dir_pad.w > 0.0f) {
            SVec3 p{item.pos_wnir.x, item.pos_wnir.y, item.pos_wnir.z};
            SVec3 w{item.dir_pad.x, item.dir_pad.y, item.dir_pad.z};
            SVec3 thr_rgb{item.wrgb_pad.x, item.wrgb_pad.y, item.wrgb_pad.z};
            float thr_nir = item.pos_wnir.w;
            SRng rng(SSeed{item.rng_state});

            SVec3 esc_rgb{};
            float esc_nir = 0.0f;
            bool alive = c_sierra_sky().clouds.step_cumulus_walk_scatter(
                cb, p, w, thr_rgb, thr_nir, rng, esc_rgb, esc_nir);

            if (!alive && (esc_rgb.x > 0.0f || esc_rgb.y > 0.0f || esc_rgb.z > 0.0f || esc_nir > 0.0f)) {
                add_result(wf, item.path_idx, {esc_rgb, esc_nir});
            }

            if (alive && cb + 1 < 56) {
                out_item.pos_wnir  = make_float4(p.x, p.y, p.z, thr_nir);
                out_item.dir_pad   = make_float4(w.x, w.y, w.z, 1.0f);
                out_item.wrgb_pad  = make_float4(thr_rgb.x, thr_rgb.y, thr_rgb.z, 0.0f);
                out_item.rng_state = rng.state;
                out_item.path_idx  = item.path_idx;
                out_item.pad0      = 0u;
                keep = true;
            }
        }
    }

    uint32_t slot = warp_alloc_slot(&wf.counters[7], keep);
    if (keep) wf.walk_next_q[slot] = out_item;
}

/* Kernel 3c: Wavefront Cloud Stage 2 — Multi-Step Sparse Tail Walk */
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_cloud_walk_step_kernel(
    WavefrontBuffers wf,
    uint32_t         n_walk,
    int              cb_start,
    int              steps_per_launch)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_walk);
    bool keep = false;
    CloudWalkItem out_item{};

    if (valid) {
        CloudWalkItem item = wf.walk_q[idx];
        SVec3 p{item.pos_wnir.x, item.pos_wnir.y, item.pos_wnir.z};
        SVec3 w{item.dir_pad.x, item.dir_pad.y, item.dir_pad.z};
        SVec3 thr_rgb{item.wrgb_pad.x, item.wrgb_pad.y, item.wrgb_pad.z};
        float thr_nir = item.pos_wnir.w;
        SRng rng(SSeed{item.rng_state});

        SVec3 sum_rgb{};
        float sum_nir = 0.0f;
        bool alive = true;
        int cb_end = cb_start + steps_per_launch;
        if (cb_end > 56) cb_end = 56;
        for (int cb = cb_start; cb < cb_end && alive; ++cb) {
            SVec3 add_rgb{};
            float add_nir = 0.0f;
            alive = c_sierra_sky().clouds.step_cumulus_walk(cb, p, w, thr_rgb, thr_nir, rng, add_rgb, add_nir);
            sum_rgb += add_rgb;
            sum_nir += add_nir;
        }

        if (sum_rgb.x > 0.0f || sum_rgb.y > 0.0f || sum_rgb.z > 0.0f || sum_nir > 0.0f) {
            add_result(wf, item.path_idx, {sum_rgb, sum_nir});
        }

        if (alive && cb_end < 56) {
            out_item.pos_wnir  = make_float4(p.x, p.y, p.z, thr_nir);
            out_item.dir_pad   = make_float4(w.x, w.y, w.z, 0.0f);
            out_item.wrgb_pad  = make_float4(thr_rgb.x, thr_rgb.y, thr_rgb.z, 0.0f);
            out_item.rng_state = rng.state;
            out_item.path_idx  = item.path_idx;
            out_item.pad0      = 0u;
            keep = true;
        }
    }

    uint32_t slot = warp_alloc_slot(&wf.counters[7], keep);
    if (keep) wf.walk_next_q[slot] = out_item;
}

/* Kernel 4: Compacted Surface Shading + BSDF + Next-Bounce + NEE Generation
 * (__launch_bounds__(128, 3) -> 3 blocks/SM = +50% occupancy!)
 * Interface includes water and glass; the class-sorted queue of other surfaces goes without. */
template <bool Packed, bool Interface>
__global__ __launch_bounds__(kWfBlockThreads, 3) void wf_shade_kernel(
    WavefrontBuffers wf,
    const uint32_t*  hit_q,
    SVec3d           scene_anchor,
    uint32_t         n_hit,
    uint32_t         bounce,
    uint32_t         max_bounces,
    uint32_t         render_flags,
    int32_t          is_sensor)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_hit);

    bool emit_shadow = false;
    ShadowRayItem s_item{};
    bool emit_air = false;
    AirExpItem a_item{};
    bool emit_next = false;
    bool emit_water = false;
    UnderwaterSunItem w_item{};
    uint32_t pid = 0u;

    if (valid) {
        const SSkyGpuView& sky = c_sierra_sky();
        pid = hit_q[idx];
        float4 os = wf.ray_orig_skip[pid];
        float4 dp = wf.ray_dir_pdf[pid];
        float4 es = wf.ray_eye_strat[pid];
        float4 w4 = wf.weight[pid];
        float4 r4 = wf.result[pid];
        float4 cf = wf.clarity_falloff[pid];

        SVec3 orig{os.x, os.y, os.z};
        float skipped = os.w;
        SVec3 dir{dp.x, dp.y, dp.z};
        float previous_pdf = dp.w;
        SVec3 eye{es.x, es.y, es.z};
        float stratum = es.w;
        SLight weight{{w4.x, w4.y, w4.z}, w4.w};
        SLight result{{r4.x, r4.y, r4.z}, r4.w};
        SVec3 clarity{cf.x, cf.y, cf.z};
        uint32_t pflags = wf.path_flags[pid];
        bool guided = (pflags & 1u) != 0u;
        bool underwater = (pflags & 2u) != 0u;
        SRng rng(SSeed{wf.rng_state[pid]});

        RawHit rh = wf.raw_hits[pid];
        SierraHit hit{};
        resolve_sierra_hit<Packed>(scene_anchor, orig, dir, rh, hit);

        bool camera = (bounce == 0u);
        if (camera) {
            const SEvaluatedSurface& hs = hit.surface;
            if (hs.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER ||
                hs.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) {
                float4 cdf = wf.p_cam_dir_flags[pid];
                cdf.w = __uint_as_float(1u);
                wf.p_cam_dir_flags[pid] = cdf;
            }
            wf.p_albedo_part[pid] = make_float4(hs.albedo.x, hs.albedo.y, hs.albedo.z, __uint_as_float(hit.part));
            wf.p_normal_inst[pid] = make_float4(hs.bump_normal.x, hs.bump_normal.y, hs.bump_normal.z, __uint_as_float(hit.instance_id));

            float depth = hit.distance + skipped;
            float4 duv = wf.depth_uv[pid];
            duv.x = depth;
            duv.w = hs.thermal_k;
            wf.depth_uv[pid] = duv;
        }

        if (underwater && wf.water) {
            WaterPathState& ws = wf.water[pid];
            SLight wt{{ws.trans_r, ws.trans_g, ws.trans_b}, ws.trans_nir};
            SLight wa{{ws.albedo_r, ws.albedo_g, ws.albedo_b}, ws.albedo_nir};
            SLight trans = transmission(wt, hit.distance);
            if (!guided) {
                SVec3 ga = clarity * (SVec3(1.0f) - trans.rgb) * wa.rgb;
                float4 pga = wf.p_guide_albedo[pid];
                wf.p_guide_albedo[pid] = make_float4(pga.x + ga.x, pga.y + ga.y, pga.z + ga.z, 0.0f);
                clarity *= trans.rgb;
            }
            weight *= trans;
        } else {
            SLight airlight{}, through(1.0f);
            if (camera && is_sensor) {
                SVec3d world = sky.anchor + SVec3d(hit.position);
                if (wf.hero >= 0) spectral_sensor_air(sky, wf.spectral_nodes, wf.hero, world, dir, airlight, through);
                else sky.clear_sensor_segment(world, dir, airlight, through);
            } else {
                SVec3 from_p = camera ? eye : orig;
                segment_air(wf, from_p, dir, dot(hit.position - from_p, dir), airlight, through);
            }
            if (wf.hero >= 2) { /* the fourth band is thermal: air glows in the shade too */
                result.nir += weight.nir * airlight.nir;
                airlight.nir = 0.0f;
            }
            bool disable_air = (render_flags & BIGSKY_SIERRA_FLAG_DISABLE_AIR_EXP) != 0u;
            if (camera && !is_sensor && !disable_air && airlight.peak() > 0.0f) {
                SVec3 spot = orig + dir * (hit.distance * rng.uniform());
                SVec3 s_dir = sky.sample_sun(rng);
                float z = rng.uniform(), phi = kTwoPi * rng.uniform(), r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
                SLight wa = weight * airlight;
                a_item = {
                    spot.x, spot.y, spot.z,
                    s_dir.x, s_dir.y, s_dir.z,
                    r * cosf(phi), r * sinf(phi), z,
                    wa.rgb.x, wa.rgb.y, wa.rgb.z, wa.nir,
                    pid
                };
                emit_air = true;
            } else {
                result += weight * airlight;
            }
            weight *= through;

            /* Valley mist & crepuscular scattering on low-angle perspective camera rays
             * (never added on orthographic / downward orbital paths, which already integrate
             * full vertical atmospheric column extinction via segment_air). */
            bool is_ortho_cam = (render_flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC) != 0u;
            if (camera && !is_sensor && !is_ortho_cam && fabsf(dir.z) < 0.45f &&
                c_sierra_ultra().enabled && c_sierra_ultra().valley_mist_strength > 0.0f) {
                const SierraUltraGpuView& uv = c_sierra_ultra();
                float dist_m = fminf(hit.distance, 2600.0f);
                float dist_fade = smoothstep(45.0f, 260.0f, dist_m);
                if (dist_fade > 1e-4f) {
                    SVec3 from_w = (scene_anchor + SVec3d(orig)).to_float();
                    float mu = dot(dir, uv.sun_dir);
                    float ph_sun = cloud_dual_hg(0.76f, -0.22f, 0.78f, mu);
                    float scale_h = fmaxf(12.0f, uv.mist_top_z_m);
                    float base_ext = uv.mist_extinction * uv.valley_mist_strength * dist_fade;
                    constexpr int kMistSteps = 10;
                    float jit = rng.uniform();
                    float t_prev = 35.0f;
                    VolumetricSegment mseg{};
                    for (int ms = 0; ms < kMistSteps; ++ms) {
                        float u1 = (float)(ms + 1) / (float)kMistSteps;
                        float t_next = 35.0f + (dist_m - 35.0f) * u1 * sqrtf(u1);
                        float ds = t_next - t_prev;
                        float t_mid = t_prev + ds * jit;
                        t_prev = t_next;
                        SVec3 p = from_w + dir * t_mid;
                        float h_above = fmaxf(0.0f, p.z - uv.site_elev_m);
                        float h_prof = expf(-h_above / scale_h);
                        float billow = 0.65f + 0.70f * vol_noise3(
                            SVec3{p.x * 0.0045f + uv.time_s * 0.01f, p.y * 0.0045f, p.z * 0.018f}, 4099u);
                        float sigma = base_ext * h_prof * billow;
                        if (sigma > 1e-6f) {
                            float sun_tr = 1.0f;
                            if (uv.cloud_shadow.hdr.valid && uv.cloud_shadow_strength > 0.0f) {
                                sun_tr = lerpf(1.0f, uv.cloud_shadow.sample(p, uv.time_s).sun_tr, uv.cloud_shadow_strength);
                            }
                            SVec3 sun_irr = sky.clear_direct(SVec3d(p)).rgb;
                            SVec3 sky_amb = sky.air.rgb * 0.25f + SVec3{0.05f, 0.09f, 0.16f};
                            SVec3 src = (sun_irr * (sun_tr * ph_sun * 0.26f) + sky_amb * 0.28f) * (sigma * 0.90f);
                            MediumPoint mp{SVec3{sigma, sigma * 1.03f, sigma * 1.08f}, src};
                            segment_extend(mseg, mp, ds);
                        }
                    }
                    float m_nir = 0.5f * (mseg.radiance.x + mseg.radiance.y);
                    float t_nir = 0.5f * (mseg.transmittance.x + mseg.transmittance.y);
                    result += weight * SLight{mseg.radiance, m_nir};
                    weight *= SLight{mseg.transmittance, t_nir};
                }
            }
        }

        auto choose = [&](float p) -> bool {
            float uu = stratum >= 0.0f ? stratum : rng.uniform();
            bool yes = uu < p;
            if (stratum >= 0.0f) stratum = yes ? (uu / fmaxf(1e-6f, p)) : ((uu - p) / fmaxf(1e-6f, 1.0f - p));
            return yes;
        };

        SEvaluatedSurface& s = hit.surface;
        if (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER && s.coat_weight > 0.0f && choose(s.coat_weight)) {
            show_foam(s);
        }
        if (!guided && s.mat_class != BIGSKY_SIERRA_MAT_CLASS_WATER &&
            s.mat_class != BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) {
            SVec3 ga = clarity * s.albedo;
            float4 pga = wf.p_guide_albedo[pid];
            wf.p_guide_albedo[pid] = make_float4(pga.x + ga.x, pga.y + ga.y, pga.z + ga.z, 0.0f);
            wf.p_guide_normal[pid] = make_float4(s.bump_normal.x, s.bump_normal.y, s.bump_normal.z, 0.0f);
            guided = true;
        }
        if (wf.hero >= 0) {
            SEvaluatedSurface bands = s;
            spectral_surface(bands, c_sierra_scene.materials[hit.material], wf.hero);
            s = bands;
        }

        uint32_t restir_flags = 0u;
        if (pflags & kPathRecorded) restir_reach_surface(wf, pid, hit);
        /* The first surface has already sampled the listed emitters. */
        if (!(pflags & kPathEmittersDone) || rh.hit_type != 1u ||
            !emitter_listed(c_sierra_scene, (uint32_t)rh.root_inst, rh.child_inst, rh.geom_idx))
            result += weight * SLight{s.emission, s.nir_emission};
        bool alive = (weight.peak() > 0.0f);
        SVec3 view = -dir;
        SVec3 next_orig = hit.position;
        SVec3 next_dir = dir;

        if (alive) {
            if (Interface && (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS ||
                              s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER)) {
                SInterface boundary = wf.hero >= 0 && s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER
                    ? spectral_water(s, hit.normal, hit.inside, view, weight, wf.hero, rng)
                    : eval_interface(s, hit.normal, hit.inside, view);
                bool mirrored = choose(boundary.reflection);
                stratum = -1.0f;
                if (mirrored) {
                    next_dir = boundary.reflected;
                    weight *= boundary.reflection_filter;
                    previous_pdf = 0.0f;
                } else {
                    next_dir = boundary.transmitted;
                    weight *= boundary.filter;
                    if (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER && wf.water) {
                        underwater = !hit.inside;
                        WaterPathState& ws = wf.water[pid];
                        ws.underwater = underwater ? 1 : 0;
                        if (underwater) {
                            ws.entry_bounce = (int32_t)bounce;
                            SLight wa{s.albedo, s.nir_reflectance};
                            SLight wt{s.transmittance, s.nir_transmittance};
                            if (s.subsurface > 0.0f) {
                                float clr = expf(-s.subsurface);
                                auto sh = [&](float t) { return s.subsurface / (s.subsurface - logf(fmaxf(1e-9f, t))); };
                                wa.rgb.x *= sh(wt.rgb.x); wa.rgb.y *= sh(wt.rgb.y); wa.rgb.z *= sh(wt.rgb.z);
                                wa.nir *= sh(wt.nir);
                                wt *= SLight(clr);
                            }
                            ws.albedo_r = wa.rgb.x; ws.albedo_g = wa.rgb.y; ws.albedo_b = wa.rgb.z; ws.albedo_nir = wa.nir;
                            ws.trans_r = wt.rgb.x; ws.trans_g = wt.rgb.y; ws.trans_b = wt.rgb.z; ws.trans_nir = wt.nir;
                            SVec3 wsurf = next_orig + hit.normal * hit.offset;
                            ws.surf_x = wsurf.x; ws.surf_y = wsurf.y; ws.surf_z = wsurf.z;
                            ws.norm_x = s.bump_normal.x; ws.norm_y = s.bump_normal.y; ws.norm_z = s.bump_normal.z;
                            ws.ior = s.ior;
                            ws.silt = s.subsurface;
                            previous_pdf = 0.0f;
                        } else {
                            previous_pdf *= fabsf(dot(next_dir, s.bump_normal)) /
                                (square(s.ior) * fmaxf(1e-6f, dot(view, s.bump_normal)));
                        }
                    }
                }
                if (bounce == max_bounces) alive = false;
            } else {
                if (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
                    float shine = square((s.ior - 1.0f) / (s.ior + 1.0f)) + 0.04f * s.coat_weight;
                    auto matte = [&](float r) -> float { return fmaxf(0.5f * r, r - shine); };
                    s.albedo = {matte(s.albedo.x), matte(s.albedo.y), matte(s.albedo.z)};
                    s.nir_reflectance = matte(s.nir_reflectance);
                }
                SBsdf bsdf;
                bsdf.init(s, hit.normal, view);
                SVec3 sun = sky.sample_sun(rng);
                if (sun.z > 0.0f) {
                    SVec3 light_dir = sun;
                    float jacobian = 1.0f, entry = 1.0f;
                    if (underwater) {
                        entry = 0.0f;
                        if (wf.water_q) {
                            const WaterPathState& ws = wf.water[pid];
                            SVec3 wn{ws.norm_x, ws.norm_y, ws.norm_z};
                            SInterface top = dielectric(wn, sun, 1.0f / ws.ior);
                            light_dir = -top.transmitted;
                            float ci = dot(sun, wn), ct = dot(light_dir, wn);
                            if (ci > 0.0f && ct > 0.0f) {
                                jacobian = ci / (square(ws.ior) * ct);
                                entry = (1.0f - top.reflection) * ci / ct;
                            }
                        }
                    }
                    SScatter direct = bsdf.evaluate(light_dir);
                    if (direct.weight.peak() > 0.0f && entry > 0.0f) {
                        float mis = (bounce == max_bounces) ? 1.0f : power_weight(sky.pdf, direct.pdf * jacobian);
                        float side = dot(light_dir, hit.normal) > 0.0f ? 1.0f : -1.0f;
                        SVec3 so = next_orig + hit.normal * (side * hit.offset);
                        SLight c_nee = weight * direct.weight * (mis * entry);
                        if (underwater) {
                            wf.water_orig[pid] = make_float4(so.x, so.y, so.z, 0.0f);
                            wf.water_dir[pid] = make_float4(light_dir.x, light_dir.y, light_dir.z, 0.0f);
                            wf.water_hits[pid].hit_type = 0u;
                            w_item = {sun, c_nee, pid};
                            emit_water = true;
                        } else {
                            s_item = {
                                so.x, so.y, so.z,
                                sun.x, sun.y, sun.z,
                                c_nee.rgb.x, c_nee.rgb.y, c_nee.rgb.z, c_nee.nir,
                                pid, 1e30f
                            };
                            emit_shadow = true;
                        }
                    }
                }
                if (bounce == max_bounces) {
                    alive = false;
                } else {
                    SScatter next = bsdf.sample(rng);
                    if (camera && wf.restir.surfaces) restir_flags = restir_record(wf, pid, hit, view, weight, next);
                    weight *= next.weight;
                    previous_pdf = next.pdf;
                    next_dir = next.dir;
                }
            }
        }

        if (alive && weight.peak() > 0.0f) {
            if (bounce >= 3u) {
                float survive = clampf(weight.peak(), 0.08f, 0.95f);
                if (!rng.chance(survive)) alive = false;
                else weight = weight * (1.0f / survive);
            }
        } else {
            alive = false;
        }

        if (alive) {
            stratum = -1.0f;
            float side = dot(next_dir, hit.normal) > 0.0f ? 1.0f : -1.0f;
            next_orig += hit.normal * (side * hit.offset);
            wf.ray_orig_skip[pid]   = make_float4(next_orig.x, next_orig.y, next_orig.z, skipped);
            wf.ray_dir_pdf[pid]     = make_float4(next_dir.x, next_dir.y, next_dir.z, previous_pdf);
            wf.ray_eye_strat[pid]   = make_float4(eye.x, eye.y, eye.z, stratum);
            wf.weight[pid]          = make_float4(weight.rgb.x, weight.rgb.y, weight.rgb.z, weight.nir);
            wf.clarity_falloff[pid] = make_float4(clarity.x, clarity.y, clarity.z, cf.w);
            wf.path_flags[pid]      = (guided ? 1u : 0u) | (underwater ? 2u : 0u) | restir_flags;
            emit_next = true;
        }

        wf.result[pid]    = make_float4(result.rgb.x, result.rgb.y, result.rgb.z, result.nir);
        wf.rng_state[pid] = rng.state;
    }

    uint32_t s_slot = warp_alloc_slot(&wf.counters[2], emit_shadow);
    if (emit_shadow) wf.shadow_q[s_slot] = s_item;

    uint32_t a_slot = warp_alloc_slot(&wf.counters[5], emit_air);
    if (emit_air) wf.air_exp_q[a_slot] = a_item;

    uint32_t n_slot = warp_alloc_slot(&wf.counters[3], emit_next);
    if (emit_next) wf.next_q[n_slot] = pid;

    if (wf.water_q) {
        uint32_t w_slot = warp_alloc_slot(&wf.counters[9], emit_water);
        if (emit_water) {
            wf.water_q[w_slot] = w_item;
            wf.water_pid_q[w_slot] = pid;
        }
    }
}

/* Kernel 5a: 3-Level + Subtree-Chunked Opaque-First AnyHit Shadow Visibility
 * (Templated on SkipGlass -> 0 ld.local, 0 spills, glass AABB guard, full Ampere warp reconvergence!) */
template <bool SkipGlass>
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_shadow_anyhit_kernel(
    WavefrontBuffers wf,
    uint32_t         n_shadow)
{
    __shared__ int32_t s_stack[kSmemStackCap * kWfBlockThreads];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_shadow);
    uint32_t rcount = 0u;

    if (valid) {
        ShadowRayItem item = wf.shadow_q[idx];
        SVec3 orig{item.ox, item.oy, item.oz};
        SVec3 dir{item.dx, item.dy, item.dz};
        float eps = ray_epsilon(orig);
        rcount = 1u;

        bool occluded = trace_occluded<SkipGlass>(orig, dir, eps, item.limit, s_stack);

        SLight vis = occluded ? SLight{} : SLight(1.0f);
        if (!occluded) {
            if constexpr (SkipGlass) {
                uint32_t ng_tris = c_sierra_scene.glass_tri_count;
                SVec3 inv_d = safe_inv_dir(dir);
                if (ng_tris > 0u && slab_hit_f(c_sierra_scene.glass_min[0], c_sierra_scene.glass_min[1], c_sierra_scene.glass_min[2],
                                               c_sierra_scene.glass_max[0], c_sierra_scene.glass_max[1], c_sierra_scene.glass_max[2],
                                               orig, inv_d, eps, item.limit) < item.limit) {
                    const GpuGlassTri* gtris = c_sierra_scene.glass_tris;
                    for (uint32_t gi = 0; gi < ng_tris; ++gi) {
                        const float4* gp = reinterpret_cast<const float4*>(gtris + gi);
                        float4 v0_ior = __ldg(gp + 0);
                        float4 e1_nir = __ldg(gp + 1);
                        float4 e2_pad = __ldg(gp + 2);
                        SVec3 v0{v0_ior.x, v0_ior.y, v0_ior.z};
                        SVec3 e1{e1_nir.x, e1_nir.y, e1_nir.z};
                        SVec3 e2{e2_pad.x, e2_pad.y, e2_pad.z};
                        SVec3 pvec = cross(dir, e2);
                        float det = dot(e1, pvec);
                        if (fabsf(det) < 1e-12f) continue;
                        float inv_det = 1.0f / det;
                        SVec3 tvec = orig - v0;
                        float u = dot(tvec, pvec) * inv_det;
                        if (u < 0.0f || u > 1.0f) continue;
                        SVec3 qvec = cross(tvec, e1);
                        float v = dot(dir, qvec) * inv_det;
                        if (v < 0.0f || u + v > 1.0f) continue;
                        float t = dot(e2, qvec) * inv_det;
                        if (t > eps && t < item.limit) {
                            float4 tr_rgb = __ldg(gp + 3);
                            SVec3 ng = normalize(cross(e1, e2));
                            bool inside = dot(ng, dir) > 0.0f;
                            SVec3 n = inside ? -ng : ng;
                            SEvaluatedSurface gs{};
                            gs.mat_class = BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS;
                            gs.ior = v0_ior.w;
                            gs.bump_normal = n;
                            gs.transmittance = {tr_rgb.x, tr_rgb.y, tr_rgb.z};
                            gs.nir_transmittance = e1_nir.w;
                            SInterface pane = eval_interface(gs, n, inside, -dir);
                            vis *= pane.filter * (1.0f - pane.reflection);
                            ++rcount;
                            if (vis.peak() <= 1e-6f) { vis = SLight{}; break; }
                        }
                    }
                }
            }
        }
        wf.shadow_vis[idx] = make_float4(vis.rgb.x, vis.rgb.y, vis.rgb.z, vis.nir);
    }

    unsigned long long rc = (unsigned long long)rcount;
    for (int off = 16; off > 0; off >>= 1) rc += __shfl_down_sync(0xffffffffu, rc, off);
    if ((threadIdx.x & 31) == 0 && rc > 0ULL) atomicAdd(wf.total_rays, rc);
}

/* Kernel 5a-fallback: General closest-hit glass shadow loop (only if glass_tri_count > 512) */
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_shadow_glass_fallback_kernel(
    WavefrontBuffers wf,
    uint32_t         n_shadow)
{
    __shared__ int32_t s_stack[kSmemStackCap * kWfBlockThreads];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_shadow);
    uint32_t rcount = 0u;

    if (valid) {
        ShadowRayItem item = wf.shadow_q[idx];
        SVec3 orig{item.ox, item.oy, item.oz};
        SVec3 dir{item.dx, item.dy, item.dz};
        SLight vis(1.0f);
        float limit = item.limit;
        SVec3 o = orig;
        bool clear = false;
        for (int step = 0; step < 16; ++step) {
            RawHit rh{};
            ++rcount;
            bool hit = trace_closest(o, dir, ray_epsilon(o), limit, rh, s_stack);
            if (!hit) { clear = true; break; }
            limit -= rh.t;
            SLight passed;
            SVec3 beyond;
            if (!thin_glass_pane(c_sierra_scene, rh, o, dir, passed, beyond)) break;
            vis *= passed;
            o = beyond;
            if (vis.peak() <= 1e-6f) break;
        }
        if (!clear) vis = SLight{};
        wf.shadow_vis[idx] = make_float4(vis.rgb.x, vis.rgb.y, vis.rgb.z, vis.nir);
    }

    unsigned long long rc = (unsigned long long)rcount;
    for (int off = 16; off > 0; off >>= 1) rc += __shfl_down_sync(0xffffffffu, rc, off);
    if ((threadIdx.x & 31) == 0 && rc > 0ULL) atomicAdd(wf.total_rays, rc);
}

/* Kernel 5b: Compacted Unoccluded Cloud Sun Transmittance */
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_cloud_sun_kernel(
    WavefrontBuffers wf,
    uint32_t         n_cloud_sun)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cloud_sun) return;
    ShadowRayItem item = wf.cloud_sun_q[idx];
    SVec3 orig{item.ox, item.oy, item.oz};
    SVec3 dir{item.dx, item.dy, item.dz};
    SLight irr = c_sierra_sky().sky_direct(orig, dir);
    SLight contrib{{item.cr, item.cg, item.cb}, item.cnir};
    SLight add = contrib * irr;
    add_result(wf, item.path_idx, add);
}

/* Kernel 5c: Compacted Camera-Ray Air-Exposure Occlusion (0 ld.local, 0 spills!) */
__global__ __launch_bounds__(kWfBlockThreads, 4) void wf_air_exp_kernel(
    WavefrontBuffers wf,
    uint32_t         n_air)
{
    __shared__ int32_t s_stack[kSmemStackCap * kWfBlockThreads];

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_air);
    if (valid) {
        AirExpItem item = wf.air_exp_q[idx];
        SVec3 spot{item.ox, item.oy, item.oz};
        SVec3 sdir{item.sun_x, item.sun_y, item.sun_z};
        SVec3 ddir{item.sky_x, item.sky_y, item.sky_z};
        float s_vis = (sdir.z > 0.0f && trace_occluded<false>(spot, sdir, 0.0f, 1e30f, s_stack)) ? 0.0f : 0.75f;
        float d_vis = trace_occluded<false>(spot, ddir, 0.0f, 1e30f, s_stack) ? 0.0f : 0.25f;
        wf.air_vis[idx] = s_vis + d_vis;
    }
    unsigned valid_mask = __ballot_sync(0xffffffffu, valid);
    if ((threadIdx.x & 31) == 0 && valid_mask) {
        atomicAdd(wf.total_rays, (unsigned long long)(2u * __popc(valid_mask)));
    }
}

/* Kernel 6: End-of-Wave Deterministic Per-Pixel Reduction (1 thread/pixel -> ZERO atomics!) */
__global__ void wf_accum_wave_kernel(WavefrontBuffers wf, uint64_t npix, uint32_t wave_k) {
    uint64_t pix = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (pix >= npix) return;

    float rgb0 = wf.acc_rgb[pix * 3ULL + 0ULL];
    float rgb1 = wf.acc_rgb[pix * 3ULL + 1ULL];
    float rgb2 = wf.acc_rgb[pix * 3ULL + 2ULL];
    float nir  = wf.acc_nir[pix];
    float alb0 = wf.acc_albedo[pix * 3ULL + 0ULL];
    float alb1 = wf.acc_albedo[pix * 3ULL + 1ULL];
    float alb2 = wf.acc_albedo[pix * 3ULL + 2ULL];
    float nrm0 = wf.acc_normal[pix * 3ULL + 0ULL];
    float nrm1 = wf.acc_normal[pix * 3ULL + 1ULL];
    float nrm2 = wf.acc_normal[pix * 3ULL + 2ULL];
    float ga0  = wf.acc_guide_albedo[pix * 3ULL + 0ULL];
    float ga1  = wf.acc_guide_albedo[pix * 3ULL + 1ULL];
    float ga2  = wf.acc_guide_albedo[pix * 3ULL + 2ULL];
    float gn0  = wf.acc_guide_normal[pix * 3ULL + 0ULL];
    float gn1  = wf.acc_guide_normal[pix * 3ULL + 1ULL];
    float gn2  = wf.acc_guide_normal[pix * 3ULL + 2ULL];
    double lsum = wf.lum_sum[pix];
    double lsq  = wf.lum_sq[pix];
    float best_d = wf.best_d[pix];
    uint8_t mflag = wf.mirror_flag[pix];

    for (uint32_t k = 0; k < wave_k; ++k) {
        uint64_t pid = (uint64_t)k * npix + pix;
        float4 r4 = wf.result[pid];
        float falloff = wf.clarity_falloff[pid].w;
        float4 duv = wf.depth_uv[pid];
        float depth = duv.x;

        SLight res{{r4.x, r4.y, r4.z}, r4.w};
        float peak = res.peak();
        if (depth > 0.0f && peak > 64.0f) {
            res = res * compress_glint(peak);
        }
        res = res * falloff;

        rgb0 += res.rgb.x; rgb1 += res.rgb.y; rgb2 += res.rgb.z;
        nir  += res.nir;
        double l = 0.2126 * (double)res.rgb.x + 0.7152 * (double)res.rgb.y + 0.0722 * (double)res.rgb.z;
        lsum += l;
        lsq  += l * l;

        if (wf.lwir_sum) wf.lwir_sum[pix] += (double)lwir_radiance(depth > 0.0f ? duv.w : 270.0f);

        float4 pa = wf.p_albedo_part[pid];
        float4 pn = wf.p_normal_inst[pid];
        float4 pga = wf.p_guide_albedo[pid];
        float4 pgn = wf.p_guide_normal[pid];
        float4 pcd = wf.p_cam_dir_flags[pid];

        alb0 += pa.x; alb1 += pa.y; alb2 += pa.z;
        nrm0 += pn.x; nrm1 += pn.y; nrm2 += pn.z;
        ga0  += pga.x; ga1 += pga.y; ga2 += pga.z;
        gn0  += pgn.x; gn1 += pgn.y; gn2 += pgn.z;
        if (__float_as_uint(pcd.w) != 0u) mflag = 1u;

        float d_center = square(duv.y - 0.5f) + square(duv.z - 0.5f);
        if (d_center < best_d) {
            best_d = d_center;
            wf.out_depth[pix]   = depth;
            wf.out_part_id[pix] = __float_as_uint(pa.w);
            wf.out_inst_id[pix] = __float_as_uint(pn.w);
            float4 es = wf.ray_eye_strat[pid];
            wf.sel_eye[pix] = make_float3(es.x, es.y, es.z);
            wf.sel_dir[pix] = make_float3(pcd.x, pcd.y, pcd.z);
        }
    }

    wf.acc_rgb[pix * 3ULL + 0ULL] = rgb0;
    wf.acc_rgb[pix * 3ULL + 1ULL] = rgb1;
    wf.acc_rgb[pix * 3ULL + 2ULL] = rgb2;
    wf.acc_nir[pix] = nir;
    wf.acc_albedo[pix * 3ULL + 0ULL] = alb0;
    wf.acc_albedo[pix * 3ULL + 1ULL] = alb1;
    wf.acc_albedo[pix * 3ULL + 2ULL] = alb2;
    wf.acc_normal[pix * 3ULL + 0ULL] = nrm0;
    wf.acc_normal[pix * 3ULL + 1ULL] = nrm1;
    wf.acc_normal[pix * 3ULL + 2ULL] = nrm2;
    wf.acc_guide_albedo[pix * 3ULL + 0ULL] = ga0;
    wf.acc_guide_albedo[pix * 3ULL + 1ULL] = ga1;
    wf.acc_guide_albedo[pix * 3ULL + 2ULL] = ga2;
    wf.acc_guide_normal[pix * 3ULL + 0ULL] = gn0;
    wf.acc_guide_normal[pix * 3ULL + 1ULL] = gn1;
    wf.acc_guide_normal[pix * 3ULL + 2ULL] = gn2;
    wf.lum_sum[pix] = lsum;
    wf.lum_sq[pix]  = lsq;
    wf.best_d[pix]  = best_d;
    wf.mirror_flag[pix] = mflag;
}

/* Kernel 7: Finalize Per-Pixel Averages & RSE */
__global__ void wf_finalize_kernel(
    WavefrontBuffers wf,
    uint64_t         npix,
    uint32_t         spp,
    int32_t          has_clouds)
{
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i >= npix) return;
    float inv = 1.0f / (float)spp;

    wf.acc_rgb[i * 3ULL + 0ULL] *= inv;
    wf.acc_rgb[i * 3ULL + 1ULL] *= inv;
    wf.acc_rgb[i * 3ULL + 2ULL] *= inv;
    wf.acc_nir[i] *= inv;

    wf.acc_albedo[i * 3ULL + 0ULL] *= inv;
    wf.acc_albedo[i * 3ULL + 1ULL] *= inv;
    wf.acc_albedo[i * 3ULL + 2ULL] *= inv;

    SVec3 n{wf.acc_normal[i * 3ULL + 0ULL] * inv,
            wf.acc_normal[i * 3ULL + 1ULL] * inv,
            wf.acc_normal[i * 3ULL + 2ULL] * inv};
    n = length_sq(n) > 1e-8f ? normalize(n) : SVec3{0.0f, 0.0f, 0.0f};
    wf.acc_normal[i * 3ULL + 0ULL] = n.x;
    wf.acc_normal[i * 3ULL + 1ULL] = n.y;
    wf.acc_normal[i * 3ULL + 2ULL] = n.z;

    wf.acc_guide_albedo[i * 3ULL + 0ULL] *= inv;
    wf.acc_guide_albedo[i * 3ULL + 1ULL] *= inv;
    wf.acc_guide_albedo[i * 3ULL + 2ULL] *= inv;
    wf.acc_guide_normal[i * 3ULL + 0ULL] *= inv;
    wf.acc_guide_normal[i * 3ULL + 1ULL] *= inv;
    wf.acc_guide_normal[i * 3ULL + 2ULL] *= inv;

    if (has_clouds && wf.mirror_flag[i]) {
        wf.out_rse[i] = 1e30f;
    } else {
        double mean = wf.lum_sum[i] * (double)inv;
        double var = fmax(0.0, wf.lum_sq[i] * (double)inv - mean * mean);
        wf.out_rse[i] = (float)sqrt(var / (double)(spp > 1u ? spp - 1u : 1u));
    }
}

/* Kernel 8: Lightweight Cloud Guide Pass (1 call/pixel when has_clouds) */
__global__ __launch_bounds__(kWfBlockThreads, 4) void cloud_guide_kernel(
    WavefrontBuffers wf,
    uint64_t         npix,
    float            eye_offset)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= npix) return;

    float depth = wf.out_depth[idx];
    float end_d = depth > 0.0f ? (depth + eye_offset) : 1e30f;
    float3 e = wf.sel_eye[idx];
    float3 d = wf.sel_dir[idx];
    SVec3 ga{}, gn{};
    float op = 0.0f;
    c_sierra_sky().sky_cloud_guide({e.x, e.y, e.z}, {d.x, d.y, d.z}, end_d, ga, gn, op);

    wf.out_cloud_op[idx] = saturate(op);
    wf.acc_guide_albedo[idx * 3ULL + 0ULL] = wf.acc_guide_albedo[idx * 3ULL + 0ULL] * (1.0f - op) + ga.x;
    wf.acc_guide_albedo[idx * 3ULL + 1ULL] = wf.acc_guide_albedo[idx * 3ULL + 1ULL] * (1.0f - op) + ga.y;
    wf.acc_guide_albedo[idx * 3ULL + 2ULL] = wf.acc_guide_albedo[idx * 3ULL + 2ULL] * (1.0f - op) + ga.z;
    wf.acc_guide_normal[idx * 3ULL + 0ULL] = wf.acc_guide_normal[idx * 3ULL + 0ULL] * (1.0f - op) + gn.x;
    wf.acc_guide_normal[idx * 3ULL + 1ULL] = wf.acc_guide_normal[idx * 3ULL + 1ULL] * (1.0f - op) + gn.y;
    wf.acc_guide_normal[idx * 3ULL + 2ULL] = wf.acc_guide_normal[idx * 3ULL + 2ULL] * (1.0f - op) + gn.z;
    if (op > 0.01f) wf.out_rse[idx] = 1e30f;
}

/* Kernel 9: Exact GPU AgX Tone Map + Contrast + sRGB */
__global__ void tonemap_agx_kernel(
    uint64_t     n_pixels,
    const float* hdr_rgb,
    float        scale,
    float        contrast,
    float        grey,
    uint8_t*     out_rgb8)
{
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i >= n_pixels) return;
    SVec3 v{hdr_rgb[i * 3ULL + 0ULL], hdr_rgb[i * 3ULL + 1ULL], hdr_rgb[i * 3ULL + 2ULL]};
    if (contrast != 1.0f) {
        v = pow_v(vmax(v, SVec3(0.0f)) / grey, contrast) * grey;
    }
    SVec3 c = clamp(srgb(agx(v * scale)), 0.0f, 1.0f);
    out_rgb8[i * 3ULL + 0ULL] = (uint8_t)(c.x * 255.0f + 0.5f);
    out_rgb8[i * 3ULL + 1ULL] = (uint8_t)(c.y * 255.0f + 0.5f);
    out_rgb8[i * 3ULL + 2ULL] = (uint8_t)(c.z * 255.0f + 0.5f);
}

/* ============================================================================
 * 7. Resident Scene Handle & Wavefront Scratch Allocator
 * ============================================================================ */

struct SierraSceneGpu {
    GpuBvhNode*         d_bvh_nodes           = nullptr;
    int32_t             root_tlas_root        = -1;
    GpuTlasLeaf*        d_root_tlas_leaves    = nullptr;

    int32_t             macro_tlas_root       = -1;
    GpuTlasLeaf*        d_macro_tlas_leaves   = nullptr;

    int32_t             bg_tlas_root          = -1;
    GpuTlasLeaf*        d_bg_tlas_leaves      = nullptr;

    uint32_t*           d_child_bvh_indices   = nullptr;

    GpuTriLeaf*         d_tri_leaves          = nullptr;
    GpuTriMeta*         d_tri_meta            = nullptr;

    GpuFlatSeg*         d_flat_accel          = nullptr;
    GpuCurveMeta*       d_flat_meta           = nullptr;

    GpuRoundSeg*        d_round_accel         = nullptr;
    GpuCurveMeta*       d_round_meta          = nullptr;

    GpuProtoBvh*        d_protos              = nullptr;
    GpuInstanceXform*   d_root_xforms         = nullptr;
    GpuInstanceShade*   d_root_shades         = nullptr;
    GpuInstanceXform*   d_child_xforms        = nullptr;
    GpuInstanceShade*   d_child_shades        = nullptr;

    GpuGlassTri*        d_glass_tris          = nullptr;
    uint32_t            glass_tri_count       = 0u;
    int32_t             glass_fast_path       = 1;
    HostAabb            glass_bounds          = HostAabb::empty();

    GpuMeshDescDev*     d_meshes              = nullptr;
    float*              d_positions           = nullptr;
    float*              d_normals             = nullptr;
    float*              d_tangents            = nullptr;
    float*              d_uvs                 = nullptr;
    float*              d_attrs               = nullptr;
    float*              d_vertex_albedo       = nullptr;
    uint32_t*           d_tri_face_materials  = nullptr;
    uint16_t*           d_tri_face_parts      = nullptr;

    GpuCurveSetDescDev* d_curve_sets          = nullptr;
    float4*             d_curve_vertices      = nullptr;
    float*              d_curve_tints         = nullptr;
    float*              d_curve_v             = nullptr;
    uint32_t*           d_curve_indices       = nullptr;

    BigskySierraMaterial* d_materials         = nullptr;
    uint32_t              material_count      = 0u;
    uint32_t              scene_mat_count     = 0u;
    int32_t               has_thin_glass      = 0;
    int32_t               has_water           = 0;

    bool                  has_bvh             = false;
    int32_t               packed              = 0;
    GpuPackedView         tile{};
    std::vector<void*>    tile_buffers;
    uint64_t              vertex_count        = 0ULL;

    OptixAccel                     optix;
    bool                           optix_failed = false;
    uint2*                         d_flat_insts = nullptr;
    std::vector<OptixProtoRange>   optix_protos;
    std::vector<OptixPlacement>    optix_instances; /* these three are kept until the RT-core structures exist */
    std::vector<OptixPlacement>    optix_children;
    std::vector<uint2>             flat_insts;

    HostAabb root_bounds     = HostAabb::empty();
    HostAabb backdrop_bounds = HostAabb::empty();

    SSkyCloudResources sky_res;

    /* Extended realism state (causal weathering, cloud shadows, micro-materials) */
    BigskySierraUltraConfig  ultra_cfg{};
    bool                     has_ultra_cfg      = false;
    BigskyCausalFieldHeader  causal_hdr{};
    BigskyCausalCell*        d_causal_cells     = nullptr;
    bool                     causal_is_external = false;
    CloudShadowMap           cloud_shadow_map;
    uint64_t                 cloud_shadow_key   = 0ULL;
    SSkyCloudResources       ultra_shadow_clouds;
    uint64_t                 ultra_shadow_clouds_key = 0ULL;
    double                   tile_world_min[2]  = {0.0, 0.0};
    double                   tile_world_max[2]  = {0.0, 0.0};
    uint32_t                 tile_raster_count  = 0u;
    bool                     has_tile_bounds    = false;

    GpuEmitter* d_emitters     = nullptr;
    float*      d_emitter_cdf  = nullptr;
    uint32_t    emitter_count  = 0u;
    float       emitter_power  = 0.0f;
    std::vector<SLight>  texture_glow;      /* mean emission per baked texture */
    std::vector<int32_t> material_textures;

    /* ReSTIR history: the frame it came from and the caller's matrix that leads back to it */
    bool     has_previous_clip = false;
    double   previous_clip[16] = {};
    bool     history_valid     = false;
    uint32_t history_width     = 0u, history_height = 0u;
    double   history_anchor[3] = {};
    uint64_t history_sky       = 0ULL;

    WavefrontBuffers   wf{};
    std::vector<void*> wf_buffers;
    uint32_t*          h_counters = nullptr;

    double   last_bvh_ms     = 0.0;
    double   last_sky_ms     = 0.0;
    double   last_trace_ms   = 0.0;
    uint64_t last_total_rays = 0ULL;
    uint64_t vram_bytes      = 0ULL;

    std::mutex op_mutex;

    SierraSceneGpuView view() const {
        SierraSceneGpuView v{};
        v.bvh_nodes             = d_bvh_nodes;
        v.root_tlas_root        = root_tlas_root;
        v.root_tlas_leaves      = d_root_tlas_leaves;
        v.macro_tlas_root       = macro_tlas_root;
        v.macro_tlas_leaves     = d_macro_tlas_leaves;
        v.backdrop_tlas_root    = bg_tlas_root;
        v.backdrop_tlas_leaves  = d_bg_tlas_leaves;
        v.child_bvh_indices     = d_child_bvh_indices;
        v.tri_leaves            = d_tri_leaves;
        v.tri_meta              = d_tri_meta;
        v.flat_accel            = d_flat_accel;
        v.flat_meta             = d_flat_meta;
        v.round_accel           = d_round_accel;
        v.round_meta            = d_round_meta;
        v.protos                = d_protos;
        v.root_xforms           = d_root_xforms;
        v.root_shades           = d_root_shades;
        v.child_xforms          = d_child_xforms;
        v.child_shades          = d_child_shades;
        v.glass_tris            = d_glass_tris;
        v.glass_tri_count       = glass_tri_count;
        v.glass_fast_path       = glass_fast_path;
        for (int a = 0; a < 3; ++a) {
            v.glass_min[a] = glass_bounds.valid() ? (glass_bounds.mn[a] - 1e-3f) : 1e30f;
            v.glass_max[a] = glass_bounds.valid() ? (glass_bounds.mx[a] + 1e-3f) : -1e30f;
        }
        v.meshes                = d_meshes;
        v.positions             = d_positions;
        v.normals               = d_normals;
        v.tangents              = d_tangents;
        v.uvs                   = d_uvs;
        v.attrs                 = d_attrs;
        v.vertex_albedo         = d_vertex_albedo;
        v.tri_face_materials    = d_tri_face_materials;
        v.tri_face_parts        = d_tri_face_parts;
        v.curve_sets            = d_curve_sets;
        v.curve_vertices        = d_curve_vertices;
        v.curve_tints           = d_curve_tints;
        v.curve_v               = d_curve_v;
        v.curve_indices         = d_curve_indices;
        v.materials             = d_materials;
        v.material_count        = material_count;
        v.scene_mat_count       = scene_mat_count;
        v.has_thin_glass        = has_thin_glass;
        v.has_water             = has_water;
        v.flat_insts            = d_flat_insts;
        v.packed                = packed;
        v.tile                  = tile;
        return v;
    }

    /* What a frame needs beyond the buffers every frame has */
    struct WavefrontNeeds {
        uint64_t pixels = 0ULL;
        uint64_t paths  = 0ULL;
        bool     clouds = false;
        bool     dome   = false;  /* second light ray per path */
        bool     lwir   = false;
        bool     restir = false;
        bool     history = false; /* ReSTIR with the previous frame */
        bool     spectral = false;

        bool cover(const WavefrontNeeds& n) const {
            return n.pixels <= pixels && n.paths <= paths && clouds >= n.clouds && dome >= n.dome && lwir >= n.lwir
                && restir >= n.restir && history >= n.history && spectral >= n.spectral;
        }
    };

    bool ensure_wavefront(const WavefrontNeeds& needs) {
        if (wf.acc_rgb && capacity.cover(needs)) return true;
        free_wavefront();
        size_t np = (size_t)needs.pixels;
        size_t m  = (size_t)needs.paths;
        bool ok = true;
        auto get = [&](auto*& p, size_t count) {
            ok = ok && cudaMalloc(&p, count * sizeof(*p)) == cudaSuccess;
            if (p) wf_buffers.push_back(p);
        };
        for (float4** p : {&wf.ray_orig_skip, &wf.ray_dir_pdf, &wf.ray_eye_strat, &wf.weight, &wf.result, &wf.clarity_falloff,
                           &wf.depth_uv, &wf.p_albedo_part, &wf.p_normal_inst, &wf.p_guide_albedo, &wf.p_guide_normal,
                           &wf.p_cam_dir_flags}) get(*p, m);
        for (uint32_t** p : {&wf.pixel_idx, &wf.path_flags, &wf.active_q, &wf.next_q, &wf.hit_q, &wf.miss_q}) get(*p, m);
        get(wf.rng_state, m);
        get(wf.raw_hits, m);
        /* A path under water can ask for sun and sky light from the surface besides its own sun ray. */
        const uint32_t light_rays = needs.dome ? 3u : 1u;
        const uint32_t slots = needs.history ? kRestirSlots : kRestirNeighbors;
        wf.max_shadow = (uint32_t)((needs.restir ? std::max(light_rays, 2u * slots) : light_rays) * m);
        get(wf.shadow_q, wf.max_shadow);
        get(wf.shadow_vis, wf.max_shadow);
        get(wf.cloud_sun_q, needs.clouds ? light_rays * m : 1u);
        get(wf.air_exp_q, m);
        get(wf.air_vis, m);
        if (needs.dome) {
            for (float4** p : {&wf.dome_orig, &wf.dome_dir, &wf.dome_weight}) get(*p, m);
            for (uint32_t** p : {&wf.dome_flags, &wf.dome_q}) get(*p, m);
            get(wf.dome_rng, m);
            if (ok) ok = cudaMemset(wf.dome_flags, 0, m * sizeof(uint32_t)) == cudaSuccess;
        }
        if (has_water) {
            get(wf.water, m);
            get(wf.water_q, m);
            get(wf.water_orig, m);
            get(wf.water_dir, m);
            get(wf.water_hits, m);
            get(wf.water_pid_q, m);
        }
        if (needs.clouds) {
            wf.max_walk = (uint32_t)(needs.dome ? 2u * m : m);
            get(wf.walk_q, wf.max_walk);
            get(wf.walk_next_q, wf.max_walk);
        }
        if (needs.restir) {
            RestirBuffers& rs = wf.restir;
            get(rs.surfaces, m);
            get(rs.samples, m);
            get(rs.base, m);
            get(rs.neighbors, slots * m);
            get(rs.visible, m);
            get(rs.lights, emitter_count ? m : 1u);
            get(rs.chosen, emitter_count ? m : 1u);
            for (RestirSurface** p : {&rs.history_surfaces, &rs.next_surfaces}) get(*p, needs.history ? np : 1u);
            for (RestirSample** p : {&rs.history_samples, &rs.next_samples}) get(*p, needs.history ? np : 1u);
        }
        get(wf.counters, kCounters);
        get(wf.bin_offsets, kShadeBins);
        get(wf.total_rays, 1u);

        for (float** p : {&wf.acc_rgb, &wf.acc_albedo, &wf.acc_normal, &wf.acc_guide_albedo, &wf.acc_guide_normal}) get(*p, 3u * np);
        for (float** p : {&wf.acc_nir, &wf.out_depth, &wf.out_cloud_op, &wf.out_rse, &wf.best_d}) get(*p, np);
        for (uint32_t** p : {&wf.out_part_id, &wf.out_inst_id}) get(*p, np);
        for (double** p : {&wf.lum_sum, &wf.lum_sq}) get(*p, np);
        if (needs.lwir) get(wf.lwir_sum, np);
        if (needs.spectral) get(wf.acc_spectral, (size_t)kSpectralBands * np);
        wf.hero = -1;
        get(wf.mirror_flag, np);
        get(wf.sel_eye, np);
        get(wf.sel_dir, np);
        ok = ok && cudaMallocHost(&h_counters, kCounters * sizeof(uint32_t)) == cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            free_wavefront();
            return false;
        }
        wf.max_paths = (uint32_t)m;
        capacity = needs;
        return true;
    }

    WavefrontNeeds capacity;
    SpectralSky    spectral_sky;

    void free_wavefront() {
        for (void* p : wf_buffers) cudaFree(p);
        wf_buffers.clear();
        if (h_counters) { cudaFreeHost(h_counters); h_counters = nullptr; }
        wf = WavefrontBuffers{};
        capacity = {};
        history_valid = false;
    }

    ~SierraSceneGpu() {
        free_wavefront();
        sky_res.destroy();
        ultra_shadow_clouds.destroy();
        cloud_shadow_map.destroy();
        cudaFree(d_causal_cells);
        cudaFree(d_emitters);
        cudaFree(d_emitter_cdf);
        cudaFree(d_bvh_nodes);
        cudaFree(d_root_tlas_leaves);
        cudaFree(d_macro_tlas_leaves);
        cudaFree(d_bg_tlas_leaves);
        cudaFree(d_child_bvh_indices);
        cudaFree(d_tri_leaves);
        cudaFree(d_tri_meta);
        cudaFree(d_flat_accel);
        cudaFree(d_flat_meta);
        cudaFree(d_round_accel);
        cudaFree(d_round_meta);
        cudaFree(d_protos);
        cudaFree(d_root_xforms);
        cudaFree(d_root_shades);
        cudaFree(d_child_xforms);
        cudaFree(d_child_shades);
        cudaFree(d_glass_tris);
        cudaFree(d_meshes);
        cudaFree(d_positions);
        cudaFree(d_normals);
        cudaFree(d_tangents);
        cudaFree(d_uvs);
        cudaFree(d_attrs);
        cudaFree(d_vertex_albedo);
        cudaFree(d_tri_face_materials);
        cudaFree(d_tri_face_parts);
        cudaFree(d_curve_sets);
        cudaFree(d_curve_vertices);
        cudaFree(d_curve_tints);
        cudaFree(d_curve_v);
        cudaFree(d_curve_indices);
        cudaFree(d_materials);
        cudaFree(d_flat_insts);
        for (void* p : tile_buffers) cudaFree(p);
    }
};

std::mutex g_sierra_mutex;
std::mutex g_sierra_exec_mutex; /* guards __constant__ c_sierra_scene / c_sierra_sky */
std::unordered_map<uint64_t, SierraSceneGpu*> g_sierra_scenes;
std::atomic<uint64_t> g_next_sierra_handle{1000001ULL};
std::once_flag g_dir_albedo_once;

void ensure_gpu_globals_init() {
    std::call_once(g_dir_albedo_once, []() {
        SDirectionalAlbedo lut{};
        lut.build_host();
        cudaMemcpyToSymbol(c_sierra_dir_albedo, &lut, sizeof(SDirectionalAlbedo));
        /* Configure Ampere SMEM carveout = 100 KB for max blocks/SM on traversal kernels */
        cudaFuncSetAttribute(wf_intersect_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(wf_shadow_anyhit_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(wf_shadow_anyhit_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(wf_air_exp_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(wf_shadow_glass_fallback_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
}

template <class T>
bool gpu_alloc_copy(T*& dst, const T* src, size_t count, uint64_t& vram_acc) {
    dst = nullptr;
    if (count == 0u || !src) return true;
    size_t bytes = count * sizeof(T);
    if (cudaMalloc(&dst, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dst);
        dst = nullptr;
        return false;
    }
    vram_acc += (uint64_t)bytes;
    return true;
}

uint64_t hash_sky_params(const BigskySierraRenderParams& p) {
    uint64_t h = 0x51e44a5c1e770001ULL;
    auto mix_bytes = [&](const void* ptr, size_t len) {
        const uint8_t* b = (const uint8_t*)ptr;
        for (size_t i = 0; i < len; ++i) {
            h ^= (uint64_t)b[i];
            h *= 1099511628211ULL;
        }
    };
    mix_bytes(p.anchor, sizeof(p.anchor));
    mix_bytes(&p.sensor_altitude_m, sizeof(p.sensor_altitude_m));
    mix_bytes(&p.sun_elevation_deg, sizeof(p.sun_elevation_deg));
    mix_bytes(&p.sun_azimuth_deg, sizeof(p.sun_azimuth_deg));
    mix_bytes(&p.turbidity, sizeof(p.turbidity));
    mix_bytes(&p.sun_intensity, sizeof(p.sun_intensity));
    mix_bytes(&p.sky_intensity, sizeof(p.sky_intensity));
    mix_bytes(&p.haze_density, sizeof(p.haze_density));
    mix_bytes(&p.sun_angular_radius_deg, sizeof(p.sun_angular_radius_deg));
    uint32_t ortho_flag = p.flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC;
    mix_bytes(&ortho_flag, sizeof(ortho_flag));
    if (p.sensor_altitude_m > 0.0) { /* the sensor's table is made for its line of sight */
        SVec3d eye = normalize(SVec3d{p.cam_pos[0] - p.cam_look[0], p.cam_pos[1] - p.cam_look[1], p.cam_pos[2] - p.cam_look[2]});
        int32_t rounded[3] = {(int32_t)lround(1e5 * eye.x), (int32_t)lround(1e5 * eye.y), (int32_t)lround(1e5 * eye.z)};
        mix_bytes(rounded, sizeof(rounded));
    } else { /* the sky's reaches up to the camera's layer */
        int32_t layer = (int32_t)sqrt(fmax(0.0, p.cam_pos[2] - p.atmo.datum_z_m) / 20.0);
        mix_bytes(&layer, sizeof(layer));
    }
    mix_bytes(&p.atmo, sizeof(p.atmo));
    return h ? h : 1ULL;
}

static inline void host_mat4_mul(const float a[16], const float b[16], float out[16]) {
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out[r * 4 + c] = a[r * 4 + 0] * b[0 * 4 + c] + a[r * 4 + 1] * b[1 * 4 + c] +
                             a[r * 4 + 2] * b[2 * 4 + c] + a[r * 4 + 3] * b[3 * 4 + c];
}

static inline SVec3 host_mat4_pt(const float m[16], const float p[3]) {
    return {
        m[0] * p[0] + m[1] * p[1] + m[2]  * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6]  * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]
    };
}

static inline uint32_t host_resolve_mat(
    uint32_t local_id, uint32_t custom_off, uint32_t custom_cnt,
    uint32_t scene_cnt, uint32_t total_cnt)
{
    if (custom_cnt > 0u && local_id >= BIGSKY_SIERRA_BUILTIN_MAT_COUNT &&
        (local_id - BIGSKY_SIERRA_BUILTIN_MAT_COUNT) < custom_cnt) {
        uint32_t idx = custom_off + (local_id - BIGSKY_SIERRA_BUILTIN_MAT_COUNT);
        return idx < total_cnt ? idx : 0u;
    }
    return local_id < scene_cnt ? local_id : 0u;
}

/* ============================================================================
 * 8. Scene Upload
 * ============================================================================ */

/* Either export as per-mesh source arrays */
struct HostMesh {
    BigskyGpuTileMesh src;
    uint64_t          vert_start;
    uint64_t          tri_start;
};
struct HostCurves {
    BigskyGpuTileCurveSet src;
    uint64_t              vert_start;
    uint64_t              seg_start;
};
struct HostScene {
    std::vector<HostMesh>       meshes;
    std::vector<HostCurves>     curves;
    const BigskyGpuPrototype*   protos;
    const BigskyGpuInstance*    children;
    const BigskyGpuInstance*    roots;
    const BigskySierraMaterial* materials;
    uint32_t                    proto_count;
    uint32_t                    child_count;
    uint32_t                    root_count;
    uint32_t                    material_count;
    uint32_t                    scene_mat_count;
    uint64_t                    verts, tris, curve_verts, curve_segs;
    bool                        packed;
};

template <class F>
void host_parallel(size_t count, F&& body) {
    size_t threads = std::min<size_t>(count, std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<size_t> next{0u};
    auto work = [&]() {
        for (size_t i; (i = next.fetch_add(1u, std::memory_order_relaxed)) < count;) body(i);
    };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

/* Which local materials a mesh uses, and what they resolve to across its instances */
struct MaterialUse {
    uint32_t id;
    uint32_t count;
    bool     glass;
    bool     solid;
};
using MeshMaterials = std::vector<std::vector<MaterialUse>>;

MeshMaterials collect_mesh_materials(const HostScene& hs) {
    MeshMaterials uses(hs.meshes.size());
    host_parallel(hs.meshes.size(), [&](size_t mi) {
        const BigskyGpuTileMesh& m = hs.meshes[mi].src;
        auto& list = uses[mi];
        if (!m.face_materials) {
            if (m.tri_count) list.push_back({m.default_material, (uint32_t)m.tri_count, false, false});
            return;
        }
        size_t last = 0u;
        for (uint64_t t = 0; t < m.tri_count; ++t) {
            uint32_t id = m.face_materials[t];
            if (last >= list.size() || list[last].id != id) {
                for (last = 0u; last < list.size() && list[last].id != id;) ++last;
                if (last == list.size()) list.push_back({id, 0u, false, false});
            }
            ++list[last].count;
        }
    });
    return uses;
}

/* Finds glass and water, marks glass in `uses`, and lists the glass triangles in world space while there are few. */
void classify_materials(const HostScene& hs, MeshMaterials& uses, SierraSceneGpu* sc, std::vector<GpuGlassTri>& glass) {
    constexpr uint32_t kMaxFastGlassTris = 512u;
    bool overflow = false;

    /* True when the instance shows any glass. */
    auto visit = [&](uint32_t pi, const BigskyGpuInstance& root, const float xf[16], const BigskySierraInstanceState& st) {
        const BigskyGpuPrototype& gp = hs.protos[pi];
        bool any = false;
        for (uint32_t ci = gp.curve_start; ci < gp.curve_start + gp.curve_count; ++ci) {
            uint32_t id = st.material_override ? st.material_override : hs.curves[ci].src.material;
            if (hs.materials[host_resolve_mat(id, root.custom_mat_offset, root.custom_mat_count, hs.scene_mat_count,
                                              hs.material_count)].mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) sc->has_water = 1;
        }
        for (uint32_t mi = gp.mesh_start; mi < gp.mesh_start + gp.mesh_count; ++mi) {
            const BigskyGpuTileMesh& m = hs.meshes[mi].src;
            for (MaterialUse& use : uses[mi]) {
                uint32_t gid = host_resolve_mat(st.material_override ? st.material_override : use.id, root.custom_mat_offset,
                                                root.custom_mat_count, hs.scene_mat_count, hs.material_count);
                const BigskySierraMaterial& mat = hs.materials[gid];
                if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) sc->has_water = 1;
                if (mat.mat_class != BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) {
                    use.solid = true;
                    continue;
                }
                any = use.glass = true;
                sc->has_thin_glass = 1;
                overflow |= glass.size() + use.count > kMaxFastGlassTris;
                if (overflow) continue;
                for (uint64_t t = 0; t < m.tri_count; ++t) {
                    if ((m.face_materials ? m.face_materials[t] : m.default_material) != use.id) continue;
                    SVec3 p0 = host_mat4_pt(xf, m.positions + m.indices[t * 3ULL + 0ULL] * 3ULL);
                    SVec3 p1 = host_mat4_pt(xf, m.positions + m.indices[t * 3ULL + 1ULL] * 3ULL);
                    SVec3 p2 = host_mat4_pt(xf, m.positions + m.indices[t * 3ULL + 2ULL] * 3ULL);
                    SVec3 tint{st.tint_scale[0], st.tint_scale[1], st.tint_scale[2]};
                    SVec3 tr_rgb = clamp(spectrum12_to_linear_srgb(mat.transmittance) * tint, 0.0f, 1.0f);
                    GpuGlassTri gt{};
                    gt.v0_ior     = make_float4(p0.x, p0.y, p0.z, mat.ior);
                    gt.e1_nir     = make_float4(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z, saturate(mat.transmittance[10]));
                    gt.e2_pad     = make_float4(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z, 0.0f);
                    gt.tr_rgb_pad = make_float4(tr_rgb.x, tr_rgb.y, tr_rgb.z, 0.0f);
                    glass.push_back(gt);
                    sc->glass_bounds.expand_pt(p0.x, p0.y, p0.z);
                    sc->glass_bounds.expand_pt(p1.x, p1.y, p1.z);
                    sc->glass_bounds.expand_pt(p2.x, p2.y, p2.z);
                }
            }
        }
        return any;
    };

    /* Roots that agree on prototype, library and override show the same materials: visit one of them,
     * and the others only while their glass is still being listed. */
    std::unordered_map<std::string, bool> seen;
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) {
        const BigskyGpuInstance& r = hs.roots[ri];
        const uint32_t key_words[4] = {r.proto_idx, r.custom_mat_offset, r.custom_mat_count, r.state.material_override};
        std::string key(reinterpret_cast<const char*>(key_words), sizeof(key_words));
        auto it = seen.find(key);
        if (it != seen.end() && (!it->second || overflow)) continue;
        bool any = visit(r.proto_idx, r, r.xf, r.state);
        const BigskyGpuPrototype& gp = hs.protos[r.proto_idx];
        for (uint32_t ci = gp.child_inst_start; ci < gp.child_inst_start + gp.child_inst_count; ++ci) {
            const BigskyGpuInstance& c = hs.children[ci];
            float xf[16];
            host_mat4_mul(r.xf, c.xf, xf);
            BigskySierraInstanceState st = r.state;
            if (c.state.material_override) st.material_override = c.state.material_override;
            for (int a = 0; a < 3; ++a) st.tint_scale[a] *= c.state.tint_scale[a];
            any |= visit(c.proto_idx, r, xf, st);
        }
        seen[key] = any;
    }
    /* Shadow rays of the fast path skip marked triangles, so none of them may be solid elsewhere. */
    for (const auto& list : uses)
        for (const MaterialUse& use : list) overflow |= use.glass && use.solid;
    if (overflow) glass.clear();
    sc->glass_fast_path = overflow ? 0 : 1;
    sc->glass_tri_count = (uint32_t)glass.size();
}

GpuTriLeaf make_tri_leaf(const HostScene& hs, const HostMesh& hm, const std::vector<MaterialUse>& uses, uint64_t t) {
    const BigskyGpuTileMesh& m = hm.src;
    uint32_t mat = m.face_materials ? m.face_materials[t] : m.default_material;
    uint32_t flags = 0u;
    for (const MaterialUse& use : uses)
        if (use.glass && use.id == mat) flags = 0x80000000u;
    if (hs.packed) flags |= ((m.face_parts ? (uint32_t)m.face_parts[t] : m.default_part) << 20) | mat;
    const uint32_t* i = m.indices + t * 3ULL;
    return {(uint32_t)hm.vert_start + i[0], (uint32_t)hm.vert_start + i[1], (uint32_t)hm.vert_start + i[2], flags};
}

/* Primitives of one prototype, in BVH leaf order when a BVH was asked for */
struct ProtoBuildOut {
    std::vector<GpuBvhNode>   tri_nodes;
    std::vector<GpuTriLeaf>   tri_leaves;
    std::vector<GpuTriMeta>   tri_meta;
    int32_t                   tri_root = -1;

    std::vector<GpuBvhNode>   flat_nodes;
    std::vector<GpuFlatSeg>   flat_accel;
    std::vector<GpuCurveMeta> flat_meta;
    int32_t                   flat_root = -1;

    std::vector<GpuBvhNode>   round_nodes;
    std::vector<GpuRoundSeg>  round_accel;
    std::vector<GpuCurveMeta> round_meta;
    int32_t                   round_root = -1;

    HostAabb tri_bounds   = HostAabb::empty();
    HostAabb flat_bounds  = HostAabb::empty();
    HostAabb round_bounds = HostAabb::empty();
    HostAabb bounds       = HostAabb::empty();
};

SahPrim make_sah_prim(const HostAabb& box, uint32_t idx) {
    SahPrim sp{};
    sp.box = box;
    for (int a = 0; a < 3; ++a) sp.c[a] = 0.5f * (box.mn[a] + box.mx[a]);
    sp.orig_idx = idx;
    return sp;
}

/* Builds the BVH over `prims` and reorders the primitives to match its leaves. */
template <class Accel, class Meta>
int32_t build_blas(std::vector<SahPrim>& prims, std::vector<Accel>& accel, std::vector<Meta>& meta,
                   std::vector<GpuBvhNode>& nodes, int max_depth, int sah_depth, int parallel_depth)
{
    BvhBuilder builder{&nodes, &prims, 0u, 4, max_depth, sah_depth};
    HostAabb box;
    int32_t root = builder.build(0u, (uint32_t)prims.size(), box, parallel_depth);
    std::vector<Accel> sorted_accel;
    std::vector<Meta> sorted_meta;
    sorted_accel.reserve(prims.size());
    sorted_meta.reserve(prims.size());
    for (const SahPrim& sp : prims) {
        sorted_accel.push_back(accel[sp.orig_idx]);
        if (!meta.empty()) sorted_meta.push_back(meta[sp.orig_idx]);
    }
    accel.swap(sorted_accel);
    meta.swap(sorted_meta);
    return root;
}

void build_prototype(const HostScene& hs, const MeshMaterials& uses, uint32_t pi, bool with_bvh, ProtoBuildOut& po) {
    const BigskyGpuPrototype& gp = hs.protos[pi];
    std::vector<SahPrim> prims;
    for (uint32_t mi = gp.mesh_start; mi < gp.mesh_start + gp.mesh_count; ++mi) {
        const HostMesh& hm = hs.meshes[mi];
        const BigskyGpuTileMesh& m = hm.src;
        if (!with_bvh) {
            if (m.tri_count)
                for (uint64_t v = 0; v < m.vert_count; ++v)
                    po.tri_bounds.expand_pt(m.positions[v * 3ULL], m.positions[v * 3ULL + 1ULL], m.positions[v * 3ULL + 2ULL]);
            continue;
        }
        prims.reserve(prims.size() + (size_t)m.tri_count);
        po.tri_leaves.reserve(po.tri_leaves.size() + (size_t)m.tri_count);
        for (uint64_t t = 0; t < m.tri_count; ++t) {
            HostAabb box = HostAabb::empty();
            for (int k = 0; k < 3; ++k) {
                const float* p = m.positions + m.indices[t * 3ULL + k] * 3ULL;
                box.expand_pt(p[0], p[1], p[2]);
            }
            prims.push_back(make_sah_prim(box, (uint32_t)po.tri_leaves.size()));
            po.tri_bounds.expand(box);
            po.tri_leaves.push_back(make_tri_leaf(hs, hm, uses[mi], t));
            if (!hs.packed) po.tri_meta.push_back({mi, (uint32_t)t});
        }
    }
    if (!prims.empty()) {
        int par_d = prims.size() >= 65536u ? 4 : (prims.size() >= 16384u ? 2 : 0);
        po.tri_root = build_blas(prims, po.tri_leaves, po.tri_meta, po.tri_nodes, 30, 22, par_d);
    }

    std::vector<SahPrim> flat_prims, round_prims;
    for (uint32_t ci = gp.curve_start; ci < gp.curve_start + gp.curve_count; ++ci) {
        const BigskyGpuTileCurveSet& cs = hs.curves[ci].src;
        for (uint64_t si = 0; si < cs.seg_count; ++si) {
            const float* p = cs.vertices + (uint64_t)cs.indices[si] * 4ULL;
            HostAabb box = HostAabb::empty();
            auto expand = [&](float4 c) {
                float r = fabsf(c.w);
                box.expand_pt(c.x - r, c.y - r, c.z - r);
                box.expand_pt(c.x + r, c.y + r, c.z + r);
            };
            if (cs.curve_type == BIGSKY_SIERRA_CURVE_FLAT_LINEAR) {
                GpuFlatSeg fs{};
                fs.p0 = make_float4(p[0], p[1], p[2], p[3]);
                fs.p1 = make_float4(p[4], p[5], p[6], p[7]);
                expand(fs.p0);
                expand(fs.p1);
                po.flat_bounds.expand(box);
                if (with_bvh) flat_prims.push_back(make_sah_prim(box, (uint32_t)po.flat_accel.size()));
                po.flat_accel.push_back(fs);
                po.flat_meta.push_back({ci, (uint32_t)si});
            } else {
                auto comb = [&](int a, float wa, int b, float wb, int c, float wc) -> float4 {
                    const float *pa = p + a * 4, *pb = p + b * 4, *pc = p + c * 4;
                    return make_float4(pa[0] * wa + pb[0] * wb + pc[0] * wc, pa[1] * wa + pb[1] * wb + pc[1] * wc,
                                       pa[2] * wa + pb[2] * wb + pc[2] * wc, pa[3] * wa + pb[3] * wb + pc[3] * wc);
                };
                GpuRoundSeg rs{};
                rs.b0 = comb(0, 1.0f / 6.0f, 1, 4.0f / 6.0f, 2, 1.0f / 6.0f);
                rs.b1 = comb(1, 4.0f / 6.0f, 2, 2.0f / 6.0f, 0, 0.0f);
                rs.b2 = comb(1, 2.0f / 6.0f, 2, 4.0f / 6.0f, 0, 0.0f);
                rs.b3 = comb(1, 1.0f / 6.0f, 2, 4.0f / 6.0f, 3, 1.0f / 6.0f);
                expand(rs.b0);
                expand(rs.b1);
                expand(rs.b2);
                expand(rs.b3);
                po.round_bounds.expand(box);
                if (with_bvh) round_prims.push_back(make_sah_prim(box, (uint32_t)po.round_accel.size()));
                po.round_accel.push_back(rs);
                po.round_meta.push_back({ci, (uint32_t)si});
            }
        }
    }
    if (!flat_prims.empty())
        po.flat_root = build_blas(flat_prims, po.flat_accel, po.flat_meta, po.flat_nodes, 24, 18, 0);
    if (!round_prims.empty())
        po.round_root = build_blas(round_prims, po.round_accel, po.round_meta, po.round_nodes, 24, 18, 0);
    po.bounds.expand(po.tri_bounds);
    po.bounds.expand(po.flat_bounds);
    po.bounds.expand(po.round_bounds);
}

/* Lists the scene's placements for the RT cores. Children flattened into the top structure trace up to a tenth
 * faster than nested ones, but each of their placements takes 0.3 KB of device memory during the build. A forest
 * has 50 million. */
void place_for_optix(const HostScene& hs, SierraSceneGpu* sc) {
    constexpr uint64_t kMaxFlattened = 1000000u;
    auto add = [](std::vector<OptixPlacement>& out, const float* xf, uint32_t proto) {
        OptixPlacement& p = out.emplace_back();
        memcpy(p.xf, xf, sizeof(p.xf));
        p.proto = proto;
    };
    uint64_t flattened = hs.root_count;
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) flattened += hs.protos[hs.roots[ri].proto_idx].child_inst_count;
    const bool nested = flattened > kMaxFlattened;
    if (nested) {
        for (uint32_t ci = 0; ci < hs.child_count; ++ci) add(sc->optix_children, hs.children[ci].xf, hs.children[ci].proto_idx);
        for (uint32_t pi = 0; pi < hs.proto_count; ++pi) {
            sc->optix_protos[pi].child_start = hs.protos[pi].child_inst_start;
            sc->optix_protos[pi].child_count = hs.protos[pi].child_inst_count;
        }
    }
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) {
        const BigskyGpuInstance& r = hs.roots[ri];
        const BigskyGpuPrototype& gp = hs.protos[r.proto_idx];
        auto add_top = [&](const float* xf, uint32_t proto, uint32_t child) {
            const OptixProtoRange& range = sc->optix_protos[proto];
            if (range.tri_count + range.flat_count + range.round_count + range.child_count == 0u) return;
            add(sc->optix_instances, xf, proto);
            sc->flat_insts.push_back(make_uint2(ri, child));
        };
        add_top(r.xf, r.proto_idx, 0xffffffffu);
        for (uint32_t ci = gp.child_inst_start; !nested && ci < gp.child_inst_start + gp.child_inst_count; ++ci) {
            float xf[16];
            host_mat4_mul(r.xf, hs.children[ci].xf, xf);
            add_top(xf, hs.children[ci].proto_idx, ci);
        }
    }
}

/* Everything both upload paths share: materials, primitives, the BVH2 (unless `with_bvh` is off, when only
 * the RT cores will trace the scene), instances and curves. Packed scenes without a BVH stream their triangles later. */
bool upload_common(const HostScene& hs, const MeshMaterials& uses, const std::vector<GpuGlassTri>& h_glass_tris,
                   bool with_bvh, SierraSceneGpu* sc)
{
    const uint32_t n_protos = hs.proto_count;
    std::vector<ProtoBuildOut> pouts(n_protos);
    host_parallel(n_protos, [&](size_t pi) { build_prototype(hs, uses, (uint32_t)pi, with_bvh, pouts[pi]); });

    /* Merge all BLASes & TLASes into ONE unified GPU BVH2 node array */
    std::vector<GpuProtoBvh>  h_protos(n_protos);
    std::vector<HostAabb>     proto_bounds(n_protos);
    std::vector<GpuBvhNode>   h_bvh_nodes;
    std::vector<GpuTriLeaf>   h_tri_leaves;
    std::vector<GpuTriMeta>   h_tri_meta;
    std::vector<GpuFlatSeg>   h_flat_accel;
    std::vector<GpuCurveMeta> h_flat_meta;
    std::vector<GpuRoundSeg>  h_round_accel;
    std::vector<GpuCurveMeta> h_round_meta;

    auto merge_bvh = [](std::vector<GpuBvhNode>& dst_nodes, const std::vector<GpuBvhNode>& src_nodes,
                        int32_t src_root, uint32_t leaf_offset) -> int32_t {
        if (src_root < 0 || src_nodes.empty()) return -1;
        int32_t node_offset = (int32_t)dst_nodes.size();
        for (GpuBvhNode n : src_nodes) {
            if (n.left_count > 0u) n.left = ~(int32_t)((uint32_t)(~n.left) + leaf_offset);
            else if (n.left >= 0)  n.left += node_offset;
            if (n.right_count > 0u) n.right = ~(int32_t)((uint32_t)(~n.right) + leaf_offset);
            else if (n.right >= 0)  n.right += node_offset;
            dst_nodes.push_back(n);
        }
        return src_root + node_offset;
    };
    size_t total_nodes = 0u;
    for (const auto& po : pouts) total_nodes += po.tri_nodes.size() + po.flat_nodes.size() + po.round_nodes.size();
    h_bvh_nodes.reserve(total_nodes + 2u * (hs.child_count + hs.root_count) * (with_bvh ? 1u : 0u));
    if (with_bvh) h_tri_leaves.reserve(hs.tris);

    sc->optix_protos.resize(n_protos);
    uint32_t tri_start = 0u;
    for (uint32_t pi = 0; pi < n_protos; ++pi) {
        ProtoBuildOut& po = pouts[pi];
        const BigskyGpuPrototype& gp = hs.protos[pi];
        GpuProtoBvh pb{};
        pb.tri_root   = merge_bvh(h_bvh_nodes, po.tri_nodes,   po.tri_root,   (uint32_t)h_tri_leaves.size());
        pb.flat_root  = merge_bvh(h_bvh_nodes, po.flat_nodes,  po.flat_root,  (uint32_t)h_flat_accel.size());
        pb.round_root = merge_bvh(h_bvh_nodes, po.round_nodes, po.round_root, (uint32_t)h_round_accel.size());
        pb.child_root = -1;
        OptixProtoRange& range = sc->optix_protos[pi];
        range.tri_start = tri_start;
        for (uint32_t mi = gp.mesh_start; mi < gp.mesh_start + gp.mesh_count; ++mi) {
            range.tri_count += (uint32_t)hs.meshes[mi].src.tri_count;
            for (const MaterialUse& use : uses[mi]) range.maybe_glass |= use.glass;
        }
        tri_start += range.tri_count;
        range.flat_start = (uint32_t)h_flat_accel.size();
        range.flat_count = (uint32_t)po.flat_accel.size();
        range.round_start = (uint32_t)h_round_accel.size();
        range.round_count = (uint32_t)po.round_accel.size();
        h_tri_leaves.insert(h_tri_leaves.end(), po.tri_leaves.begin(), po.tri_leaves.end());
        h_tri_meta.insert(h_tri_meta.end(), po.tri_meta.begin(), po.tri_meta.end());
        h_flat_accel.insert(h_flat_accel.end(), po.flat_accel.begin(), po.flat_accel.end());
        h_flat_meta.insert(h_flat_meta.end(), po.flat_meta.begin(), po.flat_meta.end());
        h_round_accel.insert(h_round_accel.end(), po.round_accel.begin(), po.round_accel.end());
        h_round_meta.insert(h_round_meta.end(), po.round_meta.begin(), po.round_meta.end());
        std::vector<GpuBvhNode>().swap(po.tri_nodes);
        std::vector<GpuTriLeaf>().swap(po.tri_leaves);
        proto_bounds[pi] = po.bounds;
        h_protos[pi] = pb;
    }

    /* Build Local Child BVHs per Prototype (preserves tight local foliage/branch hierarchies!) */
    std::vector<uint32_t> h_child_indices;
    std::vector<HostAabb> proto_child_bounds(n_protos, HostAabb::empty());
    for (uint32_t pi = 0; pi < n_protos; ++pi) {
        const BigskyGpuPrototype& gp = hs.protos[pi];
        std::vector<SahPrim> csprims;
        for (uint32_t ci = gp.child_inst_start; ci < gp.child_inst_start + gp.child_inst_count; ++ci) {
            const HostAabb& cpb = pouts[hs.children[ci].proto_idx].bounds;
            if (!cpb.valid()) continue;
            HostAabb box = cpb.transformed(hs.children[ci].xf);
            proto_child_bounds[pi].expand(box);
            if (with_bvh) csprims.push_back(make_sah_prim(box, ci));
        }
        proto_bounds[pi].expand(proto_child_bounds[pi]);
        if (csprims.empty()) continue;
        BvhBuilder builder{&h_bvh_nodes, &csprims, (uint32_t)h_child_indices.size(), 1, 22, 14};
        HostAabb cbox;
        h_protos[pi].child_root = builder.build(0u, (uint32_t)csprims.size(), cbox, 0);
        for (const SahPrim& sp : csprims) h_child_indices.push_back(sp.orig_idx);
    }

    /* Build Top-Level World TLAS with Zero-Copy Spatial Subtree Chunking on Giant Root Protos */
    std::vector<uint32_t> root_proto_usage(n_protos, 0u);
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) root_proto_usage[hs.roots[ri].proto_idx]++;

    auto collect_bvh_chunks = [&](int32_t root_node, int max_depth, const HostAabb& root_box,
                                  std::vector<std::pair<int32_t, HostAabb>>& out) {
        auto rec = [&](auto&& self, int32_t nidx, const HostAabb& box, int depth) -> void {
            const GpuBvhNode& n = h_bvh_nodes[nidx];
            if (depth >= max_depth || n.left_count > 0u || n.left < 0 || n.right_count > 0u || n.right < 0) {
                out.push_back({nidx, box});
                return;
            }
            HostAabb lb{{n.l_min[0], n.l_min[1], n.l_min[2]}, {n.l_max[0], n.l_max[1], n.l_max[2]}};
            HostAabb rb{{n.r_min[0], n.r_min[1], n.r_min[2]}, {n.r_max[0], n.r_max[1], n.r_max[2]}};
            self(self, n.left, lb, depth + 1);
            self(self, n.right, rb, depth + 1);
        };
        rec(rec, root_node, root_box, 0);
    };

    std::vector<SahPrim>     root_sprims, macro_sprims, bg_sprims;
    std::vector<GpuTlasLeaf> raw_root_leaves, raw_macro_leaves, raw_bg_leaves;
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) {
        const BigskyGpuInstance& rinst = hs.roots[ri];
        uint32_t pi = rinst.proto_idx;
        const GpuProtoBvh& pb = h_protos[pi];
        const ProtoBuildOut& po = pouts[pi];
        const BigskyGpuPrototype& gp = hs.protos[pi];
        if (!proto_bounds[pi].valid()) continue;

        auto push_leaf = [&](const HostAabb& wbox, uint32_t packed_root, bool to_macro) {
            if (!wbox.valid()) return;
            (rinst.is_backdrop ? sc->backdrop_bounds : sc->root_bounds).expand(wbox);
            if (!with_bvh) return;
            auto& sprims = rinst.is_backdrop ? bg_sprims : (to_macro ? macro_sprims : root_sprims);
            auto& raw_lf = rinst.is_backdrop ? raw_bg_leaves : (to_macro ? raw_macro_leaves : raw_root_leaves);
            sprims.push_back(make_sah_prim(wbox, (uint32_t)raw_lf.size()));
            raw_lf.push_back({ri, packed_root});
        };

        uint32_t tri_count = sc->optix_protos[pi].tri_count;
        bool split_root = with_bvh && (tri_count >= 16384u || gp.child_inst_count >= 2048u) && root_proto_usage[pi] <= 4u;
        if (split_root) {
            std::vector<std::pair<int32_t, HostAabb>> chunks;
            if (pb.tri_root >= 0) {
                collect_bvh_chunks(pb.tri_root, 4, po.tri_bounds, chunks);
                for (const auto& ch : chunks)
                    push_leaf(ch.second.transformed(rinst.xf), (1u << 29) | (uint32_t)ch.first, tri_count >= 200000u);
            }
            if (pb.child_root >= 0) {
                chunks.clear();
                collect_bvh_chunks(pb.child_root, gp.child_inst_count >= 2048u ? 3 : 0, proto_child_bounds[pi], chunks);
                for (const auto& ch : chunks)
                    push_leaf(ch.second.transformed(rinst.xf), (4u << 29) | (uint32_t)ch.first, false);
            }
            if (pb.flat_root >= 0)
                push_leaf(po.flat_bounds.transformed(rinst.xf), (2u << 29) | (uint32_t)pb.flat_root, false);
            if (pb.round_root >= 0)
                push_leaf(po.round_bounds.transformed(rinst.xf), (3u << 29) | (uint32_t)pb.round_root, false);
        } else {
            push_leaf(proto_bounds[pi].transformed(rinst.xf), 0u, false);
        }
    }

    auto build_tlas = [&](std::vector<SahPrim>& prims, const std::vector<GpuTlasLeaf>& raw, int32_t& root) {
        std::vector<GpuTlasLeaf> leaves;
        if (prims.empty()) return leaves;
        BvhBuilder builder{&h_bvh_nodes, &prims, 0u, 1, 22, 14};
        HostAabb box;
        root = builder.build(0u, (uint32_t)prims.size(), box, 0);
        for (const SahPrim& sp : prims) leaves.push_back(raw[sp.orig_idx]);
        return leaves;
    };
    std::vector<GpuTlasLeaf> h_root_leaves  = build_tlas(root_sprims, raw_root_leaves, sc->root_tlas_root);
    std::vector<GpuTlasLeaf> h_macro_leaves = build_tlas(macro_sprims, raw_macro_leaves, sc->macro_tlas_root);
    std::vector<GpuTlasLeaf> h_bg_leaves    = build_tlas(bg_sprims, raw_bg_leaves, sc->bg_tlas_root);

    auto split_instances = [](const BigskyGpuInstance* src, uint32_t n, std::vector<GpuInstanceXform>& xforms,
                              std::vector<GpuInstanceShade>& shades, bool want_xforms) {
        shades.resize(n);
        if (want_xforms) xforms.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            const BigskyGpuInstance& gi = src[i];
            if (want_xforms) {
                const float* m = gi.inv_xf;
                xforms[i] = {make_float4(m[0], m[1], m[2], m[3]), make_float4(m[4], m[5], m[6], m[7]),
                             make_float4(m[8], m[9], m[10], m[11]), gi.proto_idx, 0u, 0u, 0u};
            }
            memcpy(shades[i].xf, gi.xf, 12u * sizeof(float));
            shades[i].custom_mat_offset = gi.custom_mat_offset;
            shades[i].custom_mat_count = gi.custom_mat_count;
            shades[i].is_backdrop = gi.is_backdrop;
            shades[i].proto_idx = gi.proto_idx;
            shades[i].state = gi.state;
        }
    };
    std::vector<GpuInstanceXform> h_rxforms, h_cxforms;
    std::vector<GpuInstanceShade> h_rshades, h_cshades;
    split_instances(hs.roots, hs.root_count, h_rxforms, h_rshades, with_bvh);
    split_instances(hs.children, hs.child_count, h_cxforms, h_cshades, with_bvh);

    place_for_optix(hs, sc);

    /* Curves */
    bool any_ctints = false, any_cv = false;
    std::vector<GpuCurveSetDescDev> h_csets;
    std::vector<float4> h_cverts(hs.curve_verts);
    std::vector<uint32_t> h_cindices(hs.curve_segs);
    for (const HostCurves& hc : hs.curves) {
        const BigskyGpuTileCurveSet& c = hc.src;
        any_ctints |= (c.tints != nullptr);
        any_cv     |= (c.v != nullptr);
        h_csets.push_back({hc.vert_start, hc.seg_start, c.material, c.part, c.curve_type,
                           (c.tints ? 1u : 0u) | (c.v ? 2u : 0u), c.event_field_idx, 0u});
        std::copy_n(reinterpret_cast<const float4*>(c.vertices), c.vert_count, h_cverts.data() + hc.vert_start);
        std::copy_n(c.indices, c.seg_count, h_cindices.data() + hc.seg_start);
    }
    std::vector<float> h_ctints(any_ctints ? hs.curve_verts : 0u), h_cv(any_cv ? hs.curve_verts : 0u);
    for (const HostCurves& hc : hs.curves) {
        if (hc.src.tints) std::copy_n(hc.src.tints, hc.src.vert_count, h_ctints.data() + hc.vert_start);
        if (hc.src.v) std::copy_n(hc.src.v, hc.src.vert_count, h_cv.data() + hc.vert_start);
    }

    sc->material_count = hs.material_count;
    sc->scene_mat_count = hs.scene_mat_count;
    sc->vertex_count = hs.verts;
    sc->has_bvh = with_bvh;

    uint64_t& vram = sc->vram_bytes;
    bool ok = true;
    ok &= gpu_alloc_copy(sc->d_bvh_nodes, h_bvh_nodes.data(), h_bvh_nodes.size(), vram);
    ok &= gpu_alloc_copy(sc->d_root_tlas_leaves, h_root_leaves.data(), h_root_leaves.size(), vram);
    ok &= gpu_alloc_copy(sc->d_macro_tlas_leaves, h_macro_leaves.data(), h_macro_leaves.size(), vram);
    ok &= gpu_alloc_copy(sc->d_bg_tlas_leaves, h_bg_leaves.data(), h_bg_leaves.size(), vram);
    ok &= gpu_alloc_copy(sc->d_child_bvh_indices, h_child_indices.data(), h_child_indices.size(), vram);
    ok &= gpu_alloc_copy(sc->d_tri_leaves, h_tri_leaves.data(), h_tri_leaves.size(), vram);
    ok &= gpu_alloc_copy(sc->d_tri_meta, h_tri_meta.data(), h_tri_meta.size(), vram);
    ok &= gpu_alloc_copy(sc->d_flat_accel, h_flat_accel.data(), h_flat_accel.size(), vram);
    ok &= gpu_alloc_copy(sc->d_flat_meta, h_flat_meta.data(), h_flat_meta.size(), vram);
    ok &= gpu_alloc_copy(sc->d_round_accel, h_round_accel.data(), h_round_accel.size(), vram);
    ok &= gpu_alloc_copy(sc->d_round_meta, h_round_meta.data(), h_round_meta.size(), vram);
    ok &= gpu_alloc_copy(sc->d_protos, h_protos.data(), h_protos.size(), vram);
    ok &= gpu_alloc_copy(sc->d_root_xforms, h_rxforms.data(), h_rxforms.size(), vram);
    ok &= gpu_alloc_copy(sc->d_root_shades, h_rshades.data(), h_rshades.size(), vram);
    ok &= gpu_alloc_copy(sc->d_child_xforms, h_cxforms.data(), h_cxforms.size(), vram);
    ok &= gpu_alloc_copy(sc->d_child_shades, h_cshades.data(), h_cshades.size(), vram);
    ok &= gpu_alloc_copy(sc->d_glass_tris, h_glass_tris.data(), h_glass_tris.size(), vram);
    ok &= gpu_alloc_copy(sc->d_curve_sets, h_csets.data(), h_csets.size(), vram);
    ok &= gpu_alloc_copy(sc->d_curve_vertices, h_cverts.data(), h_cverts.size(), vram);
    ok &= gpu_alloc_copy(sc->d_curve_tints, h_ctints.data(), h_ctints.size(), vram);
    ok &= gpu_alloc_copy(sc->d_curve_v, h_cv.data(), h_cv.size(), vram);
    ok &= gpu_alloc_copy(sc->d_curve_indices, h_cindices.data(), h_cindices.size(), vram);

    if (getenv("CUDA_SIERRA_PROFILE") != nullptr) {
        printf("  [BVH unified] tlas=%zu macro=%zu total_nodes=%zu (%.2f MiB) glass_fast=%d glass_tris=%u\n",
               h_root_leaves.size(), h_macro_leaves.size(), h_bvh_nodes.size(),
               (double)(h_bvh_nodes.size() * sizeof(GpuBvhNode)) / (1024.0 * 1024.0),
               sc->glass_fast_path, sc->glass_tri_count);
    }
    return ok;
}

__global__ void pack_directions_kernel(const float* in, uint32_t n, uint32_t* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i * 3ULL], y = in[i * 3ULL + 1ULL], z = in[i * 3ULL + 2ULL];
    float sum = fabsf(x) + fabsf(y) + fabsf(z);
    if (!(sum > 1e-20f)) {
        out[i] = kZeroDirection;
        return;
    }
    x /= sum;
    y /= sum;
    if (z < 0.0f) {
        float fx = (1.0f - fabsf(y)) * copysignf(1.0f, x);
        y = (1.0f - fabsf(x)) * copysignf(1.0f, y);
        x = fx;
    }
    auto snorm = [](float v) { return (uint32_t)(uint16_t)(int16_t)lrintf(clampf(v, -1.0f, 1.0f) * 32767.0f); };
    out[i] = snorm(x) | (snorm(y) << 16);
}

__global__ void pack_halves_kernel(const float* in, uint64_t n, uint16_t* out) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *reinterpret_cast<__half*>(out + i) = __float2half(in[i]);
}

/* Copies host data to the device through two pinned chunks, so that threads gather one while the other travels. */
class StreamUploader {
    static constexpr size_t kChunk = size_t(64) << 20;
    char*       host_[2]{};
    char*       dev_[2]{};
    cudaEvent_t done_[2]{};

public:
    bool init() {
        for (int k = 0; k < 2; ++k)
            if (cudaHostAlloc(&host_[k], kChunk, cudaHostAllocWriteCombined) != cudaSuccess ||
                cudaMalloc(&dev_[k], kChunk) != cudaSuccess || cudaEventCreate(&done_[k]) != cudaSuccess) return false;
        return true;
    }
    ~StreamUploader() {
        cudaDeviceSynchronize();
        for (int k = 0; k < 2; ++k) {
            if (done_[k]) cudaEventDestroy(done_[k]);
            cudaFreeHost(host_[k]);
            cudaFree(dev_[k]);
        }
    }

    /* fill(out, first, n) writes elements [first, first + n); consume(device, first, n) launches work on them. */
    template <class T, class Fill, class Consume>
    bool run(size_t count, size_t width, Fill&& fill, Consume&& consume) {
        const size_t per_chunk = kChunk / (width * sizeof(T));
        int k = 0;
        for (size_t first = 0; first < count; first += per_chunk, k ^= 1) {
            size_t n = std::min(per_chunk, count - first);
            if (cudaEventSynchronize(done_[k]) != cudaSuccess) return false;
            T* out = reinterpret_cast<T*>(host_[k]);
            constexpr size_t kTasks = 64;
            host_parallel(kTasks, [&](size_t t) {
                size_t a = n * t / kTasks, b = n * (t + 1u) / kTasks;
                if (b > a) fill(out + a * width, first + a, b - a);
            });
            if (cudaMemcpyAsync(dev_[k], host_[k], n * width * sizeof(T), cudaMemcpyHostToDevice, nullptr) != cudaSuccess)
                return false;
            consume(reinterpret_cast<const T*>(dev_[k]), first, n);
            if (cudaEventRecord(done_[k]) != cudaSuccess) return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }
};

/* Tile vertex and triangle data, packed on the device, and the tile's rasters, event fields and textures */
bool upload_packed(const BigskyGpuTileExport& ex, const HostScene& hs, const MeshMaterials& uses, SierraSceneGpu* sc) {
    uint64_t& vram = sc->vram_bytes;
    auto alloc = [&](auto*& dst, size_t count) {
        using T = std::remove_reference_t<decltype(*dst)>;
        std::remove_const_t<T>* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(1u, count) * sizeof(T)) != cudaSuccess) return p;
        sc->tile_buffers.push_back(p);
        vram += count * sizeof(T);
        dst = p;
        return p;
    };
    auto copy = [&](auto*& dst, const auto* src, size_t count) {
        if (!src || !count) return true;
        auto* p = alloc(dst, count);
        return p && cudaMemcpy(p, src, count * sizeof(*src), cudaMemcpyHostToDevice) == cudaSuccess;
    };
    StreamUploader stream;
    if (!stream.init()) return false;
    GpuPackedView& tile = sc->tile;

    /* An attribute's dense device array holds the meshes that have it, one after another. */
    struct Piece {
        const float* src;
        uint64_t     start;
        uint64_t     count;
    };
    std::vector<GpuPackedMesh> h_meshes(hs.meshes.size());
    auto gather = [&](auto member, uint32_t GpuPackedMesh::*base, std::vector<Piece>& pieces) {
        uint64_t total = 0u;
        for (size_t i = 0; i < hs.meshes.size(); ++i) {
            const HostMesh& hm = hs.meshes[i];
            const float* src = hm.src.*member;
            if (base) h_meshes[i].*base = src ? (uint32_t)(total - hm.vert_start) : BIGSKY_GPU_NO_INDEX;
            if (!src || !hm.src.vert_count) continue;
            pieces.push_back({src, total, hm.src.vert_count});
            total += hm.src.vert_count;
        }
        return total;
    };
    auto fill_from = [](const std::vector<Piece>& pieces, size_t width) {
        return [&pieces, width](float* out, size_t first, size_t n) {
            auto it = std::upper_bound(pieces.begin(), pieces.end(), first,
                                       [](size_t at, const Piece& p) { return at < p.start; }) - 1;
            while (n) {
                size_t skip = first - it->start, take = std::min<size_t>(n, it->count - skip);
                memcpy(out, it->src + skip * width, take * width * sizeof(float));
                out += take * width;
                first += take;
                n -= take;
                ++it;
            }
        };
    };
    auto send_raw = [&](auto member, uint32_t GpuPackedMesh::*base, size_t width, float*& dst) {
        std::vector<Piece> pieces;
        uint64_t total = gather(member, base, pieces);
        dst = nullptr;
        float* d = alloc(dst, total * width);
        return d && stream.run<float>(total, width, fill_from(pieces, width), [&](const float* src, size_t first, size_t n) {
            cudaMemcpyAsync(d + first * width, src, n * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr);
        });
    };
    auto send_directions = [&](auto member, uint32_t GpuPackedMesh::*base, const uint32_t*& dst) {
        std::vector<Piece> pieces;
        uint64_t total = gather(member, base, pieces);
        uint32_t* d = alloc(dst, total);
        return d && stream.run<float>(total, 3u, fill_from(pieces, 3u), [&](const float* src, size_t first, size_t n) {
            pack_directions_kernel<<<(uint32_t)((n + 255u) / 256u), 256u>>>(src, (uint32_t)n, d + first);
        });
    };
    auto send_halves = [&](auto member, uint32_t GpuPackedMesh::*base, size_t width, auto*& dst) {
        std::vector<Piece> pieces;
        uint64_t total = gather(member, base, pieces);
        uint16_t* d = reinterpret_cast<uint16_t*>(alloc(dst, total));
        return d && stream.run<float>(total, width, fill_from(pieces, width), [&](const float* src, size_t first, size_t n) {
            pack_halves_kernel<<<(uint32_t)((n * width + 255u) / 256u), 256u>>>(src, n * width, d + first * width);
        });
    };

    using M = BigskyGpuTileMesh;
    using D = GpuPackedMesh;
    bool ok = true;
    float* d_uvs = nullptr;
    ok &= send_raw(&M::positions, nullptr, 3u, sc->d_positions);
    if (ok) sc->tile_buffers.pop_back(); /* d_positions is freed with the scene's own arrays */
    ok &= send_directions(&M::normals, &D::normal_base, tile.normals);
    ok &= send_directions(&M::tangents, &D::tangent_base, tile.tangents);
    ok &= send_raw(&M::uvs, &D::uv_base, 2u, d_uvs);
    tile.uvs = reinterpret_cast<const float2*>(d_uvs);
    ok &= send_halves(&M::attrs, &D::attr_base, 8u, tile.attrs);
    ok &= send_halves(&M::vertex_albedo, &D::albedo_base, 4u, tile.vertex_albedo);
    if (!ok) return false;

    if (!sc->has_bvh) {
        if (cudaMalloc(&sc->d_tri_leaves, std::max<size_t>(1u, hs.tris) * sizeof(GpuTriLeaf)) != cudaSuccess) return false;
        vram += hs.tris * sizeof(GpuTriLeaf);
        GpuTriLeaf* d = sc->d_tri_leaves;
        ok &= stream.run<GpuTriLeaf>(hs.tris, 1u, [&](GpuTriLeaf* out, size_t first, size_t n) {
            size_t mi = std::upper_bound(hs.meshes.begin(), hs.meshes.end(), first,
                                         [](size_t at, const HostMesh& m) { return at < m.tri_start; }) - hs.meshes.begin() - 1;
            for (; n; ++mi) {
                const HostMesh& hm = hs.meshes[mi];
                for (size_t t = first - hm.tri_start; n && t < hm.src.tri_count; ++t, ++first, --n)
                    *out++ = make_tri_leaf(hs, hm, uses[mi], t);
            }
        }, [&](const GpuTriLeaf* src, size_t first, size_t n) {
            cudaMemcpyAsync(d + first, src, n * sizeof(GpuTriLeaf), cudaMemcpyDeviceToDevice, nullptr);
        });
    }

    for (size_t i = 0; i < hs.meshes.size(); ++i) {
        GpuPackedMesh& d = h_meshes[i];
        d.vert_start = (uint32_t)hs.meshes[i].vert_start;
        d.raster_idx = hs.meshes[i].src.raster_idx;
        d.event_field_idx = hs.meshes[i].src.event_field_idx;
        d.albedo_blend = hs.meshes[i].src.albedo_blend;
    }
    ok &= copy(tile.meshes, h_meshes.data(), h_meshes.size());
    std::vector<uint2> h_proto_meshes(hs.proto_count);
    for (uint32_t i = 0; i < hs.proto_count; ++i) h_proto_meshes[i] = make_uint2(hs.protos[i].mesh_start, hs.protos[i].mesh_count);
    ok &= copy(tile.proto_meshes, h_proto_meshes.data(), h_proto_meshes.size());

    /* Rasters of neighbouring region meshes usually share their grids. */
    std::unordered_map<const void*, const void*> grids;
    auto share = [&](auto*& grid, size_t count) {
        if (!grid) return;
        auto it = grids.find(grid);
        if (it != grids.end()) {
            grid = static_cast<std::remove_reference_t<decltype(grid)>>(it->second);
            return;
        }
        const void* key = grid;
        std::remove_reference_t<decltype(grid)> device = nullptr;
        ok &= copy(device, grid, count);
        grids.emplace(key, device);
        grid = device;
    };
    std::vector<BigskyGpuTerrainRaster> h_rasters(ex.rasters, ex.rasters + ex.raster_count);
    for (auto& r : h_rasters) {
        share(r.albedo_rgbnir, 4u * (size_t)r.albedo_rows * r.albedo_cols);
        share(r.landcover, (size_t)r.landcover_rows * r.landcover_cols);
        share(r.moisture, (size_t)r.moisture_rows * r.moisture_cols);
    }
    ok &= copy(tile.rasters, h_rasters.data(), h_rasters.size());
    std::vector<BigskyGpuEventField> h_fields(ex.event_fields, ex.event_fields + ex.event_field_count);
    for (auto& f : h_fields) {
        size_t cells = (size_t)f.rows * f.cols;
        for (const float** grid : {&f.burn_severity, &f.fireline_intensity_kw_m, &f.char_temp_k, &f.ash_cover, &f.wetness,
                                   &f.snow_depth_m, &f.hail_cover, &f.debris_cover}) share(*grid, cells);
    }
    ok &= copy(tile.event_fields, h_fields.data(), h_fields.size());

    constexpr size_t kPage = (size_t)BIGSKY_GPU_TEXTURE_PAGE_TEXELS * BIGSKY_GPU_TEXTURE_PAGE_TEXELS;
    ok &= copy(tile.textures, ex.textures, ex.texture_count);
    ok &= copy(tile.page_table, ex.page_table, ex.page_table_count);
    ok &= copy(tile.texels, ex.texels, ex.page_count * kPage);
    ok &= copy(tile.extra_texels, ex.extra_texels, ex.extra_page_count * kPage);

    sc->texture_glow.resize(ex.texture_count);
    for (uint32_t i = 0; i < ex.texture_count; ++i) {
        const BigskyGpuBakedTexture& tex = ex.textures[i];
        if (!(tex.flags & BIGSKY_GPU_TEX_FLAG_EMISSION) || tex.extra_offset == BIGSKY_GPU_NO_INDEX) continue;
        double sum[3] = {}, count = 0.0;
        for (uint32_t c = 0; c < tex.grid_w * tex.grid_h; ++c) {
            uint32_t page = ex.page_table[tex.page_table_start + c];
            if (page == BIGSKY_GPU_NO_INDEX) continue;
            const BigskyGpuTexelExtra* t = ex.extra_texels + (page - tex.extra_offset) * kPage;
            for (size_t k = 0; k < kPage; ++k)
                for (int a = 0; a < 3; ++a) sum[a] += __half2float(*reinterpret_cast<const __half*>(t[k].emission_ao + a));
            count += (double)kPage;
        }
        if (count == 0.0) continue;
        SVec3 mean{(float)(sum[0] / count), (float)(sum[1] / count), (float)(sum[2] / count)};
        sc->texture_glow[i] = SLight(mean, 0.5f * luminance(mean));
    }
    return ok;
}

/* ----------------------------------------------------------------------------
 * Emitters for ReSTIR DI
 * ------------------------------------------------------------------------- */

struct EmitterRange {
    uint32_t root;
    int32_t  child;
    uint32_t tri_start;
    uint32_t first; /* running count of triangles before this range */
};

/* Lists the glowing triangles of `ranges`, or only counts them when `out` is null. */
__global__ void emitter_scan_kernel(SierraSceneGpuView sc, const EmitterRange* ranges, uint32_t n_ranges, uint32_t n_tris,
                                    const SLight* texture_glow, GpuEmitter* out, uint32_t* counter)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    bool listed = false;
    GpuEmitter e{};
    if (i < n_tris) {
        uint32_t lo = 0u, hi = n_ranges - 1u;
        while (lo < hi) {
            uint32_t mid = (lo + hi + 1u) >> 1;
            if (ranges[mid].first <= i) lo = mid;
            else hi = mid - 1u;
        }
        const EmitterRange& range = ranges[lo];
        e.root = range.root;
        e.child = range.child;
        e.tri = range.tri_start + (i - range.first);
        if (emitter_listed(sc, e.root, e.child, e.tri)) {
            float xf[12];
            if (e.child >= 0) mat34_mul(sc.root_shades[e.root].xf, sc.child_shades[e.child].xf, xf);
            else memcpy(xf, sc.root_shades[e.root].xf, sizeof(xf));
            GpuTriLeaf tl = sc.tri_leaves[e.tri];
            e.v0 = mat4_point(xf, load_position(sc, tl.i0));
            e.e1 = mat4_point(xf, load_position(sc, tl.i1)) - e.v0;
            e.e2 = mat4_point(xf, load_position(sc, tl.i2)) - e.v0;

            float temperature = sc.root_shades[e.root].state.char_temp_k;
            if (e.child >= 0) temperature = fmaxf(temperature, sc.child_shades[e.child].state.char_temp_k);
            if (temperature > 480.0f) {
                SSpectrum12 spec = blackbody_radiance_12(temperature);
                e.radiance = SLight(vmax(SVec3(0.0f), spec.to_linear_srgb()), spec.nir_850nm());
            }
            if (texture_glow) {
                RawHit rh{};
                rh.root_inst = (int32_t)e.root;
                rh.child_inst = e.child;
                rh.geom_idx = e.tri;
                rh.hit_type = 1u;
                int32_t tex = sc.materials[raw_hit_global_mat(sc, rh)].tex_idx;
                if (tex >= 0) e.radiance += texture_glow[tex];
            }
            listed = true;
        }
    }
    uint32_t slot = warp_alloc_slot(counter, listed);
    if (listed && out) out[slot] = e;
}

/* Replaces the upper estimate of each emitter's radiance by the mean over a few points: embers glow only in cracks
 * and pockets. A share of the estimate stays, for glow between the points. Needs the scene in constant memory. */
__global__ void emitter_radiance_kernel(GpuEmitter* emitters, uint32_t n, SVec3d scene_anchor) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    GpuEmitter& e = emitters[i];
    constexpr int kPoints = 16;
    SRng rng(SSeed{splitmix64(((uint64_t)e.root << 32) ^ ((uint64_t)(uint32_t)e.child << 20) ^ e.tri)});
    SVec3 n_unit = normalize(cross(e.e1, e.e2));
    SLight sum{};
    for (int k = 0; k < kPoints; ++k) {
        float su = sqrtf(rng.uniform()), v = rng.uniform();
        RawHit rh{};
        rh.t = 1.0f;
        rh.u = su * (1.0f - v);
        rh.v = su * v;
        rh.root_inst = (int32_t)e.root;
        rh.child_inst = e.child;
        rh.geom_idx = e.tri;
        rh.hit_type = 1u;
        SVec3 from = e.v0 + e.e1 * rh.u + e.e2 * rh.v + n_unit;
        SierraHit hit{};
        if (c_sierra_scene.packed) resolve_sierra_hit<true>(scene_anchor, from, -n_unit, rh, hit);
        else resolve_sierra_hit<false>(scene_anchor, from, -n_unit, rh, hit);
        sum += SLight{hit.surface.emission, hit.surface.nir_emission};
    }
    e.radiance = e.radiance * 0.02f + sum * (1.0f / (float)kPoints);
}

/* Fills the scene's emitter list. A scene with too many keeps none and leaves its light to the path tracer. */
bool build_emitters(const HostScene& hs, const MeshMaterials& uses, const double* anchor, SierraSceneGpu* sc) {
    constexpr uint32_t kMaxEmitters = 1u << 22;
    auto glows = [&](const BigskyGpuInstance& root, const BigskyGpuInstance* child, uint32_t proto) {
        float temperature = std::max(root.state.char_temp_k, child ? child->state.char_temp_k : 0.0f);
        if (temperature > 480.0f) return true;
        for (uint32_t mi = hs.protos[proto].mesh_start; mi < hs.protos[proto].mesh_start + hs.protos[proto].mesh_count; ++mi)
            for (const MaterialUse& use : uses[mi]) {
                uint32_t local = child && child->state.material_override ? child->state.material_override
                               : root.state.material_override ? root.state.material_override : use.id;
                uint32_t id = resolve_global_mat(local, root.custom_mat_offset, root.custom_mat_count, hs.scene_mat_count,
                                                 hs.material_count);
                int32_t tex = hs.packed ? sc->material_textures[id] : -1;
                if (tex >= 0 && sc->texture_glow[tex].peak() > 0.0f) return true;
            }
        return false;
    };
    bool any_glow = std::any_of(sc->texture_glow.begin(), sc->texture_glow.end(), [](const SLight& l) { return l.peak() > 0.0f; });
    auto hot = [](const BigskyGpuInstance* p, uint32_t n) {
        return std::any_of(p, p + n, [](const BigskyGpuInstance& i) { return i.state.char_temp_k > 480.0f; });
    };
    if (!any_glow && !hot(hs.roots, hs.root_count) && !hot(hs.children, hs.child_count)) return true;

    std::vector<EmitterRange> ranges;
    uint64_t n_tris = 0ULL;
    for (uint32_t ri = 0; ri < hs.root_count; ++ri) {
        const BigskyGpuInstance& root = hs.roots[ri];
        const BigskyGpuPrototype& gp = hs.protos[root.proto_idx];
        auto add = [&](const BigskyGpuInstance* child, int32_t index, uint32_t proto) {
            const OptixProtoRange& tris = sc->optix_protos[proto];
            if (!tris.tri_count || !glows(root, child, proto)) return;
            ranges.push_back({ri, index, tris.tri_start, (uint32_t)n_tris});
            n_tris += tris.tri_count;
        };
        add(nullptr, -1, root.proto_idx);
        for (uint32_t ci = gp.child_inst_start; ci < gp.child_inst_start + gp.child_inst_count; ++ci)
            add(&hs.children[ci], (int32_t)ci, hs.children[ci].proto_idx);
    }
    if (ranges.empty() || n_tris > 0xf0000000ULL) return true;

    EmitterRange* d_ranges = nullptr;
    SLight* d_glow = nullptr;
    GpuEmitter* d_found = nullptr;
    uint32_t* d_count = nullptr;
    uint64_t scratch = 0ULL;
    uint32_t count = 0u;
    bool ok = gpu_alloc_copy(d_ranges, ranges.data(), ranges.size(), scratch)
           && gpu_alloc_copy(d_glow, sc->texture_glow.data(), any_glow ? sc->texture_glow.size() : 0u, scratch)
           && gpu_alloc_copy(d_count, &count, 1u, scratch);
    std::vector<GpuEmitter> found;
    for (int pass = 0; ok && pass < 2; ++pass) {
        cudaMemset(d_count, 0, sizeof(uint32_t));
        emitter_scan_kernel<<<(uint32_t)((n_tris + 255ULL) / 256ULL), 256u>>>(
            sc->view(), d_ranges, (uint32_t)ranges.size(), (uint32_t)n_tris, d_glow, d_found, d_count);
        ok = cudaMemcpy(&count, d_count, sizeof(count), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (count == 0u || count > kMaxEmitters) break;
        if (pass == 0) ok = ok && cudaMalloc(&d_found, count * sizeof(GpuEmitter)) == cudaSuccess;
        else {
            found.resize(count);
            std::lock_guard<std::mutex> exec_lock(g_sierra_exec_mutex);
            SierraSceneGpuView view = sc->view();
            cudaMemcpyToSymbol(c_sierra_scene, &view, sizeof(view));
            emitter_radiance_kernel<<<(count + 127u) / 128u, 128u>>>(d_found, count, SVec3d{anchor[0], anchor[1], anchor[2]});
            ok = ok && cudaMemcpy(found.data(), d_found, count * sizeof(GpuEmitter), cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    cudaFree(d_ranges);
    cudaFree(d_glow);
    cudaFree(d_count);
    cudaFree(d_found);
    if (!ok || found.empty()) return ok;

    /* The scan appends in any order; sorting keeps renders repeatable. */
    std::sort(found.begin(), found.end(), [](const GpuEmitter& a, const GpuEmitter& b) {
        return std::tie(a.root, a.child, a.tri) < std::tie(b.root, b.child, b.tri);
    });
    std::vector<float> cdf(found.size());
    double power = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        double sum = 0.0;
        for (size_t i = 0; i < found.size(); ++i) {
            sum += 0.5 * length(cross(found[i].e1, found[i].e2)) * restir_target(found[i].radiance);
            if (pass) cdf[i] = (float)(sum / power);
        }
        power = sum;
    }
    if (!(power > 0.0)) return true;
    sc->emitter_power = (float)power;
    sc->emitter_count = (uint32_t)found.size();
    return gpu_alloc_copy(sc->d_emitters, found.data(), found.size(), sc->vram_bytes)
        && gpu_alloc_copy(sc->d_emitter_cdf, cdf.data(), cdf.size(), sc->vram_bytes);
}

/* "optix", "bvh" or "auto" from the environment variable BIGSKY_SIERRA_BACKEND */
enum class Backend { Auto, Optix, Bvh };
Backend requested_backend() {
    const char* v = getenv("BIGSKY_SIERRA_BACKEND");
    if (v && !strcmp(v, "optix")) return Backend::Optix;
    if (v && !strcmp(v, "bvh")) return Backend::Bvh;
    return Backend::Auto;
}

/* Builds the RT-core structures of a scene on first use. */
bool ensure_optix(SierraSceneGpu* sc) {
    if (sc->optix.handle()) return true;
    if (sc->optix_failed) return false;
    std::string why;
    bool ok = sc->optix.build(sc->optix_protos, sc->optix_instances, sc->optix_children, sc->d_positions,
                              (uint32_t)sc->vertex_count, sc->d_tri_leaves, sc->d_flat_accel, sc->d_round_accel, why)
           && gpu_alloc_copy(sc->d_flat_insts, sc->flat_insts.data(), sc->flat_insts.size(), sc->vram_bytes);
    if (!ok) {
        sc->optix_failed = true;
        fprintf(stderr, "bigsky_cuda: tracing in software, RT cores unavailable: %s\n", why.c_str());
        return false;
    }
    sc->vram_bytes += sc->optix.bytes();
    std::vector<OptixPlacement>().swap(sc->optix_instances);
    std::vector<OptixPlacement>().swap(sc->optix_children);
    std::vector<uint2>().swap(sc->flat_insts);
    return true;
}

uint64_t register_scene(SierraSceneGpu* sc) {
    uint64_t handle = g_next_sierra_handle.fetch_add(1ULL, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_sierra_mutex);
    g_sierra_scenes.emplace(handle, sc);
    return handle;
}

bool cuda_available() {
    int dev_count = 0;
    return cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0;
}

/* ============================================================================
 * 9. Frame Rendering
 * ============================================================================ */

struct FrameOutputs {
    float*    rgb_hdr;
    float*    nir;
    float*    albedo;
    float*    normal;
    float*    depth;
    uint32_t* part_id;
    uint32_t* inst_id;
    float*    guide_albedo;
    float*    guide_normal;
    float*    cloud_opacity;
    float*    rse;
    float*    thermal_k;
    float*    spectral; /* [pixel][16] */
};

__global__ void ultra_auto_bake_causal_kernel(
    BigskyCausalFieldHeader      hdr,
    BigskyCausalCell*            cells,
    const BigskyGpuTerrainRaster* rasters,
    uint32_t                     raster_count,
    float                        puddle_wetness)
{
    uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= hdr.nx || iy >= hdr.ny) return;

    float wx = hdr.origin_x + (float)ix * hdr.cell_m;
    float wy = hdr.origin_y - (float)iy * hdr.cell_m;

    /* Multi-scale topographic drainage & micro-basin proxies */
    float n_macro = 0.5f * (bigsky_causal_noise(wx * 0.008f + 13.7f, wy * 0.008f - 4.3f) +
                            bigsky_causal_noise(wx * 0.023f - 7.1f, wy * 0.023f + 9.2f));
    float n_mid   = bigsky_causal_noise(wx * 0.065f + 3.1f, wy * 0.065f - 11.4f);
    float n_fine  = bigsky_causal_noise(wx * 0.24f - 5.2f, wy * 0.24f + 2.7f);

    float raster_moist = -1.0f;
    float road_hint = 0.0f;
    float water_near = 0.0f;
    if (rasters && raster_count > 0u) {
        const BigskyGpuTerrainRaster& r = rasters[0];
        if (wx >= r.min_xy[0] && wx <= r.max_xy[0] && wy >= r.min_xy[1] && wy <= r.max_xy[1]) {
            if (r.moisture && r.moisture_rows > 1 && r.moisture_cols > 1) {
                float u = (wx - r.min_xy[0]) / fmaxf(1e-3f, r.max_xy[0] - r.min_xy[0]);
                float v = (r.max_xy[1] - wy) / fmaxf(1e-3f, r.max_xy[1] - r.min_xy[1]);
                int cx = (int)clampf(u * (float)(r.moisture_cols - 1), 0.0f, (float)(r.moisture_cols - 1));
                int cy = (int)clampf(v * (float)(r.moisture_rows - 1), 0.0f, (float)(r.moisture_rows - 1));
                raster_moist = clampf(r.moisture[(size_t)cy * (size_t)r.moisture_cols + (size_t)cx], 0.0f, 1.0f);
            }
            if (r.landcover && r.landcover_rows > 1 && r.landcover_cols > 1) {
                float u = (wx - r.min_xy[0]) / fmaxf(1e-3f, r.max_xy[0] - r.min_xy[0]);
                float v = (r.max_xy[1] - wy) / fmaxf(1e-3f, r.max_xy[1] - r.min_xy[1]);
                int cx = (int)clampf(u * (float)(r.landcover_cols - 1), 0.0f, (float)(r.landcover_cols - 1));
                int cy = (int)clampf(v * (float)(r.landcover_rows - 1), 0.0f, (float)(r.landcover_rows - 1));
                uint8_t lc = r.landcover[(size_t)cy * (size_t)r.landcover_cols + (size_t)cx];
                if (lc == 5u || lc == 6u) road_hint = 1.0f;
                if (lc == 4u) water_near = 1.0f;
            }
        }
    }

    float base_moist = (raster_moist >= 0.0f)
        ? clampf(0.55f * raster_moist + 0.45f * n_macro + 0.25f * water_near, 0.0f, 1.0f)
        : clampf(0.18f + 0.68f * n_macro + 0.14f * (n_mid - 0.5f), 0.0f, 1.0f);

    float flow = clampf(smoothstep(0.45f, 0.92f, base_moist) * (0.65f + 0.35f * n_mid), 0.0f, 1.0f);
    float insol = clampf(0.68f - 0.36f * base_moist + 0.28f * (n_mid - 0.5f), 0.12f, 0.95f);
    float occ = clampf(0.20f + 0.45f * (1.0f - insol) + 0.15f * n_fine, 0.0f, 0.95f);
    float moss = clampf(0.65f * smoothstep(0.32f, 0.78f, base_moist) * (1.0f - 0.55f * insol) + 0.20f * occ, 0.0f, 0.90f);

    /* Subtle puddle pockets in low depressions & damp road margins */
    float dep = fmaxf(0.0f, (0.42f * puddle_wetness + 0.30f * base_moist) - (0.35f + 0.45f * n_fine));
    float puddle_d = dep * 0.025f;

    BigskyCausalCell c{};
    c.soil_moisture = base_moist;
    c.flow_accum = flow;
    c.puddle_depth = puddle_d;
    c.insolation_24h = insol;
    c.sky_occlusion = occ;
    c.moss_factor = moss;
    c.thermal_inertia_k = lerpf(-5.0f, 24.0f, insol) * (1.0f - 0.55f * base_moist);
    c.road_wear = clampf(0.35f + 0.45f * n_mid + 0.20f * road_hint, 0.0f, 0.95f);
    c.oil_grime = clampf(0.22f + 0.42f * n_fine + 0.15f * road_hint, 0.0f, 0.85f);
    c.crack_density = clampf(0.20f + 0.55f * smoothstep(0.35f, 0.85f, n_macro), 0.0f, 0.90f);
    c.bed_change_m = (n_mid - 0.52f) * 0.03f * flow;
    c.litter = clampf(0.18f + 0.45f * smoothstep(0.45f, 0.90f, n_fine) * (0.4f + 0.6f * base_moist), 0.0f, 0.80f);
    c.lane_offset_m = (n_mid - 0.5f) * 3.2f;
    c.lane_width_m = 3.4f;
    c.lane_weight = 0.55f + 0.45f * road_hint;
    c.pole_y = 1.0f;

    cells[(size_t)iy * (size_t)hdr.nx + (size_t)ix] = c;
}

static void fill_ultra_defaults(BigskySierraUltraConfig& u) {
    memset(&u, 0, sizeof(u));
    u.time_s = 12.0f;
    u.causal_strength = 0.72f;
    u.cloud_shadow_strength = 0.85f;
    u.valley_mist_strength = 0.45f;
    u.micro_materials = 0.85f;
    u.puddle_wetness = 0.32f;
    u.foliage_season = 0.16f;
    u.wind_mps = 3.5f;
    u.mist_top_z_m = 45.0f;
    u.mist_extinction = 0.00022f;
}

static void prepare_ultra_view(
    SierraSceneGpu*                 sc,
    const BigskySierraRenderParams& params,
    SierraUltraGpuView&             out_uv)
{
    out_uv = SierraUltraGpuView{};
    if ((params.flags & BIGSKY_SIERRA_FLAG_REALISM_ULTRA) == 0u) return;

    BigskySierraUltraConfig cfg{};
    if (sc->has_ultra_cfg) cfg = sc->ultra_cfg;
    else fill_ultra_defaults(cfg);

    out_uv.enabled = 1;
    out_uv.time_s = cfg.time_s;
    out_uv.causal_strength = clampf(cfg.causal_strength, 0.0f, 1.0f);
    out_uv.cloud_shadow_strength = clampf(cfg.cloud_shadow_strength, 0.0f, 1.0f);
    out_uv.valley_mist_strength = clampf(cfg.valley_mist_strength, 0.0f, 1.0f);
    out_uv.micro_materials = clampf(cfg.micro_materials, 0.0f, 1.0f);
    out_uv.puddle_wetness = clampf(cfg.puddle_wetness, 0.0f, 1.0f);
    out_uv.foliage_season = clampf(cfg.foliage_season, 0.0f, 1.0f);
    out_uv.wind_mps = fmaxf(0.2f, cfg.wind_mps);
    out_uv.mist_top_z_m = cfg.mist_top_z_m > 1.0f ? cfg.mist_top_z_m : 55.0f;
    out_uv.mist_extinction = cfg.mist_extinction > 0.0f ? cfg.mist_extinction : 0.00055f;
    out_uv.tick = micro_v2::tick_from_seconds((double)out_uv.time_s);
    out_uv.waves = micro_v2::caustic_waves({0.55f, 0.22f}, 0.45f, (uint32_t)(params.seed ^ 0xca05u));
    out_uv.sun_dir = sc->sky_res.view.sun;
    out_uv.sun_rgb = sc->sky_res.view.source.rgb;
    out_uv.sky_rgb = sc->sky_res.view.air.rgb;
    out_uv.site_elev_m = params.atmo.site_elevation_m;

    /* 1. Causal History Field: use caller-uploaded bake or fast 256x256 GPU auto-bake */
    if (out_uv.causal_strength > 0.0f) {
        if (!sc->d_causal_cells && !sc->causal_is_external) {
            uint32_t nx = 256u, ny = 256u;
            double minx = params.anchor[0] - 500.0, maxx = params.anchor[0] + 500.0;
            double miny = params.anchor[1] - 500.0, maxy = params.anchor[1] + 500.0;
            if (sc->has_tile_bounds && sc->tile_world_max[0] > sc->tile_world_min[0] + 1.0) {
                minx = sc->tile_world_min[0]; maxx = sc->tile_world_max[0];
                miny = sc->tile_world_min[1]; maxy = sc->tile_world_max[1];
            } else if (sc->root_bounds.valid()) {
                minx = params.anchor[0] + sc->root_bounds.mn[0] - 10.0;
                maxx = params.anchor[0] + sc->root_bounds.mx[0] + 10.0;
                miny = params.anchor[1] + sc->root_bounds.mn[1] - 10.0;
                maxy = params.anchor[1] + sc->root_bounds.mx[1] + 10.0;
            }
            double span = std::max(maxx - minx, maxy - miny);
            if (span < 16.0) span = 16.0;
            BigskyCausalFieldHeader hdr{};
            hdr.origin_x = (float)minx;
            hdr.origin_y = (float)maxy;
            hdr.cell_m = (float)(span / (double)(nx - 1u));
            hdr.nx = nx;
            hdr.ny = ny;
            hdr.min_z = sc->root_bounds.valid() ? sc->root_bounds.mn[2] : 0.0f;
            hdr.max_z = sc->root_bounds.valid() ? sc->root_bounds.mx[2] : 100.0f;
            hdr.flags = BIGSKY_CAUSAL_HAS_HYDRO | BIGSKY_CAUSAL_HAS_SOLAR | BIGSKY_CAUSAL_HAS_TRAFFIC;
            if (cudaMalloc(&sc->d_causal_cells, (size_t)nx * ny * sizeof(BigskyCausalCell)) == cudaSuccess) {
                sc->causal_hdr = hdr;
                dim3 blk(16, 16), grd((nx + 15u) / 16u, (ny + 15u) / 16u);
                ultra_auto_bake_causal_kernel<<<grd, blk>>>(
                    hdr, sc->d_causal_cells,
                    sc->packed ? sc->tile.rasters : nullptr,
                    sc->packed ? sc->tile_raster_count : 0u,
                    out_uv.puddle_wetness);
            }
        }
        out_uv.causal_hdr = sc->causal_hdr;
        out_uv.causal_cells = sc->d_causal_cells;
    }

    /* 2. Cascaded 512x512 3D Cloud Shadow Map */
    if (out_uv.cloud_shadow_strength > 0.0f) {
        const SCloudGpuView* csrc = nullptr;
        if (sc->sky_res.view.has_clouds) {
            csrc = &sc->sky_res.view.clouds;
        } else {
            /* Orbital/clear sky mode: synthesize a mesoscale scattered cumulus deck solely for
             * dramatic drifting ground cloud shadows without obstructing the orbital camera above! */
            BigskySierraRenderParams cp = params;
            cp.atmo.cumulus_coverage = 0.48f;
            cp.atmo.cumulus_altitude_m = 1350.0f;
            cp.atmo.cumulus_thickness_m = 750.0f;
            cp.atmo.cumulus_scale_m = 850.0f;
            cp.atmo.cumulus_od = 32.0f;
            if (cp.atmo.cloud_seed == 0ULL) cp.atmo.cloud_seed = params.seed ^ 0xC10D55ULL;
            uint64_t ck = hash_sky_params(cp);
            if (!sc->ultra_shadow_clouds.valid || sc->ultra_shadow_clouds_key != ck) {
                HostAabb land = sc->root_bounds;
                land.expand(sc->backdrop_bounds);
                if (build_sky_and_clouds(sc->ultra_shadow_clouds, cp, land.mx[2], land.valid())) {
                    sc->ultra_shadow_clouds_key = ck;
                }
            }
            if (sc->ultra_shadow_clouds.valid && sc->ultra_shadow_clouds.view.has_clouds) {
                csrc = &sc->ultra_shadow_clouds.view.clouds;
            }
        }
        if (csrc) {
            CloudShadowSpec cspec = CloudShadowSpec::defaults();
            cspec.center = {(float)params.cam_look[0], (float)params.cam_look[1]};
            cspec.wind_mps = {out_uv.wind_mps * 0.85f, out_uv.wind_mps * 0.35f};
            cspec.z_ref = params.atmo.site_elevation_m;
            cspec.time_s = out_uv.time_s;
            cspec.resolution = 512u;
            cspec.half_extent_m[0] = 1200.0f;
            cspec.half_extent_m[1] = 8000.0f;
            cspec.half_extent_m[2] = 40000.0f;
            uint32_t tb = 0u, cb = 0u;
            memcpy(&tb, &out_uv.time_s, sizeof(tb));
            memcpy(&cb, &cspec.center.x, sizeof(cb));
            uint64_t sh_key = sc->sky_res.cache_key ^ sc->ultra_shadow_clouds_key ^
                              (uint64_t)tb ^ ((uint64_t)cb << 17);
            if (sc->cloud_shadow_key != sh_key || !sc->cloud_shadow_map.view.hdr.valid) {
                if (sc->cloud_shadow_map.bake(*csrc, cspec)) {
                    sc->cloud_shadow_key = sh_key;
                }
            }
            out_uv.cloud_shadow = sc->cloud_shadow_map.view;
        }
    }
}

int32_t render_frame(uint64_t gpu_scene, const BigskySierraRenderParams* params, const FrameOutputs& out) {
    if (!params || params->width == 0u || params->height == 0u || params->spp == 0u) return -1;
    const bool spectral = (params->flags & BIGSKY_SIERRA_FLAG_SPECTRAL16) != 0u || out.spectral;
    if (spectral && params->spp < (uint32_t)kHeroSets) return -1;

    SierraSceneGpu* sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sierra_mutex);
        auto it = g_sierra_scenes.find(gpu_scene);
        if (it != g_sierra_scenes.end()) sc = it->second;
    }
    if (!sc) return -2;

    std::lock_guard<std::mutex> exec_lock(g_sierra_exec_mutex);
    std::lock_guard<std::mutex> op_lock(sc->op_mutex);
    ensure_gpu_globals_init();

    const Backend backend = requested_backend();
    const bool sorted = (params->flags & BIGSKY_SIERRA_FLAG_WAVEFRONT) != 0u;
    const bool use_optix = !sc->has_bvh ||
        ((backend == Backend::Optix || (backend == Backend::Auto && sorted)) && ensure_optix(sc));

    /* 1. Build or reuse cached Sky::Transport + Volumetric Clouds */
    auto t_sky0 = std::chrono::steady_clock::now();
    uint64_t sky_key = hash_sky_params(*params);
    if (!sc->sky_res.valid || sc->sky_res.cache_key != sky_key) {
        HostAabb land = sc->root_bounds;
        land.expand(sc->backdrop_bounds);
        if (!build_sky_and_clouds(sc->sky_res, *params, land.mx[2], land.valid())) return -4;
        sc->sky_res.cache_key = sky_key;
    }
    if (spectral && sc->spectral_sky.key != sky_key) {
        if (!sc->spectral_sky.build(sc->sky_res.view, *params)) return -4;
        sc->spectral_sky.key = sky_key;
    }
    auto t_sky1 = std::chrono::steady_clock::now();
    sc->last_sky_ms = std::chrono::duration<double, std::milli>(t_sky1 - t_sky0).count();

    uint64_t npix = (uint64_t)params->width * (uint64_t)params->height;
    int32_t has_clouds = sc->sky_res.view.has_clouds;
    uint32_t max_wave_paths = 2200000u;
    uint32_t batch_k = (uint32_t)std::max<uint64_t>(1ULL, (uint64_t)max_wave_paths / npix);
    if (batch_k > params->spp) batch_k = params->spp;
    if (batch_k > 8u) batch_k = 8u;
    uint64_t max_npaths = npix * (uint64_t)batch_k;
    SierraSceneGpu::WavefrontNeeds needs;
    needs.pixels = npix;
    needs.paths = max_npaths;
    needs.clouds = has_clouds != 0;
    needs.dome = sc->has_water != 0;
    needs.lwir = out.thermal_k != nullptr;
    const bool restir_di = (params->flags & BIGSKY_SIERRA_FLAG_RESTIR_DI) != 0u;
    const bool restir_gi = (params->flags & BIGSKY_SIERRA_FLAG_RESTIR_GI) != 0u;
    const bool restir = (restir_di || restir_gi) && params->max_bounces > 0u;
    needs.restir = restir;
    needs.history = restir && sc->has_previous_clip && !spectral;
    needs.spectral = spectral;
    while (!sc->ensure_wavefront(needs)) {
        if (batch_k <= 1u) return -3;
        batch_k = std::max(1u, batch_k >> 1);
        needs.paths = npix * (uint64_t)batch_k;
    }

    /* What this frame uses of the buffers, which an earlier frame may have needed more of */
    WavefrontBuffers frame_wf = sc->wf;
    frame_wf.spectral_nodes = sc->spectral_sky.nodes();
    if (restir) {
        RestirBuffers& rs = frame_wf.restir;
        if (restir_di) {
            rs.emitters = sc->d_emitters;
            rs.emitter_cdf = sc->d_emitter_cdf;
            rs.emitter_count = sc->emitter_count;
            rs.emitter_power = sc->emitter_power;
        }
        rs.share_surface = restir_gi;
        const bool reuse_history = needs.history && sc->history_valid && sc->history_width == params->width &&
            sc->history_height == params->height && sc->history_sky == sky_key &&
            std::equal(params->anchor, params->anchor + 3, sc->history_anchor);
        rs.slots = reuse_history ? kRestirSlots : kRestirNeighbors;
        /* world -> clip becomes scene -> clip */
        const double* m = sc->previous_clip;
        for (int row = 0; row < 4; ++row) {
            double shift = m[4 * row + 3];
            for (int c = 0; c < 3; ++c) {
                rs.previous_clip[4 * row + c] = (float)m[4 * row + c];
                shift += m[4 * row + c] * params->anchor[c];
            }
            rs.previous_clip[4 * row + 3] = (float)shift;
        }
    } else {
        frame_wf.restir = {};
    }

    /* Upload __constant__ scene, sky, & ultra views once per frame (0.005 ms) */
    SierraSceneGpuView sc_view = sc->view();
    SSkyGpuView sky_view = sc->sky_res.view;
    SierraUltraGpuView ultra_view{};
    prepare_ultra_view(sc, *params, ultra_view);
    cudaMemcpyToSymbol(c_sierra_scene, &sc_view, sizeof(SierraSceneGpuView));
    cudaMemcpyToSymbol(c_sierra_sky_bytes, &sky_view, sizeof(SSkyGpuView));
    cudaMemcpyToSymbol(c_sierra_ultra_bytes, &ultra_view, sizeof(SierraUltraGpuView));

    /* 2. Build Projection */
    SVec3d cam_pos{params->cam_pos[0], params->cam_pos[1], params->cam_pos[2]};
    SVec3d cam_look{params->cam_look[0], params->cam_look[1], params->cam_look[2]};
    SVec3d scene_anchor{params->anchor[0], params->anchor[1], params->anchor[2]};
    SVec3d delta = cam_look - cam_pos;
    double distance = length(delta);
    if (!(distance > 0.0)) return -5;

    SierraProjectionDev proj{};
    proj.width = (int32_t)params->width;
    proj.height = (int32_t)params->height;
    proj.orthographic = (params->flags & BIGSKY_SIERRA_FLAG_ORTHOGRAPHIC) ? 1 : 0;
    proj.vignette = (params->flags & BIGSKY_SIERRA_FLAG_VIGNETTE) ? 1 : 0;
    proj.aperture_radius = params->aperture_radius;
    proj.focus = params->focus_dist > 0.0f ? params->focus_dist : (float)distance;

    SVec3 cam_up{params->cam_up[0], params->cam_up[1], params->cam_up[2]};
    if (length_sq(cam_up) < 1e-10f) cam_up = {0.0f, 0.0f, 1.0f};
    proj.axes.normal = normalize(delta).to_float();
    SVec3 right = cross(proj.axes.normal, cam_up);
    proj.axes.tangent = length_sq(right) > 1e-10f ? normalize(right) : SBasis::from_normal(proj.axes.normal).tangent;
    proj.axes.bitangent = cross(proj.axes.tangent, proj.axes.normal);

    float aspect_px = params->pixel_aspect > 0.0f ? params->pixel_aspect : 1.0f;
    float fy = (float)params->height / (2.0f * tanf(0.5f * deg_to_rad(params->vfov_deg)));
    float fx = fy / aspect_px;
    proj.center = {0.5f * (float)params->width, 0.5f * (float)params->height};
    if (proj.orthographic) {
        float gsd = params->gsd_meters > 0.0f ? params->gsd_meters : (float)(distance / (double)fy);
        proj.scale = {gsd, gsd};
    } else {
        proj.scale = {1.0f / fx, 1.0f / fy};
    }

    HostAabb bounds = sc->root_bounds;
    bounds.expand(sc->backdrop_bounds);
    SVec3 look_rel = (cam_look - scene_anchor).to_float();
    SVec3 cam_rel  = (cam_pos - scene_anchor).to_float();
    if (proj.orthographic) {
        proj.cam_rel = look_rel;
        float near = 0.0f;
        if (bounds.valid()) {
            SVec3 bmin{bounds.mn[0], bounds.mn[1], bounds.mn[2]};
            SVec3 bmax{bounds.mx[0], bounds.mx[1], bounds.mx[2]};
            SVec3 ext = bmax - bmin;
            SVec3 cen = (bmin + bmax) * 0.5f - look_rel;
            near = 0.5f * dot(abs_v(proj.axes.normal), ext) - dot(proj.axes.normal, cen);
        }
        proj.standoff = fmaxf(0.0f, near) + 1.0f;
        proj.advance = 0.0f;
        proj.eye_offset = (!params->atmo.legacy_turbidity && params->sensor_altitude_m <= 0.0)
            ? ((float)distance - proj.standoff) : 0.0f;
    } else {
        double dist_anchor = length(cam_pos - scene_anchor);
        if (dist_anchor > 1000.0 && bounds.valid()) {
            proj.cam_rel = look_rel;
            SVec3 bmin{bounds.mn[0], bounds.mn[1], bounds.mn[2]};
            SVec3 bmax{bounds.mx[0], bounds.mx[1], bounds.mx[2]};
            SVec3 ext = bmax - bmin;
            SVec3 cen = (bmin + bmax) * 0.5f - look_rel;
            float near = 0.5f * dot(abs_v(proj.axes.normal), ext) - dot(proj.axes.normal, cen);
            proj.standoff = fminf(fmaxf(0.0f, near) + 1.0f, (float)distance);
            proj.advance = (float)distance - proj.standoff;
            proj.eye_offset = 0.0f;
        } else {
            proj.cam_rel = cam_rel;
            proj.standoff = 0.0f;
            proj.advance = 0.0f;
            proj.eye_offset = 0.0f;
        }
    }

    /* 3. Execute Wavefront Path Tracer across all SPP waves */
    int32_t is_sensor = params->sensor_altitude_m > 0.0 ? 1 : 0;
    uint32_t tiles_x = (params->width + 7u) >> 3;
    uint32_t tiles_y = (params->height + 3u) >> 2;
    uint32_t gen_threads = tiles_x * tiles_y * 32u;
    bool use_glass_fallback = (sc->has_thin_glass && !sc->glass_fast_path);

    bool prof = (getenv("CUDA_SIERRA_PROFILE") != nullptr);
    double p_gen = 0, p_isect = 0, p_miss = 0, p_walk = 0, p_shade = 0, p_air = 0, p_shd = 0, p_csun = 0, p_acc = 0, p_guide = 0;
    double p_isect_b[8] = {0}, p_shd_b[8] = {0}, p_walk_b[4] = {0};
    uint64_t cnt_isect = 0, cnt_miss = 0, cnt_walk0 = 0, cnt_walk_steps = 0, cnt_hit = 0, cnt_shd = 0, cnt_csun = 0, cnt_air = 0;
    auto prof_mark = [&]() -> std::chrono::steady_clock::time_point {
        return prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    };
    auto prof_end = [&](std::chrono::steady_clock::time_point t0, double& acc) -> double {
        if (!prof) return 0.0;
        cudaDeviceSynchronize();
        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        acc += dt;
        return dt;
    };

    const uint32_t kBlock = (uint32_t)kWfBlockThreads;
    auto blocks = [](uint32_t n, uint32_t size) { return (n + size - 1u) / size; };
    uint32_t* h_cnt = sc->h_counters;
    auto read_counters = [&](const WavefrontBuffers& w, uint32_t first, uint32_t count) {
        cudaMemcpy(h_cnt + first, w.counters + first, count * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    };
    uint64_t host_rays = 0ULL; /* traced on RT cores; the CUDA traverser counts its own */
    OptixLaunchParams launch{};
    launch.ias = sc->optix.handle();
    launch.scene = sc_view;
    bool rt_failed = false;

    /* Closest hits of the paths in `active`, into w.raw_hits */
    auto trace_closest_wave = [&](const WavefrontBuffers& w, uint32_t n, uint32_t bounce) {
        if (!use_optix) {
            wf_intersect_kernel<<<blocks(n, kBlock), kBlock>>>(w, n, bounce);
            return;
        }
        launch.bounce = bounce;
        launch.active_q = w.active_q;
        launch.ray_orig_skip = w.ray_orig_skip;
        launch.ray_dir_pdf = w.ray_dir_pdf;
        launch.raw_hits = w.raw_hits;
        rt_failed |= !OptixRuntime::get().launch(kRaygenClosest, launch, n, sc->optix.nested());
        host_rays += n;
    };
    /* Visibility of the first n shadow rays, into w.shadow_vis */
    auto trace_shadow_wave = [&](const WavefrontBuffers& w, uint32_t n) {
        if (use_optix) {
            launch.shadow_q = w.shadow_q;
            launch.shadow_vis = w.shadow_vis;
            rt_failed |= !OptixRuntime::get().launch(kRaygenShadow, launch, n, sc->optix.nested());
            host_rays += n;
        } else if (use_glass_fallback) {
            wf_shadow_glass_fallback_kernel<<<blocks(n, kBlock), kBlock>>>(w, n);
        } else if (sc->has_thin_glass) {
            wf_shadow_anyhit_kernel<true><<<blocks(n, kBlock), kBlock>>>(w, n);
        } else {
            wf_shadow_anyhit_kernel<false><<<blocks(n, kBlock), kBlock>>>(w, n);
        }
    };
    auto sky_wave = [&](const WavefrontBuffers& w, uint32_t n, uint32_t bounce) {
        if (has_clouds) wf_miss_clouds_primary_kernel<<<blocks(n, kBlock), kBlock>>>(w, n, bounce);
        else wf_miss_clear_kernel<<<blocks(n, 256u), 256u>>>(w, n, bounce);
    };
    auto shade_wave = [&](const WavefrontBuffers& w, const uint32_t* q, uint32_t n, uint32_t bounce, bool interface) {
        if (n == 0u) return;
        auto kernel = sc->packed ? (interface ? wf_shade_kernel<true, true> : wf_shade_kernel<true, false>)
                                 : (interface ? wf_shade_kernel<false, true> : wf_shade_kernel<false, false>);
        kernel<<<blocks(n, kBlock), kBlock>>>(w, q, scene_anchor, n, bounce, params->max_bounces, params->flags, is_sensor);
    };

    /* Runs a ReSTIR kernel that queues visibility rays, and traces them. */
    auto restir_rays = [&](const WavefrontBuffers& w, auto&& queue) -> uint32_t {
        cudaMemset(w.counters + 2, 0, sizeof(uint32_t));
        queue();
        read_counters(w, 2u, 1u);
        uint32_t n = h_cnt[2];
        if (n) trace_shadow_wave(w, n);
        return n;
    };
    /* After bounce 0: pick neighbours, light the first surfaces by the emitters, and start collecting path light. */
    auto restir_begin = [&](const WavefrontBuffers& w, uint32_t n) {
        const uint32_t nb = blocks(n, 128u);
        wf_restir_neighbors_kernel<<<nb, 128u>>>(w, (uint32_t)npix, n, params->width, params->height);
        if (w.restir.emitter_count) {
            wf_restir_light_candidates_kernel<<<nb, 128u>>>(w, n);
            cudaMemset(w.counters + 2, 0, sizeof(uint32_t));
            wf_restir_light_reuse_kernel<<<nb, 128u>>>(w, n);
            read_counters(w, 2u, 1u);
            if (uint32_t n_light = h_cnt[2]) {
                WavefrontBuffers wl = w;
                wl.ray_orig_skip = w.shadow_vis;
                wl.ray_dir_pdf = w.shadow_vis + w.max_paths;
                trace_closest_wave(wl, n_light, 1u);
                wf_restir_light_shade_kernel<<<blocks(n_light, 128u), 128u>>>(w, scene_anchor, n_light);
            }
        }
        wf_restir_split_kernel<<<nb, 128u>>>(w, n);
    };
    /* After the last bounce: exchange the path rays' light between neighbours. */
    auto restir_end = [&](const WavefrontBuffers& w, uint32_t n, bool last) {
        const uint32_t nb = blocks(n, 128u);
        wf_restir_radiance_kernel<<<nb, 128u>>>(w, n);
        uint32_t n_rays = restir_rays(w, [&] { wf_restir_rays_kernel<<<nb, 128u>>>(w, n); });
        if (n_rays) wf_restir_visible_kernel<<<blocks(n_rays, 256u), 256u>>>(w, n_rays);
        wf_restir_shade_kernel<<<nb, 128u>>>(w, (uint32_t)npix, n, params->spp, needs.history && last);
    };

    auto t_tr0 = std::chrono::steady_clock::now();
    cudaMemset(sc->wf.total_rays, 0, sizeof(unsigned long long));
    wf_clear_accum_kernel<<<(uint32_t)((npix + 255ULL) / 256ULL), 256u>>>(sc->wf, npix);

    if (spectral) cudaMemset(sc->wf.acc_spectral, 0, npix * kSpectralBands * sizeof(float));

    /* A spectral frame deals its samples out to four hero sets, each spread over the whole pixel. */
    struct Wave {
        uint32_t set, set_spp, first_sample, first_column, count;
    };
    const uint32_t n_sets = spectral ? (uint32_t)kHeroSets : 1u;
    std::vector<Wave> waves;
    for (uint32_t set = 0u, first = 0u; set < n_sets; ++set) {
        const uint32_t set_spp = (params->spp - set + n_sets - 1u) / n_sets;
        for (uint32_t j = 0u; j < set_spp; j += batch_k)
            waves.push_back({set, set_spp, first + j, set + j * n_sets, std::min(batch_k, set_spp - j)});
        first += set_spp;
    }

    for (const Wave& wave : waves) {
        const uint32_t wave_k = wave.count;
        if (spectral && frame_wf.hero != (int32_t)wave.set) {
            frame_wf.hero = (int32_t)wave.set;
            cudaMemcpyToSymbol(c_sierra_sky_bytes, &sc->spectral_sky.view(frame_wf.hero), sizeof(SSkyGpuView));
        }
        WavefrontBuffers wf = frame_wf;
        const uint32_t n_paths = (uint32_t)(npix * (uint64_t)wave_k);
        auto tg = prof_mark();
        cudaMemset(wf.counters, 0, kCounters * sizeof(uint32_t));
        dim3 gen_grid((gen_threads + 255u) / 256u, 1u, wave_k);
        wf_generate_rays_kernel<<<gen_grid, 256u>>>(
            wf, proj, wave.first_sample, wave_k, params->spp, wave.first_column, n_sets, params->seed, sc->has_water);
        prof_end(tg, p_gen);

        if (restir) wf_restir_reset_kernel<<<blocks(n_paths, 256u), 256u>>>(wf, n_paths);

        uint32_t n_active = n_paths;
        for (uint32_t bounce = 0; bounce <= params->max_bounces && n_active > 0u; ++bounce) {
            /* Zero the per-bounce counters while preserving [6] (wave-wide walk_q count!) */
            cudaMemset(wf.counters, 0, 6u * sizeof(uint32_t));
            cudaMemset(wf.counters + 8, 0, 2u * sizeof(uint32_t));

            /* 64-bin ray coherence sort on incoherent bounce >= 1 rays (> 8K rays) */
            if (bounce >= 1u && n_active >= 8192u) {
                cudaMemset(wf.bin_offsets, 0, 64u * sizeof(uint32_t));
                uint32_t bblocks = (n_active + 255u) / 256u;
                wf_bin_count_kernel<<<bblocks, 256u>>>(wf, n_active);
                wf_bin_prefix_kernel<<<1, 1>>>(wf.bin_offsets);
                wf_bin_scatter_kernel<<<bblocks, 256u>>>(wf, n_active);
                uint32_t* tmp_s = wf.active_q;
                wf.active_q = wf.next_q;
                wf.next_q = tmp_s;
            }

            auto ti = prof_mark();
            trace_closest_wave(wf, n_active, bounce);
            if (use_optix) wf_compact_hits_kernel<<<blocks(n_active, 256u), 256u>>>(wf, n_active);
            double dti = prof_end(ti, p_isect);
            if (bounce < 8u) p_isect_b[bounce] += dti;
            cnt_isect += n_active;

            read_counters(wf, 0u, 2u);
            uint32_t n_hit  = h_cnt[0];
            uint32_t n_miss = h_cnt[1];
            cnt_hit += n_hit;
            cnt_miss += n_miss;

            if (n_miss > 0u) {
                auto tm = prof_mark();
                if (restir_di && bounce == 1u) wf_restir_reach_sky_kernel<<<blocks(n_miss, 256u), 256u>>>(wf, n_miss);
                sky_wave(wf, n_miss, bounce);
                if (sc->has_water && bounce > 0u)
                    wf_water_light_kernel<<<blocks(n_miss, 256u), 256u>>>(wf, wf.miss_q, n_miss, bounce, 0);
                prof_end(tm, p_miss);
            }

            if (n_hit > 0u) {
                auto ts = prof_mark();
                if (sc->has_water && bounce > 0u)
                    wf_water_light_kernel<<<blocks(n_hit, 256u), 256u>>>(wf, wf.hit_q, n_hit, bounce, 1);
                if (sorted && n_hit >= 8192u) {
                    /* The miss queue is spent by now and takes the sorted hits. */
                    cudaMemset(wf.bin_offsets, 0, kShadeBins * sizeof(uint32_t));
                    wf_class_count_kernel<<<blocks(n_hit, 256u), 256u>>>(wf, n_hit);
                    wf_class_prefix_kernel<<<1, 1>>>(wf.bin_offsets);
                    uint32_t n_surface = 0u;
                    cudaMemcpy(&n_surface, wf.bin_offsets + kInterfaceBin, sizeof(n_surface), cudaMemcpyDeviceToHost);
                    wf_class_scatter_kernel<<<blocks(n_hit, 256u), 256u>>>(wf, wf.miss_q, n_hit);
                    shade_wave(wf, wf.miss_q, n_surface, bounce, false);
                    shade_wave(wf, wf.miss_q + n_surface, n_hit - n_surface, bounce, true);
                } else {
                    shade_wave(wf, wf.hit_q, n_hit, bounce, true);
                }
                prof_end(ts, p_shade);
            }

            read_counters(wf, 2u, 8u);
            if (h_cnt[9] > 0u) {
                uint32_t n_water = h_cnt[9];
                WavefrontBuffers ww = wf;
                ww.active_q = wf.water_pid_q;
                ww.ray_orig_skip = wf.water_orig;
                ww.ray_dir_pdf = wf.water_dir;
                ww.raw_hits = wf.water_hits;
                trace_closest_wave(ww, n_water, 1u);
                wf_water_sun_kernel<<<blocks(n_water, 256u), 256u>>>(wf, n_water);
                read_counters(wf, 2u, 1u);
            }
            uint32_t n_shadow = std::min(h_cnt[2], wf.max_shadow);
            uint32_t n_next   = h_cnt[3];
            uint32_t n_air    = h_cnt[5];
            cnt_shd += n_shadow;
            cnt_air += n_air;

            if (n_air > 0u) {
                auto ta = prof_mark();
                if (use_optix) {
                    launch.air_q = wf.air_exp_q;
                    launch.air_vis = wf.air_vis;
                    rt_failed |= !OptixRuntime::get().launch(kRaygenAir, launch, n_air, sc->optix.nested());
                    host_rays += 2ULL * n_air;
                } else {
                    wf_air_exp_kernel<<<blocks(n_air, kBlock), kBlock>>>(wf, n_air);
                }
                wf_air_apply_kernel<<<blocks(n_air, 256u), 256u>>>(wf, n_air);
                prof_end(ta, p_air);
            }

            if (n_shadow > 0u) {
                auto tsh = prof_mark();
                trace_shadow_wave(wf, n_shadow);
                wf_shadow_apply_kernel<<<blocks(n_shadow, 256u), 256u>>>(wf, n_shadow);
                double dtsh = prof_end(tsh, p_shd);
                if (bounce < 8u) p_shd_b[bounce] += dtsh;
                if (has_clouds || needs.dome) read_counters(wf, 4u, 5u);
                uint32_t n_cs = has_clouds ? h_cnt[4] : 0u, n_dome = needs.dome ? h_cnt[8] : 0u;
                cnt_csun += n_cs;
                if (n_cs > 0u) {
                    auto tcs = prof_mark();
                    wf_cloud_sun_kernel<<<blocks(n_cs, kBlock), kBlock>>>(wf, n_cs);
                    prof_end(tcs, p_csun);
                }
                if (n_dome > 0u) {
                    WavefrontBuffers wd = wf;
                    wd.miss_q = wf.dome_q;
                    wd.ray_orig_skip = wf.dome_orig;
                    wd.ray_dir_pdf = wf.dome_dir;
                    wd.weight = wf.dome_weight;
                    wd.rng_state = wf.dome_rng;
                    wd.path_flags = wf.dome_flags;
                    sky_wave(wd, n_dome, 1u);
                }
            }

            if (restir && bounce == 0u) restir_begin(wf, n_paths);

            uint32_t* tmp_q = wf.active_q;
            wf.active_q = wf.next_q;
            wf.next_q = tmp_q;
            n_active = n_next;
        }

        /* Drain wave-wide compacted cloud multi-scattering walk (batch_k samples together!) */
        if (has_clouds) {
            read_counters(wf, 6u, 1u);
            uint32_t n_walk = std::min(h_cnt[6], wf.max_walk);
            cnt_walk0 += n_walk;
            if (n_walk > 0u) {
                auto tw = prof_mark();
                WavefrontBuffers wfb = frame_wf;
                for (int cb = 0; cb < 56 && n_walk > 0u; ) {
                    int steps = (n_walk >= 32768u) ? 1 : (n_walk >= 8192u ? 4 : (56 - cb));
                    if (cb + steps > 56) steps = 56 - cb;
                    cnt_walk_steps += (uint64_t)n_walk * (uint64_t)steps;
                    auto tws = prof_mark();
                    uint32_t wblocks = (n_walk + kWfBlockThreads - 1u) / kWfBlockThreads;
                    cudaMemset(wfb.counters + 7, 0, sizeof(uint32_t));
                    if (steps == 1) {
                        wf_cloud_walk_nee_kernel<<<wblocks, kWfBlockThreads>>>(wfb, n_walk, cb);
                        wf_cloud_walk_scatter_kernel<<<wblocks, kWfBlockThreads>>>(wfb, n_walk, cb);
                    } else {
                        wf_cloud_walk_step_kernel<<<wblocks, kWfBlockThreads>>>(wfb, n_walk, cb, steps);
                    }
                    int next_cb = cb + steps;
                    if (next_cb < 56) {
                        cudaMemcpy(h_cnt + 7, wfb.counters + 7, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                        n_walk = h_cnt[7];
                        CloudWalkItem* tmp_w = wfb.walk_q;
                        wfb.walk_q = wfb.walk_next_q;
                        wfb.walk_next_q = tmp_w;
                    } else {
                        n_walk = 0u;
                    }
                    int bkt = cb < 4 ? 0 : (cb < 12 ? 1 : (cb < 28 ? 2 : 3));
                    prof_end(tws, p_walk_b[bkt]);
                    cb = next_cb;
                }
                prof_end(tw, p_walk);
            }
        }

        if (restir) restir_end(wf, n_paths, &wave == &waves.back());

        auto tac = prof_mark();
        if (spectral)
            wf_spectral_accum_kernel<<<blocks((uint32_t)npix, 256u), 256u>>>(wf, (uint32_t)npix, wave_k, (float)params->spp / (float)wave.set_spp);
        wf_accum_wave_kernel<<<(uint32_t)((npix + 255ULL) / 256ULL), 256u>>>(sc->wf, npix, wave_k);
        prof_end(tac, p_acc);
    }

    wf_finalize_kernel<<<(uint32_t)((npix + 255ULL) / 256ULL), 256u>>>(
        sc->wf, npix, params->spp, has_clouds);
    if (spectral) wf_spectral_finish_kernel<<<blocks((uint32_t)npix, 256u), 256u>>>(sc->wf, (uint32_t)npix, params->spp);

    bool need_guide_in_aov = (params->flags & BIGSKY_SIERRA_FLAG_OUTPUT_GUIDE_AOVS) != 0u;
    bool need_guides = (out.guide_albedo != nullptr || out.guide_normal != nullptr ||
                        out.cloud_opacity != nullptr || out.rse != nullptr || need_guide_in_aov);
    if (has_clouds && need_guides) {
        auto tgu = prof_mark();
        cloud_guide_kernel<<<(uint32_t)((npix + kWfBlockThreads - 1ULL) / kWfBlockThreads), kWfBlockThreads>>>(
            sc->wf, npix, proj.eye_offset);
        prof_end(tgu, p_guide);
    }

    cudaError_t err = cudaDeviceSynchronize();
    auto t_tr1 = std::chrono::steady_clock::now();
    sc->last_trace_ms = std::chrono::duration<double, std::milli>(t_tr1 - t_tr0).count();
    if (prof) {
        printf("  [PROFILE ms] (batch_k=%u) gen=%.1f isect=%.1f(%llu) miss=%.1f(%llu) walk=%.1f(%llu/%llu) shade=%.1f(%llu) shd=%.1f(%llu) csun=%.1f(%llu) air=%.1f(%llu) acc=%.1f guide=%.1f\n",
               batch_k, p_gen, p_isect, (unsigned long long)cnt_isect, p_miss, (unsigned long long)cnt_miss,
               p_walk, (unsigned long long)cnt_walk0, (unsigned long long)cnt_walk_steps,
               p_shade, (unsigned long long)cnt_hit, p_shd, (unsigned long long)cnt_shd,
               p_csun, (unsigned long long)cnt_csun, p_air, (unsigned long long)cnt_air, p_acc, p_guide);
        printf("  [BOUNCES ms] isect=[%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f] shd=[%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f] walk=[0..3:%.0f 4..11:%.0f 12..27:%.0f 28..55:%.0f]\n",
               p_isect_b[0], p_isect_b[1], p_isect_b[2], p_isect_b[3], p_isect_b[4], p_isect_b[5], p_isect_b[6],
               p_shd_b[0], p_shd_b[1], p_shd_b[2], p_shd_b[3], p_shd_b[4], p_shd_b[5], p_shd_b[6],
               p_walk_b[0], p_walk_b[1], p_walk_b[2], p_walk_b[3]);
    }
    if (err != cudaSuccess || rt_failed) {
        fprintf(stderr, "bigsky_cuda: render failed: %s\n",
                rt_failed ? OptixRuntime::get().reason().c_str() : cudaGetErrorString(err));
        return -6;
    }

    if (needs.history) {
        std::swap(sc->wf.restir.history_surfaces, sc->wf.restir.next_surfaces);
        std::swap(sc->wf.restir.history_samples, sc->wf.restir.next_samples);
        sc->history_valid = true;
        sc->history_width = params->width;
        sc->history_height = params->height;
        sc->history_sky = sky_key;
        std::copy_n(params->anchor, 3, sc->history_anchor);
    }

    unsigned long long h_rays = 0ULL;
    cudaMemcpy(&h_rays, sc->wf.total_rays, sizeof(h_rays), cudaMemcpyDeviceToHost);
    sc->last_total_rays = (uint64_t)h_rays + host_rays;

    /* 4. Download requested output buffers */
    size_t f1 = (size_t)npix * sizeof(float);
    size_t f3 = (size_t)npix * 3u * sizeof(float);
    size_t u1 = (size_t)npix * sizeof(uint32_t);
    if (out.rgb_hdr)       cudaMemcpy(out.rgb_hdr, sc->wf.acc_rgb, f3, cudaMemcpyDeviceToHost);
    if (out.nir)           cudaMemcpy(out.nir, sc->wf.acc_nir, f1, cudaMemcpyDeviceToHost);
    if (out.albedo)        cudaMemcpy(out.albedo, need_guide_in_aov ? sc->wf.acc_guide_albedo : sc->wf.acc_albedo, f3, cudaMemcpyDeviceToHost);
    if (out.normal)        cudaMemcpy(out.normal, need_guide_in_aov ? sc->wf.acc_guide_normal : sc->wf.acc_normal, f3, cudaMemcpyDeviceToHost);
    if (out.depth)         cudaMemcpy(out.depth, sc->wf.out_depth, f1, cudaMemcpyDeviceToHost);
    if (out.part_id)       cudaMemcpy(out.part_id, sc->wf.out_part_id, u1, cudaMemcpyDeviceToHost);
    if (out.inst_id)       cudaMemcpy(out.inst_id, sc->wf.out_inst_id, u1, cudaMemcpyDeviceToHost);
    if (out.guide_albedo)  cudaMemcpy(out.guide_albedo, sc->wf.acc_guide_albedo, f3, cudaMemcpyDeviceToHost);
    if (out.guide_normal)  cudaMemcpy(out.guide_normal, sc->wf.acc_guide_normal, f3, cudaMemcpyDeviceToHost);
    if (out.cloud_opacity) cudaMemcpy(out.cloud_opacity, sc->wf.out_cloud_op, f1, cudaMemcpyDeviceToHost);
    if (out.thermal_k) {
        std::vector<double> sum(npix);
        cudaMemcpy(sum.data(), sc->wf.lwir_sum, npix * sizeof(double), cudaMemcpyDeviceToHost);
        for (uint64_t i = 0; i < npix; ++i) out.thermal_k[i] = lwir_kelvin((float)(sum[i] / params->spp));
    }
    if (out.spectral)      cudaMemcpy(out.spectral, sc->wf.acc_spectral, npix * kSpectralBands * sizeof(float), cudaMemcpyDeviceToHost);
    if (out.rse)           cudaMemcpy(out.rse, sc->wf.out_rse, f1, cudaMemcpyDeviceToHost);

    return 0;
}

} // namespace
} // namespace sierra_cuda

/* ============================================================================
 * Public C11 API Implementations
 * ============================================================================ */

extern "C" {

void bigsky_cuda_sierra_init_params(
    int32_t                   atmo_preset,
    BigskySierraRenderParams* out_params)
{
    if (!out_params) return;
    memset(out_params, 0, sizeof(*out_params));
    out_params->width = 960u;
    out_params->height = 540u;
    out_params->spp = 32u;
    out_params->max_bounces = 6u;
    out_params->seed = 1337ULL;
    out_params->cam_pos[0] = 12.0; out_params->cam_pos[1] = -14.0; out_params->cam_pos[2] = 4.5;
    out_params->cam_look[0] = 0.0; out_params->cam_look[1] = 0.0;  out_params->cam_look[2] = 2.5;
    out_params->cam_up[0] = 0.0f;  out_params->cam_up[1] = 0.0f;   out_params->cam_up[2] = 1.0f;
    out_params->vfov_deg = 38.0f;
    out_params->pixel_aspect = 1.0f;
    out_params->sun_elevation_deg = (atmo_preset == BIGSKY_SIERRA_ATMO_GOLDEN) ? 6.0f : 24.0f;
    out_params->sun_azimuth_deg = 135.0f;
    out_params->turbidity = 2.4f;
    out_params->sun_intensity = 1.0f;
    out_params->sky_intensity = 1.0f;
    out_params->haze_density = 0.00035f;
    out_params->sun_angular_radius_deg = 0.35f;
    out_params->atmo = sierra_cuda::make_sierra_atmo_preset(atmo_preset);
}

uint64_t bigsky_cuda_sierra_upload_scene(const BigskyGpuSceneExport* ex) {
    using namespace sierra_cuda;
    if (!ex || ex->prototype_count == 0u || ex->material_count == 0u || !ex->materials) return 0ULL;
    if (!cuda_available()) return 0ULL;
    ensure_gpu_globals_init();
    auto t0 = std::chrono::steady_clock::now();

    HostScene hs{};
    bool any_normals = false, any_tangents = false, any_uvs = false, any_attrs = false, any_valb = false;
    std::vector<GpuMeshDescDev> h_meshes;
    for (uint32_t i = 0; i < ex->mesh_count; ++i) {
        const BigskyGpuMeshDesc& m = ex->meshes[i];
        HostMesh hm{};
        hm.src.positions = ex->positions + m.vert_start * 3ULL;
        hm.src.indices = ex->tri_indices + m.tri_start * 3ULL;
        hm.src.face_materials = m.has_face_materials ? ex->tri_face_materials + m.tri_start : nullptr;
        hm.src.vert_count = m.vert_count;
        hm.src.tri_count = m.tri_count;
        hm.src.default_material = m.default_material;
        hm.vert_start = m.vert_start;
        hm.tri_start = m.tri_start;
        hs.meshes.push_back(hm);
        any_normals  |= (m.has_normals != 0u);
        any_tangents |= (m.has_tangents != 0u);
        any_uvs      |= (m.has_uvs != 0u);
        any_attrs    |= (m.has_attrs != 0u);
        any_valb     |= (m.has_vertex_albedo != 0u);
        GpuMeshDescDev d{};
        d.vert_start = m.vert_start;
        d.tri_start = m.tri_start;
        d.default_material = m.default_material;
        d.default_part = m.default_part;
        d.flags = (m.has_normals ? 1u : 0u) | (m.has_tangents ? 2u : 0u) |
                  (m.has_uvs ? 4u : 0u) | (m.has_attrs ? 8u : 0u) |
                  (m.has_vertex_albedo ? 16u : 0u) | (m.double_sided ? 32u : 0u);
        d.albedo_blend = m.albedo_blend;
        h_meshes.push_back(d);
    }
    for (uint32_t i = 0; i < ex->curve_set_count; ++i) {
        const BigskyGpuCurveSetDesc& c = ex->curve_sets[i];
        HostCurves hc{};
        hc.src = {ex->curve_vertices + c.vert_start * 4ULL, ex->curve_indices + c.seg_start,
                  c.has_tints ? ex->curve_tints + c.vert_start : nullptr, c.has_v ? ex->curve_v + c.vert_start : nullptr,
                  c.vert_count, c.seg_count, c.material, c.part, c.curve_type, BIGSKY_GPU_NO_INDEX};
        hc.vert_start = c.vert_start;
        hc.seg_start = c.seg_start;
        hs.curves.push_back(hc);
    }
    hs.protos = ex->prototypes;
    hs.children = ex->child_instances;
    hs.roots = ex->root_instances;
    hs.materials = ex->materials;
    hs.proto_count = ex->prototype_count;
    hs.child_count = ex->child_instance_count;
    hs.root_count = ex->root_instance_count;
    hs.material_count = ex->material_count;
    hs.scene_mat_count = ex->scene_mat_count;
    hs.verts = ex->total_mesh_verts;
    hs.tris = ex->total_mesh_tris;
    hs.curve_verts = ex->total_curve_verts;
    hs.curve_segs = ex->total_curve_segs;

    SierraSceneGpu* sc = new SierraSceneGpu();
    MeshMaterials uses = collect_mesh_materials(hs);
    std::vector<GpuGlassTri> h_glass_tris;
    classify_materials(hs, uses, sc, h_glass_tris);
    uint64_t& vram = sc->vram_bytes;
    bool ok = upload_common(hs, uses, h_glass_tris, true, sc);
    ok &= gpu_alloc_copy(sc->d_meshes, h_meshes.data(), h_meshes.size(), vram);
    ok &= gpu_alloc_copy(sc->d_positions, ex->positions, (size_t)ex->total_mesh_verts * 3u, vram);
    if (any_normals)  ok &= gpu_alloc_copy(sc->d_normals, ex->normals, (size_t)ex->total_mesh_verts * 3u, vram);
    if (any_tangents) ok &= gpu_alloc_copy(sc->d_tangents, ex->tangents, (size_t)ex->total_mesh_verts * 3u, vram);
    if (any_uvs)      ok &= gpu_alloc_copy(sc->d_uvs, ex->uvs, (size_t)ex->total_mesh_verts * 2u, vram);
    if (any_attrs)    ok &= gpu_alloc_copy(sc->d_attrs, ex->attrs, (size_t)ex->total_mesh_verts * 8u, vram);
    if (any_valb)     ok &= gpu_alloc_copy(sc->d_vertex_albedo, ex->vertex_albedo, (size_t)ex->total_mesh_verts * 4u, vram);
    ok &= gpu_alloc_copy(sc->d_tri_face_materials, ex->tri_face_materials, (size_t)ex->total_mesh_tris, vram);
    ok &= gpu_alloc_copy(sc->d_tri_face_parts, ex->tri_face_parts, (size_t)ex->total_mesh_tris, vram);
    ok &= gpu_alloc_copy(sc->d_materials, ex->materials, (size_t)ex->material_count, vram);
    /* This export doesn't say which anchor frames will use. Near the origin is close enough for a guide. */
    const double origin[3] = {};
    ok = ok && build_emitters(hs, uses, origin, sc);
    if (!ok) {
        delete sc;
        return 0ULL;
    }
    sc->last_bvh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return register_scene(sc);
}

uint64_t bigsky_cuda_sierra_upload_tile(const BigskyGpuTileExport* ex) {
    using namespace sierra_cuda;
    if (!ex || ex->prototype_count == 0u || ex->material_count == 0u || !ex->materials) return 0ULL;
    if (!cuda_available()) return 0ULL;
    ensure_gpu_globals_init();
    auto t0 = std::chrono::steady_clock::now();

    HostScene hs{};
    hs.packed = true;
    for (uint32_t i = 0; i < ex->mesh_count; ++i) {
        hs.meshes.push_back({ex->meshes[i], hs.verts, hs.tris});
        hs.verts += ex->meshes[i].vert_count;
        hs.tris += ex->meshes[i].tri_count;
    }
    for (uint32_t i = 0; i < ex->curve_set_count; ++i) {
        hs.curves.push_back({ex->curve_sets[i], hs.curve_verts, hs.curve_segs});
        hs.curve_verts += ex->curve_sets[i].vert_count;
        hs.curve_segs += ex->curve_sets[i].seg_count;
    }
    hs.protos = ex->prototypes;
    hs.children = ex->child_instances;
    hs.roots = ex->root_instances;
    hs.materials = ex->materials;
    hs.proto_count = ex->prototype_count;
    hs.child_count = ex->child_instance_count;
    hs.root_count = ex->root_instance_count;
    hs.material_count = ex->material_count;
    hs.scene_mat_count = ex->scene_mat_count;

    MeshMaterials uses = collect_mesh_materials(hs);
    /* GpuTriLeaf::flags holds 20 bits of material and 11 of part. */
    bool fits = hs.verts < BIGSKY_GPU_NO_INDEX && hs.tris < 0x80000000ULL;
    for (size_t i = 0; i < hs.meshes.size(); ++i) {
        const BigskyGpuTileMesh& m = hs.meshes[i].src;
        for (const MaterialUse& use : uses[i]) fits &= use.id < (1u << 20);
        if (m.face_parts) fits &= std::all_of(m.face_parts, m.face_parts + m.tri_count, [](uint16_t p) { return p < 2048u; });
        else fits &= m.default_part < 2048u;
    }
    if (!fits) return 0ULL;

    std::vector<BigskySierraMaterial> h_materials(ex->materials, ex->materials + ex->material_count);
    for (uint32_t i = 0; i < ex->material_count; ++i) {
        int32_t t = ex->material_textures ? ex->material_textures[i] : -1;
        h_materials[i].tex_idx = t >= 0 && ex->textures[t].flags ? t : -1;
    }

    SierraSceneGpu* sc = nullptr;
    bool rt = requested_backend() != Backend::Bvh && OptixRuntime::get().ok();
    for (;; rt = false) {
        sc = new SierraSceneGpu();
        sc->packed = 1;
        sc->optix_failed = !rt; /* or the first frame would try the RT cores again */
        sc->tile_raster_count = ex->raster_count;
        if (ex->bounds_max[0] > ex->bounds_min[0] && ex->bounds_max[1] > ex->bounds_min[1]) {
            sc->tile_world_min[0] = ex->bounds_min[0];
            sc->tile_world_min[1] = ex->bounds_min[1];
            sc->tile_world_max[0] = ex->bounds_max[0];
            sc->tile_world_max[1] = ex->bounds_max[1];
            sc->has_tile_bounds = true;
        }
        for (const auto& m : h_materials) sc->material_textures.push_back(m.tex_idx);
        std::vector<GpuGlassTri> h_glass_tris;
        classify_materials(hs, uses, sc, h_glass_tris);
        bool ok = upload_common(hs, uses, h_glass_tris, !rt, sc) && upload_packed(*ex, hs, uses, sc) &&
                  gpu_alloc_copy(sc->d_materials, h_materials.data(), h_materials.size(), sc->vram_bytes) &&
                  build_emitters(hs, uses, ex->anchor, sc);
        if (ok && (!rt || ensure_optix(sc))) break;
        delete sc;
        if (!rt) return 0ULL;
        (void)cudaGetLastError(); /* or the second attempt would fail on the first one's allocation error */
    }
    sc->last_bvh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return register_scene(sc);
}

void bigsky_cuda_sierra_free_scene(uint64_t handle) {
    using namespace sierra_cuda;
    if (handle == 0ULL) return;
    SierraSceneGpu* sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sierra_mutex);
        auto it = g_sierra_scenes.find(handle);
        if (it != g_sierra_scenes.end()) {
            sc = it->second;
            g_sierra_scenes.erase(it);
        }
    }
    delete sc;
}

int32_t bigsky_cuda_sierra_render_ex(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_rgb_hdr,
    float*                          out_nir,
    float*                          out_albedo,
    float*                          out_normal,
    float*                          out_depth,
    uint32_t*                       out_part_id,
    uint32_t*                       out_inst_id,
    float*                          out_guide_albedo,
    float*                          out_guide_normal,
    float*                          out_cloud_opacity,
    float*                          out_rse)
{
    sierra_cuda::FrameOutputs out{};
    out.rgb_hdr = out_rgb_hdr;
    out.nir = out_nir;
    out.albedo = out_albedo;
    out.normal = out_normal;
    out.depth = out_depth;
    out.part_id = out_part_id;
    out.inst_id = out_inst_id;
    out.guide_albedo = out_guide_albedo;
    out.guide_normal = out_guide_normal;
    out.cloud_opacity = out_cloud_opacity;
    out.rse = out_rse;
    return sierra_cuda::render_frame(gpu_scene, params, out);
}

int32_t bigsky_cuda_sierra_render(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_rgb_hdr,
    float*                          out_nir,
    float*                          out_albedo,
    float*                          out_normal,
    float*                          out_depth,
    uint32_t*                       out_part_id,
    uint32_t*                       out_inst_id)
{
    return bigsky_cuda_sierra_render_ex(
        gpu_scene, params, out_rgb_hdr, out_nir, out_albedo, out_normal,
        out_depth, out_part_id, out_inst_id, nullptr, nullptr, nullptr, nullptr);
}

int32_t bigsky_cuda_sierra_render_spectral16(
    uint64_t                        gpu_scene,
    const BigskySierraRenderParams* params,
    float*                          out_radiance16,
    float*                          out_rgb_hdr,
    float*                          out_nir,
    float*                          out_thermal_k)
{
    if (!out_radiance16) return -1;
    sierra_cuda::FrameOutputs out{};
    out.spectral = out_radiance16;
    out.rgb_hdr = out_rgb_hdr;
    out.nir = out_nir;
    out.thermal_k = out_thermal_k;
    return sierra_cuda::render_frame(gpu_scene, params, out);
}

int32_t bigsky_cuda_sierra_set_previous_view_proj(uint64_t gpu_scene, const double world_to_clip[16]) {
    using namespace sierra_cuda;
    std::lock_guard<std::mutex> lock(g_sierra_mutex);
    auto it = g_sierra_scenes.find(gpu_scene);
    if (it == g_sierra_scenes.end()) return -2;
    std::lock_guard<std::mutex> op_lock(it->second->op_mutex);
    it->second->has_previous_clip = world_to_clip != nullptr;
    if (world_to_clip) std::copy_n(world_to_clip, 16, it->second->previous_clip);
    else it->second->history_valid = false;
    return 0;
}

float bigsky_cuda_sierra_metered_exposure(
    uint32_t     w,
    uint32_t     h,
    const float* hdr_rgb,
    float        incident_lum)
{
    using namespace sierra_cuda;
    size_t n = (size_t)w * (size_t)h;
    if (n == 0u || !hdr_rgb) return 0.0f;
    std::vector<float> lum(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float l = fmaxf(1e-5f, 0.2126f * hdr_rgb[i * 3 + 0] +
                               0.7152f * hdr_rgb[i * 3 + 1] +
                               0.0722f * hdr_rgb[i * 3 + 2]);
        lum[i] = l;
        sum += log2((double)l);
    }
    auto bring = [&](double quantile, float to) -> float {
        auto at = lum.begin() + (ptrdiff_t)(quantile * (double)(lum.size() - 1u));
        std::nth_element(lum.begin(), at, lum.end());
        return log2f(to / *at);
    };
    float reflected = (float)(log2(0.18) - sum / (double)n);
    if (!(incident_lum > 0.0f)) return fmaxf(reflected, bring(0.99, 1.0f));
    float open = -log2f(incident_lum);
    float reading = lerpf(reflected, open, 0.4f);
    float whites = fminf(bring(0.995, 2.2f), open + 1.1f);
    float ev = fmaxf(fmaxf(reading, bring(0.5, 0.09f)), fmaxf(whites, bring(0.04, 0.0085f)));
    return fminf(ev, fminf(bring(0.5, 0.28f), reading + 1.5f));
}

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
    float*       io_denoised_nir_opt)
{
    using namespace sierra_cuda;
    size_t n = (size_t)w * (size_t)h;
    if (n == 0u || !raw_hdr_rgb || !depth || !rse || !io_denoised_rgb) return -1;
    if (spp < 24u) return 0;

    float weight = orthographic
        ? smoothstep(12.0f, 32.0f, (float)spp) * 0.94f
        : smoothstep(20.0f, 44.0f, (float)spp) * 0.45f;
    float rse_lo = orthographic ? 0.18f : 0.03f;
    float rse_hi = orthographic ? 0.42f : 0.12f;

    float level = 1.0f;
    if (!orthographic) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            SVec3 c{io_denoised_rgb[i * 3 + 0], io_denoised_rgb[i * 3 + 1], io_denoised_rgb[i * 3 + 2]};
            sum += log((double)fmaxf(1e-5f, luminance(c)));
        }
        level = fminf(1.0f, (float)exp(sum / (double)n) / 0.15f);
    }

    for (size_t i = 0; i < n; ++i) {
        if (has_clouds && depth[i] == 0.0f) continue;
        SVec3 raw_c{raw_hdr_rgb[i * 3 + 0], raw_hdr_rgb[i * 3 + 1], raw_hdr_rgb[i * 3 + 2]};
        SVec3 den_c{io_denoised_rgb[i * 3 + 0], io_denoised_rgb[i * 3 + 1], io_denoised_rgb[i * 3 + 2]};
        float keep = weight * (1.0f - smoothstep(rse_lo, rse_hi, rse[i] / (luminance(raw_c) + 0.03f * level)));
        SVec3 capped = vmin(raw_c, vmax(den_c * 2.5f, SVec3(0.15f * level)));
        SVec3 out = lerp(den_c, capped, keep);
        io_denoised_rgb[i * 3 + 0] = out.x;
        io_denoised_rgb[i * 3 + 1] = out.y;
        io_denoised_rgb[i * 3 + 2] = out.z;
        if (raw_nir_opt && io_denoised_nir_opt) {
            float rn = fminf(raw_nir_opt[i], fmaxf(io_denoised_nir_opt[i] * 2.5f, 0.15f * level));
            io_denoised_nir_opt[i] = lerpf(io_denoised_nir_opt[i], rn, keep);
        }
    }
    return 0;
}

int32_t bigsky_cuda_sierra_tonemap_agx(
    uint32_t     w,
    uint32_t     h,
    const float* hdr_rgb,
    float        exposure_ev,
    float        contrast,
    uint8_t*     out_rgb8)
{
    using namespace sierra_cuda;
    if (w == 0u || h == 0u || !hdr_rgb || !out_rgb8) return -1;
    uint64_t n = (uint64_t)w * (uint64_t)h;
    float scale = exp2f(exposure_ev);
    float c_val = (contrast > 0.0f && isfinite(contrast)) ? contrast : 1.0f;
    float grey = 0.18f * exp2f(-exposure_ev);

    float* d_hdr = nullptr;
    uint8_t* d_out = nullptr;
    if (cudaMalloc(&d_hdr, (size_t)n * 3u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out, (size_t)n * 3u * sizeof(uint8_t)) != cudaSuccess) {
        cudaFree(d_hdr);
        cudaFree(d_out);
        return -2;
    }
    cudaMemcpy(d_hdr, hdr_rgb, (size_t)n * 3u * sizeof(float), cudaMemcpyHostToDevice);
    uint32_t threads = 256u;
    uint32_t blocks = (uint32_t)((n + threads - 1ULL) / threads);
    tonemap_agx_kernel<<<blocks, threads>>>(n, d_hdr, scale, c_val, grey, d_out);
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
        cudaMemcpy(out_rgb8, d_out, (size_t)n * 3u * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_hdr);
    cudaFree(d_out);
    return err == cudaSuccess ? 0 : -3;
}

int32_t bigsky_cuda_sierra_last_stats(
    uint64_t  gpu_scene,
    double*   out_bvh_ms,
    double*   out_sky_ms,
    double*   out_trace_ms,
    uint64_t* out_total_rays,
    uint64_t* out_vram_bytes)
{
    using namespace sierra_cuda;
    SierraSceneGpu* sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sierra_mutex);
        auto it = g_sierra_scenes.find(gpu_scene);
        if (it != g_sierra_scenes.end()) sc = it->second;
    }
    if (!sc) return -1;
    if (out_bvh_ms)     *out_bvh_ms     = sc->last_bvh_ms;
    if (out_sky_ms)     *out_sky_ms     = sc->last_sky_ms;
    if (out_trace_ms)   *out_trace_ms   = sc->last_trace_ms;
    if (out_total_rays) *out_total_rays = sc->last_total_rays;
    if (out_vram_bytes) *out_vram_bytes = sc->vram_bytes;
    return 0;
}

void bigsky_cuda_sierra_ultra_defaults(BigskySierraUltraConfig* out_cfg) {
    if (!out_cfg) return;
    sierra_cuda::fill_ultra_defaults(*out_cfg);
}

int32_t bigsky_cuda_sierra_set_ultra(
    uint64_t                       gpu_scene,
    const BigskySierraUltraConfig* cfg,
    const void*                    causal_cells_opt)
{
    using namespace sierra_cuda;
    if (!cfg) return -1;
    SierraSceneGpu* sc = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sierra_mutex);
        auto it = g_sierra_scenes.find(gpu_scene);
        if (it != g_sierra_scenes.end()) sc = it->second;
    }
    if (!sc) return -2;
    std::lock_guard<std::mutex> op_lock(sc->op_mutex);
    sc->ultra_cfg = *cfg;
    sc->has_ultra_cfg = true;
    sc->cloud_shadow_key = 0ULL;
    if (causal_cells_opt && cfg->causal_nx >= 2u && cfg->causal_ny >= 2u && cfg->causal_cell_m > 0.0f) {
        size_t n = (size_t)cfg->causal_nx * (size_t)cfg->causal_ny;
        cudaFree(sc->d_causal_cells);
        sc->d_causal_cells = nullptr;
        if (cudaMalloc(&sc->d_causal_cells, n * sizeof(BigskyCausalCell)) != cudaSuccess) return -3;
        if (cudaMemcpy(sc->d_causal_cells, causal_cells_opt, n * sizeof(BigskyCausalCell), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(sc->d_causal_cells);
            sc->d_causal_cells = nullptr;
            return -4;
        }
        sc->causal_hdr.origin_x = cfg->causal_origin_x;
        sc->causal_hdr.origin_y = cfg->causal_origin_y;
        sc->causal_hdr.cell_m = cfg->causal_cell_m;
        sc->causal_hdr.nx = cfg->causal_nx;
        sc->causal_hdr.ny = cfg->causal_ny;
        sc->causal_hdr.flags = BIGSKY_CAUSAL_HAS_HYDRO | BIGSKY_CAUSAL_HAS_SOLAR | BIGSKY_CAUSAL_HAS_TRAFFIC;
        sc->causal_is_external = true;
    } else if (!causal_cells_opt && sc->causal_is_external) {
        cudaFree(sc->d_causal_cells);
        sc->d_causal_cells = nullptr;
        sc->causal_is_external = false;
    }
    return 0;
}

} // extern "C"

#endif /* SIERRA_OPTIX_PROGRAMS */
