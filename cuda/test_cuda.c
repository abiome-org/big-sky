#define _POSIX_C_SOURCE 200809L

#include "bigsky_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/* ============================================================================
 * Helpers: Row-Major Mat4f, Materials, Meshes, & Binary BVH Builder
 * ============================================================================ */

static void mat4_identity(float m[16]) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_translate_scale(float m[16], float tx, float ty, float tz, float sx, float sy, float sz) {
    mat4_identity(m);
    m[0] = sx; m[5] = sy; m[10] = sz;
    m[3] = tx; m[7] = ty; m[11] = tz;
}

static void mat4_inv_translate_scale(float m[16], float tx, float ty, float tz, float sx, float sy, float sz) {
    mat4_identity(m);
    float isx = 1.0f / sx, isy = 1.0f / sy, isz = 1.0f / sz;
    m[0] = isx; m[5] = isy; m[10] = isz;
    m[3] = -tx * isx; m[7] = -ty * isy; m[11] = -tz * isz;
}

static BigskyMaterial make_material(
    uint32_t id, uint32_t mat_class, uint32_t micro,
    float r, float g, float b, float nir, float swir1, float swir2,
    float rough, float metal, float ior, float emiss, float temp_k)
{
    BigskyMaterial m;
    memset(&m, 0, sizeof(m));
    m.id = id;
    m.mat_class = mat_class;
    m.micro_detail = micro;
    float spec[16] = {
        b * 0.88f, b, b * 0.58f + g * 0.42f, b * 0.15f + g * 0.85f, g,
        g * 0.45f + r * 0.55f, r, r * 0.82f + nir * 0.18f, r * 0.48f + nir * 0.52f,
        r * 0.14f + nir * 0.86f, nir, nir * 0.96f, swir1, swir2, swir2 * 0.55f, 0.05f
    };
    memcpy(m.reflectance, spec, sizeof(spec));
    if (mat_class == BIGSKY_MAT_CLASS_THIN_FOLIAGE) {
        for (int i = 0; i < 16; ++i) m.transmittance[i] = spec[i] * 0.65f;
        m.coat_weight = 0.22f;
        m.coat_roughness = 0.18f;
    } else if (mat_class == BIGSKY_MAT_CLASS_THIN_GLASS) {
        for (int i = 0; i < 16; ++i) m.transmittance[i] = 0.72f;
    }
    m.roughness = rough;
    m.metallic = metal;
    m.ior = ior;
    m.bump_strength = 0.18f;
    m.bump_scale = 4.0f;
    m.moisture_darkening = 0.42f;
    m.thermal_emissivity = emiss;
    m.base_temp_k = temp_k;
    return m;
}

static BigskyTriPrim make_tri(
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    float x2, float y2, float z2,
    uint32_t mat_id, uint32_t sem_id)
{
    BigskyTriPrim t;
    memset(&t, 0, sizeof(t));
    t.v0[0] = x0; t.v0[1] = y0; t.v0[2] = z0;
    t.v1[0] = x1; t.v1[1] = y1; t.v1[2] = z1;
    t.v2[0] = x2; t.v2[1] = y2; t.v2[2] = z2;
    float e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
    float e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len > 1e-12f) { nx /= len; ny /= len; nz /= len; } else { nx = 0.0f; ny = 0.0f; nz = 1.0f; }
    t.n0[0] = t.n1[0] = t.n2[0] = nx;
    t.n0[1] = t.n1[1] = t.n2[1] = ny;
    t.n0[2] = t.n1[2] = t.n2[2] = nz;
    t.uv1[0] = 1.0f; t.uv2[1] = 1.0f;
    t.mat_id = mat_id;
    t.sem_id = sem_id;
    return t;
}

/* Simple recursive midpoint BVH builder for TLAS/BLAS arrays */
typedef struct Box3 {
    float mn[3], mx[3];
} Box3;

static Box3 box_empty(void) {
    Box3 b = {{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}};
    return b;
}

static Box3 box_union_pt(Box3 b, float x, float y, float z) {
    if (x < b.mn[0]) b.mn[0] = x;
    if (y < b.mn[1]) b.mn[1] = y;
    if (z < b.mn[2]) b.mn[2] = z;
    if (x > b.mx[0]) b.mx[0] = x;
    if (y > b.mx[1]) b.mx[1] = y;
    if (z > b.mx[2]) b.mx[2] = z;
    return b;
}

static Box3 box_union(Box3 a, Box3 b) {
    for (int k = 0; k < 3; ++k) {
        if (b.mn[k] < a.mn[k]) a.mn[k] = b.mn[k];
        if (b.mx[k] > a.mx[k]) a.mx[k] = b.mx[k];
    }
    return a;
}

static uint32_t build_bvh_rec(
    const Box3* prim_boxes, uint32_t* indices, uint32_t start, uint32_t count,
    BigskyBvhNode* nodes, uint32_t* node_count)
{
    uint32_t my_idx = (*node_count)++;
    Box3 bounds = box_empty();
    Box3 cent_bounds = box_empty();
    for (uint32_t i = 0; i < count; ++i) {
        Box3 pb = prim_boxes[indices[start + i]];
        bounds = box_union(bounds, pb);
        cent_bounds = box_union_pt(cent_bounds,
            0.5f * (pb.mn[0] + pb.mx[0]),
            0.5f * (pb.mn[1] + pb.mx[1]),
            0.5f * (pb.mn[2] + pb.mx[2]));
    }
    BigskyBvhNode* nd = &nodes[my_idx];
    memcpy(nd->min, bounds.mn, 12);
    memcpy(nd->max, bounds.mx, 12);
    nd->pad = 0u;

    if (count <= 4u) {
        nd->left_first = start;
        nd->right_child = 0u;
        nd->prim_count = count;
        return my_idx;
    }

    int axis = 0;
    float ex = cent_bounds.mx[0] - cent_bounds.mn[0];
    float ey = cent_bounds.mx[1] - cent_bounds.mn[1];
    float ez = cent_bounds.mx[2] - cent_bounds.mn[2];
    if (ey > ex && ey >= ez) axis = 1;
    else if (ez > ex && ez > ey) axis = 2;

    float mid = 0.5f * (cent_bounds.mn[axis] + cent_bounds.mx[axis]);
    uint32_t i = start, j = start + count;
    while (i < j) {
        Box3 pb = prim_boxes[indices[i]];
        float c = 0.5f * (pb.mn[axis] + pb.mx[axis]);
        if (c < mid) {
            ++i;
        } else {
            --j;
            uint32_t tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }
    }
    uint32_t left_cnt = i - start;
    if (left_cnt == 0u || left_cnt == count) left_cnt = count / 2u;

    uint32_t lc = build_bvh_rec(prim_boxes, indices, start, left_cnt, nodes, node_count);
    uint32_t rc = build_bvh_rec(prim_boxes, indices, start + left_cnt, count - left_cnt, nodes, node_count);
    nodes[my_idx].left_first = lc;
    nodes[my_idx].right_child = rc;
    nodes[my_idx].prim_count = 0u;
    return my_idx;
}

static BigskyAtmoParams default_atmo(void) {
    BigskyAtmoParams a;
    memset(&a, 0, sizeof(a));
    float s = 1.0f / sqrtf(0.55f * 0.55f + 0.35f * 0.35f + 0.75f * 0.75f);
    a.sun_dir[0] = 0.55f * s; a.sun_dir[1] = 0.35f * s; a.sun_dir[2] = 0.75f * s;
    a.haze_od = 0.14f;
    a.sun_rgb[0] = 3.2f; a.sun_rgb[1] = 3.1f; a.sun_rgb[2] = 2.9f;
    a.sun_nir = 2.1f; a.sun_swir1 = 0.65f; a.sun_swir2 = 0.25f;
    a.sky_rgb[0] = 0.18f; a.sky_rgb[1] = 0.36f; a.sky_rgb[2] = 0.72f;
    a.sky_nir = 0.08f;
    a.cloud_cov = 0.38f;
    a.cloud_alt_m = 2200.0f;
    a.cloud_thick_m = 900.0f;
    a.cloud_scale_m = 1200.0f;
    a.cloud_od = 6.0f;
    a.cloud_wind_x = 12.0f;
    a.cloud_wind_y = 4.0f;
    a.earth_radius_m = 6371008.7714f;
    a.datum_elev_m = 1200.0f;
    a.flags = 0u;
    a.cloud_seed = 0x123456789abcdef0ull;
    return a;
}

/* ============================================================================
 * Test 1: Exact BVH Hit Distance, Normal, Material, Instance ID, Spectral+Thermal
 * ============================================================================ */

static int test_exact_bvh_and_spectral(void) {
    /* 1 prototype BLAS: unit horizontal quad at z=0 in [-1,1]x[-1,1], plus tilted ramp */
    BigskyTriPrim tris[2] = {
        make_tri(-1.0f, -1.0f, 0.0f,  1.0f, -1.0f, 0.0f,  1.0f, 1.0f, 0.0f, 1u, 6u),
        make_tri(-1.0f, -1.0f, 0.0f,  1.0f,  1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 1u, 6u)
    };
    BigskyBvhNode blas_nodes[1];
    memset(blas_nodes, 0, sizeof(blas_nodes));
    blas_nodes[0].min[0] = -1.0f; blas_nodes[0].min[1] = -1.0f; blas_nodes[0].min[2] = -0.01f;
    blas_nodes[0].max[0] =  1.0f; blas_nodes[0].max[1] =  1.0f; blas_nodes[0].max[2] =  0.01f;
    blas_nodes[0].left_first = 0u;
    blas_nodes[0].prim_count = 2u;

    uint32_t blas_node_off[1] = {0u};
    uint32_t blas_tri_off[1]  = {0u};

    BigskyMaterial mats[3];
    mats[0] = make_material(0u, BIGSKY_MAT_CLASS_DIELECTRIC, BIGSKY_MICRO_NONE,
                            0.35f, 0.35f, 0.35f, 0.35f, 0.30f, 0.25f, 0.7f, 0.0f, 1.5f, 0.94f, 294.0f);
    mats[1] = make_material(1u, BIGSKY_MAT_CLASS_THIN_FOLIAGE, BIGSKY_MICRO_NONE,
                            0.06f, 0.14f, 0.05f, 0.52f, 0.20f, 0.10f, 0.5f, 0.0f, 1.48f, 0.98f, 300.0f);
    mats[2] = make_material(2u, BIGSKY_MAT_CLASS_EMISSIVE, BIGSKY_MICRO_NONE,
                            0.05f, 0.03f, 0.02f, 0.06f, 0.05f, 0.04f, 0.85f, 0.0f, 1.5f, 0.98f, 1080.0f);

    uint64_t scene = bigsky_cuda_scene_upload(
        tris, 2u, blas_nodes, 1u, blas_node_off, blas_tri_off, 1u, mats, 3u);
    CHECK(scene != 0u, "bigsky_cuda_scene_upload failed");

    /* Instance 0: at z=0, scale 10x10 (vegetated ground, inst_id=42, sem_id=11)
     * Instance 1: hot fire slab at z=5, scale 2x2 (mat_override=2, inst_id=99, sem_id=20) */
    BigskyInstanceDesc insts[2];
    memset(insts, 0, sizeof(insts));
    insts[0].blas_id = 0u; insts[0].instance_id = 42u;
    insts[0].mat_override = 1u; insts[0].sem_override = 11u;
    mat4_translate_scale(insts[0].local_to_world, 0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 1.0f);
    mat4_inv_translate_scale(insts[0].world_to_local, 0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 1.0f);
    insts[0].tint_r = insts[0].tint_g = insts[0].tint_b = 1.0f;

    insts[1].blas_id = 0u; insts[1].instance_id = 99u;
    insts[1].mat_override = 2u; insts[1].sem_override = 20u;
    mat4_translate_scale(insts[1].local_to_world, 5.0f, 0.0f, 5.0f, 2.0f, 2.0f, 1.0f);
    mat4_inv_translate_scale(insts[1].world_to_local, 5.0f, 0.0f, 5.0f, 2.0f, 2.0f, 1.0f);
    insts[1].tint_r = insts[1].tint_g = insts[1].tint_b = 1.0f;
    insts[1].temp_k = 1080.0f;

    Box3 ibox[2] = {
        {{-10.0f, -10.0f, -0.1f}, {10.0f, 10.0f, 0.1f}},
        {{  3.0f,  -2.0f,  4.9f}, { 7.0f,  2.0f, 5.1f}}
    };
    uint32_t tlas_idx[2] = {0u, 1u};
    BigskyBvhNode tlas_nodes[4];
    uint32_t tlas_cnt = 0u;
    build_bvh_rec(ibox, tlas_idx, 0u, 2u, tlas_nodes, &tlas_cnt);

    CHECK(bigsky_cuda_scene_update_tlas(scene, insts, 2u, tlas_nodes, tlas_cnt, tlas_idx, 2u) == 0,
          "bigsky_cuda_scene_update_tlas failed");

    /* Ortho camera looking straight down from z=20m over [-10, +10] */
    const uint32_t W = 64u, H = 64u;
    BigskyCameraParams cam;
    memset(&cam, 0, sizeof(cam));
    cam.width = W; cam.height = H; cam.spp = 4u; cam.max_bounces = 3u;
    cam.cam_pos[0] = 0.0f; cam.cam_pos[1] = 0.0f; cam.cam_pos[2] = 20.0f;
    cam.cam_right[0] = 1.0f; cam.cam_up[1] = 1.0f; cam.cam_fwd[2] = -1.0f;
    cam.lens_model = BIGSKY_LENS_ORTHO;
    cam.ortho_gsd_m = 20.0f / (float)W;
    cam.cam_alt_m = 20.0f;
    cam.seed = 0x55aa1234ull;

    BigskyAtmoParams atmo = default_atmo();
    atmo.flags = BIGSKY_ATMO_FLAG_NO_CLOUDS; /* deterministic clear sky for exact hit check */

    size_t npix = (size_t)W * H;
    float* rgb    = (float*)calloc(npix * 3, sizeof(float));
    float* nir    = (float*)calloc(npix, sizeof(float));
    float* swir1  = (float*)calloc(npix, sizeof(float));
    float* swir2  = (float*)calloc(npix, sizeof(float));
    float* mwir   = (float*)calloc(npix, sizeof(float));
    float* lwir_k = (float*)calloc(npix, sizeof(float));
    float* albedo = (float*)calloc(npix * 3, sizeof(float));
    float* normal = (float*)calloc(npix * 3, sizeof(float));
    float* depth  = (float*)calloc(npix, sizeof(float));
    uint32_t* sem = (uint32_t*)calloc(npix, sizeof(uint32_t));
    uint32_t* iid = (uint32_t*)calloc(npix, sizeof(uint32_t));

    CHECK(bigsky_cuda_trace_spectral(scene, &cam, &atmo,
        rgb, nir, swir1, swir2, mwir, lwir_k, albedo, normal, depth, sem, iid) == 0,
        "bigsky_cuda_trace_spectral failed");

    /* Check finite outputs across ALL pixels & bands */
    for (size_t i = 0; i < npix; ++i) {
        CHECK(isfinite(rgb[i*3]) && isfinite(rgb[i*3+1]) && isfinite(rgb[i*3+2]), "NaN/Inf in RGB");
        CHECK(isfinite(nir[i]) && isfinite(swir1[i]) && isfinite(swir2[i]), "NaN/Inf in NIR/SWIR");
        CHECK(isfinite(mwir[i]) && isfinite(lwir_k[i]) && isfinite(depth[i]), "NaN/Inf in thermal/depth");
    }

    /* Pixel at x=-5m, y=0m -> px = 16, py = 32: hits vegetation slab at z=0 -> depth = 20.0m */
    size_t p_veg = 32u * W + 16u;
    CHECK(fabsf(depth[p_veg] - 20.0f) < 1e-3f, "Vegetation hit depth != 20.0m");
    CHECK(fabsf(normal[p_veg * 3 + 2] - 1.0f) < 1e-3f, "Vegetation normal Z != 1.0");
    CHECK(sem[p_veg] == 11u && iid[p_veg] == 42u, "Vegetation sem_id/inst_id mismatch");
    CHECK(nir[p_veg] > rgb[p_veg * 3 + 0] * 1.5f, "Vegetation NIR red-edge expected > Red");
    CHECK(lwir_k[p_veg] > 292.0f && lwir_k[p_veg] < 306.0f, "Vegetation LWIR brightness temp out of range");

    /* Pixel at x=+5m, y=0m -> px = 48, py = 32: hits hot fire slab at z=5 -> depth = 15.0m */
    size_t p_fire = 32u * W + 48u;
    CHECK(fabsf(depth[p_fire] - 15.0f) < 1e-3f, "Fire slab hit depth != 15.0m");
    CHECK(sem[p_fire] == 20u && iid[p_fire] == 99u, "Fire slab sem_id/inst_id mismatch");
    CHECK(lwir_k[p_fire] > 900.0f, "Fire slab LWIR brightness temp expected > 900K");
    CHECK(mwir[p_fire] > mwir[p_veg] * 50.0f, "Fire slab MWIR thermal radiance expected >> ambient");

    printf("[PASS] Test 1 (Exact BVH + Spectral + Planck Thermal): veg_d=%.3fm veg_T=%.1fK fire_d=%.3fm fire_T=%.1fK\n",
           depth[p_veg], lwir_k[p_veg], depth[p_fire], lwir_k[p_fire]);

    /* Warm-up + timed LiDAR bundle (262,144 rays) */
    const uint64_t N_LIDAR = 262144u;
    float* l_orig  = (float*)malloc(N_LIDAR * 3 * sizeof(float));
    float* l_dir   = (float*)malloc(N_LIDAR * 3 * sizeof(float));
    float* l_rng   = (float*)malloc(N_LIDAR * sizeof(float));
    float* l_int   = (float*)malloc(N_LIDAR * sizeof(float));
    uint32_t* l_sem = (uint32_t*)malloc(N_LIDAR * sizeof(uint32_t));
    uint32_t* l_iid = (uint32_t*)malloc(N_LIDAR * sizeof(uint32_t));

    for (uint64_t i = 0; i < N_LIDAR; ++i) {
        l_orig[i*3 + 0] = (i % 3 == 0) ? -5.0f : ((i % 3 == 1) ? 5.0f : 50.0f);
        l_orig[i*3 + 1] = 0.0f;
        l_orig[i*3 + 2] = 20.0f;
        l_dir[i*3 + 0] = 0.0f; l_dir[i*3 + 1] = 0.0f; l_dir[i*3 + 2] = -1.0f;
    }
    CHECK(bigsky_cuda_lidar_trace(scene, N_LIDAR, l_orig, l_dir, 0.1f, 500.0f, 905.0f,
                                  l_rng, l_int, l_sem, l_iid) == 0,
          "bigsky_cuda_lidar_trace warm-up failed");
    double t0 = now_sec();
    CHECK(bigsky_cuda_lidar_trace(scene, N_LIDAR, l_orig, l_dir, 0.1f, 500.0f, 905.0f,
                                  l_rng, l_int, l_sem, l_iid) == 0,
          "bigsky_cuda_lidar_trace failed");
    double dt_lidar = now_sec() - t0;

    CHECK(fabsf(l_rng[0] - 20.0f) < 1e-3f && l_iid[0] == 42u && l_sem[0] == 11u && l_int[0] > 0.35f,
          "LiDAR veg return mismatch");
    CHECK(fabsf(l_rng[1] - 15.0f) < 1e-3f && l_iid[1] == 99u && l_sem[1] == 20u,
          "LiDAR fire slab return mismatch");
    CHECK(l_rng[2] < 0.0f && l_int[2] == 0.0f && l_sem[2] == 0u && l_iid[2] == 0u,
          "LiDAR miss sentinel mismatch");
    printf("[PASS] Test 2 (LiDAR Ray Bundle): %llu rays in %.3f ms (%.1f MRays/s, veg_int=%.3f)\n",
           (unsigned long long)N_LIDAR, dt_lidar * 1e3, ((double)N_LIDAR / dt_lidar) * 1e-6, l_int[0]);

    free(l_orig); free(l_dir); free(l_rng); free(l_int); free(l_sem); free(l_iid);
    free(rgb); free(nir); free(swir1); free(swir2); free(mwir); free(lwir_k);
    free(albedo); free(normal); free(depth); free(sem); free(iid);
    bigsky_cuda_scene_free(scene);
    return 0;
}

/* ============================================================================
 * Test 3: Coupled 2D Shallow-Water Conservation + Rothermel Wildfire Asymmetry
 * ============================================================================ */

static int test_hydro_fire(void) {
    const uint32_t NX = 256u, NY = 256u;
    const size_t N = (size_t)NX * NY;

    float* depth = (float*)calloc(N, sizeof(float));
    float* qx    = (float*)calloc(N, sizeof(float));
    float* qy    = (float*)calloc(N, sizeof(float));
    float* bed   = (float*)calloc(N, sizeof(float));
    float* sed   = (float*)calloc(N, sizeof(float));
    float* foam  = (float*)calloc(N, sizeof(float));
    float* fuel  = (float*)calloc(N, sizeof(float));
    float* moist = (float*)calloc(N, sizeof(float));
    float* temp  = (float*)calloc(N, sizeof(float));
    float* burn  = (float*)calloc(N, sizeof(float));
    float* flame = (float*)calloc(N, sizeof(float));

    double vol0 = 0.0;
    for (uint32_t y = 0; y < NY; ++y) {
        for (uint32_t x = 0; x < NX; ++x) {
            size_t i = (size_t)y * NX + x;
            float fx = (float)x - 128.0f;
            float fy = (float)y - 128.0f;
            /* Uneven bowl bathymetry + off-center dam-break water column */
            bed[i] = 0.0004f * (fx * fx + fy * fy) + 0.35f * sinf((float)x * 0.08f) * cosf((float)y * 0.08f);
            float d_dam = hypotf((float)x - 64.0f, (float)y - 128.0f);
            depth[i] = (d_dam < 22.0f) ? 2.5f : 0.0f;
            vol0 += (double)depth[i];

            /* Wildfire on dry right half of domain */
            fuel[i]  = 2.2f;
            moist[i] = 0.08f;
            temp[i]  = 295.0f;
            float d_ig = hypotf((float)x - 175.0f, (float)y - 128.0f);
            if (d_ig < 5.0f) {
                temp[i]  = 980.0f;
                flame[i] = 0.9f;
            }
        }
    }

    BigskyHydroFireParams hp;
    memset(&hp, 0, sizeof(hp));
    hp.nx = NX; hp.ny = NY;
    hp.n_substeps = 120u;
    hp.boundary_mode = 0u; /* reflective closed basin */
    hp.dx_m = 2.0f;
    hp.dt_s = 0.08f;
    hp.gravity = 9.80665f;
    hp.manning_n = 0.03f;
    hp.wind_x = 12.0f;     /* strong +X wind for downwind asymmetry test */
    hp.wind_y = 0.0f;
    hp.ambient_temp_k = 295.0f;
    hp.ignition_temp_k = 540.0f;
    hp.rothermel_base_ros = 0.45f;
    hp.heat_transfer_k = 0.75f;
    hp.cooling_rate = 0.02f;
    hp.extinguish_depth_m = 0.02f;

    double t0 = now_sec();
    CHECK(bigsky_cuda_hydro_fire_step(&hp, depth, qx, qy, bed, sed, foam,
                                      fuel, moist, temp, burn, flame) == 0,
          "bigsky_cuda_hydro_fire_step failed");
    double dt = now_sec() - t0;

    double vol1 = 0.0;
    float max_h = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        CHECK(isfinite(depth[i]) && depth[i] >= 0.0f, "Invalid negative or NaN water depth");
        CHECK(isfinite(temp[i]) && isfinite(flame[i]), "NaN in wildfire state");
        vol1 += (double)depth[i];
        if (depth[i] > max_h) max_h = depth[i];
    }
    double rel_err = fabs(vol1 - vol0) / vol0;
    CHECK(rel_err < 1e-5, "Shallow-water volume conservation error >= 1e-5");
    CHECK(max_h < 2.2f, "Dam-break wave failed to spread");

    /* Verify downwind (+X) fire spread > upwind (-X) spread around (175, 128) */
    float T_down = temp[128u * NX + 184u];
    float T_up   = temp[128u * NX + 166u];
    CHECK(T_down > T_up + 50.0f, "Wildfire did not exhibit downwind Rothermel spread asymmetry");

    printf("[PASS] Test 3 (Coupled Hydro-Fire 256x256 x 120 steps): %.2f ms, vol_rel_err=%.2e, T_down=%.1fK > T_up=%.1fK\n",
           dt * 1e3, rel_err, T_down, T_up);

    free(depth); free(qx); free(qy); free(bed); free(sed); free(foam);
    free(fuel); free(moist); free(temp); free(burn); free(flame);
    return 0;
}

/* ============================================================================
 * Test 4: 1,000,000 Granular Micro-Entities GPU Benchmark (< 1 ms resident!)
 * ============================================================================ */

static int test_micro_entities_1m(void) {
    const uint64_t N = 1000000u;
    float* x      = (float*)malloc(N * sizeof(float));
    float* y      = (float*)malloc(N * sizeof(float));
    float* z      = (float*)malloc(N * sizeof(float));
    float* vx     = (float*)calloc(N, sizeof(float));
    float* vy     = (float*)calloc(N, sizeof(float));
    float* vz     = (float*)calloc(N, sizeof(float));
    float* yaw    = (float*)calloc(N, sizeof(float));
    float* sway_x = (float*)calloc(N, sizeof(float));
    float* sway_y = (float*)calloc(N, sizeof(float));
    float* temp_k = (float*)malloc(N * sizeof(float));
    float* scorch = (float*)calloc(N, sizeof(float));
    uint32_t* kind = (uint32_t*)malloc(N * sizeof(uint32_t));
    float* phase  = (float*)malloc(N * sizeof(float));

    for (uint64_t i = 0; i < N; ++i) {
        x[i] = ((float)(i % 1000u) - 500.0f) * 4.0f;
        y[i] = ((float)(i / 1000u) - 500.0f) * 4.0f;
        z[i] = 0.0f;
        temp_k[i] = 293.0f;
        phase[i] = (float)(i % 628u) * 0.01f;
        uint32_t m = (uint32_t)(i % 10u);
        if (m < 7u) {
            kind[i] = BIGSKY_MICRO_ENTITY_TREE;
        } else if (m < 9u) {
            kind[i] = BIGSKY_MICRO_ENTITY_VEHICLE;
            vx[i] = 20.0f;
        } else {
            kind[i] = BIGSKY_MICRO_ENTITY_EMBER;
            z[i] = 10.0f;
            temp_k[i] = 950.0f;
        }
    }

    BigskyMicroEntityParams mp;
    memset(&mp, 0, sizeof(mp));
    mp.dt_s = 0.02f;
    mp.time_s = 1.0f;
    mp.wind_x = 14.0f;
    mp.wind_y = 5.0f;
    mp.wind_z = 1.0f;
    mp.gust_amp = 6.0f;
    mp.gust_freq_hz = 0.6f;
    mp.ambient_temp_k = 293.0f;
    mp.fire_x = 0.0f;
    mp.fire_y = 0.0f;
    mp.fire_radius_m = 60.0f;
    mp.domain_half_extent_m = 2500.0f;
    mp.n_substeps = 1u;
    mp.seed = 42ull;

    /* Resident VRAM benchmark (warm-up + 20 timed steps) */
    uint64_t mh = bigsky_cuda_micro_upload(N, x, y, z, vx, vy, vz, yaw, sway_x, sway_y, temp_k, scorch, kind, phase);
    CHECK(mh != 0u, "bigsky_cuda_micro_upload failed");
    CHECK(bigsky_cuda_micro_step_resident(mh, &mp) == 0, "warm-up resident micro step failed");

    const int ITERS = 20;
    double t0 = now_sec();
    for (int it = 0; it < ITERS; ++it) {
        mp.time_s += mp.dt_s;
        CHECK(bigsky_cuda_micro_step_resident(mh, &mp) == 0, "resident micro step failed");
    }
    double dt_step = (now_sec() - t0) / (double)ITERS;
    double mentities_s = ((double)N / dt_step) * 1e-6;

    CHECK(bigsky_cuda_micro_download(mh, x, y, z, vx, vy, vz, yaw, sway_x, sway_y, temp_k, scorch, phase) == 0,
          "bigsky_cuda_micro_download failed");
    bigsky_cuda_micro_free(mh);

    /* Verify tree swayed, vehicle moved, ember lofted, zero NaNs */
    CHECK(isfinite(sway_x[0]) && fabsf(sway_x[0]) > 1e-4f, "Tree did not sway under wind");
    CHECK(isfinite(x[7]) && x[7] > -1972.0f + 5.0f, "Vehicle did not advance");
    CHECK(isfinite(z[9]) && z[9] != 10.0f, "Ember did not integrate");

    /* Also verify direct host convenience wrapper */
    CHECK(bigsky_cuda_micro_entities_step(10000u, &mp, x, y, z, vx, vy, vz,
                                          yaw, sway_x, sway_y, temp_k, scorch, kind, phase) == 0,
          "bigsky_cuda_micro_entities_step host wrapper failed");

    printf("[PASS] Test 4 (1,000,000 Micro-Entities GPU Step): %.3f ms/step (%.1f MEntities/sec!)\n",
           dt_step * 1e3, mentities_s);

    free(x); free(y); free(z); free(vx); free(vy); free(vz);
    free(yaw); free(sway_x); free(sway_y); free(temp_k); free(scorch); free(kind); free(phase);
    return 0;
}

/* ============================================================================
 * Test 5: 1080p Multi-Instance Orbital Spectral Trace + GPU Sensor Post-Proc
 * ============================================================================ */

static int test_1080p_orbital_and_post(void) {
    /* Build 2 BLAS prototypes:
     * BLAS 0: Ground/Lake quad (2 tris)
     * BLAS 1: 3D Conifer/Structure pyramid prism (12 tris) */
    BigskyTriPrim tris[14];
    tris[0] = make_tri(-1.0f, -1.0f, 0.0f,  1.0f, -1.0f, 0.0f,  1.0f, 1.0f, 0.0f, 0u, 1u);
    tris[1] = make_tri(-1.0f, -1.0f, 0.0f,  1.0f,  1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0u, 1u);
    /* 3 stacked tapered pyramid tiers (12 tris) */
    int ti = 2;
    for (int tier = 0; tier < 3; ++tier) {
        float z0 = (float)tier * 0.30f;
        float z1 = z0 + 0.42f;
        float r = 1.0f - (float)tier * 0.25f;
        float px[4] = { r,  0.0f, -r,  0.0f};
        float py[4] = { 0.0f,  r,  0.0f, -r};
        for (int f = 0; f < 4; ++f) {
            int fn = (f + 1) & 3;
            tris[ti++] = make_tri(px[f], py[f], z0, px[fn], py[fn], z0, 0.0f, 0.0f, z1, 1u, 11u);
        }
    }

    BigskyBvhNode blas_nodes[2];
    memset(blas_nodes, 0, sizeof(blas_nodes));
    blas_nodes[0].min[0] = -1.0f; blas_nodes[0].min[1] = -1.0f; blas_nodes[0].min[2] = -0.05f;
    blas_nodes[0].max[0] =  1.0f; blas_nodes[0].max[1] =  1.0f; blas_nodes[0].max[2] =  0.05f;
    blas_nodes[0].left_first = 0u; blas_nodes[0].prim_count = 2u;

    blas_nodes[1].min[0] = -1.0f; blas_nodes[1].min[1] = -1.0f; blas_nodes[1].min[2] = -0.05f;
    blas_nodes[1].max[0] =  1.0f; blas_nodes[1].max[1] =  1.0f; blas_nodes[1].max[2] =  1.05f;
    blas_nodes[1].left_first = 0u; blas_nodes[1].prim_count = 12u;

    uint32_t blas_node_off[2] = {0u, 1u};
    uint32_t blas_tri_off[2]  = {0u, 2u};

    BigskyMaterial mats[5];
    mats[0] = make_material(0u, BIGSKY_MAT_CLASS_DIELECTRIC, BIGSKY_MICRO_SOIL_GRAVEL,
                            0.24f, 0.19f, 0.13f, 0.34f, 0.36f, 0.28f, 0.85f, 0.0f, 1.5f, 0.94f, 297.0f);
    mats[1] = make_material(1u, BIGSKY_MAT_CLASS_THIN_FOLIAGE, BIGSKY_MICRO_FOLIAGE,
                            0.055f, 0.12f, 0.045f, 0.49f, 0.18f, 0.09f, 0.48f, 0.0f, 1.48f, 0.98f, 291.0f);
    mats[2] = make_material(2u, BIGSKY_MAT_CLASS_WATER, BIGSKY_MICRO_WATER_WAVE,
                            0.015f, 0.045f, 0.075f, 0.012f, 0.004f, 0.002f, 0.07f, 0.0f, 1.333f, 0.985f, 287.0f);
    mats[3] = make_material(3u, BIGSKY_MAT_CLASS_DIELECTRIC, BIGSKY_MICRO_ROOF_SHINGLE,
                            0.22f, 0.20f, 0.19f, 0.26f, 0.24f, 0.20f, 0.68f, 0.0f, 1.52f, 0.93f, 312.0f);
    mats[4] = make_material(4u, BIGSKY_MAT_CLASS_EMISSIVE, BIGSKY_MICRO_BARK,
                            0.06f, 0.04f, 0.03f, 0.08f, 0.06f, 0.05f, 0.85f, 0.0f, 1.5f, 0.98f, 1050.0f);

    uint64_t scene = bigsky_cuda_scene_upload(
        tris, 14u, blas_nodes, 2u, blas_node_off, blas_tri_off, 2u, mats, 5u);
    CHECK(scene != 0u, "orbital scene upload failed");

    /* 1,026 instances: terrain + lake + 1,024 instanced conifers/buildings/embers across 2km x 2km */
    const uint32_t N_INST = 1026u;
    BigskyInstanceDesc* insts = (BigskyInstanceDesc*)calloc(N_INST, sizeof(BigskyInstanceDesc));
    Box3* ibox = (Box3*)malloc(N_INST * sizeof(Box3));
    uint32_t* tlas_idx = (uint32_t*)malloc(N_INST * sizeof(uint32_t));

    /* Terrain */
    insts[0].blas_id = 0u; insts[0].instance_id = 1u; insts[0].mat_override = 0u; insts[0].sem_override = 1u;
    mat4_translate_scale(insts[0].local_to_world, 0.0f, 0.0f, 0.0f, 2000.0f, 2000.0f, 1.0f);
    mat4_inv_translate_scale(insts[0].world_to_local, 0.0f, 0.0f, 0.0f, 2000.0f, 2000.0f, 1.0f);
    insts[0].tint_r = insts[0].tint_g = insts[0].tint_b = 1.0f;
    ibox[0] = (Box3){{-2000.0f, -2000.0f, -0.5f}, {2000.0f, 2000.0f, 0.5f}};
    tlas_idx[0] = 0u;

    /* Alpine lake */
    insts[1].blas_id = 0u; insts[1].instance_id = 2u; insts[1].mat_override = 2u; insts[1].sem_override = 4u;
    mat4_translate_scale(insts[1].local_to_world, -450.0f, -200.0f, 0.2f, 450.0f, 380.0f, 1.0f);
    mat4_inv_translate_scale(insts[1].world_to_local, -450.0f, -200.0f, 0.2f, 450.0f, 380.0f, 1.0f);
    insts[1].tint_r = insts[1].tint_g = insts[1].tint_b = 1.0f;
    ibox[1] = (Box3){{-900.0f, -580.0f, 0.0f}, {0.0f, 180.0f, 0.4f}};
    tlas_idx[1] = 1u;

    /* 32x32 grid of varied trees, buildings, and active wildfire cluster */
    for (uint32_t k = 0; k < 1024u; ++k) {
        uint32_t idx = k + 2u;
        uint32_t gx = k & 31u;
        uint32_t gy = k >> 5;
        float px = -950.0f + (float)gx * 62.0f + (float)((k * 37u) % 23u);
        float py = -950.0f + (float)gy * 62.0f + (float)((k * 53u) % 23u);
        float sc_xy = 6.0f + (float)(k % 5u) * 1.4f;
        float sc_z  = 16.0f + (float)(k % 7u) * 2.5f;

        insts[idx].blas_id = 1u;
        insts[idx].instance_id = idx + 1u;
        if (gx >= 24u && gy >= 24u) {
            insts[idx].mat_override = 4u;
            insts[idx].sem_override = 20u;
            insts[idx].scorch = 0.85f;
            insts[idx].temp_k = 1020.0f;
        } else if (gx < 6u && gy >= 24u) {
            insts[idx].mat_override = 3u;
            insts[idx].sem_override = 7u;
        } else {
            insts[idx].mat_override = 1u;
            insts[idx].sem_override = 11u;
        }
        mat4_translate_scale(insts[idx].local_to_world, px, py, 0.0f, sc_xy, sc_xy, sc_z);
        mat4_inv_translate_scale(insts[idx].world_to_local, px, py, 0.0f, sc_xy, sc_xy, sc_z);
        insts[idx].tint_r = 0.9f + 0.2f * (float)(k % 3u) * 0.5f;
        insts[idx].tint_g = 0.95f + 0.1f * (float)((k + 1u) % 3u) * 0.5f;
        insts[idx].tint_b = 0.9f;
        ibox[idx] = (Box3){{px - sc_xy, py - sc_xy, -0.5f}, {px + sc_xy, py + sc_xy, sc_z + 0.5f}};
        tlas_idx[idx] = idx;
    }

    BigskyBvhNode* tlas_nodes = (BigskyBvhNode*)calloc(N_INST * 2u, sizeof(BigskyBvhNode));
    uint32_t tlas_cnt = 0u;
    build_bvh_rec(ibox, tlas_idx, 0u, N_INST, tlas_nodes, &tlas_cnt);
    CHECK(bigsky_cuda_scene_update_tlas(scene, insts, N_INST, tlas_nodes, tlas_cnt, tlas_idx, N_INST) == 0,
          "orbital TLAS update failed");

    /* 1080p Orbital Pushbroom / Nadir View from 500 km LEO covering full 2km x 2km basin */
    const uint32_t W = 1920u, H = 1080u;
    const size_t NPIX = (size_t)W * H;
    BigskyCameraParams cam;
    memset(&cam, 0, sizeof(cam));
    cam.width = W; cam.height = H; cam.spp = 1u; cam.max_bounces = 2u;
    cam.cam_pos[0] = 0.0f; cam.cam_pos[1] = 0.0f; cam.cam_pos[2] = 500000.0f;
    cam.cam_right[0] = 1.0f; cam.cam_up[1] = 1.0f; cam.cam_fwd[2] = -1.0f;
    cam.lens_model = BIGSKY_LENS_ORTHO;
    cam.ortho_gsd_m = 1.85f;
    cam.cam_alt_m = 500000.0f;
    cam.shutter_mode = BIGSKY_SHUTTER_PUSHBROOM_TDI;
    cam.exposure_s = 0.002f;
    cam.vel[1] = 7500.0f;
    cam.jitter_urad = 2.5f;
    cam.time_s = 12.5f;
    cam.seed = 0xfeedfacecafebeefull;

    BigskyAtmoParams atmo = default_atmo();

    float* rgb    = (float*)malloc(NPIX * 3 * sizeof(float));
    float* nir    = (float*)malloc(NPIX * sizeof(float));
    float* swir1  = (float*)malloc(NPIX * sizeof(float));
    float* swir2  = (float*)malloc(NPIX * sizeof(float));
    float* mwir   = (float*)malloc(NPIX * sizeof(float));
    float* lwir_k = (float*)malloc(NPIX * sizeof(float));
    float* depth  = (float*)malloc(NPIX * sizeof(float));
    uint32_t* sem = (uint32_t*)malloc(NPIX * sizeof(uint32_t));
    uint32_t* iid = (uint32_t*)malloc(NPIX * sizeof(uint32_t));

    /* Warm-up trace */
    CHECK(bigsky_cuda_trace_spectral(scene, &cam, &atmo,
        rgb, nir, swir1, swir2, mwir, lwir_k, NULL, NULL, depth, sem, iid) == 0,
        "1080p warm-up trace failed");

    /* Timed 1080p multi-instance orbital benchmark (5 frames) */
    const int FRAMES = 5;
    double t0 = now_sec();
    for (int f = 0; f < FRAMES; ++f) {
        cam.seed += 1u;
        CHECK(bigsky_cuda_trace_spectral(scene, &cam, &atmo,
            rgb, nir, swir1, swir2, mwir, lwir_k, NULL, NULL, depth, sem, iid) == 0,
            "1080p timed trace failed");
    }
    double dt_frame = (now_sec() - t0) / (double)FRAMES;
    /* Primary + NEE shadow + indirect bounce ~= 3.0 rays/pixel */
    double mrays_s = ((double)NPIX * 3.0 / dt_frame) * 1e-6;

    /* Validate zero NaNs and physical diversity (trees, lake, fire hotspot) */
    uint64_t n_tree = 0, n_water = 0, n_fire = 0;
    float max_lwir = 0.0f;
    for (size_t i = 0; i < NPIX; ++i) {
        CHECK(isfinite(rgb[i*3]) && isfinite(nir[i]) && isfinite(lwir_k[i]), "NaN in 1080p orbital frame");
        if (sem[i] == 11u) ++n_tree;
        else if (sem[i] == 4u) ++n_water;
        else if (sem[i] == 20u) ++n_fire;
        if (lwir_k[i] > max_lwir) max_lwir = lwir_k[i];
    }
    CHECK(n_tree > 1000u && n_water > 10000u && n_fire > 100u, "Missing expected semantic classes in orbital frame");
    CHECK(max_lwir > 600.0f, "Wildfire thermal anomaly not detected from 500km LEO");

    printf("[PASS] Test 5a (1080p Orbital Trace 1026 insts + 3D Clouds + Curved Atmo): %.2f ms/frame (%.1f FPS, %.1f MRays/s, max_LWIR=%.0fK)\n",
           dt_frame * 1e3, 1.0 / dt_frame, mrays_s, max_lwir);

    /* Test 5b: Kernel 5 — GPU Optics & Detector v2 Post-Processing on the 1080p frame */
    BigskySensorPostParams pp;
    memset(&pp, 0, sizeof(pp));
    pp.width = W; pp.height = H;
    pp.bit_depth = 12u;
    pp.tone_map_mode = BIGSKY_TONEMAP_AGX;
    pp.mtf_nyquist = 0.25f;
    pp.pansharpen_ratio = 4.0f;
    pp.sharpen_strength = 0.35f;
    pp.adjacency_frac = 0.08f;
    pp.adjacency_sigma_px = 6.0f;
    pp.snr_ref = 120.0f;
    pp.read_noise_e = 14.0f;
    pp.prnu_sigma = 0.004f;
    pp.exposure_gain = 1.25f;
    pp.max_radiance_rgb = 1.5f;
    pp.max_radiance_nir = 1.5f;
    pp.seed = 0xabcdef0123456789ull;

    float* post_rgb    = (float*)malloc(NPIX * 3 * sizeof(float));
    float* post_nir    = (float*)malloc(NPIX * sizeof(float));
    uint8_t* srgb_a    = (uint8_t*)malloc(NPIX * 3);
    uint8_t* srgb_b    = (uint8_t*)malloc(NPIX * 3);
    uint16_t* adc_u16  = (uint16_t*)malloc(NPIX * 4 * sizeof(uint16_t));

    /* Warm-up + determinism check */
    CHECK(bigsky_cuda_sensor_post(&pp, rgb, nir, post_rgb, post_nir, srgb_a, adc_u16) == 0,
          "bigsky_cuda_sensor_post run A failed");
    double tp0 = now_sec();
    CHECK(bigsky_cuda_sensor_post(&pp, rgb, nir, post_rgb, post_nir, srgb_b, adc_u16) == 0,
          "bigsky_cuda_sensor_post run B failed");
    double dt_post = now_sec() - tp0;

    /* Philox determinism: run A and run B must be bit-identical! */
    CHECK(memcmp(srgb_a, srgb_b, NPIX * 3) == 0, "Philox GPU sensor post not bit-deterministic!");

    /* Check 12-bit ADC bounds [0, 4095] and non-trivial dynamic range */
    uint16_t adc_min = 65535u, adc_max = 0u;
    uint8_t srgb_max = 0u;
    for (size_t i = 0; i < NPIX; ++i) {
        CHECK(isfinite(post_rgb[i*3]) && isfinite(post_nir[i]), "NaN in post linear output");
        for (int c = 0; c < 4; ++c) {
            uint16_t dn = adc_u16[i*4 + c];
            CHECK(dn <= 4095u, "12-bit ADC overflow > 4095");
            if (dn < adc_min) adc_min = dn;
            if (dn > adc_max) adc_max = dn;
        }
        if (srgb_a[i*3 + 1] > srgb_max) srgb_max = srgb_a[i*3 + 1];
    }
    CHECK(adc_max > adc_min + 100u && srgb_max > 40u, "Post-processed image lacks dynamic range");

    /* Also exercise Maxar & Maxar-Pan profiles */
    pp.tone_map_mode = BIGSKY_TONEMAP_MAXAR;
    CHECK(bigsky_cuda_sensor_post(&pp, rgb, nir, NULL, NULL, srgb_b, NULL) == 0, "Maxar tonemap failed");
    pp.tone_map_mode = BIGSKY_TONEMAP_MAXAR_PAN;
    CHECK(bigsky_cuda_sensor_post(&pp, rgb, nir, NULL, NULL, srgb_b, NULL) == 0, "Maxar-Pan tonemap failed");

    printf("[PASS] Test 5b (1080p Sensor Post MTF+Pansharp+Philox+12b ADC+AgX/Maxar): %.2f ms (%.1f MPix/s, ADC=[%u..%u])\n",
           dt_post * 1e3, ((double)NPIX / dt_post) * 1e-6, adc_min, adc_max);

    /* Also verify curved-Earth 500 km LEO atmospheric limb glow vs deep space blackness,
     * plus Brown-Conrady & Fisheye lens models + rolling shutter */
    {
        const uint32_t LW = 64u, LH = 64u;
        float limb_rgb[64 * 64 * 3];
        BigskyCameraParams lcam;
        memset(&lcam, 0, sizeof(lcam));
        lcam.width = LW; lcam.height = LH; lcam.spp = 1u; lcam.max_bounces = 1u;
        lcam.cam_pos[0] = 0.0f; lcam.cam_pos[1] = 0.0f; lcam.cam_pos[2] = 500000.0f;
        /* Aim centered across the curved Earth horizon (mu ~ -0.3745 at 500 km LEO) */
        float fwd_z = -0.355f;
        float fwd_y = sqrtf(1.0f - fwd_z * fwd_z);
        lcam.cam_fwd[0] = 0.0f; lcam.cam_fwd[1] = fwd_y; lcam.cam_fwd[2] = fwd_z;
        lcam.cam_right[0] = 1.0f; lcam.cam_right[1] = 0.0f; lcam.cam_right[2] = 0.0f;
        lcam.cam_up[0] = 0.0f; lcam.cam_up[1] = -fwd_z; lcam.cam_up[2] = fwd_y;
        lcam.vfov_rad = 0.45f;
        lcam.cam_alt_m = 500000.0f;
        lcam.lens_model = BIGSKY_LENS_PINHOLE;
        lcam.seed = 999ull;
        BigskyAtmoParams latmo = default_atmo();
        latmo.flags = BIGSKY_ATMO_FLAG_NO_CLOUDS;
        CHECK(bigsky_cuda_trace_spectral(scene, &lcam, &latmo,
            limb_rgb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == 0,
            "LEO limb trace failed");
        /* Top row looks into deep space above TOA; bottom/mid rows see curved blue atmospheric limb */
        float space_b = limb_rgb[(0u * LW + 32u) * 3u + 2u];
        float limb_max_b = 0.0f;
        for (uint32_t y = 0; y < LH; ++y) {
            float b = limb_rgb[(y * LW + 32u) * 3u + 2u];
            if (b > limb_max_b) limb_max_b = b;
        }
        CHECK(space_b < 1e-4f && limb_max_b > 0.05f, "LEO curved-Earth atmospheric limb vs space check failed");

        /* Exercise Brown-Conrady + rolling shutter and Fisheye lens models */
        lcam.lens_model = BIGSKY_LENS_BROWN_CONRADY;
        lcam.shutter_mode = BIGSKY_SHUTTER_ROLLING;
        lcam.exposure_s = 0.01f;
        lcam.k1 = -0.12f; lcam.k2 = 0.02f; lcam.p1 = 0.001f; lcam.p2 = -0.001f;
        CHECK(bigsky_cuda_trace_spectral(scene, &lcam, &latmo,
            limb_rgb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == 0,
            "Brown-Conrady rolling shutter trace failed");
        lcam.lens_model = BIGSKY_LENS_FISHEYE;
        lcam.vfov_rad = 2.6f;
        CHECK(bigsky_cuda_trace_spectral(scene, &lcam, &latmo,
            limb_rgb, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == 0,
            "Fisheye lens trace failed");
        printf("[PASS] Test 5c (500km LEO Curved Limb + Brown-Conrady/Fisheye/Rolling): space_B=%.5f, limb_peak_B=%.3f\n",
               space_b, limb_max_b);
    }

    free(post_rgb); free(post_nir); free(srgb_a); free(srgb_b); free(adc_u16);
    free(rgb); free(nir); free(swir1); free(swir2); free(mwir); free(lwir_k);
    free(depth); free(sem); free(iid);
    free(tlas_nodes); free(tlas_idx); free(ibox); free(insts);
    bigsky_cuda_scene_free(scene);
    return 0;
}

int main(void) {
    CHECK(bigsky_cuda_available() == 1, "bigsky_cuda_available() returned 0");
    char name[128] = {0};
    uint64_t vram = 0;
    int32_t sms = 0;
    CHECK(bigsky_cuda_device_info(name, sizeof(name), &vram, &sms) == 0, "bigsky_cuda_device_info failed");
    printf("=== BigSky RTX CUDA Suite: %s (%.2f GiB VRAM, %d SMs) ===\n",
           name, (double)vram / (1024.0 * 1024.0 * 1024.0), sms);

    if (test_exact_bvh_and_spectral() != 0) return 1;
    if (test_hydro_fire() != 0) return 1;
    if (test_micro_entities_1m() != 0) return 1;
    if (test_1080p_orbital_and_post() != 0) return 1;

    bigsky_cuda_sync();
    printf("=== ALL 5 CUDA KERNELS VERIFIED ===\n");
    return 0;
}
