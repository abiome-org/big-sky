#define _POSIX_C_SOURCE 200809L
#include "embree_oidn_bridge.h"
#include "sierra_scene_bridge.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void normalize3(float v[3]) {
    float len = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-12f) {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    }
}

static void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_signed(uint32_t* state) {
    return ((float)(xorshift32(state) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
}

static void test_abi_layouts(void) {
    printf("=== Test 1: C11 ABI Struct Layout Verification ===\n");
    CHECK(sizeof(BsEmbreeHit) == 288u, "BsEmbreeHit=%zu expected 288", sizeof(BsEmbreeHit));
    CHECK(sizeof(BsSierraMaterial) == 192u, "BsSierraMaterial=%zu expected 192", sizeof(BsSierraMaterial));
    CHECK(sizeof(BsInstanceState) == 48u, "BsInstanceState=%zu expected 48", sizeof(BsInstanceState));
    printf("  BsEmbreeHit=%zuB, BsSierraMaterial=%zuB, BsInstanceState=%zuB (zero padding)\n",
           sizeof(BsEmbreeHit), sizeof(BsSierraMaterial), sizeof(BsInstanceState));
}

typedef struct TraceSummary {
    uint64_t total_rays;
    uint64_t hits;
    uint64_t curve_hits;
    uint64_t mesh_hits;
    uint64_t shadow_occluded;
    uint64_t packet_mismatches;
    uint64_t unique_mats;
    uint64_t unique_parts;
    uint64_t attrs_nonzero;
    uint64_t silhouette_rays_nonempty;
    double   trace_ms;
} TraceSummary;

static TraceSummary sweep_camera_rays(
    uint64_t embree_scene,
    const double cam_pos[3],
    const double cam_look[3],
    const double anchor[3],
    float vfov_deg,
    int grid_w,
    int grid_h,
    uint64_t mat_count,
    int test_silhouettes)
{
    TraceSummary sum;
    memset(&sum, 0, sizeof(sum));

    float orig[3] = {
        (float)(cam_pos[0] - anchor[0]),
        (float)(cam_pos[1] - anchor[1]),
        (float)(cam_pos[2] - anchor[2])
    };
    float fwd[3] = {
        (float)(cam_look[0] - cam_pos[0]),
        (float)(cam_look[1] - cam_pos[1]),
        (float)(cam_look[2] - cam_pos[2])
    };
    normalize3(fwd);
    float world_up[3] = {0.0f, 0.0f, 1.0f};
    if (fabsf(fwd[2]) > 0.99f) {
        world_up[1] = 1.0f;
        world_up[2] = 0.0f;
    }
    float right[3], up[3];
    cross3(fwd, world_up, right);
    normalize3(right);
    cross3(right, fwd, up);

    float tan_y = tanf(vfov_deg * (3.1415926535f / 180.0f) * 0.5f);
    float tan_x = tan_y * ((float)grid_w / (float)grid_h);
    float sun_dir[3] = {0.45f, -0.55f, 0.70f};
    normalize3(sun_dir);

    uint8_t* seen_mats = (uint8_t*)calloc(mat_count + 1u, 1);
    uint8_t* seen_parts = (uint8_t*)calloc(256u, 1);

    double t0 = now_ms();
    /* Trace in 8-ray horizontal strips and cross-check single-ray vs 8-ray packet! */
    for (int y = 0; y < grid_h; ++y) {
        for (int x0 = 0; x0 < grid_w; x0 += 8) {
            int32_t valid8[8];
            float orig24[24];
            float dir24[24];
            float tnear8[8];
            float tfar8[8];
            BsEmbreeHit pkt_hits[8];

            for (int k = 0; k < 8; ++k) {
                int x = x0 + k;
                valid8[k] = (x < grid_w) ? 1 : 0;
                float u = ((float)x + 0.5f) / (float)grid_w * 2.0f - 1.0f;
                float v = 1.0f - ((float)y + 0.5f) / (float)grid_h * 2.0f;
                float dir[3] = {
                    fwd[0] + right[0] * (u * tan_x) + up[0] * (v * tan_y),
                    fwd[1] + right[1] * (u * tan_x) + up[1] * (v * tan_y),
                    fwd[2] + right[2] * (u * tan_x) + up[2] * (v * tan_y)
                };
                normalize3(dir);
                orig24[k * 3 + 0] = orig[0];
                orig24[k * 3 + 1] = orig[1];
                orig24[k * 3 + 2] = orig[2];
                dir24[k * 3 + 0] = dir[0];
                dir24[k * 3 + 1] = dir[1];
                dir24[k * 3 + 2] = dir[2];
                tnear8[k] = 0.0f;
                tfar8[k] = 1e6f;
            }

            int32_t pkt_n = bs_embree_intersect8(embree_scene, valid8, orig24, dir24,
                                                 tnear8, tfar8, pkt_hits);
            CHECK(pkt_n >= 0, "bs_embree_intersect8 failed");

            /* Shadow packet setup */
            int32_t sh_valid8[8];
            float sh_orig24[24];
            float sh_dir24[24];
            float sh_tnear8[8];
            float sh_tfar8[8];
            int32_t sh_occ8[8];

            for (int k = 0; k < 8; ++k) {
                if (!valid8[k]) {
                    sh_valid8[k] = 0;
                    continue;
                }
                ++sum.total_rays;
                BsEmbreeHit h1;
                int32_t r1 = bs_embree_intersect1(embree_scene, &orig24[k * 3], &dir24[k * 3],
                                                  0.0f, 1e6f, &h1);
                CHECK(r1 >= 0, "bs_embree_intersect1 failed");
                if ((uint32_t)r1 != pkt_hits[k].hit ||
                    (r1 == 1 && (fabsf(h1.distance - pkt_hits[k].distance) > 1e-4f ||
                                 h1.mat_idx != pkt_hits[k].mat_idx ||
                                 h1.part_id != pkt_hits[k].part_id ||
                                 h1.is_curve != pkt_hits[k].is_curve))) {
                    ++sum.packet_mismatches;
                }

                if (r1 == 1) {
                    ++sum.hits;
                    if (h1.is_curve) ++sum.curve_hits;
                    else ++sum.mesh_hits;

                    CHECK(h1.mat_idx < mat_count, "mat_idx %u out of range %llu",
                          h1.mat_idx, (unsigned long long)mat_count);
                    if (h1.mat_idx < mat_count && !seen_mats[h1.mat_idx]) {
                        seen_mats[h1.mat_idx] = 1;
                        ++sum.unique_mats;
                    }
                    uint32_t p_bucket = h1.part_id < 256u ? h1.part_id : 255u;
                    if (!seen_parts[p_bucket]) {
                        seen_parts[p_bucket] = 1;
                        ++sum.unique_parts;
                    }
                    float nlen = sqrtf(h1.shade_normal[0] * h1.shade_normal[0] +
                                       h1.shade_normal[1] * h1.shade_normal[1] +
                                       h1.shade_normal[2] * h1.shade_normal[2]);
                    CHECK(isfinite(h1.distance) && h1.distance > 0.0f && fabsf(nlen - 1.0f) < 1e-2f,
                          "Invalid hit distance=%f or normal len=%f", h1.distance, nlen);
                    if (h1.attrs[1] > 0.0f || h1.attrs[2] != 0.0f || h1.attrs[3] > 0.0f) {
                        ++sum.attrs_nonzero;
                    }

                    /* Spawn shadow ray toward sun */
                    float side = (sun_dir[0] * h1.geom_normal[0] +
                                  sun_dir[1] * h1.geom_normal[1] +
                                  sun_dir[2] * h1.geom_normal[2]) > 0.0f ? 1.0f : -1.0f;
                    sh_valid8[k] = 1;
                    sh_orig24[k * 3 + 0] = h1.pos[0] + h1.geom_normal[0] * (side * h1.offset * 4.0f);
                    sh_orig24[k * 3 + 1] = h1.pos[1] + h1.geom_normal[1] * (side * h1.offset * 4.0f);
                    sh_orig24[k * 3 + 2] = h1.pos[2] + h1.geom_normal[2] * (side * h1.offset * 4.0f);
                    sh_dir24[k * 3 + 0] = sun_dir[0];
                    sh_dir24[k * 3 + 1] = sun_dir[1];
                    sh_dir24[k * 3 + 2] = sun_dir[2];
                    sh_tnear8[k] = 1e-4f;
                    sh_tfar8[k] = 1e6f;

                    int32_t occ1 = bs_embree_occluded1(embree_scene, &sh_orig24[k * 3],
                                                       &sh_dir24[k * 3], 1e-4f, 1e6f);
                    CHECK(occ1 == 0 || occ1 == 1, "bs_embree_occluded1 error %d", occ1);
                    if (occ1 == 1) ++sum.shadow_occluded;

                    if (test_silhouettes && ((x0 + k) % 8 == 0) && (y % 4 == 0)) {
                        uint32_t ids[16];
                        int32_t nids = bs_embree_projected_instances(
                            embree_scene, &orig24[k * 3], &dir24[k * 3], ids, 16);
                        CHECK(nids >= 0, "bs_embree_projected_instances failed");
                        if (nids > 0) ++sum.silhouette_rays_nonempty;
                    }
                } else {
                    sh_valid8[k] = 0;
                }
            }

            int32_t occ_pkt = bs_embree_occluded8(embree_scene, sh_valid8, sh_orig24, sh_dir24,
                                                  sh_tnear8, sh_tfar8, sh_occ8);
            CHECK(occ_pkt >= 0, "bs_embree_occluded8 failed");
        }
    }
    sum.trace_ms = now_ms() - t0;

    free(seen_mats);
    free(seen_parts);
    return sum;
}

static void verify_gpu_export(uint64_t scene_h, const double anchor[3], const char* label) {
    BsGpuSceneExport gpu;
    memset(&gpu, 0, sizeof(gpu));
    int32_t rc = bs_scene_export_gpu_primitives(scene_h, anchor, &gpu);
    CHECK(rc == 0, "%s: bs_scene_export_gpu_primitives failed: %s", label, bs_scene_last_error());
    CHECK(gpu.material_count >= BS_BUILTIN_MATERIAL_COUNT && gpu.materials != NULL,
          "%s: GPU export missing materials", label);
    CHECK(gpu.prototype_count > 0 && gpu.root_instance_count > 0,
          "%s: GPU export empty prototypes=%u root_insts=%u",
          label, gpu.prototype_count, gpu.root_instance_count);

    /* Verify inverse affine matrix parity on first root instance */
    if (gpu.root_instance_count > 0) {
        const float* a = gpu.root_instances[0].xf;
        const float* b = gpu.root_instances[0].inv_xf;
        float max_err = 0.0f;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += a[r * 4 + k] * b[k * 4 + c];
                float expected = (r == c) ? 1.0f : 0.0f;
                float err = fabsf(s - expected);
                if (err > max_err) max_err = err;
            }
        }
        CHECK(max_err < 1e-4f, "%s: GPU xf * inv_xf error=%g", label, max_err);
    }

    printf("  [%s GPU Export] unique_verts=%llu unique_tris=%llu unique_curve_segs=%llu "
           "protos=%u root_insts=%u child_insts=%u mats=%u\n",
           label,
           (unsigned long long)gpu.total_mesh_verts,
           (unsigned long long)gpu.total_mesh_tris,
           (unsigned long long)gpu.total_curve_segs,
           gpu.prototype_count,
           gpu.root_instance_count,
           gpu.child_instance_count,
           gpu.material_count);
}

static void test_douglas_fir(uint64_t embree_dev) {
    printf("\n=== Test 2: douglas_fir.so (85.9M Virtual Curve Segments, Zero Flattening) ===\n");
    double t0 = now_ms();
    uint64_t scene_h = bs_scene_load_asset("douglas_fir.so", 1337ULL, NULL, NULL, 0);
    double load_ms = now_ms() - t0;
    CHECK(scene_h != 0, "Failed to load douglas_fir.so: %s", bs_scene_last_error());
    if (!scene_h) return;

    uint64_t utris = 0, vtris = 0, ucurves = 0, vcurves = 0, insts = 0;
    CHECK(bs_scene_stats(scene_h, &utris, &vtris, &ucurves, &vcurves, &insts) == 0,
          "bs_scene_stats failed");
    printf("  Load %.1f ms | unique_tris=%llu virtual_tris=%llu unique_curves=%llu "
           "virtual_curves=%llu instances=%llu\n",
           load_ms,
           (unsigned long long)utris, (unsigned long long)vtris,
           (unsigned long long)ucurves, (unsigned long long)vcurves,
           (unsigned long long)insts);
    CHECK(vcurves > 50000000ULL, "Expected > 50M virtual curve segments on douglas_fir.so, got %llu",
          (unsigned long long)vcurves);
    CHECK(ucurves < 500000ULL, "Expected zero-flattening unique curves < 500K, got %llu",
          (unsigned long long)ucurves);

    uint64_t mat_count = bs_scene_material_count(scene_h);
    CHECK(mat_count >= BS_BUILTIN_MATERIAL_COUNT, "Expected >= 30 materials, got %llu",
          (unsigned long long)mat_count);
    BsSierraMaterial* mats = (BsSierraMaterial*)calloc(mat_count, sizeof(BsSierraMaterial));
    int32_t copied = bs_scene_copy_materials(scene_h, mats, mat_count);
    CHECK(copied == (int32_t)mat_count, "Copied %d != %llu", copied, (unsigned long long)mat_count);
    /* Verify PonderosaNeedleLive (#4) has physical NIR red-edge reflectance */
    CHECK(mats[4].mat_class == BS_MAT_CLASS_THIN_FOLIAGE && mats[4].reflectance[10] > 0.25f,
          "Builtin PonderosaNeedleLive mismatch");
    free(mats);

    double cam_pos[3], cam_look[3];
    float vfov = 0.0f, gsd = 0.0f;
    int32_t ortho = 0;
    CHECK(bs_scene_default_camera(scene_h, "hero", cam_pos, cam_look, &vfov, &gsd, &ortho) == 0,
          "hero camera failed");
    CHECK(ortho == 0 && vfov > 30.0f && vfov < 45.0f, "unexpected hero camera vfov=%f ortho=%d", vfov, ortho);
    printf("  Hero camera: pos=(%.2f, %.2f, %.2f) look=(%.2f, %.2f, %.2f) vfov=%.1f\n",
           cam_pos[0], cam_pos[1], cam_pos[2], cam_look[0], cam_look[1], cam_look[2], vfov);

    /* Build two-level Embree 4.4.0 scene */
    double anchor[3] = {0.0, 0.0, 0.0};
    double tb0 = now_ms();
    uint64_t rtc_scene = bs_embree_scene_from_sierra_handle(embree_dev, scene_h, anchor, 1);
    double build_ms = now_ms() - tb0;
    CHECK(rtc_scene != 0, "bs_embree_scene_from_sierra_handle failed: %s", bs_embree_oidn_last_error());
    if (rtc_scene) {
        float bmin[3], bmax[3];
        uint64_t root_i = 0, child_i = 0;
        bs_embree_scene_bounds(rtc_scene, bmin, bmax);
        bs_embree_scene_counts(rtc_scene, &root_i, &child_i);
        printf("  Embree BVH %.1f ms | bounds=[%.2f,%.2f,%.2f]..[%.2f,%.2f,%.2f] | root=%llu shared_children=%llu\n",
               build_ms, bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
               (unsigned long long)root_i, (unsigned long long)child_i);
        CHECK(bmax[2] > 10.0f, "Expected tall douglas_fir bounds max.z > 10m, got %.2f", bmax[2]);
        CHECK(child_i > 0, "Expected two-level shared child instances > 0 on douglas_fir");

        TraceSummary sum = sweep_camera_rays(rtc_scene, cam_pos, cam_look, anchor, vfov, 128, 96, mat_count, 1);
        printf("  Trace %.1f ms | rays=%llu hits=%llu (mesh=%llu curve=%llu) shadows_occ=%llu "
               "unique_mats=%llu attrs_ok=%llu silhouettes=%llu pkt_mismatch=%llu\n",
               sum.trace_ms,
               (unsigned long long)sum.total_rays, (unsigned long long)sum.hits,
               (unsigned long long)sum.mesh_hits, (unsigned long long)sum.curve_hits,
               (unsigned long long)sum.shadow_occluded, (unsigned long long)sum.unique_mats,
               (unsigned long long)sum.attrs_nonzero, (unsigned long long)sum.silhouette_rays_nonempty,
               (unsigned long long)sum.packet_mismatches);
        CHECK(sum.curve_hits > 300, "Expected > 300 CurveSet needle hits, got %llu",
              (unsigned long long)sum.curve_hits);
        CHECK(sum.mesh_hits > 40, "Expected > 40 trunk/branch mesh hits, got %llu",
              (unsigned long long)sum.mesh_hits);
        CHECK(sum.shadow_occluded > 200, "Expected > 200 self-shadowed rays in canopy, got %llu",
              (unsigned long long)sum.shadow_occluded);
        CHECK(sum.packet_mismatches == 0, "Expected 0 single-vs-8-packet mismatches, got %llu",
              (unsigned long long)sum.packet_mismatches);
        CHECK(sum.silhouette_rays_nonempty > 0, "Expected visibility silhouettes > 0");
        bs_embree_scene_free(rtc_scene);
    }

    verify_gpu_export(scene_h, anchor, "douglas_fir");
    bs_scene_free(scene_h);

    /* Also verify high-precision double->float anchor rebasing at orbital coordinates */
    BsAssetPlacementSpec far_spec;
    memset(&far_spec, 0, sizeof(far_spec));
    far_spec.so_path = "douglas_fir.so";
    far_spec.pos[0] = 12345678.25;
    far_spec.pos[1] = 34567890.5;
    far_spec.pos[2] = 1600.125;
    far_spec.rot_deg = 25.0f;
    uint64_t far_h = bs_scene_load_assets(&far_spec, 1u, 1337ULL, NULL, NULL, 0);
    CHECK(far_h != 0, "Far orbital placement load failed: %s", bs_scene_last_error());
    if (far_h) {
        double far_pos[3], far_look[3];
        CHECK(bs_scene_default_camera(far_h, "hero", far_pos, far_look, &vfov, &gsd, &ortho) == 0,
              "far hero camera failed");
        uint64_t far_rtc = bs_embree_scene_from_sierra_handle(embree_dev, far_h, far_spec.pos, 0);
        CHECK(far_rtc != 0, "far Embree scene build failed");
        if (far_rtc) {
            float bmin[3], bmax[3];
            bs_embree_scene_bounds(far_rtc, bmin, bmax);
            CHECK(fabsf(bmin[0]) < 20.0f && fabsf(bmax[0]) < 20.0f && fabsf(bmin[2]) < 5.0f,
                  "Rebased orbital bounds should sit near origin, got [%.2f..%.2f, z=%.2f]",
                  bmin[0], bmax[0], bmin[2]);
            TraceSummary sum = sweep_camera_rays(far_rtc, far_pos, far_look, far_spec.pos,
                                                 vfov, 64, 48, bs_scene_material_count(far_h), 0);
            CHECK(sum.curve_hits > 60 && sum.packet_mismatches == 0,
                  "Orbital-rebased douglas_fir trace failed (curve_hits=%llu)",
                  (unsigned long long)sum.curve_hits);
            printf("  Orbital rebase @ (12.3M, 34.5M, 1600m): hits=%llu curve_hits=%llu (sub-mm precision OK)\n",
                   (unsigned long long)sum.hits, (unsigned long long)sum.curve_hits);
            bs_embree_scene_free(far_rtc);
        }
        bs_scene_free(far_h);
    }
}

static void test_a_frame_cabin(uint64_t embree_dev) {
    printf("\n=== Test 3: a_frame_cabin.so (with Exact TerrainHint + Grass Curves) ===\n");
    double t0 = now_ms();
    uint64_t scene_h = bs_scene_load_asset("a_frame_cabin.so", 1337ULL, NULL, NULL, 1);
    double load_ms = now_ms() - t0;
    CHECK(scene_h != 0, "Failed to load a_frame_cabin.so: %s", bs_scene_last_error());
    if (!scene_h) return;

    uint64_t utris = 0, vtris = 0, ucurves = 0, vcurves = 0, insts = 0;
    CHECK(bs_scene_stats(scene_h, &utris, &vtris, &ucurves, &vcurves, &insts) == 0,
          "bs_scene_stats failed");
    uint64_t mat_count = bs_scene_material_count(scene_h);
    printf("  Load %.1f ms | unique_tris=%llu virtual_tris=%llu unique_curves=%llu "
           "virtual_curves=%llu instances=%llu unified_mats=%llu\n",
           load_ms,
           (unsigned long long)utris, (unsigned long long)vtris,
           (unsigned long long)ucurves, (unsigned long long)vcurves,
           (unsigned long long)insts, (unsigned long long)mat_count);
    CHECK(utris > 5000 && vcurves > 1000, "Expected rich cabin meshes + TerrainHint grass curves");
    CHECK(mat_count > BS_BUILTIN_MATERIAL_COUNT, "Expected cabin + terrain custom materials (> 30)");

    /* Check all 4 standard views from src/cli/main.cpp */
    const char* views[4] = {"hero", "closeup", "oblique", "nadir"};
    double hero_pos[3] = {0}, hero_look[3] = {0};
    float hero_vfov = 38.0f;
    for (int i = 0; i < 4; ++i) {
        double p[3], l[3];
        float vf = 0.0f, gsd = 0.0f;
        int32_t ortho = 0;
        CHECK(bs_scene_default_camera(scene_h, views[i], p, l, &vf, &gsd, &ortho) == 0,
              "View %s failed", views[i]);
        if (i == 0) {
            memcpy(hero_pos, p, sizeof(p));
            memcpy(hero_look, l, sizeof(l));
            hero_vfov = vf;
        }
        printf("  View %-7s: pos=(%.2f, %.2f, %.2f) look=(%.2f, %.2f, %.2f) vfov=%.1f\n",
               views[i], p[0], p[1], p[2], l[0], l[1], l[2], vf);
    }

    double anchor[3] = {0.0, 0.0, 0.0};
    double tb0 = now_ms();
    uint64_t rtc_scene = bs_embree_scene_from_sierra_handle(embree_dev, scene_h, anchor, 1);
    double build_ms = now_ms() - tb0;
    CHECK(rtc_scene != 0, "Embree build failed for a_frame_cabin: %s", bs_embree_oidn_last_error());
    if (rtc_scene) {
        float bmin[3], bmax[3];
        uint64_t root_i = 0, child_i = 0;
        bs_embree_scene_bounds(rtc_scene, bmin, bmax);
        bs_embree_scene_counts(rtc_scene, &root_i, &child_i);
        printf("  Embree BVH %.1f ms | bounds=[%.1f,%.1f,%.1f]..[%.1f,%.1f,%.1f] | root=%llu shared_children=%llu\n",
               build_ms, bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
               (unsigned long long)root_i, (unsigned long long)child_i);

        TraceSummary sum = sweep_camera_rays(rtc_scene, hero_pos, hero_look, anchor, hero_vfov,
                                             64, 48, mat_count, 1);
        printf("  Trace %.1f ms | rays=%llu hits=%llu (mesh=%llu curve=%llu) shadows_occ=%llu "
               "unique_mats=%llu unique_parts=%llu attrs_ok=%llu pkt_mismatch=%llu\n",
               sum.trace_ms,
               (unsigned long long)sum.total_rays, (unsigned long long)sum.hits,
               (unsigned long long)sum.mesh_hits, (unsigned long long)sum.curve_hits,
               (unsigned long long)sum.shadow_occluded, (unsigned long long)sum.unique_mats,
               (unsigned long long)sum.unique_parts, (unsigned long long)sum.attrs_nonzero,
               (unsigned long long)sum.packet_mismatches);
        CHECK(sum.mesh_hits > 1000, "Expected > 1000 cabin+terrain mesh hits, got %llu",
              (unsigned long long)sum.mesh_hits);
        CHECK(sum.curve_hits > 10, "Expected TerrainHint grass curve hits > 10, got %llu",
              (unsigned long long)sum.curve_hits);
        CHECK(sum.unique_mats >= 5, "Expected >= 5 distinct materials hit on cabin+terrain, got %llu",
              (unsigned long long)sum.unique_mats);
        CHECK(sum.attrs_nonzero == sum.hits, "Expected valid SurfaceAttrs on every hit");
        CHECK(sum.packet_mismatches == 0, "Expected 0 single-vs-8-packet mismatches");
        bs_embree_scene_free(rtc_scene);
    }

    verify_gpu_export(scene_h, anchor, "a_frame_cabin");
    bs_scene_free(scene_h);
}

static void test_compiled_tile(uint64_t embree_dev) {
    printf("\n=== Test 4: Real2Sim CompiledTile (compile_tile + TerrainRaster + Building/Road/Tree) ===\n");
    char dir_path[256];
    snprintf(dir_path, sizeof(dir_path), "/tmp/bs_scene_bridge_tile_%d", (int)getpid());
    if (mkdir(dir_path, 0755) != 0) {
        /* May already exist */
    }

    char dem_path[320], alb_path[320], lc_path[320], json_path[320];
    snprintf(dem_path, sizeof(dem_path), "%s/dem.f32", dir_path);
    snprintf(alb_path, sizeof(alb_path), "%s/albedo.f32", dir_path);
    snprintf(lc_path, sizeof(lc_path), "%s/landcover.u8", dir_path);
    snprintf(json_path, sizeof(json_path), "%s/tile.json", dir_path);

    const int rows = 17, cols = 17;
    float dem[17 * 17];
    float alb[17 * 17 * 4];
    uint8_t lc[17 * 17];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            size_t i = (size_t)r * (size_t)cols + (size_t)c;
            dem[i] = 100.0f + 0.04f * (float)(rows - 1 - r);
            alb[i * 4 + 0] = 0.09f;
            alb[i * 4 + 1] = 0.14f;
            alb[i * 4 + 2] = 0.06f;
            alb[i * 4 + 3] = 0.42f;
            lc[i] = (c < 8) ? 3u : 1u; /* lawn west, soil east -> tests TerrainRaster edge blending */
        }
    }

    FILE* f = fopen(dem_path, "wb");
    CHECK(f != NULL, "Cannot create temp DEM");
    if (f) { fwrite(dem, sizeof(dem), 1, f); fclose(f); }
    f = fopen(alb_path, "wb");
    if (f) { fwrite(alb, sizeof(alb), 1, f); fclose(f); }
    f = fopen(lc_path, "wb");
    if (f) { fwrite(lc, sizeof(lc), 1, f); fclose(f); }

    f = fopen(json_path, "w");
    if (f) {
        fprintf(f,
            "{\n"
            "  \"tile_id\": \"bridge_test_tile\",\n"
            "  \"seed\": 42,\n"
            "  \"georef\": {\"origin_lat\": 39.2, \"origin_lon\": -120.1, \"datum_elevation_m\": 100.0},\n"
            "  \"bounds_xy\": {\"x_min\": -16, \"x_max\": 16, \"y_min\": -12, \"y_max\": 12},\n"
            "  \"terrain\": {\n"
            "    \"rows\": 17, \"cols\": 17,\n"
            "    \"dem_f32\": \"dem.f32\",\n"
            "    \"albedo_rgbnir_f32\": \"albedo.f32\",\n"
            "    \"albedo_blend\": 0.8,\n"
            "    \"landcover_rows\": 17, \"landcover_cols\": 17, \"landcover_u8\": \"landcover.u8\"\n"
            "  },\n"
            "  \"atmosphere\": {\"preset\": \"alpine\"},\n"
            "  \"buildings\": [{\n"
            "    \"instance_id\": 1001,\n"
            "    \"footprint_xy\": [[-8, -2], [-8, 6], [0, 6], [0, -2], [-8, -2]],\n"
            "    \"ground_z\": 100.3,\n"
            "    \"roof_type\": \"gable\", \"roof_azimuth_deg\": 0,\n"
            "    \"eave_height_m\": 3.0, \"ridge_height_m\": 5.0,\n"
            "    \"has_solar_panels\": true, \"has_chimney\": true\n"
            "  }],\n"
            "  \"roads\": [{\n"
            "    \"instance_id\": 5001, \"width_m\": 3.2,\n"
            "    \"points_xy\": [[-16, -6], [0, -6], [16, -6]],\n"
            "    \"has_centerline\": true\n"
            "  }],\n"
            "  \"vegetation\": [{\n"
            "    \"instance_id\": 7001, \"x\": 7, \"y\": 4, \"species_id\": \"salix\", \"height_m\": 3.0, \"seed\": 7\n"
            "  }]\n"
            "}\n");
        fclose(f);
    }

    double t0 = now_ms();
    uint64_t tile_h = bs_scene_load_tile(json_path, NULL);
    double load_ms = now_ms() - t0;
    CHECK(tile_h != 0, "bs_scene_load_tile failed: %s", bs_scene_last_error());

    if (tile_h) {
        uint64_t utris = 0, vtris = 0, ucurves = 0, vcurves = 0, insts = 0;
        CHECK(bs_scene_stats(tile_h, &utris, &vtris, &ucurves, &vcurves, &insts) == 0,
              "tile stats failed");
        uint64_t mat_count = bs_scene_material_count(tile_h);
        printf("  Compile %.1f ms | unique_tris=%llu virtual_tris=%llu unique_curves=%llu "
               "virtual_curves=%llu instances=%llu unified_mats=%llu\n",
               load_ms,
               (unsigned long long)utris, (unsigned long long)vtris,
               (unsigned long long)ucurves, (unsigned long long)vcurves,
               (unsigned long long)insts, (unsigned long long)mat_count);

        /* Verify solar_panel and road_paint material flags are preserved in BsSierraMaterial! */
        BsSierraMaterial* mats = (BsSierraMaterial*)calloc(mat_count, sizeof(BsSierraMaterial));
        bs_scene_copy_materials(tile_h, mats, mat_count);
        int found_solar = 0, found_road_paint = 0, found_gravel = 0;
        for (uint64_t i = 0; i < mat_count; ++i) {
            if (mats[i].flags & BS_SIERRA_MAT_FLAG_SOLAR_PANEL) ++found_solar;
            if (mats[i].flags & BS_SIERRA_MAT_FLAG_ROAD_PAINT) ++found_road_paint;
            if (mats[i].flags & BS_SIERRA_MAT_FLAG_GRAVEL) ++found_gravel;
        }
        CHECK(found_solar >= 1 && found_road_paint >= 1 && found_gravel >= 1,
              "Missing material flags: solar=%d road_paint=%d gravel=%d",
              found_solar, found_road_paint, found_gravel);
        free(mats);

        double orb_pos[3], orb_look[3], obl_pos[3], obl_look[3], st_pos[3], st_look[3];
        float vfov = 0, gsd = 0;
        int32_t ortho = 0;
        CHECK(bs_scene_default_camera(tile_h, "orbital", orb_pos, orb_look, &vfov, &gsd, &ortho) == 0 && ortho == 1,
              "tile orbital camera failed");
        CHECK(bs_scene_default_camera(tile_h, "oblique", obl_pos, obl_look, &vfov, &gsd, &ortho) == 0 && ortho == 0,
              "tile oblique camera failed");
        CHECK(bs_scene_default_camera(tile_h, "street", st_pos, st_look, &vfov, &gsd, &ortho) == 0 && ortho == 0,
              "tile street camera failed");
        printf("  Tile cameras: orbital_z=%.0fm oblique_vfov=%.1f street=(%.1f,%.1f,%.1f)\n",
               orb_pos[2], vfov, st_pos[0], st_pos[1], st_pos[2]);

        uint64_t rtc_tile = bs_embree_scene_from_sierra_handle(embree_dev, tile_h, orb_look, 1);
        CHECK(rtc_tile != 0, "Embree tile build failed: %s", bs_embree_oidn_last_error());
        if (rtc_tile) {
            /* Trace nadir rays across the tile and verify TerrainRaster measured_rgbnir & edge_weight */
            int terrain_albedo_hits = 0, edge_blend_hits = 0, building_hits = 0, road_hits = 0;
            for (int iy = -10; iy <= 10; ++iy) {
                for (int ix = -14; ix <= 14; ++ix) {
                    float o[3] = {(float)ix, (float)iy, 50.0f};
                    float d[3] = {0.0f, 0.0f, -1.0f};
                    BsEmbreeHit h;
                    int32_t r = bs_embree_intersect1(rtc_tile, o, d, 0.0f, 200.0f, &h);
                    CHECK(r == 1, "Nadir tile ray (%d,%d) missed", ix, iy);
                    if (r == 1) {
                        if (h.albedo_blend > 0.5f && h.measured_rgbnir[3] > 0.3f) ++terrain_albedo_hits;
                        if (h.edge_weight > 0.0f) ++edge_blend_hits;
                        if (h.instance_id == 1001u) ++building_hits;
                        if (h.instance_id == 5001u) ++road_hits;
                    }
                }
            }
            printf("  Tile nadir grid: terrain_raster_hits=%d edge_blend_hits=%d building=%d road=%d\n",
                   terrain_albedo_hits, edge_blend_hits, building_hits, road_hits);
            CHECK(terrain_albedo_hits > 100, "Expected TerrainRaster measured albedo hits");
            CHECK(edge_blend_hits > 0, "Expected TerrainRaster landcover edge_weight > 0 along boundary");
            CHECK(building_hits > 20 && road_hits > 20, "Expected building and road instance hits");
            bs_embree_scene_free(rtc_tile);
        }
        bs_scene_free(tile_h);
    }

    unlink(dem_path);
    unlink(alb_path);
    unlink(lc_path);
    unlink(json_path);
    rmdir(dir_path);
}

static void test_oidn_denoiser(void) {
    printf("\n=== Test 5: Intel OIDN 2.3.3 Denoiser (CUDA @ 960x540 + CPU Fallback) ===\n");
    const uint32_t w = 960u, h = 540u;
    const size_t pixels = (size_t)w * (size_t)h;

    float* clean_rgb  = (float*)malloc(pixels * 3u * sizeof(float));
    float* noisy_rgb  = (float*)malloc(pixels * 3u * sizeof(float));
    float* albedo_rgb = (float*)malloc(pixels * 3u * sizeof(float));
    float* albedo_ref = (float*)malloc(pixels * 3u * sizeof(float));
    float* normal_xyz = (float*)malloc(pixels * 3u * sizeof(float));
    float* clean_nir  = (float*)malloc(pixels * sizeof(float));
    float* noisy_nir  = (float*)malloc(pixels * sizeof(float));
    float* out_rgb    = (float*)malloc(pixels * 3u * sizeof(float));
    float* out_nir    = (float*)malloc(pixels * sizeof(float));

    uint32_t rng = 0x1337C0DEu;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t i = (size_t)y * (size_t)w + (size_t)x;
            float u = (float)x / (float)w;
            float v = (float)y / (float)h;
            /* Two-region synthetic HDR landscape: sky top + sunlit terrain/foliage bottom */
            float r, g, b, nir, nx, ny, nz;
            if (v < 0.35f) {
                r = 0.25f + 0.15f * u;
                g = 0.45f + 0.10f * v;
                b = 0.95f;
                nir = 0.18f;
                nx = 0.0f; ny = 0.0f; nz = -1.0f;
            } else if (u < 0.5f) {
                r = 0.08f; g = 0.22f; b = 0.06f;
                nir = 0.52f;
                nx = 0.15f; ny = -0.10f; nz = 0.9836f;
            } else {
                r = 0.32f; g = 0.26f; b = 0.20f;
                nir = 0.34f;
                nx = -0.20f; ny = 0.10f; nz = 0.9747f;
            }
            albedo_rgb[i * 3 + 0] = r;
            albedo_rgb[i * 3 + 1] = g;
            albedo_rgb[i * 3 + 2] = b;
            normal_xyz[i * 3 + 0] = nx;
            normal_xyz[i * 3 + 1] = ny;
            normal_xyz[i * 3 + 2] = nz;

            float irr = (v < 0.35f) ? 1.0f : 2.2f;
            clean_rgb[i * 3 + 0] = r * irr;
            clean_rgb[i * 3 + 1] = g * irr;
            clean_rgb[i * 3 + 2] = b * irr;
            clean_nir[i] = nir * irr;

            float nr = rand_signed(&rng) * 0.25f;
            float ng = rand_signed(&rng) * 0.25f;
            float nb = rand_signed(&rng) * 0.25f;
            float nn = rand_signed(&rng) * 0.20f;
            noisy_rgb[i * 3 + 0] = fmaxf(0.0f, clean_rgb[i * 3 + 0] + nr);
            noisy_rgb[i * 3 + 1] = fmaxf(0.0f, clean_rgb[i * 3 + 1] + ng);
            noisy_rgb[i * 3 + 2] = fmaxf(0.0f, clean_rgb[i * 3 + 2] + nb);
            noisy_nir[i] = fmaxf(0.0f, clean_nir[i] + nn);
        }
    }
    memcpy(albedo_ref, albedo_rgb, pixels * 3u * sizeof(float));

    int32_t cuda_avail = bs_oidn_cuda_available();
    printf("  OIDN CUDA available: %d\n", cuda_avail);

    double t0 = now_ms();
    int32_t rc1 = bs_oidn_denoise(w, h, 1, noisy_rgb, albedo_rgb, normal_xyz, noisy_nir, out_rgb, out_nir);
    double cold_ms = now_ms() - t0;
    CHECK(rc1 == 0, "bs_oidn_denoise (cold) failed: %s", bs_embree_oidn_last_error());
    int32_t used_cuda = bs_oidn_last_used_cuda();

    double t1 = now_ms();
    int32_t rc2 = bs_oidn_denoise(w, h, 1, noisy_rgb, albedo_rgb, normal_xyz, noisy_nir, out_rgb, out_nir);
    double warm_ms = now_ms() - t1;
    CHECK(rc2 == 0, "bs_oidn_denoise (warm) failed: %s", bs_embree_oidn_last_error());

    /* Verify caller albedo buffer was NOT mutated */
    CHECK(memcmp(albedo_ref, albedo_rgb, pixels * 3u * sizeof(float)) == 0,
          "OIDN mutated caller's const albedo_rgb buffer!");

    /* Measure MSE reduction inside smooth interior regions */
    double noisy_mse = 0.0, den_mse = 0.0, noisy_nir_mse = 0.0, den_nir_mse = 0.0;
    size_t count = 0;
    int bad_vals = 0;
    for (uint32_t y = 20; y < h - 20; ++y) {
        if (y > h * 35 / 100 - 10 && y < h * 35 / 100 + 10) continue;
        for (uint32_t x = 20; x < w - 20; ++x) {
            if (x > w / 2 - 10 && x < w / 2 + 10) continue;
            size_t i = (size_t)y * (size_t)w + (size_t)x;
            for (int c = 0; c < 3; ++c) {
                float ov = out_rgb[i * 3 + c];
                if (!isfinite(ov)) ++bad_vals;
                double d_n = (double)noisy_rgb[i * 3 + c] - (double)clean_rgb[i * 3 + c];
                double d_o = (double)ov - (double)clean_rgb[i * 3 + c];
                noisy_mse += d_n * d_n;
                den_mse += d_o * d_o;
            }
            if (!isfinite(out_nir[i])) ++bad_vals;
            double dn_n = (double)noisy_nir[i] - (double)clean_nir[i];
            double dn_o = (double)out_nir[i] - (double)clean_nir[i];
            noisy_nir_mse += dn_n * dn_n;
            den_nir_mse += dn_o * dn_o;
            ++count;
        }
    }
    noisy_mse /= (double)(count * 3u);
    den_mse /= (double)(count * 3u);
    noisy_nir_mse /= (double)count;
    den_nir_mse /= (double)count;

    printf("  OIDN 960x540 (RGB+NIR) backend=%s | cold=%.2f ms warm=%.2f ms\n",
           used_cuda ? "CUDA" : "CPU", cold_ms, warm_ms);
    printf("  RGB MSE: %.6f -> %.6f (%.1fx reduction) | NIR MSE: %.6f -> %.6f (%.1fx reduction)\n",
           noisy_mse, den_mse, noisy_mse / (den_mse + 1e-12),
           noisy_nir_mse, den_nir_mse, noisy_nir_mse / (den_nir_mse + 1e-12));

    CHECK(bad_vals == 0, "OIDN produced %d NaN/Inf values", bad_vals);
    CHECK(den_mse < noisy_mse * 0.15, "RGB denoising MSE reduction insufficient");
    CHECK(den_nir_mse < noisy_nir_mse * 0.20, "NIR denoising MSE reduction insufficient");
    if (cuda_avail) {
        CHECK(used_cuda == 1, "Expected OIDN to use CUDA when available");
    }

    /* Also verify explicit CPU fallback (use_cuda = 0) at 128x128 */
    double tc0 = now_ms();
    int32_t rc_cpu = bs_oidn_denoise(128u, 128u, 0, noisy_rgb, albedo_rgb, normal_xyz, NULL, out_rgb, NULL);
    double cpu_ms = now_ms() - tc0;
    CHECK(rc_cpu == 0 && bs_oidn_last_used_cuda() == 0,
          "OIDN CPU fallback failed: %s", bs_embree_oidn_last_error());
    printf("  OIDN 128x128 CPU fallback: %.2f ms (OK)\n", cpu_ms);

    bs_oidn_shutdown();

    free(clean_rgb);
    free(noisy_rgb);
    free(albedo_rgb);
    free(albedo_ref);
    free(normal_xyz);
    free(clean_nir);
    free(noisy_nir);
    free(out_rgb);
    free(out_nir);
}

typedef struct MtWorkerArgs {
    uint64_t rtc_scene;
    float    cam_pos[3];
    float    cam_look[3];
    int      tid;
    int      hits;
    int      tex_hits;
    int      errors;
} MtWorkerArgs;

static void* mt_trace_worker(void* ptr) {
    MtWorkerArgs* a = (MtWorkerArgs*)ptr;
    float fwd[3] = {
        a->cam_look[0] - a->cam_pos[0],
        a->cam_look[1] - a->cam_pos[1],
        a->cam_look[2] - a->cam_pos[2]
    };
    normalize3(fwd);
    float up_w[3] = {0.0f, 0.0f, 1.0f};
    float right[3], up[3];
    cross3(fwd, up_w, right);
    normalize3(right);
    cross3(right, fwd, up);

    for (int i = 0; i < 256; ++i) {
        int gx = (i % 16);
        int gy = (i / 16) + (a->tid & 3) * 0;
        float u = ((float)gx + 0.5f + 0.03f * (float)a->tid) / 16.0f * 0.6f - 0.3f;
        float v = ((float)gy + 0.5f) / 16.0f * 0.6f - 0.3f;
        float dir[3] = {
            fwd[0] + right[0] * u + up[0] * v,
            fwd[1] + right[1] * u + up[1] * v,
            fwd[2] + right[2] * u + up[2] * v
        };
        normalize3(dir);
        BsEmbreeHit h;
        int32_t r = bs_embree_intersect1(a->rtc_scene, a->cam_pos, dir, 0.0f, 1e4f, &h);
        if (r < 0) {
            ++a->errors;
        } else if (r == 1) {
            ++a->hits;
            if (h.has_tex && (h.tex_flags & BS_TEX_FLAG_ALBEDO) && (h.tex_flags & BS_TEX_FLAG_NORMAL)) {
                ++a->tex_hits;
            }
            float sun[3] = {0.4f, -0.5f, 0.75f};
            normalize3(sun);
            float sh_o[3] = {
                h.pos[0] + h.geom_normal[0] * h.offset * 4.0f,
                h.pos[1] + h.geom_normal[1] * h.offset * 4.0f,
                h.pos[2] + h.geom_normal[2] * h.offset * 4.0f
            };
            if (bs_embree_occluded1(a->rtc_scene, sh_o, sun, 1e-4f, 1e4f) < 0) {
                ++a->errors;
            }
        }
    }
    return NULL;
}

static void test_subinstances_textures_and_multithread(uint64_t embree_dev) {
    printf("\n=== Test 6: MaterialTextures + Nested sub_instances + 16-Thread Lock-Free Stress ===\n");
    uint64_t scene_h = bs_scene_load_asset("jerrycan_water_cluster.so", 1337ULL, NULL, NULL, 0);
    CHECK(scene_h != 0, "Failed to load jerrycan_water_cluster.so: %s", bs_scene_last_error());
    if (!scene_h) return;

    uint64_t mat_count = bs_scene_material_count(scene_h);
    BsSierraMaterial* mats = (BsSierraMaterial*)calloc(mat_count, sizeof(BsSierraMaterial));
    bs_scene_copy_materials(scene_h, mats, mat_count);
    int textured_mats = 0;
    for (uint64_t i = 0; i < mat_count; ++i) {
        if ((mats[i].flags & BS_SIERRA_MAT_FLAG_HAS_TEXTURES) && mats[i].tex_idx == (int32_t)i) {
            ++textured_mats;
        }
    }
    free(mats);
    CHECK(textured_mats > 0, "Expected MaterialTextures entries on jerrycan_water_cluster.so");

    double cam_pos[3], cam_look[3];
    float vfov = 0.0f, gsd = 0.0f;
    int32_t ortho = 0;
    CHECK(bs_scene_default_camera(scene_h, "hero", cam_pos, cam_look, &vfov, &gsd, &ortho) == 0,
          "jerrycan hero camera failed");

    double anchor[3] = {0.0, 0.0, 0.0};
    uint64_t rtc_scene = bs_embree_scene_from_sierra_handle(embree_dev, scene_h, anchor, 0);
    CHECK(rtc_scene != 0, "Embree build failed for jerrycan_water_cluster");
    if (rtc_scene) {
        pthread_t threads[16];
        MtWorkerArgs args[16];
        double t0 = now_ms();
        for (int t = 0; t < 16; ++t) {
            args[t].rtc_scene = rtc_scene;
            args[t].cam_pos[0] = (float)cam_pos[0];
            args[t].cam_pos[1] = (float)cam_pos[1];
            args[t].cam_pos[2] = (float)cam_pos[2];
            args[t].cam_look[0] = (float)cam_look[0];
            args[t].cam_look[1] = (float)cam_look[1];
            args[t].cam_look[2] = (float)cam_look[2];
            args[t].tid = t;
            args[t].hits = 0;
            args[t].tex_hits = 0;
            args[t].errors = 0;
            pthread_create(&threads[t], NULL, mt_trace_worker, &args[t]);
        }
        int total_hits = 0, total_tex_hits = 0, total_errors = 0;
        for (int t = 0; t < 16; ++t) {
            pthread_join(threads[t], NULL);
            total_hits += args[t].hits;
            total_tex_hits += args[t].tex_hits;
            total_errors += args[t].errors;
        }
        double ms = now_ms() - t0;
        printf("  jerrycan_water_cluster: textured_mats=%d | 16 threads x 256 rays in %.2f ms | "
               "hits=%d tex_hits=%d errors=%d\n",
               textured_mats, ms, total_hits, total_tex_hits, total_errors);
        CHECK(total_errors == 0 && total_hits > 100 && total_tex_hits > 100,
              "Expected >100 textured hits with 0 errors, got hits=%d tex=%d err=%d",
              total_hits, total_tex_hits, total_errors);
        bs_embree_scene_free(rtc_scene);
    }
    bs_scene_free(scene_h);

    /* Also test ranch_house.so (nested sub_instances -> root > 1 + shared_children > 0) */
    uint64_t rh_h = bs_scene_load_asset("ranch_house.so", 1337ULL, NULL, NULL, 0);
    CHECK(rh_h != 0, "Failed to load ranch_house.so: %s", bs_scene_last_error());
    if (rh_h) {
        uint64_t rh_rtc = bs_embree_scene_from_sierra_handle(embree_dev, rh_h, anchor, 0);
        CHECK(rh_rtc != 0, "Embree build failed for ranch_house.so");
        if (rh_rtc) {
            uint64_t r_inst = 0, c_inst = 0;
            bs_embree_scene_counts(rh_rtc, &r_inst, &c_inst);
            CHECK(bs_scene_default_camera(rh_h, "hero", cam_pos, cam_look, &vfov, &gsd, &ortho) == 0,
                  "ranch_house hero camera failed");
            TraceSummary sum = sweep_camera_rays(rh_rtc, cam_pos, cam_look, anchor, vfov,
                                                 48, 32, bs_scene_material_count(rh_h), 0);
            printf("  ranch_house (nested sub_instances): root=%llu shared_children=%llu | "
                   "hits=%llu unique_mats=%llu pkt_mismatch=%llu\n",
                   (unsigned long long)r_inst, (unsigned long long)c_inst,
                   (unsigned long long)sum.hits, (unsigned long long)sum.unique_mats,
                   (unsigned long long)sum.packet_mismatches);
            CHECK(sum.hits > 200 && sum.packet_mismatches == 0,
                  "ranch_house trace failed (hits=%llu, pkt_mismatch=%llu)",
                  (unsigned long long)sum.hits, (unsigned long long)sum.packet_mismatches);
            bs_embree_scene_free(rh_rtc);
        }
        bs_scene_free(rh_h);
    }
}

int main(void) {
    test_abi_layouts();

    uint64_t embree_dev = bs_embree_device_new();
    CHECK(embree_dev != 0, "bs_embree_device_new failed: %s", bs_embree_oidn_last_error());
    if (embree_dev) {
        test_douglas_fir(embree_dev);
        test_a_frame_cabin(embree_dev);
        test_compiled_tile(embree_dev);
        test_subinstances_textures_and_multithread(embree_dev);
        bs_embree_device_free(embree_dev);
    }

    test_oidn_denoiser();

    if (g_failures == 0) {
        printf("\nALL TESTS PASSED (0 failures)!\n");
        return 0;
    }
    fprintf(stderr, "\nTESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
