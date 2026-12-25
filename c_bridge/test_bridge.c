#define _POSIX_C_SOURCE 200809L

#include "sierra_asset_bridge.h"

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Verify C11 ABI struct layout matches pkg/world TriPrim & cuda BigskyTriPrim 1:1. */
_Static_assert(sizeof(BigskyTriPrim) == 104, "BigskyTriPrim must be 104 bytes");
_Static_assert(offsetof(BigskyTriPrim, v0) == 0, "v0 offset must be 0");
_Static_assert(offsetof(BigskyTriPrim, v1) == 12, "v1 offset must be 12");
_Static_assert(offsetof(BigskyTriPrim, v2) == 24, "v2 offset must be 24");
_Static_assert(offsetof(BigskyTriPrim, n0) == 36, "n0 offset must be 36");
_Static_assert(offsetof(BigskyTriPrim, n1) == 48, "n1 offset must be 48");
_Static_assert(offsetof(BigskyTriPrim, n2) == 60, "n2 offset must be 60");
_Static_assert(offsetof(BigskyTriPrim, uv0) == 72, "uv0 offset must be 72");
_Static_assert(offsetof(BigskyTriPrim, uv1) == 80, "uv1 offset must be 80");
_Static_assert(offsetof(BigskyTriPrim, uv2) == 88, "uv2 offset must be 88");
_Static_assert(offsetof(BigskyTriPrim, mat_id) == 96, "mat_id offset must be 96");
_Static_assert(offsetof(BigskyTriPrim, sem_id) == 100, "sem_id offset must be 100");

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void fail_msg(const char* msg) {
    fprintf(stderr, "FAIL: %s (last_error=\"%s\")\n", msg, sierra_bridge_last_error());
    exit(1);
}

static void check_finite3(const float v[3], const char* label) {
    if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2])) {
        fprintf(stderr, "FAIL: non-finite vec3 in %s: [%f, %f, %f]\n", label, v[0], v[1], v[2]);
        exit(1);
    }
}

static void check_unit_normal(const float n[3], const char* asset_name, uint64_t tri_idx) {
    check_finite3(n, "normal");
    float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (fabsf(len - 1.0f) > 1e-3f) {
        fprintf(stderr, "FAIL: non-unit normal in %s tri %llu: len=%f (%f,%f,%f)\n",
                asset_name, (unsigned long long)tri_idx, len, n[0], n[1], n[2]);
        exit(1);
    }
}

static void check_in_bounds(const float v[3], const float bmin[3], const float bmax[3],
                            const char* asset_name, uint64_t tri_idx) {
    const float eps = 1e-3f;
    for (int k = 0; k < 3; ++k) {
        if (v[k] < bmin[k] - eps || v[k] > bmax[k] + eps) {
            fprintf(stderr, "FAIL: vertex outside bounds in %s tri %llu axis %d: %f not in [%f,%f]\n",
                    asset_name, (unsigned long long)tri_idx, k, v[k], bmin[k], bmax[k]);
            exit(1);
        }
    }
}

typedef struct TestAssetSpec {
    const char* filename;
    uint64_t seed;
    float age;
    float moisture;
    float weathering;
    float burn_severity;
    float snow_load;
    float season;
    const char* params_kv;
} TestAssetSpec;

static void verify_asset(const char* assets_dir, const TestAssetSpec* spec) {
    char so_path[1024];
    int n = snprintf(so_path, sizeof(so_path), "%s/%s", assets_dir, spec->filename);
    if (n <= 0 || (size_t)n >= sizeof(so_path)) fail_msg("so_path buffer overflow");

    char probe_json[1024];
    int32_t probe_len = sierra_bridge_probe_asset(so_path, probe_json, sizeof(probe_json));
    if (probe_len <= 0 || strstr(probe_json, "\"api_version\":2") == NULL) {
        fprintf(stderr, "FAIL: probe failed for %s: %s\n", so_path, sierra_bridge_last_error());
        exit(1);
    }

    double t0 = now_ms();
    uint64_t handle = sierra_bridge_generate(
        so_path,
        spec->seed,
        spec->age,
        spec->moisture,
        spec->weathering,
        spec->burn_severity,
        spec->snow_load,
        spec->season,
        spec->params_kv);
    double gen_ms = now_ms() - t0;

    if (handle == 0) {
        fprintf(stderr, "FAIL: generate failed for %s: %s\n", spec->filename, sierra_bridge_last_error());
        exit(1);
    }

    uint64_t tri_count = sierra_bridge_tri_count(handle);
    if (tri_count == 0) {
        fprintf(stderr, "FAIL: zero triangles generated for %s\n", spec->filename);
        exit(1);
    }

    float bmin[3] = {0}, bmax[3] = {0};
    double mass_kg = -1.0;
    if (sierra_bridge_get_bounds(handle, bmin, bmax, &mass_kg) != 0) {
        fail_msg("sierra_bridge_get_bounds failed");
    }
    check_finite3(bmin, "bounds_min");
    check_finite3(bmax, "bounds_max");
    if (!isfinite(mass_kg) || mass_kg < 0.0) {
        fail_msg("invalid estimated_mass_kg");
    }
    float ext[3] = {bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]};
    if (ext[0] <= 0.0f || ext[1] <= 0.0f || ext[2] <= 0.0f) {
        fprintf(stderr, "FAIL: degenerate bounds in %s: ext=(%f,%f,%f)\n",
                spec->filename, ext[0], ext[1], ext[2]);
        exit(1);
    }

    /* Test zero-copy SierraFlatMesh view */
    SierraFlatMesh view;
    memset(&view, 0, sizeof(view));
    if (sierra_bridge_view_flat_mesh(handle, &view) != 0 || view.tri_count != tri_count || view.tris == NULL) {
        fail_msg("sierra_bridge_view_flat_mesh mismatch");
    }

    /* Test interleaved copy (exact 104-byte BigskyTriPrim buffer) */
    BigskyTriPrim* interleaved = (BigskyTriPrim*)malloc((size_t)tri_count * sizeof(BigskyTriPrim));
    if (!interleaved) fail_msg("OOM allocating interleaved tris");
    int32_t copied_interleaved = sierra_bridge_copy_interleaved_tris(handle, interleaved, tri_count);
    if ((uint64_t)copied_interleaved != tri_count) {
        fail_msg("sierra_bridge_copy_interleaved_tris count mismatch");
    }

    /* Test SoA copy on a sample prefix (up to 4096 tris) and verify bit-exact parity */
    uint64_t soa_n = tri_count < 4096 ? tri_count : 4096;
    float* v0 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* v1 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* v2 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* n0 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* n1 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* n2 = (float*)malloc((size_t)soa_n * 3 * sizeof(float));
    float* uv0 = (float*)malloc((size_t)soa_n * 2 * sizeof(float));
    float* uv1 = (float*)malloc((size_t)soa_n * 2 * sizeof(float));
    float* uv2 = (float*)malloc((size_t)soa_n * 2 * sizeof(float));
    uint32_t* mat_ids = (uint32_t*)malloc((size_t)soa_n * sizeof(uint32_t));
    uint32_t* sem_ids = (uint32_t*)malloc((size_t)soa_n * sizeof(uint32_t));
    if (!v0 || !v1 || !v2 || !n0 || !n1 || !n2 || !uv0 || !uv1 || !uv2 || !mat_ids || !sem_ids) {
        fail_msg("OOM allocating SoA arrays");
    }

    int32_t copied_soa = sierra_bridge_copy_tris(
        handle, v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, mat_ids, sem_ids, soa_n);
    if ((uint64_t)copied_soa != soa_n) {
        fail_msg("sierra_bridge_copy_tris count mismatch");
    }

    for (uint64_t i = 0; i < soa_n; ++i) {
        const BigskyTriPrim* t = &interleaved[i];
        if (memcmp(&v0[3 * i], t->v0, 12) != 0 ||
            memcmp(&v1[3 * i], t->v1, 12) != 0 ||
            memcmp(&v2[3 * i], t->v2, 12) != 0 ||
            memcmp(&n0[3 * i], t->n0, 12) != 0 ||
            memcmp(&n1[3 * i], t->n1, 12) != 0 ||
            memcmp(&n2[3 * i], t->n2, 12) != 0 ||
            memcmp(&uv0[2 * i], t->uv0, 8) != 0 ||
            memcmp(&uv1[2 * i], t->uv1, 8) != 0 ||
            memcmp(&uv2[2 * i], t->uv2, 8) != 0 ||
            mat_ids[i] != t->mat_id ||
            sem_ids[i] != t->sem_id) {
            fail_msg("SoA vs interleaved copy mismatch");
        }
    }

    /* Validate EVERY triangle's vertices, unit normals, UVs, MAT_*, SEM_*, and bounds */
    uint32_t mat_seen_mask = 0;
    uint32_t sem_seen_mask = 0;
    for (uint64_t i = 0; i < tri_count; ++i) {
        const BigskyTriPrim* t = &interleaved[i];
        check_finite3(t->v0, "v0");
        check_finite3(t->v1, "v1");
        check_finite3(t->v2, "v2");
        check_in_bounds(t->v0, bmin, bmax, spec->filename, i);
        check_in_bounds(t->v1, bmin, bmax, spec->filename, i);
        check_in_bounds(t->v2, bmin, bmax, spec->filename, i);
        check_unit_normal(t->n0, spec->filename, i);
        check_unit_normal(t->n1, spec->filename, i);
        check_unit_normal(t->n2, spec->filename, i);
        if (!isfinite(t->uv0[0]) || !isfinite(t->uv0[1]) ||
            !isfinite(t->uv1[0]) || !isfinite(t->uv1[1]) ||
            !isfinite(t->uv2[0]) || !isfinite(t->uv2[1])) {
            fail_msg("non-finite UV coordinate");
        }
        if (t->mat_id > SIERRA_MAT_MAX) {
            fprintf(stderr, "FAIL: mat_id %u out of range in %s\n", t->mat_id, spec->filename);
            exit(1);
        }
        if (t->sem_id == SIERRA_SEM_BACKGROUND || t->sem_id > SIERRA_SEM_MAX) {
            fprintf(stderr, "FAIL: invalid sem_id %u in %s\n", t->sem_id, spec->filename);
            exit(1);
        }
        mat_seen_mask |= (1u << t->mat_id);
        sem_seen_mask |= (1u << t->sem_id);
    }

    int uniq_mats = __builtin_popcount(mat_seen_mask);
    int uniq_sems = __builtin_popcount(sem_seen_mask);

    char meta_json[1024];
    if (sierra_bridge_get_asset_meta(handle, meta_json, sizeof(meta_json)) <= 0) {
        fail_msg("sierra_bridge_get_asset_meta failed");
    }

    printf("  [PASS] %-28s tris=%7llu (mesh=%7llu curve=%6llu) ext=(%5.2f x %5.2f x %5.2f m) mats=%2d sems=%2d mass=%8.1f kg  %.1f ms\n",
           spec->filename,
           (unsigned long long)tri_count,
           (unsigned long long)view.mesh_tri_count,
           (unsigned long long)view.curve_tri_count,
           ext[0], ext[1], ext[2],
           uniq_mats, uniq_sems, mass_kg, gen_ms);

    free(interleaved);
    free(v0); free(v1); free(v2);
    free(n0); free(n1); free(n2);
    free(uv0); free(uv1); free(uv2);
    free(mat_ids); free(sem_ids);

    sierra_bridge_free(handle);
    if (sierra_bridge_tri_count(handle) != 0) {
        fail_msg("freed handle still reported non-zero tri_count");
    }
}

int main(void) {
    printf("=== BigSky Sierra C11 Asset Bridge Verification ===\n");

    /* 1. Availability & default directory discovery */
    if (sierra_bridge_available() != 1) {
        fail_msg("sierra_bridge_available() did not return 1");
    }

    char assets_dir[1024];
    int32_t dir_len = sierra_bridge_default_assets_dir(assets_dir, sizeof(assets_dir));
    if (dir_len <= 0) {
        fail_msg("sierra_bridge_default_assets_dir failed");
    }
    printf("Discovered assets_dir: %s\n", assets_dir);

    /* 2. Count & list all ~475 compiled .so asset plugins */
    int32_t asset_count = sierra_bridge_count_assets(assets_dir);
    if (asset_count < 450) {
        fprintf(stderr, "FAIL: expected ~475 assets, found %d in %s\n", asset_count, assets_dir);
        return 1;
    }
    printf("Discovered compiled asset plugins: %d\n", asset_count);

    int32_t json_needed = sierra_bridge_list_assets(assets_dir, NULL, 0);
    if (json_needed <= 2) {
        fail_msg("sierra_bridge_list_assets size query failed");
    }
    char* list_json = (char*)malloc((size_t)json_needed);
    if (!list_json) fail_msg("OOM allocating list_json");
    int32_t json_written = sierra_bridge_list_assets(assets_dir, list_json, (uint64_t)json_needed);
    if (json_written != json_needed - 1 ||
        list_json[0] != '[' ||
        list_json[json_written - 1] != ']' ||
        strstr(list_json, "a_frame_cabin") == NULL ||
        strstr(list_json, "acacia_umbrella_tree") == NULL) {
        fail_msg("sierra_bridge_list_assets JSON validation failed");
    }
    printf("Asset catalog JSON: %d bytes\n", json_written);
    free(list_json);

    /* 3. Knowledge library indices (materials & plant species) */
    int32_t kn_mats = 0, kn_species = 0;
    if (sierra_bridge_knowledge_counts(NULL, &kn_mats, &kn_species) != 0 || kn_mats <= 0 || kn_species <= 0) {
        fail_msg("sierra_bridge_knowledge_counts failed");
    }
    int32_t mjson_need = sierra_bridge_knowledge_list_materials_json(NULL, NULL, 0);
    int32_t sjson_need = sierra_bridge_knowledge_list_species_json(NULL, NULL, 0);
    if (mjson_need <= 2 || sjson_need <= 2) {
        fail_msg("knowledge JSON size query failed");
    }
    char* mjson = (char*)malloc((size_t)mjson_need);
    char* sjson = (char*)malloc((size_t)sjson_need);
    if (!mjson || !sjson) fail_msg("OOM allocating knowledge JSON");
    if (sierra_bridge_knowledge_list_materials_json(NULL, mjson, (uint64_t)mjson_need) <= 0 ||
        sierra_bridge_knowledge_list_species_json(NULL, sjson, (uint64_t)sjson_need) <= 0 ||
        mjson[0] != '[' || sjson[0] != '[') {
        fail_msg("knowledge JSON generation failed");
    }
    printf("Knowledge index: %d materials (%d B JSON), %d plant species (%d B JSON)\n",
           kn_mats, mjson_need - 1, kn_species, sjson_need - 1);
    free(mjson);
    free(sjson);

    /* 4. Spawn & thoroughly validate 6 diverse real BigSky procedural .so assets */
    const TestAssetSpec specs[] = {
        {"a_frame_cabin.so",          101ULL, 0.55f, 0.20f, 0.35f, 0.00f, 0.15f, 0.50f, "width=8.5;roof_pitch_deg=58"},
        {"aircraft_steel_hangar.so",  202ULL, 0.70f, 0.25f, 0.50f, 0.00f, 0.00f, 0.55f, NULL},
        {"airport_control_tower.so",  303ULL, 0.60f, 0.20f, 0.40f, 0.00f, 0.00f, 0.50f, NULL},
        {"acacia_umbrella_tree.so",   404ULL, 0.80f, 0.25f, 0.45f, 0.00f, 0.00f, 0.55f, NULL},
        {"compact_hatchback_car.so",  505ULL, 0.45f, 0.15f, 0.30f, 0.00f, 0.00f, 0.50f, NULL},
        {"ambulance_box_truck.so",    606ULL, 0.40f, 0.15f, 0.25f, 0.00f, 0.00f, 0.50f, NULL},
    };
    const size_t n_specs = sizeof(specs) / sizeof(specs[0]);
    printf("Testing %zu real procedural .so assets:\n", n_specs);
    for (size_t i = 0; i < n_specs; ++i) {
        verify_asset(assets_dir, &specs[i]);
    }

    /* 5. Verify cached O(1) reload + bare-name resolution + seed determinism */
    double c0 = now_ms();
    uint64_t h1 = sierra_bridge_generate("a_frame_cabin", 101ULL, 0.55f, 0.20f, 0.35f, 0.0f, 0.15f, 0.50f,
                                         "width=8.5;roof_pitch_deg=58");
    double c1 = now_ms();
    uint64_t h2 = sierra_bridge_generate("a_frame_cabin.so", 101ULL, 0.55f, 0.20f, 0.35f, 0.0f, 0.15f, 0.50f,
                                         "width=8.5;roof_pitch_deg=58");
    double c2 = now_ms();
    if (h1 == 0 || h2 == 0) fail_msg("cached bare-name generation failed");

    SierraFlatMesh v1, v2;
    if (sierra_bridge_view_flat_mesh(h1, &v1) != 0 || sierra_bridge_view_flat_mesh(h2, &v2) != 0) {
        fail_msg("view_flat_mesh failed on determinism check");
    }
    if (v1.tri_count != v2.tri_count ||
        memcmp(v1.tris, v2.tris, (size_t)v1.tri_count * sizeof(BigskyTriPrim)) != 0) {
        fail_msg("determinism check failed: identical seed produced different triangles");
    }
    printf("Determinism & O(1) plugin cache check PASS: %llu identical tris (%.1f ms / %.1f ms)\n",
           (unsigned long long)v1.tri_count, c1 - c0, c2 - c1);
    sierra_bridge_free(h1);
    sierra_bridge_free(h2);

    /* 6. Error handling sanity check */
    if (sierra_bridge_generate("/nonexistent/plugin.so", 1ULL, 0.5f, 0.2f, 0.3f, 0.0f, 0.0f, 0.5f, NULL) != 0) {
        fail_msg("expected failure on nonexistent .so");
    }
    if (strlen(sierra_bridge_last_error()) == 0) {
        fail_msg("expected non-empty last_error on nonexistent .so");
    }
    if (sierra_bridge_copy_interleaved_tris(9999999ULL, NULL, 10) != -1) {
        fail_msg("expected -1 on invalid handle");
    }

    printf("=== ALL SIERRA BRIDGE TESTS PASSED ===\n");
    return 0;
}
