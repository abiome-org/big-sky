/* Unit test and benchmark for sierra_micro_materials_v2.cuh.
 *
 *   nvcc -O3 -arch=sm_86 -use_fast_math cuda/test_micro_materials_v2.cu -o build/test_micro_materials_v2
 *   mkdir -p build/parity
 *   BLOOD_NO_VERDICT_CACHE=1 BIGSKY_PARITY_DIR=$PWD/build/parity blood test --release -k parity_export
 *   build/test_micro_materials_v2 build/parity
 *
 * The parity directory holds the rows written by the three `*_parity_export` Blood
 * tests. Without it only the host and device builds of the header are compared. */

#include "sierra_micro_materials_v2.cuh"

#include <chrono>
#include <math.h>
#include <stdio.h>
#include <string>
#include <thread>
#include <vector>

using namespace sierra_cuda;
using namespace sierra_cuda::micro_v2;

#define HD __host__ __device__ inline

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        printf("  FAIL %s\n", what);
    }
}

static void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        exit(2);
    }
}

template <class T>
struct DeviceArray {
    T* ptr = nullptr;
    size_t n;
    explicit DeviceArray(size_t count) : n(count) { cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc"); }
    explicit DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        cuda_check(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(ptr); }
    std::vector<T> download() const {
        std::vector<T> v(n);
        cuda_check(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
};

HD float draw(uint32_t row, uint32_t k) { return hash_unit(mix_u32(row * 64u + k)); }

/* u * scale + offset rounded twice, as Blood does. Contracted inputs would differ in
 * the last bit and test the generator instead of the model. */
HD float ranged(float u, float scale, float offset) { return add_rn(mul_rn(u, scale), offset); }

HD SVec3 unit(Rn x, Rn y, Rn z) {
    Rn inv = 1.0f / sqrt_rn(x * x + y * y + z * z);
    return {(x * inv).v, (y * inv).v, (z * inv).v};
}

HD SVec3 dir_from(float u1, float u2, float min_z) {
    float z = ranged(u1, 0.999f - min_z, min_z);
    float r = sqrtf(add_rn(1.0f, -mul_rn(z, z)));
    uint32_t phi = (uint32_t)(u2 * 4294967296.0f);
    return {r * cos_turns(phi), r * sin_turns(phi), z};
}

/* ============================================================================
 * Parity rows: line-by-line mirrors of the Blood `*_parity_row` functions
 * ============================================================================ */

static constexpr uint32_t kRows = 4096u;
static constexpr int kCoreCols = 38;
static constexpr int kWorldCols = 23;
static constexpr int kPhysicsCols = 35;
static constexpr float kFrameS = 0.0333333333f;

static const char* const kCoreNames[kCoreCols] = {
    "sin_turns", "exp_neg", "asin_unit", "ln_pos", "grime.weight", "n_flake.x", "flake_alpha",
    "paint.r", "paint.g", "paint.b", "paint.nir", "paint.pdf", "cct.r", "cct.g", "cct.b", "cct.nir",
    "fixture.r", "fixture.g", "fixture.b", "fixture.nir", "window.r", "window.g", "window.b", "window.nir",
    "leaf.R.r", "leaf.R.g", "leaf.R.b", "leaf.R.nir", "leaf.T.r", "leaf.T.g", "leaf.T.b", "leaf.T.nir",
    "leaf.roughness", "leaf.chlorophyll", "fleck.r", "fleck.g", "fleck.b", "fleck.nir"};
static const char* const kWorldNames[kWorldCols] = {
    "column.r", "column.g", "column.b", "column.nir", "bed.height", "bed.normal.x", "bed.normal.y",
    "hit.x", "hit.path", "hit.fresnel", "shore.wetness", "wave.height", "wave.slope.x", "wave.slope.y",
    "caustic", "foam.energy", "foam", "puddle.film", "puddle.pool", "puddle.damp", "puddle.roughness",
    "puddle.reflectance", "puddle.normal.x"};
static const char* const kPhysicsNames[kPhysicsCols] = {
    "gust.along", "gust.across", "tip.x", "tip.y", "sway.x", "sway.y", "sway.z", "t.rolling", "t.global",
    "pose.x", "pose.y", "pose.z", "pose.qw", "pose.qx", "pose.qy", "pose.qz", "pose.cycle",
    "point.x", "point.y", "point.z", "inv_dir.x", "inv_dir.y", "inv_dir.z",
    "lean.qw", "lean.qx", "lean.qy", "lean.qz", "slerp.w", "slerp.x", "slerp.y", "slerp.z",
    "gait.hip", "gait.knee", "gait.bob", "gait.lateral"};

struct RowWriter {
    float* p;
    HD void f(float x) { *p++ = x; }
    HD void v3(SVec3 v) { f(v.x); f(v.y); f(v.z); }
    HD void v4(SVec4 v) { f(v.x); f(v.y); f(v.z); f(v.w); }
    HD void q(MQuat v) { f(v.w); f(v.x); f(v.y); f(v.z); }
};

HD void core_row(uint32_t row, float* dst) {
    RowWriter out{dst};
    float d[24];
    for (uint32_t k = 0; k < 24u; ++k) d[k] = draw(row, k);
    uint32_t h = mix_u32(row);
    out.f(sin_turns(h));
    out.f(exp_neg(d[0] * 20.0f));
    out.f(asin_unit(d[1]));
    out.f(ln_pos(d[2] + 0.001f));

    SVec3 p{ranged(d[3], 4.4f, -2.2f), ranged(d[4], 1.8f, -0.9f), d[5] * 1.2f};
    SVec3 v = dir_from(d[6], d[7], 0.05f);
    SVec3 l = dir_from(d[8], d[9], 0.05f);
    ClearcoatPaint paint = paint_metallic({d[10], d[11], d[12], 0.4f}, h);
    PaintPoint pt = paint_point(paint, grime_road_car(d[13], d[14], h), p, {0.0f, 0.0f, 1.0f}, d[15] * 0.002f);
    out.f(pt.dust_weight);
    out.f(pt.n_flake.x);
    out.f(pt.flake_alpha);
    PaintEval e = paint_eval(pt, v, l);
    out.v4(e.value);
    out.f(e.pdf);

    SVec3 k = cct_to_linear_rgb(ranged(d[16], 8000.0f, 1700.0f));
    out.v4({k.x, k.y, k.z, 0.0f});
    SVec3 aim = normalize(SVec3{0.2f + d[17], d[18] - 0.5f, -0.6f * d[19]});
    out.v4(fixture_intensity(row % 8u, aim, h ^ 0x1234567u, row >> 3, row));
    SVec3 into = normalize(SVec3{d[17] - 0.5f, d[18] - 0.5f, 0.3f + d[19]});
    out.v4(window_interior({d[20] * 40.0f, d[21] * 12.0f}, into, {3.5f, 3.0f}, 5.0f, 0.7f, 9u));

    LeafSite site;
    site.instance_id = row;
    site.branch_id = h & 255u;
    site.leaf_pos = {d[3] * 6.0f, d[4] * 6.0f, d[5] * 14.0f};
    site.crown_up = d[6];
    site.south = ranged(d[7], 2.0f, -1.0f);
    site.edge = d[8];
    LeafOptics leaf = leaf_optics(site, {d[9], d[10], d[11]});
    out.v4(leaf.reflectance);
    out.v4(leaf.transmittance);
    out.f(leaf.roughness);
    out.f(leaf.chlorophyll);
    out.v4(canopy_sunfleck({d[12] * 8.0f, d[13] * 8.0f}, {d[14] * 0.2f, 0.0f}, ranged(d[15], 14.0f, 6.0f),
                           ranged(d[16], 4.0f, 0.5f), ranged(d[17], 0.7f, 0.3f), leaf.transmittance, h));
}

HD SVec2 world_flow(uint32_t row) { return {ranged(draw(row, 3u), 1.6f, -0.4f), draw(row, 4u) - 0.5f}; }

HD void world_row(uint32_t row, const CausticWaves& waves, float* dst) {
    RowWriter out{dst};
    uint32_t h = mix_u32(row);
    SVec2 p{ranged(draw(row, 0u), 12.0f, -6.0f), ranged(draw(row, 1u), 12.0f, -6.0f)};
    float depth = ranged(draw(row, 2u), 2.0f, 0.03f);
    float slope = 0.9f * draw(row, 5u);
    SVec3 d{slope, 0.0f, -sqrtf(add_rn(1.0f, -mul_rn(slope, slope)))};
    const SVec3 up{0.0f, 0.0f, 1.0f};

    WaterOptics optics = water_optics(draw(row, 6u), draw(row, 7u));
    StreambedSample bed = streambed_sample(p, draw(row, 8u), h);
    out.v4(water_column(optics, bed.albedo, depth));
    out.f(bed.height_m);
    out.f(bed.normal.x);
    out.f(bed.normal.y);
    StreambedHit hit = streambed_refracted_hit(p, d, up, depth, 0.2f, h);
    out.f(hit.xy.x);
    out.f(hit.path_m);
    out.f(hit.fresnel);
    out.f(shoreline_wetness(0.3f * draw(row, 9u), p));

    WaveSurface surface = wave_surface(waves, p, h);
    out.f(surface.height_m);
    out.f(surface.slope.x);
    out.f(surface.slope.y);
    SVec2 sun = sun_water_slope(unit(draw(row, 11u) - 0.5f, 0.3f, 0.9f));
    out.f(sun_caustic(waves, p, depth, sun, 0.1f, 1.0f, h));

    FoamInput f{world_flow(row), ranged(draw(row, 12u), 0.4f, 0.05f), draw(row, 13u), draw(row, 14u)};
    out.f(foam_energy(f, p, h));
    out.f(riffle_foam(f, p, h, 5u));

    SVec3 view = normalize(SVec3{0.7f, 0.1f, 0.1f + draw(row, 15u)});
    PuddleSample q = road_puddle(waves, p, up, view, draw(row, 16u), 8.0f * draw(row, 17u), 0.85f, h);
    out.f(q.film_m);
    out.f(q.pool);
    out.f(q.damp);
    out.f(q.roughness);
    out.f(q.reflectance);
    out.f(q.normal.x);
}

HD SVec3 crowd_pos(uint32_t row) {
    return {ranged(draw(row, 2u), 400.0f, -200.0f), ranged(draw(row, 3u), 400.0f, -200.0f), draw(row, 4u) * 10.0f};
}

HD SwayInstance crowd_plant(uint32_t row) {
    SVec3 pos = crowd_pos(row);
    float size = draw(row, 5u);
    if (row % 3u == 0u) return sway_tree(pos, 4.0f + 28.0f * size, 1.0f + 4.0f * draw(row, 6u), row);
    if (row % 3u == 1u) return sway_shrub(pos, 0.5f + 2.0f * size, row);
    return sway_grass(pos, 0.1f + size, row);
}

HD MQuat crowd_rotation(uint32_t row, uint32_t k) {
    return quat_from_rotation({ranged(draw(row, k), 3.0f, -1.5f), ranged(draw(row, k + 1u), 3.0f, -1.5f), ranged(draw(row, k + 2u), 3.0f, -1.5f)});
}

HD MotionInstance crowd_mover(uint32_t row, uint32_t tick) {
    SVec3 pos = crowd_pos(row);
    SVec3 turn{0.0f, 0.0f, ranged(draw(row, 17u), 2.0f, -1.0f)};
    float vx = draw(row, 15u) - 0.5f, vy = draw(row, 16u) - 0.5f;
    if (row % 2u == 0u)
        return motion_vehicle(pos, crowd_rotation(row, 12u), {vx * 60.0f, vy * 60.0f, 0.0f}, turn, 0.33f, kFrameS, tick, row);
    return motion_pedestrian(pos, crowd_rotation(row, 12u), {vx * 3.0f, vy * 3.0f, 0.0f}, turn, 0.88f, kFrameS, tick, row);
}

HD void physics_row(uint32_t row, const GustField& g, const SwayInstance& s, float* dst) {
    RowWriter out{dst};
    uint32_t h = mix_u32(row);
    uint32_t tick = h >> 4;
    SVec2 wind{ranged(draw(row, 0u), 24.0f, -12.0f), ranged(draw(row, 1u), 24.0f, -12.0f)};
    SVec2 gust = gust_at(g, s.pos.x, s.pos.y, tick);
    out.f(gust.x);
    out.f(gust.y);
    SVec2 tip = sway_tip(s, g, wind, tick);
    out.f(tip.x);
    out.f(tip.y);
    SwayVertex v;
    v.rel = {(draw(row, 7u) - 0.5f) * 4.0f, (draw(row, 8u) - 0.5f) * 4.0f, draw(row, 9u) * s.height_m};
    v.branch_id = h & 63u;
    v.branch = draw(row, 10u);
    v.leaf = draw(row, 11u);
    out.v3(sway_displacement(s, g, wind, v, tick));

    float t = rolling_shutter_time((float)(h % 1080u), 1080.0f, 0.7f, 0.3f, draw(row, 18u));
    out.f(t);
    out.f(global_shutter_time(row, 16u, draw(row, 19u), 0.5f));
    MotionInstance m = crowd_mover(row, tick);
    motion_step(m);
    MotionPose pose = motion_pose(m, t);
    out.v3(pose.pos);
    out.q(pose.rot);
    out.f(sin_turns(pose.cycle_phase));
    out.v3(pose_point(pose, {2.0f, 0.9f, 0.5f}));
    out.v3(pose_inverse_dir(pose, {0.6f, 0.0f, -0.8f}));

    MotionInstance plant = motion_sway(s, g, wind, kFrameS, tick, row);
    out.q(motion_pose(plant, t).rot);
    out.q(quat_slerp(crowd_rotation(row, 12u), crowd_rotation(row, 20u), t));
    GaitPose gait = gait_pose(h, 0.9f);
    out.f(gait.hip_left);
    out.f(gait.knee_left);
    out.f(gait.bob_m);
    out.f(gait.lateral_m);
}

__global__ void core_rows_kernel(float* out) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < kRows) core_row(row, out + row * kCoreCols);
}
__global__ void world_rows_kernel(const CausticWaves* waves, float* out) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < kRows) world_row(row, waves[row], out + row * kWorldCols);
}
__global__ void physics_rows_kernel(GustField g, const SwayInstance* plants, float* out) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < kRows) physics_row(row, g, plants[row], out + row * kPhysicsCols);
}

/* Largest |a - b| / max(1, |a|), with its column; the plain absolute delta alongside. */
static void compare(const char* label, const std::vector<float>& a, const std::vector<float>& b,
                    const char* const* names, int cols) {
    double worst = 0.0, worst_abs = 0.0;
    size_t at = 0, at_abs = 0, exact = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double delta = fabs((double)a[i] - (double)b[i]);
        if (!(delta <= 1e30)) delta = 1e30; /* NaN or infinity on one side */
        double scaled = delta / fmax(1.0, fabs((double)a[i]));
        if (scaled > worst) { worst = scaled; at = i; }
        if (delta > worst_abs) { worst_abs = delta; at_abs = i; }
        exact += delta == 0.0;
    }
    printf("  %-24s max %.2e (%s, row %zu)  abs %.2e (%s = %.4g)  bit-equal %.1f%%\n", label, worst,
           names[at % cols], at / cols, worst_abs, names[at_abs % cols], a[at_abs],
           100.0 * (double)exact / (double)a.size());
    check(worst < 1e-5, label);
}

static std::vector<float> read_rows(const std::string& path, size_t count) {
    std::vector<float> v(count);
    FILE* f = fopen(path.c_str(), "rb");
    size_t got = f ? fread(v.data(), sizeof(float), count, f) : 0;
    bool whole = f && got == count && fgetc(f) == EOF;
    if (f) fclose(f);
    if (!whole) {
        fprintf(stderr, "cannot read %zu floats from %s\n", count, path.c_str());
        exit(2);
    }
    return v;
}

static GustField crowd_gust() { return gust_field({8.0f, 3.0f, 0.0f}, 0.6f, 11u); }

static void test_parity(const char* dir) {
    printf("Parity over %u rows, |a-b| / max(1, |a|) < 1e-5\n", kRows);
    std::vector<CausticWaves> waves(kRows);
    std::vector<SwayInstance> plants(kRows);
    for (uint32_t r = 0; r < kRows; ++r) {
        waves[r] = caustic_waves(world_flow(r), 0.4f + draw(r, 10u), mix_u32(r));
        plants[r] = crowd_plant(r);
    }
    GustField gust = crowd_gust();
    std::vector<float> host[3] = {std::vector<float>(kRows * kCoreCols), std::vector<float>(kRows * kWorldCols),
                                  std::vector<float>(kRows * kPhysicsCols)};
    for (uint32_t r = 0; r < kRows; ++r) {
        core_row(r, &host[0][r * kCoreCols]);
        world_row(r, waves[r], &host[1][r * kWorldCols]);
        physics_row(r, gust, plants[r], &host[2][r * kPhysicsCols]);
    }
    DeviceArray<CausticWaves> d_waves(waves);
    DeviceArray<SwayInstance> d_plants(plants);
    DeviceArray<float> d_core(host[0].size()), d_world(host[1].size()), d_physics(host[2].size());
    core_rows_kernel<<<kRows / 64, 64>>>(d_core.ptr);
    world_rows_kernel<<<kRows / 64, 64>>>(d_waves.ptr, d_world.ptr);
    physics_rows_kernel<<<kRows / 64, 64>>>(gust, d_plants.ptr, d_physics.ptr);
    cuda_check(cudaDeviceSynchronize(), "parity kernels");
    std::vector<float> device[3] = {d_core.download(), d_world.download(), d_physics.download()};

    const char* const* names[3] = {kCoreNames, kWorldNames, kPhysicsNames};
    const int cols[3] = {kCoreCols, kWorldCols, kPhysicsCols};
    const char* files[3] = {"core", "world", "physics"};
    for (int i = 0; i < 3; ++i) {
        std::string f = files[i];
        compare((f + " C++ vs CUDA").c_str(), host[i], device[i], names[i], cols[i]);
        if (dir) {
            std::vector<float> blood = read_rows(std::string(dir) + "/" + f + ".f32", host[i].size());
            compare((f + " Blood vs C++").c_str(), blood, host[i], names[i], cols[i]);
            compare((f + " Blood vs CUDA").c_str(), blood, device[i], names[i], cols[i]);
        }
    }
    if (!dir) printf("  NOT RUN: Blood parity needs the export directory as the first argument\n");
}

/* ============================================================================
 * Monte Carlo reductions
 * ============================================================================ */

struct Tally {
    double sum[4];
    double sum_sq;
    float lo;
    float hi;
};

static constexpr uint32_t kThreads = 65536u;

/* Averages `f(sample_index) -> SVec4` over kThreads * per_thread samples. */
template <class F>
__global__ void tally_kernel(F f, uint32_t per_thread, Tally* out) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    Tally t{{0.0, 0.0, 0.0, 0.0}, 0.0, 1e30f, -1e30f};
    for (uint32_t i = 0; i < per_thread; ++i) {
        SVec4 v = f(id * per_thread + i);
        t.sum[0] += v.x;
        t.sum[1] += v.y;
        t.sum[2] += v.z;
        t.sum[3] += v.w;
        t.sum_sq += (double)v.x * v.x;
        t.lo = fminf(t.lo, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        t.hi = fmaxf(t.hi, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    out[id] = t;
}

template <class F>
static Tally tally(F f, uint32_t per_thread) {
    DeviceArray<Tally> d(kThreads);
    tally_kernel<<<kThreads / 256, 256>>>(f, per_thread, d.ptr);
    cuda_check(cudaDeviceSynchronize(), "tally");
    Tally all{{0.0, 0.0, 0.0, 0.0}, 0.0, 1e30f, -1e30f};
    double n = (double)kThreads * per_thread;
    for (const Tally& t : d.download()) {
        for (int k = 0; k < 4; ++k) all.sum[k] += t.sum[k] / n;
        all.sum_sq += t.sum_sq / n;
        all.lo = fminf(all.lo, t.lo);
        all.hi = fmaxf(all.hi, t.hi);
    }
    return all;
}

struct FurnaceSample {
    PaintPoint pt;
    SVec3 v;
    __device__ SVec4 operator()(uint32_t i) const {
        return paint_sample(pt, v, {draw(i, 0u), draw(i, 1u), draw(i, 2u)}).weight;
    }
};

static void test_furnace() {
    printf("White furnace, albedo of a white clearcoat (4.2M samples each)\n");
    double peak = 0.0, floor = 2.0;
    for (int kind = 0; kind < 4; ++kind) {
        SVec4 white{1.0f, 1.0f, 1.0f, 1.0f};
        ClearcoatPaint paint = kind == 3 ? paint_pearlescent(white, white, 7u) : paint_metallic(white, 7u);
        paint.flop_color = white;
        if (kind == 1) { paint.metallic = 1.0f; paint.coat_roughness = 0.03f; }
        if (kind == 2) { paint.metallic = 0.0f; paint.coat_roughness = 0.08f; }
        for (int dirt = 0; dirt < 2; ++dirt)
            for (int a = 0; a < 8; ++a) {
                float mu = 0.02f + 0.139f * (float)a;
                SVec3 p{0.4f + 0.0031f * (float)a, 0.9f, 0.30f};
                PaintPoint pt = paint_point(paint, grime_road_car(0.8f * (float)dirt, 0.3f, 5u), p, {0.0f, 0.0f, 1.0f}, 1e-4f);
                Tally t = tally(FurnaceSample{pt, dir_from((mu - 0.0f) / 0.999f, 0.13f, 0.0f)}, 64u);
                for (int k = 0; k < 4; ++k) peak = fmax(peak, t.sum[k]);
                floor = fmin(floor, t.sum[1]);
            }
    }
    printf("  albedo between %.4f and %.4f over 64 paint, dust and angle cases\n", floor, peak);
    check(peak <= 1.0, "clearcoat energy conservation");
    check(peak > 0.85, "clearcoat returns most of the light");
}

struct CausticArea {
    CausticWaves w;
    float depth, scatter;
    __device__ SVec4 operator()(uint32_t i) const {
        float e = sun_caustic(w, {draw(i, 0u) * 24.0f, draw(i, 1u) * 24.0f}, depth, {0.3f, -0.1f}, scatter, 1.0f, mix_u32(i));
        return {e, e, e, e};
    }
};

/* One bed point watched for 256 s. */
struct CausticTime {
    CausticWaves w;
    SVec2 at;
    __device__ SVec4 operator()(uint32_t i) const {
        float e = sun_caustic(w, at, 0.6f, {0.3f, -0.1f}, 0.0f, 1.0f, i << 4);
        return {e, e, e, e};
    }
};

struct FoamSample {
    float speed, depth;
    __device__ SVec4 operator()(uint32_t i) const {
        FoamInput in{{speed, 0.2f * speed}, depth, 0.4f * draw(i, 3u), 3.0f * draw(i, 4u)};
        float f = riffle_foam(in, {draw(i, 0u) * 40.0f - 20.0f, draw(i, 1u) * 40.0f - 20.0f}, mix_u32(i), 3u);
        return {f, f, f, f};
    }
};

struct FleckSample {
    float lai;
    __device__ SVec4 operator()(uint32_t i) const {
        return canopy_sunfleck({draw(i, 0u) * 60.0f, draw(i, 1u) * 60.0f}, {0.0f, 0.0f}, 12.0f, lai, 0.85f,
                               {0.0f, 0.0f, 0.0f, 0.0f}, 77u);
    }
};

static void test_water() {
    CausticWaves w = caustic_waves({0.5f, 0.2f}, 1.0f, 17u);
    printf("Caustics over 24 x 24 m, 16.8M samples each\n");
    const float depths[8] = {0.05f, 0.15f, 0.30f, 0.60f, 1.00f, 1.20f, 2.00f, 4.50f};
    double contrast[8];
    for (int i = 0; i < 8; ++i) {
        Tally t = tally(CausticArea{w, depths[i], 0.0f}, 256u);
        contrast[i] = sqrt(fmax(0.0, t.sum_sq - t.sum[0] * t.sum[0]));
        printf("  depth %.2f m  mean %.5f  contrast %.3f  range %.2f to %.1f\n", depths[i], t.sum[0], contrast[i], t.lo, t.hi);
        check(fabs(t.sum[0] - 1.0) < 0.005, "caustic mean irradiance");
        check(t.lo > 0.0f, "caustic irradiance is positive");
    }
    check(contrast[3] > 0.35 && contrast[5] > contrast[0] * 4.0 && contrast[7] < 0.15 * contrast[5], "caustics peak in wading depth");
    Tally muddy = tally(CausticArea{w, 0.6f, 4.0f}, 64u);
    check(sqrt(fmax(0.0, muddy.sum_sq - muddy.sum[0] * muddy.sum[0])) < 0.2 * contrast[3], "turbid water blurs caustics");
    double lo = 2.0, hi = 0.0;
    for (int i = 0; i < 8; ++i) {
        double m = tally(CausticTime{w, {1.7f * (float)i, 0.9f * (float)i}}, 16u).sum[0];
        lo = fmin(lo, m);
        hi = fmax(hi, m);
    }
    printf("  fixed bed points over 256 s at 0.6 m: mean %.5f to %.5f\n", lo, hi);
    check(lo > 0.98 && hi < 1.02, "caustic time mean");

    WaterOptics clear = water_optics(0.0f, 0.0f);
    const double sigma[4] = {0.42 + 0.0035, 0.068 + 0.0055, 0.038 + 0.0072, 4.5 + 0.0012};
    double err = 0.0;
    bool falling = true;
    SVec4 last{2.0f, 2.0f, 2.0f, 2.0f};
    for (int i = 0; i <= 400; ++i) {
        float z = 0.02f * (float)i;
        SVec4 t = water_transmittance(clear, z);
        const float got[4] = {t.x, t.y, t.z, t.w};
        for (int k = 0; k < 4; ++k) err = fmax(err, fabs(got[k] - exp(-sigma[k] * (double)z)));
        falling = falling && t.x < last.x && t.y < last.y && t.z < last.z && t.w <= last.w;
        if (i > 0) falling = falling && t.w < t.x && t.x < t.y && t.y < t.z;
        last = t;
    }
    printf("Beer-Lambert: max error %.2e against exp(-sigma z) over 0 to 8 m\n", err);
    check(err < 5e-6, "Beer-Lambert falloff");
    check(falling, "NIR, red, green, blue vanish in that order");

    Tally calm = tally(FoamSample{0.05f, 0.8f}, 64u), riffle = tally(FoamSample{1.6f, 0.14f}, 64u);
    printf("Foam cover: pool %.4f, riffle %.3f, range %.2f to %.2f\n", calm.sum[0], riffle.sum[0], riffle.lo, riffle.hi);
    check(riffle.lo >= 0.0f && riffle.hi <= 1.0f && calm.lo >= 0.0f && calm.hi <= 1.0f, "foam bounds");
    check(calm.sum[0] < 1e-3 && riffle.sum[0] > 0.4, "foam needs fast shallow water");

    const float lais[3] = {0.6f, 2.0f, 4.0f};
    for (float lai : lais) {
        double want = exp(-0.5 * (double)lai / 0.85), got = tally(FleckSample{lai}, 64u).sum[0];
        printf("Sunflecks at LAI %.1f: mean %.4f, gap fraction %.4f\n", lai, got, want);
        check(fabs(got - want) < 0.03 * want + 0.003, "sunfleck mean");
    }
}

/* ============================================================================
 * Ray time
 * ============================================================================ */

/* Reference slerp in double precision, chord form. */
HD double slerp_error(MQuat a, MQuat b, float t, MQuat got) {
    double p[4] = {a.w, a.x, a.y, a.z}, q[4] = {b.w, b.x, b.y, b.z}, g[4] = {got.w, got.x, got.y, got.z};
    double np = 0.0, nq = 0.0, dot = 0.0;
    for (int i = 0; i < 4; ++i) { np += p[i] * p[i]; nq += q[i] * q[i]; }
    np = sqrt(np);
    nq = sqrt(nq);
    for (int i = 0; i < 4; ++i) { p[i] /= np; q[i] /= nq; dot += p[i] * q[i]; }
    if (dot < 0.0) for (int i = 0; i < 4; ++i) q[i] = -q[i];
    double chord = 0.0;
    for (int i = 0; i < 4; ++i) chord += (q[i] - p[i]) * (q[i] - p[i]);
    double omega = 2.0 * asin(fmin(1.0, 0.5 * sqrt(chord)));
    double wa = omega > 1e-9 ? sin((1.0 - t) * omega) / sin(omega) : 1.0 - t;
    double wb = omega > 1e-9 ? sin(t * omega) / sin(omega) : t;
    double worst = 0.0;
    for (int i = 0; i < 4; ++i) worst = fmax(worst, fabs(wa * p[i] + wb * q[i] - g[i]));
    return worst;
}

/* x: slerp component error, y: rolling-shutter time error, z: car position error (m). */
struct RayTimeError {
    HD SVec4 operator()(uint32_t i) const {
        MQuat a = crowd_rotation(i, 20u);
        MQuat step = quat_from_rotation({0.0f, 0.03f * draw(i, 23u), 0.03f * draw(i, 24u)});
        MQuat b = (i & 1u) ? crowd_rotation(i, 25u) : quat_mul(step, a);
        float u = draw(i, 28u), row = (float)(i % 1080u);
        float t = rolling_shutter_time(row, 1080.0f, 0.7f, 0.3f, u);
        double want_t = (double)row / 1080.0 * (double)0.7f + (double)0.3f * u;
        MotionInstance car = motion_vehicle({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, {20.0f, 0.0f, 0.0f},
                                            {0.0f, 0.0f, 0.0f}, 0.33f, kFrameS, 0u, 1u);
        double want_x = 20.0 * (double)kFrameS * want_t;
        return {(float)slerp_error(a, b, t, quat_slerp(a, b, t)), (float)fabs(t - want_t),
                (float)fabs(motion_pose(car, t).pos.x - want_x), 0.0f};
    }
};

struct RayTimeColumn {
    int k;
    __device__ SVec4 operator()(uint32_t i) const {
        SVec4 e = RayTimeError{}(i);
        float v = k == 0 ? e.x : (k == 1 ? e.y : e.z);
        return {v, v, v, v};
    }
};

static void test_ray_time() {
    float device[3], host[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 3; ++k) device[k] = tally(RayTimeColumn{k}, 16u).hi;
    for (uint32_t i = 0; i < 262144u; ++i) {
        SVec4 e = RayTimeError{}(i);
        host[0] = fmaxf(host[0], e.x);
        host[1] = fmaxf(host[1], e.y);
        host[2] = fmaxf(host[2], e.z);
    }
    printf("Ray time against double precision, max error (CUDA 1M, C++ 262k)\n");
    printf("  slerp component     %.2e  %.2e\n", device[0], host[0]);
    printf("  rolling shutter t   %.2e  %.2e\n", device[1], host[1]);
    printf("  20 m/s car, metres  %.2e  %.2e\n", device[2], host[2]);
    for (int k = 0; k < 3; ++k) check(device[k] < 1e-6f && host[k] < 1e-6f, "ray-time accuracy");
}

/* ============================================================================
 * Crowd throughput
 * ============================================================================ */

__global__ void sway_kernel(const SwayInstance* s, GustField g, SVec2 wind, uint32_t tick, uint32_t n, SVec2* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sway_tip(s[i], g, wind, tick);
}
__global__ void motion_kernel(MotionInstance* m, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) motion_step(m[i]);
}
__global__ void pose_kernel(const MotionInstance* m, uint32_t n, float u, MotionPose* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = motion_pose(m[i], rolling_shutter_time((float)(i % 1080u), 1080.0f, 0.7f, 0.3f, u));
}

static double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* Best of five batches, in milliseconds per step. */
template <class F>
static double best_ms(int steps, F batch) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        double t0 = seconds_now();
        batch(steps);
        best = fmin(best, (seconds_now() - t0) * 1e3 / steps);
    }
    return best;
}

static void report(const char* what, uint32_t n, double ms) {
    printf("  %-34s %8u  %9.4f ms  %8.1f M entities/s\n", what, n, ms, n / ms * 1e-3);
}

/* Each thread steps its own share, so the pool starts once per batch. */
template <class F>
static void on_threads(unsigned threads, uint32_t n, F body) {
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back(body, (uint32_t)((uint64_t)n * t / threads), (uint32_t)((uint64_t)n * (t + 1) / threads));
    for (std::thread& t : pool) t.join();
}

static void bench_crowd() {
    printf("Crowd throughput\n");
    GustField g = crowd_gust();
    const SVec2 wind{8.0f, 3.0f};
    double frame_ms = 0.0;
    for (uint32_t n : {131072u, 1048576u}) {
        std::vector<SwayInstance> plants(n);
        std::vector<MotionInstance> movers(n);
        on_threads(16u, n, [&](uint32_t a, uint32_t b) {
            for (uint32_t i = a; i < b; ++i) {
                plants[i] = crowd_plant(i);
                movers[i] = crowd_mover(i, 0u);
            }
        });
        DeviceArray<SwayInstance> d_plants(plants);
        DeviceArray<MotionInstance> d_movers(movers);
        DeviceArray<SVec2> d_tips(n);
        DeviceArray<MotionPose> d_poses(n);
        uint32_t tick = 0u, groups = (n + 255u) / 256u;
        auto gpu = [&](const char* what, auto launch) {
            double ms = best_ms(200, [&](int steps) {
                for (int s = 0; s < steps; ++s) launch(s);
                cuda_check(cudaDeviceSynchronize(), what);
            });
            report(what, n, ms);
            return ms;
        };
        double total = gpu("CUDA wind sway", [&](int) {
            tick += 2185u;
            sway_kernel<<<groups, 256>>>(d_plants.ptr, g, wind, tick, n, d_tips.ptr);
        });
        std::vector<SVec2> tips = d_tips.download();
        total += gpu("CUDA motion step", [&](int) { motion_kernel<<<groups, 256>>>(d_movers.ptr, n); });
        total += gpu("CUDA ray-time pose", [&](int s) {
            pose_kernel<<<groups, 256>>>(d_movers.ptr, n, 0.005f * (float)s, d_poses.ptr);
        });
        if (n == 131072u) frame_ms = total;

        double off = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            SVec2 want = sway_tip(plants[i], g, wind, tick);
            off = fmax(off, fmax(fabs(want.x - tips[i].x), fabs(want.y - tips[i].y)));
        }
        check(off < 1e-5, "crowd sway matches the CPU");

        if (n != 131072u) continue;
        unsigned hw = std::thread::hardware_concurrency();
        for (unsigned threads : {1u, hw}) {
            std::string tag = "C++ " + std::to_string(threads) + (threads == 1u ? " thread " : " threads ");
            double ms = best_ms(threads == 1u ? 10 : 400, [&](int steps) {
                on_threads(threads, n, [&](uint32_t a, uint32_t b) {
                    for (int s = 0; s < steps; ++s)
                        for (uint32_t i = a; i < b; ++i) tips[i] = sway_tip(plants[i], g, wind, (uint32_t)s * 2185u);
                });
            });
            report((tag + "wind sway").c_str(), n, ms);
            ms = best_ms(threads == 1u ? 10 : 400, [&](int steps) {
                on_threads(threads, n, [&](uint32_t a, uint32_t b) {
                    for (int s = 0; s < steps; ++s)
                        for (uint32_t i = a; i < b; ++i) motion_step(movers[i]);
                });
            });
            report((tag + "motion step").c_str(), n, ms);
        }
    }
    check(frame_ms < 1.0, "131,072 entities sway, move and pose within 1 ms on the GPU");
}

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    cuda_check(cudaGetDeviceProperties(&prop, 0), "device query");
    printf("%s\n", prop.name);
    test_parity(argc > 1 ? argv[1] : nullptr);
    test_furnace();
    test_water();
    test_ray_time();
    bench_crowd();
    printf("%s: %d of %d checks passed\n", g_failures ? "FAILED" : "PASSED", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}
