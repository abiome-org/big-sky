/* ============================================================================
 * Volumetric Weather & Orbital Horizon — CUDA unit test and benchmark
 *
 * Rebuilds the scenes of pkg/atmo/volumetric_weather_tests.blood on the GPU and checks
 * them against the same golden values, then measures bake, lookup, and frame cost.
 *
 *   nvcc -O3 -arch=sm_86 -use_fast_math -Icuda cuda/test_volumetrics.cu -o build/test_volumetrics
 * ============================================================================ */

#include "sierra_volumetrics.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>

using namespace sierra_cuda;

#define GPU(call)                                                                              \
    do {                                                                                       \
        cudaError_t e_ = (call);                                                               \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d: CUDA: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));  \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static int g_checks = 0;
static int g_failed = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    printf("  FAIL %s\n", what);
}

static void check_near(double got, double want, double tol, const char* what) {
    ++g_checks;
    if (fabs(got - want) <= tol) return;
    ++g_failed;
    printf("  FAIL %s: got %.9g, want %.9g +- %.3g\n", what, got, want, tol);
}

static void check_rgb(SVec3 got, SVec3 want, float rel, const char* what) {
    check_near(got.x, want.x, rel * fabsf(want.x) + 1e-6, what);
    check_near(got.y, want.y, rel * fabsf(want.y) + 1e-6, what);
    check_near(got.z, want.z, rel * fabsf(want.z) + 1e-6, what);
}

/* Median wall time in ms of `n` synchronized runs, after one to warm up. */
static double median_ms(int n, const std::function<void()>& run) {
    std::vector<double> t;
    for (int i = 0; i <= n; ++i) {
        GPU(cudaDeviceSynchronize());
        auto a = std::chrono::steady_clock::now();
        run();
        GPU(cudaDeviceSynchronize());
        auto b = std::chrono::steady_clock::now();
        if (i) t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <class T>
struct DeviceBuffer {
    T*     ptr = nullptr;
    size_t n   = 0;

    explicit DeviceBuffer(size_t count) : n(count) { GPU(cudaMalloc(&ptr, n * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& v) : DeviceBuffer(v.size()) {
        GPU(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(ptr); }

    std::vector<T> host() const {
        std::vector<T> v(n);
        GPU(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

/* ============================================================================
 * Fixtures shared with pkg/atmo/volumetric_weather_tests.blood
 * ============================================================================ */

static SVec3 fixture_sun(float elevation_deg, float azimuth_deg) {
    float el = elevation_deg * 0.01745329252f, az = azimuth_deg * 0.01745329252f;
    return {cosf(el) * cosf(az), cosf(el) * sinf(az), sinf(el)};
}

static BigskySierraRenderParams fixture_params() {
    BigskySierraRenderParams p;
    memset(&p, 0, sizeof(p));
    init_sierra_atmo_spec_default(p.atmo);
    p.atmo.cumulus_coverage = 0.45f;
    p.atmo.cumulus_altitude_m = 1500.0f;
    p.atmo.cumulus_thickness_m = 1100.0f;
    p.atmo.cumulus_scale_m = 900.0f;
    p.atmo.cirrus_od = 0.2f;
    p.turbidity = 2.4f;
    p.sun_intensity = 1.0f;
    p.sky_intensity = 1.0f;
    p.sun_angular_radius_deg = 0.35f;
    p.sun_elevation_deg = 38.0f;
    p.sun_azimuth_deg = 135.0f;
    return p;
}

static VolumetricLight fixture_light(SVec3 sun) {
    return {sun, {5.8f, 5.3f, 4.5f}, {0.22f, 0.36f, 0.62f}};
}

static WeatherGrid2 fixture_valley() { return WeatherGrid2::make({-2560.0f, -2560.0f}, 40.0f, 128u, 128u); }

static std::vector<float> fixture_ground(const WeatherGrid2& g) {
    std::vector<float> out;
    for (uint32_t i = 0; i < g.cols * g.rows; ++i) {
        float x = g.min_xy.x + ((float)(i % g.cols) + 0.5f) * g.cell_m;
        float y = g.min_xy.y + ((float)(i / g.cols) + 0.5f) * g.cell_m;
        float a = fminf(1.0f, fabsf(x) / 2000.0f);
        out.push_back(380.0f * a * a * (3.0f - 2.0f * a) + y * y * 1e-5f);
    }
    return out;
}

static std::vector<PlumeVoxel> fixture_plume(WeatherGrid3& g) {
    g.origin = {-160.0f, -160.0f, 0.0f};
    g.cell = SVec3(10.0f);
    g.nx = g.ny = 32u;
    g.nz = 40u;
    std::vector<PlumeVoxel> out;
    for (uint32_t i = 0; i < g.nx * g.ny * g.nz; ++i) {
        float x = g.origin.x + ((float)(i % g.nx) + 0.5f) * g.cell.x;
        float y = g.origin.y + ((float)(i / g.nx % g.ny) + 0.5f) * g.cell.y;
        float z = g.origin.z + ((float)(i / (g.nx * g.ny)) + 0.5f) * g.cell.z;
        float dx = x - 0.2f * z;
        float r2 = dx * dx + y * y;
        float s = 22.0f + 0.1f * z;
        PlumeVoxel v;
        v.smoke_density = 0.012f * expf(-r2 / (2.0f * s * s));
        v.soot_albedo = 0.9f - 0.4f * expf(-z / 60.0f);
        v.dust_density = 0.05f * expf(-z / 15.0f) * expf(-r2 / 5000.0f);
        v.velocity = {2.5f, 0.4f, 7.0f * expf(-r2 / 3000.0f)};
        v.temperature_k = 293.0f + 1700.0f * expf(-r2 / 450.0f) * expf(-z / 35.0f);
        out.push_back(v);
    }
    return out;
}

/* Every resident field one weather ray needs. */
struct WeatherScene {
    MistView        mist;
    PlumeView       plume;
    PlumeOptics     optics;
    AerialMedium    air;
    VolumetricLight light;
    SunShadowView   mask;
    CloudShadowView clouds;
};

struct Ray {
    SVec3 o, d;
    float t0, t1;
};

/* ============================================================================
 * Kernels
 * ============================================================================ */

static __global__ void shadow_probe_kernel(CloudShadowView m, SCloudGpuView c, const SVec3* p, int n, float time_s,
                                           CloudShadowSample* map, float* exact)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    map[i] = m.sample(p[i], time_s);
    exact[i] = cloud_sun_transmittance_soft(c, p[i], m.hdr.sun, m.hdr.wind_mps, time_s, 16u);
}

static __global__ void shadow_visibility_kernel(CloudShadowView m, SCloudGpuView c, const SVec3* p, int n, CloudShadowSample* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = m.visibility(c, p[i], m.hdr.time_s);
}

static __global__ void shadow_lookup_bench_kernel(CloudShadowView m, uint32_t per_thread, float* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t s = vol_mix32(i + 1u);
    float sum = 0.0f;
    for (uint32_t k = 0; k < per_thread; ++k) {
        s = s * 1664525u + 1013904223u;
        float x = (float)(s >> 20) * 3.4f - 7000.0f;
        float y = (float)((s >> 8) & 4095u) * 3.4f - 7000.0f;
        CloudShadowSample v = m.sample({x, y, 100.0f}, m.hdr.time_s);
        sum += v.sun_tr + v.ambient;
    }
    out[i & 1023u] = sum;
}

static __global__ void plume_march_kernel(WeatherScene s, const Ray* r, int n, float time_s, uint32_t steps, VolumetricSegment* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s.plume.march(s.optics, s.light, r[i].o, r[i].d, r[i].t0, r[i].t1, 1.0f, 1.0f, time_s, 0.5f, steps);
}

static __global__ void mist_march_kernel(WeatherScene s, const Ray* r, int n, float time_s, uint32_t steps, VolumetricSegment* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s.mist.march(s.air, s.light, s.mask, s.clouds, r[i].o, r[i].d, r[i].t0, r[i].t1, time_s, 0.5f, steps);
}

static __global__ void weather_march_kernel(WeatherScene s, const Ray* r, int n, float time_s, VolumetricSegment* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = march_weather(s.mist, s.plume, s.optics, s.air, s.light, s.mask, s.clouds, r[i].o, r[i].d, r[i].t1,
                               time_s, 0.5f, 48u, 64u);
}

static __global__ void plume_sun_kernel(WeatherScene s, const SVec3* p, int n, SVec3* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s.plume.sun_transmittance(s.optics, p[i], s.light.sun);
}

/* One volumetric frame over the fixture valley, ground shading included. */
static __global__ void weather_frame_kernel(WeatherScene s, SVec3 eye, SVec3 look, int w, int h, float time_s,
                                            uint32_t frame, SVec3* out)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= w || py >= h) return;
    SVec3 f = normalize(look - eye);
    SVec3 r = normalize(cross(f, SVec3{0.0f, 0.0f, 1.0f}));
    SVec3 u = cross(r, f);
    float k = 1.1f / (float)w;
    SVec3 d = normalize(f + r * (((float)px + 0.5f - 0.5f * (float)w) * k) - u * (((float)py + 0.5f - 0.5f * (float)h) * k));

    /* The valley floor under a point, from the columns the mist already carries. */
    auto ground = [&](SVec3 p) {
        Grid2Tap t(s.mist.vol.grid, p.x, p.y);
        const MistColumn* c = s.mist.columns;
        return t.mix(c[t.i00].ground_z, c[t.i10].ground_z, c[t.i01].ground_z, c[t.i11].ground_z);
    };
    float t = 0.0f, dist = 20000.0f;
    bool hit = false;
    for (int i = 0; i < 200 && t < 8000.0f; ++i) {
        SVec3 p = eye + d * t;
        float gap = p.z - ground(p);
        if (gap < 0.05f + 1e-4f * t) {
            hit = true;
            dist = t;
            break;
        }
        t += fmaxf(0.4f, 0.55f * gap);
    }
    SVec3 back = s.light.sky_rgb;
    if (hit) {
        SVec3 p = eye + d * dist;
        SVec3 n = normalize(SVec3{ground(p - SVec3{20.0f, 0.0f, 0.0f}) - ground(p + SVec3{20.0f, 0.0f, 0.0f}),
                                  ground(p - SVec3{0.0f, 20.0f, 0.0f}) - ground(p + SVec3{0.0f, 20.0f, 0.0f}), 40.0f});
        CloudShadowSample c = s.clouds.sample(p, time_s);
        SVec3 beam = s.plume.sun_transmittance(s.optics, p, s.light.sun) *
                     (c.sun_tr * s.mask.visibility(p + SVec3{0.0f, 0.0f, 2.0f}) * fmaxf(0.0f, dot(n, s.light.sun)) * kInvPi);
        back = SVec3{0.09f, 0.11f, 0.05f} * (s.light.sun_rgb * beam + s.light.sky_rgb * c.ambient);
    }
    float jitter = march_jitter((uint32_t)px, (uint32_t)py, frame);
    out[(size_t)py * w + px] = march_weather(s.mist, s.plume, s.optics, s.air, s.light, s.mask, s.clouds, eye, d, dist,
                                             time_s, jitter, 48u, 64u).apply(back);
}

static __global__ void drop_kernel(HorizonSpec s, const SVec2* p, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s.drop(p[i].x, p[i].y);
}

static __global__ void curved_drop_f64_kernel(Wgs84Curvature w, const SVec2* p, int n, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = w.drop_m((double)p[i].x, (double)p[i].y);
}

static dim3 groups(int n) { return dim3((n + 255) / 256); }

/* ============================================================================
 * Tests
 * ============================================================================ */

static void test_clear_air_and_optics() {
    printf("[clear air, noise, optics]\n");
    check_near(vol_noise3({1.3f, -2.7f, 5.1f}, 7u), 0.42711532, 1e-6, "value noise");
    check_near(march_jitter(13u, 57u, 3u), 0.72380733, 2e-5, "jitter");
    AerialMedium air = AerialMedium::from_spec(fixture_params().atmo);
    check_rgb(air.rayleigh * 1e5f, {0.79574984f, 1.2133156f, 2.4144359f}, 1e-4f, "rayleigh");
    check_rgb(air.mie * 1e5f, {5.434685f, 6.2500005f, 7.8398576f}, 1e-4f, "mie");
    VolumetricLight light = fixture_light(fixture_sun(38.0f, 135.0f));
    VolumetricSegment s = air.segment(light, {10.0f, 20.0f, 300.0f}, normalize(SVec3{0.6f, 0.7f, 0.05f}), 20000.0f, 0.8f, 1.2f);
    check_rgb(s.radiance, {0.2063942f, 0.33021185f, 0.6173135f}, 1e-3f, "air radiance");
    check_rgb(s.transmittance, {0.45287764f, 0.3811392f, 0.2539929f}, 1e-3f, "air transmittance");

    PlumeOptics o = PlumeOptics::wildfire();
    check_rgb(o.flame_radiance(1200.0f), {0.50783765f, 0.03333079f, 0.0f}, 1e-3f, "flame 1200 K");
    SVec3 b15 = o.flame_radiance(1500.0f);
    check_rgb(b15, {22.332256f, 3.1472712f, 0.0f}, 1e-3f, "flame 1500 K");
    SVec3 exact = blackbody_radiance_12(1500.0f).to_linear_srgb();
    check_near(b15.x, exact.x, 0.01 * exact.x, "flame table against the engine blackbody");
    check(o.flame_radiance(899.0f).x == 0.0f, "no glow below 900 K");
    printf("  B(1200 K) = %.4f %.4f %.4f   B(1500 K) = %.3f %.3f %.3f\n",
           o.flame_radiance(1200.0f).x, o.flame_radiance(1200.0f).y, o.flame_radiance(1200.0f).z, b15.x, b15.y, b15.z);
}

static void test_cloud_shadows(const SCloudGpuView& c, CloudShadowMap& map) {
    printf("[cloud shadow map]\n");
    CloudShadowSpec spec = CloudShadowSpec::defaults();
    spec.wind_mps = {12.0f, -5.0f};
    spec.time_s = 30.0f;
    spec.resolution = 256u;
    check(map.bake(c, spec), "bake");

    /* Eight points of the Blood map. */
    const float golden[8][2] = {{0.9998401f, 1.2077472f}, {0.9894347f, 1.3124747f}, {0.9944024f, 1.596739f},
                                {0.995747f, 1.9865649f},  {0.0071142185f, 2.256484f}, {0.23330817f, 2.2677803f},
                                {2.2525903e-5f, 2.0689497f}, {0.03480922f, 2.2298498f}};
    std::vector<SVec3> pts;
    for (int i = 0; i < 8; ++i) pts.push_back({1500.0f * i - 5000.0f, 4000.0f - 1100.0f * i, 60.0f * i});
    for (int i = 0; i < 4096; ++i)
        pts.push_back({12000.0f * vol_hash3(i, 0, 0, 1u) - 6000.0f, 12000.0f * vol_hash3(i, 1, 0, 1u) - 6000.0f,
                       1200.0f * vol_hash3(i, 2, 0, 1u)});
    int n = (int)pts.size();
    DeviceBuffer<SVec3> d_pts(pts);
    DeviceBuffer<CloudShadowSample> d_map(n);
    DeviceBuffer<float> d_exact(n);
    float worst = 0.0f;
    for (float time_s : {30.0f, 90.0f}) {
        shadow_probe_kernel<<<groups(n), 256>>>(map.view, c, d_pts.ptr, n, time_s, d_map.ptr, d_exact.ptr);
        std::vector<CloudShadowSample> m = d_map.host();
        std::vector<float> x = d_exact.host();
        double err = 0.0;
        for (int i = 8; i < n; ++i) err += fabs(m[i].sun_tr - x[i]) / (n - 8);
        printf("  map vs exact soft-sun raymarch at t=%.0f s: mean |error| %.4f\n", time_s, err);
        check(err < 0.015, time_s == 30.0f ? "map against raymarch" : "map slid 60 s downwind against raymarch");
        if (time_s != 30.0f) continue;
        for (int i = 0; i < 8; ++i) {
            worst = fmaxf(worst, fabsf(m[i].sun_tr - golden[i][0]));
            check_near(m[i].sun_tr, golden[i][0], 0.02, "sun transmittance against Blood");
            check_near(m[i].ambient, golden[i][1], 0.02 * golden[i][1], "ambient factor against Blood");
        }
    }
    printf("  worst |CUDA - Blood| sun transmittance at 8 points: %.5f\n", worst);

    std::vector<SVec3> high = {{-1500.0f, 2300.0f, 2000.0f}, {0.0f, 0.0f, 12000.0f}, {90000.0f, 0.0f, 0.0f}};
    DeviceBuffer<SVec3> d_high(high);
    DeviceBuffer<CloudShadowSample> d_vis(high.size());
    shadow_visibility_kernel<<<1, 256>>>(map.view, c, d_high.ptr, (int)high.size(), d_vis.ptr);
    std::vector<CloudShadowSample> vis = d_vis.host();
    check_near(vis[0].sun_tr, 0.99486774, 0.01, "raymarch inside the deck against Blood");
    check(vis[1].sun_tr > 0.999f, "aircraft above the cirrus sees the bare sun");
    check(vis[2].valid, "raymarch past every cascade");

    /* 512 x 512 over 16 km. */
    CloudShadowSpec near = CloudShadowSpec::defaults();
    near.half_extent_m[1] = 0.0f;
    CloudShadowMap one;
    double ms = median_ms(9, [&] { check(one.bake(c, near), "bake 16 km"); });
    CloudShadowMap both;
    double ms2 = median_ms(9, [&] { check(both.bake(c, CloudShadowSpec::defaults()), "bake 16 + 80 km"); });
    printf("  bake 512x512 over 16 km: %.3f ms;  16 km + 80 km cascades: %.3f ms\n", ms, ms2);
    check(ms < 5.0, "512x512 over 16 km under 5 ms");

    DeviceBuffer<float> sink(1024);
    const uint32_t threads = 1u << 18, per = 512u;
    double look = median_ms(5, [&] { shadow_lookup_bench_kernel<<<threads / 256, 256>>>(one.view, per, sink.ptr); });
    double ns = look * 1e6 / ((double)threads * per);
    printf("  random lookups: %.4f ns each (%.1f G/s)\n", ns, 1.0 / ns);
    check(ns < 5.0, "lookup under 5 ns");
}

static void test_mist(WeatherScene s, const WeatherGrid2& g, const std::vector<float>& ground, const std::vector<MistColumn>& cols) {
    printf("[valley mist and crepuscular rays]\n");
    check_near(cols[64 * 128 + 64].pool_m, 31.935118, 0.01, "pool depth on the valley floor");
    check_near(cols[10 * 128 + 64].pool_m, 29.22547, 0.01, "pool depth up the valley");
    check_near(cols[64 * 128 + 100].pool_m, 1.1169292, 0.002, "pool depth on the slope");
    MistView host = s.mist;
    host.columns = cols.data();
    MistSample q = host.sample({100.0f, 50.0f, 40.0f}, 20.0f);
    check_near(q.sigma, 0.001759465, 2e-6, "mist extinction");
    check_near(q.depth_above, 0.034917735, 4e-5, "mist depth above");

    SVec3 low = fixture_sun(8.0f, 180.0f);
    float max_z = *std::max_element(ground.begin(), ground.end());
    DeviceBuffer<float> d_ground(ground);
    DeviceBuffer<SunShadowTexel> d_mask(ground.size());
    double ms = median_ms(5, [&] {
        sun_shadow_kernel<<<groups((int)ground.size()), 256>>>(g, d_ground.ptr, nullptr, 0.0f, low, max_z, d_mask.ptr);
    });
    std::vector<SunShadowTexel> texels = d_mask.host();
    SunShadowView mask{g, 1.0f, texels.data()};
    check_near(mask.visibility({0.0f, 0.0f, 118.0f}), 0.5069722, 2e-3, "terrain penumbra");
    check(mask.visibility({0.0f, 0.0f, 5.0f}) == 0.0f, "valley floor in shadow");
    check(mask.visibility({0.0f, 0.0f, 400.0f}) == 1.0f, "air above the ridge in sun");

    s.light = fixture_light(low);
    s.clouds = CloudShadowView{};
    SVec3 d = normalize(SVec3{-0.5f, 0.85f, -0.08f});
    std::vector<Ray> rays = {{{1500.0f, -2000.0f, 330.0f}, d, 0.0f, 3000.0f}};
    DeviceBuffer<Ray> d_rays(rays);
    DeviceBuffer<VolumetricSegment> d_out(1);
    s.mask = SunShadowView{g, 1.0f, d_mask.ptr};
    mist_march_kernel<<<1, 256>>>(s, d_rays.ptr, 1, 20.0f, 64u, d_out.ptr);
    VolumetricSegment shaft = d_out.host()[0];
    s.mask = SunShadowView{};
    mist_march_kernel<<<1, 256>>>(s, d_rays.ptr, 1, 20.0f, 64u, d_out.ptr);
    VolumetricSegment open = d_out.host()[0];
    check_rgb(shaft.radiance, {0.108873576f, 0.15980689f, 0.2757477f}, 5e-3f, "shadowed shaft radiance");
    check_rgb(shaft.transmittance, {0.6941276f, 0.67113096f, 0.6213898f}, 1e-3f, "shaft transmittance");
    check_rgb(open.radiance, {0.14453252f, 0.19381306f, 0.30747417f}, 5e-3f, "open radiance");
    printf("  shaft %.4f vs open %.4f red radiance; shadow mask bake %.3f ms\n", shaft.radiance.x, open.radiance.x, ms);

    /* Furnace: a uniform sky with no absorption must come back unchanged. */
    s.mist.vol.ssa = 1.0f;
    s.air.mie_ssa = 1.0f;
    s.light.sun_rgb = SVec3(0.0f);
    s.light.sky_rgb = SVec3(0.7f);
    const int n = 4096;
    std::vector<Ray> many(n);
    for (int i = 0; i < n; ++i)
        many[i] = {{1500.0f, -2000.0f, 330.0f},
                   normalize(SVec3{vol_hash3(i, 0, 0, 2u) * 2.0f - 1.0f, vol_hash3(i, 1, 0, 2u), 0.3f * vol_hash3(i, 2, 0, 2u) - 0.15f}),
                   0.0f, 200.0f + 4000.0f * vol_hash3(i, 3, 0, 2u)};
    DeviceBuffer<Ray> d_many(many);
    DeviceBuffer<VolumetricSegment> d_seg(n);
    mist_march_kernel<<<groups(n), 256>>>(s, d_many.ptr, n, 20.0f, 48u, d_seg.ptr);
    double worst = 0.0;
    for (const VolumetricSegment& v : d_seg.host()) {
        SVec3 l = v.apply(SVec3(0.7f));
        worst = fmax(worst, fmax(fabs(l.x - 0.7), fmax(fabs(l.y - 0.7), fabs(l.z - 0.7))));
    }
    printf("  furnace: worst |L_out - L_in| %.2e over %d rays\n", worst / 0.7, n);
    check(worst < 2e-3 * 0.7, "mist and air furnace energy");
}

static void test_plume(WeatherScene s, const std::vector<PlumeVoxel>& voxels, const std::vector<SVec3>& curl) {
    printf("[wildfire plume]\n");
    PlumeView host = s.plume;
    host.tex_mass = host.tex_flow = host.tex_curl = 0;
    host.voxels = voxels.data();
    host.curl = curl.data();

    std::vector<SVec3> pts = {{40.0f, -30.0f, 1.0f}, {-150.0f, 150.0f, 1.0f}};
    DeviceBuffer<SVec3> d_pts(pts), d_tr(pts.size());
    plume_sun_kernel<<<1, 256>>>(s, d_pts.ptr, (int)pts.size(), d_tr.ptr);
    SVec3 tint = d_tr.host()[0];
    SVec3 want{0.024078013f, 0.013352814f, 0.0040629846f};
    check_rgb(host.sun_transmittance(s.optics, pts[0], s.light.sun), want, 2e-3f, "smoke sun tint, host path");
    check_rgb(tint, want, 0.03f, "smoke sun tint, texture path");
    check(tint.x > 1.5f * tint.y && tint.y > 2.0f * tint.z, "smoke light is orange");
    printf("  sun through smoke: R %.4f  G %.4f  B %.4f  (R/B %.1f)\n", tint.x, tint.y, tint.z, tint.x / tint.z);

    SVec3 x{1.0f, 0.0f, 0.0f};
    std::vector<Ray> rays = {{{-600.0f, 20.0f, 260.0f}, x, 440.0f, 760.0f}, {{-600.0f, 0.0f, 5.0f}, x, 440.0f, 760.0f}};
    DeviceBuffer<Ray> d_rays(rays);
    DeviceBuffer<VolumetricSegment> d_out(2);
    plume_march_kernel<<<1, 256>>>(s, d_rays.ptr, 2, 3.0f, 96u, d_out.ptr);
    std::vector<VolumetricSegment> seg = d_out.host();
    const SVec3 smoke{0.29187956f, 0.3778926f, 0.5285953f}, flame{2.5460634f, 0.5928319f, 0.3872883f};
    VolumetricSegment h0 = host.march(s.optics, s.light, rays[0].o, x, 440.0f, 760.0f, 1.0f, 1.0f, 3.0f, 0.5f, 96u);
    VolumetricSegment h1 = host.march(s.optics, s.light, rays[1].o, x, 440.0f, 760.0f, 1.0f, 1.0f, 3.0f, 0.5f, 96u);
    check_rgb(h0.radiance, smoke, 3e-3f, "smoke radiance, host path");
    check_rgb(h1.radiance, flame, 1e-2f, "flame radiance, host path");
    check_rgb(seg[0].radiance, smoke, 0.02f, "smoke radiance, texture path");
    check_rgb(seg[1].radiance, flame, 0.06f, "flame radiance, texture path");
    printf("  smoke ray %.4f %.4f %.4f   flame ray %.4f %.4f %.4f\n", seg[0].radiance.x, seg[0].radiance.y,
           seg[0].radiance.z, seg[1].radiance.x, seg[1].radiance.y, seg[1].radiance.z);

    /* Uniform boxes: Beer-Lambert, sky furnace, and an optically thick flame. */
    WeatherGrid3 g;
    g.origin = {-50.0f, -50.0f, 0.0f};
    g.cell = SVec3(10.0f);
    g.nx = g.ny = g.nz = 10u;
    VolumetricPlumeGrid hdr = VolumetricPlumeGrid::for_grid(g, 293.0f);
    hdr.curl_amp_m = 0.0f;
    PlumeResources box;
    auto run = [&](PlumeVoxel v, SVec3 sun_rgb, SVec3 sky_rgb) {
        std::vector<PlumeVoxel> fill(1000, v);
        check(box.upload(hdr, fill.data(), curl), "upload box");
        WeatherScene b = s;
        b.plume = box.view;
        b.light.sun_rgb = sun_rgb;
        b.light.sky_rgb = sky_rgb;
        std::vector<Ray> r = {{{-200.0f, 0.0f, 50.0f}, x, 150.0f, 250.0f}};
        GPU(cudaMemcpy(d_rays.ptr, r.data(), sizeof(Ray), cudaMemcpyHostToDevice));
        plume_march_kernel<<<1, 256>>>(b, d_rays.ptr, 1, 0.0f, 64u, d_out.ptr);
        return d_out.host()[0];
    };
    PlumeVoxel v;
    v.temperature_k = 293.0f;
    v.soot_albedo = 1.0f;
    float brightest = 0.0f;
    for (int i = 0; i < 12; ++i) {
        v.smoke_density = 0.0005f * exp2f((float)i);
        VolumetricSegment f = run(v, SVec3(0.0f), SVec3(1.0f));
        SVec3 l = f.apply(SVec3(1.0f));
        brightest = fmaxf(brightest, fmaxf(l.x, fmaxf(l.y, l.z)));
        if (i < 5) check_near(f.transmittance.y, exp(-440.0 * v.smoke_density), 1e-3, "Beer-Lambert");
    }
    printf("  furnace: brightest sky through smoke %.5f of incident\n", brightest);
    check(brightest <= 1.0005f, "smoke adds no energy");
    v.smoke_density = 0.0f;
    v.temperature_k = 1500.0f;
    SVec3 glow = run(v, SVec3(0.0f), SVec3(0.0f)).radiance;
    SVec3 planck = s.optics.flame_radiance(1500.0f);
    check_rgb(glow, planck, 5e-3f, "thick flame reaches blackbody radiance");
    printf("  thick 1500 K flame: %.3f %.3f %.3f (blackbody %.3f %.3f %.3f)\n", glow.x, glow.y, glow.z, planck.x, planck.y, planck.z);
}

static void test_weather_frame(const WeatherScene& s) {
    printf("[coupled frame]\n");
    std::vector<Ray> rays = {{{-1800.0f, -900.0f, 420.0f}, normalize(SVec3{1800.0f, 900.0f, -320.0f}), 0.0f, 4000.0f}};
    DeviceBuffer<Ray> d_rays(rays);
    DeviceBuffer<VolumetricSegment> d_out(1);
    weather_march_kernel<<<1, 256>>>(s, d_rays.ptr, 1, 30.0f, d_out.ptr);
    VolumetricSegment v = d_out.host()[0];
    check_rgb(v.radiance, {0.46640253f, 0.6467321f, 0.9478036f}, 0.02f, "coupled ray radiance against Blood");
    check_near(v.transmittance.x, 0.006550102, 5e-4, "coupled ray transmittance against Blood");

    const int w = 1280, h = 720;
    DeviceBuffer<SVec3> d_img((size_t)w * h);
    uint32_t frame = 0;
    double ms = median_ms(15, [&] {
        weather_frame_kernel<<<dim3((w + 7) / 8, (h + 7) / 8), dim3(8, 8)>>>(
            s, SVec3{-900.0f, -1300.0f, 260.0f}, SVec3{0.0f, 0.0f, 150.0f}, w, h, 30.0f, frame++, d_img.ptr);
    });
    bool finite = true;
    for (const SVec3& c : d_img.host()) finite = finite && c.x >= 0.0f && c.x < 1e4f && c.y >= 0.0f && c.z >= 0.0f;
    check(finite, "every pixel finite and non-negative");
    printf("  1280x720, 48 mist + 64 plume steps, 8 sun steps, all shadows: %.2f ms (%.0f fps)\n", ms, 1000.0 / ms);
}

static void test_wgs84() {
    printf("[WGS84 curvature]\n");
    const double A = 6378137.0, F = 1.0 / 298.257223563, E2 = F * (2.0 - F), D = 0.017453292519943295769;
    double worst = 0.0, worst_f32 = 0.0, worst_osc = 0.0, worst_gpu = 0.0;
    for (double lat : {-62.0, -33.0, 0.0, 21.0, 39.0, 47.6, 71.0, 89.0}) {
        Wgs84Curvature c = Wgs84Curvature::at(lat);
        HorizonSpec spec = HorizonSpec::plan(lat, 0.0f, {256.0f, 256.0f}, kBiomeRockyMountains, 1u, 0.25f, 80000.0f);
        double sl = sin(lat * D), cl = cos(lat * D), n0 = A / sqrt(1.0 - E2 * sl * sl);
        std::vector<SVec2> pts;
        for (int i = 0; i < 24; ++i) pts.push_back({80000.0f * cosf(0.2617993878f * i), 80000.0f * sinf(0.2617993878f * i)});
        DeviceBuffer<SVec2> d_pts(pts);
        DeviceBuffer<float> d_drop(pts.size());
        DeviceBuffer<double> d_drop64(pts.size());
        drop_kernel<<<1, 256>>>(spec, d_pts.ptr, (int)pts.size(), d_drop.ptr);
        curved_drop_f64_kernel<<<1, 256>>>(c, d_pts.ptr, (int)pts.size(), d_drop64.ptr);
        std::vector<float> f = d_drop.host();
        std::vector<double> f64 = d_drop64.host();
        for (size_t i = 0; i < pts.size(); ++i) {
            double e = pts[i].x, n = pts[i].y, drop = c.drop_m(e, n);
            /* ENU to ECEF at longitude 0, then height above the ellipsoid by Newton's method. */
            double X = n0 * cl - sl * n - cl * drop, Y = e, Z = n0 * (1.0 - E2) * sl + cl * n - sl * drop;
            double p = sqrt(X * X + Y * Y), phi = atan2(Z, p * (1.0 - E2)), alt = 0.0;
            for (int k = 0; k < 8; ++k) {
                double s = sin(phi), N = A / sqrt(1.0 - E2 * s * s);
                alt = p * cos(phi) + Z * s - A * A / N;
                phi = atan2(Z + E2 * N * s, p);
            }
            worst = fmax(worst, fabs(alt));
            worst_f32 = fmax(worst_f32, fabs(f[i] - drop));
            worst_gpu = fmax(worst_gpu, fabs(f64[i] - drop));
            worst_osc = fmax(worst_osc, fabs(c.osculating_drop_m(e, n) - drop));
        }
    }
    printf("  80 km drop error: closed form %.1e m, GPU f64 %.1e m, GPU f32 %.1e m, r^2/2R alone %.3f m\n",
           worst, worst_gpu, worst_f32, worst_osc);
    check(worst < 1e-3 && worst_gpu < 1e-3, "exact WGS84 drop at 80 km");
    check(worst_f32 < 0.01, "f32 vertex drop under 1 cm at 80 km");
    Wgs84Curvature c = Wgs84Curvature::at(39.0);
    EarthLimb limb = c.limb(617000.0, 0.6, 0.8);
    printf("  limb from 617 km: %.1f km away, slope %.4f\n", limb.distance_m * 1e-3, limb.slope);
    SVec3d eye{0.0, 0.0, 617000.0};
    check(c.ray_hit(eye, {0.6, 0.8, limb.slope - 1e-6}) > 0.0, "ray under the limb hits");
    check(c.ray_hit(eye, {0.6, 0.8, limb.slope + 1e-6}) < 0.0, "ray over the limb misses");
}

static void test_horizon() {
    printf("[80 km forested horizon]\n");
    HorizonSpec s = HorizonSpec::plan(39.0, 1900.0f, {256.0f, 256.0f}, kBiomeRockyMountains, 7u, 1.0f, 80000.0f);
    check_near(s.elevation(1500.0f, 800.0f), 124.55707, 0.02, "near elevation against Blood");
    check_near(s.elevation(-9000.0f, 7000.0f), 865.7961, 0.1, "mid elevation against Blood");
    check_near(s.elevation(30000.0f, -42000.0f), 571.7369, 0.2, "far elevation against Blood");
    HorizonVertex v = s.vertex_at(30000.0f, -42000.0f);
    check_near(v.pos.x, 30002.736, 0.05, "far vertex x");
    check_near(v.pos.z, 373.53723, 0.3, "far vertex z");
    check_rgb(v.albedo, {0.04050439f, 0.07283808f, 0.027297575f}, 2e-3f, "far canopy albedo");
    AerialMedium air = AerialMedium::from_spec(fixture_params().atmo);
    CloudShadowSample cloud;
    cloud.sun_tr = 0.7f;
    cloud.ambient = 1.3f;
    check_rgb(horizon_shade(v, fixture_light(fixture_sun(38.0f, 135.0f)), air, cloud, {0.0f, 0.0f, 200.0f}),
              {0.35299057f, 0.5326522f, 0.8690452f}, 5e-3f, "far vertex shading");
    HorizonInstance t;
    check(s.instance(1u, 701u, 500u, t), "golden tree stands");
    check(t.species == 3u && t.seed == 96636781u, "golden tree species and seed");
    check_near(t.height_m, 8.156139, 1e-3, "golden tree height");
    check_near(t.xf[0], 0.65817237, 1e-4, "golden tree rotation");
    check_near(t.xf[3], -442.76312, 1e-2, "golden tree x");
    check_near(t.xf[11], 158.92723, 2e-2, "golden tree z");

    HorizonScene scene;
    double ms = median_ms(3, [&] { check(scene.build(s), "build scene"); });
    const uint32_t golden[4] = {43371u, 1309107u, 363328u, 0u};
    for (int k = 0; k < 4; ++k)
        check_near(scene.ring_instances[k], golden[k], 1.0 + 2e-4 * golden[k], "ring instance count against Blood");
    double gib = (double)s.vram_bytes(scene.instance_count) / (1024.0 * 1024.0 * 1024.0);
    printf("  %u vertices, %u triangles, %u instances (%u hero, %u trees, %u clusters = %.1f M trees)\n",
           s.vertex_count(), s.index_count() / 3u, scene.instance_count, scene.ring_instances[0], scene.ring_instances[1],
           scene.ring_instances[2], 1e-6 * (scene.ring_instances[0] + scene.ring_instances[1] + 24.0 * scene.ring_instances[2]));
    printf("  generated on the GPU in %.1f ms; %.2f GiB with acceleration structures\n", ms, gib);
    check(gib > 0.5 && gib < 4.0, "VRAM budget");

    std::vector<HorizonInstance> inst(scene.instance_count);
    GPU(cudaMemcpy(inst.data(), scene.d_instances, inst.size() * sizeof(HorizonInstance), cudaMemcpyDeviceToHost));
    uint32_t bad = 0, disorder = 0;
    for (size_t i = 0; i < inst.size(); ++i) {
        const HorizonInstance& q = inst[i];
        const HorizonRing& r = s.rings[q.ring];
        const HorizonSpecies& sp = horizon_species(q.species);
        float d = sqrtf(q.xf[3] * q.xf[3] + q.xf[7] * q.xf[7]);
        bad += !(d > r.r0 - 1.0f && d < r.r1 + 1.0f && q.height_m > 0.5f && q.height_m <= sp.height_max_m && (sp.regions & s.biome));
        disorder += i > 0 && q.ring < inst[i - 1].ring;
    }
    check(bad == 0u, "instance bounds, heights, and regions");
    check(disorder == 0u, "instances ordered by ring");

    std::vector<HorizonVertex> verts(s.vertex_count());
    std::vector<uint32_t> idx(s.index_count());
    GPU(cudaMemcpy(verts.data(), scene.d_vertices, verts.size() * sizeof(HorizonVertex), cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(idx.data(), scene.d_indices, idx.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t flipped = 0, outside = 0;
    for (size_t i = 0; i + 2 < idx.size(); i += 3) {
        if (idx[i] >= verts.size() || idx[i + 1] >= verts.size() || idx[i + 2] >= verts.size()) {
            ++outside;
            continue;
        }
        SVec3 a = verts[idx[i]].pos;
        flipped += cross(verts[idx[i + 1]].pos - a, verts[idx[i + 2]].pos - a).z <= 0.0f;
    }
    check(outside == 0u, "indices in bounds");
    check(flipped == 0u, "triangles face up");
    float seam = 0.0f, drift = 0.0f;
    for (uint32_t k = 0; k < s.ring_count; ++k) {
        const HorizonRing& r = s.rings[k];
        for (uint32_t j = 0; j < r.azimuth; ++j) {
            HorizonVertex h = s.vertex(k, j);
            drift = fmaxf(drift, length(h.pos - verts[r.first_vertex + j].pos));
            if (!k) continue;
            const HorizonRing& in = s.rings[k - 1];
            uint32_t step = r.azimuth / in.azimuth, rim = in.first_vertex + in.radial * in.azimuth;
            SVec3 a = verts[rim + j / step].pos, b = verts[rim + (j / step + 1u) % in.azimuth].pos;
            seam = fmaxf(seam, length(vol_mix(a, b, (float)(j % step) / (float)step) - verts[r.first_vertex + j].pos));
        }
    }
    printf("  widest ring seam %.4f m; device vs host vertices within %.3f m\n", seam, drift);
    check(seam < 0.05f, "rings welded");
    check(drift < 0.5f, "device vertices match the host");
}

int main() {
    cudaDeviceProp prop;
    GPU(cudaGetDeviceProperties(&prop, 0));
    printf("sierra_volumetrics on %s\n", prop.name);

    BigskySierraRenderParams params = fixture_params();
    SSkyCloudResources sky;
    if (!build_sky_and_clouds(sky, params, 0.0f, false)) {
        fprintf(stderr, "cloud resources failed to build\n");
        return 1;
    }
    const SCloudGpuView clouds = sky.view.clouds;

    WeatherScene s;
    s.optics = PlumeOptics::wildfire();
    s.air = AerialMedium::from_spec(params.atmo);
    s.light = fixture_light(fixture_sun(38.0f, 135.0f));

    WeatherGrid2 valley = fixture_valley();
    std::vector<float> ground = fixture_ground(valley);
    DeviceBuffer<float> d_ground(ground);
    DeviceBuffer<float> pool_a(std::vector<float>(ground.size(), 0.0f)), pool_b(ground.size());
    for (int i = 0; i < 200; ++i) {
        mist_pool_kernel<<<groups((int)ground.size()), 256>>>(valley, d_ground.ptr, pool_a.ptr, 0.05f, 0.002f, pool_b.ptr);
        std::swap(pool_a.ptr, pool_b.ptr);
    }
    std::vector<float> pool = pool_a.host();
    std::vector<MistColumn> columns(ground.size());
    for (size_t i = 0; i < ground.size(); ++i) columns[i] = {ground[i], pool[i]};
    DeviceBuffer<MistColumn> d_columns(columns);
    s.mist.vol.grid = valley;
    s.mist.vol.wind_mps = {1.5f, 0.5f};
    s.mist.columns = d_columns.ptr;

    WeatherGrid3 g;
    std::vector<PlumeVoxel> voxels = fixture_plume(g);
    std::vector<SVec3> curl = plume_curl_lut(42u);
    PlumeResources plume;
    check(plume.upload(VolumetricPlumeGrid::for_grid(g, 293.0f), voxels.data(), curl), "upload plume");
    s.plume = plume.view;

    CloudShadowMap map;
    test_clear_air_and_optics();
    test_cloud_shadows(clouds, map);
    s.clouds = map.view;
    test_mist(s, valley, ground, columns);
    test_plume(s, voxels, curl);
    test_weather_frame(s);
    test_wgs84();
    test_horizon();

    printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
