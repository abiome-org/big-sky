/* ============================================================================
 * RT-Core Ray Tracing Backend (cuda/sierra_optix_rt.cuh)
 *
 * The display driver ships the whole OptiX runtime in libnvoptix.so.1 and
 * exports optixQueryFunctionTable(abi, ...). This file declares the small part
 * of ABI 87 that the renderer calls, so neither building nor running needs the
 * OptiX SDK. ABI 87 is the oldest version with every entry point used here;
 * drivers keep serving old versions (595.112 accepts 18 to 119).
 *
 * The file is compiled twice:
 *   - with SIERRA_OPTIX_PROGRAMS, to PTX holding the ray programs, which
 *     build_cuda.sh links in as kSierraOptixPtx;
 *   - without it, into the library as the host side: probe, pipeline,
 *     acceleration structures and launches.
 *
 * Triangles use the hardware intersector. FlatLinear and RoundBSpline curves are
 * custom primitives that run the same intersection code as the CUDA traverser.
 * ============================================================================ */
#ifndef SIERRA_OPTIX_RT_CUH
#define SIERRA_OPTIX_RT_CUH

namespace sierra_cuda {
namespace {

/* Hit group order in the shader binding table */
enum : uint32_t { kSbtTriOpaque = 0u, kSbtTriGlass = 1u, kSbtFlat = 2u, kSbtRound = 3u, kSbtHitCount = 4u };
enum : uint32_t { kRaygenClosest = 0u, kRaygenShadow = 1u, kRaygenAir = 2u, kRaygenCount = 3u };

struct OptixLaunchParams {
    uint64_t             ias;
    uint32_t             bounce;
    uint32_t             pad0;
    const uint32_t*      active_q;
    const float4*        ray_orig_skip;
    const float4*        ray_dir_pdf;
    RawHit*              raw_hits;
    const ShadowRayItem* shadow_q;
    float4*              shadow_vis;
    const AirExpItem*    air_q;
    float*               air_vis;
    SierraSceneGpuView   scene;
};

#ifdef SIERRA_OPTIX_PROGRAMS
} // namespace

/* ============================================================================
 * Ray Programs
 * ============================================================================ */

extern "C" { __constant__ OptixLaunchParams params; }

__device__ __forceinline__ uint32_t rt_launch_index() {
    uint32_t i;
    asm("call (%0), _optix_get_launch_index_x, ();" : "=r"(i) :);
    return i;
}
__device__ __forceinline__ uint32_t rt_primitive_index() {
    uint32_t i;
    asm("call (%0), _optix_read_primitive_idx, ();" : "=r"(i) :);
    return i;
}
__device__ __forceinline__ uint32_t rt_instance_levels() {
    uint32_t n;
    asm("call (%0), _optix_get_transform_list_size, ();" : "=r"(n) :);
    return n;
}
__device__ __forceinline__ uint32_t rt_instance_id(uint32_t level) {
    uint64_t handle;
    uint32_t i;
    asm("call (%0), _optix_get_transform_list_handle, (%1);" : "=l"(handle) : "r"(level) :);
    asm("call (%0), _optix_get_instance_id_from_handle, (%1);" : "=r"(i) : "l"(handle) :);
    return i;
}
__device__ __forceinline__ float rt_ray_tmin() {
    float t;
    asm("call (%0), _optix_get_ray_tmin, ();" : "=f"(t) :);
    return t;
}
__device__ __forceinline__ float rt_ray_tmax() {
    float t;
    asm("call (%0), _optix_get_ray_tmax, ();" : "=f"(t) :);
    return t;
}
__device__ __forceinline__ SVec3 rt_object_origin() {
    SVec3 o;
    asm("call (%0), _optix_get_object_ray_origin_x, ();" : "=f"(o.x) :);
    asm("call (%0), _optix_get_object_ray_origin_y, ();" : "=f"(o.y) :);
    asm("call (%0), _optix_get_object_ray_origin_z, ();" : "=f"(o.z) :);
    return o;
}
__device__ __forceinline__ SVec3 rt_object_direction() {
    SVec3 d;
    asm("call (%0), _optix_get_object_ray_direction_x, ();" : "=f"(d.x) :);
    asm("call (%0), _optix_get_object_ray_direction_y, ();" : "=f"(d.y) :);
    asm("call (%0), _optix_get_object_ray_direction_z, ();" : "=f"(d.z) :);
    return d;
}
__device__ __forceinline__ SVec3 rt_world_direction() {
    SVec3 d;
    asm("call (%0), _optix_get_world_ray_direction_x, ();" : "=f"(d.x) :);
    asm("call (%0), _optix_get_world_ray_direction_y, ();" : "=f"(d.y) :);
    asm("call (%0), _optix_get_world_ray_direction_z, ();" : "=f"(d.z) :);
    return d;
}
__device__ __forceinline__ void rt_barycentrics(float& u, float& v) {
    asm("call (%0, %1), _optix_get_triangle_barycentrics, ();" : "=f"(u), "=f"(v) :);
}
template <int I> __device__ __forceinline__ uint32_t rt_payload() {
    uint32_t p;
    asm volatile("call (%0), _optix_get_payload, (%1);" : "=r"(p) : "r"(I) :);
    return p;
}
template <int I> __device__ __forceinline__ void rt_set_payload(uint32_t p) {
    asm volatile("call _optix_set_payload, (%0, %1);" : : "r"(I), "r"(p) :);
}
template <int I> __device__ __forceinline__ float rt_attribute() {
    uint32_t a;
    asm("call (%0), _optix_get_attribute_%1, ();" : "=r"(a) : "n"(I) :);
    return __uint_as_float(a);
}
__device__ __forceinline__ void rt_ignore_hit() { asm volatile("call _optix_ignore_intersection, ();"); }

__device__ __forceinline__ uint32_t rt_hit_kind() {
    uint32_t k;
    asm("call (%0), _optix_get_hit_kind, ();" : "=r"(k) :);
    return k;
}
__device__ __forceinline__ void rt_report(uint32_t kind, float t, float a0, float a1, float a2, float a3, float a4) {
    [[maybe_unused]] int accepted;
    asm volatile("call (%0), _optix_report_intersection_5, (%1, %2, %3, %4, %5, %6, %7);"
                 : "=r"(accepted)
                 : "f"(t), "r"(kind), "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)), "r"(__float_as_uint(a2)),
                   "r"(__float_as_uint(a3)), "r"(__float_as_uint(a4)) :);
}

/* The driver's only trace entry point carries 32 payload words; this backend uses the first five.
 * An SBT stride of 1 selects the hit group per build input (flat or round) and per triangle (glass). */
__device__ __forceinline__ void rt_trace(SVec3 o, SVec3 d, float tmin, float tmax, uint32_t flags, uint32_t pl[5]) {
    uint32_t p[32];
    for (int i = 0; i < 32; ++i) p[i] = 0u;
    for (int i = 0; i < 5; ++i) p[i] = pl[i];
    asm volatile(
        "call (%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
        "%28,%29,%30,%31), _optix_trace_typed_32, "
        "(%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,"
        "%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80);"
        : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3]), "=r"(p[4]), "=r"(p[5]), "=r"(p[6]), "=r"(p[7]),
          "=r"(p[8]), "=r"(p[9]), "=r"(p[10]), "=r"(p[11]), "=r"(p[12]), "=r"(p[13]), "=r"(p[14]), "=r"(p[15]),
          "=r"(p[16]), "=r"(p[17]), "=r"(p[18]), "=r"(p[19]), "=r"(p[20]), "=r"(p[21]), "=r"(p[22]), "=r"(p[23]),
          "=r"(p[24]), "=r"(p[25]), "=r"(p[26]), "=r"(p[27]), "=r"(p[28]), "=r"(p[29]), "=r"(p[30]), "=r"(p[31])
        : "r"(0), "l"(params.ias), "f"(o.x), "f"(o.y), "f"(o.z), "f"(d.x), "f"(d.y), "f"(d.z), "f"(tmin), "f"(tmax),
          "f"(0.0f), "r"(255), "r"(flags), "r"(0), "r"(1), "r"(0), "r"(5),
          "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]),
          "r"(p[8]), "r"(p[9]), "r"(p[10]), "r"(p[11]), "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15]),
          "r"(p[16]), "r"(p[17]), "r"(p[18]), "r"(p[19]), "r"(p[20]), "r"(p[21]), "r"(p[22]), "r"(p[23]),
          "r"(p[24]), "r"(p[25]), "r"(p[26]), "r"(p[27]), "r"(p[28]), "r"(p[29]), "r"(p[30]), "r"(p[31])
        :);
    for (int i = 0; i < 5; ++i) pl[i] = p[i];
}

constexpr uint32_t kRayDisableAnyHit = 1u, kRayFirstHit = 4u, kRayDisableClosestHit = 8u;

extern "C" __global__ void __raygen__closest() {
    uint32_t pid = params.active_q[rt_launch_index()];
    float4 os = params.ray_orig_skip[pid], dp = params.ray_dir_pdf[pid];
    SVec3 o{os.x, os.y, os.z};
    params.raw_hits[pid].hit_type = 0u;
    uint32_t pl[5]{pid, 0u, 0u, 0u, 0u};
    rt_trace(o, {dp.x, dp.y, dp.z}, params.bounce == 0u ? 0.0f : ray_epsilon(o), 1e30f, kRayDisableAnyHit, pl);
}

/* Payload: transmittance (r, g, b, nir), then panes crossed, or kReachedLight once the ray escapes. */
constexpr uint32_t kReachedLight = 0x80000000u;

extern "C" __global__ void __raygen__shadow() {
    uint32_t i = rt_launch_index();
    ShadowRayItem s = params.shadow_q[i];
    SVec3 o{s.ox, s.oy, s.oz};
    uint32_t one = __float_as_uint(1.0f);
    uint32_t pl[5]{one, one, one, one, 0u};
    rt_trace(o, {s.dx, s.dy, s.dz}, ray_epsilon(o), s.limit, kRayFirstHit | kRayDisableClosestHit, pl);
    bool clear = (pl[4] & kReachedLight) != 0u;
    params.shadow_vis[i] = clear ? make_float4(__uint_as_float(pl[0]), __uint_as_float(pl[1]),
                                               __uint_as_float(pl[2]), __uint_as_float(pl[3]))
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

extern "C" __global__ void __raygen__air() {
    uint32_t i = rt_launch_index();
    AirExpItem a = params.air_q[i];
    SVec3 o{a.ox, a.oy, a.oz};
    constexpr uint32_t flags = kRayFirstHit | kRayDisableClosestHit | kRayDisableAnyHit;
    float exposure = 0.75f;
    if (a.sun_z > 0.0f) {
        uint32_t pl[5]{0u, 0u, 0u, 0u, 0u};
        rt_trace(o, {a.sun_x, a.sun_y, a.sun_z}, 0.0f, 1e30f, flags, pl);
        if (!(pl[4] & kReachedLight)) exposure = 0.0f;
    }
    uint32_t pl[5]{0u, 0u, 0u, 0u, 0u};
    rt_trace(o, {a.sky_x, a.sky_y, a.sky_z}, 0.0f, 1e30f, flags, pl);
    if (pl[4] & kReachedLight) exposure += 0.25f;
    params.air_vis[i] = exposure;
}

extern "C" __global__ void __miss__escape() { rt_set_payload<4>(rt_payload<4>() | kReachedLight); }

/* Root and child instance of the hit. The top structure's ids name both, except for a child that sits in its
 * prototype's own instance structure, whose ids are child indices. */
__device__ __forceinline__ uint2 rt_placement() {
    uint2 inst = params.scene.flat_insts[rt_instance_id(0u)];
    if (rt_instance_levels() > 1u) inst.y = rt_instance_id(1u);
    return inst;
}

__device__ __forceinline__ void rt_store_hit(RawHit& h, uint8_t type) {
    uint2 inst = rt_placement();
    h.t = rt_ray_tmax();
    h.root_inst = (int32_t)inst.x;
    h.child_inst = (int32_t)inst.y;
    h.hit_type = type;
    h.is_backdrop = (uint8_t)params.scene.root_shades[inst.x].is_backdrop;
}

extern "C" __global__ void __closesthit__triangle() {
    RawHit& h = params.raw_hits[rt_payload<0>()];
    rt_store_hit(h, 1u);
    rt_barycentrics(h.u, h.v);
    h.geom_idx = rt_primitive_index();
    h.prim_id = 0u;
}

extern "C" __global__ void __closesthit__curve() {
    RawHit& h = params.raw_hits[rt_payload<0>()];
    uint32_t prim = rt_primitive_index();
    bool round = rt_hit_kind() == kSbtRound;
    rt_store_hit(h, round ? 3u : 2u);
    h.u = rt_attribute<0>();
    h.v = rt_attribute<1>();
    h.ngx = rt_attribute<2>();
    h.ngy = rt_attribute<3>();
    h.ngz = rt_attribute<4>();
    GpuCurveMeta meta = round ? params.scene.round_meta[prim] : params.scene.flat_meta[prim];
    h.geom_idx = meta.curve_idx;
    h.prim_id = meta.seg_id;
}

extern "C" __global__ void __intersection__flat() {
    SVec3 d = rt_object_direction();
    float d2 = dot(d, d);
    float t, u, v;
    if (d2 > 1e-24f && intersect_flat_seg(params.scene.flat_accel, rt_primitive_index(), rt_object_origin(), d,
                                          1.0f / d2, rt_ray_tmin(), rt_ray_tmax(), t, u, v))
        rt_report(kSbtFlat, t, u, v, 0.0f, 0.0f, 1.0f);
}

extern "C" __global__ void __intersection__round() {
    float t, u;
    SVec3 ng;
    if (intersect_round_seg(params.scene.round_accel[rt_primitive_index()], rt_object_origin(),
                            rt_object_direction(), rt_ray_tmin(), rt_ray_tmax(), t, u, ng))
        rt_report(kSbtRound, t, u, 0.0f, ng.x, ng.y, ng.z);
}

/* Runs on triangles whose material is thin glass in at least one instance. Closest-hit rays disable it. */
extern "C" __global__ void __anyhit__glass() {
    uint2 inst = rt_placement();
    RawHit h{};
    h.root_inst = (int32_t)inst.x;
    h.child_inst = (int32_t)inst.y;
    h.geom_idx = rt_primitive_index();
    h.hit_type = 1u;
    SLight pane;
    SVec3 beyond;
    if (!thin_glass_pane(params.scene, h, {}, rt_world_direction(), pane, beyond)) return;
    uint32_t crossed = rt_payload<4>() + 1u;
    if (crossed >= 16u) return;
    rt_set_payload<0>(__float_as_uint(__uint_as_float(rt_payload<0>()) * pane.rgb.x));
    rt_set_payload<1>(__float_as_uint(__uint_as_float(rt_payload<1>()) * pane.rgb.y));
    rt_set_payload<2>(__float_as_uint(__uint_as_float(rt_payload<2>()) * pane.rgb.z));
    rt_set_payload<3>(__float_as_uint(__uint_as_float(rt_payload<3>()) * pane.nir));
    rt_set_payload<4>(crossed);
    rt_ignore_hit();
}

#else
/* ============================================================================
 * Host Side
 * ============================================================================ */

namespace optix_abi {

constexpr int kVersion = 87;

/* Slots of the ABI 87 function table */
enum Slot : int {
    kGetErrorString = 1, kContextCreate = 2, kContextDestroy = 3, kModuleCreate = 12, kModuleDestroy = 15,
    kProgramGroupCreate = 18, kProgramGroupDestroy = 19, kPipelineCreate = 21, kPipelineDestroy = 22,
    kPipelineSetStackSize = 23, kAccelComputeMemoryUsage = 24, kAccelBuild = 25, kAccelCompact = 29,
    kSbtRecordPackHeader = 38, kLaunch = 39, kSlotCount = 48
};

using Context = void*;
using Module = void*;
using ProgramGroup = void*;
using Pipeline = void*;
using Handle = unsigned long long;
using DevPtr = unsigned long long;
using Stream = void*;

struct ContextOptions { void* log; void* log_data; int log_level; int validation; };
struct ModuleOptions {
    int max_registers, opt_level, debug_level;
    const void* bound_values;
    unsigned bound_count, payload_type_count;
    const void* payload_types;
};
struct PipelineOptions {
    int motion_blur;
    unsigned graph_flags;
    int payload_values, attribute_values;
    unsigned exception_flags;
    const char* params_name;
    unsigned primitive_flags;
    int opacity_micromaps;
};
struct ProgramRef { Module module; const char* entry; };
struct ProgramGroupDesc {
    int kind;
    unsigned flags;
    ProgramRef program[3]; /* raygen or miss in [0]; hit group order is closest-hit, any-hit, intersection */
};
struct TriangleInput {
    const DevPtr* vertices;
    unsigned vertex_count;
    int vertex_format;
    unsigned vertex_stride;
    DevPtr indices;
    unsigned index_count;
    int index_format;
    unsigned index_stride;
    DevPtr pre_transform;
    const unsigned* flags;
    unsigned sbt_records;
    DevPtr sbt_offsets;
    unsigned sbt_offset_size, sbt_offset_stride;
    unsigned primitive_offset;
    int transform_format;
};
struct CustomInput {
    const DevPtr* aabbs;
    unsigned count, stride;
    const unsigned* flags;
    unsigned sbt_records;
    DevPtr sbt_offsets;
    unsigned sbt_offset_size, sbt_offset_stride;
    unsigned primitive_offset;
};
struct InstanceInput { DevPtr instances; unsigned count, stride; };
struct BuildInput {
    int type;
    union {
        TriangleInput tri;
        CustomInput custom;
        InstanceInput inst;
        char pad[1024];
    };
};
struct Instance {
    float xf[12];
    unsigned id, sbt_offset, mask, flags;
    Handle child;
    unsigned pad[2];
};
struct BuildOptions {
    unsigned flags;
    int operation;
    unsigned short motion_keys, motion_flags;
    float motion_begin, motion_end;
};
struct BufferSizes { size_t output, temp, temp_update; };
struct EmitDesc { DevPtr result; int type; };
struct ShaderTable {
    DevPtr raygen, exception, miss;
    unsigned miss_stride, miss_count;
    DevPtr hit;
    unsigned hit_stride, hit_count;
    DevPtr callables;
    unsigned callables_stride, callables_count;
};

static_assert(sizeof(ModuleOptions) == 40 && sizeof(PipelineOptions) == 40 && sizeof(ProgramGroupDesc) == 56, "ABI 87");
static_assert(sizeof(BuildInput) == 1032 && sizeof(Instance) == 80 && sizeof(BuildOptions) == 20, "ABI 87");
static_assert(offsetof(TriangleInput, transform_format) == 92 && sizeof(CustomInput) == 56, "ABI 87");
static_assert(sizeof(ShaderTable) == 64 && sizeof(EmitDesc) == 16, "ABI 87");

constexpr int kModuleOptDefault = 0, kDebugNone = 0x2350;
constexpr unsigned kGraphAny = 0u, kGraphSingleLevelInstancing = 2u;
constexpr unsigned kPrimitiveCustom = 1u, kPrimitiveTriangle = 1u << 31;
constexpr int kKindRaygen = 0x2421, kKindMiss = 0x2422, kKindHit = 0x2424;
constexpr int kInputTriangles = 0x2141, kInputCustom = 0x2142, kInputInstances = 0x2143;
constexpr int kVertexFloat3 = 0x2121, kIndexUint3 = 0x2103;
constexpr unsigned kGeomDisableAnyHit = 1u, kGeomSingleAnyHit = 2u;
constexpr unsigned kBuildCompaction = 2u, kBuildFastTrace = 4u;
constexpr int kOpBuild = 0x2161, kCompactedSize = 0x2181;
constexpr size_t kSbtHeader = 32, kAccelAlign = 128;

} // namespace optix_abi

/* Process-wide OptiX context and pipelines. ok() is false when the driver, the device or the programs
 * are unusable, and reason() then says why. */
class OptixRuntime {
public:
    static OptixRuntime& get() {
        static OptixRuntime* rt = new OptixRuntime(); /* outlives CUDA's own exit handlers */
        return *rt;
    }

    bool ok() const { return ok_; }
    const std::string& reason() const { return reason_; }

    template <class... A> int call(optix_abi::Slot slot, A... args) const {
        return reinterpret_cast<int (*)(A...)>(table_[slot])(args...);
    }

    /* Creates the programs for scenes of one instance level, or for nested ones. One level traces faster in
     * programs that allow nothing else. */
    bool prepare(bool nested) { return programs_[nested].pipeline || create_programs(nested, programs_[nested]); }

    /* Launches one raygen program over `count` items. */
    bool launch(uint32_t raygen, const OptixLaunchParams& params, uint32_t count, bool nested) {
        using namespace optix_abi;
        ShaderTable sbt = programs_[nested].sbt;
        sbt.raygen += raygen * kSbtHeader;
        if (cudaMemcpyAsync(d_params_, &params, sizeof(params), cudaMemcpyHostToDevice, nullptr) != cudaSuccess) return false;
        int rc = call(kLaunch, programs_[nested].pipeline, Stream(nullptr), DevPtr(d_params_), sizeof(params),
                      static_cast<const ShaderTable*>(&sbt), count, 1u, 1u);
        return check(rc, "optixLaunch");
    }

    bool check(int rc, const char* what) {
        if (rc == 0) return true;
        auto text = reinterpret_cast<const char* (*)(int)>(table_[optix_abi::kGetErrorString])(rc);
        reason_ = std::string(what) + ": " + (text ? text : "unknown error");
        return false;
    }

    optix_abi::Context context() const { return context_; }

private:
    struct Programs {
        optix_abi::Pipeline    pipeline = nullptr;
        optix_abi::ShaderTable sbt{};
    };

    OptixRuntime() { ok_ = init() && prepare(false); }

    bool fail(const std::string& why) {
        reason_ = why;
        return false;
    }

    bool init() {
        using namespace optix_abi;
        void* lib = dlopen("libnvoptix.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return fail("libnvoptix.so.1 not found");
        auto query = reinterpret_cast<int (*)(int, unsigned, void*, const void**, void*, size_t)>(
            dlsym(lib, "optixQueryFunctionTable"));
        if (!query) return fail("optixQueryFunctionTable not exported");
        if (int rc = query(kVersion, 0u, nullptr, nullptr, table_, sizeof(table_)))
            return fail("driver rejects OptiX ABI 87 (" + std::to_string(rc) + ")");

        ContextOptions copt{};
        if (!check(call(kContextCreate, static_cast<void*>(nullptr), static_cast<const ContextOptions*>(&copt), &context_),
                   "optixDeviceContextCreate")) return false;
        if (cudaMalloc(&d_params_, sizeof(OptixLaunchParams)) != cudaSuccess)
            return fail("out of device memory for the OptiX launch parameters");
        return true;
    }

    bool create_programs(bool nested, Programs& out) {
        using namespace optix_abi;
        ModuleOptions mopt{};
        mopt.opt_level = kModuleOptDefault;
        mopt.debug_level = kDebugNone;
        PipelineOptions popt{};
        popt.graph_flags = nested ? kGraphAny : kGraphSingleLevelInstancing;
        popt.payload_values = 5;
        popt.attribute_values = 5;
        popt.params_name = "params";
        popt.primitive_flags = kPrimitiveCustom | kPrimitiveTriangle;
        char log[4096] = "";
        size_t log_size = sizeof(log);
        Module module = nullptr;
        if (!check(call(kModuleCreate, context_, static_cast<const ModuleOptions*>(&mopt),
                        static_cast<const PipelineOptions*>(&popt), kSierraOptixPtx,
                        (size_t)(kSierraOptixPtxEnd - kSierraOptixPtx), log + 0, &log_size, &module), "optixModuleCreate")) {
            reason_ += std::string("\n") + log;
            return false;
        }

        ProgramGroupDesc desc[kRaygenCount + 1u + kSbtHitCount]{};
        const char* raygen[kRaygenCount] = {"__raygen__closest", "__raygen__shadow", "__raygen__air"};
        for (uint32_t i = 0; i < kRaygenCount; ++i) {
            desc[i].kind = kKindRaygen;
            desc[i].program[0] = {module, raygen[i]};
        }
        desc[kRaygenCount].kind = kKindMiss;
        desc[kRaygenCount].program[0] = {module, "__miss__escape"};
        ProgramGroupDesc* hit = desc + kRaygenCount + 1u;
        for (uint32_t i = 0; i < kSbtHitCount; ++i) {
            hit[i].kind = kKindHit;
            hit[i].program[0] = {module, i < kSbtFlat ? "__closesthit__triangle" : "__closesthit__curve"};
        }
        hit[kSbtTriGlass].program[1] = {module, "__anyhit__glass"};
        hit[kSbtFlat].program[2] = {module, "__intersection__flat"};
        hit[kSbtRound].program[2] = {module, "__intersection__round"};
        constexpr unsigned kGroups = sizeof(desc) / sizeof(desc[0]);
        ProgramGroup groups[kGroups]{};
        void* group_options = nullptr;
        log_size = sizeof(log);
        if (!check(call(kProgramGroupCreate, context_, static_cast<const ProgramGroupDesc*>(desc), kGroups,
                        static_cast<const void**>(const_cast<const void**>(&group_options)), log + 0, &log_size, groups + 0),
                   "optixProgramGroupCreate")) {
            reason_ += std::string("\n") + log;
            return false;
        }
        unsigned max_trace_depth = 1u;
        log_size = sizeof(log);
        Pipeline pipeline = nullptr;
        if (!check(call(kPipelineCreate, context_, static_cast<const PipelineOptions*>(&popt),
                        static_cast<const unsigned*>(&max_trace_depth), static_cast<const ProgramGroup*>(groups), kGroups,
                        log + 0, &log_size, &pipeline), "optixPipelineCreate")) {
            reason_ += std::string("\n") + log;
            return false;
        }

        alignas(16) char records[kGroups][kSbtHeader];
        for (unsigned i = 0; i < kGroups; ++i)
            if (!check(call(kSbtRecordPackHeader, groups[i], static_cast<void*>(records[i])), "optixSbtRecordPackHeader"))
                return false;
        char* d_records = nullptr;
        if (cudaMalloc(&d_records, sizeof(records)) != cudaSuccess
            || cudaMemcpy(d_records, records, sizeof(records), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the OptiX shader binding table");
        out.sbt.raygen = DevPtr(d_records);
        out.sbt.miss = out.sbt.raygen + kRaygenCount * kSbtHeader;
        out.sbt.miss_stride = kSbtHeader;
        out.sbt.miss_count = 1u;
        out.sbt.hit = out.sbt.miss + kSbtHeader;
        out.sbt.hit_stride = kSbtHeader;
        out.sbt.hit_count = kSbtHitCount;
        out.pipeline = pipeline;
        return true;
    }

    void* table_[optix_abi::kSlotCount]{};
    optix_abi::Context context_ = nullptr;
    Programs programs_[2]; /* one instance level, nested */
    OptixLaunchParams* d_params_ = nullptr;
    std::string reason_;
    bool ok_ = false;
};

/* One prototype's primitives as ranges of the scene's device arrays */
struct OptixProtoRange {
    uint32_t tri_start = 0u, tri_count = 0u;
    uint32_t flat_start = 0u, flat_count = 0u;
    uint32_t round_start = 0u, round_count = 0u;
    uint32_t child_start = 0u, child_count = 0u; /* children with an instance structure of their own */
    bool     maybe_glass = false;
};

struct OptixPlacement {
    float    xf[12];
    uint32_t proto;
};

/* Compacted per-prototype geometry structures under one instance structure. The children of a
 * prototype are either flattened into it, because RT cores walk two levels without returning to
 * the shader cores, or sit in an instance structure that every placement of the prototype shares. */
class OptixAccel {
public:
    ~OptixAccel() { release(); }

    uint64_t handle() const { return ias_; }
    uint64_t bytes() const { return bytes_; }
    bool nested() const { return nested_; }

    void release() {
        for (void* p : buffers_) cudaFree(p);
        buffers_.clear();
        ias_ = 0;
        bytes_ = 0;
    }

    bool build(const std::vector<OptixProtoRange>& protos, const std::vector<OptixPlacement>& instances,
               const std::vector<OptixPlacement>& children, const float* d_positions, uint32_t vertex_count,
               const GpuTriLeaf* d_tris, const GpuFlatSeg* d_flat, const GpuRoundSeg* d_round, std::string& why)
    {
        using namespace optix_abi;
        auto& rt = OptixRuntime::get();
        nested_ = !children.empty();
        if (!rt.ok() || !rt.prepare(nested_)) {
            why = rt.reason();
            return false;
        }
        release();
        bool built = build_all(rt, protos, instances, children, d_positions, vertex_count, d_tris, d_flat, d_round);
        free_scratch();
        if (!built) {
            why = rt.reason().empty() ? "out of device memory for the OptiX acceleration structures" : rt.reason();
            release();
        }
        return built;
    }

private:
    /* One structure to build. Its handle goes to `slot` of the caller's list. */
    struct Job {
        optix_abi::BuildInput inputs[2];
        optix_abi::DevPtr     buffers[2];
        unsigned              count;
        size_t                temp, output, offset;
        size_t                slot;
    };

    void free_scratch() {
        for (void* p : scratch_) cudaFree(p);
        scratch_.clear();
    }

    template <class T> T* device(std::vector<void*>& owner, size_t count) {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(1u, count * sizeof(T))) != cudaSuccess) return nullptr;
        owner.push_back(p);
        return static_cast<T*>(p);
    }

    bool build_jobs(OptixRuntime& rt, std::vector<Job>& jobs, std::vector<optix_abi::Handle>& handles);
    bool build_all(OptixRuntime& rt, const std::vector<OptixProtoRange>& protos,
                   const std::vector<OptixPlacement>& instances, const std::vector<OptixPlacement>& children,
                   const float* d_positions, uint32_t vertex_count, const GpuTriLeaf* d_tris,
                   const GpuFlatSeg* d_flat, const GpuRoundSeg* d_round);

    std::vector<void*> buffers_, scratch_;
    uint64_t ias_ = 0;
    uint64_t bytes_ = 0;
    bool     nested_ = false;
};

/* Conservative bounds of curve segments, laid out as OptixAabb */
__global__ void optix_flat_bounds_kernel(const GpuFlatSeg* segs, uint32_t n, float* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 a = segs[i].p0, b = segs[i].p1;
    float ra = fabsf(a.w), rb = fabsf(b.w);
    out += 6ULL * i;
    out[0] = fminf(a.x - ra, b.x - rb); out[1] = fminf(a.y - ra, b.y - rb); out[2] = fminf(a.z - ra, b.z - rb);
    out[3] = fmaxf(a.x + ra, b.x + rb); out[4] = fmaxf(a.y + ra, b.y + rb); out[5] = fmaxf(a.z + ra, b.z + rb);
}

__global__ void optix_round_bounds_kernel(const GpuRoundSeg* segs, uint32_t n, float* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p[4] = {segs[i].b0, segs[i].b1, segs[i].b2, segs[i].b3};
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int k = 0; k < 4; ++k) {
        float r = fabsf(p[k].w), c[3] = {p[k].x, p[k].y, p[k].z};
        for (int a = 0; a < 3; ++a) {
            mn[a] = fminf(mn[a], c[a] - r);
            mx[a] = fmaxf(mx[a], c[a] + r);
        }
    }
    out += 6ULL * i;
    for (int a = 0; a < 3; ++a) {
        out[a] = mn[a];
        out[3 + a] = mx[a];
    }
}

__global__ void optix_glass_records_kernel(const GpuTriLeaf* tris, uint32_t n, uint8_t* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (tris[i].flags & 0x80000000u) ? (uint8_t)kSbtTriGlass : (uint8_t)kSbtTriOpaque;
}

/* Builds into a reusable arena, reads the compacted sizes, then copies each batch tightly. Frees the scratch
 * memory, and with it the inputs. */
inline bool OptixAccel::build_jobs(OptixRuntime& rt, std::vector<Job>& jobs, std::vector<optix_abi::Handle>& handles) {
    using namespace optix_abi;
    auto align = [](size_t n) { return (n + kAccelAlign - 1u) & ~(kAccelAlign - 1u); };
    BuildOptions options{};
    options.flags = kBuildCompaction | kBuildFastTrace;
    options.operation = kOpBuild;
    size_t max_temp = 0u, max_output = 0u, all_output = 0u;
    for (auto& j : jobs) {
        for (unsigned i = 0; i < j.count; ++i) {
            if (j.inputs[i].type == kInputTriangles) j.inputs[i].tri.vertices = &j.buffers[i];
            else if (j.inputs[i].type == kInputCustom) j.inputs[i].custom.aabbs = &j.buffers[i];
        }
        BufferSizes sizes{};
        if (!rt.check(rt.call(kAccelComputeMemoryUsage, rt.context(), static_cast<const BuildOptions*>(&options),
                              static_cast<const BuildInput*>(j.inputs), j.count, &sizes), "optixAccelComputeMemoryUsage"))
            return false;
        j.temp = align(sizes.temp);
        j.output = align(sizes.output);
        max_temp = std::max(max_temp, j.temp);
        max_output = std::max(max_output, j.output);
        all_output += j.output;
    }

    const size_t arena = std::max(max_output, std::min(all_output, size_t(512) << 20));
    char* d_temp = device<char>(scratch_, max_temp);
    char* d_arena = device<char>(scratch_, arena);
    size_t* d_sizes = device<size_t>(scratch_, jobs.size());
    if (!d_temp || !d_arena || !d_sizes) return false;
    std::vector<size_t> compacted(jobs.size());
    for (size_t first = 0; first < jobs.size();) {
        size_t last = first, used = 0u;
        for (; last < jobs.size() && used + jobs[last].output <= arena; ++last) {
            auto& j = jobs[last];
            j.offset = used;
            used += j.output;
            EmitDesc emit{DevPtr(d_sizes + last), kCompactedSize};
            if (!rt.check(rt.call(kAccelBuild, rt.context(), Stream(nullptr), static_cast<const BuildOptions*>(&options),
                                  static_cast<const BuildInput*>(j.inputs), j.count, DevPtr(d_temp), max_temp,
                                  DevPtr(d_arena + j.offset), j.output, &handles[j.slot],
                                  static_cast<const EmitDesc*>(&emit), 1u), "optixAccelBuild")) return false;
        }
        if (cudaMemcpy(compacted.data() + first, d_sizes + first, (last - first) * sizeof(size_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        size_t total = 0u;
        for (size_t i = first; i < last; ++i) total += align(compacted[i]);
        char* d_final = device<char>(buffers_, total);
        if (!d_final) return false;
        size_t at = 0u;
        for (size_t i = first; i < last; ++i) {
            Handle& h = handles[jobs[i].slot];
            if (!rt.check(rt.call(kAccelCompact, rt.context(), Stream(nullptr), h, DevPtr(d_final + at),
                                  align(compacted[i]), &h), "optixAccelCompact")) return false;
            at += align(compacted[i]);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        bytes_ += total;
        first = last;
    }
    free_scratch();
    return true;
}

inline bool OptixAccel::build_all(OptixRuntime& rt, const std::vector<OptixProtoRange>& protos,
                                  const std::vector<OptixPlacement>& instances,
                                  const std::vector<OptixPlacement>& children, const float* d_positions,
                                  uint32_t vertex_count, const GpuTriLeaf* d_tris, const GpuFlatSeg* d_flat,
                                  const GpuRoundSeg* d_round)
{
    using namespace optix_abi;
    uint32_t n_flat = 0u, n_round = 0u, n_glass = 0u;
    for (const auto& p : protos) {
        n_flat = std::max(n_flat, p.flat_start + p.flat_count);
        n_round = std::max(n_round, p.round_start + p.round_count);
        if (p.maybe_glass) n_glass = std::max(n_glass, p.tri_start + p.tri_count);
    }
    float* d_flat_aabb = device<float>(scratch_, 6u * size_t(n_flat));
    float* d_round_aabb = device<float>(scratch_, 6u * size_t(n_round));
    uint8_t* d_records = device<uint8_t>(scratch_, n_glass);
    if (!d_flat_aabb || !d_round_aabb || !d_records) return false;
    if (n_flat) optix_flat_bounds_kernel<<<(n_flat + 255u) / 256u, 256u>>>(d_flat, n_flat, d_flat_aabb);
    if (n_round) optix_round_bounds_kernel<<<(n_round + 255u) / 256u, 256u>>>(d_round, n_round, d_round_aabb);
    if (n_glass) optix_glass_records_kernel<<<(n_glass + 255u) / 256u, 256u>>>(d_tris, n_glass, d_records);

    /* Two structures per prototype: hardware triangles, then custom curve primitives. */
    static const unsigned opaque[2] = {kGeomDisableAnyHit, kGeomDisableAnyHit};
    static const unsigned mixed[2] = {kGeomDisableAnyHit, kGeomSingleAnyHit};
    std::vector<Job> jobs;
    jobs.reserve(2u * protos.size());
    const DevPtr vertices = DevPtr(d_positions);
    for (size_t pi = 0; pi < protos.size(); ++pi) {
        const auto& p = protos[pi];
        if (p.tri_count) {
            Job j{};
            j.count = 1u;
            j.slot = 2u * pi;
            j.buffers[0] = vertices;
            auto& in = j.inputs[0];
            in.type = kInputTriangles;
            in.tri.vertex_count = vertex_count;
            in.tri.vertex_format = kVertexFloat3;
            in.tri.vertex_stride = 12u;
            in.tri.indices = DevPtr(d_tris + p.tri_start);
            in.tri.index_count = p.tri_count;
            in.tri.index_format = kIndexUint3;
            in.tri.index_stride = sizeof(GpuTriLeaf);
            in.tri.primitive_offset = p.tri_start;
            in.tri.flags = p.maybe_glass ? mixed : opaque;
            in.tri.sbt_records = p.maybe_glass ? 2u : 1u;
            if (p.maybe_glass) {
                in.tri.sbt_offsets = DevPtr(d_records + p.tri_start);
                in.tri.sbt_offset_size = 1u;
                in.tri.sbt_offset_stride = 1u;
            }
            jobs.push_back(j);
        }
        if (p.flat_count + p.round_count) {
            Job j{};
            j.slot = 2u * pi + 1u;
            auto add = [&](float* aabbs, uint32_t start, uint32_t count) {
                j.buffers[j.count] = DevPtr(aabbs + 6ULL * start);
                auto& in = j.inputs[j.count++];
                in.type = kInputCustom;
                in.custom.count = count;
                in.custom.stride = 24u;
                in.custom.flags = opaque;
                in.custom.sbt_records = 1u;
                in.custom.primitive_offset = start;
            };
            if (p.flat_count) add(d_flat_aabb, p.flat_start, p.flat_count);
            if (p.round_count) add(d_round_aabb, p.round_start, p.round_count);
            jobs.push_back(j);
        }
    }

    std::vector<Handle> gas(2u * protos.size(), 0);
    if (!build_jobs(rt, jobs, gas)) return false;

    std::vector<Instance> h_inst;
    auto place = [&](const OptixPlacement& src, size_t id, Handle nest) {
        Instance in{};
        memcpy(in.xf, src.xf, sizeof(in.xf));
        in.id = (unsigned)id;
        in.mask = 255u;
        const Handle below[3] = {gas[2u * src.proto], gas[2u * src.proto + 1u], nest};
        const unsigned sbt[3] = {kSbtTriOpaque, protos[src.proto].flat_count ? kSbtFlat : kSbtRound, 0u};
        for (int k = 0; k < 3; ++k) {
            if (!below[k]) continue;
            in.sbt_offset = sbt[k];
            in.child = below[k];
            h_inst.push_back(in);
        }
    };
    /* One structure over the instances from each start to the next */
    auto build_instances = [&](const std::vector<size_t>& starts, std::vector<Handle>& handles) {
        Instance* d_inst = device<Instance>(scratch_, h_inst.size());
        if (!d_inst || cudaMemcpy(d_inst, h_inst.data(), h_inst.size() * sizeof(Instance), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        std::vector<Job> batch;
        for (size_t i = 0; i + 1u < starts.size(); ++i) {
            if (starts[i] == starts[i + 1u]) continue;
            Job j{};
            j.count = 1u;
            j.slot = i;
            j.inputs[0].type = kInputInstances;
            j.inputs[0].inst = {DevPtr(d_inst + starts[i]), (unsigned)(starts[i + 1u] - starts[i]), 0u};
            batch.push_back(j);
        }
        return build_jobs(rt, batch, handles);
    };

    std::vector<Handle> nests(protos.size(), 0);
    if (nested_) {
        std::vector<size_t> starts{0u};
        for (const auto& p : protos) {
            for (uint32_t c = p.child_start; c < p.child_start + p.child_count; ++c) place(children[c], c, 0);
            starts.push_back(h_inst.size());
        }
        if (!build_instances(starts, nests)) return false;
        h_inst.clear();
    }
    for (size_t i = 0; i < instances.size(); ++i) place(instances[i], i, nests[instances[i].proto]);
    std::vector<Handle> top(1u, 0);
    if (!build_instances({0u, h_inst.size()}, top)) return false;
    ias_ = top[0];
    return true;
}

} // namespace
#endif /* SIERRA_OPTIX_PROGRAMS */

} // namespace sierra_cuda

#endif /* SIERRA_OPTIX_RT_CUH */
