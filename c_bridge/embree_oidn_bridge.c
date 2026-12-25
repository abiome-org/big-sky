#define _GNU_SOURCE
#include "embree_oidn_bridge.h"

#include <OpenImageDenoise/oidn.h>
#include <embree4/rtcore.h>

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Compile-Time ABI Verification of BsEmbreeHit (288 bytes, zero padding)
 * ========================================================================== */
_Static_assert(sizeof(BsEmbreeHit) == 288, "BsEmbreeHit size must be 288 bytes");
_Static_assert(offsetof(BsEmbreeHit, hit) == 0, "hit offset");
_Static_assert(offsetof(BsEmbreeHit, pos) == 16, "pos offset");
_Static_assert(offsetof(BsEmbreeHit, geom_normal) == 28, "geom_normal offset");
_Static_assert(offsetof(BsEmbreeHit, local_pos) == 40, "local_pos offset");
_Static_assert(offsetof(BsEmbreeHit, shade_normal) == 52, "shade_normal offset");
_Static_assert(offsetof(BsEmbreeHit, tangent) == 64, "tangent offset");
_Static_assert(offsetof(BsEmbreeHit, uv) == 76, "uv offset");
_Static_assert(offsetof(BsEmbreeHit, attrs) == 84, "attrs offset");
_Static_assert(offsetof(BsEmbreeHit, mat_idx) == 116, "mat_idx offset");
_Static_assert(offsetof(BsEmbreeHit, part_id) == 120, "part_id offset");
_Static_assert(offsetof(BsEmbreeHit, instance_id) == 124, "instance_id offset");
_Static_assert(offsetof(BsEmbreeHit, tint_scale) == 128, "tint_scale offset");
_Static_assert(offsetof(BsEmbreeHit, measured_rgbnir) == 164, "measured_rgbnir offset");
_Static_assert(offsetof(BsEmbreeHit, albedo_blend) == 180, "albedo_blend offset");
_Static_assert(offsetof(BsEmbreeHit, is_curve) == 184, "is_curve offset");
_Static_assert(offsetof(BsEmbreeHit, has_tex) == 188, "has_tex offset");
_Static_assert(offsetof(BsEmbreeHit, tex_flags) == 248, "tex_flags offset");
_Static_assert(offsetof(BsEmbreeHit, edge_mat_idx) == 252, "edge_mat_idx offset");
_Static_assert(offsetof(BsEmbreeHit, burn_sev) == 260, "burn_sev offset");
_Static_assert(offsetof(BsEmbreeHit, is_paving) == 284, "is_paving offset");

#define BS_EMBREE_DEV_MAGIC   0x4253454456433434ULL /* "BSEDVC44" */
#define BS_EMBREE_SCENE_MAGIC 0x42534553434E3434ULL /* "BSESCN44" */
#define BS_TWO_PI             6.28318530717958647692f

/* ==========================================================================
 * Thread-Local Diagnostics
 * ========================================================================== */
static _Thread_local char g_last_error[512] = "";

static void clear_error(void) {
    g_last_error[0] = '\0';
}

static void set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

const char* bs_embree_oidn_last_error(void) {
    return g_last_error;
}

/* ==========================================================================
 * Exact BigSky Math & Noise Helpers (1:1 match to src/core/math.cpp & scene.hpp)
 * ========================================================================== */
typedef struct Vec2f {
    float x, y;
} Vec2f;

typedef struct Vec3f {
    float x, y, z;
} Vec3f;

typedef struct Vec4f {
    float x, y, z, w;
} Vec4f;

typedef struct Mat4f {
    float m[16]; /* row-major */
} Mat4f;

typedef struct Basis3f {
    Vec3f tangent;
    Vec3f bitangent;
    Vec3f normal;
} Basis3f;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float saturatef(float x) {
    return clampf(x, 0.0f, 1.0f);
}

static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

static inline float smoothstepf(float e0, float e1, float x) {
    float t = saturatef((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static inline Vec3f v3_add(Vec3f a, Vec3f b) {
    return (Vec3f){a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vec3f v3_sub(Vec3f a, Vec3f b) {
    return (Vec3f){a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vec3f v3_neg(Vec3f a) {
    return (Vec3f){-a.x, -a.y, -a.z};
}

static inline Vec3f v3_scale(Vec3f a, float s) {
    return (Vec3f){a.x * s, a.y * s, a.z * s};
}

static inline float v3_dot(Vec3f a, Vec3f b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec3f v3_cross(Vec3f a, Vec3f b) {
    return (Vec3f){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

static inline float v3_len_sq(Vec3f v) {
    return v3_dot(v, v);
}

static inline Vec3f v3_normalize(Vec3f v) {
    float l = sqrtf(v3_len_sq(v));
    if (l > 1e-12f) {
        float inv = 1.0f / l;
        return (Vec3f){v.x * inv, v.y * inv, v.z * inv};
    }
    return (Vec3f){0.0f, 0.0f, 1.0f};
}

static inline Vec3f v3_lerp(Vec3f a, Vec3f b, float t) {
    return (Vec3f){lerpf(a.x, b.x, t), lerpf(a.y, b.y, t), lerpf(a.z, b.z, t)};
}

static inline Vec3f v3_abs(Vec3f v) {
    return (Vec3f){fabsf(v.x), fabsf(v.y), fabsf(v.z)};
}

static inline Vec3f v3_clamp(Vec3f v, float lo, float hi) {
    return (Vec3f){clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}

static inline float v3_luminance(Vec3f rgb) {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

static inline Vec4f v4_mix(Vec4f a, Vec4f b, float t) {
    return (Vec4f){
        lerpf(a.x, b.x, t),
        lerpf(a.y, b.y, t),
        lerpf(a.z, b.z, t),
        lerpf(a.w, b.w, t)
    };
}

static inline Mat4f mat4_mul(const Mat4f* a, const Mat4f* b) {
    Mat4f out;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a->m[r * 4 + k] * b->m[k * 4 + c];
            }
            out.m[r * 4 + c] = sum;
        }
    }
    return out;
}

static inline Vec3f mat4_transform_vec(const Mat4f* m, Vec3f v) {
    return (Vec3f){
        m->m[0] * v.x + m->m[1] * v.y + m->m[2]  * v.z,
        m->m[4] * v.x + m->m[5] * v.y + m->m[6]  * v.z,
        m->m[8] * v.x + m->m[9] * v.y + m->m[10] * v.z
    };
}

/* Exact cofactor normal transform from src/render/scene.hpp:100-105 */
static inline Vec3f transform_normal(const Mat4f* m, Vec3f n) {
    Vec3f x = {m->m[0], m->m[4], m->m[8]};
    Vec3f y = {m->m[1], m->m[5], m->m[9]};
    Vec3f z = {m->m[2], m->m[6], m->m[10]};
    Vec3f c = v3_cross(y, z);
    Vec3f r = v3_add(v3_add(v3_scale(c, n.x), v3_scale(v3_cross(z, x), n.y)),
                     v3_scale(v3_cross(x, y), n.z));
    return v3_normalize(v3_dot(x, c) < 0.0f ? v3_neg(r) : r);
}

/* Exact Duff et al. 2017 ONB from include/sierra/math.hpp:237-245 */
static inline Basis3f basis_from_normal(Vec3f n) {
    Basis3f b;
    b.normal = v3_normalize(n);
    float sign = copysignf(1.0f, b.normal.z);
    float a = -1.0f / (sign + b.normal.z);
    float bb = b.normal.x * b.normal.y * a;
    b.tangent = (Vec3f){1.0f + sign * b.normal.x * b.normal.x * a, sign * bb, -sign * b.normal.x};
    b.bitangent = (Vec3f){bb, sign + b.normal.y * b.normal.y * a, -b.normal.y};
    return b;
}

/* Exact lattice & gradient noise from src/core/math.cpp:25-68 */
static inline uint32_t mix_u32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

static inline uint32_t lattice_u32(uint32_t x, uint32_t y, uint32_t z) {
    return mix_u32(x * 0x8da6b343u + y * 0xd8163841u + z * 0xcb1ab31fu + 0x976ab375u);
}

static inline float fade_f(float t) {
    return t * t * t * (t * (6.0f * t - 15.0f) + 10.0f);
}

static float grad_sample(uint32_t cx, uint32_t cy, uint32_t cz,
                         int dx, int dy, int dz, Vec3f f) {
    static const float dirs[12][3] = {
        { 1.0f,  1.0f,  0.0f}, { 1.0f, -1.0f,  0.0f}, {-1.0f,  1.0f,  0.0f}, {-1.0f, -1.0f,  0.0f},
        { 1.0f,  0.0f,  1.0f}, { 1.0f,  0.0f, -1.0f}, {-1.0f,  0.0f,  1.0f}, {-1.0f,  0.0f, -1.0f},
        { 0.0f,  1.0f,  1.0f}, { 0.0f,  1.0f, -1.0f}, { 0.0f, -1.0f,  1.0f}, { 0.0f, -1.0f, -1.0f}
    };
    uint32_t h = lattice_u32(cx + (uint32_t)dx, cy + (uint32_t)dy, cz + (uint32_t)dz);
    const float* d = dirs[h % 12u];
    return d[0] * (f.x - (float)dx) + d[1] * (f.y - (float)dy) + d[2] * (f.z - (float)dz);
}

static float gradient_noise(Vec3f p) {
    float bx = floorf(p.x), by = floorf(p.y), bz = floorf(p.z);
    uint32_t cx = (uint32_t)(int64_t)bx;
    uint32_t cy = (uint32_t)(int64_t)by;
    uint32_t cz = (uint32_t)(int64_t)bz;
    Vec3f f = {p.x - bx, p.y - by, p.z - bz};
    float u = fade_f(f.x), v = fade_f(f.y), w = fade_f(f.z);
    float p0 = lerpf(
        lerpf(grad_sample(cx, cy, cz, 0, 0, 0, f), grad_sample(cx, cy, cz, 1, 0, 0, f), u),
        lerpf(grad_sample(cx, cy, cz, 0, 1, 0, f), grad_sample(cx, cy, cz, 1, 1, 0, f), u), v);
    float p1 = lerpf(
        lerpf(grad_sample(cx, cy, cz, 0, 0, 1, f), grad_sample(cx, cy, cz, 1, 0, 1, f), u),
        lerpf(grad_sample(cx, cy, cz, 0, 1, 1, f), grad_sample(cx, cy, cz, 1, 1, 1, f), u), v);
    return lerpf(p0, p1, w);
}

static float fbm_noise(Vec3f p, int octaves) {
    const float lacunarity = 2.02f;
    const float gain = 0.5f;
    float sum = 0.0f, weight = 1.0f, total = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += weight * gradient_noise(p);
        total += fabsf(weight);
        weight *= gain;
        Vec3f rot = {
            (0.8f * p.y - 0.6f * p.z) * lacunarity + 13.7f,
            (0.6f * p.y + 0.8f * p.z) * lacunarity + 5.3f,
            p.x * lacunarity + 9.2f
        };
        p = rot;
    }
    return total > 0.0f ? sum / total : 0.0f;
}

static inline BsInstanceState combine_state(BsInstanceState base, const BsInstanceState* child) {
    if (child->instance_id) base.instance_id = child->instance_id;
    if (child->part_override) base.part_override = child->part_override;
    if (child->material_override) base.material_override = child->material_override;
    base.tint_scale[0] *= child->tint_scale[0];
    base.tint_scale[1] *= child->tint_scale[1];
    base.tint_scale[2] *= child->tint_scale[2];
    base.nir_scale *= child->nir_scale;
    base.weathering = saturatef(base.weathering + child->weathering);
    base.moisture = saturatef(base.moisture + child->moisture);
    base.scorch = saturatef(base.scorch + child->scorch);
    base.snow = saturatef(base.snow + child->snow);
    if (child->char_temp_k > base.char_temp_k) base.char_temp_k = child->char_temp_k;
    return base;
}

/* Exact wheel_tracks() from src/render/scene.hpp:35-41 */
static float wheel_tracks(Vec2f uv, Vec3f world, float depth) {
    if (uv.y < 0.5f || depth <= 0.0f || depth >= 0.14f) return 0.0f;
    float u = uv.x + 0.027f * gradient_noise(v3_scale(world, 0.37f));
    float d0 = fabsf(u - 0.46f);
    float d1 = fabsf(u - 0.74f);
    float dist = d0 < d1 ? d0 : d1;
    float grit = gradient_noise(v3_scale(world, 27.0f));
    return (1.0f - smoothstepf(0.034f, 0.086f, dist + 0.033f * grit))
           * smoothstepf(0.0f, 0.01f, depth) * (1.0f - smoothstepf(0.085f, 0.14f, depth));
}

/* Exact TerrainEventField::sample() from include/sierra/events.hpp:54-69 */
static bool event_field_in_bounds(const BsTerrainEventFieldDesc* f, Vec2f xy) {
    return f && f->rows >= 2 && f->cols >= 2 &&
           xy.x >= f->min_xy[0] && xy.x <= f->max_xy[0] &&
           xy.y >= f->min_xy[1] && xy.y <= f->max_xy[1];
}

static float event_field_sample(const BsTerrainEventFieldDesc* f, const float* grid, Vec2f xy) {
    if (!f || !grid || f->rows < 2 || f->cols < 2) return 0.0f;
    float dx = f->max_xy[0] - f->min_xy[0];
    float dy = f->max_xy[1] - f->min_xy[1];
    if (dx <= 1e-6f || dy <= 1e-6f) return 0.0f;
    float u = saturatef((xy.x - f->min_xy[0]) / dx) * (float)(f->cols - 1);
    float v = saturatef((f->max_xy[1] - xy.y) / dy) * (float)(f->rows - 1);
    int x0 = (int)u;
    int y0 = (int)v;
    if (x0 < 0) x0 = 0;
    if (x0 > f->cols - 1) x0 = f->cols - 1;
    if (y0 < 0) y0 = 0;
    if (y0 > f->rows - 1) y0 = f->rows - 1;
    int x1 = x0 + 1 < f->cols ? x0 + 1 : f->cols - 1;
    int y1 = y0 + 1 < f->rows ? y0 + 1 : f->rows - 1;
    float fx = u - (float)x0;
    float fy = v - (float)y0;
    float a = lerpf(grid[(size_t)y0 * (size_t)f->cols + (size_t)x0],
                    grid[(size_t)y0 * (size_t)f->cols + (size_t)x1], fx);
    float b = lerpf(grid[(size_t)y1 * (size_t)f->cols + (size_t)x0],
                    grid[(size_t)y1 * (size_t)f->cols + (size_t)x1], fx);
    return lerpf(a, b, fy);
}

/* ==========================================================================
 * Embree 4.4.0 Two-Level Runtime Structures (1:1 with src/render/scene.hpp)
 * ========================================================================== */
typedef struct BsEmbreeDevice {
    uint64_t  magic;
    RTCDevice handle;
} BsEmbreeDevice;

typedef struct BsPrimitive {
    const BsMeshDesc*              mesh;
    const BsCurveSetDesc*          curves;
    const BsTerrainEventFieldDesc* field;
} BsPrimitive;

typedef struct BsPrototypeScene BsPrototypeScene;
typedef struct BsSubScene BsSubScene;

typedef struct BsPlacement {
    const BsPrototypeScene* model;
    Mat4f                   xf;
    BsInstanceState         state;
    uint32_t                custom_mat_offset;
    uint32_t                custom_mat_count;
} BsPlacement;

struct BsSubScene {
    RTCScene     handle;
    BsPlacement* placements;
    uint32_t     num_placements;
};

struct BsPrototypeScene {
    RTCScene     handle;
    BsPrimitive* primitives;
    uint32_t     num_primitives;
    BsSubScene*  children; /* optional shared second-level BVH */
};

typedef struct BsEmbreeScene {
    uint64_t              magic;
    RTCDevice             device; /* retained */
    double                origin[3];
    bool                  visibility;

    BsMaterialMeta*       materials; /* copied for lock-free reads */
    uint32_t              material_count;
    uint32_t              scene_mat_count;
    BsSampleTextureFn     sample_texture_fn;
    const void*           scene_user_ptr;

    BsPrototypeScene*     protos;
    uint32_t              num_protos;
    BsSubScene            root;
    BsSubScene*           backdrop;
    uint64_t              shared_children;
} BsEmbreeScene;

/* Ray query context passed to Embree intersect/occluded/filter callbacks.
 * Holds inner hits for up to 8 packet lanes (indexed by ray.id). */
typedef struct BsQuery {
    struct RTCRayQueryContext context;
    struct RTCHit             inner[8];
    const BsSubScene*         scene;
    uint32_t*                 sil_ids;
    uint32_t                  sil_count;
    uint32_t                  sil_cap;
    uint32_t                  parent_id;
} BsQuery;

/* Global provider registered by libsierra_scene_bridge.so (or discovered via dlsym) */
static BsSceneGetDescFn g_scene_provider = NULL;

void bs_embree_register_scene_provider(BsSceneGetDescFn fn) {
    g_scene_provider = fn;
}

static BsSceneGetDescFn resolve_scene_provider(void) {
    if (g_scene_provider) return g_scene_provider;
    void* sym = dlsym(RTLD_DEFAULT, "bs_scene_get_desc");
    if (sym) {
        BsSceneGetDescFn fn = NULL;
        memcpy(&fn, &sym, sizeof(fn));
        g_scene_provider = fn;
        return fn;
    }
    return NULL;
}

/* ==========================================================================
 * Embree User-Geometry Callbacks (Two-Level Children Proxy + Silhouettes)
 * ========================================================================== */
static void proxy_bounds_fn(const struct RTCBoundsFunctionArguments* args) {
    rtcGetSceneBounds((RTCScene)args->geometryUserPtr, args->bounds_o);
}

static void silhouette_filter_fn(const struct RTCFilterFunctionNArguments* args) {
    BsQuery* q = (BsQuery*)args->context;
    uint32_t inst = args->context->instID[0];
    uint32_t id = q->scene->placements[inst].state.instance_id;
    if (!id) id = q->parent_id;
    if (id) {
        bool found = false;
        for (uint32_t i = 0; i < q->sil_count; ++i) {
            if (q->sil_ids[i] == id) {
                found = true;
                break;
            }
        }
        if (!found && q->sil_count < q->sil_cap) {
            q->sil_ids[q->sil_count++] = id;
        }
    }
    args->valid[0] = 0;
}

static void trace_silhouettes(const BsSubScene* scene, struct RTCRayHit* ray,
                              uint32_t* ids, uint32_t* io_count, uint32_t cap,
                              uint32_t parent_id) {
    BsQuery q;
    memset(&q, 0, sizeof(q));
    rtcInitRayQueryContext(&q.context);
    q.scene = scene;
    q.sil_ids = ids;
    q.sil_count = *io_count;
    q.sil_cap = cap;
    q.parent_id = parent_id;

    struct RTCIntersectArguments iargs;
    rtcInitIntersectArguments(&iargs);
    iargs.context = &q.context;
    iargs.flags = RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
    iargs.filter = silhouette_filter_fn;

    rtcIntersect1(scene->handle, ray, &iargs);
    *io_count = q.sil_count;
}

/* Supports BOTH N=1 (rtcIntersect1) AND N=4/8/16 packets (rtcIntersect8)! */
static void intersect_children_fn(const struct RTCIntersectFunctionNArguments* args) {
    BsQuery* q = (BsQuery*)args->context;
    const unsigned int N = args->N;

    if (N == 1u) {
        if (!args->valid[0]) return;
        struct RTCRayHit* outer = (struct RTCRayHit*)args->rayhit;
        if (q->sil_ids != NULL) {
            struct RTCRayHit inner;
            memset(&inner, 0, sizeof(inner));
            inner.ray = outer->ray;
            inner.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            const BsPlacement* parent = &q->scene->placements[args->context->instID[0]];
            trace_silhouettes(parent->model->children, &inner,
                              q->sil_ids, &q->sil_count, q->sil_cap,
                              parent->state.instance_id);
            return;
        }
        struct RTCRayHit inner;
        memset(&inner, 0, sizeof(inner));
        inner.ray = outer->ray;
        inner.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1((RTCScene)args->geometryUserPtr, &inner, NULL);
        if (inner.hit.geomID == RTC_INVALID_GEOMETRY_ID) return;
        unsigned int slot = outer->ray.id;
        if (slot >= 8u) slot = 0u;
        q->inner[slot] = inner.hit;
        outer->ray.tfar = inner.ray.tfar;
        outer->hit.geomID = args->geomID;
        outer->hit.instID[0] = args->context->instID[0];
        return;
    }

    /* Packet SoA layout (RTCRayHitN): ray fields 0..11 * N, hit fields 12..19 * N */
    float* rf = (float*)args->rayhit;
    unsigned int* ru = (unsigned int*)args->rayhit;
    for (unsigned int lane = 0; lane < N; ++lane) {
        if (!args->valid[lane]) continue;
        struct RTCRayHit inner;
        memset(&inner, 0, sizeof(inner));
        inner.ray.org_x = rf[0u * N + lane];
        inner.ray.org_y = rf[1u * N + lane];
        inner.ray.org_z = rf[2u * N + lane];
        inner.ray.tnear = rf[3u * N + lane];
        inner.ray.dir_x = rf[4u * N + lane];
        inner.ray.dir_y = rf[5u * N + lane];
        inner.ray.dir_z = rf[6u * N + lane];
        inner.ray.time  = rf[7u * N + lane];
        inner.ray.tfar  = rf[8u * N + lane];
        inner.ray.mask  = ru[9u * N + lane];
        inner.ray.id    = ru[10u * N + lane];
        inner.ray.flags = ru[11u * N + lane];
        inner.hit.geomID = RTC_INVALID_GEOMETRY_ID;

        rtcIntersect1((RTCScene)args->geometryUserPtr, &inner, NULL);
        if (inner.hit.geomID == RTC_INVALID_GEOMETRY_ID) continue;

        unsigned int slot = inner.ray.id;
        if (slot >= 8u) slot = lane < 8u ? lane : 0u;
        q->inner[slot] = inner.hit;
        rf[8u * N + lane] = inner.ray.tfar;
        ru[(12u + 6u) * N + lane] = args->geomID;
        ru[(12u + 7u) * N + lane] = args->context->instID[0];
    }
}

/* Native occlusion callback for two-level children proxy (supports N=1 and packets!) */
static void occluded_children_fn(const struct RTCOccludedFunctionNArguments* args) {
    const unsigned int N = args->N;
    if (N == 1u) {
        if (!args->valid[0]) return;
        struct RTCRay* outer = (struct RTCRay*)args->ray;
        struct RTCRay inner = *outer;
        rtcOccluded1((RTCScene)args->geometryUserPtr, &inner, NULL);
        if (inner.tfar < 0.0f) {
            outer->tfar = -INFINITY;
        }
        return;
    }

    float* rf = (float*)args->ray;
    unsigned int* ru = (unsigned int*)args->ray;
    for (unsigned int lane = 0; lane < N; ++lane) {
        if (!args->valid[lane]) continue;
        struct RTCRay inner;
        inner.org_x = rf[0u * N + lane];
        inner.org_y = rf[1u * N + lane];
        inner.org_z = rf[2u * N + lane];
        inner.tnear = rf[3u * N + lane];
        inner.dir_x = rf[4u * N + lane];
        inner.dir_y = rf[5u * N + lane];
        inner.dir_z = rf[6u * N + lane];
        inner.time  = rf[7u * N + lane];
        inner.tfar  = rf[8u * N + lane];
        inner.mask  = ru[9u * N + lane];
        inner.id    = ru[10u * N + lane];
        inner.flags = ru[11u * N + lane];
        rtcOccluded1((RTCScene)args->geometryUserPtr, &inner, NULL);
        if (inner.tfar < 0.0f) {
            rf[8u * N + lane] = -INFINITY;
        }
    }
}

/* ==========================================================================
 * Embree Device & Two-Level Scene Construction
 * ========================================================================== */
uint64_t bs_embree_device_new(void) {
    clear_error();
    RTCDevice rtc = rtcNewDevice(NULL);
    if (!rtc) {
        set_error("rtcNewDevice failed");
        return 0;
    }
    BsEmbreeDevice* dev = (BsEmbreeDevice*)calloc(1, sizeof(BsEmbreeDevice));
    if (!dev) {
        rtcReleaseDevice(rtc);
        set_error("Out of memory allocating BsEmbreeDevice");
        return 0;
    }
    dev->magic = BS_EMBREE_DEV_MAGIC;
    dev->handle = rtc;
    return (uint64_t)(uintptr_t)dev;
}

void bs_embree_device_free(uint64_t dev_h) {
    if (!dev_h) return;
    BsEmbreeDevice* dev = (BsEmbreeDevice*)(uintptr_t)dev_h;
    if (dev->magic != BS_EMBREE_DEV_MAGIC) return;
    dev->magic = 0;
    if (dev->handle) rtcReleaseDevice(dev->handle);
    free(dev);
}

static void free_subscene(BsSubScene* sub) {
    if (!sub) return;
    if (sub->handle) rtcReleaseScene(sub->handle);
    free(sub->placements);
    sub->handle = NULL;
    sub->placements = NULL;
    sub->num_placements = 0;
}

static bool init_subscene(RTCDevice dev, BsSubScene* sub, uint32_t capacity) {
    sub->handle = rtcNewScene(dev);
    if (!sub->handle) {
        set_error("rtcNewScene failed");
        return false;
    }
    rtcSetSceneFlags(sub->handle, RTC_SCENE_FLAG_ROBUST);
    sub->num_placements = 0;
    sub->placements = capacity > 0 ? (BsPlacement*)calloc(capacity, sizeof(BsPlacement)) : NULL;
    if (capacity > 0 && !sub->placements) {
        rtcReleaseScene(sub->handle);
        sub->handle = NULL;
        set_error("Out of memory allocating placements");
        return false;
    }
    return true;
}

static bool attach_instance(RTCDevice dev, BsSubScene* sub,
                            const BsPrototypeScene* model,
                            const Mat4f* xf,
                            const BsInstanceState* state,
                            uint32_t custom_mat_offset,
                            uint32_t custom_mat_count) {
    if (model->num_primitives == 0 && !model->children) return true;
    RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_INSTANCE);
    if (!g) {
        set_error("rtcNewGeometry(INSTANCE) failed");
        return false;
    }
    rtcSetGeometryInstancedScene(g, model->handle);
    rtcSetGeometryTransform(g, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, xf->m);
    rtcCommitGeometry(g);
    uint32_t idx = sub->num_placements++;
    rtcAttachGeometryByID(sub->handle, g, idx);
    rtcReleaseGeometry(g);

    BsPlacement* p = &sub->placements[idx];
    p->model = model;
    p->xf = *xf;
    p->state = *state;
    p->custom_mat_offset = custom_mat_offset;
    p->custom_mat_count = custom_mat_count;
    return true;
}

static void commit_subscene(BsSubScene* sub, bool visibility) {
    if (visibility) {
        rtcSetSceneFlags(sub->handle,
                         RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
    }
    rtcCommitScene(sub->handle);
}

static bool add_mesh_to_proto(RTCDevice dev, BsPrototypeScene* proto, const BsMeshDesc* m) {
    if (!m || m->vertex_count == 0 || m->tri_count == 0 || !m->positions || !m->indices) return true;
    for (uint64_t i = 0; i < m->tri_count * 3u; ++i) {
        if (m->indices[i] >= m->vertex_count) {
            set_error("Mesh triangle index out of bounds");
            return false;
        }
    }
    RTCGeometry g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    if (!g) {
        set_error("rtcNewGeometry(TRIANGLE) failed");
        return false;
    }
    /* Embree may read 16 bytes at the last vertex; pad float3 -> float4 stride */
    float* dst = (float*)rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0,
                                                 RTC_FORMAT_FLOAT3, 4u * sizeof(float),
                                                 (size_t)m->vertex_count);
    if (!dst) {
        rtcReleaseGeometry(g);
        set_error("rtcSetNewGeometryBuffer(VERTEX) failed");
        return false;
    }
    for (uint64_t i = 0; i < m->vertex_count; ++i) {
        dst[i * 4u + 0u] = m->positions[i * 3u + 0u];
        dst[i * 4u + 1u] = m->positions[i * 3u + 1u];
        dst[i * 4u + 2u] = m->positions[i * 3u + 2u];
        dst[i * 4u + 3u] = 0.0f;
    }
    rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                               m->indices, 0, 3u * sizeof(uint32_t), (size_t)m->tri_count);
    rtcCommitGeometry(g);
    uint32_t geom_id = proto->num_primitives++;
    rtcAttachGeometryByID(proto->handle, g, geom_id);
    rtcReleaseGeometry(g);

    proto->primitives[geom_id].mesh = m;
    proto->primitives[geom_id].curves = NULL;
    proto->primitives[geom_id].field = m->event_field;
    return true;
}

static bool add_curves_to_proto(RTCDevice dev, BsPrototypeScene* proto, const BsCurveSetDesc* c) {
    if (!c || c->vertex_count == 0 || c->segment_count == 0 || !c->vertices || !c->indices) return true;
    const bool flat = (c->curve_type == BS_CURVE_FLAT_LINEAR);
    const uint64_t min_verts = flat ? 2u : 4u;
    for (uint64_t i = 0; i < c->segment_count; ++i) {
        if ((uint64_t)c->indices[i] + min_verts > c->vertex_count) {
            set_error("CurveSet segment index out of bounds");
            return false;
        }
    }
    RTCGeometry g = rtcNewGeometry(dev, flat ? RTC_GEOMETRY_TYPE_FLAT_LINEAR_CURVE
                                             : RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE);
    if (!g) {
        set_error("rtcNewGeometry(CURVE) failed");
        return false;
    }
    /* Zero-copy shared curve buffers directly matching Embree FLOAT4 / UINT layout! */
    rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
                               c->vertices, 0, 4u * sizeof(float), (size_t)c->vertex_count);
    rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                               c->indices, 0, sizeof(uint32_t), (size_t)c->segment_count);
    rtcCommitGeometry(g);
    uint32_t geom_id = proto->num_primitives++;
    rtcAttachGeometryByID(proto->handle, g, geom_id);
    rtcReleaseGeometry(g);

    proto->primitives[geom_id].mesh = NULL;
    proto->primitives[geom_id].curves = c;
    proto->primitives[geom_id].field = c->event_field;
    return true;
}

static Mat4f rebase_world_xf(const double world_xf[16], const double origin[3]) {
    Mat4f r;
    for (int i = 0; i < 16; ++i) r.m[i] = (float)world_xf[i];
    r.m[3]  = (float)(world_xf[3]  - origin[0]);
    r.m[7]  = (float)(world_xf[7]  - origin[1]);
    r.m[11] = (float)(world_xf[11] - origin[2]);
    return r;
}

void bs_embree_scene_free(uint64_t scene_h) {
    if (!scene_h) return;
    BsEmbreeScene* s = (BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return;
    s->magic = 0;

    if (s->backdrop) {
        free_subscene(s->backdrop);
        free(s->backdrop);
    }
    free_subscene(&s->root);

    if (s->protos) {
        for (uint32_t i = 0; i < s->num_protos; ++i) {
            if (s->protos[i].children) {
                free_subscene(s->protos[i].children);
                free(s->protos[i].children);
            }
            if (s->protos[i].handle) rtcReleaseScene(s->protos[i].handle);
            free(s->protos[i].primitives);
        }
        free(s->protos);
    }
    free(s->materials);
    if (s->device) rtcReleaseDevice(s->device);
    free(s);
}

uint64_t bs_embree_scene_from_desc(
    uint64_t dev_h,
    const BsSceneDesc* desc,
    const double* anchor_xyz,
    int32_t enable_visibility_filter)
{
    clear_error();
    if (!desc) {
        set_error("bs_embree_scene_from_desc: desc is NULL");
        return 0;
    }

    RTCDevice rtc_dev = NULL;
    if (dev_h != 0) {
        BsEmbreeDevice* d = (BsEmbreeDevice*)(uintptr_t)dev_h;
        if (d->magic != BS_EMBREE_DEV_MAGIC || !d->handle) {
            set_error("bs_embree_scene_from_desc: invalid Embree device handle");
            return 0;
        }
        rtc_dev = d->handle;
        rtcRetainDevice(rtc_dev);
    } else {
        rtc_dev = rtcNewDevice(NULL);
        if (!rtc_dev) {
            set_error("bs_embree_scene_from_desc: rtcNewDevice failed");
            return 0;
        }
    }

    BsEmbreeScene* s = (BsEmbreeScene*)calloc(1, sizeof(BsEmbreeScene));
    if (!s) {
        rtcReleaseDevice(rtc_dev);
        set_error("Out of memory allocating BsEmbreeScene");
        return 0;
    }
    s->magic = BS_EMBREE_SCENE_MAGIC;
    s->device = rtc_dev;
    s->origin[0] = anchor_xyz ? anchor_xyz[0] : 0.0;
    s->origin[1] = anchor_xyz ? anchor_xyz[1] : 0.0;
    s->origin[2] = anchor_xyz ? anchor_xyz[2] : 0.0;
    s->visibility = (enable_visibility_filter != 0);
    s->material_count = desc->material_count;
    s->scene_mat_count = desc->scene_mat_count;
    s->sample_texture_fn = desc->sample_texture_fn;
    s->scene_user_ptr = desc->scene_user_ptr;

    if (desc->material_count > 0 && desc->materials) {
        s->materials = (BsMaterialMeta*)malloc((size_t)desc->material_count * sizeof(BsMaterialMeta));
        if (!s->materials) {
            set_error("Out of memory copying material metadata");
            bs_embree_scene_free((uint64_t)(uintptr_t)s);
            return 0;
        }
        memcpy(s->materials, desc->materials, (size_t)desc->material_count * sizeof(BsMaterialMeta));
    }

    s->num_protos = desc->prototype_count;
    if (s->num_protos > 0) {
        s->protos = (BsPrototypeScene*)calloc(s->num_protos, sizeof(BsPrototypeScene));
        if (!s->protos) {
            set_error("Out of memory allocating prototypes");
            bs_embree_scene_free((uint64_t)(uintptr_t)s);
            return 0;
        }
    }

    /* Pass 1: Build leaf prototypes (child_count == 0) first so parents can reference them */
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t pi = 0; pi < s->num_protos; ++pi) {
            const BsProtoDesc* pd = &desc->prototypes[pi];
            bool has_children = (pd->child_count > 0);
            if ((pass == 0 && has_children) || (pass == 1 && !has_children)) continue;

            BsPrototypeScene* ps = &s->protos[pi];
            ps->handle = rtcNewScene(rtc_dev);
            if (!ps->handle) {
                set_error("rtcNewScene(prototype) failed");
                bs_embree_scene_free((uint64_t)(uintptr_t)s);
                return 0;
            }
            rtcSetSceneFlags(ps->handle, RTC_SCENE_FLAG_ROBUST);

            uint32_t max_prims = pd->mesh_count + pd->curve_count;
            if (max_prims > 0) {
                ps->primitives = (BsPrimitive*)calloc(max_prims, sizeof(BsPrimitive));
                if (!ps->primitives) {
                    set_error("Out of memory allocating prototype primitives");
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
            }
            for (uint32_t mi = 0; mi < pd->mesh_count; ++mi) {
                if (pd->mesh_start + mi >= desc->mesh_count) {
                    set_error("Prototype mesh index out of bounds");
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
                if (!add_mesh_to_proto(rtc_dev, ps, &desc->meshes[pd->mesh_start + mi])) {
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
            }
            for (uint32_t ci = 0; ci < pd->curve_count; ++ci) {
                if (pd->curve_start + ci >= desc->curve_count) {
                    set_error("Prototype curve index out of bounds");
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
                if (!add_curves_to_proto(rtc_dev, ps, &desc->curves[pd->curve_start + ci])) {
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
            }

            if (has_children) {
                BsSubScene* children = (BsSubScene*)calloc(1, sizeof(BsSubScene));
                if (!children || !init_subscene(rtc_dev, children, pd->child_count)) {
                    free(children);
                    bs_embree_scene_free((uint64_t)(uintptr_t)s);
                    return 0;
                }
                for (uint32_t ki = 0; ki < pd->child_count; ++ki) {
                    if (pd->child_start + ki >= desc->child_placement_count) {
                        free_subscene(children);
                        free(children);
                        set_error("Child placement index out of bounds");
                        bs_embree_scene_free((uint64_t)(uintptr_t)s);
                        return 0;
                    }
                    const BsChildPlacement* cp = &desc->child_placements[pd->child_start + ki];
                    if (cp->proto_idx >= s->num_protos || desc->prototypes[cp->proto_idx].child_count > 0) {
                        free_subscene(children);
                        free(children);
                        set_error("Invalid nested child prototype reference");
                        bs_embree_scene_free((uint64_t)(uintptr_t)s);
                        return 0;
                    }
                    Mat4f cxf;
                    memcpy(cxf.m, cp->xf, sizeof(cxf.m));
                    if (!attach_instance(rtc_dev, children, &s->protos[cp->proto_idx], &cxf,
                                         &cp->state, 0, 0)) {
                        free_subscene(children);
                        free(children);
                        bs_embree_scene_free((uint64_t)(uintptr_t)s);
                        return 0;
                    }
                }
                if (children->num_placements > 0) {
                    commit_subscene(children, s->visibility);
                    RTCGeometry proxy = rtcNewGeometry(rtc_dev, RTC_GEOMETRY_TYPE_USER);
                    if (!proxy) {
                        free_subscene(children);
                        free(children);
                        set_error("rtcNewGeometry(USER proxy) failed");
                        bs_embree_scene_free((uint64_t)(uintptr_t)s);
                        return 0;
                    }
                    rtcSetGeometryUserPrimitiveCount(proxy, 1);
                    rtcSetGeometryUserData(proxy, children->handle);
                    rtcSetGeometryBoundsFunction(proxy, proxy_bounds_fn, NULL);
                    rtcSetGeometryIntersectFunction(proxy, intersect_children_fn);
                    rtcSetGeometryOccludedFunction(proxy, occluded_children_fn);
                    rtcCommitGeometry(proxy);
                    /* Proxy always lives at geomID == ps->num_primitives (matching scene.hpp:374 & 495) */
                    rtcAttachGeometryByID(ps->handle, proxy, ps->num_primitives);
                    rtcReleaseGeometry(proxy);
                    ps->children = children;
                    s->shared_children += children->num_placements;
                } else {
                    free_subscene(children);
                    free(children);
                }
            }

            if (s->visibility) {
                rtcSetSceneFlags(ps->handle,
                                 RTC_SCENE_FLAG_ROBUST | RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
            }
            rtcCommitScene(ps->handle);
        }
    }

    /* Root scene */
    if (!init_subscene(rtc_dev, &s->root, desc->root_placement_count)) {
        bs_embree_scene_free((uint64_t)(uintptr_t)s);
        return 0;
    }
    for (uint32_t i = 0; i < desc->root_placement_count; ++i) {
        const BsRootPlacement* rp = &desc->root_placements[i];
        if (rp->proto_idx >= s->num_protos) {
            set_error("Root placement proto_idx out of bounds");
            bs_embree_scene_free((uint64_t)(uintptr_t)s);
            return 0;
        }
        Mat4f xf = rebase_world_xf(rp->world_xf, s->origin);
        if (!attach_instance(rtc_dev, &s->root, &s->protos[rp->proto_idx], &xf,
                             &rp->state, rp->custom_mat_offset, rp->custom_mat_count)) {
            bs_embree_scene_free((uint64_t)(uintptr_t)s);
            return 0;
        }
    }
    commit_subscene(&s->root, s->visibility);

    /* Optional backdrop scene (kept separate so bounds/counts/silhouettes never see it) */
    if (desc->backdrop_placement_count > 0 && desc->backdrop_placements) {
        s->backdrop = (BsSubScene*)calloc(1, sizeof(BsSubScene));
        if (!s->backdrop || !init_subscene(rtc_dev, s->backdrop, desc->backdrop_placement_count)) {
            bs_embree_scene_free((uint64_t)(uintptr_t)s);
            return 0;
        }
        for (uint32_t i = 0; i < desc->backdrop_placement_count; ++i) {
            const BsRootPlacement* rp = &desc->backdrop_placements[i];
            if (rp->proto_idx >= s->num_protos) {
                set_error("Backdrop placement proto_idx out of bounds");
                bs_embree_scene_free((uint64_t)(uintptr_t)s);
                return 0;
            }
            Mat4f xf = rebase_world_xf(rp->world_xf, s->origin);
            if (!attach_instance(rtc_dev, s->backdrop, &s->protos[rp->proto_idx], &xf,
                                 &rp->state, rp->custom_mat_offset, rp->custom_mat_count)) {
                bs_embree_scene_free((uint64_t)(uintptr_t)s);
                return 0;
            }
        }
        commit_subscene(s->backdrop, false);
    }

    enum RTCError err = rtcGetDeviceError(rtc_dev);
    if (err != RTC_ERROR_NONE) {
        set_error("Embree scene build failed with RTCError %d", (int)err);
        bs_embree_scene_free((uint64_t)(uintptr_t)s);
        return 0;
    }

    return (uint64_t)(uintptr_t)s;
}

uint64_t bs_embree_scene_from_sierra_handle(
    uint64_t dev,
    uint64_t sierra_scene_handle,
    const double* anchor_xyz,
    int32_t enable_visibility_filter)
{
    clear_error();
    if (!sierra_scene_handle) {
        set_error("bs_embree_scene_from_sierra_handle: handle is 0");
        return 0;
    }
    BsSceneGetDescFn get_desc = resolve_scene_provider();
    if (!get_desc) {
        set_error("bs_embree_scene_from_sierra_handle: libsierra_scene_bridge.so not loaded / registered");
        return 0;
    }
    BsSceneDesc desc;
    memset(&desc, 0, sizeof(desc));
    if (get_desc(sierra_scene_handle, &desc) != 0) {
        set_error("bs_embree_scene_from_sierra_handle: bs_scene_get_desc failed for handle %llu",
                  (unsigned long long)sierra_scene_handle);
        return 0;
    }
    return bs_embree_scene_from_desc(dev, &desc, anchor_xyz, enable_visibility_filter);
}

static void get_subscene_bounds(const BsSubScene* sub, float* out_min3, float* out_max3) {
    if (!sub || sub->num_placements == 0 || !sub->handle) {
        if (out_min3) { out_min3[0] = out_min3[1] = out_min3[2] = 0.0f; }
        if (out_max3) { out_max3[0] = out_max3[1] = out_max3[2] = 0.0f; }
        return;
    }
    struct RTCBounds b;
    rtcGetSceneBounds(sub->handle, &b);
    if (out_min3) {
        out_min3[0] = b.lower_x;
        out_min3[1] = b.lower_y;
        out_min3[2] = b.lower_z;
    }
    if (out_max3) {
        out_max3[0] = b.upper_x;
        out_max3[1] = b.upper_y;
        out_max3[2] = b.upper_z;
    }
}

void bs_embree_scene_bounds(uint64_t scene_h, float* out_min3, float* out_max3) {
    if (!scene_h) {
        get_subscene_bounds(NULL, out_min3, out_max3);
        return;
    }
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) {
        get_subscene_bounds(NULL, out_min3, out_max3);
        return;
    }
    get_subscene_bounds(&s->root, out_min3, out_max3);
}

void bs_embree_scene_backdrop_bounds(uint64_t scene_h, float* out_min3, float* out_max3) {
    if (!scene_h) {
        get_subscene_bounds(NULL, out_min3, out_max3);
        return;
    }
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) {
        get_subscene_bounds(NULL, out_min3, out_max3);
        return;
    }
    get_subscene_bounds(s->backdrop, out_min3, out_max3);
}

void bs_embree_scene_counts(
    uint64_t scene_h,
    uint64_t* out_root_instances,
    uint64_t* out_child_instances)
{
    if (!scene_h) {
        if (out_root_instances) *out_root_instances = 0;
        if (out_child_instances) *out_child_instances = 0;
        return;
    }
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) {
        if (out_root_instances) *out_root_instances = 0;
        if (out_child_instances) *out_child_instances = 0;
        return;
    }
    if (out_root_instances) *out_root_instances = s->root.num_placements;
    if (out_child_instances) *out_child_instances = s->shared_children;
}

/* ==========================================================================
 * Exact Hit Interpolation (1:1 port of src/render/scene.hpp:205-607)
 * ========================================================================== */
typedef struct BsInterpolants {
    Vec3f    local;
    Vec3f    normal;
    Vec3f    tangent;
    Vec2f    uv;
    float    attrs[8]; /* default: ao=1, height_above_ground=1, sky_exposure=1 */
    uint32_t material;
    uint32_t part;
} BsInterpolants;

typedef struct BsGroundEdge {
    uint32_t material;
    float    weight;
} BsGroundEdge;

static inline BsInterpolants default_interpolants(void) {
    BsInterpolants s;
    memset(&s, 0, sizeof(s));
    s.attrs[1] = 1.0f; /* ao */
    s.attrs[2] = 1.0f; /* height_above_ground */
    s.attrs[3] = 1.0f; /* sky_exposure */
    return s;
}

static inline uint32_t resolve_global_mat(
    const BsEmbreeScene* s,
    uint32_t local_id,
    uint32_t custom_offset,
    uint32_t custom_count)
{
    if (custom_count > 0 && local_id >= BS_BUILTIN_MATERIAL_COUNT &&
        (local_id - BS_BUILTIN_MATERIAL_COUNT) < custom_count) {
        uint32_t idx = custom_offset + (local_id - BS_BUILTIN_MATERIAL_COUNT);
        return idx < s->material_count ? idx : 0u;
    }
    return local_id < s->scene_mat_count ? local_id : 0u;
}

static void terrain_coverage(const BsTerrainRasterDesc* r, float x, float y, float weights[15]) {
    memset(weights, 0, 15u * sizeof(float));
    x = clampf(x, 0.0f, (float)(r->landcover_cols - 1));
    y = clampf(y, 0.0f, (float)(r->landcover_rows - 1));
    int i = (int)x;
    int j = (int)y;
    int k = i + 1 < r->landcover_cols ? i + 1 : r->landcover_cols - 1;
    int l = j + 1 < r->landcover_rows ? j + 1 : r->landcover_rows - 1;
    float fx = x - (float)i;
    float fy = y - (float)j;
    uint8_t c00 = r->landcover[(size_t)j * (size_t)r->landcover_cols + (size_t)i];
    uint8_t c10 = r->landcover[(size_t)j * (size_t)r->landcover_cols + (size_t)k];
    uint8_t c01 = r->landcover[(size_t)l * (size_t)r->landcover_cols + (size_t)i];
    uint8_t c11 = r->landcover[(size_t)l * (size_t)r->landcover_cols + (size_t)k];
    if (c00 < 15u) weights[c00] += (1.0f - fx) * (1.0f - fy);
    if (c10 < 15u) weights[c10] += fx * (1.0f - fy);
    if (c01 < 15u) weights[c01] += (1.0f - fx) * fy;
    if (c11 < 15u) weights[c11] += fx * fy;
}

/* Exact 1:1 port of sample_terrain() from src/render/scene.hpp:205-296 */
static Vec4f sample_terrain(const BsTerrainRasterDesc* r, Vec3f world,
                            BsInterpolants* s, float blend,
                            BsGroundEdge* edge, bool relief)
{
    float u = saturatef((world.x - r->min_xy[0]) / (r->max_xy[0] - r->min_xy[0]));
    float v = saturatef((r->max_xy[1] - world.y) / (r->max_xy[1] - r->min_xy[1]));
    uint32_t part = 0;
    float free_f = 1.0f;

    if (r->landcover && r->landcover_rows > 0 && r->landcover_cols > 0) {
        float x = u * (float)(r->landcover_cols - 1);
        float y = v * (float)(r->landcover_rows - 1);
        float w[15];
        terrain_coverage(r, x, y, w);
        float hard = w[4] + w[5] + w[14];
        if (hard >= 0.5f) {
            part = w[4] > w[5] ? 4u : 5u;
            if (w[14] > w[part]) part = 14u;
        }
        free_f = 1.0f - smoothstepf(0.08f, 0.5f, hard);
        if (!part) {
            float max_nat = w[0];
            if (w[1] > max_nat) max_nat = w[1];
            if (w[2] > max_nat) max_nat = w[2];
            if (w[3] > max_nat) max_nat = w[3];
            if (max_nat < 1.0f) {
                Vec3f q = {world.x, world.y, 0.0f};
                float ox = 0.53f * fbm_noise(v3_add(v3_scale(q, 2.1f), (Vec3f){7.0f, 7.0f, 7.0f}), 3)
                         + 0.15f * gradient_noise(v3_add(v3_scale(q, 37.0f), (Vec3f){7.0f, 7.0f, 7.0f}));
                float oy = 0.53f * fbm_noise(v3_add(v3_scale(q, 2.1f), (Vec3f){23.0f, 23.0f, 23.0f}), 3)
                         + 0.15f * gradient_noise(v3_add(v3_scale(q, 37.0f), (Vec3f){23.0f, 23.0f, 23.0f}));
                if (relief) {
                    float span_x = r->max_xy[0] - r->min_xy[0];
                    float span_y = r->max_xy[1] - r->min_xy[1];
                    float cell_x = span_x / (float)(r->landcover_cols - 1);
                    float cell_y = span_y / (float)(r->landcover_rows - 1);
                    float dx = 0.15f * gradient_noise(v3_add(v3_scale(q, 2.5f), (Vec3f){41.0f, 41.0f, 41.0f}))
                             + 0.06f * gradient_noise(v3_add(v3_scale(q, 8.3f), (Vec3f){41.0f, 41.0f, 41.0f}))
                             + 0.02f * gradient_noise(v3_add(v3_scale(q, 33.0f), (Vec3f){41.0f, 41.0f, 41.0f}));
                    float dy = 0.15f * gradient_noise(v3_add(v3_scale(q, 2.5f), (Vec3f){59.0f, 59.0f, 59.0f}))
                             + 0.06f * gradient_noise(v3_add(v3_scale(q, 8.3f), (Vec3f){59.0f, 59.0f, 59.0f}))
                             + 0.02f * gradient_noise(v3_add(v3_scale(q, 33.0f), (Vec3f){59.0f, 59.0f, 59.0f}));
                    ox += clampf(dx / cell_x, -0.2f, 0.2f);
                    oy += clampf(dy / cell_y, -0.2f, 0.2f);
                }
                terrain_coverage(r, x + free_f * ox, y + free_f * oy, w);
            }
            uint32_t next = 0;
            for (uint32_t id = 1; id <= 3; ++id) {
                if (w[id] > w[part]) {
                    next = part;
                    part = id;
                } else if (next == part || w[id] > w[next]) {
                    next = id;
                }
            }
            if (part && next && w[next] > 0.0f) {
                float lead = w[part] - w[next];
                float width = 0.48f;
                if (relief) {
                    Vec3f q = {world.x, world.y, 0.0f};
                    float relative = 0.42f * gradient_noise(v3_add(v3_scale(q, 6.7f), (Vec3f){5.0f, 5.0f, 5.0f}))
                                   + 0.34f * gradient_noise(v3_add(v3_scale(q, 19.0f), (Vec3f){9.0f, 9.0f, 9.0f}))
                                   + 0.24f * gradient_noise(v3_scale(q, 57.0f));
                    lead += free_f * (part < next ? relative : -relative);
                    width = 0.11f;
                    if (lead < 0.0f) {
                        uint32_t tmp = part;
                        part = next;
                        next = tmp;
                        lead = -lead;
                    }
                }
                edge->material = r->materials[next];
                edge->weight = 0.5f * (1.0f - smoothstepf(0.0f, width, lead));
            }
        }
    }

    Vec4f albedo = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r->albedo_rgbnir && r->albedo_rows > 0 && r->albedo_cols > 0 && blend > 0.0f) {
        double x = (double)u * (double)(r->albedo_cols - 1);
        double y = (double)v * (double)(r->albedo_rows - 1);
        if (relief && part <= 3u && s->part <= 3u && free_f > 0.0f) {
            Vec3f q = {world.x, world.y, 0.0f};
            float jx = free_f * (0.42f * gradient_noise(v3_add(v3_scale(q, 2.3f), (Vec3f){71.0f, 71.0f, 71.0f}))
                               + 0.34f * gradient_noise(v3_add(v3_scale(q, 7.9f), (Vec3f){71.0f, 71.0f, 71.0f}))
                               + 0.26f * gradient_noise(v3_add(v3_scale(q, 29.0f), (Vec3f){71.0f, 71.0f, 71.0f})));
            float jy = free_f * (0.42f * gradient_noise(v3_add(v3_scale(q, 2.3f), (Vec3f){83.0f, 83.0f, 83.0f}))
                               + 0.34f * gradient_noise(v3_add(v3_scale(q, 7.9f), (Vec3f){83.0f, 83.0f, 83.0f}))
                               + 0.26f * gradient_noise(v3_add(v3_scale(q, 29.0f), (Vec3f){83.0f, 83.0f, 83.0f})));
            double max_x = (double)(r->albedo_cols - 1);
            double max_y = (double)(r->albedo_rows - 1);
            x += (double)jx;
            y += (double)jy;
            if (x < 0.0) x = 0.0;
            if (x > max_x) x = max_x;
            if (y < 0.0) y = 0.0;
            if (y > max_y) y = max_y;
        }
        int x0 = (int)x;
        int x1 = x0 + 1 < r->albedo_cols ? x0 + 1 : r->albedo_cols - 1;
        int y0 = (int)y;
        int y1 = y0 + 1 < r->albedo_rows ? y0 + 1 : r->albedo_rows - 1;
        float fx = (float)(x - (double)x0);
        float fy = (float)(y - (double)y0);
        const float* p0 = r->albedo_rgbnir + ((size_t)y0 * (size_t)r->albedo_cols) * 4u;
        const float* p1 = r->albedo_rgbnir + ((size_t)y1 * (size_t)r->albedo_cols) * 4u;
        Vec4f a00 = {p0[x0 * 4 + 0], p0[x0 * 4 + 1], p0[x0 * 4 + 2], p0[x0 * 4 + 3]};
        Vec4f a10 = {p0[x1 * 4 + 0], p0[x1 * 4 + 1], p0[x1 * 4 + 2], p0[x1 * 4 + 3]};
        Vec4f a01 = {p1[x0 * 4 + 0], p1[x0 * 4 + 1], p1[x0 * 4 + 2], p1[x0 * 4 + 3]};
        Vec4f a11 = {p1[x1 * 4 + 0], p1[x1 * 4 + 1], p1[x1 * 4 + 2], p1[x1 * 4 + 3]};
        albedo = v4_mix(v4_mix(a00, a10, fx), v4_mix(a01, a11, fx), fy);
        if (!part && s->part == 1u && albedo.w - albedo.x > 0.36f * (albedo.w + albedo.x)) {
            part = 3u;
        }
    }

    if (part && part < 15u) {
        s->part = part;
        s->material = r->materials[part];
    }

    if (r->moisture && r->moisture_rows > 0 && r->moisture_cols > 0) {
        float x = u * (float)(r->moisture_cols - 1);
        float y = v * (float)(r->moisture_rows - 1);
        int x0 = (int)x;
        int x1 = x0 + 1 < r->moisture_cols ? x0 + 1 : r->moisture_cols - 1;
        int y0 = (int)y;
        int y1 = y0 + 1 < r->moisture_rows ? y0 + 1 : r->moisture_rows - 1;
        float fx = x - (float)x0;
        float fy = y - (float)y0;
        const float* p0 = r->moisture + (size_t)y0 * (size_t)r->moisture_cols;
        const float* p1 = r->moisture + (size_t)y1 * (size_t)r->moisture_cols;
        float m = lerpf(lerpf(p0[x0], p0[x1], fx), lerpf(p1[x0], p1[x1], fx), fy);
        if (m > s->attrs[5]) s->attrs[5] = m;
    }

    return albedo;
}

static BsInterpolants interp_triangle(const BsMeshDesc* m, const struct RTCHit* h,
                                      const Mat4f* xf, Vec3f ng)
{
    const uint32_t f = h->primID;
    const uint32_t i0 = m->indices[3ull * f + 0u];
    const uint32_t i1 = m->indices[3ull * f + 1u];
    const uint32_t i2 = m->indices[3ull * f + 2u];
    const float a = 1.0f - h->u - h->v;
    const float b = h->u;
    const float c = h->v;

    BsInterpolants s = default_interpolants();
    s.material = m->face_materials ? m->face_materials[f] : m->default_material;
    s.part = m->face_parts ? (uint32_t)m->face_parts[f] : (uint32_t)m->default_part;

    s.local.x = m->positions[i0 * 3u + 0u] * a + m->positions[i1 * 3u + 0u] * b + m->positions[i2 * 3u + 0u] * c;
    s.local.y = m->positions[i0 * 3u + 1u] * a + m->positions[i1 * 3u + 1u] * b + m->positions[i2 * 3u + 1u] * c;
    s.local.z = m->positions[i0 * 3u + 2u] * a + m->positions[i1 * 3u + 2u] * b + m->positions[i2 * 3u + 2u] * c;

    s.normal = ng;
    if (m->normals) {
        Vec3f n = {
            m->normals[i0 * 3u + 0u] * a + m->normals[i1 * 3u + 0u] * b + m->normals[i2 * 3u + 0u] * c,
            m->normals[i0 * 3u + 1u] * a + m->normals[i1 * 3u + 1u] * b + m->normals[i2 * 3u + 1u] * c,
            m->normals[i0 * 3u + 2u] * a + m->normals[i1 * 3u + 2u] * b + m->normals[i2 * 3u + 2u] * c
        };
        if (v3_len_sq(n) > 1e-12f) s.normal = transform_normal(xf, n);
    }
    if (m->tangents) {
        Vec3f t = {
            m->tangents[i0 * 3u + 0u] * a + m->tangents[i1 * 3u + 0u] * b + m->tangents[i2 * 3u + 0u] * c,
            m->tangents[i0 * 3u + 1u] * a + m->tangents[i1 * 3u + 1u] * b + m->tangents[i2 * 3u + 1u] * c,
            m->tangents[i0 * 3u + 2u] * a + m->tangents[i1 * 3u + 2u] * b + m->tangents[i2 * 3u + 2u] * c
        };
        s.tangent = mat4_transform_vec(xf, t);
    }
    if (m->uvs) {
        s.uv.x = m->uvs[i0 * 2u + 0u] * a + m->uvs[i1 * 2u + 0u] * b + m->uvs[i2 * 2u + 0u] * c;
        s.uv.y = m->uvs[i0 * 2u + 1u] * a + m->uvs[i1 * 2u + 1u] * b + m->uvs[i2 * 2u + 1u] * c;
    }
    if (m->attrs) {
        const float* a0 = m->attrs + (size_t)i0 * 8u;
        const float* a1 = m->attrs + (size_t)i1 * 8u;
        const float* a2 = m->attrs + (size_t)i2 * 8u;
        for (int k = 0; k < 8; ++k) {
            s.attrs[k] = a0[k] * a + a1[k] * b + a2[k] * c;
        }
    }
    return s;
}

static BsInterpolants interp_curve(const BsCurveSetDesc* set, const struct RTCHit* h,
                                   const Mat4f* xf, Vec3f view, Vec3f* io_ng)
{
    const bool ribbon = (set->curve_type == BS_CURVE_FLAT_LINEAR);
    const float u = saturatef(h->u);
    const float v = 1.0f - u;
    float w[4] = {v, u, 0.0f, 0.0f};
    float dw[4] = {-1.0f, 1.0f, 0.0f, 0.0f};
    if (!ribbon) {
        w[0] = v * v * v / 6.0f;
        w[1] = (4.0f - 6.0f * u * u + 3.0f * u * u * u) / 6.0f;
        w[2] = (4.0f - 6.0f * v * v + 3.0f * v * v * v) / 6.0f;
        w[3] = u * u * u / 6.0f;
        dw[0] = -0.5f * v * v;
        dw[1] = 1.5f * u * u - 2.0f * u;
        dw[2] = 2.0f * v - 1.5f * v * v;
        dw[3] = 0.5f * u * u;
    }

    BsInterpolants s = default_interpolants();
    s.material = set->material;
    s.part = (uint32_t)set->part;
    float radius = 0.0f;
    const uint32_t base_idx = set->indices[h->primID];
    const uint32_t n_ctrl = ribbon ? 2u : 4u;
    for (uint32_t j = 0; j < n_ctrl; ++j) {
        const uint32_t idx = base_idx + j;
        const float* p = set->vertices + (size_t)idx * 4u;
        s.local.x += p[0] * w[j];
        s.local.y += p[1] * w[j];
        s.local.z += p[2] * w[j];
        s.tangent.x += p[0] * dw[j];
        s.tangent.y += p[1] * dw[j];
        s.tangent.z += p[2] * dw[j];
        radius += p[3] * w[j];
        if (set->vertex_tints) s.attrs[6] += set->vertex_tints[idx] * w[j];
        if (set->vertex_v) s.uv.y += set->vertex_v[idx] * w[j];
    }
    if (!set->vertex_v) s.uv.y = u;

    Vec3f radial = v3_normalize((Vec3f){h->Ng_x, h->Ng_y, h->Ng_z});
    if (ribbon) {
        Vec3f x = {xf->m[0], xf->m[4], xf->m[8]};
        Vec3f y = {xf->m[1], xf->m[5], xf->m[9]};
        Vec3f z = {xf->m[2], xf->m[6], xf->m[10]};
        Vec3f local_view = {
            v3_dot(v3_cross(y, z), view),
            v3_dot(v3_cross(z, x), view),
            v3_dot(v3_cross(x, y), view)
        };
        if (v3_dot(v3_cross(x, y), z) < 0.0f) local_view = v3_neg(local_view);
        Vec3f side = v3_normalize(v3_cross(s.tangent, local_view));
        *io_ng = transform_normal(xf, v3_cross(side, s.tangent));
        s.local = v3_add(s.local, v3_scale(side, h->v * radius));
        s.uv.x = 0.5f * (h->v + 1.0f);
    } else {
        Basis3f frame = basis_from_normal(s.tangent);
        s.uv.x = atan2f(v3_dot(radial, frame.bitangent), v3_dot(radial, frame.tangent)) / BS_TWO_PI + 0.5f;
        s.local = v3_add(s.local, v3_scale(radial, radius));
    }
    s.tangent = mat4_transform_vec(xf, s.tangent);
    s.normal = *io_ng;
    if (ribbon && v3_len_sq(s.local) > 1e-8f) {
        Vec3f dome = v3_normalize(v3_add(mat4_transform_vec(xf, s.local), (Vec3f){0.0f, 0.0f, 0.35f}));
        if (v3_dot(dome, *io_ng) > -0.3f) {
            s.normal = v3_normalize(v3_add(*io_ng, v3_scale(dome, 0.42f)));
        }
    }
    s.attrs[2] = s.local.z; /* height_above_ground */
    return s;
}

static void populate_hit(
    const BsEmbreeScene* s,
    const BsSubScene* hit_scene,
    Vec3f start,
    Vec3f dir,
    float tfar,
    struct RTCHit h,
    const struct RTCHit* inner_hit,
    BsEmbreeHit* out)
{
    memset(out, 0, sizeof(*out));
    out->hit = 1u;

    BsPlacement p = hit_scene->placements[h.instID[0]];
    if (h.geomID == p.model->num_primitives) {
        const BsPlacement* child = &p.model->children->placements[inner_hit->instID[0]];
        p.model = child->model;
        p.xf = mat4_mul(&p.xf, &child->xf);
        p.state = combine_state(p.state, &child->state);
        h = *inner_hit;
    }

    const BsPrimitive* prim = &p.model->primitives[h.geomID];
    out->distance = tfar;
    Vec3f hit_pos = v3_add(start, v3_scale(dir, tfar));
    Vec3f ng = transform_normal(&p.xf, (Vec3f){h.Ng_x, h.Ng_y, h.Ng_z});

    BsInterpolants interp = prim->mesh
        ? interp_triangle(prim->mesh, &h, &p.xf, ng)
        : interp_curve(prim->curves, &h, &p.xf, v3_neg(dir), &ng);

    bool inside = v3_dot(ng, dir) > 0.0f;
    Vec3f geom_n = inside ? v3_neg(ng) : ng;

    Vec3f translation = {p.xf.m[3], p.xf.m[7], p.xf.m[11]};
    Vec3f mag = v3_add(v3_abs(hit_pos), v3_abs(translation));
    float offset = 2e-6f;
    float bound_eps = FLT_EPSILON * (3.0f * v3_dot(v3_abs(ng), mag) + tfar);
    if (bound_eps > offset) offset = bound_eps;

    if (v3_dot(interp.normal, geom_n) < 0.0f) interp.normal = v3_neg(interp.normal);

    const bool is_backdrop = (s->backdrop != NULL && hit_scene == s->backdrop);
    if (is_backdrop && prim->mesh && prim->mesh->terrain_raster && prim->mesh->normals &&
        v3_dot(interp.normal, dir) < 0.0f) {
        const uint32_t* idx = prim->mesh->indices + 3ull * h.primID;
        const float w[3] = {1.0f - h.u - h.v, h.u, h.v};
        for (int k = 0; k < 3; ++k) {
            Vec3f vp = {
                prim->mesh->positions[idx[k] * 3u + 0u],
                prim->mesh->positions[idx[k] * 3u + 1u],
                prim->mesh->positions[idx[k] * 3u + 2u]
            };
            Vec3f vn = {
                prim->mesh->normals[idx[k] * 3u + 0u],
                prim->mesh->normals[idx[k] * 3u + 1u],
                prim->mesh->normals[idx[k] * 3u + 2u]
            };
            float d = v3_dot(v3_sub(vp, interp.local), vn);
            if (d > 0.0f) offset += w[k] * d;
        }
        geom_n = v3_normalize(interp.normal);
    }

    /* Orthonormalize tangent against shading normal */
    interp.tangent = v3_sub(interp.tangent, v3_scale(interp.normal, v3_dot(interp.normal, interp.tangent)));
    if (v3_len_sq(interp.tangent) < 1e-12f) {
        interp.tangent = basis_from_normal(interp.normal).tangent;
    } else {
        interp.tangent = v3_normalize(interp.tangent);
    }

    Vec3f world = {
        (float)(s->origin[0] + (double)hit_pos.x),
        (float)(s->origin[1] + (double)hit_pos.y),
        (float)(s->origin[2] + (double)hit_pos.z)
    };

    Vec4f measured = {0.0f, 0.0f, 0.0f, 0.0f};
    float blend = 0.0f;
    BsGroundEdge edge = {0u, 0.0f};
    if (prim->mesh && prim->mesh->terrain_raster) {
        const BsTerrainRasterDesc* r = prim->mesh->terrain_raster;
        if (r->albedo_rgbnir) blend = saturatef(prim->mesh->albedo_blend);
        bool relief = false;
        for (int i = 1; i <= 3; ++i) {
            uint32_t gm = resolve_global_mat(s, r->materials[i], 0, 0);
            if (gm < s->material_count && s->materials[gm].micro_detail != BS_MICRO_NONE) {
                relief = true;
            }
        }
        measured = sample_terrain(r, world, &interp, blend, &edge, relief);
    } else if (prim->mesh && prim->mesh->vertex_albedo) {
        const uint32_t* idx = prim->mesh->indices + 3ull * h.primID;
        const float* a = prim->mesh->vertex_albedo + (size_t)idx[0] * 4u;
        const float* b = prim->mesh->vertex_albedo + (size_t)idx[1] * 4u;
        const float* c = prim->mesh->vertex_albedo + (size_t)idx[2] * 4u;
        float u = h.u, v = h.v, w0 = 1.0f - u - v;
        measured.x = a[0] * w0 + b[0] * u + c[0] * v;
        measured.y = a[1] * w0 + b[1] * u + c[1] * v;
        measured.z = a[2] * w0 + b[2] * u + c[2] * v;
        measured.w = a[3] * w0 + b[3] * u + c[3] * v;
        blend = saturatef(prim->mesh->albedo_blend);
    }

    uint32_t local_mat = p.state.material_override ? p.state.material_override : interp.material;
    uint32_t global_mat = resolve_global_mat(s, local_mat, p.custom_mat_offset, p.custom_mat_count);
    const BsMaterialMeta* meta = (global_mat < s->material_count && s->materials)
                                 ? &s->materials[global_mat] : NULL;

    /* Exact aerial pavement grazing binder adjustment (src/render/scene.hpp:559-567) */
    if (interp.part == 5u && meta && meta->micro_detail == BS_MICRO_ASPHALT_PAVING && interp.uv.y > 0.5f) {
        float top = smoothstepf(0.64f, 0.98f, fabsf(v3_dot(interp.normal, dir)));
        Vec3f base_rgb = {meta->base_rgb[0], meta->base_rgb[1], meta->base_rgb[2]};
        Vec3f rgb = v3_lerp(base_rgb, (Vec3f){measured.x, measured.y, measured.z}, blend);
        float nir = lerpf(meta->base_nir, measured.w, blend);
        float grey = clampf(0.047f + 0.052f * v3_luminance(rgb), 0.048f, 0.072f);
        Vec3f binder = v3_lerp((Vec3f){grey, grey, grey}, v3_clamp(rgb, 0.048f, 0.072f), 0.16f);
        Vec3f mrgb = v3_lerp(binder, rgb, top);
        measured = (Vec4f){mrgb.x, mrgb.y, mrgb.z, lerpf(1.04f * grey, nir, top)};
        blend = 1.0f;
    }

    /* Exact TerrainEventField sampling (src/render/scene.hpp:568-592 & deposits) */
    const BsTerrainEventFieldDesc* field = prim->field;
    Vec2f xy = {world.x, world.y};
    if (field && !event_field_in_bounds(field, xy)) field = NULL;

    bool paving = false;
    float track = 0.0f;
    float dep_burn = 0.0f;
    float dep_ash = 0.0f;
    float dep_debris = 0.0f;
    float dep_hail = 0.0f;
    float dep_snow = 0.0f;

    if (field) {
        Vec2f front = xy;
        if (field->fireline_intensity_kw_m &&
            event_field_sample(field, field->char_temp_k, xy) > 350.0f) {
            float dx = (field->max_xy[0] - field->min_xy[0]) / (float)(field->cols - 1);
            float dy = (field->max_xy[1] - field->min_xy[1]) / (float)(field->rows - 1);
            float min_cell = dx < dy ? dx : dy;
            float amp = 0.62f * min_cell;
            if (amp > 0.85f) amp = 0.85f;
            Vec3f q = {xy.x * 2.0f, xy.y * 2.0f, 0.0f};
            front.x += fbm_noise(q, 4) * amp;
            front.y += fbm_noise(v3_add(q, (Vec3f){19.0f, 19.0f, 19.0f}), 4) * amp;
        }
        float bs = event_field_sample(field, field->burn_severity, front);
        if (bs > p.state.scorch) p.state.scorch = bs;
        float ct = event_field_sample(field, field->char_temp_k, front);
        if (ct > p.state.char_temp_k) p.state.char_temp_k = ct;
        float wt = event_field_sample(field, field->wetness, xy);
        if (wt > p.state.moisture) p.state.moisture = wt;
        float depth = event_field_sample(field, field->snow_depth_m, xy);
        float sn = saturatef(depth / 0.035f);
        if (sn > p.state.snow) p.state.snow = sn;

        if (meta && (meta->micro_detail == BS_MICRO_ASPHALT_PAVING ||
                     meta->micro_detail == BS_MICRO_CONCRETE_CAST)) {
            paving = true;
            p.state.char_temp_k = 0.0f;
            if (depth > 0.0f) {
                track = wheel_tracks(interp.uv, world, depth);
                p.state.snow *= (1.0f - 0.975f * track);
                if (0.8f * track > p.state.moisture) p.state.moisture = 0.8f * track;
            }
        }

        dep_burn = p.state.scorch;
        if (paving && field->burn_severity) {
            static const float offs[4][2] = {{4.0f, 0.0f}, {-4.0f, 0.0f}, {0.0f, 4.0f}, {0.0f, -4.0f}};
            for (int k = 0; k < 4; ++k) {
                float nb = event_field_sample(field, field->burn_severity,
                                              (Vec2f){xy.x + offs[k][0], xy.y + offs[k][1]});
                if (nb > dep_burn) dep_burn = nb;
            }
        }
        dep_ash = event_field_sample(field, field->ash_cover, xy);
        dep_debris = event_field_sample(field, field->debris_cover, xy);
        dep_hail = event_field_sample(field, field->hail_cover, xy);
        dep_snow = p.state.snow;
    }

    /* Populate flat BsEmbreeHit */
    out->inside = inside ? 1u : 0u;
    out->offset = offset;
    out->pos[0] = hit_pos.x;
    out->pos[1] = hit_pos.y;
    out->pos[2] = hit_pos.z;
    out->geom_normal[0] = geom_n.x;
    out->geom_normal[1] = geom_n.y;
    out->geom_normal[2] = geom_n.z;
    out->local_pos[0] = interp.local.x;
    out->local_pos[1] = interp.local.y;
    out->local_pos[2] = interp.local.z;
    out->shade_normal[0] = interp.normal.x;
    out->shade_normal[1] = interp.normal.y;
    out->shade_normal[2] = interp.normal.z;
    out->tangent[0] = interp.tangent.x;
    out->tangent[1] = interp.tangent.y;
    out->tangent[2] = interp.tangent.z;
    out->uv[0] = interp.uv.x;
    out->uv[1] = interp.uv.y;
    for (int k = 0; k < 8; ++k) out->attrs[k] = interp.attrs[k];

    out->mat_idx = global_mat;
    out->part_id = p.state.part_override ? p.state.part_override : interp.part;
    out->instance_id = is_backdrop ? 0u : p.state.instance_id;

    out->tint_scale[0] = p.state.tint_scale[0];
    out->tint_scale[1] = p.state.tint_scale[1];
    out->tint_scale[2] = p.state.tint_scale[2];
    out->nir_scale = p.state.nir_scale;
    out->inst_weathering = p.state.weathering;
    out->inst_moisture = p.state.moisture;
    out->inst_scorch = p.state.scorch;
    out->inst_snow = p.state.snow;
    out->inst_char_temp_k = p.state.char_temp_k;

    out->measured_rgbnir[0] = measured.x;
    out->measured_rgbnir[1] = measured.y;
    out->measured_rgbnir[2] = measured.z;
    out->measured_rgbnir[3] = measured.w;
    out->albedo_blend = blend;
    out->is_curve = prim->curves ? 1u : 0u;

    /* Optional MaterialTextures evaluation */
    if (meta && meta->has_textures && s->sample_texture_fn) {
        BsTextureSample ts;
        memset(&ts, 0, sizeof(ts));
        if (s->sample_texture_fn(s->scene_user_ptr, global_mat, interp.uv.x, interp.uv.y, &ts) == 0) {
            out->has_tex = 1u;
            out->tex_albedo[0] = ts.albedo[0];
            out->tex_albedo[1] = ts.albedo[1];
            out->tex_albedo[2] = ts.albedo[2];
            out->tex_nir = ts.nir;
            out->tex_roughness = ts.roughness;
            out->tex_metallic = ts.metallic;
            out->tex_ao = ts.ao;
            out->tex_opacity = ts.opacity;
            out->tex_emission[0] = ts.emission[0];
            out->tex_emission[1] = ts.emission[1];
            out->tex_emission[2] = ts.emission[2];
            out->tex_tangent_normal[0] = ts.tangent_normal[0];
            out->tex_tangent_normal[1] = ts.tangent_normal[1];
            out->tex_tangent_normal[2] = ts.tangent_normal[2];
            out->tex_flags = ts.flags;
        }
    }
    if (!out->has_tex) {
        out->tex_albedo[0] = out->tex_albedo[1] = out->tex_albedo[2] = 1.0f;
        out->tex_roughness = 1.0f;
        out->tex_ao = 1.0f;
        out->tex_opacity = 1.0f;
        out->tex_tangent_normal[2] = 1.0f;
    }

    if (edge.weight > 0.0f && !p.state.material_override) {
        out->edge_mat_idx = resolve_global_mat(s, edge.material, p.custom_mat_offset, p.custom_mat_count);
        out->edge_weight = edge.weight;
    }

    out->burn_sev = dep_burn;
    out->ash_cover = dep_ash;
    out->debris_cover = dep_debris;
    out->hail_cover = dep_hail;
    out->snow_cover = dep_snow;
    out->wheel_track = track;
    out->is_paving = paving ? 1u : 0u;
}

/* ==========================================================================
 * Single-Ray & 8-Ray-Packet Closest-Hit, Occlusion, & Silhouette APIs
 * ========================================================================== */
int32_t bs_embree_intersect1(
    uint64_t scene_h,
    const float* orig3,
    const float* dir3,
    float tnear,
    float tfar,
    BsEmbreeHit* out_hit)
{
    if (!scene_h || !orig3 || !dir3 || !out_hit) return -1;
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return -1;

    struct RTCRayHit ray;
    memset(&ray, 0, sizeof(ray));
    ray.ray.org_x = orig3[0];
    ray.ray.org_y = orig3[1];
    ray.ray.org_z = orig3[2];
    ray.ray.tnear = tnear;
    ray.ray.dir_x = dir3[0];
    ray.ray.dir_y = dir3[1];
    ray.ray.dir_z = dir3[2];
    ray.ray.time  = 0.0f;
    ray.ray.tfar  = tfar;
    ray.ray.mask  = ~0u;
    ray.ray.id    = 0u;
    ray.ray.flags = 0u;
    ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;

    BsQuery q;
    memset(&q, 0, sizeof(q));
    rtcInitRayQueryContext(&q.context);
    struct RTCIntersectArguments iargs;
    rtcInitIntersectArguments(&iargs);
    iargs.context = &q.context;

    rtcIntersect1(s->root.handle, &ray, &iargs);
    const BsSubScene* hit_scene = (ray.hit.geomID == RTC_INVALID_GEOMETRY_ID) ? NULL : &s->root;

    if (s->backdrop) {
        struct RTCHit near_hit = ray.hit;
        BsQuery q_back;
        memset(&q_back, 0, sizeof(q_back));
        rtcInitRayQueryContext(&q_back.context);
        iargs.context = &q_back.context;
        ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1(s->backdrop->handle, &ray, &iargs);
        if (ray.hit.geomID != RTC_INVALID_GEOMETRY_ID) {
            q.inner[0] = q_back.inner[0];
            hit_scene = s->backdrop;
        } else {
            ray.hit = near_hit;
        }
    }

    if (!hit_scene) {
        memset(out_hit, 0, sizeof(*out_hit));
        return 0;
    }

    populate_hit(s, hit_scene,
                 (Vec3f){orig3[0], orig3[1], orig3[2]},
                 (Vec3f){dir3[0], dir3[1], dir3[2]},
                 ray.ray.tfar, ray.hit, &q.inner[0], out_hit);
    return 1;
}

int32_t bs_embree_occluded1(
    uint64_t scene_h,
    const float* orig3,
    const float* dir3,
    float tnear,
    float tfar)
{
    if (!scene_h || !orig3 || !dir3) return -1;
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return -1;

    struct RTCRay ray;
    ray.org_x = orig3[0];
    ray.org_y = orig3[1];
    ray.org_z = orig3[2];
    ray.tnear = tnear;
    ray.dir_x = dir3[0];
    ray.dir_y = dir3[1];
    ray.dir_z = dir3[2];
    ray.time  = 0.0f;
    ray.tfar  = tfar;
    ray.mask  = ~0u;
    ray.id    = 0u;
    ray.flags = 0u;

    struct RTCRayQueryContext ctx;
    rtcInitRayQueryContext(&ctx);
    struct RTCOccludedArguments oargs;
    rtcInitOccludedArguments(&oargs);
    oargs.context = &ctx;

    rtcOccluded1(s->root.handle, &ray, &oargs);
    if (ray.tfar < 0.0f) return 1;

    if (s->backdrop) {
        rtcInitRayQueryContext(&ctx);
        rtcOccluded1(s->backdrop->handle, &ray, &oargs);
        if (ray.tfar < 0.0f) return 1;
    }
    return 0;
}

int32_t bs_embree_intersect8(
    uint64_t scene_h,
    const int32_t* valid8,
    const float* orig24,
    const float* dir24,
    const float* tnear8,
    const float* tfar8,
    BsEmbreeHit* out_hits8)
{
    if (!scene_h || !orig24 || !dir24 || !out_hits8) return -1;
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return -1;

    int valid[8];
    struct RTCRayHit8 rh;
    memset(&rh, 0, sizeof(rh));
    for (int k = 0; k < 8; ++k) {
        valid[k] = (!valid8 || valid8[k]) ? -1 : 0;
        rh.ray.org_x[k] = orig24[k * 3 + 0];
        rh.ray.org_y[k] = orig24[k * 3 + 1];
        rh.ray.org_z[k] = orig24[k * 3 + 2];
        rh.ray.tnear[k] = tnear8 ? tnear8[k] : 0.0f;
        rh.ray.dir_x[k] = dir24[k * 3 + 0];
        rh.ray.dir_y[k] = dir24[k * 3 + 1];
        rh.ray.dir_z[k] = dir24[k * 3 + 2];
        rh.ray.time[k]  = 0.0f;
        rh.ray.tfar[k]  = tfar8 ? tfar8[k] : INFINITY;
        rh.ray.mask[k]  = ~0u;
        rh.ray.id[k]    = (unsigned int)k;
        rh.ray.flags[k] = 0u;
        rh.hit.geomID[k] = RTC_INVALID_GEOMETRY_ID;
    }

    BsQuery q_root;
    memset(&q_root, 0, sizeof(q_root));
    rtcInitRayQueryContext(&q_root.context);
    struct RTCIntersectArguments iargs;
    rtcInitIntersectArguments(&iargs);
    iargs.context = &q_root.context;

    rtcIntersect8(valid, s->root.handle, &rh, &iargs);

    const BsSubScene* lane_scene[8];
    struct RTCHit lane_hit[8];
    struct RTCHit lane_inner[8];
    for (int k = 0; k < 8; ++k) {
        if (valid[k] && rh.hit.geomID[k] != RTC_INVALID_GEOMETRY_ID) {
            lane_scene[k] = &s->root;
            lane_hit[k].Ng_x = rh.hit.Ng_x[k];
            lane_hit[k].Ng_y = rh.hit.Ng_y[k];
            lane_hit[k].Ng_z = rh.hit.Ng_z[k];
            lane_hit[k].u = rh.hit.u[k];
            lane_hit[k].v = rh.hit.v[k];
            lane_hit[k].primID = rh.hit.primID[k];
            lane_hit[k].geomID = rh.hit.geomID[k];
            lane_hit[k].instID[0] = rh.hit.instID[0][k];
            lane_inner[k] = q_root.inner[k];
        } else {
            lane_scene[k] = NULL;
        }
    }

    if (s->backdrop) {
        for (int k = 0; k < 8; ++k) rh.hit.geomID[k] = RTC_INVALID_GEOMETRY_ID;
        BsQuery q_back;
        memset(&q_back, 0, sizeof(q_back));
        rtcInitRayQueryContext(&q_back.context);
        iargs.context = &q_back.context;
        rtcIntersect8(valid, s->backdrop->handle, &rh, &iargs);
        for (int k = 0; k < 8; ++k) {
            if (valid[k] && rh.hit.geomID[k] != RTC_INVALID_GEOMETRY_ID) {
                lane_scene[k] = s->backdrop;
                lane_hit[k].Ng_x = rh.hit.Ng_x[k];
                lane_hit[k].Ng_y = rh.hit.Ng_y[k];
                lane_hit[k].Ng_z = rh.hit.Ng_z[k];
                lane_hit[k].u = rh.hit.u[k];
                lane_hit[k].v = rh.hit.v[k];
                lane_hit[k].primID = rh.hit.primID[k];
                lane_hit[k].geomID = rh.hit.geomID[k];
                lane_hit[k].instID[0] = rh.hit.instID[0][k];
                lane_inner[k] = q_back.inner[k];
            }
        }
    }

    int32_t hit_count = 0;
    for (int k = 0; k < 8; ++k) {
        if (!lane_scene[k]) {
            memset(&out_hits8[k], 0, sizeof(BsEmbreeHit));
            continue;
        }
        populate_hit(s, lane_scene[k],
                     (Vec3f){orig24[k * 3 + 0], orig24[k * 3 + 1], orig24[k * 3 + 2]},
                     (Vec3f){dir24[k * 3 + 0], dir24[k * 3 + 1], dir24[k * 3 + 2]},
                     rh.ray.tfar[k], lane_hit[k], &lane_inner[k], &out_hits8[k]);
        ++hit_count;
    }
    return hit_count;
}

int32_t bs_embree_occluded8(
    uint64_t scene_h,
    const int32_t* valid8,
    const float* orig24,
    const float* dir24,
    const float* tnear8,
    const float* tfar8,
    int32_t* out_occluded8)
{
    if (!scene_h || !orig24 || !dir24) return -1;
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return -1;

    int valid[8];
    struct RTCRay8 ray;
    memset(&ray, 0, sizeof(ray));
    for (int k = 0; k < 8; ++k) {
        valid[k] = (!valid8 || valid8[k]) ? -1 : 0;
        ray.org_x[k] = orig24[k * 3 + 0];
        ray.org_y[k] = orig24[k * 3 + 1];
        ray.org_z[k] = orig24[k * 3 + 2];
        ray.tnear[k] = tnear8 ? tnear8[k] : 0.0f;
        ray.dir_x[k] = dir24[k * 3 + 0];
        ray.dir_y[k] = dir24[k * 3 + 1];
        ray.dir_z[k] = dir24[k * 3 + 2];
        ray.time[k]  = 0.0f;
        ray.tfar[k]  = tfar8 ? tfar8[k] : INFINITY;
        ray.mask[k]  = ~0u;
        ray.id[k]    = (unsigned int)k;
        ray.flags[k] = 0u;
    }

    struct RTCRayQueryContext ctx;
    rtcInitRayQueryContext(&ctx);
    struct RTCOccludedArguments oargs;
    rtcInitOccludedArguments(&oargs);
    oargs.context = &ctx;

    rtcOccluded8(valid, s->root.handle, &ray, &oargs);

    if (s->backdrop) {
        int rem_valid[8];
        bool any_rem = false;
        for (int k = 0; k < 8; ++k) {
            rem_valid[k] = (valid[k] && ray.tfar[k] >= 0.0f) ? -1 : 0;
            if (rem_valid[k]) any_rem = true;
        }
        if (any_rem) {
            rtcInitRayQueryContext(&ctx);
            rtcOccluded8(rem_valid, s->backdrop->handle, &ray, &oargs);
        }
    }

    int32_t occ_count = 0;
    for (int k = 0; k < 8; ++k) {
        int32_t occ = (valid[k] && ray.tfar[k] < 0.0f) ? 1 : 0;
        if (out_occluded8) out_occluded8[k] = occ;
        occ_count += occ;
    }
    return occ_count;
}

int32_t bs_embree_projected_instances(
    uint64_t scene_h,
    const float* orig3,
    const float* dir3,
    uint32_t* out_ids,
    uint32_t max_ids)
{
    if (!scene_h || !orig3 || !dir3 || (!out_ids && max_ids > 0)) return -1;
    const BsEmbreeScene* s = (const BsEmbreeScene*)(uintptr_t)scene_h;
    if (s->magic != BS_EMBREE_SCENE_MAGIC) return -1;
    if (!s->visibility) {
        set_error("bs_embree_projected_instances requires enable_visibility_filter = 1");
        return -1;
    }

    struct RTCRayHit ray;
    memset(&ray, 0, sizeof(ray));
    ray.ray.org_x = orig3[0];
    ray.ray.org_y = orig3[1];
    ray.ray.org_z = orig3[2];
    ray.ray.tnear = 0.0f;
    ray.ray.dir_x = dir3[0];
    ray.ray.dir_y = dir3[1];
    ray.ray.dir_z = dir3[2];
    ray.ray.tfar  = INFINITY;
    ray.ray.mask  = ~0u;
    ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;

    uint32_t count = 0;
    trace_silhouettes(&s->root, &ray, out_ids, &count, max_ids, 0u);
    return (int32_t)count;
}

/* ==========================================================================
 * Intel OIDN 2.3.3 Denoiser (Cached CUDA + Automatic CPU Fallback)
 * ========================================================================== */
typedef struct BsOidnCache {
    OIDNDevice device;
    bool       is_cuda;
    bool       attempted;
    bool       failed;

    /* Reusable buffers sized for >= cap_pixels */
    size_t     cap_pixels;
    OIDNBuffer color_buf;
    OIDNBuffer albedo_buf;
    OIDNBuffer normal_buf;
    OIDNBuffer smooth_normal_buf;
    OIDNBuffer out_buf;
    OIDNBuffer nir_in_buf;
    OIDNBuffer nir_out_buf;

    /* Cached filters keyed by dimensions & guide configuration */
    uint32_t   f_w, f_h;
    bool       f_has_albedo;
    bool       f_has_normal;
    OIDNFilter prefilter_albedo;
    OIDNFilter prefilter_normal;
    OIDNFilter beauty_filter;
    OIDNFilter nir_filter;
    bool       nir_filter_uses_rgb3; /* fallback if CUDA rejects 1-channel float */
} BsOidnCache;

static pthread_mutex_t g_oidn_mutex = PTHREAD_MUTEX_INITIALIZER;
static BsOidnCache g_oidn_cuda = {0};
static BsOidnCache g_oidn_cpu = {0};
static _Thread_local int32_t g_last_oidn_used_cuda = 0;

static void oidn_release_filters(BsOidnCache* c) {
    if (c->prefilter_albedo) { oidnReleaseFilter(c->prefilter_albedo); c->prefilter_albedo = NULL; }
    if (c->prefilter_normal) { oidnReleaseFilter(c->prefilter_normal); c->prefilter_normal = NULL; }
    if (c->beauty_filter)    { oidnReleaseFilter(c->beauty_filter);    c->beauty_filter = NULL; }
    if (c->nir_filter)       { oidnReleaseFilter(c->nir_filter);       c->nir_filter = NULL; }
    c->f_w = c->f_h = 0;
}

static void oidn_release_buffers(BsOidnCache* c) {
    oidn_release_filters(c);
    if (c->color_buf)         { oidnReleaseBuffer(c->color_buf);         c->color_buf = NULL; }
    if (c->albedo_buf)        { oidnReleaseBuffer(c->albedo_buf);        c->albedo_buf = NULL; }
    if (c->normal_buf)        { oidnReleaseBuffer(c->normal_buf);        c->normal_buf = NULL; }
    if (c->smooth_normal_buf) { oidnReleaseBuffer(c->smooth_normal_buf); c->smooth_normal_buf = NULL; }
    if (c->out_buf)           { oidnReleaseBuffer(c->out_buf);           c->out_buf = NULL; }
    if (c->nir_in_buf)        { oidnReleaseBuffer(c->nir_in_buf);        c->nir_in_buf = NULL; }
    if (c->nir_out_buf)       { oidnReleaseBuffer(c->nir_out_buf);       c->nir_out_buf = NULL; }
    c->cap_pixels = 0;
}

static void oidn_destroy_cache(BsOidnCache* c) {
    oidn_release_buffers(c);
    if (c->device) {
        oidnReleaseDevice(c->device);
        c->device = NULL;
    }
    c->attempted = false;
    c->failed = false;
}

static bool oidn_check_err(OIDNDevice dev, const char* step) {
    const char* msg = NULL;
    OIDNError err = oidnGetDeviceError(dev, &msg);
    if (err != OIDN_ERROR_NONE) {
        set_error("OIDN %s failed (code %d): %s", step, (int)err, msg ? msg : "unknown");
        return false;
    }
    return true;
}

static BsOidnCache* oidn_acquire_device(bool want_cuda) {
    if (want_cuda) {
        if (!g_oidn_cuda.attempted) {
            g_oidn_cuda.attempted = true;
            g_oidn_cuda.is_cuda = true;
            if (oidnIsCUDADeviceSupported(0)) {
                OIDNDevice d = oidnNewDevice(OIDN_DEVICE_TYPE_CUDA);
                if (d) {
                    oidnCommitDevice(d);
                    const char* msg = NULL;
                    if (oidnGetDeviceError(d, &msg) == OIDN_ERROR_NONE) {
                        g_oidn_cuda.device = d;
                    } else {
                        oidnReleaseDevice(d);
                        g_oidn_cuda.failed = true;
                    }
                } else {
                    (void)oidnGetDeviceError(NULL, NULL);
                    g_oidn_cuda.failed = true;
                }
            } else {
                (void)oidnGetDeviceError(NULL, NULL);
                g_oidn_cuda.failed = true;
            }
        }
        if (g_oidn_cuda.device) return &g_oidn_cuda;
    }

    if (!g_oidn_cpu.attempted) {
        g_oidn_cpu.attempted = true;
        g_oidn_cpu.is_cuda = false;
        OIDNDevice d = oidnNewDevice(OIDN_DEVICE_TYPE_CPU);
        if (d) {
            oidnCommitDevice(d);
            if (oidn_check_err(d, "commit CPU device")) {
                g_oidn_cpu.device = d;
            } else {
                oidnReleaseDevice(d);
                g_oidn_cpu.failed = true;
            }
        } else {
            (void)oidn_check_err(NULL, "new CPU device");
            g_oidn_cpu.failed = true;
        }
    }
    return g_oidn_cpu.device ? &g_oidn_cpu : NULL;
}

static bool oidn_ensure_buffers(BsOidnCache* c, size_t pixels) {
    if (pixels <= c->cap_pixels && c->color_buf && c->albedo_buf &&
        c->normal_buf && c->out_buf && c->nir_in_buf && c->nir_out_buf) {
        return true;
    }
    oidn_release_buffers(c);
    OIDNStorage storage = c->is_cuda ? OIDN_STORAGE_DEVICE : OIDN_STORAGE_HOST;
    size_t rgb_bytes = pixels * 3u * sizeof(float);
    size_t f1_bytes  = pixels * 3u * sizeof(float); /* large enough for float or float3 NIR */

    c->color_buf   = oidnNewBufferWithStorage(c->device, rgb_bytes, storage);
    c->albedo_buf  = oidnNewBufferWithStorage(c->device, rgb_bytes, storage);
    c->normal_buf  = oidnNewBufferWithStorage(c->device, rgb_bytes, storage);
    c->out_buf     = oidnNewBufferWithStorage(c->device, rgb_bytes, storage);
    c->nir_in_buf  = oidnNewBufferWithStorage(c->device, f1_bytes,  storage);
    c->nir_out_buf = oidnNewBufferWithStorage(c->device, f1_bytes,  storage);
    if (!oidn_check_err(c->device, "allocate buffers") ||
        !c->color_buf || !c->albedo_buf || !c->normal_buf ||
        !c->out_buf || !c->nir_in_buf || !c->nir_out_buf) {
        oidn_release_buffers(c);
        return false;
    }
    c->cap_pixels = pixels;
    return true;
}

int32_t bs_oidn_cuda_available(void) {
    return oidnIsCUDADeviceSupported(0) ? 1 : 0;
}

int32_t bs_oidn_last_used_cuda(void) {
    return g_last_oidn_used_cuda;
}

void bs_oidn_shutdown(void) {
    pthread_mutex_lock(&g_oidn_mutex);
    oidn_destroy_cache(&g_oidn_cuda);
    oidn_destroy_cache(&g_oidn_cpu);
    pthread_mutex_unlock(&g_oidn_mutex);
}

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
    float* out_nir_opt)
{
    clear_error();
    if (width == 0 || height == 0 || !color_rgb || !out_rgb) {
        set_error("bs_oidn_denoise: invalid dimensions or NULL color/output buffer");
        return -1;
    }
    const size_t pixels = (size_t)width * (size_t)height;
    const size_t rgb_bytes = pixels * 3u * sizeof(float);
    const size_t f1_bytes  = pixels * sizeof(float);
    const bool has_albedo = (albedo_rgb != NULL);
    const bool has_normal = (normal_xyz != NULL);
    const bool has_nir    = (nir_opt != NULL && out_nir_opt != NULL);
    const bool has_cloud  = (has_normal && cloud_opacity_opt != NULL);

    pthread_mutex_lock(&g_oidn_mutex);

    BsOidnCache* c = oidn_acquire_device(use_cuda != 0);
    if (!c) {
        pthread_mutex_unlock(&g_oidn_mutex);
        return -1;
    }
    g_last_oidn_used_cuda = c->is_cuda ? 1 : 0;

    if (!oidn_ensure_buffers(c, pixels)) {
        pthread_mutex_unlock(&g_oidn_mutex);
        return -1;
    }

    /* Rebuild cached filters if resolution or guide presence changed */
    if (c->f_w != width || c->f_h != height ||
        c->f_has_albedo != has_albedo || c->f_has_normal != has_normal || !c->beauty_filter) {
        oidn_release_filters(c);

        if (has_albedo) {
            c->prefilter_albedo = oidnNewFilter(c->device, "RT");
            oidnSetFilterImage(c->prefilter_albedo, "albedo", c->albedo_buf,
                               OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
            oidnSetFilterImage(c->prefilter_albedo, "output", c->albedo_buf,
                               OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
            oidnCommitFilter(c->prefilter_albedo);
            if (!oidn_check_err(c->device, "commit albedo prefilter")) {
                oidn_release_filters(c);
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
        }

        c->beauty_filter = oidnNewFilter(c->device, "RT");
        oidnSetFilterImage(c->beauty_filter, "color", c->color_buf,
                           OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        if (has_albedo) {
            oidnSetFilterImage(c->beauty_filter, "albedo", c->albedo_buf,
                               OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        }
        if (has_normal) {
            oidnSetFilterImage(c->beauty_filter, "normal", c->normal_buf,
                               OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        }
        oidnSetFilterImage(c->beauty_filter, "output", c->out_buf,
                           OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
        oidnSetFilterBool(c->beauty_filter, "hdr", true);
        if (has_albedo || has_normal) {
            oidnSetFilterBool(c->beauty_filter, "cleanAux", true);
        }
        oidnCommitFilter(c->beauty_filter);
        if (!oidn_check_err(c->device, "commit beauty filter")) {
            oidn_release_filters(c);
            pthread_mutex_unlock(&g_oidn_mutex);
            return -1;
        }

        c->f_w = width;
        c->f_h = height;
        c->f_has_albedo = has_albedo;
        c->f_has_normal = has_normal;
    }

    /* Step 1: Upload and prefilter albedo (never mutating caller's albedo_rgb) */
    if (has_albedo) {
        oidnWriteBuffer(c->albedo_buf, 0, rgb_bytes, albedo_rgb);
        oidnExecuteFilter(c->prefilter_albedo);
        if (!oidn_check_err(c->device, "execute albedo prefilter")) {
            pthread_mutex_unlock(&g_oidn_mutex);
            return -1;
        }
    }

    /* Step 2: Upload normal (and optionally prefilter + blend where clouds exist,
     * matching src/render/renderer.cpp:586-590) */
    if (has_normal) {
        if (has_cloud) {
            if (!c->smooth_normal_buf) {
                OIDNStorage storage = c->is_cuda ? OIDN_STORAGE_DEVICE : OIDN_STORAGE_HOST;
                c->smooth_normal_buf = oidnNewBufferWithStorage(c->device, c->cap_pixels * 3u * sizeof(float), storage);
            }
            if (!c->prefilter_normal) {
                c->prefilter_normal = oidnNewFilter(c->device, "RT");
                oidnSetFilterImage(c->prefilter_normal, "normal", c->smooth_normal_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
                oidnSetFilterImage(c->prefilter_normal, "output", c->smooth_normal_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
                oidnCommitFilter(c->prefilter_normal);
            }
            oidnWriteBuffer(c->smooth_normal_buf, 0, rgb_bytes, normal_xyz);
            oidnExecuteFilter(c->prefilter_normal);
            if (!oidn_check_err(c->device, "execute cloud normal prefilter")) {
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
            float* blended = (float*)malloc(rgb_bytes);
            if (!blended) {
                set_error("Out of memory blending cloud normals");
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
            oidnReadBuffer(c->smooth_normal_buf, 0, rgb_bytes, blended);
            for (size_t i = 0; i < pixels; ++i) {
                float w = cloud_opacity_opt[i];
                blended[i * 3 + 0] = lerpf(normal_xyz[i * 3 + 0], blended[i * 3 + 0], w);
                blended[i * 3 + 1] = lerpf(normal_xyz[i * 3 + 1], blended[i * 3 + 1], w);
                blended[i * 3 + 2] = lerpf(normal_xyz[i * 3 + 2], blended[i * 3 + 2], w);
            }
            oidnWriteBuffer(c->normal_buf, 0, rgb_bytes, blended);
            free(blended);
        } else {
            oidnWriteBuffer(c->normal_buf, 0, rgb_bytes, normal_xyz);
        }
    }

    /* Step 3: Upload HDR color and execute main RT filter */
    oidnWriteBuffer(c->color_buf, 0, rgb_bytes, color_rgb);
    oidnExecuteFilter(c->beauty_filter);
    if (!oidn_check_err(c->device, "execute beauty filter")) {
        pthread_mutex_unlock(&g_oidn_mutex);
        return -1;
    }
    oidnReadBuffer(c->out_buf, 0, rgb_bytes, out_rgb);
    if (!oidn_check_err(c->device, "read beauty output")) {
        pthread_mutex_unlock(&g_oidn_mutex);
        return -1;
    }

    /* Step 4: Optional NIR pass with shared guides (exact match to renderer.cpp:604-611) */
    if (has_nir) {
        if (!c->nir_filter) {
            c->nir_filter = oidnNewFilter(c->device, "RT");
            c->nir_filter_uses_rgb3 = false;
            oidnSetFilterImage(c->nir_filter, "color", c->nir_in_buf,
                               OIDN_FORMAT_FLOAT, width, height, 0, 0, 0);
            if (has_albedo) {
                oidnSetFilterImage(c->nir_filter, "albedo", c->albedo_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
            }
            if (has_normal) {
                oidnSetFilterImage(c->nir_filter, "normal", c->normal_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
            }
            oidnSetFilterImage(c->nir_filter, "output", c->nir_out_buf,
                               OIDN_FORMAT_FLOAT, width, height, 0, 0, 0);
            oidnSetFilterBool(c->nir_filter, "hdr", true);
            if (has_albedo || has_normal) {
                oidnSetFilterBool(c->nir_filter, "cleanAux", true);
            }
            oidnCommitFilter(c->nir_filter);
            const char* msg = NULL;
            if (oidnGetDeviceError(c->device, &msg) != OIDN_ERROR_NONE) {
                /* Fallback if backend requires FLOAT3 color/output for NIR */
                c->nir_filter_uses_rgb3 = true;
                oidnSetFilterImage(c->nir_filter, "color", c->nir_in_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
                oidnSetFilterImage(c->nir_filter, "output", c->nir_out_buf,
                                   OIDN_FORMAT_FLOAT3, width, height, 0, 0, 0);
                oidnCommitFilter(c->nir_filter);
                if (!oidn_check_err(c->device, "commit NIR filter")) {
                    oidnReleaseFilter(c->nir_filter);
                    c->nir_filter = NULL;
                    pthread_mutex_unlock(&g_oidn_mutex);
                    return -1;
                }
            }
        }

        if (!c->nir_filter_uses_rgb3) {
            oidnWriteBuffer(c->nir_in_buf, 0, f1_bytes, nir_opt);
            oidnExecuteFilter(c->nir_filter);
            if (!oidn_check_err(c->device, "execute NIR filter")) {
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
            oidnReadBuffer(c->nir_out_buf, 0, f1_bytes, out_nir_opt);
        } else {
            float* tmp = (float*)malloc(rgb_bytes);
            if (!tmp) {
                set_error("Out of memory packing NIR RGB3 buffer");
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
            for (size_t i = 0; i < pixels; ++i) {
                tmp[i * 3 + 0] = tmp[i * 3 + 1] = tmp[i * 3 + 2] = nir_opt[i];
            }
            oidnWriteBuffer(c->nir_in_buf, 0, rgb_bytes, tmp);
            oidnExecuteFilter(c->nir_filter);
            if (!oidn_check_err(c->device, "execute NIR RGB3 filter")) {
                free(tmp);
                pthread_mutex_unlock(&g_oidn_mutex);
                return -1;
            }
            oidnReadBuffer(c->nir_out_buf, 0, rgb_bytes, tmp);
            for (size_t i = 0; i < pixels; ++i) {
                out_nir_opt[i] = (tmp[i * 3 + 0] + tmp[i * 3 + 1] + tmp[i * 3 + 2]) * (1.0f / 3.0f);
            }
            free(tmp);
        }
        if (!oidn_check_err(c->device, "read NIR output")) {
            pthread_mutex_unlock(&g_oidn_mutex);
            return -1;
        }
    }

    pthread_mutex_unlock(&g_oidn_mutex);
    return 0;
}

int32_t bs_oidn_denoise(
    uint32_t width,
    uint32_t height,
    int32_t use_cuda,
    const float* color_rgb,
    const float* albedo_rgb,
    const float* normal_xyz,
    const float* nir_opt,
    float* out_rgb,
    float* out_nir_opt)
{
    return bs_oidn_denoise_ex(width, height, use_cuda, color_rgb, albedo_rgb, normal_xyz,
                              nir_opt, NULL, out_rgb, out_nir_opt);
}
