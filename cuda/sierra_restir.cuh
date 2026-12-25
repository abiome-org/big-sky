/* ============================================================================
 * ReSTIR Direct and Global Illumination (cuda/sierra_restir.cuh)
 *
 * Works on the first opaque or foliage surface x1 of each path, inside one sample
 * layer of the wave:
 *
 *   Emitters (DI)  Weighted reservoir sampling over the scene's glowing triangles,
 *                  spatial reuse with unshadowed targets, one visibility ray.
 *   Path rays      The first bounce already returns a finished sample of the light
 *                  arriving at x1: sky (DI) or a lit surface x2 (GI). Neighbours
 *                  exchange these samples after the wave.
 *
 * Reuse is unbiased up to the light leaving x2 being taken as equal in all
 * directions on its lit side: neighbours are weighted by pairwise MIS (defensive
 * balance heuristic) with the reconnection Jacobian and a traced ray both ways.
 * All samples whose rays were traced add light; reservoir sampling only picks the
 * one that the next frame inherits.
 *
 * The sun keeps its own sample at every hit. As one tiny light with an exact
 * sampler it would only gain noise by competing with the sky for a reservoir.
 * ============================================================================ */
#ifndef SIERRA_RESTIR_CUH
#define SIERRA_RESTIR_CUH

constexpr uint32_t kRestirNeighbors = 2u;      /* spatial */
constexpr uint32_t kRestirSlots = kRestirNeighbors + 1u; /* and one from the previous frame */
constexpr uint32_t kRestirHistory = 0x80000000u;
constexpr uint32_t kRestirNone = 0xffffffffu;
constexpr float    kRestirRadius = 14.0f;      /* pixels */
constexpr float    kRestirHistoryCap = 20.0f;  /* most samples a history counts as */
constexpr uint32_t kRestirLightCandidates = 16u;
constexpr float    kRestirMinRoughness = 0.25f;

enum : uint32_t { kPathRecorded = 4u, kPathEmittersDone = 8u }; /* path_flags, bounce 1 only */

struct RestirSurface {
    SVec3             pos;
    float             offset;
    SVec3             normal;
    uint32_t          valid;
    SVec3             view;
    SLight            throughput; /* from the eye to x1 */
    SEvaluatedSurface surface;
};

/* Light arriving at x1 along the first bounce */
struct RestirSample {
    enum Kind : uint32_t { kEmpty = 0u, kPrivate = 1u, kSky = 2u, kPoint = 3u };
    SVec3    y;           /* kSky: direction; kPoint: x2 */
    uint32_t kind;
    SVec3    n;           /* normal at x2, towards x1 */
    float    W;           /* unbiased contribution weight, per solid angle at x1 */
    SLight   radiance;
    SLight   first;       /* path weight after the bounce: throughput * f / pdf */
    float    confidence;
};

struct RestirLight {
    uint32_t emitter;
    float    u, v;
    float    W;           /* per area */
};

struct GpuEmitter {
    SVec3    v0, e1, e2;
    SLight   radiance;    /* estimate that guides sampling; the shaded value comes from the surface */
    uint32_t root;
    int32_t  child;
    uint32_t tri;         /* index into tri_leaves */
};

/* Glowing triangles, exactly those that GpuEmitter lists */
__device__ __forceinline__ bool emitter_listed(const SierraSceneGpuView& sc, uint32_t root, int32_t child, uint32_t tri) {
    float temperature = sc.root_shades[root].state.char_temp_k;
    if (child >= 0) temperature = fmaxf(temperature, sc.child_shades[child].state.char_temp_k);
    if (temperature > 480.0f) return true;
    if (!sc.packed) return false;
    RawHit rh{};
    rh.root_inst = (int32_t)root;
    rh.child_inst = child;
    rh.geom_idx = tri;
    rh.hit_type = 1u;
    int32_t tex = sc.materials[raw_hit_global_mat(sc, rh)].tex_idx;
    return tex >= 0 && (sc.tile.textures[tex].flags & BIGSKY_GPU_TEX_FLAG_EMISSION);
}

__host__ __device__ __forceinline__ float restir_target(SLight l) { return 0.25f * (l.rgb.x + l.rgb.y + l.rgb.z + l.nir); }

__device__ __forceinline__ SRng restir_rng(const WavefrontBuffers& wf, uint32_t pid, uint64_t salt) {
    return SRng(SSeed{splitmix64(wf.rng_state[pid] ^ salt)});
}

/* Records x1 at bounce 0 and returns the flags for the path's next hit. */
__device__ __forceinline__ uint32_t restir_record(const WavefrontBuffers& wf, uint32_t pid, const SierraHit& hit, SVec3 view,
                                                  SLight throughput, const SScatter& next)
{
    RestirSurface& x = wf.restir.surfaces[pid];
    x.pos = hit.position;
    x.offset = hit.offset;
    x.normal = hit.normal;
    x.view = view;
    x.valid = 1u;
    x.throughput = throughput;
    x.surface = hit.surface;
    RestirSample& y = wf.restir.samples[pid];
    y.kind = RestirSample::kEmpty;
    y.confidence = 1.0f;
    if (!(next.pdf > 0.0f) || !(next.weight.peak() > 0.0f)) return 0u;
    y.kind = RestirSample::kPrivate;
    y.W = 1.0f / next.pdf;
    bool emitters = wf.restir.emitter_count > 0u && hit.surface.roughness >= kRestirMinRoughness;
    return kPathRecorded | (emitters ? kPathEmittersDone : 0u);
}

/* Offers x2 to the neighbours when its light hardly depends on the direction it leaves in. */
__device__ __forceinline__ void restir_reach_surface(const WavefrontBuffers& wf, uint32_t pid, const SierraHit& hit) {
    const SEvaluatedSurface& s = hit.surface;
    if (!wf.restir.share_surface || s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER ||
        s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS || s.roughness < kRestirMinRoughness) return;
    RestirSample& y = wf.restir.samples[pid];
    y.kind = RestirSample::kPoint;
    y.n = hit.normal;
    y.y = hit.position + hit.normal * hit.offset;
}

__global__ void wf_restir_reset_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid < n_paths) wf.restir.surfaces[pid].valid = 0u;
}

__global__ void wf_restir_reach_sky_kernel(WavefrontBuffers wf, uint32_t n_miss) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_miss) return;
    uint32_t pid = wf.miss_q[idx];
    if ((wf.path_flags[pid] & (kPathRecorded | 2u)) != kPathRecorded) return;
    float4 d = wf.ray_dir_pdf[pid];
    SVec3 dir{d.x, d.y, d.z};
    /* The sun's disk arrives weighted against x1's own sun ray, which only x1 can use. */
    if (c_sierra_sky().on_disk(dir)) return;
    RestirSample& y = wf.restir.samples[pid];
    y.kind = RestirSample::kSky;
    y.y = dir;
}

/* Sets aside the light x1 already has, so that wf.result collects what arrives along the first bounce. */
__global__ void wf_restir_split_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_paths || !wf.restir.surfaces[pid].valid) return;
    wf.restir.base[pid] = wf.result[pid];
    wf.result[pid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w = wf.weight[pid];
    wf.restir.samples[pid].first = SLight{{w.x, w.y, w.z}, w.w};
    wf.weight[pid] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
}

/* ----------------------------------------------------------------------------
 * Neighbour Selection
 * ------------------------------------------------------------------------- */

__device__ __forceinline__ const RestirSurface& restir_surface(const WavefrontBuffers& wf, uint32_t slot) {
    return slot & kRestirHistory ? wf.restir.history_surfaces[slot & ~kRestirHistory] : wf.restir.surfaces[slot];
}
__device__ __forceinline__ const RestirSample& restir_sample(const WavefrontBuffers& wf, uint32_t slot) {
    return slot & kRestirHistory ? wf.restir.history_samples[slot & ~kRestirHistory] : wf.restir.samples[slot];
}

/* Rejects surfaces whose samples would mostly be wasted. Any rule on x1 alone keeps the reuse unbiased. */
__device__ __forceinline__ bool restir_similar(const RestirSurface& a, const RestirSurface& b) {
    SVec3 gap = b.pos - a.pos;
    return b.valid && a.surface.mat_class == b.surface.mat_class && dot(a.normal, b.normal) > 0.9f
        && fabsf(dot(gap, a.normal)) < 0.005f + 0.2f * length(gap);
}

__global__ void wf_restir_neighbors_kernel(WavefrontBuffers wf, uint32_t npix, uint32_t n_paths, uint32_t width, uint32_t height) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_paths) return;
    const RestirBuffers& rs = wf.restir;
    for (uint32_t k = 0; k < rs.slots; ++k) rs.neighbors[k * wf.max_paths + pid] = kRestirNone;
    const RestirSurface& x = rs.surfaces[pid];
    if (!x.valid) return;
    uint32_t pix = pid % npix, layer = pid - pix;
    float px = (float)(pix % width) + 0.5f, py = (float)(pix / width) + 0.5f;
    SRng rng = restir_rng(wf, pid, 0x8f14e45fceea167aULL);
    uint32_t found = 0u;
    for (int attempt = 0; attempt < 6 && found < kRestirNeighbors; ++attempt) {
        SVec2 d = rng.disk() * kRestirRadius;
        int nx = (int)floorf(px + d.x), ny = (int)floorf(py + d.y);
        if (nx < 0 || ny < 0 || nx >= (int)width || ny >= (int)height) continue;
        uint32_t other = layer + (uint32_t)ny * width + (uint32_t)nx;
        if (other == pid || (found && rs.neighbors[pid] == other) || !restir_similar(x, rs.surfaces[other])) continue;
        rs.neighbors[found++ * wf.max_paths + pid] = other;
    }
    if (rs.slots <= kRestirNeighbors) return;
    const float* m = rs.previous_clip;
    float4 clip;
    clip.x = m[0] * x.pos.x + m[1] * x.pos.y + m[2] * x.pos.z + m[3];
    clip.y = m[4] * x.pos.x + m[5] * x.pos.y + m[6] * x.pos.z + m[7];
    clip.w = m[12] * x.pos.x + m[13] * x.pos.y + m[14] * x.pos.z + m[15];
    if (!(clip.w > 0.0f)) return;
    float hx = (0.5f + 0.5f * clip.x / clip.w) * (float)width, hy = (0.5f - 0.5f * clip.y / clip.w) * (float)height;
    if (!(hx >= 0.0f && hy >= 0.0f && hx < (float)width && hy < (float)height)) return;
    uint32_t old = (uint32_t)hy * width + (uint32_t)hx;
    if (restir_similar(x, rs.history_surfaces[old]))
        rs.neighbors[kRestirNeighbors * wf.max_paths + pid] = old | kRestirHistory;
}

/* ----------------------------------------------------------------------------
 * Emitters
 * ------------------------------------------------------------------------- */

/* Light of the emitter's point at x before visibility: f * G, and the guide target in `target`. */
__device__ __forceinline__ SLight restir_light_weight(const GpuEmitter& e, const RestirLight& y, const RestirSurface& x,
                                                      const SBsdf& bsdf, SVec3& dir, float& dist, float& target)
{
    SVec3 d = e.v0 + e.e1 * y.u + e.e2 * y.v - x.pos;
    float d2 = dot(d, d);
    target = 0.0f;
    if (!(d2 > 1e-8f)) return {};
    dist = sqrtf(d2);
    dir = d * (1.0f / dist);
    SVec3 n = cross(e.e1, e.e2);
    float g = fabsf(dot(n, dir)) / (fmaxf(1e-20f, length(n)) * d2);
    SLight f = bsdf.evaluate(dir).weight * g;
    target = restir_target(f * e.radiance);
    return f;
}

__global__ void wf_restir_light_candidates_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_paths) return;
    const RestirBuffers& rs = wf.restir;
    RestirLight best{kRestirNone, 0.0f, 0.0f, 0.0f};
    const RestirSurface& x = rs.surfaces[pid];
    if (x.valid && x.surface.roughness >= kRestirMinRoughness) {
        SBsdf bsdf;
        bsdf.init(x.surface, x.normal, x.view);
        SRng rng = restir_rng(wf, pid, 0x6c8e9cf570932bd5ULL);
        float sum = 0.0f, best_target = 0.0f;
        for (uint32_t k = 0; k < kRestirLightCandidates; ++k) {
            float r = rng.uniform();
            uint32_t lo = 0u, hi = rs.emitter_count - 1u;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (rs.emitter_cdf[mid] <= r) lo = mid + 1u;
                else hi = mid;
            }
            float su = sqrtf(rng.uniform()), u2 = rng.uniform();
            RestirLight y{lo, su * (1.0f - u2), su * u2, 0.0f};
            const GpuEmitter& e = rs.emitters[lo];
            SVec3 dir;
            float dist, target;
            restir_light_weight(e, y, x, bsdf, dir, dist, target);
            /* The CDF follows area times radiance, so the density over area is radiance / power. */
            float w = target * rs.emitter_power / restir_target(e.radiance);
            sum += w;
            if (w > 0.0f && rng.uniform() * sum < w) {
                best = y;
                best_target = target;
            }
        }
        if (best_target > 0.0f) best.W = sum / ((float)kRestirLightCandidates * best_target);
    }
    rs.lights[pid] = best;
}

/* Merges the neighbours' reservoirs and queues a ray to the winner. The item's c lacks the emitted radiance. The rays
 * themselves borrow buffers that are idle between bounces: active_q, and shadow_vis for origins, then directions. */
__global__ void wf_restir_light_reuse_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    const RestirBuffers& rs = wf.restir;
    bool emit = false;
    ShadowRayItem item{};
    if (pid < n_paths && rs.surfaces[pid].valid && rs.surfaces[pid].surface.roughness >= kRestirMinRoughness) {
        const RestirSurface& x = rs.surfaces[pid];
        SBsdf bsdf;
        bsdf.init(x.surface, x.normal, x.view);
        SRng rng = restir_rng(wf, pid, 0x2545f4914f6cdd1dULL);
        const RestirLight own = rs.lights[pid];
        SVec3 dir;
        float dist = 0.0f, own_target = 0.0f;
        if (own.emitter != kRestirNone) restir_light_weight(rs.emitters[own.emitter], own, x, bsdf, dir, dist, own_target);
        uint32_t count = 0u;
        for (uint32_t k = 0; k < kRestirNeighbors; ++k) {
            uint32_t j = rs.neighbors[k * wf.max_paths + pid];
            if (j != kRestirNone && rs.surfaces[j].surface.roughness >= kRestirMinRoughness) ++count;
        }
        const float share = 1.0f / (1.0f + (float)count), others = (float)count;
        RestirLight best = own;
        float best_target = own_target, own_mis = share, sum = 0.0f;
        for (uint32_t k = 0; k < kRestirNeighbors; ++k) {
            uint32_t j = rs.neighbors[k * wf.max_paths + pid];
            if (j == kRestirNone || rs.surfaces[j].surface.roughness < kRestirMinRoughness) continue;
            const RestirSurface& xj = rs.surfaces[j];
            const RestirLight y = rs.lights[j];
            SBsdf bj;
            bj.init(xj.surface, xj.normal, xj.view);
            float there = 0.0f, here = 0.0f;
            if (own_target > 0.0f) {
                restir_light_weight(rs.emitters[own.emitter], own, xj, bj, dir, dist, there);
                own_mis += share * own_target / (others * there + own_target);
            }
            if (y.emitter == kRestirNone) continue;
            restir_light_weight(rs.emitters[y.emitter], y, xj, bj, dir, dist, there);
            restir_light_weight(rs.emitters[y.emitter], y, x, bsdf, dir, dist, here);
            if (!(here > 0.0f) || !(there > 0.0f)) continue;
            float w = share * others * there / (others * there + here) * here * y.W;
            sum += w;
            if (rng.uniform() * sum < w) {
                best = y;
                best_target = here;
            }
        }
        float w = own_mis * own_target * own.W;
        sum += w;
        if (w > 0.0f && rng.uniform() * sum < w) {
            best = own;
            best_target = own_target;
        }
        if (sum > 0.0f && best_target > 0.0f) {
            float target;
            SLight f = restir_light_weight(rs.emitters[best.emitter], best, x, bsdf, dir, dist, target);
            SLight c = x.throughput * f * (sum / best_target);
            float side = dot(dir, x.normal) > 0.0f ? 1.0f : -1.0f;
            SVec3 o = x.pos + x.normal * (side * x.offset);
            item = {o.x, o.y, o.z, dir.x, dir.y, dir.z, c.rgb.x, c.rgb.y, c.rgb.z, c.nir, pid, dist};
            rs.chosen[pid] = best;
            emit = true;
        }
    }
    uint32_t slot = warp_alloc_slot(&wf.counters[2], emit);
    if (!emit) return;
    wf.shadow_q[slot] = item;
    wf.active_q[slot] = pid;
    wf.shadow_vis[pid] = make_float4(item.ox, item.oy, item.oz, 0.0f);
    wf.shadow_vis[wf.max_paths + pid] = make_float4(item.dx, item.dy, item.dz, 0.0f);
}

/* A pane of glass on the way makes a longer path that the path tracer finds by itself. */
__device__ __forceinline__ bool restir_clear(float4 v) {
    return fminf(fminf(v.x, v.y), fminf(v.z, v.w)) > 0.9999f;
}

/* Rounding can send a ray for one small triangle across an edge it shares with the next. */
__device__ __forceinline__ bool restir_edge_hit(uint32_t wanted, uint32_t found, float gap) {
    const SierraSceneGpuView& sc = c_sierra_scene;
    const GpuTriLeaf a = sc.tri_leaves[wanted], b = sc.tri_leaves[found];
    const SVec3 pa[3] = {load_position(sc, a.i0), load_position(sc, a.i1), load_position(sc, a.i2)};
    const SVec3 pb[3] = {load_position(sc, b.i0), load_position(sc, b.i1), load_position(sc, b.i2)};
    int shared = 0;
    for (const SVec3& p : pa)
        for (const SVec3& q : pb) shared += length_sq(p - q) == 0.0f;
    return (shared == 1 || shared == 2) && gap < 1e-4f;
}

__global__ void wf_restir_light_shade_kernel(WavefrontBuffers wf, SVec3d scene_anchor, uint32_t n_lights) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lights) return;
    ShadowRayItem item = wf.shadow_q[idx];
    const GpuEmitter& e = wf.restir.emitters[wf.restir.chosen[item.path_idx].emitter];
    SVec3 o{item.ox, item.oy, item.oz}, dir{item.dx, item.dy, item.dz};
    /* Hot things are stacked in thin layers. Only the triangle that a path would meet first may light x1. */
    const RawHit rh = wf.raw_hits[item.path_idx];
    if (rh.hit_type != 1u || (uint32_t)rh.root_inst != e.root || rh.child_inst != e.child) return;
    if (rh.geom_idx != e.tri && !restir_edge_hit(e.tri, rh.geom_idx, fabsf(rh.t - item.limit))) return;
    SierraHit hit{};
    if (c_sierra_scene.packed) resolve_sierra_hit<true>(scene_anchor, o, dir, rh, hit);
    else resolve_sierra_hit<false>(scene_anchor, o, dir, rh, hit);
    if (wf.hero >= 0) spectral_surface(hit.surface, c_sierra_scene.materials[hit.material], wf.hero);
    SLight airlight{}, through(1.0f);
    segment_air(wf, o, dir, item.limit, airlight, through);
    add_result(wf, item.path_idx, SLight{{item.cr, item.cg, item.cb}, item.cnir} * through
                                  * SLight{hit.surface.emission, hit.surface.nir_emission});
}

/* ----------------------------------------------------------------------------
 * Path Rays
 * ------------------------------------------------------------------------- */

/* The sample's direction from x, its geometry term against the shared measure, and f * radiance. */
struct RestirView {
    SVec3  dir;
    float  dist;
    float  geometry;
    float  target; /* unshadowed, in the shared measure; 0 where the sample cannot be used */
    SLight light;
};

__device__ __forceinline__ RestirView restir_view(const RestirSample& y, const RestirSurface& x, const SBsdf& bsdf) {
    RestirView v{};
    v.geometry = 1.0f;
    if (y.kind == RestirSample::kSky) {
        v.dir = y.y;
        v.dist = 1e30f;
    } else {
        SVec3 d = y.y - x.pos;
        float d2 = dot(d, d);
        if (!(d2 > 1e-10f)) return v;
        v.dist = sqrtf(d2);
        v.dir = d * (1.0f / v.dist);
        v.geometry = -dot(y.n, v.dir) / d2;
        if (!(v.geometry > 0.0f)) return v;
    }
    v.light = bsdf.evaluate(v.dir).weight * y.radiance;
    v.target = restir_target(v.light) * v.geometry;
    return v;
}

/* Collects each sample's radiance and asks, per neighbour, whether x1 sees its sample and it sees x1's. */
__global__ void wf_restir_radiance_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_paths || !wf.restir.surfaces[pid].valid) return;
    float4 r = wf.result[pid];
    wf.restir.samples[pid].radiance = SLight{{r.x, r.y, r.z}, r.w};
    wf.restir.visible[pid] = 0u;
}

constexpr uint32_t kRestirPathBits = 24u; /* of path_idx; the rest says which ray of the path */

__global__ void wf_restir_rays_kernel(WavefrontBuffers wf, uint32_t n_paths) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    const RestirBuffers& rs = wf.restir;
    bool valid = pid < n_paths && rs.surfaces[pid].valid;
    SBsdf bsdf;
    if (valid) bsdf.init(rs.surfaces[pid].surface, rs.surfaces[pid].normal, rs.surfaces[pid].view);
    for (uint32_t k = 0; k < rs.slots; ++k) {
        ShadowRayItem items[2]{};
        bool emit[2]{};
        uint32_t j = valid ? rs.neighbors[k * wf.max_paths + pid] : kRestirNone;
        if (j != kRestirNone) {
            const RestirSurface& x = rs.surfaces[pid];
            const RestirSurface& xj = restir_surface(wf, j);
            auto ask = [&](uint32_t which, const RestirSample& y, const RestirSurface& from, const SBsdf& b) {
                if (y.kind < RestirSample::kSky) return;
                RestirView v = restir_view(y, from, b);
                if (!(v.target > 0.0f)) return;
                float side = dot(v.dir, from.normal) > 0.0f ? 1.0f : -1.0f;
                SVec3 o = from.pos + from.normal * (side * from.offset);
                items[which] = {o.x, o.y, o.z, v.dir.x, v.dir.y, v.dir.z, 0.0f, 0.0f, 0.0f, 0.0f,
                                pid | ((2u * k + which) << kRestirPathBits), v.dist * 0.999f};
                emit[which] = true;
            };
            ask(0u, restir_sample(wf, j), x, bsdf);
            SBsdf bj;
            bj.init(xj.surface, xj.normal, xj.view);
            ask(1u, rs.samples[pid], xj, bj);
        }
        for (int w = 0; w < 2; ++w) {
            uint32_t slot = warp_alloc_slot(&wf.counters[2], emit[w]);
            if (emit[w]) wf.shadow_q[slot] = items[w];
        }
    }
}

__global__ void wf_restir_visible_kernel(WavefrontBuffers wf, uint32_t n_shadow) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_shadow || !restir_clear(wf.shadow_vis[idx])) return;
    uint32_t tag = wf.shadow_q[idx].path_idx;
    atomicOr(&wf.restir.visible[tag & ((1u << kRestirPathBits) - 1u)], 1u << (tag >> kRestirPathBits));
}

/* Combines x1's sample with its neighbours'. `keep` stores the first layer as the next frame's history. */
__global__ void wf_restir_shade_kernel(WavefrontBuffers wf, uint32_t npix, uint32_t n_paths, uint32_t spp, int32_t keep) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_paths) return;
    const RestirBuffers& rs = wf.restir;
    const RestirSurface& x = rs.surfaces[pid];
    keep = keep && pid < npix;
    if (!x.valid) {
        if (keep) rs.next_surfaces[pid].valid = 0u;
        return;
    }
    const RestirSample& own = rs.samples[pid];
    const uint32_t visible = rs.visible[pid];
    SBsdf bsdf;
    bsdf.init(x.surface, x.normal, x.view);
    /* A frame's samples share one history, so each counts it as that much less. */
    auto confidence = [&](uint32_t j) {
        return j & kRestirHistory ? fminf(restir_sample(wf, j).confidence, kRestirHistoryCap) / (float)spp : 1.0f;
    };
    float others = 0.0f;
    for (uint32_t k = 0; k < rs.slots; ++k) {
        uint32_t j = rs.neighbors[k * wf.max_paths + pid];
        if (j != kRestirNone) others += confidence(j);
    }
    const float share = 1.0f / (1.0f + others);
    const bool shared = own.kind >= RestirSample::kSky;
    float own_target = 0.0f;
    if (own.kind != RestirSample::kEmpty)
        own_target = shared ? restir_view(own, x, bsdf).target : restir_target(own.first * own.radiance);

    SRng rng = restir_rng(wf, pid, 0x9e6c63d0876a9a47ULL);
    RestirSample pick = own;
    float pick_target = own_target, pick_sum = 0.0f, own_mis = share;
    SLight light{};
    for (uint32_t k = 0; k < rs.slots; ++k) {
        uint32_t j = rs.neighbors[k * wf.max_paths + pid];
        if (j == kRestirNone) continue;
        const RestirSurface& xj = restir_surface(wf, j);
        const RestirSample& y = restir_sample(wf, j);
        const float c = confidence(j);
        SBsdf bj;
        bj.init(xj.surface, xj.normal, xj.view);
        if (own_target > 0.0f) {
            float there = visible & (2u << (2u * k)) ? restir_view(own, xj, bj).target : 0.0f;
            own_mis += share * c * own_target / (others * there + own_target);
        }
        if (!(visible & (1u << (2u * k)))) continue;
        RestirView here = restir_view(y, x, bsdf), there = restir_view(y, xj, bj);
        if (!(there.target > 0.0f)) continue;
        float mis = share * c * others * there.target / (others * there.target + here.target);
        float W = y.W * here.geometry / there.geometry;
        light += x.throughput * here.light * (mis * W);
        float w = mis * W * restir_target(here.light);
        pick_sum += w;
        if (keep && rng.uniform() * pick_sum < w) {
            pick = y;
            pick_target = restir_target(here.light);
        }
    }
    if (own.kind != RestirSample::kEmpty) light += own.first * own.radiance * own_mis;
    float4 b = rs.base[pid];
    wf.result[pid] = make_float4(b.x + light.rgb.x, b.y + light.rgb.y, b.z + light.rgb.z, b.w + light.nir);

    if (!keep) return;
    if (own.kind != RestirSample::kEmpty) {
        float target = shared ? restir_target(restir_view(own, x, bsdf).light) : own_target;
        float w = own_mis * target * (shared ? own.W : 1.0f);
        pick_sum += w;
        if (w > 0.0f && rng.uniform() * pick_sum < w) {
            pick = own;
            pick_target = target;
        }
    }
    if (pick_target > 0.0f && pick_sum > 0.0f) pick.W = pick_sum / pick_target;
    else pick.kind = RestirSample::kEmpty;
    pick.confidence = fminf(kRestirHistoryCap, 1.0f + others * (rs.slots > kRestirNeighbors ? (float)spp : 1.0f));
    rs.next_samples[pid] = pick;
    rs.next_surfaces[pid] = x;
}

#endif /* SIERRA_RESTIR_CUH */
