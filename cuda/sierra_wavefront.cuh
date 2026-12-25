/* ============================================================================
 * Wavefront Queues Around the Two Traversers (cuda/sierra_wavefront.cuh)
 *
 *   raygen -> closest hit -> hit/miss compaction -> sky and clouds
 *          -> class-sorted shading -> visibility -> light accumulation
 *
 * Both traversers, the BVH2 kernels in bigsky_cuda_sierra.cu and the RT cores in
 * sierra_optix_rt.cuh, fill the same raw_hits / shadow_vis / air_vis buffers. The
 * kernels here turn those buffers back into queues and light.
 * ============================================================================ */
#ifndef SIERRA_WAVEFRONT_CUH
#define SIERRA_WAVEFRONT_CUH

/* Several queue items may carry light for one path once it has a dome ray. */
__device__ __forceinline__ void add_result(const WavefrontBuffers& wf, uint32_t pid, SLight l) {
    float4* r = wf.result + pid;
    if (wf.dome_orig) {
        atomicAdd(&r->x, l.rgb.x);
        atomicAdd(&r->y, l.rgb.y);
        atomicAdd(&r->z, l.rgb.z);
        atomicAdd(&r->w, l.nir);
    } else {
        float4 v = *r;
        *r = make_float4(v.x + l.rgb.x, v.y + l.rgb.y, v.z + l.rgb.z, v.w + l.nir);
    }
}

/* Splits traced paths into the hit and miss queues. */
__global__ void wf_compact_hits_kernel(WavefrontBuffers wf, uint32_t n_active) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = idx < n_active;
    uint32_t pid = valid ? wf.active_q[idx] : 0u;
    bool found = valid && wf.raw_hits[pid].hit_type != 0u;
    uint32_t hit_slot = warp_alloc_slot(&wf.counters[0], found);
    if (found) wf.hit_q[hit_slot] = pid;
    uint32_t miss_slot = warp_alloc_slot(&wf.counters[1], valid && !found);
    if (valid && !found) wf.miss_q[miss_slot] = pid;
}

/* ----------------------------------------------------------------------------
 * Material-Class Sort
 *
 * Every path owns its random stream, so the order of the hit queue changes the
 * speed of shading and never the image. Water and glass go last, into a queue for
 * the kernel that has the interface code.
 * ------------------------------------------------------------------------- */
constexpr uint32_t kShadeBins = 128u;
constexpr uint32_t kInterfaceBin = kShadeBins - 1u;

__device__ __forceinline__ uint32_t shade_bin(const WavefrontBuffers& wf, uint32_t pid) {
    const BigskySierraMaterial& mat = c_sierra_scene.materials[raw_hit_global_mat(c_sierra_scene, wf.raw_hits[pid])];
    if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER || mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS)
        return kInterfaceBin;
    return min(mat.micro_detail, 31u) + 32u * min(mat.mat_class, 2u);
}

__global__ void wf_class_count_kernel(WavefrontBuffers wf, uint32_t n_hit) {
    __shared__ uint32_t s_hist[kShadeBins];
    if (threadIdx.x < kShadeBins) s_hist[threadIdx.x] = 0u;
    __syncthreads();
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_hit) atomicAdd(&s_hist[shade_bin(wf, wf.hit_q[idx])], 1u);
    __syncthreads();
    if (threadIdx.x < kShadeBins && s_hist[threadIdx.x] > 0u)
        atomicAdd(&wf.bin_offsets[threadIdx.x], s_hist[threadIdx.x]);
}

__global__ void wf_class_prefix_kernel(uint32_t* offsets) {
    uint32_t sum = 0u;
    for (uint32_t i = 0; i < kShadeBins; ++i) {
        uint32_t c = offsets[i];
        offsets[i] = sum;
        sum += c;
    }
}

__global__ void wf_class_scatter_kernel(WavefrontBuffers wf, uint32_t* sorted_q, uint32_t n_hit) {
    __shared__ uint32_t s_hist[kShadeBins];
    __shared__ uint32_t s_base[kShadeBins];
    if (threadIdx.x < kShadeBins) s_hist[threadIdx.x] = 0u;
    __syncthreads();
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pid = 0u, bin = 0u, local = 0u;
    if (idx < n_hit) {
        pid = wf.hit_q[idx];
        bin = shade_bin(wf, pid);
        local = atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (threadIdx.x < kShadeBins && s_hist[threadIdx.x] > 0u)
        s_base[threadIdx.x] = atomicAdd(&wf.bin_offsets[threadIdx.x], s_hist[threadIdx.x]);
    __syncthreads();
    if (idx < n_hit) sorted_q[s_base[bin] + local] = pid;
}

/* ----------------------------------------------------------------------------
 * Visibility -> Light
 * ------------------------------------------------------------------------- */

__global__ void wf_shadow_apply_kernel(WavefrontBuffers wf, uint32_t n_shadow) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool cloud_sun = false, dome = false;
    ShadowRayItem item{};
    if (idx < n_shadow) {
        float4 v = wf.shadow_vis[idx];
        SLight vis{{v.x, v.y, v.z}, v.w};
        if (wf.hero >= 0) vis = spectral_glass(vis, wf.hero);
        if (vis.peak() > 0.0f) {
            item = wf.shadow_q[idx];
            SLight light = SLight{{item.cr, item.cg, item.cb}, item.cnir} * vis;
            if (item.path_idx & ShadowRayItem::kDomeRay) {
                dome = true;
                item.path_idx &= ~ShadowRayItem::kDomeRay;
            } else if (c_sierra_sky().has_clouds) {
                cloud_sun = true;
            } else {
                const SSkyGpuView& sky = c_sierra_sky();
                SVec3d world_d = sky.anchor + SVec3d(SVec3{item.ox, item.oy, item.oz});
                SLight irr = sky.clear_direct(world_d);
                const SierraUltraGpuView& uv = c_sierra_ultra();
                if (uv.enabled && uv.cloud_shadow.hdr.valid && uv.cloud_shadow_strength > 0.0f) {
                    CloudShadowSample cs = uv.cloud_shadow.sample(world_d.to_float(), uv.time_s);
                    float tr = lerpf(1.0f, cs.sun_tr, uv.cloud_shadow_strength);
                    irr = irr * tr;
                }
                add_result(wf, item.path_idx, light * irr);
            }
            item.cr = light.rgb.x;
            item.cg = light.rgb.y;
            item.cb = light.rgb.z;
            item.cnir = light.nir;
        }
    }
    uint32_t slot = warp_alloc_slot(&wf.counters[4], cloud_sun);
    if (cloud_sun) wf.cloud_sun_q[slot] = item;
    if (!wf.dome_orig) return;
    slot = warp_alloc_slot(&wf.counters[8], dome);
    if (dome) {
        uint32_t pid = item.path_idx;
        wf.dome_orig[pid] = make_float4(item.ox, item.oy, item.oz, 0.0f);
        /* A vanishing density gives the sun's disk, which has its own rays, no weight. */
        wf.dome_dir[pid] = make_float4(item.dx, item.dy, item.dz, 1e-20f);
        wf.dome_weight[pid] = make_float4(item.cr, item.cg, item.cb, item.cnir);
        wf.dome_rng[pid] = splitmix64(wf.rng_state[pid] ^ 0xd03e5a5a1c77e211ULL);
        wf.dome_q[slot] = pid;
    }
}

__global__ void wf_air_apply_kernel(WavefrontBuffers wf, uint32_t n_air) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_air) return;
    AirExpItem item = wf.air_exp_q[idx];
    add_result(wf, item.path_idx, SLight{{item.ar, item.ag, item.ab}, item.anir} * wf.air_vis[idx]);
}

/* ----------------------------------------------------------------------------
 * Light in Water (src/render/renderer.cpp: downwelling and the refracted sun)
 * ------------------------------------------------------------------------- */

__device__ __forceinline__ void push_light_ray(const WavefrontBuffers& wf, bool emit, SVec3 o, SVec3 d, SLight c, uint32_t tagged_pid) {
    uint32_t slot = warp_alloc_slot(&wf.counters[2], emit);
    if (emit && slot < wf.max_shadow)
        wf.shadow_q[slot] = {o.x, o.y, o.z, d.x, d.y, d.z, c.rgb.x, c.rgb.y, c.rgb.z, c.nir, tagged_pid, 1e30f};
}

/* Light scattered back by silt, and by water too deep for the ray to find its bed. */
__global__ void wf_water_light_kernel(WavefrontBuffers wf, const uint32_t* queue, uint32_t n, uint32_t bounce, int32_t found) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool sun_ray = false, dome_ray = false;
    uint32_t pid = 0u;
    SVec3 from{}, sun_dir{}, dome_dir{};
    SLight sun_c{}, dome_c{};
    if (idx < n) {
        pid = queue[idx];
        const WaterPathState& ws = wf.water[pid];
        bool first = (int32_t)bounce == ws.entry_bounce + 1;
        if ((wf.path_flags[pid] & 2u) && (found ? ws.silt > 0.0f : first)) {
            float4 w4 = wf.weight[pid];
            SLight c = SLight{{w4.x, w4.y, w4.z}, w4.w} * SLight{{ws.albedo_r, ws.albedo_g, ws.albedo_b}, ws.albedo_nir}
                     * square(ws.ior);
            SVec3 n_w{ws.norm_x, ws.norm_y, ws.norm_z};
            from = {ws.surf_x, ws.surf_y, ws.surf_z};
            const SSkyGpuView& sky = c_sierra_sky();
            SRng rng(SSeed{splitmix64(wf.rng_state[pid] ^ 0x5ed13e27a1c0b5d9ULL)});
            SVec3 cosine_dir = rng.cosine_hemisphere();
            sun_dir = sky.sample_sun(rng);
            if (found) {
                c = c * (SLight(1.0f) - transmission({{ws.trans_r, ws.trans_g, ws.trans_b}, ws.trans_nir}, wf.raw_hits[pid].t));
                dome_dir = SBasis::from_normal(n_w).to_world(cosine_dir);
                float cosine = dot(n_w, sun_dir);
                dome_ray = dome_dir.z > 0.0f;
                sun_ray = sun_dir.z > 0.0f && cosine > 0.0f;
                dome_c = c * (1.0f - dielectric(n_w, dome_dir, 1.0f / ws.ior).reflection);
                sun_c = c * (cosine * kInvPi * (1.0f - dielectric(n_w, sun_dir, 1.0f / ws.ior).reflection));
            } else {
                dome_dir = cosine_dir;
                dome_ray = true;
                sun_ray = sun_dir.z > 0.0f;
                dome_c = c;
                sun_c = c * (sun_dir.z * kInvPi);
                if (!(wf.path_flags[pid] & 1u)) {
                    float4 cf = wf.clarity_falloff[pid], g = wf.p_guide_albedo[pid];
                    wf.p_guide_albedo[pid] = make_float4(g.x + cf.x * ws.albedo_r, g.y + cf.y * ws.albedo_g,
                                                         g.z + cf.z * ws.albedo_b, 0.0f);
                    wf.p_guide_normal[pid] = make_float4(n_w.x, n_w.y, n_w.z, 0.0f);
                }
            }
        }
    }
    push_light_ray(wf, sun_ray, from, sun_dir, sun_c, pid);
    push_light_ray(wf, dome_ray, from, dome_dir, dome_c, pid | ShadowRayItem::kDomeRay);
}

/* Follows sunlight from the point where a ray under water reached the surface. */
__global__ void wf_water_sun_kernel(WavefrontBuffers wf, uint32_t n_water) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool emit = false;
    UnderwaterSunItem item{};
    SVec3 exit{};
    SLight c{};
    if (idx < n_water) {
        item = wf.water_q[idx];
        const SierraSceneGpuView& sc = c_sierra_scene;
        const RawHit& rh = wf.water_hits[item.path_idx];
        if (rh.hit_type == 1u && sc.materials[raw_hit_global_mat(sc, rh)].mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) {
            const GpuInstanceShade& rinst = sc.root_shades[rh.root_inst];
            float xf_buf[12];
            const float* xf = rinst.xf;
            if (rh.child_inst >= 0) {
                mat34_mul(rinst.xf, sc.child_shades[rh.child_inst].xf, xf_buf);
                xf = xf_buf;
            }
            float4 o = wf.water_orig[item.path_idx], d = wf.water_dir[item.path_idx];
            SVec3 dir{d.x, d.y, d.z};
            SVec3 ng = transform_normal(xf, triangle_normal(sc, sc.tri_leaves[rh.geom_idx]));
            if (dot(ng, dir) > 0.0f) {
                SVec3 pos = SVec3{o.x, o.y, o.z} + dir * rh.t;
                SVec3 magnitude = abs_v(pos) + abs_v(SVec3{xf[3], xf[7], xf[11]});
                exit = pos + ng * fmaxf(2e-6f, 1.1920929e-7f * (3.0f * dot(abs_v(ng), magnitude) + rh.t));
                const WaterPathState& ws = wf.water[item.path_idx];
                c = item.weight * transmission({{ws.trans_r, ws.trans_g, ws.trans_b}, ws.trans_nir}, rh.t);
                const SierraUltraGpuView& uv = c_sierra_ultra();
                if (uv.enabled && uv.micro_materials > 0.0f && rh.t > 0.02f && rh.t < 6.0f) {
                    SVec3 bed_w = (c_sierra_sky().anchor + SVec3d(SVec3{o.x, o.y, o.z})).to_float();
                    SVec2 slope = micro_v2::sun_water_slope(item.sun);
                    float caust = micro_v2::sun_caustic(uv.waves, {bed_w.x, bed_w.y}, rh.t, slope, 0.14f, 1.0f, uv.tick);
                    float gain = lerpf(1.0f, clampf(caust, 0.25f, 3.2f), uv.micro_materials);
                    c = c * gain;
                }
                emit = c.peak() > 0.0f;
            }
        }
    }
    push_light_ray(wf, emit, exit, item.sun, c, item.path_idx);
}

#endif /* SIERRA_WAVEFRONT_CUH */
