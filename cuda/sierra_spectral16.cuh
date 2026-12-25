/* ============================================================================
 * 16-Band Hero-Wavelength Transport (cuda/sierra_spectral16.cuh)
 *
 * The path tracer carries four light channels. In spectral frames they are the hero
 * bands {h, h+4, h+8, h+12} of the wave instead of (r, g, b, 850 nm), and the waves go
 * through h = 0..3, so that every band gets a quarter of the samples. Three things are
 * swapped for that: the sky (SpectralSky), each hit's surface (spectral_surface) and
 * the last step of the wave (wf_spectral_accum_kernel). Radiance is physical, in
 * W / (m^2 sr um).
 *
 * Bands 0-11 are the engine's own spectrum (material reflectances, atmosphere). The
 * other four, 1.61, 2.2, 4 and 10.5 um, lie in atmospheric windows and extend it by
 * published typical values, noted where they appear.
 *
 * RGB is the CIE 1931 observer projected to linear sRGB and adapted to the sun's
 * white, which is what spectrum12_to_linear_srgb() holds for the bands 400-720 nm.
 * ============================================================================ */
#ifndef SIERRA_SPECTRAL16_CUH
#define SIERRA_SPECTRAL16_CUH

constexpr int kSpectralBands = 16;
constexpr int kHeroSets = 4;
constexpr int kFirstSwirBand = 12, kFirstThermalBand = 14;

__host__ __device__ __forceinline__ float band_nm(int b) {
    constexpr float nm[kSpectralBands] = {400.0f, 440.0f, 480.0f, 520.0f, 560.0f, 600.0f, 640.0f, 680.0f,
                                          720.0f, 780.0f, 850.0f, 950.0f, 1610.0f, 2200.0f, 4000.0f, 10500.0f};
    return nm[b];
}
__host__ __device__ __forceinline__ float min_component(const SVec3& v) { return fminf(v.x, fminf(v.y, v.z)); }

/* Solar irradiance above the atmosphere, W / (m^2 um) */
__host__ __device__ __forceinline__ float band_solar(int b) {
    constexpr float e[kSpectralBands] = {1479.0f, 1810.0f, 2074.0f, 1833.0f, 1840.0f, 1742.0f, 1605.0f, 1480.0f,
                                         1345.0f, 1185.0f, 995.0f, 812.0f, 248.0f, 82.0f, 9.5f, 0.22f};
    return e[b];
}
/* The renderer's units for sunlight above the atmosphere, in RGB and at 850 nm */
constexpr float kSunRgb = 5.75f, kSunNir = 4.35f;

/* Blackbody radiance, W / (m^2 sr um) */
__host__ __device__ __forceinline__ float planck(float nm, float kelvin) {
    float um = nm * 1e-3f, x = 14387.77f / (um * fmaxf(1.0f, kelvin));
    return x > 80.0f ? 0.0f : 1.191043e8f / (um * um * um * um * um * (expf(x) - 1.0f));
}

/* One layer boundary of the atmosphere. Coefficients are per metre, for the layer above. */
struct SpectralNode {
    float z;
    float ext[kSpectralBands], ray[kSpectralBands], aer[kSpectralBands], lft[kSpectralBands];
    float sunlight[kSpectralBands]; /* irradiance that reaches this height */
    float diffuse[kSpectralBands];  /* multiply scattered radiance */
    float glow[kSpectralBands];     /* thermal emission per metre */
};

/* A smooth spectrum through values at the primaries' and the NIR channel's wavelengths, flat beyond them */
__host__ __device__ __forceinline__ float spectral_interpolate(SVec3 rgb, float nir, float nm) {
    if (nm < 550.0f) return lerpf(rgb.z, rgb.y, saturate((nm - 460.0f) / 90.0f));
    if (nm < 620.0f) return lerpf(rgb.y, rgb.x, (nm - 550.0f) / 70.0f);
    return lerpf(rgb.x, nir, saturate((nm - 660.0f) / 90.0f));
}

__device__ __forceinline__ SLight hero_light(float a, float b, float c, float d) { return {{a, b, c}, d}; }

/* Transmittance of glass along a shadow ray, from its RGB and NIR values. Glass is opaque beyond 3 um. */
__device__ __forceinline__ SLight spectral_glass(SLight t, int hero) {
    if (fminf(min_component(t.rgb), t.nir) > 0.9999f) return t;
    auto at = [&](int b) { return b >= kFirstThermalBand ? 0.0f : spectral_interpolate(t.rgb, t.nir, band_nm(b)); };
    return hero_light(at(hero), at(hero + 4), at(hero + 8), at(hero + 12));
}

/* Refractive indices around the material's own, by Cauchy's equation up to 2.2 um. Water is tabulated beyond 1 um,
 * where its absorption bands bend the curve (Hale and Querry 1973). */
__device__ __forceinline__ float spectral_ior(float ior, bool water, int b) {
    float um = band_nm(b) * 1e-3f;
    if (!water) return ior + 0.0042f * (1.0f / square(fminf(um, 2.2f)) - 1.0f / square(0.5876f));
    if (b == 12) return ior - 0.016f;
    if (b == 13) return ior - 0.044f;
    if (b == 14) return ior + 0.018f;
    if (b == 15) return ior - 0.148f;
    return ior + 0.003046f * (1.0f / square(um) - 1.0f / square(0.5876f));
}

/* Turns the RGB and NIR of an evaluated surface into the four hero bands, by the material's measured spectrum where the
 * colour still follows it. */
__device__ __noinline__ void spectral_surface(SEvaluatedSurface& s, const BigskySierraMaterial& mat, int hero) {
    const bool water = s.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER;
    const bool glass = s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS;
    const float emissivity = mat.thermal_emissivity > 0.0f ? saturate(mat.thermal_emissivity) : 0.95f;
    /* Foam and the like replace the material's own surface, and its spectrum with it. */
    const bool own = s.mat_class == mat.mat_class;
    /* Leaf water darkens vegetation in the SWIR; the red edge tells vegetation from the rest. */
    const float edge = (mat.reflectance[10] - mat.reflectance[7]) / fmaxf(1e-4f, mat.reflectance[10] + mat.reflectance[7]);
    const float leafy = smoothstep(0.35f, 0.65f, edge);

    /* `base` scaled by how far the evaluated colour departs from it, or the evaluated colour alone when that is ill defined */
    auto spectrum = [&](const float base[12], SVec3 rgb, float nir, int b) {
        SVec3 base_rgb = spectrum12_to_linear_srgb(base);
        float lo = fminf(min_component(base_rgb), base[10]), hi = fmaxf(max_component(base_rgb), base[10]);
        float smooth = spectral_interpolate(rgb, nir, band_nm(b));
        if (!own || !(lo > 0.0f) || lo < 0.02f * hi) return smooth;
        return base[b] * spectral_interpolate(rgb / base_rgb, nir / base[10], band_nm(b));
    };
    auto reflectance = [&](int b) {
        if (b >= kFirstThermalBand) {
            /* The specular lobe of a dielectric reflects part of what the emissivity leaves. */
            const float shine = square((s.ior - 1.0f) / (s.ior + 1.0f)) * (1.0f - s.metallic);
            return fmaxf(0.0f, 1.0f - emissivity - shine);
        }
        float r = spectrum(mat.reflectance, s.albedo, s.nir_reflectance, min(b, 11));
        if (b == 12) r *= lerpf(1.0f, 0.55f, leafy);
        if (b == 13) r *= lerpf(1.0f, 0.28f, leafy);
        return saturate(r);
    };
    auto transmittance = [&](int b) {
        if (glass) return b >= kFirstThermalBand ? 0.0f : saturate(spectral_interpolate(s.transmittance, s.nir_transmittance, band_nm(b)));
        if (water) {
            /* Per metre. Past 850 nm water itself absorbs far more than what is dissolved in it. */
            if (b == 11) return expf(-39.0f);
            if (b > 11) return 0.0f;
            auto depth = [](float t) { return logf(fmaxf(1e-6f, -logf(clampf(t, 1e-30f, 0.99999f)))); };
            return expf(-expf(spectral_interpolate({depth(s.transmittance.x), depth(s.transmittance.y), depth(s.transmittance.z)},
                                                   depth(s.nir_transmittance), band_nm(b))));
        }
        if (s.mat_class != BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE || b >= kFirstThermalBand) return 0.0f;
        float t = spectrum(mat.transmittance, s.transmittance, s.nir_transmittance, min(b, 11));
        return saturate(b == 12 ? 0.55f * t : b == 13 ? 0.25f * t : t);
    };

    float r[4], t[4], e[4];
    for (int k = 0; k < 4; ++k) {
        const int b = hero + 4 * k;
        r[k] = glass || (water && b >= kFirstSwirBand) ? 0.0f : reflectance(b);
        t[k] = transmittance(b);
        /* Kirchhoff: a surface emits what it would absorb. Water and glass emit all they do not reflect once opaque. */
        float absorbed = b >= kFirstThermalBand ? emissivity : water || glass ? 0.0f : fmaxf(0.0f, 1.0f - r[k] - t[k]);
        e[k] = absorbed * planck(band_nm(b), s.thermal_k);
        if (s.thermal_k <= 480.0f && b < kFirstSwirBand) /* lamps and screens */
            e[k] += spectral_interpolate(s.emission, s.nir_emission, band_nm(b)) * (band_solar(b) / kSunRgb);
    }
    s.albedo = {r[0], r[1], r[2]};
    s.nir_reflectance = r[3];
    s.transmittance = {t[0], t[1], t[2]};
    s.nir_transmittance = t[3];
    s.emission = {e[0], e[1], e[2]};
    s.nir_emission = e[3];
    if (glass) s.ior = spectral_ior(s.ior, false, hero + 4);
}

/* A water surface bends each band its own way. Reflection keeps all four with their own Fresnel terms; refraction goes
 * on with one, chosen among those the path still carries, whose direction the path then follows. */
__device__ __forceinline__ SInterface spectral_water(SEvaluatedSurface& s, SVec3 geom_normal, bool inside, SVec3 view,
                                                     SLight weight, int hero, SRng& rng)
{
    const float w[4] = {weight.rgb.x, weight.rgb.y, weight.rgb.z, weight.nir};
    SVec3 n = dot(s.bump_normal, view) > 0.0f ? s.bump_normal : geom_normal;
    float reflection[4], sum = 0.0f;
    int alive = 0;
    for (int k = 0; k < 4; ++k) {
        float ior = spectral_ior(s.ior, true, hero + 4 * k);
        reflection[k] = dielectric(n, view, inside ? ior : 1.0f / ior).reflection;
        if (w[k] > 0.0f) {
            sum += reflection[k];
            ++alive;
        }
    }
    int pick = min((int)(rng.uniform() * (float)alive), alive - 1), chosen = 0;
    for (int k = 0; k < 4; ++k)
        if (w[k] > 0.0f && pick-- == 0) chosen = k;
    const float mean = sum / (float)max(1, alive);
    s.ior = spectral_ior(s.ior, true, hero + 4 * chosen);
    SInterface result = dielectric(n, view, inside ? s.ior : 1.0f / s.ior);
    float up[4], down[4];
    for (int k = 0; k < 4; ++k) {
        up[k] = mean > 0.0f ? reflection[k] / mean : 0.0f;
        down[k] = k == chosen && mean < 1.0f ? (float)alive * (1.0f - reflection[k]) / (1.0f - mean) : 0.0f;
    }
    result.reflection = mean;
    result.reflection_filter = hero_light(up[0], up[1], up[2], up[3]);
    result.filter = result.filter * hero_light(down[0], down[1], down[2], down[3]);
    return result;
}

/* SSkyGpuView::finite_segment() for the hero bands, with the air's own thermal emission */
__device__ __noinline__ void spectral_segment(const SSkyGpuView& sky, const SpectralNode* nodes, int hero, SVec3d from,
                                              SVec3 dir, float len, SLight& result, SLight& weight)
{
    float z = (float)from.z, end = len, t = 0.0f;
    if (!(len > 0.0f) || (z >= sky.top && dir.z >= 0.0f)) return;
    if (z > sky.top) {
        float skip = (sky.top - z) / dir.z;
        z = sky.top;
        end -= skip;
    }
    if (!(end > 0.0f)) return;
    const SVec3 ph = atmo_phase(sky.p, dot(dir, sky.sun));
    int j;
    float unused;
    sky.height_interval(z, j, unused);
    if (dir.z < 0.0f && j > 0 && z <= nodes[j].z) --j;
    float tr[4] = {1.0f, 1.0f, 1.0f, 1.0f}, path[4] = {};
    while (t < end) {
        float boundary = end;
        if (dir.z > 1e-7f && j + 2 < sky.grid_count) boundary = fminf(end, (nodes[j + 1].z - z) / dir.z);
        else if (dir.z < -1e-7f && j > 0) boundary = fminf(end, (nodes[j].z - z) / dir.z);
        const SpectralNode& lo = nodes[j];
        const SpectralNode& hi = nodes[j + 1];
        float ds = boundary - t;
        if (ds > 0.0f) {
            float f = saturate((z + (t + 0.5f * ds) * dir.z - lo.z) / (hi.z - lo.z));
            for (int k = 0; k < 4; ++k) {
                int b = hero + 4 * k;
                float through;
                float w = tr[k] * atmo_path_length(lo.ext[b], ds, through);
                float solar = lerpf(lo.sunlight[b], hi.sunlight[b], f), diffuse = lerpf(lo.diffuse[b], hi.diffuse[b], f);
                path[k] += w * (solar * (lo.ray[b] * ph.x + lo.aer[b] * ph.y + lo.lft[b] * ph.z)
                                + diffuse * (lo.ray[b] + lo.aer[b] + lo.lft[b]) + lo.glow[b]);
                tr[k] *= through;
            }
        }
        t = fmaxf(t, boundary);
        if (t >= end) break;
        j += dir.z > 0.0f ? 1 : -1;
        if (j < 0 || j + 1 >= sky.grid_count) break;
    }
    result += weight * hero_light(path[0], path[1], path[2], path[3]);
    weight *= hero_light(tr[0], tr[1], tr[2], tr[3]);
}

/* segment_air() for the hero bands */
__device__ __forceinline__ void spectral_air(const SSkyGpuView& sky, const SpectralNode* nodes, int hero, SVec3d from,
                                             SVec3 dir, float dist, SLight& airlight, SLight& through)
{
    if (!sky.p.legacy_turbidity) {
        spectral_segment(sky, nodes, hero, from, dir, dist, airlight, through);
    } else if (sky.haze_density > 0.0f && dist > 0.0f) {
        auto haze = [&](int b) {
            return spectral_interpolate({0.86f, 1.0f, 1.24f}, 0.65f, band_nm(b)) * fminf(1.0f, 850.0f / band_nm(b));
        };
        through = attenuation(hero_light(haze(hero), haze(hero + 4), haze(hero + 8), haze(hero + 12)) * (sky.haze_density * dist));
        airlight = (SLight(1.0f) - through) * (sky.air * 0.65f + sky.clear_dome(from, dir) * 0.35f);
    }
}

/* SSkyGpuView::clear_sensor_segment() for the hero bands */
__device__ __forceinline__ void spectral_sensor_air(const SSkyGpuView& sky, const SpectralNode* nodes, int hero, SVec3d world,
                                                    SVec3 dir, SLight& airlight, SLight& through)
{
    const double dist = fmax(0.0, fmin((double)sky.sensor_z, 0.0) - world.z) / (double)fmaxf(0.002f, -dir.z);
    const SVec3d start = world - SVec3d(dir) * dist;
    if (start.z < (double)sky.sensor_z) sky.view_segment_table(sky.sensor, start, dir, true, airlight, through);
    if (dist > 0.0) spectral_segment(sky, nodes, hero, start, dir, (float)dist, airlight, through);
}

/* Adds the wave's hero bands to the 16-band image and turns each path's light into its share of RGB and 850 nm.
 * `share` is all samples over this hero set's. */
__global__ void wf_spectral_accum_kernel(WavefrontBuffers wf, uint32_t npix, uint32_t wave_k, float share) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= npix) return;
    for (uint32_t k = 0; k < wave_k; ++k) {
        uint32_t pid = k * npix + pix;
        const float4 r = wf.result[pid];
        const float falloff = wf.clarity_falloff[pid].w;
        float light[4] = {r.x, r.y, r.z, r.w};
        /* Tames glints of the sun as wf_accum_wave_kernel() does, judged by the bands below 1 um, where fires stay dim. */
        float peak = 0.0f;
        for (int h = 0; h < 3; ++h) peak = fmaxf(peak, light[h] * (kSunRgb / band_solar(wf.hero + 4 * h)));
        if (wf.depth_uv[pid].x > 0.0f && peak > 64.0f)
            for (int h = 0; h < 4 && wf.hero + 4 * h < kFirstThermalBand; ++h) light[h] *= compress_glint(peak);
        float bands[12] = {};
        for (int h = 0; h < 4; ++h) {
            int b = wf.hero + 4 * h;
            wf.acc_spectral[(size_t)pix * kSpectralBands + b] += light[h] * falloff * share;
            if (b < 12) bands[b] = light[h] * share / band_solar(b);
        }
        SVec3 rgb = spectrum12_to_linear_srgb(bands) * kSunRgb;
        wf.result[pid] = make_float4(rgb.x, rgb.y, rgb.z, bands[10] * kSunNir);
    }
}

/* A single wave's RGB can be negative, so the bounds apply to the finished mean only. */
__global__ void wf_spectral_finish_kernel(WavefrontBuffers wf, uint32_t npix, uint32_t spp) {
    uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= npix) return;
    for (int b = 0; b < kSpectralBands; ++b) wf.acc_spectral[(size_t)pix * kSpectralBands + b] /= (float)spp;
    for (int c = 0; c < 3; ++c) wf.acc_rgb[3u * pix + c] = fmaxf(0.0f, wf.acc_rgb[3u * pix + c]);
}

/* ----------------------------------------------------------------------------
 * Sky
 * ------------------------------------------------------------------------- */

/* The frame's sky in the hero bands. Solves the 16-band radiative transfer over the layers that
 * build_sky_and_clouds() laid out, along the same view angles. */
class SpectralSky {
public:
    ~SpectralSky() { release(); }

    uint64_t key = 0ULL;
    const SSkyGpuView& view(int hero) const { return views_[hero]; }
    const SpectralNode* nodes() const { return d_nodes_; }

    void release() {
        for (void* p : buffers_) cudaFree(p);
        buffers_.clear();
        d_nodes_ = nullptr;
        key = 0ULL;
    }

    bool build(const SSkyGpuView& base, const BigskySierraRenderParams& params) {
        release();
        n_ = base.grid_count;
        std::vector<SSkyNodeGpu> grid((size_t)n_);
        if (cudaMemcpy(grid.data(), base.grid, grid.size() * sizeof(SSkyNodeGpu), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        nodes_.assign((size_t)n_, {});
        radius_ = 6371000.0 + (double)params.atmo.site_elevation_m;
        for (int i = 0; i < n_; ++i) fill_layer(params.atmo, grid, i);

        horizon_.resize((size_t)n_);
        to_sun_.assign((size_t)n_ * (kSunAngles + 1), {});
        host_parallel_for(n_, 0, [&](int i) {
            horizon_[i] = grid[i].horizon;
            for (int a = 0; a <= kSunAngles; ++a) {
                double u = (double)a / kSunAngles, mu = horizon_[i] + (1.0 - horizon_[i]) * u * u;
                Bands depth{};
                march(i, mu, [&](int layer, float ds) {
                    for (int b = 0; b < kSpectralBands; ++b) depth[b] += ds * nodes_[layer].ext[b];
                });
                for (int b = 0; b < kSpectralBands; ++b) depth[b] = expf(-depth[b]);
                to_sun_[(size_t)i * (kSunAngles + 1) + a] = depth;
            }
            Bands sun = sunlight(i, base.sun.z);
            for (int b = 0; b < kSpectralBands; ++b) {
                float scatter = nodes_[i].ray[b] + nodes_[i].aer[b] + nodes_[i].lft[b];
                float scatter11 = nodes_[i].ray[11] + nodes_[i].aer[11] + nodes_[i].lft[11];
                float diffuse = b < 12 ? grid[i].diffuse[b] : grid[i].diffuse[11] * scatter / fmaxf(1e-20f, scatter11);
                nodes_[i].sunlight[b] = sun[b] * band_solar(b) * params.sky_intensity;
                nodes_[i].diffuse[b] = diffuse * band_solar(b) * params.sky_intensity;
            }
        });
        if (!upload(d_nodes_, nodes_)) return false;

        for (int h = 0; h < kHeroSets; ++h) {
            views_[h] = base;
            views_[h].p.fog_extinction_550 = 0.0f; /* folded into the layers */
            Bands air;
            for (int b = 0; b < kSpectralBands; ++b)
                air[b] = b >= kFirstThermalBand ? planck(band_nm(b), air_temperature(params.atmo.site_elevation_m))
                                                : spectral_interpolate(base.air.rgb / kSunRgb, base.air.nir / kSunNir, band_nm(b)) * band_solar(b);
            views_[h].air = pick(air, h);
        }
        const double up = (double)normalize(SVec3{(float)(params.cam_pos[0] - params.cam_look[0]), (float)(params.cam_pos[1] - params.cam_look[1]),
                                                  (float)(params.cam_pos[2] - params.cam_look[2])}).z;
        if (!build_table(base, &SSkyGpuView::sky, false, 0.0, params) ||
            !build_table(base, &SSkyGpuView::below_cloud, false, base.below_cloud_z, params) ||
            !build_table(base, &SSkyGpuView::sensor, true, up, params)) return false;
        for (int h = 0; h < kHeroSets; ++h) {
            std::vector<SSkyNodeGpu> hero = grid;
            for (int i = 0; i < n_; ++i) {
                Bands sun = sunlight(i, base.sun.z);
                for (int b = 0; b < kSpectralBands; ++b) sun[b] *= band_solar(b) * params.sun_intensity;
                hero[i].direct = pick(sun, h);
            }
            SSkyNodeGpu* d = nullptr;
            if (!upload(d, hero)) return false;
            views_[h].grid = d;
            if (base.has_clouds) light_clouds(views_[h].clouds, base, params, h);
        }
        nodes_.clear();
        to_sun_.clear();
        return true;
    }

private:
    static constexpr int kSunAngles = 128;
    static constexpr float kNirAlbedo = 0.9f; /* single scattering, of aerosol at 950 nm */
    using Bands = std::array<float, kSpectralBands>;

    template <class T> bool upload(T*& d, const std::vector<T>& h) {
        if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess) return false;
        buffers_.push_back(d);
        return cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    static SLight pick(const Bands& s, int hero) { return {{s[hero], s[hero + 4], s[hero + 8]}, s[hero + 12]}; }

    /* US Standard Atmosphere up to the tropopause, isothermal above */
    static float air_temperature(float asl) { return fmaxf(216.65f, 288.15f - 0.0065f * asl); }

    void fill_layer(const BigskySierraAtmoSpec& p, const std::vector<SSkyNodeGpu>& grid, int i) {
        SpectralNode& n = nodes_[i];
        const SSkyNodeGpu& g = grid[i];
        n.z = g.z;
        for (int b = 0; b < 12; ++b) {
            n.ext[b] = g.ext[b];
            n.ray[b] = g.ray[b];
            n.aer[b] = g.aer[b];
            n.lft[b] = g.lft[b];
        }
        if (i + 1 >= n_) return;
        const float z0 = g.z, z1 = grid[i + 1].z, dz = z1 - z0;
        /* Fraction of an exponential column per metre of this layer */
        auto column = [&](float scale) { return (expf(-z0 / scale) - expf(-z1 / scale)) / dz; };
        const float water = p.pwv_g_cm2;
        /* Vertical depth of the window's trace gases and water vapour, and the share of aerosol extinction that scatters */
        const float gas[4] = {0.045f, 0.030f, 0.060f, 0.040f};
        const float vapour[4] = {0.008f * sqrtf(water), 0.035f * powf(water, 0.6f), 0.040f * powf(water, 0.7f),
                                 0.060f * water + 0.015f * water * water};
        const float albedo[4] = {0.90f, 0.85f, 0.60f, 0.40f};
        for (int k = 0; k < 4; ++k) {
            const int b = 12 + k;
            const float ratio = band_nm(b) / band_nm(11);
            const float aerosol = g.aer[11] / kNirAlbedo * powf(ratio, -p.angstrom_alpha);
            const float lofted = g.lft[11] / kNirAlbedo * powf(ratio, -p.lofted_angstrom);
            n.ray[b] = g.ray[11] * powf(ratio, -4.08f);
            n.aer[b] = albedo[k] * aerosol;
            n.lft[b] = albedo[k] * lofted;
            n.ext[b] = n.ray[b] + aerosol + lofted + gas[k] * column(8000.0f) + vapour[k] * column(2100.0f);
        }
        if (p.fog_extinction_550 > 0.0f && z0 < p.fog_top_z_m) {
            const float h = p.fog_falloff_m, top = fminf(z1, p.fog_top_z_m), cut = expf(-p.fog_top_z_m / h);
            const float a = fmaxf(0.0f, z0);
            const float mean = (h * (expf(-a / h) - expf(-top / h)) - cut * (top - a)) / ((1.0f - cut) * dz);
            for (int b = 0; b < kSpectralBands; ++b) {
                n.ext[b] += p.fog_extinction_550 * mean;
                n.aer[b] += p.fog_extinction_550 * mean * (b < 12 ? 1.0f : albedo[b - 12]);
            }
        }
        const float kelvin = air_temperature(p.site_elevation_m + 0.5f * (z0 + z1));
        for (int b = kFirstThermalBand; b < kSpectralBands; ++b)
            n.glow[b] = fmaxf(0.0f, n.ext[b] - n.ray[b] - n.aer[b] - n.lft[b]) * planck(band_nm(b), kelvin);
    }

    /* Visits the layers a ray from node `start` crosses on its way out of the atmosphere. */
    template <class Step> void march(int start, double mu, Step&& step) const {
        const double r = radius_ + nodes_[start].z, impact2 = r * r * (1.0 - mu * mu);
        double x = r * mu;
        int j = start;
        while (x < 0.0 && j > 0) {
            double lower = radius_ + nodes_[j - 1].z, d = lower * lower - impact2;
            if (j == 1 || d < 0.0) { /* the lowest point lies in this layer */
                step(j - 1, (float)(-2.0 * x));
                x = -x;
                break;
            }
            double y = -sqrt(d);
            step(--j, (float)(y - x));
            x = y;
        }
        x = fabs(x);
        for (; j + 1 < n_; ++j) {
            double upper = radius_ + nodes_[j + 1].z, y = sqrt(fmax(0.0, upper * upper - impact2));
            step(j, (float)fmax(0.0, y - x));
            x = y;
        }
    }

    Bands sunlight(int i, float mu) const {
        Bands s{};
        if (mu < horizon_[i]) return s;
        float t = sqrtf(saturate((mu - horizon_[i]) / (1.0f - horizon_[i]))) * kSunAngles;
        int a = std::min((int)t, kSunAngles - 1);
        const Bands& lo = to_sun_[(size_t)i * (kSunAngles + 1) + a];
        const Bands& hi = to_sun_[(size_t)i * (kSunAngles + 1) + a + 1];
        for (int b = 0; b < kSpectralBands; ++b) s[b] = lerpf(lo[b], hi[b], t - (float)a);
        return s;
    }

    /* `parameter` is the height where a downward table stops, or the sensor direction's height for upward ones. */
    bool build_table(const SSkyGpuView& base, SViewTableGpu SSkyGpuView::*which, bool upward, double parameter,
                     const BigskySierraRenderParams& params)
    {
        const SViewTableGpu shape = base.*which;
        if (!shape.data) return true;
        const size_t total = (size_t)shape.rows * (size_t)(shape.angles + 1) * (size_t)shape.azimuths;
        std::vector<SViewColumnGpu> hero[kHeroSets];
        for (auto& h : hero) h.resize(total);
        const SVec3 eye = normalize(SVec3{(float)(params.cam_pos[0] - params.cam_look[0]), (float)(params.cam_pos[1] - params.cam_look[1]),
                                          (float)(params.cam_pos[2] - params.cam_look[2])});
        const double limit = upward ? base.sensor_z : parameter > 0.0 ? parameter : 1e30;
        host_parallel_for((int)total, 0, [&](int index) {
            const int az = index % shape.azimuths, row = index / shape.azimuths / (shape.angles + 1);
            const int angle = index / shape.azimuths % (shape.angles + 1);
            const float u = shape.angles ? (float)angle / shape.angles : 0.0f;
            const double mu = shape.angles ? u * u : saturate((float)parameter);
            double alignment = upward ? dot(eye, base.sun) : mu * base.sun.z;
            if (shape.azimuths > 1)
                alignment += sqrt(fmax(0.0, (1.0 - mu * mu) * (1.0 - base.sun.z * base.sun.z))) * (2.0 * az / (shape.azimuths - 1) - 1.0);

            /* From the ground up. An upward table looks down through the same layers, so what each adds is dimmed by the
             * layers above it and not by those below. */
            const double r = radius_ + nodes_[row].z, impact2 = r * r * (1.0 - mu * mu);
            auto distance = [&](double z) { return sqrt(fmax(0.0, (radius_ + z) * (radius_ + z) - impact2)) - r * mu; };
            Bands ray{}, aer{}, lft{}, multiple{}, through;
            through.fill(1.0f);
            double t = 0.0;
            for (int j = row; j + 1 < n_ && nodes_[j].z < limit; ++j) {
                const SpectralNode& lo = nodes_[j];
                const SpectralNode& hi = nodes_[j + 1];
                const double top = fmin((double)hi.z, limit), end = j == row && top <= lo.z ? t : distance(top);
                const float ds = (float)fmax(0.0, end - t), mid = (float)(0.5 * (lo.z + top));
                const float local = (float)((r * base.sun.z + 0.5 * (t + end) * alignment) / (radius_ + mid));
                const float f = saturate((mid - lo.z) / (hi.z - lo.z));
                const Bands below = sunlight(j, local), above = sunlight(j + 1, local);
                for (int b = 0; b < kSpectralBands; ++b) {
                    float passed;
                    const float length = atmo_path_length(lo.ext[b], ds, passed);
                    const float w = upward ? length : through[b] * length;
                    const float solar = w * lerpf(below[b], above[b], f) * band_solar(b) * params.sky_intensity;
                    const float added = w * (lerpf(lo.diffuse[b], hi.diffuse[b], f) * (lo.ray[b] + lo.aer[b] + lo.lft[b]) + lo.glow[b]);
                    const float dim = upward ? passed : 1.0f;
                    ray[b] = ray[b] * dim + solar * lo.ray[b];
                    aer[b] = aer[b] * dim + solar * lo.aer[b];
                    lft[b] = lft[b] * dim + solar * lo.lft[b];
                    multiple[b] = multiple[b] * dim + added;
                    through[b] *= passed;
                }
                t = end;
            }
            for (int h = 0; h < kHeroSets; ++h)
                hero[h][index] = {pick(ray, h), pick(aer, h), pick(lft, h), pick(multiple, h), pick(through, h)};
        });
        for (int h = 0; h < kHeroSets; ++h) {
            SViewColumnGpu* d = nullptr;
            if (!upload(d, hero[h])) return false;
            (views_[h].*which).data = d;
        }
        return true;
    }

    /* Droplets scatter all bands up to 850 nm alike and absorb some of the SWIR. In the thermal bands a cloud is a black
     * body at its base's temperature, which the cloud walk returns when every way out of the cloud has that radiance. */
    void light_clouds(SCloudGpuView& clouds, const SSkyGpuView& base, const BigskySierraRenderParams& params, int hero) {
        const float z = clouds.has_cumulus ? clouds.base_z : clouds.cirrus_z;
        const float height = clouds.has_cumulus ? z + 0.45f * clouds.thick : z;
        int i = 0;
        while (i + 2 < n_ && nodes_[i + 1].z <= height) ++i;
        const Bands lo = sunlight(i, base.sun.z), hi = sunlight(i + 1, base.sun.z);
        const float f = saturate((height - nodes_[i].z) / (nodes_[i + 1].z - nodes_[i].z));
        Bands sun{}, sky{}, ground{};
        for (int b = 0; b < kSpectralBands; ++b) {
            if (b >= kFirstThermalBand) {
                sky[b] = ground[b] = planck(band_nm(b), air_temperature(params.atmo.site_elevation_m + z));
                continue;
            }
            const float solar = band_solar(b), kept = b == 12 ? 0.8f : b == 13 ? 0.65f : 1.0f;
            const SCloudGpuView& c = base.clouds;
            sun[b] = kept * lerpf(lo[b], hi[b], f) * solar * params.sun_intensity;
            sky[b] = kept * spectral_interpolate(c.sky_rgb / kSunRgb, c.sky_nir / kSunNir, band_nm(b)) * solar;
            ground[b] = kept * spectral_interpolate(c.ground_rgb / kSunRgb, c.ground_nir / kSunNir, band_nm(b)) * solar;
        }
        auto put = [&](const Bands& s, SVec3& rgb, float& nir) {
            SLight l = pick(s, hero);
            rgb = l.rgb;
            nir = l.nir;
        };
        put(sun, clouds.sun_rgb, clouds.sun_nir);
        put(sky, clouds.sky_rgb, clouds.sky_nir);
        put(ground, clouds.ground_rgb, clouds.ground_nir);
    }

    std::vector<void*> buffers_;
    SpectralNode* d_nodes_ = nullptr;
    SSkyGpuView views_[kHeroSets]{};
    std::vector<SpectralNode> nodes_;
    std::vector<Bands> to_sun_;
    std::vector<float> horizon_;
    double radius_ = 0.0;
    int n_ = 0;
};

#endif /* SIERRA_SPECTRAL16_CUH */
