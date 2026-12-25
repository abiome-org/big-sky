#pragma once

/* ============================================================================
 * BigSky 1:1 CUDA Port of src/render/bsdf.hpp + AgX / sRGB / show_foam
 *
 * Exact 33x33 Kulla-Conty DirectionalAlbedo LUT in __constant__ GPU memory,
 * Heitz GGX VNDF, anisotropic axes, waxy coat, reciprocal diffuse subsurface,
 * two-sided backlit ThinFoliage BTDF, parallel-pane ThinGlass series,
 * Snell Water + Beer-Lambert transmission, and exact AgX tone mapping.
 * ============================================================================ */

#include "sierra_material_1to1.cuh"

namespace sierra_cuda {

__host__ __device__ __forceinline__ float square(float x) { return x * x; }
__host__ __device__ __forceinline__ float fifth(float x) { return x * square(square(x)); }
__host__ __device__ __forceinline__ float power_weight(float a, float b) {
    float a2 = square(a);
    return a2 / (a2 + square(b));
}

__host__ __device__ __forceinline__ float radical_inverse(uint32_t index) {
    float result = 0.0f;
    for (float place = 0.5f; index; index >>= 1, place *= 0.5f) {
        result += (float)(index & 1u) * place;
    }
    return result;
}

__host__ __device__ __forceinline__ float smith_g1(float cosine, float alpha) {
    float a2 = square(alpha);
    return 2.0f * cosine / (cosine + sqrtf(a2 + (1.0f - a2) * square(cosine)));
}

/* Heitz's visible GGX normal sampling in a frame stretched to unit roughness. */
__host__ __device__ __forceinline__ SVec3 visible_normal(SVec3 view, SVec2 alpha, SVec2 disk) {
    SVec3 v = normalize(SVec3{view.x * alpha.x, view.y * alpha.y, view.z});
    SVec3 x = v.z < 0.999999f ? normalize(SVec3{-v.y, v.x, 0.0f}) : SVec3{1.0f, 0.0f, 0.0f};
    float y = lerpf(sqrtf(fmaxf(0.0f, 1.0f - square(disk.x))), disk.y, 0.5f * (1.0f + v.z));
    SVec3 h = x * disk.x + cross(v, x) * y + v * sqrtf(fmaxf(0.0f, 1.0f - square(disk.x) - square(y)));
    return normalize(SVec3{h.x * alpha.x, h.y * alpha.y, fmaxf(0.0f, h.z)});
}

/* ============================================================================
 * 33x33 DirectionalAlbedo Kulla-Conty Multiple-Scattering LUT (4.5 KB __constant__)
 * ============================================================================ */

struct SDirectionalAlbedo {
    static constexpr int N = 32;
    float e[N + 1][N + 1];
    float avg[N + 1];

    __host__ inline void build_host() {
        for (int j = 0; j <= N; ++j) {
            avg[j] = 0.0f;
            float alpha = fmaxf(0.001f, (float)j / (float)N);
            for (int i = 0; i <= N; ++i) {
                float z = fmaxf(0.001f, (float)i / (float)N);
                SVec3 v{sqrtf(1.0f - z * z), 0.0f, z};
                float acc = 0.0f;
                for (int k = 0; k < 512; ++k) {
                    float r = sqrtf(((float)k + 0.5f) / 512.0f);
                    float a = (float)k * 2.39996323f;
                    SVec3 h = visible_normal(v, SVec2(alpha), {r * cosf(a), r * sinf(a)});
                    float nl = 2.0f * dot(v, h) * h.z - z;
                    if (nl > 0.0f) acc += smith_g1(nl, alpha) / 512.0f;
                }
                e[j][i] = acc;
                avg[j] += acc * z * (float)(i == N ? 1 : 2) / (float)N;
            }
        }
    }

    __host__ __device__ __forceinline__ float get(float alpha, float z) const {
        float x = saturate(z) * (float)N;
        float y = alpha * (float)N;
        int i = (int)x;
        if (i > N - 1) i = N - 1;
        int j = (int)y;
        if (j > N - 1) j = N - 1;
        float fx = x - (float)i;
        float fy = y - (float)j;
        return lerpf(lerpf(e[j][i], e[j][i + 1], fx),
                     lerpf(e[j + 1][i], e[j + 1][i + 1], fx), fy);
    }

    __host__ __device__ __forceinline__ float average(float alpha) const {
        float y = alpha * (float)N;
        int j = (int)y;
        if (j > N - 1) j = N - 1;
        return lerpf(avg[j], avg[j + 1], y - (float)j);
    }
};

/* Constant-memory resident DirectionalAlbedo LUT (initialized once via cudaMemcpyToSymbol) */
static __constant__ SDirectionalAlbedo c_sierra_dir_albedo;

/* ============================================================================
 * BSDF Evaluation & Importance Sampling (Exact 1:1 Port of src/render/bsdf.hpp)
 * ============================================================================ */

struct SScatter {
    SVec3  dir;
    SLight weight;
    float  pdf;
    __host__ __device__ __forceinline__ SScatter() : dir(), weight(), pdf(0.0f) {}
    __host__ __device__ __forceinline__ SScatter(SVec3 d, SLight w, float p) : dir(d), weight(w), pdf(p) {}
};

struct SBsdf {
    SBasis frame;
    SVec3  v, ng;
    SLight f0, diffuse, through, compensation;
    SVec2  axes;
    float  alpha, coat_alpha, coat, dielectric, subsurface;
    float  p_coat, p_spec, p_trans;

    struct Lobe {
        SLight value;
        float  pdf;
    };

    __device__ __forceinline__ static float masking(SVec3 w, SVec2 a) {
        return 2.0f * w.z / (w.z + sqrtf(square(a.x * w.x) + square(a.y * w.y) + square(w.z)));
    }

    __device__ __forceinline__ Lobe ggx(SVec2 a, SLight base, SVec3 h, float vh, SVec3 l) const {
        float d = kInvPi / (a.x * a.y * square(square(h.x / a.x) + square(h.y / a.y) + square(h.z)));
        float pdf = d * masking(v, a) / (4.0f * v.z);
        SLight fresnel = base + (SLight(1.0f) - base) * fifth(1.0f - vh);
        return {fresnel * (pdf * masking(l, a)), pdf};
    }

    __device__ inline void init(const SEvaluatedSurface& s, SVec3 geom_normal, SVec3 view) {
        frame = SBasis::from_normal(s.bump_normal);
        subsurface = saturate(s.subsurface);
        float stretch = clampf(s.anisotropy, -1.0f, 1.0f);
        if (stretch != 0.0f) {
            SVec3 t = s.tangent - frame.normal * dot(s.tangent, frame.normal);
            if (length_sq(t) > 1e-10f) {
                frame.tangent = normalize(t);
                frame.bitangent = cross(frame.normal, frame.tangent);
            }
        }
        ng = geom_normal;
        v = frame.to_local(view);
        v.z = fmaxf(v.z, 1e-5f);
        float metal = saturate(s.metallic);
        dielectric = square((s.ior - 1.0f) / (s.ior + 1.0f));
        SLight color(s.albedo, s.nir_reflectance);
        alpha = clampf(square(s.roughness), 0.001f, 1.0f);
        float aspect = sqrtf(1.0f - 0.84f * fabsf(stretch));
        axes = {fminf(1.0f, alpha / aspect), alpha * aspect};
        if (stretch < 0.0f) {
            float tmp = axes.x;
            axes.x = axes.y;
            axes.y = tmp;
        }
        coat_alpha = clampf(square(s.coat_roughness), 0.001f, 1.0f);
        coat = saturate(s.coat_weight);
        f0 = SLight(dielectric * (1.0f - metal)) + color * metal;
        diffuse = color * (1.0f - metal);
        if (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
            through = SLight(s.transmittance, s.nir_transmittance);
        } else {
            through = SLight{};
        }

        alpha = fminf(axes.x, axes.y);
        float avg = c_sierra_dir_albedo.average(alpha);
        SLight favg = f0 + (SLight(1.0f) - f0) * (1.0f / 21.0f);
        compensation = (favg * favg * avg) / (SLight(1.0f) - favg * (1.0f - avg))
                     * ((1.0f - c_sierra_dir_albedo.get(alpha, v.z)) * (1.0f - fabsf(stretch)) / fmaxf(1e-5f, 1.0f - avg));

        p_coat = 0.18f * coat;
        p_spec = (1.0f - p_coat) * lerpf(0.24f, 0.85f, metal);
        p_trans = (1.0f - p_coat - p_spec) * through.peak() / fmaxf(1e-6f, diffuse.peak() + through.peak());
    }

    __device__ inline SScatter evaluate(SVec3 dir) const {
        SVec3 l = frame.to_local(dir);
        if (l.z * dot(dir, ng) <= 0.0f) return SScatter{};
        float nl = fabsf(l.z);
        float cos_pdf = nl * kInvPi;
        float grazing = fifth(1.0f - saturate(fminf(nl, v.z)));
        float fc = 0.04f + 0.96f * grazing;
        float base = (1.0f - coat * fc) * (1.0f - dielectric) * (1.0f - grazing);
        float lateral = v.x * l.x + v.y * l.y;
        float wrap = (v.z - 2.0f / 3.0f) * (nl - 2.0f / 3.0f);
        float phase = 1.0f + subsurface * ((l.z < 0.0f ? -lateral : lateral) - wrap) * 0.68f;
        if (l.z < 0.0f) return {dir, through * (cos_pdf * base * phase), p_trans * cos_pdf};
        SVec3 h = normalize(v + l);
        float vh = saturate(dot(v, h));
        Lobe spec = ggx(axes, f0, h, vh, l);
        SLight multi = compensation * (1.0f - c_sierra_dir_albedo.get(alpha, nl));
        SLight value = (spec.value + multi * cos_pdf) * (1.0f - coat * fc) + diffuse * (base * cos_pdf * phase);
        float pdf = p_spec * spec.pdf + (1.0f - p_spec - p_coat - p_trans) * cos_pdf;
        if (coat > 0.0f) {
            Lobe wax = ggx(SVec2(coat_alpha), SLight(0.04f), h, vh, l);
            value += wax.value * coat;
            pdf += wax.pdf * p_coat;
        }
        return {dir, value, pdf};
    }

    __device__ inline SScatter sample(SRng& rng) const {
        float u = rng.uniform();
        SVec3 l;
        if (u < p_coat + p_spec) {
            SVec3 h = visible_normal(v, u < p_coat ? SVec2(coat_alpha) : axes, rng.disk());
            l = h * (2.0f * dot(h, v)) - v;
            if (l.z <= 0.0f) return SScatter{};
        } else {
            l = rng.cosine_hemisphere();
            if (u < p_coat + p_spec + p_trans) l.z = -l.z;
        }
        SScatter result = evaluate(frame.to_world(l));
        if (result.pdf > 0.0f) result.weight = result.weight * (1.0f / result.pdf);
        else result.weight = SLight{};
        return result;
    }
};

/* ============================================================================
 * Dielectric Interface (ThinGlass Parallel Pane Series + Snell Water + Foam)
 * ============================================================================ */

struct SInterface {
    float  reflection;
    SVec3  reflected;
    SVec3  transmitted;
    SLight filter;
    SLight reflection_filter;
};

__host__ __device__ __forceinline__ SLight transmission(SLight unit, float distance) {
    float n = unit.nir > 0.0f ? powf(unit.nir, distance) : (distance == 0.0f ? 1.0f : 0.0f);
    return {pow_v(unit.rgb, distance), n};
}

__host__ __device__ __forceinline__ SInterface dielectric(SVec3 n, SVec3 view, float eta) {
    float ci = saturate(dot(n, view));
    float ct2 = 1.0f - square(eta) * (1.0f - ci * ci);
    SInterface result;
    result.reflection = 1.0f;
    result.reflected = n * (2.0f * ci) - view;
    result.transmitted = {0.0f, 0.0f, 0.0f};
    result.filter = SLight(1.0f);
    result.reflection_filter = SLight(1.0f);
    if (ct2 <= 0.0f) return result;
    float ct = sqrtf(ct2);
    result.reflection = 0.5f * (square((eta * ci - ct) / (eta * ci + ct)) +
                                square((ci - eta * ct) / (ci + eta * ct)));
    result.transmitted = n * (eta * ci - ct) - view * eta;
    result.filter = SLight(square(eta));
    return result;
}

__host__ __device__ __forceinline__ SInterface eval_interface(
    const SEvaluatedSurface& s, SVec3 geom_normal, bool inside, SVec3 view)
{
    bool glass = (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS);
    SVec3 n = dot(s.bump_normal, view) > 0.0f ? s.bump_normal : geom_normal;
    float eta = (!glass && inside) ? s.ior : (1.0f / s.ior);
    SInterface result = dielectric(n, view, eta);
    float f = result.reflection;
    if (!glass || f >= 1.0f) return result;
    float ct = -dot(n, result.transmitted);
    SLight t = transmission({s.transmittance, s.nir_transmittance}, 1.0f / ct);
    SLight series = t / (SLight(1.0f) - t * t * square(f));
    result.reflection = 2.0f * f / (1.0f + f);
    result.reflection_filter = (SLight(1.0f) + series * t * square(1.0f - f)) * (0.5f * (1.0f + f));
    result.transmitted = -view;
    result.filter = series * (1.0f - square(f));
    return result;
}

__host__ __device__ __forceinline__ void show_foam(SEvaluatedSurface& s) {
    s.mat_class = BIGSKY_SIERRA_MAT_CLASS_OPAQUE_DIELECTRIC;
    s.albedo = SVec3{1.0f, 0.992f, 0.968f} * s.coat_roughness;
    s.nir_reflectance = 0.62f * s.coat_roughness;
    s.transmittance = {0.0f, 0.0f, 0.0f};
    s.nir_transmittance = 0.0f;
    s.coat_weight = 0.0f;
    s.subsurface = 0.0f;
    s.roughness = 0.42f;
}

/* ============================================================================
 * AgX Filmic Tone Mapping, sRGB Encoding, & LWIR Helpers (1:1 renderer.cpp)
 * ============================================================================ */

__host__ __device__ __forceinline__ float agx_curve(float x) {
    float t = saturate((log2f(fmaxf(1e-8f, x)) + 12.47393f) / 16.5f);
    return saturate((((((15.5f * t - 40.14f) * t + 31.96f) * t - 6.868f) * t + 0.4298f) * t + 0.1191f) * t - 0.00232f);
}

__host__ __device__ __forceinline__ SVec3 agx(SVec3 c) {
    SVec3 inset{
        dot(c, SVec3{0.842479f, 0.0784336f, 0.0792237f}),
        dot(c, SVec3{0.0423282f, 0.878469f, 0.0791661f}),
        dot(c, SVec3{0.0423757f, 0.0784336f, 0.879143f})
    };
    SVec3 t{agx_curve(inset.x), agx_curve(inset.y), agx_curve(inset.z)};
    SVec3 outset{
        dot(t, SVec3{1.196879f, -0.098021f, -0.099030f}),
        dot(t, SVec3{-0.0528969f, 1.151903f, -0.098961f}),
        dot(t, SVec3{-0.0529716f, -0.0980435f, 1.151073f})
    };
    return pow_v(outset, 2.2f);
}

__host__ __device__ __forceinline__ SVec3 srgb(SVec3 linear) {
    auto encode = [](float v) -> float {
        return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
    };
    return {encode(linear.x), encode(linear.y), encode(linear.z)};
}

__host__ __device__ __forceinline__ float lwir_radiance(float kelvin) {
    float k = fmaxf(150.0f, kelvin);
    return 1.0f / fmaxf(1e-8f, expf(1308.0f / k) - 1.0f);
}

__host__ __device__ __forceinline__ float lwir_kelvin(float radiance) {
    return 1308.0f / logf(1.0f + 1.0f / fmaxf(1e-8f, radiance));
}

} // namespace sierra_cuda
