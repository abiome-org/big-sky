#pragma once

#include "scene.hpp"
#include "sky.hpp"

namespace sierra::render {

inline float square(float x) { return x*x; }
inline float fifth(float x) { return x*square(square(x)); }
inline float smith_g1(float cosine, float alpha) {
    return 2*cosine/(cosine+std::sqrt(square(alpha)+(1-square(alpha))*square(cosine)));
}

// Heitz's visible GGX normal sampling in a frame stretched to unit roughness.
inline Vec3 visible_normal(Vec3 view, Vec2 alpha, Vec2 disk) {
    Vec3 v = normalize(Vec3{view.x*alpha.x,view.y*alpha.y,view.z});
    Vec3 x = v.z < 0.999999f ? normalize(Vec3{-v.y,v.x,0}) : Vec3{1,0,0};
    float y = lerpf(std::sqrt(std::max(0.f,1-square(disk.x))),disk.y,0.5f*(1+v.z));
    Vec3 h = x*disk.x + cross(v,x)*y + v*std::sqrt(std::max(0.f,1-square(disk.x)-square(y)));
    return normalize(Vec3{h.x*alpha.x,h.y*alpha.y,std::max(0.f,h.z)});
}

// Directional and cosine-weighted average albedo of a white GGX reflector.
// In the visible-normal measure the single-scatter integral reduces to G1(L).
class DirectionalAlbedo {
    static constexpr int n = 32;
    float e[n+1][n+1]{}, avg[n+1]{};
public:
    DirectionalAlbedo() {
        for (int j=0; j<=n; ++j) {
            float alpha = std::max(0.001f,float(j)/n);
            for (int i=0; i<=n; ++i) {
                float z = std::max(0.001f,float(i)/n);
                Vec3 v{std::sqrt(1-z*z),0,z};
                for (int k=0; k<512; ++k) {
                    float r = std::sqrt((k+0.5f)/512), a = k*2.39996323f;
                    Vec3 h = visible_normal(v,Vec2(alpha),{r*std::cos(a),r*std::sin(a)});
                    float nl = 2*dot(v,h)*h.z-z;
                    if (nl > 0) e[j][i] += smith_g1(nl,alpha)/512;
                }
                avg[j] += e[j][i]*z*(i == n ? 1 : 2)/n;
            }
        }
    }
    float get(float alpha, float z) const {
        float x = saturate(z)*n, y = alpha*n;
        int i = std::min(n-1,int(x)), j = std::min(n-1,int(y));
        return lerpf(lerpf(e[j][i],e[j][i+1],x-i),lerpf(e[j+1][i],e[j+1][i+1],x-i),y-j);
    }
    float average(float alpha) const {
        float y = alpha*n;
        int j = std::min(n-1,int(y));
        return lerpf(avg[j],avg[j+1],y-j);
    }
};

struct Scatter {
    Vec3 dir;
    Light weight;
    float pdf = 0;
};

class Bsdf {
    const DirectionalAlbedo& energy;
    Basis frame;
    Vec3 v, ng;
    Light f0, diffuse, through, compensation;
    Vec2 axes;
    float alpha, coat_alpha, coat, dielectric, subsurface;
    float p_coat, p_spec, p_trans;

    struct Lobe { Light value; float pdf; };

    static float masking(Vec3 w, Vec2 a) {
        return 2*w.z/(w.z+std::sqrt(square(a.x*w.x)+square(a.y*w.y)+square(w.z)));
    }

    Lobe ggx(Vec2 a, Light base, Vec3 h, float vh, Vec3 l) const {
        // Same stretched slopes and visible-normal Jacobian as sample().
        float d = kInvPi/(a.x*a.y*square(square(h.x/a.x)+square(h.y/a.y)+square(h.z)));
        float pdf = d*masking(v,a)/(4*v.z);
        Light fresnel = base+(Light(1)-base)*fifth(1-vh);
        return {fresnel*(pdf*masking(l,a)),pdf};
    }

public:
    Bsdf(const Hit& hit, Vec3 view, const DirectionalAlbedo& lut) : energy(lut) {
        const auto& s = hit.surface;
        frame = Basis::from_normal(s.bump_normal);
        subsurface = saturate(s.subsurface);
        float stretch = clampf(s.anisotropy,-1,1);
        if (stretch != 0) {
            Vec3 t = s.tangent-frame.normal*dot(s.tangent,frame.normal);
            if (length_sq(t)>1e-10f) {
                frame.tangent = normalize(t);
                frame.bitangent = cross(frame.normal,frame.tangent);
            }
        }
        ng = hit.normal;
        v = frame.to_local(view);
        v.z = std::max(v.z,1e-5f);
        float metal = saturate(s.metallic);
        dielectric = square((s.ior-1)/(s.ior+1));
        Light color(s.albedo,s.nir_reflectance);
        alpha = clampf(square(s.roughness),0.001f,1);
        float aspect = std::sqrt(1-.84f*std::abs(stretch));
        axes = {std::min(1.f,alpha/aspect),alpha*aspect};
        if (stretch < 0) std::swap(axes.x,axes.y);
        coat_alpha = clampf(square(s.coat_roughness),0.001f,1);
        coat = saturate(s.coat_weight);
        f0 = Light(dielectric*(1-metal))+color*metal;
        diffuse = color*(1-metal);
        if (s.mat_class == MaterialClass::ThinFoliage)
            through = Light(s.transmittance,s.nir_transmittance);

        // Kulla-Conty multiple scattering with the Schlick hemispherical mean.
        // The isotropic table bounds the return conservatively at the
        // narrower roughness. Fade its approximation for elongated lobes.
        alpha = std::min(axes.x,axes.y);
        float avg = energy.average(alpha);
        Light favg = f0+(Light(1)-f0)*(1.f/21);
        compensation = favg*favg*avg/(Light(1)-favg*(1-avg))
                     *((1-energy.get(alpha,v.z))*(1-std::abs(stretch))/std::max(1e-5f,1-avg));

        p_coat = 0.18f*coat;
        p_spec = (1-p_coat)*lerpf(0.24f,0.85f,metal);
        p_trans = (1-p_coat-p_spec)*through.peak()/std::max(1e-6f,diffuse.peak()+through.peak());
    }

    // Returns f * |N.L|, including the probability density of the full mixture.
    Scatter evaluate(Vec3 dir) const {
        Vec3 l = frame.to_local(dir);
        if (l.z*dot(dir,ng) <= 0) return {};
        float nl = std::abs(l.z);
        float cos_pdf = nl*kInvPi;
        float grazing = fifth(1-saturate(std::min(nl,v.z)));
        float fc = 0.04f+0.96f*grazing;
        float base = (1-coat*fc)*(1-dielectric)*(1-grazing);
        // Reciprocal first-order diffuse phase. The tangent terms and
        // |cos(theta)| - 2/3 integrate to zero in the cosine measure. A
        // thin sheet wraps the lobe onto the back using its measured BTDF
        // budget, while opaque materials only redistribute reflected light.
        float lateral = v.x*l.x+v.y*l.y;
        float wrap = (v.z-2.f/3)*(nl-2.f/3);
        float phase = 1+subsurface*((l.z < 0 ? -lateral : lateral)-wrap)*.68f;
        if (l.z < 0) return {dir,through*(cos_pdf*base*phase),p_trans*cos_pdf};
        Vec3 h = normalize(v+l);
        float vh = saturate(dot(v,h));
        auto spec = ggx(axes,f0,h,vh,l);
        Light multi = compensation*(1-energy.get(alpha,nl));
        Light value = (spec.value + multi*cos_pdf)*(1-coat*fc)+diffuse*(base*cos_pdf*phase);
        float pdf = p_spec*spec.pdf+(1-p_spec-p_coat-p_trans)*cos_pdf;
        if (coat > 0) {
            auto wax = ggx(Vec2(coat_alpha),Light(0.04f),h,vh,l);
            value += wax.value*coat;
            pdf += wax.pdf*p_coat;
        }
        return {dir,value,pdf};
    }

    Scatter sample(Rng& rng) const {
        float u = rng.uniform();
        Vec3 l;
        if (u < p_coat+p_spec) {
            Vec3 h = visible_normal(v,u < p_coat ? Vec2(coat_alpha) : axes,rng.disk());
            l = h*(2*dot(h,v))-v;
            if (l.z <= 0) return {};
        } else {
            l = rng.cosine_hemisphere();
            if (u < p_coat+p_spec+p_trans) l.z = -l.z;
        }
        Scatter result = evaluate(frame.to_world(l));
        if (result.pdf > 0) result.weight = result.weight*(1/result.pdf);
        else result.weight = {};
        return result;
    }
};

struct Interface {
    float reflection;
    Vec3 reflected, transmitted;
    Light filter;
    Light reflection_filter{1};
};

inline Light transmission(Light unit, float distance) {
    return {pow_v(unit.rgb,distance),std::pow(unit.nir,distance)};
}

// eta is the incident IOR divided by the transmitted IOR. Along a camera
// path the solid angle changes at each refracting boundary.
inline Interface dielectric(Vec3 n, Vec3 view, float eta) {
    float ci = saturate(dot(n,view));
    float ct2 = 1-square(eta)*(1-ci*ci);
    Interface result{1,n*(2*ci)-view,{},Light(1)};
    if (ct2 <= 0) return result;
    float ct = std::sqrt(ct2);
    result.reflection = 0.5f*(square((eta*ci-ct)/(eta*ci+ct))+square((ci-eta*ct)/(ci+eta*ct)));
    result.transmitted = n*(eta*ci-ct)-view*eta;
    result.filter = Light(square(eta));
    return result;
}

inline Interface interface(const Hit& hit, Vec3 view) {
    const auto& s = hit.surface;
    bool glass = s.mat_class == MaterialClass::ThinGlass;
    Vec3 n = dot(s.bump_normal,view)>0 ? s.bump_normal : hit.normal;
    float eta = !glass && hit.inside ? s.ior : 1/s.ior;
    auto result = dielectric(n,view,eta);
    float f = result.reflection;
    if (!glass || f>=1) return result;
    // A parallel pane bends the ray back on exit. Each traverse sees a
    // longer absorbing path at grazing incidence. Sum all internal returns
    // per band, sampling the two directions by the lossless probabilities.
    float ct = -dot(n,result.transmitted);
    Light t = transmission({s.transmittance,s.nir_transmittance},1/ct);
    Light series = t/(Light(1)-t*t*square(f));
    result.reflection = 2*f/(1+f);
    result.reflection_filter = (Light(1)+series*t*square(1-f))*(.5f*(1+f));
    result.transmitted = -view;
    result.filter = series*(1-square(f));
    return result;
}

} // namespace sierra::render
