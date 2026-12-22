#pragma once

#include "sierra/renderer.hpp"
#include "sierra/rng.hpp"

#include <memory>

namespace sierra::render {

class World;

// Denoiser inputs only. Surface labels, depths and reflectances remain
// measurements of the underlying scene, even under an opaque cloud.
struct CloudGuide {
    Vec3 albedo, normal;
    float opacity = 0;
};

// Surface transport shares paths between visible light and 850 nm. Cloud
// extinction is wavelength dependent, so its NIR path is sampled separately.
struct Light {
    Vec3 rgb{};
    float nir = 0;
    Light() = default;
    Light(Vec3 rgb, float nir) : rgb(rgb), nir(nir) {}
    explicit Light(float v) : rgb(v), nir(v) {}
    Light operator+(Light b) const { return {rgb+b.rgb,nir+b.nir}; }
    Light operator-(Light b) const { return {rgb-b.rgb,nir-b.nir}; }
    Light operator*(Light b) const { return {rgb*b.rgb,nir*b.nir}; }
    Light operator/(Light b) const { return {rgb/b.rgb,nir/b.nir}; }
    Light operator*(float b) const { return {rgb*b,nir*b}; }
    Light& operator+=(Light b) { return *this = *this+b; }
    Light& operator*=(Light b) { return *this = *this*b; }
    float peak() const { return std::max(max_component(rgb), nir); }
};

inline Light attenuation(Light depth) { return {exp_v(-depth.rgb),std::exp(-depth.nir)}; }

// What a panchromatic detector makes of the bands.
inline float pan(Light bands) { return dot(bands.rgb,{0.25f,0.35f,0.25f})+0.15f*bands.nir; }

// All positions use the same rebased coordinates as the Embree scene.
class Sky {
    struct Transport;
    std::unique_ptr<Transport> transport;
    Basis frame;
    float cone;
    Light air;
public:
    Vec3 sun;
    float pdf;
    Light source;

    Sky(const SunSkySpec&, const CameraSpec&, const AABB&, Vec3d anchor = {}, int threads = 0,
        const World* world = nullptr, bool spectral_nir = false);
    ~Sky();

    // Clear-column diagnostics. Heights are relative to the site, cosines
    // relative to the outward normal. Radiance is per unit solar irradiance.
    Spectrum12 transmittance(float z, float mu) const;
    Spectrum12 multiple_scattering(float z, float mu_s) const;

    Light dome(Vec3 pos, Vec3 dir, Rng* rng = nullptr, bool diffuse = false) const;
    Light direct(Vec3 pos, Vec3 dir, bool cached = false, bool disk = false) const;
    void segment(Vec3 from, Vec3 to, Vec3 dir, Light& result, Light& weight, Rng* rng = nullptr) const;
    void sensor_segment(Vec3 hit, Vec3 dir, Light& result, Light& weight, Rng* rng = nullptr) const;
    CloudGuide cloud_guide(Vec3 eye, Vec3 dir, float distance) const;
    void sensor_metadata(Vec3 dir, float pitch, RenderResult& out) const;
    // Radiance of a white card that lies in the open near a point, as a photographer's incident meter would read it.
    Light incident(Vec3 pos) const;

    bool on_disk(Vec3 d) const { return d.z >= 0 && length_sq(d-sun) <= 2*cone; }
    Vec3 sample(Rng& rng) const {
        float t = cone*rng.uniform(), r = std::sqrt(t*(2-t)), phi = kTwoPi*rng.uniform();
        return frame.to_world({r*std::cos(phi),r*std::sin(phi),1-t});
    }
};

} // namespace sierra::render
