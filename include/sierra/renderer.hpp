#pragma once

#include "sierra/atmosphere.hpp"
#include "sierra/events.hpp"
#include "sierra/geometry.hpp"
#include "sierra/material.hpp"
#include "sierra/math.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sierra {

struct CameraSpec {
    Vec3d position{12.0, -14.0, 4.5};
    Vec3d look_at{0.0, 0.0, 2.5};
    Vec3 up{0.0f, 0.0f, 1.0f};
    float vfov_deg = 38.0f;
    float aperture_radius = 0.0f; // Thin-lens DoF radius in meters (0 = pinhole)
    float focus_dist = 0.0f;      // 0 => auto-focus at look_at distance
    int width = 1280;
    int height = 720;
    bool orthographic = false;
    float gsd_meters = 0.0f;        // Orthographic pixel pitch normal to sightline (0 = fit vfov at look_at)
    double sensor_altitude_m = 0.0; // Absolute altitude above sea level. Positive enables atmospheric column transfer.
    Vec2 principal_point{.5f,.5f};  // Fraction of width and height from the top left
    float pixel_aspect = 1.0f;      // Perspective pixel width / height, i.e. fy / fx
    std::array<float,5> distortion{}; // Perspective Brown-Conrady k1, k2, p1, p2, k3
    bool vignette = false;           // Cosine-fourth natural falloff
    std::optional<float> exposure_ev; // Fixed beauty exposure in stops, unset for metering

    Vec2 focal_length_px() const {
        float fy = height / (2 * std::tan(.5f * deg_to_rad(vfov_deg)));
        return {fy / pixel_aspect, fy};
    }
};

struct SunSkySpec {
    float sun_elevation_deg = 24.0f; // Golden-hour warm directional light
    float sun_azimuth_deg = 135.0f;  // Azimuth in XY plane (degrees from +X toward +Y)
    float turbidity = 2.4f;          // Sea-level vertical green aerosol optical depth ≈ 0.0215 * (T - 1)
    float sun_intensity = 1.0f;
    float sky_intensity = 1.0f;
    float haze_density = 0.00035f;   // LegacyDefault finite-ray extinction per metre
    float sun_angular_radius_deg = 0.35f;
    AtmosphereSpec atmosphere{.legacy_turbidity=true};
};

struct RenderOptions {
    int spp = 96;
    int max_bounces = 6;
    bool denoise = true;             // Intel OIDN 2.3.3 denoising with albedo + normal AOVs
    bool gpu_denoise = false;        // Denoise on an NVIDIA GPU, which does not repeat the CPU's result bit for bit
    bool render_nir = false;         // Also integrate 850 nm NIR band for false-color CIR
    bool render_aovs = false;        // Also save albedo/normal/depth/semantic diagnostic maps
    bool render_thermal = false;     // Also integrate brightness-temperature / fire thermal AOV (K)
    int num_threads = 0;             // 0 => use all available hardware threads
    uint64_t seed = 1337;
    bool measure_visibility = false; // Count silhouettes through occluders on the selected primary ray.
};

struct PlacedAsset {
    const AssetGeometry* asset = nullptr;
    Mat4d world_transform = Mat4d::identity();
    InstanceState state{};
};

// The country beyond the scene. Rays see it, and its pixels keep their semantic class with instance_id 0. Scene
// bounds, placement counts, silhouettes and physics leave it out.
struct Backdrop {
    std::vector<PlacedAsset> assets;
    std::vector<Prototype> prototypes;
    std::vector<InstanceGroup> instances; // of `prototypes`, in world space
    bool empty() const { return assets.empty() && instances.empty(); }
};

struct RenderScene {
    std::vector<PlacedAsset> assets;
    Mesh terrain;
    std::vector<CurveSet> terrain_curves;
    std::vector<Prototype> terrain_prototypes;
    std::vector<InstanceGroup> terrain_instances;
    MaterialLibrary materials = MaterialLibrary::default_library();
    SunSkySpec sky{};
    EventVolumes volumes{};
    Backdrop backdrop;
};

struct RenderResult {
    int width = 0;
    int height = 0;
    std::vector<Vec3> beauty_hdr;     // Raw linear path-traced RGB
    std::vector<Vec3> denoised_hdr;   // OIDN denoised linear RGB (or copy of beauty if !denoise)
    std::vector<Vec3> albedo;         // First-hit diffuse albedo AOV
    std::vector<Vec3> normal;         // First-hit world normal AOV
    std::vector<float> depth;         // Metres from eye or orthographic launch plane, 0 on miss
    double depth_offset_m = 0;        // Camera plane to ray origin along orthographic sightline
    std::vector<float> nir_850;       // 850 nm near-infrared radiance
    std::vector<float> thermal_k;     // Brightness temperature / fire thermal proxy (K)
    std::vector<uint32_t> part_id;    // First-hit semantic/part ID
    std::vector<float> smoke_optical_depth; // At 550 nm in front of the surface, empty without a plume

    double build_ms = 0.0;
    double trace_ms = 0.0;
    double denoise_ms = 0.0;
    uint64_t total_rays = 0;
    size_t root_instances = 0;       // Physical Embree placements, counting shared children only once
    size_t child_instances = 0;
    Vec3 rgb_to_reflectance{1};      // Radiance to top-of-atmosphere reflectance at this solar zenith
    float nir_to_reflectance = 1;
    Vec3 path_rgb{};                 // Additive atmospheric radiance at the swath center
    float path_nir = 0;
    Vec4 panel_radiance{1,1,1,1};   // Unit Lambertian reference at swath center, excluding additive path
    Vec3 adjacency_rgb{};            // Diffuse fraction of upward transfer, applied before detector MTF
    float adjacency_nir = 0;
    float adjacency_sigma_pixels = 0;
    float gsd_m = 0;                 // Pixel pitch at the swath center
    bool pixel_integrated = false;   // Radiance already averaged over a square pixel
    std::vector<uint32_t> instance_id; // Same unfiltered sample as part_id and depth
    std::unordered_map<uint32_t, uint32_t> projected_pixels; // In-frame silhouette before occlusion
};

namespace render { struct Models; }

// Keeps the BVHs of a scene's models from one render to the next. The camera, the sky, the volumes and the placements
// may change in between. Clear it when geometry changes or moves in memory.
class SceneCache {
    std::unique_ptr<render::Models> models;
    friend RenderResult render_scene(const RenderScene&, const CameraSpec&, const RenderOptions&, SceneCache*);

public:
    SceneCache();
    ~SceneCache();
    void clear();
};

RenderResult render_scene(const RenderScene& scene,
                          const CameraSpec& camera,
                          const RenderOptions& opts,
                          SceneCache* cache = nullptr);

enum class SensorProfile { Naip, Satellite, Drone };
SensorProfile parse_sensor_profile(std::string_view name);
std::string_view sensor_profile_name(SensorProfile profile);
double sensor_altitude_m(SensorProfile profile, double datum_elevation_m);

// How reflectance becomes a picture. `Natural` is a neutral display of the frame.
// `Maxar` is the look of the pictures that Maxar delivers, and `MaxarPan` that
// of its panchromatic satellite, WorldView-1.
enum class ColorProfile { Natural, Maxar, MaxarPan };
ColorProfile parse_color_profile(std::string_view name);
std::string_view color_profile_name(ColorProfile profile);

struct SatelliteSensorSpec {
    float mtf_nyquist = 0.14f;       // Combined optics, detector and jitter at the pan Nyquist frequency
    float pansharpen_ratio = 4.0f;   // Multispectral GSD / pan GSD (1 disables fusion)
    float snr_ref = 140.0f;          // At 30% reflectance (0 disables noise)
    float read_noise_electrons = 8.0f;
    int bit_depth = 11;              // Quantize [0,1] reflectance (0 disables quantization)
    uint64_t seed = 1337;
    bool dra = true;
    float atcor_strength = 1.0f;     // Fraction of the modelled atmospheric path and tint removed for display
    float black_percentile = 0.5f;   // Legacy display stretch metadata (physical path is subtracted directly)
    float white_percentile = 99.5f;
    SensorProfile profile = SensorProfile::Satellite;
    ColorProfile color_profile = ColorProfile::Natural;
    float sharpen_strength = 0;      // Gain on the difference from four adjacent samples
    Vec4 display_black_dn{};         // Survey display pedestal, RGB + NIR in 8-bit DN
    Vec4 display_gamma{1.75f,1.75f,1.75f,1.75f};
    // Native, pixel-integrated survey response including digital edge enhancement.
    // Symmetric taps from the centre outwards, in detector pixels.
    std::optional<std::array<float,5>> line_spread;
    void set_line_spread(std::array<float,5> taps);
};

SatelliteSensorSpec sensor_spec(SensorProfile profile);

struct SatelliteImage {
    int width = 0, height = 0;
    std::vector<Vec3> rgb;           // Linear top-of-atmosphere reflectance before display adjustment
    std::vector<float> nir_850;
    SatelliteSensorSpec sensor;
    Vec4 path_reflectance;          // RGB + NIR display calibration, in detector units
    Vec4 panel_reflectance{1,1,1,1};
    float gsd_m = 0;
};

// Requires RenderOptions::render_nir. The same simulated acquisition feeds all composites.
SatelliteImage apply_satellite_sensor(const RenderResult& image, const SatelliteSensorSpec& sensor = {});
bool save_satellite_rgb_png(const std::string& path, const SatelliteImage& image);
bool save_satellite_cir_png(const std::string& path, const SatelliteImage& image);
// Grayscale NDVI, -1 to +1 encoded as 0 to 255. No display stretch.
bool save_ndvi_png(const std::string& path, const SatelliteImage& image);

// Image output helpers (AgX filmic tone mapping + sRGB encoding).
bool save_beauty_png(const std::string& path, const std::vector<Vec3>& hdr,
                     int width, int height, float exposure_ev = 0.0f);

// Standard CIR false-color composite: R = NIR(850nm), G = Red, B = Green.
bool save_nir_falsecolor_png(const std::string& path,
                             const std::vector<Vec3>& beauty_hdr,
                             const std::vector<float>& nir_850,
                             int width, int height, float exposure_ev = 0.0f);

bool save_normal_png(const std::string& path, const std::vector<Vec3>& normals, int width, int height);
bool save_depth_png(const std::string& path, const std::vector<float>& depth, int width, int height,
                    float max_depth_m = 60.0f);
bool save_part_id_png(const std::string& path, const std::vector<uint32_t>& part_ids, int width, int height);
bool save_thermal_png(const std::string& path, const std::vector<float>& thermal_k, int width, int height,
                      float min_k = 285.0f, float max_k = 1200.0f);

} // namespace sierra
