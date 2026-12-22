#pragma once

#include "sierra/math.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sierra {

struct TextureSample {
    Vec3 albedo{1.0f, 1.0f, 1.0f};
    Vec3 tangent_normal{0.0f, 0.0f, 1.0f};
    Vec3 emission{0.0f, 0.0f, 0.0f};
    float nir = 0.0f;
    float roughness = 1.0f;
    float metallic = 0.0f;
    float ao = 1.0f;
    float opacity = 1.0f;
    bool has_albedo = false;
    bool has_nir = false;
    bool has_normal = false;
    bool has_roughness = false;
    bool has_metallic = false;
    bool has_ao = false;
    bool has_emission = false;
};

struct MaterialTextures {
    virtual ~MaterialTextures() = default;
    virtual TextureSample sample(const Vec2& uv) const = 0;
};

using MaterialId = uint32_t;

// 12-band physical reflectance/transmittance spectrum spanning visible to NIR.
// Band centers (nm): 400, 440, 480, 520, 560, 600, 640, 680, 720, 780, 850, 950.
struct Spectrum12 {
    static constexpr int kBands = 12;
    static constexpr std::array<float, kBands> kWavelengthsNm = {
        400.0f, 440.0f, 480.0f, 520.0f, 560.0f, 600.0f,
        640.0f, 680.0f, 720.0f, 780.0f, 850.0f, 950.0f
    };

    std::array<float, kBands> v = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f,
                                   0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};

    constexpr Spectrum12() = default;
    constexpr explicit Spectrum12(float c) {
        for (int i = 0; i < kBands; ++i) v[i] = c;
    }
    constexpr Spectrum12(std::array<float, kBands> vals) : v(vals) {}

    // Project visible bands (400-720 nm) through CIE 1931 color matching functions
    // under D65 white balance into linear sRGB.
    Vec3 to_linear_srgb() const;

    // Direct 850 nm near-infrared reflectance (chlorophyll red-edge contrast).
    float nir_850nm() const { return v[10]; }

    // Construct a physically smooth spectrum matching a target linear sRGB + NIR value.
    static Spectrum12 from_rgb_and_nir(const Vec3& linear_rgb, float nir_850);
};

enum class MaterialClass : uint8_t {
    OpaqueDielectric = 0,
    Conductor,
    ThinFoliage,    // Two-sided: waxy specular coat + diffuse reflection + backlit transmission
    ThinGlass,      // Architectural window glass: Fresnel reflection + transmission
    Water           // Shallow stream/puddle dielectric interface
};

enum class MicroDetailType : uint8_t {
    None = 0,
    BarkFissure,
    WoodGrain,
    FoliageNeedle,
    BrickMasonry,
    LimeMortar,
    ConcreteCast,
    GraniteMineral,
    CorrugatedMetal,
    RustedMetal,
    SoilGravel,
    ForestDuff,
    WaterRipple,
    ShingleRoof,
    AsphaltPaving,
    MembraneRoof,
    ClapboardSiding,
    CedarShake,
    StuccoTrowel,
    StoneVeneer,
    BoardAndBatten,
    SnowSparkle,
    RunningBondBrick,
    // Water whose mesh describes it: uv is the velocity in m/s, height_above_ground the depth in metres and wear
    // the foam cover.
    WaterFlow
};

// Built-in calibrated physical material identifiers.
enum class BuiltinMaterial : MaterialId {
    DefaultNeutral = 0,
    PonderosaBarkOuter,
    PonderosaBarkFissure,
    PonderosaSapwood,
    PonderosaNeedleLive,
    PonderosaNeedleDry,
    PineCone,
    PineDuffLitter,
    WeatheredRedBrick,
    LimeMortar,
    CastConcrete,
    WeatheredConcrete,
    ConcreteDampAlgae,
    SierraGranite,
    SierraGraniteMossy,
    WeatheredTimber,
    DarkPaintedWood,
    StandingSeamSteel,
    GalvanizedSteel,
    RustedSteel,
    ArchitecturalGlass,
    DarkInterior,
    SierraSoil,
    DampSoil,
    GravelRoad,
    LiveGrass,
    DryGrass,
    ShallowWater,
    AsphaltWeathered,
    MossLichen,
    BuiltinCount
};

constexpr MaterialId mat_id(BuiltinMaterial m) { return static_cast<MaterialId>(m); }

struct PhysicalMaterial {
    MaterialId id = 0;
    std::string name;
    MaterialClass mat_class = MaterialClass::OpaqueDielectric;
    MicroDetailType micro_detail = MicroDetailType::None;

    // Optical / spectral properties
    Spectrum12 reflectance{};
    Spectrum12 transmittance{0.0f}; // Leaf, normal glass traverse, or one metre of water
    float roughness = 0.7f;
    float roughness_variation = 0.12f;
    float ior = 1.5f;
    float metallic = 0.0f;
    float coat_weight = 0.0f;       // Waxy needle cuticle or wet water film
    float coat_roughness = 0.15f;

    // Procedural micro-bump parameters (meters / strength)
    float bump_strength = 0.15f;
    float bump_scale = 8.0f;

    // Weathering modulation
    Vec3 weathering_tint{0.18f, 0.17f, 0.14f}; // Grime/moss/stain color target
    float moisture_darkening = 0.45f;          // Albedo darkening when wet (porous materials)

    // Non-optical physical properties (thermal, mechanical, fuel)
    float thermal_emissivity = 0.92f;
    float density_kg_m3 = 1000.0f;
    float specific_heat_j_kgk = 1000.0f;
    float combustibility = 0.0f;               // 0 = non-combustible, 1 = fine dry fuel

    // Optional PBR image texture bundle (albedo/normal/roughness/metallic/AO/opacity/NIR)
    std::shared_ptr<const MaterialTextures> textures;

    float anisotropy = 0; // Signed GGX stretch along the surface tangent (-1 to 1)
    // Diffuse angular redistribution (0 to 1). For WaterFlow, the light scattered out of the way per metre, which
    // comes back with the colour of `reflectance`.
    float subsurface = 0;
};

// Surface shading sample evaluated at a ray hit from PhysicalMaterial + SurfaceAttrs + world space.
struct EvaluatedSurface {
    Vec3 albedo{0.5f};
    Vec3 transmittance{0.0f};
    float nir_reflectance = 0.5f;
    float nir_transmittance = 0.0f;
    float roughness = 0.7f;
    float metallic = 0.0f;
    float ior = 1.5f;
    float coat_weight = 0.0f;
    float coat_roughness = 0.15f;
    Vec3 bump_normal{0, 0, 1}; // Perturbed world-space shading normal
    Vec3 emission{0.0f};       // Emissive surface linear RGB radiance (glowing embers/flames)
    float nir_emission = 0.0f; // Emissive 850 nm NIR radiance
    float thermal_k = 295.0f;  // Brightness temperature proxy (K)
    MaterialClass mat_class = MaterialClass::OpaqueDielectric;
    Vec3 tangent{};
    float anisotropy = 0;
    float subsurface = 0;
};

struct SurfaceAttrs;
struct InstanceState;

class MaterialLibrary {
public:
    MaterialLibrary();

    static const MaterialLibrary& default_library();

    const PhysicalMaterial& get(MaterialId id) const;
    MaterialId find_by_name(const std::string& name) const;
    MaterialId register_material(PhysicalMaterial mat);
    MaterialId set_material(PhysicalMaterial mat); // Replace by name without invalidating existing IDs.
    void merge_from(const MaterialLibrary& other);
    size_t size() const { return materials_.size(); }

private:
    std::vector<PhysicalMaterial> materials_;
};

// Evaluates process-driven procedural weathering, micro-structure, and bump perturbation
// in world/local coordinates for a surface hit. Implemented in src/core/material.cpp.
EvaluatedSurface evaluate_surface_material(
    const PhysicalMaterial& mat,
    const Vec3& world_pos,
    const Vec3& local_pos,
    const Vec3& geom_normal,
    const Vec3& shading_normal,
    const Vec3& tangent,
    const Vec2& uv,
    const SurfaceAttrs& attrs,
    const InstanceState& inst_state,
    Vec4 measured_rgbnir = {},
    float albedo_blend = 0);

} // namespace sierra
