#include "sierra/atmosphere.hpp"

#include <cctype>
#include <stdexcept>

namespace sierra {

AtmospherePreset atmosphere_preset(std::string_view name) {
    using enum AtmospherePreset;
    std::string key;
    for (unsigned char c : name)
        if (c != '-' && c != '_') key += char(std::tolower(c));
    constexpr struct {
        std::string_view key;
        AtmospherePreset preset;
    } names[] = {
        {"legacy", LegacyDefault},
        {"legacydefault", LegacyDefault},
        {"alpine", AlpineClear},
        {"alpineclear", AlpineClear},
        {"rural", SierraRural},
        {"sierrarural", SierraRural},
        {"inversion", ValleyInversion},
        {"valleyinversion", ValleyInversion},
        {"smoke", WildfireSmoke},
        {"wildfiresmoke", WildfireSmoke},
        {"cloudy", PartlyCloudyCirrus},
        {"partlycloudycirrus", PartlyCloudyCirrus},
        {"fog", MorningValleyFog},
        {"morningvalleyfog", MorningValleyFog},
        {"marine", MarineHaze},
        {"marinehaze", MarineHaze},
        {"golden", GoldenCumulus},
        {"goldencumulus", GoldenCumulus},
        // Friendly aliases for legacy cloud genus names
        {"humilis", PartlyCloudyCirrus},
        {"cumulushumilis", PartlyCloudyCirrus},
        {"mediocris", PartlyCloudyCirrus},
        {"cumulusmediocris", PartlyCloudyCirrus},
        {"congestus", GoldenCumulus},
        {"cumuluscongestus", GoldenCumulus},
        {"incus", GoldenCumulus},
        {"cumulonimbusincus", GoldenCumulus},
        {"sc", PartlyCloudyCirrus},
        {"stratocumulus", PartlyCloudyCirrus},
        {"ac", PartlyCloudyCirrus},
        {"altocumulus", PartlyCloudyCirrus},
        {"wave", PartlyCloudyCirrus},
        {"lenticularis", PartlyCloudyCirrus},
        {"uncinus", PartlyCloudyCirrus},
        {"cirrusuncinus", PartlyCloudyCirrus},
        {"fibratus", PartlyCloudyCirrus},
        {"cirrusfibratus", PartlyCloudyCirrus},
    };
    for (auto entry : names)
        if (key == entry.key) return entry.preset;
    throw std::invalid_argument("Unknown atmosphere preset " + std::string(name));
}

AtmosphereSpec make_atmosphere_preset(AtmospherePreset preset) {
    AtmosphereSpec p;
    p.site_elevation_m = 900;
    p.adjacency_strength = 0.28f;
    switch (preset) {
    case AtmospherePreset::LegacyDefault:
        return {.legacy_turbidity = true};
    case AtmospherePreset::SierraRural:
        break;
    case AtmospherePreset::AlpineClear:
        p.site_elevation_m = 1800;
        p.pbl_aod_550 = 0.02f;
        p.pwv_g_cm2 = 0.6f;
        p.adjacency_strength = 0.12f;
        break;
    case AtmospherePreset::ValleyInversion:
        p.site_elevation_m = 200;
        p.pbl_height_m = 1350;
        p.pbl_aod_550 = 0.36f;
        p.angstrom_alpha = 1.3f;
        p.ssa_550 = 0.91f;
        p.pwv_g_cm2 = 2.6f;
        p.adjacency_strength = 0.68f;
        p.adjacency_radius_m = 45;
        break;
    case AtmospherePreset::WildfireSmoke:
        p.pbl_aod_550 = 0.33f;
        p.lofted_aod_550 = 0.80f;
        p.angstrom_alpha = p.lofted_angstrom;
        p.ssa_550 = p.lofted_ssa_550;
        p.ssa_spectral_slope = 1.15f;
        p.g_forward = p.lofted_g_forward;
        p.adjacency_strength = 0.48f;
        p.adjacency_radius_m = 65;
        break;
    case AtmospherePreset::PartlyCloudyCirrus:
        p.cumulus_coverage = 0.40f;
        p.cumulus_altitude_m = 1600;
        p.cumulus_thickness_m = 900;
        p.cumulus_scale_m = 220;
        p.cumulus_od = 45;
        p.cirrus_od = 0.14f;
        break;
    case AtmospherePreset::GoldenCumulus:
        p.cumulus_coverage = 0.38f;
        p.cumulus_altitude_m = 1900;
        p.cumulus_thickness_m = 1600;
        p.cumulus_scale_m = 360;
        p.cumulus_od = 90;
        p.cirrus_od = 0.10f;
        p.pbl_aod_550 = 0.055f;
        break;
    case AtmospherePreset::MorningValleyFog:
        p.pbl_aod_550 = 0.045f;
        p.fog_extinction_550 = 0.014f;
        p.fog_patchiness = 0.78f;
        break;
    case AtmospherePreset::MarineHaze:
        p.site_elevation_m = 20;
        p.pbl_height_m = 850;
        p.pbl_aod_550 = 0.23f;
        p.angstrom_alpha = 0.4f;
        p.ssa_550 = 0.98f;
        p.g_forward = 0.81f;
        p.pwv_g_cm2 = 3.4f;
        break;
    }
    return p;
}

} // namespace sierra
