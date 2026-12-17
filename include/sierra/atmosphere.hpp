#pragma once

#include "sierra/material.hpp"

#include <string_view>

namespace sierra {

enum class AtmospherePreset {
    LegacyDefault,
    AlpineClear,
    SierraRural,
    ValleyInversion,
    WildfireSmoke,
    PartlyCloudyCirrus,
    MorningValleyFog,
    MarineHaze,
    GoldenCumulus
};

// Heights are in metres above the site datum. Optical depths
// and precipitable water describe the vertical column above that datum.
struct AtmosphereSpec {
    bool legacy_turbidity = false;
    float site_elevation_m = 0;
    double datum_z_m = 0;
    Spectrum12 surface_albedo{{0.06f, 0.06f, 0.08f, 0.11f, 0.14f, 0.13f,
                               0.12f, 0.11f, 0.21f, 0.32f, 0.34f, 0.32f}};
    float ozone_du = 300;
    float pwv_g_cm2 = 1.4f;

    float pbl_height_m = 1600;
    float pbl_aod_550 = 0.10f;
    float angstrom_alpha = 1.35f;
    float ssa_550 = 0.93f;
    float ssa_spectral_slope = 0;
    float g_forward = 0.76f;
    float g_back = -0.28f;
    float forward_weight = 0.94f;

    float tropo_aod_550 = 0.015f;
    float tropo_scale_height_m = 3500;
    float strato_aod_550 = 0.005f;

    float lofted_aod_550 = 0;
    float lofted_altitude_m = 2800;
    float lofted_thickness_m = 1200;
    float lofted_angstrom = 1.9f;
    float lofted_ssa_550 = 0.84f;
    float lofted_g_forward = 0.68f;

    float fog_extinction_550 = 0;
    float fog_top_z_m = 12;
    float fog_falloff_m = 6;
    float fog_g_forward = 0.84f;
    float fog_patchiness = 0;

    // Optional cloud parameters consumed by the science plugin when loaded.
    float cirrus_od = 0;
    float cirrus_altitude_m = 10500;
    float cirrus_coverage = 0.65f;
    float cirrus_scale_m = 1400;
    float cumulus_coverage = 0;
    float cumulus_altitude_m = 1600;
    float cumulus_thickness_m = 900;
    float cumulus_scale_m = 220;
    float cumulus_od = 45;
    uint64_t cloud_seed = 42;
    float cloud_wind_x_m = 0;
    float cloud_wind_y_m = 0;

    float adjacency_strength = 0;
    float adjacency_radius_m = 30;

    bool has_clouds() const {
        return (cumulus_coverage > 0 && cumulus_od > 0) || (cirrus_coverage > 0 && cirrus_od > 0);
    }
};

AtmospherePreset atmosphere_preset(std::string_view name);
AtmosphereSpec make_atmosphere_preset(AtmospherePreset preset);

} // namespace sierra
