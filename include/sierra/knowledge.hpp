#pragma once

#include "sierra/material.hpp"

#include <filesystem>
#include <map>
#include <string_view>

namespace sierra {

struct SpeciesProfile {
    std::string species_id, scientific_name, common_name, usda_symbol;
    int fia_code = 0;
    std::string growth_habit = "tree", foliage_type = "broadleaf_deciduous";
    std::string crown_profile = "rounded", branching_pattern;
    float apical_dominance = .45f, crown_ratio = .68f, branch_angle_deg = 55;
    float branch_droop = .14f, branch_upturn_tip = .22f, whorls_per_meter = 1;
    float stems_count_mean = 1, foliage_clumping = .55f;
    float leaf_length_m = .09f, leaf_width_m = .05f, leaves_per_cluster = 4;
    float height_min_m = 1, height_typical_m = 12, height_max_m = 30;
    float dbh_to_height_a = 18.5f, dbh_to_height_b = .62f, crown_radius_to_height = .29f;
    Spectrum12 foliage_live_reflectance, foliage_live_transmittance, foliage_dry_reflectance, bark_reflectance;
    float wood_density_kg_m3 = 540, bark_fissure_depth = .08f, bark_roughness = .8f;
    float foliage_roughness = .45f, foliage_coat_weight = .22f, combustibility = .6f;
    float moisture_of_extinction = .25f, elevation_min_m = 0, elevation_max_m = 3500;
    float moisture_preference = .5f, urban_prevalence = .5f;

    SpeciesProfile();
};

struct MaterialProfile {
    PhysicalMaterial material;
    std::string category;
};

class KnowledgeLibrary {
  public:
    static std::filesystem::path discover();
    explicit KnowledgeLibrary(const std::filesystem::path& directory = discover());
    const SpeciesProfile* find_species(std::string_view id) const;
    void register_materials(MaterialLibrary& library) const;
    const auto& species() const { return species_; }
    const auto& materials() const { return materials_; }
    const auto& directory() const { return directory_; }

  private:
    std::filesystem::path directory_;
    std::map<std::string, SpeciesProfile, std::less<>> species_;
    std::vector<MaterialProfile> materials_;
};

} // namespace sierra
