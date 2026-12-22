#include "sierra/knowledge.hpp"
#include "json.hpp"

#include <cstdlib>
#include <dlfcn.h>

namespace sierra {
namespace fs = std::filesystem;
namespace {
using json::Value;
using B = BuiltinMaterial;

Spectrum12 spectrum(const Value& v, std::string_view key, Spectrum12 fallback) {
    if (!v.find(key)) return fallback;
    const auto& values = v.at(key).as<Value::Array>();
    if (values.size() != Spectrum12::kBands) throw std::runtime_error(std::string(key) + " requires 12 bands");
    Spectrum12 s;
    for (size_t i = 0; i < values.size(); ++i) {
        s.v[i] = values[i].number<float>();
        if (s.v[i] < 0 || s.v[i] > 1) throw std::runtime_error("Spectral value outside [0,1]");
    }
    return s;
}

SpeciesProfile read_species(const Value& v) {
    SpeciesProfile p;
    p.species_id = v.at("species_id").as<std::string>();
    p.scientific_name = v.get("scientific_name", "");
    p.common_name = v.get("common_name", "");
    p.usda_symbol = v.get("usda_symbol", "");
    p.fia_code = v.get("fia_code", 0);
    p.growth_habit = v.get("growth_habit", p.growth_habit);
    p.foliage_type = v.get("foliage_type", p.foliage_type);
    auto& a = v.object("architecture");
    p.crown_profile = a.get("crown_profile", p.crown_profile);
    p.branching_pattern = a.get("branching_pattern", "");
    p.apical_dominance = a.get("apical_dominance", p.apical_dominance);
    p.crown_ratio = a.get("crown_ratio", p.crown_ratio);
    p.branch_angle_deg = a.get("branch_angle_deg", p.branch_angle_deg);
    p.branch_droop = a.get("branch_droop", p.branch_droop);
    p.branch_upturn_tip = a.get("branch_upturn_tip", p.branch_upturn_tip);
    p.whorls_per_meter = a.get("whorls_per_meter", p.whorls_per_meter);
    p.stems_count_mean = a.get("stems_count_mean", p.stems_count_mean);
    p.foliage_clumping = a.get("foliage_clumping", p.foliage_clumping);
    p.leaf_length_m = a.get("leaf_length_m", p.leaf_length_m);
    p.leaf_width_m = a.get("leaf_width_m", p.leaf_width_m);
    p.leaves_per_cluster = a.get("leaves_per_cluster", p.leaves_per_cluster);
    auto& h = v.object("allometry");
    p.height_min_m = h.get("height_min_m", p.height_min_m);
    p.height_typical_m = h.get("height_typical_m", p.height_typical_m);
    p.height_max_m = h.get("height_max_m", p.height_max_m);
    p.dbh_to_height_a = h.get("dbh_to_height_a", p.dbh_to_height_a);
    p.dbh_to_height_b = h.get("dbh_to_height_b", p.dbh_to_height_b);
    p.crown_radius_to_height = h.get("crown_radius_to_height", p.crown_radius_to_height);
    auto& s = v.object("spectra");
    if (s.find("wavelengths_nm")) {
        const auto& bands = s.items("wavelengths_nm");
        if (bands.size() != Spectrum12::kBands) throw std::runtime_error("Expected 12 wavelengths");
        for (size_t i = 0; i < bands.size(); ++i)
            if (bands[i].number<float>() != Spectrum12::kWavelengthsNm[i])
                throw std::runtime_error("Unexpected spectral band order");
    }
    p.foliage_live_reflectance = spectrum(s, "foliage_live_reflectance", p.foliage_live_reflectance);
    p.foliage_live_transmittance = spectrum(s, "foliage_live_transmittance", p.foliage_live_transmittance);
    p.foliage_dry_reflectance = spectrum(s, "foliage_dry_reflectance", p.foliage_dry_reflectance);
    p.bark_reflectance = spectrum(s, "bark_reflectance", p.bark_reflectance);
    auto& m = v.object("physical");
    p.wood_density_kg_m3 = m.get("wood_density_kg_m3", p.wood_density_kg_m3);
    p.bark_fissure_depth = m.get("bark_fissure_depth", p.bark_fissure_depth);
    p.bark_roughness = m.get("bark_roughness", p.bark_roughness);
    p.foliage_roughness = m.get("foliage_roughness", p.foliage_roughness);
    p.foliage_coat_weight = m.get("foliage_coat_weight", p.foliage_coat_weight);
    p.combustibility = m.get("combustibility", p.combustibility);
    p.moisture_of_extinction = m.get("moisture_of_extinction", p.moisture_of_extinction);
    auto& e = v.object("ecology");
    p.elevation_min_m = e.get("elevation_min_m", p.elevation_min_m);
    p.elevation_max_m = e.get("elevation_max_m", p.elevation_max_m);
    p.moisture_preference = e.get("moisture_preference", p.moisture_preference);
    p.urban_prevalence = e.get("urban_prevalence", p.urban_prevalence);
    return p;
}

template <class T, size_t N> T enum_value(const std::string& name, const std::string_view (&names)[N]) {
    for (size_t i = 0; i < N; ++i)
        if (name == names[i]) return static_cast<T>(i);
    throw std::runtime_error("Unknown material parameter " + name);
}

MaterialProfile read_material(const Value& v) {
    static constexpr std::string_view classes[]{"OpaqueDielectric", "Conductor", "ThinFoliage", "ThinGlass",
                                                "Water"};
    static constexpr std::string_view details[]{
        "None",          "BarkFissure", "WoodGrain",      "FoliageNeedle",   "BrickMasonry",
        "LimeMortar",    "ConcreteCast", "GraniteMineral", "CorrugatedMetal", "RustedMetal",
        "SoilGravel",    "ForestDuff",  "WaterRipple",    "ShingleRoof",     "AsphaltPaving",
        "MembraneRoof",  "ClapboardSiding", "CedarShake", "StuccoTrowel", "StoneVeneer",
        "BoardAndBatten", "SnowSparkle", "RunningBondBrick"};
    MaterialProfile profile;
    auto& m = profile.material;
    auto name = v.at("name").as<std::string>();
    const auto& lib = MaterialLibrary::default_library();
    if (auto id = lib.find_by_name(name)) m = lib.get(id);
    m.name = name;
    profile.category = v.get("category", "");
    if (v.find("mat_class")) m.mat_class = enum_value<MaterialClass>(v.get("mat_class", ""), classes);
    if (v.find("micro_detail")) m.micro_detail = enum_value<MicroDetailType>(v.get("micro_detail", ""), details);
    m.reflectance = spectrum(v, "reflectance", m.reflectance);
    m.transmittance = spectrum(v, "transmittance", m.transmittance);
    m.roughness = v.get("roughness", m.roughness);
    m.anisotropy = v.get("anisotropy", m.anisotropy);
    m.subsurface = v.get("subsurface", m.subsurface);
    if (std::abs(m.anisotropy) > 1 || m.subsurface < 0 || m.subsurface > 1)
        throw std::runtime_error("Invalid anisotropy or subsurface for " + name);
    m.roughness_variation = v.get("roughness_variation", m.roughness_variation);
    m.metallic = v.get("metallic", m.metallic);
    m.ior = v.get("ior", m.ior);
    m.coat_weight = v.get("coat_weight", m.coat_weight);
    m.coat_roughness = v.get("coat_roughness", m.coat_roughness);
    m.bump_strength = v.get("bump_strength", m.bump_strength);
    m.bump_scale = v.get("bump_scale", m.bump_scale);
    m.thermal_emissivity = v.get("thermal_emissivity", m.thermal_emissivity);
    m.density_kg_m3 = v.get("density_kg_m3", m.density_kg_m3);
    m.specific_heat_j_kgk = v.get("specific_heat_j_kgk", m.specific_heat_j_kgk);
    m.combustibility = v.get("combustibility", m.combustibility);
    return profile;
}
} // namespace

SpeciesProfile::SpeciesProfile() {
    const auto& lib = MaterialLibrary::default_library();
    foliage_live_reflectance = lib.get(mat_id(B::LiveGrass)).reflectance;
    foliage_live_transmittance = lib.get(mat_id(B::LiveGrass)).transmittance;
    foliage_dry_reflectance = lib.get(mat_id(B::PonderosaNeedleDry)).reflectance;
    bark_reflectance = lib.get(mat_id(B::PonderosaBarkOuter)).reflectance;
}

fs::path KnowledgeLibrary::discover() {
    if (auto dir = std::getenv("SIERRA_KNOWLEDGE_DIR"); dir && *dir) return dir;
    // Both an installed SDK and a build tree keep the indexes at a fixed place beside this library, so any
    // program that loads it finds the same materials from any working directory.
    Dl_info info{};
    std::error_code ec;
    if (dladdr(reinterpret_cast<void*>(&mat_id), &info) && info.dli_fname) {
        auto root = fs::canonical(info.dli_fname, ec).parent_path().parent_path();
        for (auto dir : {root / "share/bigsky/knowledge", root / "knowledge"})
            if (!ec && fs::is_directory(dir)) return dir;
    }
    return fs::current_path() / "knowledge";
}

KnowledgeLibrary::KnowledgeLibrary(const fs::path& dir) : directory_(dir) {
    auto plants = dir / "plants/species_index.json";
    if (fs::exists(plants)) {
        auto index = json::read(plants);
        for (auto& v : index.at("species").as<Value::Array>()) {
            auto p = read_species(v);
            if (p.species_id.empty() || !species_.emplace(p.species_id, std::move(p)).second)
                throw std::runtime_error("Missing or duplicate species ID in " + plants.string());
        }
    }
    auto materials = dir / "materials/materials_index.json";
    if (fs::exists(materials)) {
        auto index = json::read(materials);
        for (auto& v : index.at("materials").as<Value::Array>()) materials_.push_back(read_material(v));
    }
}

const SpeciesProfile* KnowledgeLibrary::find_species(std::string_view id) const {
    auto it = species_.find(id);
    return it == species_.end() ? nullptr : &it->second;
}

void KnowledgeLibrary::register_materials(MaterialLibrary& lib) const {
    for (auto& profile : materials_) lib.set_material(profile.material);
}
} // namespace sierra
