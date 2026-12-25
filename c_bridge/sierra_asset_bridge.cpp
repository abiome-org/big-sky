#include "sierra_asset_bridge.h"

#include "sierra/geom_ops.hpp"
#include "sierra/geometry.hpp"
#include "sierra/knowledge.hpp"
#include "sierra/material.hpp"
#include "sierra/math.hpp"
#include "sierra/plugin.hpp"
#include "sierra/rng.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(sizeof(BigskyTriPrim) == SIERRA_BRIDGE_TRIPRIM_BYTES,
              "BigskyTriPrim must be exactly 104 bytes to match world.TriPrim and CUDA");
static_assert(offsetof(BigskyTriPrim, v0) == 0, "v0 offset mismatch");
static_assert(offsetof(BigskyTriPrim, v1) == 12, "v1 offset mismatch");
static_assert(offsetof(BigskyTriPrim, v2) == 24, "v2 offset mismatch");
static_assert(offsetof(BigskyTriPrim, n0) == 36, "n0 offset mismatch");
static_assert(offsetof(BigskyTriPrim, n1) == 48, "n1 offset mismatch");
static_assert(offsetof(BigskyTriPrim, n2) == 60, "n2 offset mismatch");
static_assert(offsetof(BigskyTriPrim, uv0) == 72, "uv0 offset mismatch");
static_assert(offsetof(BigskyTriPrim, uv1) == 80, "uv1 offset mismatch");
static_assert(offsetof(BigskyTriPrim, uv2) == 88, "uv2 offset mismatch");
static_assert(offsetof(BigskyTriPrim, mat_id) == 96, "mat_id offset mismatch");
static_assert(offsetof(BigskyTriPrim, sem_id) == 100, "sem_id offset mismatch");

namespace {

namespace fs = std::filesystem;
using namespace sierra;

constexpr uint64_t kDefaultMaxCurveTris = 120000;
constexpr uint64_t kDefaultMaxTris = 650000;
constexpr size_t kLargeInstanceGroupThreshold = 16;

thread_local std::string g_last_error;

void clear_error() {
    g_last_error.clear();
}

void set_error(std::string msg) {
    g_last_error = std::move(msg);
}

bool is_finite_f(float v) {
    return std::isfinite(v);
}

bool is_finite_v2(const Vec2& v) {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

bool is_finite_v3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

std::string to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim_sv(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

bool contains_any(std::string_view hay, std::initializer_list<std::string_view> needles) {
    for (auto n : needles) {
        if (hay.find(n) != std::string_view::npos) return true;
    }
    return false;
}

void json_append_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void json_append_float(std::string& out, double v) {
    if (!std::isfinite(v)) v = 0.0;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    out += buf;
}

int32_t copy_string_out(const std::string& src, char* dst, uint64_t cap) {
    const uint64_t needed = static_cast<uint64_t>(src.size()) + 1;
    if (dst == nullptr || cap == 0) {
        if (needed > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            set_error("Output buffer length exceeds int32 range");
            return -1;
        }
        return static_cast<int32_t>(needed);
    }
    if (cap < needed) {
        if (cap > 1) {
            std::memcpy(dst, src.data(), static_cast<size_t>(cap - 1));
        }
        dst[cap - 1] = '\0';
        set_error("Output buffer too small: need " + std::to_string(needed) + " bytes, got " +
                  std::to_string(cap));
        return -1;
    }
    std::memcpy(dst, src.data(), src.size());
    dst[src.size()] = '\0';
    return static_cast<int32_t>(src.size());
}

/* --------------------------------------------------------------------------
 * Path Discovery (Assets & Knowledge)
 * -------------------------------------------------------------------------- */

fs::path bridge_library_dir() {
    Dl_info info{};
    std::error_code ec;
    if (dladdr(reinterpret_cast<const void*>(&sierra_bridge_available), &info) && info.dli_fname) {
        auto p = fs::weakly_canonical(info.dli_fname, ec);
        if (!ec) return p.parent_path();
    }
    return {};
}

bool dir_has_so_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (entry.is_regular_file(ec) && entry.path().extension() == ".so") return true;
    }
    return false;
}

fs::path resolve_assets_dir(const char* requested) {
    std::error_code ec;
    if (requested && requested[0] != '\0') {
        fs::path p(requested);
        if (fs::is_directory(p, ec)) return fs::weakly_canonical(p, ec);
        return {};
    }

    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("BIGSKY_ASSETS_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    if (const char* env_build = std::getenv("BIGSKY_BUILD_DIR"); env_build && *env_build) {
        candidates.emplace_back(fs::path(env_build) / "assets");
    }
    candidates.push_back(fs::current_path(ec) / "build/assets");
    auto lib_dir = bridge_library_dir();
    if (!lib_dir.empty()) {
        candidates.push_back(lib_dir / "assets");
    }
    candidates.push_back(fs::current_path(ec) / "assets");

    // Prefer a directory that actually contains `.so` asset plugins.
    for (const auto& c : candidates) {
        if (dir_has_so_files(c)) {
            return fs::weakly_canonical(c, ec);
        }
    }
    // Fallback to the first existing directory.
    for (const auto& c : candidates) {
        if (fs::is_directory(c, ec)) {
            return fs::weakly_canonical(c, ec);
        }
    }
    return {};
}

fs::path resolve_so_path(const char* so_path) {
    if (!so_path || so_path[0] == '\0') return {};
    std::error_code ec;
    fs::path p(so_path);
    if (fs::is_regular_file(p, ec)) {
        return fs::weakly_canonical(p, ec);
    }

    // Support bare plugin name ("a_frame_cabin" or "a_frame_cabin.so")
    if (!p.has_parent_path()) {
        std::string filename = p.string();
        if (!filename.ends_with(".so")) filename += ".so";
        fs::path dir = resolve_assets_dir(nullptr);
        if (!dir.empty()) {
            fs::path candidate = dir / filename;
            if (fs::is_regular_file(candidate, ec)) {
                return fs::weakly_canonical(candidate, ec);
            }
        }
    }
    return {};
}

fs::path resolve_knowledge_dir(const char* requested) {
    std::error_code ec;
    if (requested && requested[0] != '\0') {
        fs::path p(requested);
        if (fs::is_directory(p, ec)) return fs::weakly_canonical(p, ec);
        return {};
    }
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("SIERRA_KNOWLEDGE_DIR"); env && *env) {
        candidates.emplace_back(env);
    }
    candidates.push_back(fs::current_path(ec) / "knowledge");
    auto lib_dir = bridge_library_dir();
    if (!lib_dir.empty()) {
        candidates.push_back(lib_dir.parent_path() / "knowledge");
    }
    auto disc = KnowledgeLibrary::discover();
    if (!disc.empty()) candidates.push_back(disc);
    candidates.push_back(fs::current_path(ec) / "knowledge");

    for (const auto& c : candidates) {
        if (fs::is_directory(c, ec) &&
            (fs::exists(c / "materials/materials_index.json", ec) ||
             fs::exists(c / "plants/species_index.json", ec))) {
            return fs::weakly_canonical(c, ec);
        }
    }
    return {};
}

/* --------------------------------------------------------------------------
 * Thread-Safe Plugin & Knowledge Caches
 * -------------------------------------------------------------------------- */

struct CachedPlugin {
    LoadedAssetPlugin plugin;
    uint32_t api_version = 0;
    std::string name;
    std::string category;
    std::string description;
    std::string canonical_path;
};

struct PluginCache {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<CachedPlugin>> by_path;
};

PluginCache& plugin_cache() {
    static PluginCache cache;
    return cache;
}

std::shared_ptr<CachedPlugin> get_or_load_plugin(const fs::path& canonical_path, std::string* err_out) {
    std::string key = canonical_path.string();
    auto& cache = plugin_cache();
    {
        std::lock_guard lock(cache.mu);
        auto it = cache.by_path.find(key);
        if (it != cache.by_path.end()) {
            return it->second;
        }
    }

    std::string err;
    LoadedAssetPlugin loaded = LoadedAssetPlugin::load(key, &err);
    if (!loaded.valid()) {
        if (err_out) *err_out = err.empty() ? ("Failed to load asset plugin: " + key) : err;
        return nullptr;
    }

    AssetPluginInfo info = loaded.info();
    auto entry = std::make_shared<CachedPlugin>();
    entry->plugin = std::move(loaded);
    entry->api_version = info.api_version;
    entry->name = info.name ? info.name : canonical_path.stem().string();
    entry->category = info.category ? info.category : "";
    entry->description = info.description ? info.description : "";
    entry->canonical_path = key;

    std::lock_guard lock(cache.mu);
    auto [it, inserted] = cache.by_path.emplace(key, entry);
    return it->second;
}

std::shared_ptr<const KnowledgeLibrary> get_or_load_knowledge(const fs::path& dir) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const KnowledgeLibrary>> cache;
    std::string key = dir.string();
    {
        std::lock_guard lock(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    auto lib = std::make_shared<KnowledgeLibrary>(dir);
    std::lock_guard lock(mu);
    auto [it, _] = cache.emplace(key, std::move(lib));
    return it->second;
}

/* --------------------------------------------------------------------------
 * Material (sierra::MaterialId -> SIERRA_MAT_*) & Semantic (PartInfo -> SIERRA_SEM_*)
 * -------------------------------------------------------------------------- */

uint32_t map_physical_material_to_blood(const PhysicalMaterial& pm, MaterialId raw_id) {
    const std::string name = to_lower(pm.name);

    // 1. Direct fast-path for standard BuiltinMaterial slots when name matches default.
    if (raw_id < mat_id(BuiltinMaterial::BuiltinCount)) {
        switch (static_cast<BuiltinMaterial>(raw_id)) {
            case BuiltinMaterial::DefaultNeutral:       return SIERRA_MAT_DEFAULT;
            case BuiltinMaterial::PonderosaBarkOuter:
            case BuiltinMaterial::PonderosaBarkFissure:
            case BuiltinMaterial::PonderosaSapwood:
            case BuiltinMaterial::PineCone:
            case BuiltinMaterial::WeatheredTimber:
            case BuiltinMaterial::DarkPaintedWood:      return SIERRA_MAT_PINE_BARK;
            case BuiltinMaterial::PonderosaNeedleLive:
            case BuiltinMaterial::MossLichen:           return SIERRA_MAT_PINE_NEEDLE_LIVE;
            case BuiltinMaterial::PonderosaNeedleDry:
            case BuiltinMaterial::PineDuffLitter:       return SIERRA_MAT_PINE_NEEDLE_DRY;
            case BuiltinMaterial::LiveGrass:            return SIERRA_MAT_LIVE_GRASS;
            case BuiltinMaterial::DryGrass:             return SIERRA_MAT_DRY_GRASS;
            case BuiltinMaterial::WeatheredRedBrick:    return SIERRA_MAT_BRICK_WALL;
            case BuiltinMaterial::LimeMortar:
            case BuiltinMaterial::CastConcrete:
            case BuiltinMaterial::WeatheredConcrete:
            case BuiltinMaterial::ConcreteDampAlgae:    return SIERRA_MAT_CONCRETE;
            case BuiltinMaterial::SierraGranite:
            case BuiltinMaterial::SierraGraniteMossy:   return SIERRA_MAT_SIERRA_GRANITE;
            case BuiltinMaterial::StandingSeamSteel:
            case BuiltinMaterial::GalvanizedSteel:
            case BuiltinMaterial::RustedSteel:          return SIERRA_MAT_STANDING_SEAM_STEEL;
            case BuiltinMaterial::ArchitecturalGlass:   return SIERRA_MAT_ARCHITECTURAL_GLASS;
            case BuiltinMaterial::DarkInterior:         return SIERRA_MAT_CARBON_FIBER;
            case BuiltinMaterial::SierraSoil:
            case BuiltinMaterial::DampSoil:
            case BuiltinMaterial::GravelRoad:           return SIERRA_MAT_SIERRA_SOIL;
            case BuiltinMaterial::ShallowWater:         return SIERRA_MAT_RIVER_WATER;
            case BuiltinMaterial::AsphaltWeathered:     return SIERRA_MAT_ASPHALT;
            case BuiltinMaterial::BuiltinCount:         break;
        }
    }

    // 2. Optical class overrides.
    if (pm.mat_class == MaterialClass::ThinGlass) {
        return SIERRA_MAT_ARCHITECTURAL_GLASS;
    }
    if (pm.mat_class == MaterialClass::Water) {
        return contains_any(name, {"ocean", "sea", "marine"})
                   ? SIERRA_MAT_OCEAN_WATER
                   : SIERRA_MAT_RIVER_WATER;
    }
    if (pm.mat_class == MaterialClass::ThinFoliage) {
        if (contains_any(name, {"dry", "dead", "straw", "cured", "brown", "litter", "duff", "hay"})) {
            return contains_any(name, {"grass", "straw", "hay", "sedge"})
                       ? SIERRA_MAT_DRY_GRASS
                       : SIERRA_MAT_PINE_NEEDLE_DRY;
        }
        if (contains_any(name, {"grass", "turf", "lawn", "reed", "sedge", "crop"})) {
            return SIERRA_MAT_LIVE_GRASS;
        }
        return SIERRA_MAT_PINE_NEEDLE_LIVE;
    }

    // 3. Semantic/name-driven classification for custom & knowledge materials.
    if (contains_any(name, {"solar", "photovoltaic", "pv_cell", "pv_panel"})) {
        return SIERRA_MAT_SOLAR_PANEL;
    }
    if (contains_any(name, {"ember", "flame", "fire", "lava", "magma"})) {
        return SIERRA_MAT_ACTIVE_FIRE_EMBER;
    }
    if (contains_any(name, {"char", "burnt", "soot", "scorched"})) {
        return SIERRA_MAT_CHARRED_TIMBER;
    }
    if (contains_any(name, {"snow", "ice", "glacier", "frost"}) ||
        pm.micro_detail == MicroDetailType::SnowSparkle) {
        return SIERRA_MAT_SNOW_FRESH;
    }
    if (contains_any(name, {"glass", "window", "glazing", "windshield", "canopy_clear", "lens"})) {
        return SIERRA_MAT_ARCHITECTURAL_GLASS;
    }
    if (contains_any(name, {"water", "pond", "pool", "lake", "river"})) {
        return contains_any(name, {"ocean", "sea"}) ? SIERRA_MAT_OCEAN_WATER : SIERRA_MAT_RIVER_WATER;
    }
    if (contains_any(name, {"mli", "gold", "brass", "kapton"})) {
        return SIERRA_MAT_SPACECRAFT_MLI_GOLD;
    }
    if (contains_any(name, {"carbon"})) {
        return SIERRA_MAT_CARBON_FIBER;
    }
    if (contains_any(name, {"kerb", "curb_red"})) {
        return SIERRA_MAT_KERB_RED_WHITE;
    }
    if (contains_any(name, {"runway", "marking", "stripe", "crosswalk"})) {
        return SIERRA_MAT_RUNWAY_PAINT;
    }
    if (contains_any(name, {"shingle", "roof", "membrane", "slate_roof", "tile_roof"}) ||
        pm.micro_detail == MicroDetailType::ShingleRoof ||
        pm.micro_detail == MicroDetailType::MembraneRoof) {
        return SIERRA_MAT_ROOF_SHINGLE;
    }
    if (contains_any(name, {"brick", "masonry", "terracotta", "adobe", "clay_tile"}) ||
        pm.micro_detail == MicroDetailType::BrickMasonry ||
        pm.micro_detail == MicroDetailType::RunningBondBrick) {
        return SIERRA_MAT_BRICK_WALL;
    }
    if (contains_any(name, {"asphalt", "tarmac", "tire", "tyre", "rubber", "bitumen"}) ||
        pm.micro_detail == MicroDetailType::AsphaltPaving) {
        return SIERRA_MAT_ASPHALT;
    }
    if (contains_any(name, {"concrete", "mortar", "cement", "stucco", "plaster", "gypsum", "drywall"}) ||
        pm.micro_detail == MicroDetailType::ConcreteCast ||
        pm.micro_detail == MicroDetailType::LimeMortar ||
        pm.micro_detail == MicroDetailType::StuccoTrowel) {
        return SIERRA_MAT_CONCRETE;
    }
    if (contains_any(name, {"granite", "stone", "rock", "basalt", "slate", "ironstone", "cobble", "boulder"}) ||
        pm.micro_detail == MicroDetailType::GraniteMineral ||
        pm.micro_detail == MicroDetailType::StoneVeneer) {
        return SIERRA_MAT_SIERRA_GRANITE;
    }
    if (contains_any(name, {"soil", "dirt", "mud", "earth", "sand", "clay", "gravel"}) ||
        pm.micro_detail == MicroDetailType::SoilGravel) {
        return SIERRA_MAT_SIERRA_SOIL;
    }
    if (contains_any(name, {"bark", "wood", "timber", "pine", "oak", "cedar", "lumber", "plank",
                            "glulam", "log", "bough", "branch", "trunk", "decking", "clapboard",
                            "shake", "batten", "plywood", "root"}) ||
        pm.micro_detail == MicroDetailType::BarkFissure ||
        pm.micro_detail == MicroDetailType::WoodGrain ||
        pm.micro_detail == MicroDetailType::ClapboardSiding ||
        pm.micro_detail == MicroDetailType::CedarShake ||
        pm.micro_detail == MicroDetailType::BoardAndBatten) {
        return SIERRA_MAT_PINE_BARK;
    }
    if (contains_any(name, {"needle", "leaf", "leaves", "foliage", "canopy", "moss", "lichen"}) ||
        pm.micro_detail == MicroDetailType::FoliageNeedle) {
        return SIERRA_MAT_PINE_NEEDLE_LIVE;
    }
    if (contains_any(name, {"grass", "turf", "lawn"})) {
        return contains_any(name, {"dry", "dead", "straw"}) ? SIERRA_MAT_DRY_GRASS : SIERRA_MAT_LIVE_GRASS;
    }
    if (contains_any(name, {"straw", "hay", "duff", "litter", "pod", "mulch"}) ||
        pm.micro_detail == MicroDetailType::ForestDuff) {
        return SIERRA_MAT_DRY_GRASS;
    }

    // 4. Conductors & metals.
    if (pm.mat_class == MaterialClass::Conductor || pm.metallic >= 0.35f ||
        pm.micro_detail == MicroDetailType::CorrugatedMetal ||
        pm.micro_detail == MicroDetailType::RustedMetal ||
        contains_any(name, {"steel", "iron", "metal", "alum", "chrome", "zinc", "titanium", "flue"})) {
        return SIERRA_MAT_STANDING_SEAM_STEEL;
    }

    // 5. Painted vehicle/aircraft/architectural finishes via spectral RGB + roughness.
    Vec3 rgb = pm.reflectance.to_linear_srgb();
    float sum_rgb = rgb.x + rgb.y + rgb.z;
    if (contains_any(name, {"paint", "body", "car", "truck", "hull", "fuselage", "livery", "cabin", "trim"}) ||
        pm.roughness < 0.35f) {
        if (rgb.x > 0.14f && rgb.x > rgb.y * 1.75f && rgb.x > rgb.z * 1.75f) {
            return SIERRA_MAT_VEHICLE_PAINT_RED;
        }
        if (sum_rgb > 0.85f) {
            return SIERRA_MAT_VEHICLE_PAINT_WHITE;
        }
        if (sum_rgb < 0.10f) {
            return SIERRA_MAT_CARBON_FIBER;
        }
    }

    // 6. General spectral fallback (guaranteed valid [0..SIERRA_MAT_MAX]).
    if (pm.reflectance.nir_850nm() > 0.30f && rgb.y > rgb.x * 1.25f) {
        return SIERRA_MAT_PINE_NEEDLE_LIVE;
    }
    if (sum_rgb > 1.8f) return SIERRA_MAT_VEHICLE_PAINT_WHITE;
    if (sum_rgb < 0.08f) return SIERRA_MAT_ASPHALT;
    return SIERRA_MAT_DEFAULT;
}

uint32_t map_semantic_class_to_blood(std::string_view semantic_class,
                                     std::string_view part_name,
                                     std::string_view asset_category,
                                     uint32_t mapped_mat_id) {
    const std::string cls = to_lower(semantic_class);
    const std::string pname = to_lower(part_name);
    const std::string cat = to_lower(asset_category);

    auto dot = cls.find('.');
    std::string_view family = (dot == std::string::npos) ? std::string_view(cls)
                                                         : std::string_view(cls).substr(0, dot);
    std::string_view detail = (dot == std::string::npos) ? std::string_view{}
                                                         : std::string_view(cls).substr(dot + 1);

    if (family == "person" || family == "animal" || family == "life" || family == "living") {
        return SIERRA_SEM_LIFE;
    }
    if (family == "spacecraft" || family == "satellite") {
        return SIERRA_SEM_SPACECRAFT;
    }
    if (family == "aircraft" || family == "helicopter" || family == "uav" || family == "drone") {
        return SIERRA_SEM_AIRCRAFT;
    }
    if (family == "vehicle" || family == "car" || family == "truck" || family == "bus" ||
        family == "rail" || family == "train" || family == "maritime" || family == "vessel" ||
        family == "ship" || family == "boat") {
        return SIERRA_SEM_VEHICLE;
    }
    if (contains_any(cls, {"solar"}) || contains_any(pname, {"solar"})) {
        return SIERRA_SEM_BUILDING_SOLAR;
    }
    if (family == "building" || family == "structure") {
        if (contains_any(detail, {"window", "glass", "glazing"}) ||
            mapped_mat_id == SIERRA_MAT_ARCHITECTURAL_GLASS) {
            return SIERRA_SEM_BUILDING_GLASS;
        }
        if (contains_any(detail, {"roof", "chimney", "hvac", "skylight", "antenna", "dome",
                                  "gutter", "fascia", "vent", "flue", "canopy", "tarpaulin"})) {
            return SIERRA_SEM_BUILDING_ROOF;
        }
        if (family == "building" || contains_any(detail, {"wall", "door", "facade", "porch",
                                                          "floor", "deck", "foundation", "stair",
                                                          "beam", "column", "interior"})) {
            return SIERRA_SEM_BUILDING_WALL;
        }
        return SIERRA_SEM_INFRASTRUCTURE;
    }
    if (family == "tree") {
        if (contains_any(detail, {"foliage", "leaf", "leaves", "needle", "crown", "flower",
                                  "fruit", "cone", "pod"})) {
            return SIERRA_SEM_TREE_FOLIAGE;
        }
        return SIERRA_SEM_TREE_WOOD;
    }
    if (family == "shrub" || family == "bush" || family == "cactus") {
        return SIERRA_SEM_SHRUB;
    }
    if (family == "vegetation") {
        if (contains_any(detail, {"shrub", "bush"})) return SIERRA_SEM_SHRUB;
        if (contains_any(detail, {"wood", "trunk", "branch", "stem", "stump", "root", "bark", "dead"})) {
            return SIERRA_SEM_TREE_WOOD;
        }
        if (contains_any(detail, {"foliage", "tree", "leaf", "needle", "canopy"})) {
            return SIERRA_SEM_TREE_FOLIAGE;
        }
        return SIERRA_SEM_TERRAIN_GRASS;
    }
    if (family == "water") {
        return contains_any(detail, {"tank", "tower"}) ? SIERRA_SEM_INFRASTRUCTURE
                                                       : SIERRA_SEM_WATER_SURFACE;
    }
    if (family == "road" || family == "runway") {
        return SIERRA_SEM_ROAD_SURFACE;
    }
    if (family == "racing" || family == "track") {
        return contains_any(detail, {"kerb", "curb"}) ? SIERRA_SEM_TRACK_KERB
                                                      : SIERRA_SEM_TRACK_SURFACE;
    }
    if (family == "geology" || family == "rock" || family == "stone") {
        return contains_any(detail, {"soil", "sand", "dirt", "mud"}) ? SIERRA_SEM_TERRAIN_GROUND
                                                                     : SIERRA_SEM_TERRAIN_ROCK;
    }
    if (family == "ground" || family == "terrain" || family == "snow" || family == "soil") {
        if (contains_any(detail, {"grass", "turf", "lawn", "understory", "litter"})) {
            return SIERRA_SEM_TERRAIN_GRASS;
        }
        if (contains_any(detail, {"rock", "stone", "gravel", "boulder"})) {
            return SIERRA_SEM_TERRAIN_ROCK;
        }
        if (contains_any(detail, {"asphalt", "road", "pavement", "paving"})) {
            return SIERRA_SEM_ROAD_SURFACE;
        }
        return SIERRA_SEM_TERRAIN_GROUND;
    }
    if (family == "crop") return SIERRA_SEM_TERRAIN_GRASS;
    if (family == "fire" || family == "smoke" || family == "hazard") return SIERRA_SEM_FIRE_SMOKE;
    if (family == "cloud" || family == "atmo") return SIERRA_SEM_CLOUD;
    if (family == "infrastructure" || family == "utility" || family == "equipment" ||
        family == "industrial" || family == "furniture" || family == "fence" || family == "wall") {
        return SIERRA_SEM_INFRASTRUCTURE;
    }

    // Fallback to asset category if part semantic_class was generic ("unknown", "default", etc.).
    if (contains_any(cat, {"spacecraft", "satellite"})) return SIERRA_SEM_SPACECRAFT;
    if (contains_any(cat, {"aircraft", "helicopter", "drone"}) &&
        !contains_any(cat, {"building", "hangar", "tower", "airport"})) {
        return SIERRA_SEM_AIRCRAFT;
    }
    if (contains_any(cat, {"vehicle", "automotive", "truck", "car", "rail", "maritime", "vessel"})) {
        return SIERRA_SEM_VEHICLE;
    }
    if (contains_any(cat, {"building", "residential", "commercial", "architecture"})) {
        if (mapped_mat_id == SIERRA_MAT_ARCHITECTURAL_GLASS) return SIERRA_SEM_BUILDING_GLASS;
        if (mapped_mat_id == SIERRA_MAT_ROOF_SHINGLE) return SIERRA_SEM_BUILDING_ROOF;
        if (mapped_mat_id == SIERRA_MAT_SOLAR_PANEL) return SIERRA_SEM_BUILDING_SOLAR;
        return SIERRA_SEM_BUILDING_WALL;
    }
    if (contains_any(cat, {"vegetation.tree", "tree"})) {
        if (mapped_mat_id == SIERRA_MAT_PINE_NEEDLE_LIVE ||
            mapped_mat_id == SIERRA_MAT_PINE_NEEDLE_DRY ||
            mapped_mat_id == SIERRA_MAT_LIVE_GRASS) {
            return SIERRA_SEM_TREE_FOLIAGE;
        }
        return SIERRA_SEM_TREE_WOOD;
    }
    if (contains_any(cat, {"shrub", "bush"})) return SIERRA_SEM_SHRUB;
    if (contains_any(cat, {"vegetation", "plant", "ecology"})) return SIERRA_SEM_TERRAIN_GRASS;
    if (contains_any(cat, {"person", "animal", "living", "life"})) return SIERRA_SEM_LIFE;
    if (contains_any(cat, {"geology", "rock"})) return SIERRA_SEM_TERRAIN_ROCK;
    if (contains_any(cat, {"water", "hydro"})) return SIERRA_SEM_WATER_SURFACE;

    return SIERRA_SEM_INFRASTRUCTURE;
}

bool is_carried_ground_part(const AssetGeometry& asset, PartId part_id) {
    if (part_id >= asset.parts.size()) return false;
    const std::string cls = to_lower(asset.parts[part_id].semantic_class);
    return cls.starts_with("ground.") || cls.starts_with("terrain.") ||
           cls == "ground" || cls == "terrain";
}

/* --------------------------------------------------------------------------
 * Parameters Parsing (`key=val;key2=val2`)
 * -------------------------------------------------------------------------- */

struct BridgeGenOptions {
    bool include_curves = true;
    bool strip_ground = false;
    uint64_t max_curve_tris = kDefaultMaxCurveTris;
    uint64_t max_tris = kDefaultMaxTris;
};

void parse_params_kv(const char* params_kv,
                     AssetParams& out_params,
                     EnvState& io_env,
                     BridgeGenOptions& out_opts) {
    if (!params_kv || params_kv[0] == '\0') return;
    std::string_view all(params_kv);
    size_t pos = 0;
    while (pos < all.size()) {
        size_t sep = all.find(';', pos);
        if (sep == std::string_view::npos) sep = all.size();
        std::string_view item = all.substr(pos, sep - pos);
        pos = (sep < all.size()) ? (sep + 1) : all.size();

        size_t eq = item.find('=');
        if (eq == std::string_view::npos) continue;
        std::string key = trim_sv(item.substr(0, eq));
        std::string val = trim_sv(item.substr(eq + 1));
        if (key.empty()) continue;

        auto parse_float = [](const std::string& s, float& out) -> bool {
            if (s.empty()) return false;
            char* end = nullptr;
            float v = std::strtof(s.c_str(), &end);
            if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
            out = v;
            return true;
        };

        std::string lkey = to_lower(key);
        std::string lval = to_lower(val);

        if (lkey == "bridge_include_curves") {
            float f = 1.0f;
            if (lval == "false" || lval == "no") out_opts.include_curves = false;
            else if (lval == "true" || lval == "yes") out_opts.include_curves = true;
            else if (parse_float(val, f)) out_opts.include_curves = (f != 0.0f);
            continue;
        }
        if (lkey == "bridge_strip_ground") {
            float f = 0.0f;
            if (lval == "true" || lval == "yes") out_opts.strip_ground = true;
            else if (lval == "false" || lval == "no") out_opts.strip_ground = false;
            else if (parse_float(val, f)) out_opts.strip_ground = (f != 0.0f);
            continue;
        }
        if (lkey == "bridge_max_curve_tris") {
            float f = 0.0f;
            if (parse_float(val, f) && f >= 0.0f) {
                out_opts.max_curve_tris = static_cast<uint64_t>(f);
            }
            continue;
        }
        if (lkey == "bridge_max_tris") {
            float f = 0.0f;
            if (parse_float(val, f) && f >= 0.0f) {
                out_opts.max_tris = static_cast<uint64_t>(f);
            }
            continue;
        }
        if (lkey == "wind_damage") {
            float f = 0.0f;
            if (parse_float(val, f)) {
                io_env.wind_damage = clampf(f, 0.0f, 1.0f);
            }
            // Also keep in AssetParams in case an asset reads it directly.
        }

        out_params.strings[key] = val;
        float fv = 0.0f;
        if (parse_float(val, fv)) {
            out_params.scalars[key] = fv;
        } else if (lval == "true") {
            out_params.scalars[key] = 1.0f;
        } else if (lval == "false") {
            out_params.scalars[key] = 0.0f;
        }
    }
}

/* --------------------------------------------------------------------------
 * Asset Geometry Flattener (Meshes + Two-Level Instances + Curves)
 * -------------------------------------------------------------------------- */

struct GeneratedAssetHandle {
    std::string asset_name;
    std::string category;
    std::vector<BigskyTriPrim> tris;
    float bounds_min[3] = {0.0f, 0.0f, 0.0f};
    float bounds_max[3] = {0.0f, 0.0f, 0.0f};
    double estimated_mass_kg = 0.0;
    uint64_t mesh_tri_count = 0;
    uint64_t curve_tri_count = 0;
    uint32_t part_count = 0;
    uint32_t flags = 0;
};

struct HandleStore {
    std::mutex mu;
    std::atomic<uint64_t> next_id{1};
    std::unordered_map<uint64_t, std::shared_ptr<GeneratedAssetHandle>> live;
};

HandleStore& handle_store() {
    static HandleStore store;
    return store;
}

std::shared_ptr<GeneratedAssetHandle> lookup_handle(uint64_t h) {
    if (h == 0) return nullptr;
    auto& st = handle_store();
    std::lock_guard lock(st.mu);
    auto it = st.live.find(h);
    return (it != st.live.end()) ? it->second : nullptr;
}

float mat4_det3x3(const Mat4& m) {
    return dot(m.transform_vector({1, 0, 0}),
               cross(m.transform_vector({0, 1, 0}), m.transform_vector({0, 0, 1})));
}

Vec3 transform_normal_inv_t(const Mat4& inv, const Vec3& n) {
    Vec3 col0{inv.m[0], inv.m[4], inv.m[8]};
    Vec3 col1{inv.m[1], inv.m[5], inv.m[9]};
    Vec3 col2{inv.m[2], inv.m[6], inv.m[10]};
    return {dot(n, col0), dot(n, col1), dot(n, col2)};
}

Vec3 safe_unit_normal(const Vec3& n, const Vec3& fallback) {
    if (is_finite_v3(n)) {
        float l2 = length_sq(n);
        if (l2 > 1e-16f) {
            return n * (1.0f / std::sqrt(l2));
        }
    }
    if (is_finite_v3(fallback)) {
        float fl2 = length_sq(fallback);
        if (fl2 > 1e-16f) {
            return fallback * (1.0f / std::sqrt(fl2));
        }
    }
    return {0.0f, 0.0f, 1.0f};
}

class AssetFlattener {
public:
    AssetFlattener(const AssetGeometry& asset, const BridgeGenOptions& opts)
        : asset_(asset), opts_(opts) {
        // Precompute material ID -> Blood MAT_* table
        const auto& def_lib = MaterialLibrary::default_library();
        const size_t n_mats = std::max(asset_.custom_materials.size(), def_lib.size());
        mat_map_.resize(n_mats, SIERRA_MAT_DEFAULT);
        for (size_t i = 0; i < n_mats; ++i) {
            const PhysicalMaterial& pm = (i < asset_.custom_materials.size())
                                             ? asset_.custom_materials.get(static_cast<MaterialId>(i))
                                             : def_lib.get(static_cast<MaterialId>(i));
            mat_map_[i] = map_physical_material_to_blood(pm, static_cast<MaterialId>(i));
        }

        // Precompute smooth normals cache for every mesh pointer that lacks normals.
        precompute_missing_normals(asset_.meshes);
        for (const auto& p : asset_.prototypes) {
            precompute_missing_normals(p.meshes);
        }
    }

    std::shared_ptr<GeneratedAssetHandle> flatten() {
        auto out = std::make_shared<GeneratedAssetHandle>();
        out->asset_name = asset_.asset_name;
        out->category = asset_.category;
        out->part_count = static_cast<uint32_t>(asset_.parts.size());
        out->estimated_mass_kg =
            (std::isfinite(asset_.estimated_mass_kg) && asset_.estimated_mass_kg > 0.0)
                ? asset_.estimated_mass_kg
                : 0.0;

        // 1. Pre-count virtual mesh triangles (fixed vs large scatter instance groups) & curve segments.
        Totals totals = count_totals();
        if (opts_.max_tris > 0 && totals.scatter_mesh_tris > 0 &&
            (totals.fixed_mesh_tris + totals.scatter_mesh_tris) > opts_.max_tris) {
            uint64_t curve_reserve = opts_.include_curves
                                         ? std::min<uint64_t>(opts_.max_curve_tris, opts_.max_tris / 4)
                                         : 0;
            uint64_t mesh_budget = (opts_.max_tris > curve_reserve) ? (opts_.max_tris - curve_reserve) : opts_.max_tris;
            uint64_t scatter_budget = (mesh_budget > totals.fixed_mesh_tris)
                                          ? (mesh_budget - totals.fixed_mesh_tris)
                                          : std::max<uint64_t>(mesh_budget / 4, 16384);
            scatter_inst_stride_ = (totals.scatter_mesh_tris + scatter_budget - 1) / scatter_budget;
            if (scatter_inst_stride_ < 1) scatter_inst_stride_ = 1;
        }

        uint64_t effective_curve_segs = totals.fixed_curve_segs +
                                        (totals.scatter_curve_segs + scatter_inst_stride_ - 1) / scatter_inst_stride_;
        uint64_t effective_flat_segs = totals.fixed_flat_segs +
                                       (totals.scatter_flat_segs + scatter_inst_stride_ - 1) / scatter_inst_stride_;
        uint64_t effective_bspline_segs = totals.fixed_bspline_segs +
                                          (totals.scatter_bspline_segs + scatter_inst_stride_ - 1) / scatter_inst_stride_;

        if (opts_.include_curves && opts_.max_curve_tris > 0 && effective_curve_segs > 0) {
            // 2 tris per ribbon segment; use 3-sided prisms (6 tris) only for moderate BSpline counts.
            use_bspline_prism_ = (effective_bspline_segs * 6 + effective_flat_segs * 2) <= opts_.max_curve_tris;
            uint64_t est_curve_tris = use_bspline_prism_
                                          ? (effective_bspline_segs * 6 + effective_flat_segs * 2)
                                          : (effective_curve_segs * 2);
            if (est_curve_tris > opts_.max_curve_tris) {
                use_bspline_prism_ = false;
                curve_stride_ = (effective_curve_segs * 2 + opts_.max_curve_tris - 1) / opts_.max_curve_tris;
                if (curve_stride_ < 1) curve_stride_ = 1;
                curve_width_boost_ = std::min(2.5f, std::sqrt(static_cast<float>(curve_stride_)));
            }
        }

        uint64_t est_mesh_tris = totals.fixed_mesh_tris +
                                 (totals.scatter_mesh_tris + scatter_inst_stride_ - 1) / scatter_inst_stride_;
        uint64_t reserve_tris = est_mesh_tris +
                                (opts_.include_curves ? std::min(effective_curve_segs * 2, opts_.max_curve_tris) : 0);
        out->tris.reserve(static_cast<size_t>(std::min<uint64_t>(reserve_tris, 4000000)));

        // 2. Recursively flatten root meshes, curves, and two-level prototype instances.
        emit_group(asset_.meshes, asset_.curves, asset_.instances, Mat4::identity(), 0, 0, 0, *out);

        // 3. Fallback: if an asset emitted only unmeshed TubeGraph skeletons and 0 triangles, mesh them.
        if (out->tris.empty() && !asset_.skeletons.empty()) {
            TubeMeshOptions t_opts{};
            for (size_t i = 0; i < asset_.skeletons.size(); ++i) {
                if (asset_.skeletons[i].nodes.size() < 2) continue;
                Mesh m = geom_ops::mesh_tube_graph(asset_.skeletons[i], t_opts, Seed::from_u64(i + 1));
                if (!m.empty()) {
                    emit_mesh(m, Mat4::identity(), 0, 0, *out);
                }
            }
        }

        // 4. Compute exact AABB over emitted triangles.
        AABB tight;
        for (const auto& t : out->tris) {
            tight.expand({t.v0[0], t.v0[1], t.v0[2]});
            tight.expand({t.v1[0], t.v1[1], t.v1[2]});
            tight.expand({t.v2[0], t.v2[1], t.v2[2]});
        }
        if (tight.valid()) {
            out->bounds_min[0] = tight.min.x;
            out->bounds_min[1] = tight.min.y;
            out->bounds_min[2] = tight.min.z;
            out->bounds_max[0] = tight.max.x;
            out->bounds_max[1] = tight.max.y;
            out->bounds_max[2] = tight.max.z;
        } else if (asset_.bounds.valid()) {
            out->bounds_min[0] = asset_.bounds.min.x;
            out->bounds_min[1] = asset_.bounds.min.y;
            out->bounds_min[2] = asset_.bounds.min.z;
            out->bounds_max[0] = asset_.bounds.max.x;
            out->bounds_max[1] = asset_.bounds.max.y;
            out->bounds_max[2] = asset_.bounds.max.z;
        }

        return out;
    }

private:
    struct Totals {
        uint64_t fixed_mesh_tris = 0;
        uint64_t scatter_mesh_tris = 0;
        uint64_t fixed_curve_segs = 0;
        uint64_t scatter_curve_segs = 0;
        uint64_t fixed_flat_segs = 0;
        uint64_t scatter_flat_segs = 0;
        uint64_t fixed_bspline_segs = 0;
        uint64_t scatter_bspline_segs = 0;
    };

    void precompute_missing_normals(const std::vector<Mesh>& meshes) {
        for (const auto& m : meshes) {
            if (m.empty()) continue;
            if (m.normals.size() == m.positions.size()) continue;
            std::vector<Vec3> acc(m.positions.size(), Vec3{0.0f, 0.0f, 0.0f});
            const size_t nt = m.indices.size() / 3;
            for (size_t i = 0; i < nt; ++i) {
                uint32_t i0 = m.indices[3 * i + 0];
                uint32_t i1 = m.indices[3 * i + 1];
                uint32_t i2 = m.indices[3 * i + 2];
                if (i0 >= m.positions.size() || i1 >= m.positions.size() || i2 >= m.positions.size()) continue;
                Vec3 p0 = m.positions[i0];
                Vec3 p1 = m.positions[i1];
                Vec3 p2 = m.positions[i2];
                if (!is_finite_v3(p0) || !is_finite_v3(p1) || !is_finite_v3(p2)) continue;
                Vec3 fn = cross(p1 - p0, p2 - p0);
                if (is_finite_v3(fn)) {
                    acc[i0] += fn;
                    acc[i1] += fn;
                    acc[i2] += fn;
                }
            }
            for (auto& n : acc) {
                float l2 = length_sq(n);
                if (l2 > 1e-16f) n = n * (1.0f / std::sqrt(l2));
            }
            computed_normals_.emplace(&m, std::move(acc));
        }
    }

    Totals count_totals() const {
        struct ProtoCount {
            uint64_t mesh_tris = 0;
            uint64_t curve_segs = 0;
            uint64_t flat_segs = 0;
            uint64_t bspline_segs = 0;
        };
        std::vector<ProtoCount> proto_cache(asset_.prototypes.size());
        std::vector<uint8_t> state(asset_.prototypes.size(), 0);

        auto walk_proto = [&](auto&& self,
                              const std::vector<Mesh>& meshes,
                              const std::vector<CurveSet>& curves,
                              const std::vector<InstanceGroup>& groups) -> ProtoCount {
            ProtoCount c;
            for (const auto& m : meshes) {
                if (opts_.strip_ground && is_carried_ground_part(asset_, m.default_part)) continue;
                c.mesh_tris += m.triangle_count();
            }
            for (const auto& cv : curves) {
                if (opts_.strip_ground && is_carried_ground_part(asset_, cv.part)) continue;
                uint64_t segs = cv.segment_count();
                c.curve_segs += segs;
                if (cv.type == CurveSet::CurveType::FlatLinear) c.flat_segs += segs;
                else c.bspline_segs += segs;
            }
            for (const auto& g : groups) {
                uint32_t pid = g.prototype_index;
                if (pid >= asset_.prototypes.size() || state[pid] == 1) continue;
                if (state[pid] == 0) {
                    state[pid] = 1;
                    const auto& p = asset_.prototypes[pid];
                    proto_cache[pid] = self(self, p.meshes, p.curves, p.sub_instances);
                    state[pid] = 2;
                }
                const ProtoCount& pt = proto_cache[pid];
                uint64_t cnt = g.count();
                c.mesh_tris += pt.mesh_tris * cnt;
                c.curve_segs += pt.curve_segs * cnt;
                c.flat_segs += pt.flat_segs * cnt;
                c.bspline_segs += pt.bspline_segs * cnt;
            }
            return c;
        };

        Totals t;
        for (const auto& m : asset_.meshes) {
            if (opts_.strip_ground && is_carried_ground_part(asset_, m.default_part)) continue;
            t.fixed_mesh_tris += m.triangle_count();
        }
        for (const auto& cv : asset_.curves) {
            if (opts_.strip_ground && is_carried_ground_part(asset_, cv.part)) continue;
            uint64_t segs = cv.segment_count();
            t.fixed_curve_segs += segs;
            if (cv.type == CurveSet::CurveType::FlatLinear) t.fixed_flat_segs += segs;
            else t.fixed_bspline_segs += segs;
        }
        for (const auto& g : asset_.instances) {
            uint32_t pid = g.prototype_index;
            if (pid >= asset_.prototypes.size()) continue;
            if (state[pid] == 0) {
                state[pid] = 1;
                const auto& p = asset_.prototypes[pid];
                proto_cache[pid] = walk_proto(walk_proto, p.meshes, p.curves, p.sub_instances);
                state[pid] = 2;
            }
            const ProtoCount& pt = proto_cache[pid];
            uint64_t cnt = g.count();
            if (cnt >= kLargeInstanceGroupThreshold) {
                t.scatter_mesh_tris += pt.mesh_tris * cnt;
                t.scatter_curve_segs += pt.curve_segs * cnt;
                t.scatter_flat_segs += pt.flat_segs * cnt;
                t.scatter_bspline_segs += pt.bspline_segs * cnt;
            } else {
                t.fixed_mesh_tris += pt.mesh_tris * cnt;
                t.fixed_curve_segs += pt.curve_segs * cnt;
                t.fixed_flat_segs += pt.flat_segs * cnt;
                t.fixed_bspline_segs += pt.bspline_segs * cnt;
            }
        }
        return t;
    }

    uint32_t lookup_mat(MaterialId id) const {
        if (id < mat_map_.size()) return mat_map_[id];
        return SIERRA_MAT_DEFAULT;
    }

    uint32_t lookup_sem(PartId part_id, uint32_t mapped_mat_id) {
        auto [entry, added] = sem_map_.try_emplace(uint64_t(part_id) << 32 | mapped_mat_id);
        if (added) {
            static const PartInfo unknown;
            const auto& p = part_id < asset_.parts.size() ? asset_.parts[part_id] : unknown;
            entry->second = map_semantic_class_to_blood(p.semantic_class, p.name, asset_.category, mapped_mat_id);
        }
        return entry->second;
    }

    void emit_tri(const Vec3& p0, const Vec3& p1, const Vec3& p2,
                  const Vec3& n0, const Vec3& n1, const Vec3& n2,
                  const Vec2& uv0, const Vec2& uv1, const Vec2& uv2,
                  uint32_t mat_id, uint32_t sem_id,
                  bool is_curve,
                  GeneratedAssetHandle& out) {
        if (!is_finite_v3(p0) || !is_finite_v3(p1) || !is_finite_v3(p2)) return;
        Vec3 face_cross = cross(p1 - p0, p2 - p0);
        if (!is_finite_v3(face_cross) || length_sq(face_cross) < 1e-18f) return;

        Vec3 geom_n = safe_unit_normal(face_cross, {0.0f, 0.0f, 1.0f});
        Vec3 un0 = safe_unit_normal(n0, geom_n);
        Vec3 un1 = safe_unit_normal(n1, geom_n);
        Vec3 un2 = safe_unit_normal(n2, geom_n);

        Vec2 fuv0 = is_finite_v2(uv0) ? uv0 : Vec2{0.0f, 0.0f};
        Vec2 fuv1 = is_finite_v2(uv1) ? uv1 : Vec2{0.0f, 0.0f};
        Vec2 fuv2 = is_finite_v2(uv2) ? uv2 : Vec2{0.0f, 0.0f};

        BigskyTriPrim tri{};
        tri.v0[0] = p0.x; tri.v0[1] = p0.y; tri.v0[2] = p0.z;
        tri.v1[0] = p1.x; tri.v1[1] = p1.y; tri.v1[2] = p1.z;
        tri.v2[0] = p2.x; tri.v2[1] = p2.y; tri.v2[2] = p2.z;
        tri.n0[0] = un0.x; tri.n0[1] = un0.y; tri.n0[2] = un0.z;
        tri.n1[0] = un1.x; tri.n1[1] = un1.y; tri.n1[2] = un1.z;
        tri.n2[0] = un2.x; tri.n2[1] = un2.y; tri.n2[2] = un2.z;
        tri.uv0[0] = fuv0.x; tri.uv0[1] = fuv0.y;
        tri.uv1[0] = fuv1.x; tri.uv1[1] = fuv1.y;
        tri.uv2[0] = fuv2.x; tri.uv2[1] = fuv2.y;
        tri.mat_id = std::min<uint32_t>(mat_id, SIERRA_MAT_MAX);
        tri.sem_id = std::min<uint32_t>(sem_id, SIERRA_SEM_MAX);

        out.tris.push_back(tri);
        if (is_curve) out.curve_tri_count++;
        else out.mesh_tri_count++;
    }

    void emit_mesh(const Mesh& m,
                   const Mat4& xf,
                   MaterialId mat_override,
                   PartId part_override,
                   GeneratedAssetHandle& out) {
        if (m.empty()) return;
        if (opts_.strip_ground && !part_override && is_carried_ground_part(asset_, m.default_part)) return;

        float det = mat4_det3x3(xf);
        if (!std::isfinite(det) || std::fabs(det) < 1e-18f) return;
        const bool flip_winding = (det < 0.0f);
        const Mat4 inv = xf.inverse_affine();

        const std::vector<Vec3>* normals_ptr = nullptr;
        if (m.normals.size() == m.positions.size()) {
            normals_ptr = &m.normals;
        } else {
            auto it = computed_normals_.find(&m);
            if (it != computed_normals_.end()) normals_ptr = &it->second;
        }
        const bool has_uvs = (m.uvs.size() == m.positions.size());
        const size_t n_verts = m.positions.size();
        const size_t n_tris = m.indices.size() / 3;

        for (size_t t = 0; t < n_tris; ++t) {
            uint32_t i0 = m.indices[3 * t + 0];
            uint32_t i1 = m.indices[3 * t + 1];
            uint32_t i2 = m.indices[3 * t + 2];
            if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) continue;

            PartId pid = part_override
                             ? part_override
                             : (t < m.face_parts.size() ? m.face_parts[t] : m.default_part);
            if (opts_.strip_ground && is_carried_ground_part(asset_, pid)) continue;

            MaterialId mid = mat_override
                                 ? mat_override
                                 : (t < m.face_materials.size() ? m.face_materials[t] : m.default_material);
            uint32_t mapped_mat = lookup_mat(mid);
            uint32_t mapped_sem = lookup_sem(pid, mapped_mat);

            Vec3 p0 = xf.transform_point(m.positions[i0]);
            Vec3 p1 = xf.transform_point(m.positions[i1]);
            Vec3 p2 = xf.transform_point(m.positions[i2]);

            Vec3 n0 = normals_ptr ? transform_normal_inv_t(inv, (*normals_ptr)[i0]) : Vec3{0, 0, 0};
            Vec3 n1 = normals_ptr ? transform_normal_inv_t(inv, (*normals_ptr)[i1]) : Vec3{0, 0, 0};
            Vec3 n2 = normals_ptr ? transform_normal_inv_t(inv, (*normals_ptr)[i2]) : Vec3{0, 0, 0};

            Vec2 uv0 = has_uvs ? m.uvs[i0] : Vec2{0.0f, 0.0f};
            Vec2 uv1 = has_uvs ? m.uvs[i1] : Vec2{1.0f, 0.0f};
            Vec2 uv2 = has_uvs ? m.uvs[i2] : Vec2{0.0f, 1.0f};

            if (flip_winding) {
                std::swap(p1, p2);
                std::swap(n1, n2);
                std::swap(uv1, uv2);
            }

            emit_tri(p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, mapped_mat, mapped_sem, false, out);
        }
    }

    void emit_curves(const CurveSet& c,
                     const Mat4& xf,
                     MaterialId mat_override,
                     PartId part_override,
                     GeneratedAssetHandle& out) {
        if (!opts_.include_curves || opts_.max_curve_tris == 0 || c.empty()) return;
        PartId pid = part_override ? part_override : c.part;
        if (opts_.strip_ground && is_carried_ground_part(asset_, pid)) return;

        float det = mat4_det3x3(xf);
        if (!std::isfinite(det) || std::fabs(det) < 1e-18f) return;

        MaterialId mid = mat_override ? mat_override : c.material;
        uint32_t mapped_mat = lookup_mat(mid);
        uint32_t mapped_sem = lookup_sem(pid, mapped_mat);

        const bool is_flat = (c.type == CurveSet::CurveType::FlatLinear);
        const bool emit_prism = (!is_flat && use_bspline_prism_);
        const size_t n_verts = c.vertices.size();

        // Approximate uniform scale factor for transforming curve radius into world space.
        float sx = length(xf.transform_vector({1, 0, 0}));
        float sy = length(xf.transform_vector({0, 1, 0}));
        float sz = length(xf.transform_vector({0, 0, 1}));
        float radius_scale = std::cbrt(std::max(1e-12f, sx * sy * sz)) * curve_width_boost_;

        auto eval_point = [&](uint32_t idx) -> Vec4 {
            if (is_flat) {
                return c.vertices[idx];
            }
            const Vec4& a = c.vertices[idx];
            const Vec4& b = c.vertices[idx + 1];
            const Vec4& d = c.vertices[idx + 2];
            return Vec4((a.xyz() + b.xyz() * 4.0f + d.xyz()) * (1.0f / 6.0f),
                        (a.w + 4.0f * b.w + d.w) * (1.0f / 6.0f));
        };

        for (uint32_t idx : c.indices) {
            uint64_t seg_num = curve_seg_cursor_++;
            if (curve_stride_ > 1 && (seg_num % curve_stride_) != 0) continue;
            if (out.curve_tri_count >= opts_.max_curve_tris) return;

            if (is_flat) {
                if (static_cast<size_t>(idx) + 1 >= n_verts) continue;
            } else {
                if (static_cast<size_t>(idx) + 3 >= n_verts) continue;
            }

            Vec4 a_loc = eval_point(idx);
            Vec4 b_loc = eval_point(idx + 1);
            Vec3 pa = xf.transform_point(a_loc.xyz());
            Vec3 pb = xf.transform_point(b_loc.xyz());
            float ra = std::max(a_loc.w * radius_scale, 1e-4f);
            float rb = std::max(b_loc.w * radius_scale, 1e-4f);
            if (!is_finite_v3(pa) || !is_finite_v3(pb) || !is_finite_f(ra) || !is_finite_f(rb)) continue;

            Vec3 axis = pb - pa;
            float seg_len = length(axis);
            if (!std::isfinite(seg_len) || seg_len < 1e-6f) continue;

            Basis frame = Basis::from_normal(axis / seg_len);
            float va = (idx < c.vertex_v.size()) ? c.vertex_v[idx] : 0.0f;
            float vb = (idx + 1 < c.vertex_v.size()) ? c.vertex_v[idx + 1] : 1.0f;

            if (!emit_prism) {
                // Thin ribbon quad (2 triangles) facing frame.bitangent.
                Vec3 a0 = pa - frame.tangent * ra;
                Vec3 a1 = pa + frame.tangent * ra;
                Vec3 b0 = pb - frame.tangent * rb;
                Vec3 b1 = pb + frame.tangent * rb;
                Vec3 rn = frame.bitangent;
                emit_tri(a0, a1, b1, rn, rn, rn, {0.0f, va}, {1.0f, va}, {1.0f, vb},
                         mapped_mat, mapped_sem, true, out);
                emit_tri(a0, b1, b0, rn, rn, rn, {0.0f, va}, {1.0f, vb}, {0.0f, vb},
                         mapped_mat, mapped_sem, true, out);
            } else {
                // 3-sided smooth triangular prism (6 triangles) for B-spline twigs/wires.
                constexpr int kSides = 3;
                Vec3 ring_a[kSides], ring_b[kSides], ring_n[kSides];
                for (int s = 0; s < kSides; ++s) {
                    float ang = kTwoPi * static_cast<float>(s) / static_cast<float>(kSides);
                    Vec3 radial = frame.tangent * std::cos(ang) + frame.bitangent * std::sin(ang);
                    ring_n[s] = radial;
                    ring_a[s] = pa + radial * ra;
                    ring_b[s] = pb + radial * rb;
                }
                for (int s = 0; s < kSides; ++s) {
                    int sn = (s + 1) % kSides;
                    float u0 = static_cast<float>(s) / static_cast<float>(kSides);
                    float u1 = static_cast<float>(s + 1) / static_cast<float>(kSides);
                    emit_tri(ring_a[s], ring_a[sn], ring_b[sn],
                             ring_n[s], ring_n[sn], ring_n[sn],
                             {u0, va}, {u1, va}, {u1, vb},
                             mapped_mat, mapped_sem, true, out);
                    emit_tri(ring_a[s], ring_b[sn], ring_b[s],
                             ring_n[s], ring_n[sn], ring_n[s],
                             {u0, va}, {u1, vb}, {u0, vb},
                             mapped_mat, mapped_sem, true, out);
                }
            }
        }
    }

    void emit_group(const std::vector<Mesh>& meshes,
                    const std::vector<CurveSet>& curves,
                    const std::vector<InstanceGroup>& groups,
                    const Mat4& xf,
                    MaterialId mat_override,
                    PartId part_override,
                    size_t depth,
                    GeneratedAssetHandle& out) {
        if (depth > asset_.prototypes.size() + 2) return; // Cycle guard

        for (const auto& m : meshes) {
            emit_mesh(m, xf, mat_override, part_override, out);
        }
        for (const auto& c : curves) {
            emit_curves(c, xf, mat_override, part_override, out);
        }
        for (const auto& g : groups) {
            if (g.prototype_index >= asset_.prototypes.size()) continue;
            const Prototype& proto = asset_.prototypes[g.prototype_index];
            const size_t n = g.transforms.size();
            const size_t step = (depth == 0 && n >= kLargeInstanceGroupThreshold && scatter_inst_stride_ > 1)
                                    ? static_cast<size_t>(scatter_inst_stride_)
                                    : 1;
            for (size_t i = 0; i < n; i += step) {
                MaterialId child_mat = mat_override;
                PartId child_part = part_override;
                if (i < g.states.size()) {
                    if (g.states[i].material_override != 0) child_mat = g.states[i].material_override;
                    if (g.states[i].part_override != 0) child_part = g.states[i].part_override;
                }
                Mat4 child_xf = xf * g.transforms[i];
                emit_group(proto.meshes, proto.curves, proto.sub_instances,
                           child_xf, child_mat, child_part, depth + 1, out);
            }
        }
    }

    const AssetGeometry& asset_;
    BridgeGenOptions opts_;
    std::vector<uint32_t> mat_map_;
    std::unordered_map<uint64_t, uint32_t> sem_map_; // by part and material
    std::unordered_map<const Mesh*, std::vector<Vec3>> computed_normals_;
    bool use_bspline_prism_ = false;
    uint64_t scatter_inst_stride_ = 1;
    uint64_t curve_stride_ = 1;
    float curve_width_boost_ = 1.0f;
    uint64_t curve_seg_cursor_ = 0;
};

} // namespace

/* ==========================================================================
 * Extern "C" Public C11 ABI Implementation
 * ========================================================================== */

extern "C" {

int32_t sierra_bridge_available(void) {
    clear_error();
    // Touch MaterialLibrary::default_library() to confirm libsierra_core linkage is live.
    return MaterialLibrary::default_library().size() > 0 ? 1 : 0;
}

int32_t sierra_bridge_default_assets_dir(char* out_path, uint64_t cap) {
    try {
        clear_error();
        fs::path dir = resolve_assets_dir(nullptr);
        if (dir.empty()) {
            set_error("Unable to locate BigSky assets directory");
            return -1;
        }
        return copy_string_out(dir.string(), out_path, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_default_assets_dir");
        return -1;
    }
}

int32_t sierra_bridge_count_assets(const char* assets_dir) {
    try {
        clear_error();
        fs::path dir = resolve_assets_dir(assets_dir);
        if (dir.empty()) {
            set_error("Assets directory not found");
            return -1;
        }
        std::error_code ec;
        int32_t count = 0;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) {
                set_error("Error scanning assets directory: " + ec.message());
                return -1;
            }
            if (entry.is_regular_file(ec) && entry.path().extension() == ".so") {
                ++count;
            }
        }
        return count;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_count_assets");
        return -1;
    }
}

int32_t sierra_bridge_list_assets(const char* assets_dir, char* out_json, uint64_t cap) {
    try {
        clear_error();
        fs::path dir = resolve_assets_dir(assets_dir);
        if (dir.empty()) {
            set_error("Assets directory not found");
            return -1;
        }

        std::error_code ec;
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) {
                set_error("Error scanning assets directory: " + ec.message());
                return -1;
            }
            if (entry.is_regular_file(ec) && entry.path().extension() == ".so") {
                files.push_back(fs::weakly_canonical(entry.path(), ec));
            }
        }
        std::sort(files.begin(), files.end());

        std::string json;
        json.reserve(files.size() * 140 + 4);
        json.push_back('[');

        auto& cache = plugin_cache();
        std::lock_guard lock(cache.mu);
        for (size_t i = 0; i < files.size(); ++i) {
            if (i > 0) json.push_back(',');
            const std::string pstr = files[i].string();
            auto it = cache.by_path.find(pstr);
            std::string name = files[i].stem().string();
            std::string category;
            std::string desc;
            if (it != cache.by_path.end() && it->second) {
                name = it->second->name;
                category = it->second->category;
                desc = it->second->description;
            }
            json += "{\"name\":";
            json_append_escaped(json, name);
            json += ",\"category\":";
            json_append_escaped(json, category);
            json += ",\"description\":";
            json_append_escaped(json, desc);
            json += ",\"path\":";
            json_append_escaped(json, pstr);
            json.push_back('}');
        }
        json.push_back(']');

        return copy_string_out(json, out_json, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_list_assets");
        return -1;
    }
}

int32_t sierra_bridge_probe_asset(const char* so_path, char* out_json, uint64_t cap) {
    try {
        clear_error();
        fs::path resolved = resolve_so_path(so_path);
        if (resolved.empty()) {
            set_error(std::string("Asset plugin not found: ") + (so_path ? so_path : "<null>"));
            return -1;
        }
        std::string err;
        auto cached = get_or_load_plugin(resolved, &err);
        if (!cached) {
            set_error(std::move(err));
            return -1;
        }
        std::string json;
        json.reserve(256);
        json += "{\"api_version\":";
        json += std::to_string(cached->api_version);
        json += ",\"name\":";
        json_append_escaped(json, cached->name);
        json += ",\"category\":";
        json_append_escaped(json, cached->category);
        json += ",\"description\":";
        json_append_escaped(json, cached->description);
        json += ",\"path\":";
        json_append_escaped(json, cached->canonical_path);
        json.push_back('}');
        return copy_string_out(json, out_json, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_probe_asset");
        return -1;
    }
}

uint64_t sierra_bridge_generate(
    const char* so_path,
    uint64_t seed,
    float age,
    float moisture,
    float weathering,
    float burn_severity,
    float snow_load,
    float season,
    const char* params_kv) {
    try {
        clear_error();
        fs::path resolved = resolve_so_path(so_path);
        if (resolved.empty()) {
            set_error(std::string("Asset plugin not found: ") + (so_path ? so_path : "<null>"));
            return 0;
        }

        std::string err;
        auto cached = get_or_load_plugin(resolved, &err);
        if (!cached) {
            set_error(std::move(err));
            return 0;
        }

        EnvState env{};
        env.age = clampf(std::isfinite(age) ? age : 0.65f, 0.0f, 1.0f);
        env.moisture = clampf(std::isfinite(moisture) ? moisture : 0.25f, 0.0f, 1.0f);
        env.weathering = clampf(std::isfinite(weathering) ? weathering : 0.55f, 0.0f, 1.0f);
        env.burn_severity = clampf(std::isfinite(burn_severity) ? burn_severity : 0.0f, 0.0f, 1.0f);
        env.wind_damage = 0.0f;
        env.snow_load = clampf(std::isfinite(snow_load) ? snow_load : 0.0f, 0.0f, 1.0f);
        env.season = clampf(std::isfinite(season) ? season : 0.55f, 0.0f, 1.0f);

        AssetParams params{};
        BridgeGenOptions opts{};
        parse_params_kv(params_kv, params, env, opts);

        AssetGeometry geom{};
        geom_ops::GeometryOnlyScope no_shading; // a BigskyTriPrim has no room for surface attributes
        if (!cached->plugin.generate(Seed::from_u64(seed), params, env, geom)) {
            set_error("Asset generator returned false for " + cached->name);
            return 0;
        }
        if (geom.asset_name.empty()) geom.asset_name = cached->name;
        if (geom.category.empty()) geom.category = cached->category;

        AssetFlattener flattener(geom, opts);
        auto flat = flattener.flatten();
        if (!flat) {
            set_error("Failed to flatten geometry for " + cached->name);
            return 0;
        }

        auto& store = handle_store();
        uint64_t handle = store.next_id.fetch_add(1, std::memory_order_relaxed);
        if (handle == 0) handle = store.next_id.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard lock(store.mu);
            store.live.emplace(handle, std::move(flat));
        }
        return handle;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 0;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_generate");
        return 0;
    }
}

uint64_t sierra_bridge_tri_count(uint64_t handle) {
    try {
        clear_error();
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return 0;
        }
        return static_cast<uint64_t>(flat->tris.size());
    } catch (const std::exception& e) {
        set_error(e.what());
        return 0;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_tri_count");
        return 0;
    }
}

int32_t sierra_bridge_copy_tris(
    uint64_t handle,
    float* out_v0,
    float* out_v1,
    float* out_v2,
    float* out_n0,
    float* out_n1,
    float* out_n2,
    float* out_uv0,
    float* out_uv1,
    float* out_uv2,
    uint32_t* out_mat_id,
    uint32_t* out_sem_id,
    uint64_t max_tris) {
    try {
        clear_error();
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return -1;
        }
        const uint64_t count = std::min<uint64_t>(flat->tris.size(), max_tris);
        if (count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            set_error("Triangle count exceeds int32 return range");
            return -1;
        }
        for (uint64_t i = 0; i < count; ++i) {
            const BigskyTriPrim& t = flat->tris[static_cast<size_t>(i)];
            const size_t i3 = static_cast<size_t>(i) * 3;
            const size_t i2 = static_cast<size_t>(i) * 2;
            if (out_v0) { out_v0[i3 + 0] = t.v0[0]; out_v0[i3 + 1] = t.v0[1]; out_v0[i3 + 2] = t.v0[2]; }
            if (out_v1) { out_v1[i3 + 0] = t.v1[0]; out_v1[i3 + 1] = t.v1[1]; out_v1[i3 + 2] = t.v1[2]; }
            if (out_v2) { out_v2[i3 + 0] = t.v2[0]; out_v2[i3 + 1] = t.v2[1]; out_v2[i3 + 2] = t.v2[2]; }
            if (out_n0) { out_n0[i3 + 0] = t.n0[0]; out_n0[i3 + 1] = t.n0[1]; out_n0[i3 + 2] = t.n0[2]; }
            if (out_n1) { out_n1[i3 + 0] = t.n1[0]; out_n1[i3 + 1] = t.n1[1]; out_n1[i3 + 2] = t.n1[2]; }
            if (out_n2) { out_n2[i3 + 0] = t.n2[0]; out_n2[i3 + 1] = t.n2[1]; out_n2[i3 + 2] = t.n2[2]; }
            if (out_uv0) { out_uv0[i2 + 0] = t.uv0[0]; out_uv0[i2 + 1] = t.uv0[1]; }
            if (out_uv1) { out_uv1[i2 + 0] = t.uv1[0]; out_uv1[i2 + 1] = t.uv1[1]; }
            if (out_uv2) { out_uv2[i2 + 0] = t.uv2[0]; out_uv2[i2 + 1] = t.uv2[1]; }
            if (out_mat_id) out_mat_id[i] = t.mat_id;
            if (out_sem_id) out_sem_id[i] = t.sem_id;
        }
        return static_cast<int32_t>(count);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_copy_tris");
        return -1;
    }
}

int32_t sierra_bridge_copy_interleaved_tris(
    uint64_t handle,
    void* out_tri_prims,
    uint64_t max_tris) {
    try {
        clear_error();
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return -1;
        }
        const uint64_t count = std::min<uint64_t>(flat->tris.size(), max_tris);
        if (count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            set_error("Triangle count exceeds int32 return range");
            return -1;
        }
        if (count > 0) {
            if (!out_tri_prims) {
                set_error("Null output pointer passed to sierra_bridge_copy_interleaved_tris");
                return -1;
            }
            std::memcpy(out_tri_prims, flat->tris.data(),
                        static_cast<size_t>(count) * sizeof(BigskyTriPrim));
        }
        return static_cast<int32_t>(count);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_copy_interleaved_tris");
        return -1;
    }
}

int32_t sierra_bridge_view_flat_mesh(uint64_t handle, SierraFlatMesh* out_view) {
    try {
        clear_error();
        if (!out_view) {
            set_error("Null out_view passed to sierra_bridge_view_flat_mesh");
            return -1;
        }
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return -1;
        }
        out_view->tri_count = static_cast<uint64_t>(flat->tris.size());
        out_view->tris = flat->tris.empty() ? nullptr : flat->tris.data();
        for (int i = 0; i < 3; ++i) {
            out_view->bounds_min[i] = flat->bounds_min[i];
            out_view->bounds_max[i] = flat->bounds_max[i];
        }
        out_view->estimated_mass_kg = flat->estimated_mass_kg;
        out_view->mesh_tri_count = flat->mesh_tri_count;
        out_view->curve_tri_count = flat->curve_tri_count;
        out_view->part_count = flat->part_count;
        out_view->flags = flat->flags;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_view_flat_mesh");
        return -1;
    }
}

int32_t sierra_bridge_get_bounds(
    uint64_t handle,
    float* out_min3,
    float* out_max3,
    double* out_mass_kg) {
    try {
        clear_error();
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return -1;
        }
        if (out_min3) {
            out_min3[0] = flat->bounds_min[0];
            out_min3[1] = flat->bounds_min[1];
            out_min3[2] = flat->bounds_min[2];
        }
        if (out_max3) {
            out_max3[0] = flat->bounds_max[0];
            out_max3[1] = flat->bounds_max[1];
            out_max3[2] = flat->bounds_max[2];
        }
        if (out_mass_kg) {
            *out_mass_kg = flat->estimated_mass_kg;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_get_bounds");
        return -1;
    }
}

int32_t sierra_bridge_get_asset_meta(uint64_t handle, char* out_json, uint64_t cap) {
    try {
        clear_error();
        auto flat = lookup_handle(handle);
        if (!flat) {
            set_error("Invalid sierra bridge handle");
            return -1;
        }
        std::string json;
        json.reserve(256);
        json += "{\"name\":";
        json_append_escaped(json, flat->asset_name);
        json += ",\"category\":";
        json_append_escaped(json, flat->category);
        json += ",\"tri_count\":";
        json += std::to_string(flat->tris.size());
        json += ",\"mesh_tri_count\":";
        json += std::to_string(flat->mesh_tri_count);
        json += ",\"curve_tri_count\":";
        json += std::to_string(flat->curve_tri_count);
        json += ",\"part_count\":";
        json += std::to_string(flat->part_count);
        json += ",\"mass_kg\":";
        json_append_float(json, flat->estimated_mass_kg);
        json += ",\"bounds_min\":[";
        json_append_float(json, flat->bounds_min[0]); json.push_back(',');
        json_append_float(json, flat->bounds_min[1]); json.push_back(',');
        json_append_float(json, flat->bounds_min[2]);
        json += "],\"bounds_max\":[";
        json_append_float(json, flat->bounds_max[0]); json.push_back(',');
        json_append_float(json, flat->bounds_max[1]); json.push_back(',');
        json_append_float(json, flat->bounds_max[2]);
        json += "]}";
        return copy_string_out(json, out_json, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_get_asset_meta");
        return -1;
    }
}

void sierra_bridge_free(uint64_t handle) {
    if (handle == 0) return;
    try {
        auto& st = handle_store();
        std::lock_guard lock(st.mu);
        st.live.erase(handle);
    } catch (...) {
        // Never throw across C ABI on free.
    }
}

int32_t sierra_bridge_knowledge_counts(
    const char* knowledge_dir,
    int32_t* out_material_count,
    int32_t* out_species_count) {
    try {
        clear_error();
        fs::path dir = resolve_knowledge_dir(knowledge_dir);
        if (dir.empty()) {
            set_error("BigSky knowledge directory not found");
            return -1;
        }
        auto lib = get_or_load_knowledge(dir);
        if (out_material_count) *out_material_count = static_cast<int32_t>(lib->materials().size());
        if (out_species_count) *out_species_count = static_cast<int32_t>(lib->species().size());
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_knowledge_counts");
        return -1;
    }
}

int32_t sierra_bridge_knowledge_list_materials_json(
    const char* knowledge_dir,
    char* out_json,
    uint64_t cap) {
    try {
        clear_error();
        fs::path dir = resolve_knowledge_dir(knowledge_dir);
        if (dir.empty()) {
            set_error("BigSky knowledge directory not found");
            return -1;
        }
        auto lib = get_or_load_knowledge(dir);
        std::string json;
        json.reserve(lib->materials().size() * 180 + 4);
        json.push_back('[');
        for (size_t i = 0; i < lib->materials().size(); ++i) {
            if (i > 0) json.push_back(',');
            const auto& prof = lib->materials()[i];
            const auto& m = prof.material;
            uint32_t mapped_mat = map_physical_material_to_blood(m, mat_id(BuiltinMaterial::BuiltinCount));
            Vec3 rgb = m.reflectance.to_linear_srgb();
            json += "{\"name\":";
            json_append_escaped(json, m.name);
            json += ",\"category\":";
            json_append_escaped(json, prof.category);
            json += ",\"mat_id\":";
            json += std::to_string(mapped_mat);
            json += ",\"roughness\":";
            json_append_float(json, m.roughness);
            json += ",\"metallic\":";
            json_append_float(json, m.metallic);
            json += ",\"ior\":";
            json_append_float(json, m.ior);
            json += ",\"thermal_emissivity\":";
            json_append_float(json, m.thermal_emissivity);
            json += ",\"combustibility\":";
            json_append_float(json, m.combustibility);
            json += ",\"rgb\":[";
            json_append_float(json, clampf(rgb.x, 0.0f, 1.0f)); json.push_back(',');
            json_append_float(json, clampf(rgb.y, 0.0f, 1.0f)); json.push_back(',');
            json_append_float(json, clampf(rgb.z, 0.0f, 1.0f));
            json += "],\"nir_850\":";
            json_append_float(json, m.reflectance.nir_850nm());
            json.push_back('}');
        }
        json.push_back(']');
        return copy_string_out(json, out_json, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_knowledge_list_materials_json");
        return -1;
    }
}

int32_t sierra_bridge_knowledge_list_species_json(
    const char* knowledge_dir,
    char* out_json,
    uint64_t cap) {
    try {
        clear_error();
        fs::path dir = resolve_knowledge_dir(knowledge_dir);
        if (dir.empty()) {
            set_error("BigSky knowledge directory not found");
            return -1;
        }
        auto lib = get_or_load_knowledge(dir);
        std::string json;
        json.reserve(lib->species().size() * 192 + 4);
        json.push_back('[');
        bool first = true;
        for (const auto& [id, sp] : lib->species()) {
            if (!first) json.push_back(',');
            first = false;
            json += "{\"species_id\":";
            json_append_escaped(json, sp.species_id);
            json += ",\"common_name\":";
            json_append_escaped(json, sp.common_name);
            json += ",\"growth_habit\":";
            json_append_escaped(json, sp.growth_habit);
            json += ",\"foliage_type\":";
            json_append_escaped(json, sp.foliage_type);
            json += ",\"height_typical_m\":";
            json_append_float(json, sp.height_typical_m);
            json += ",\"crown_radius_to_height\":";
            json_append_float(json, sp.crown_radius_to_height);
            json += ",\"combustibility\":";
            json_append_float(json, sp.combustibility);
            json += ",\"foliage_nir_850\":";
            json_append_float(json, sp.foliage_live_reflectance.nir_850nm());
            json.push_back('}');
        }
        json.push_back(']');
        return copy_string_out(json, out_json, cap);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("Unknown C++ exception in sierra_bridge_knowledge_list_species_json");
        return -1;
    }
}

const char* sierra_bridge_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
