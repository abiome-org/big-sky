#pragma once

#include "sierra/knowledge.hpp"
#include "sierra/renderer.hpp"

#include <memory>
#include <optional>

namespace sierra {

inline constexpr std::array<std::string_view, 17> semantic_classes{
    "background",           "terrain.ground",       "terrain.cliff_rock",
    "terrain.grass_lawn",   "water.surface",        "road.surface",
    "building.wall",        "building.roof",        "building.window_glass",
    "building.solar_panel", "vegetation.tree_wood", "vegetation.tree_foliage",
    "vegetation.shrub",     "infrastructure.other", "terrain.concrete",
    "life.person",          "life.animal"};

struct InstanceMeta {
    uint32_t instance_id = 0;
    std::string kind, species_id, roof_type, roof_material, wall_material, trim_material;
    float height_m = 0, area_m2 = 0, crown_radius_m = 0, health = 1;
    float burn_severity = 0, flood_depth_m = 0, wind_damage = 0;
    int group_id = 0;
};

struct GeoReference {
    double origin_lat = 0, origin_lon = 0, datum_elevation_m = 0;
    std::string crs;
};

enum class DetailPass { Massing, Materials, ArchitecturalDetail, MicroDetail };
struct DetailPasses {
    bool massing = true, materials = true, architectural_detail = true, micro_detail = true;
};

struct RegionalDEM {
    Vec2 min_xy, max_xy; // sample centres, local metres
    int rows = 0, cols = 0;
    std::vector<float> elevation_m; // north-up, absolute world Z
};

// One raster of the land around a tile, centred on it. Grids are north-up and edge-inclusive, and those that the
// tile leaves out are empty.
struct RegionLevel {
    float half_extent_m = 0;
    Vec2 min_xy, max_xy;
    int rows = 0, cols = 0;
    std::vector<float> elevation_m; // absolute world Z
    std::vector<Vec4> albedo_rgbnir;
    std::vector<uint8_t> landcover;  // semantic part IDs, as in TerrainRaster
    std::vector<float> tree_density; // stems per hectare
};
struct RegionTreeMix {
    std::string plugin;
    float share = 1; // relative to the others
    float height_m = 0;
};
struct RegionRoad {
    float width_m = 0;
    std::string material;
    std::vector<Vec2> points;
};
enum class RegionRoof { Flat, Gable, Hip, Shed };
struct RegionStructure {
    Vec2 position;
    float yaw_deg = 0;
    Vec3 size_m; // width, depth and height
    RegionRoof roof = RegionRoof::Gable;
    Vec4 albedo_rgbnir;
};
struct RegionSpec {
    std::vector<RegionLevel> levels; // finest first, each wider than the one before
    std::vector<RegionTreeMix> tree_mix;
    std::optional<float> water_level_m;
    std::vector<RegionRoad> roads;
    std::vector<RegionStructure> structures;
};

// Owns the stable prototype addresses referenced by scene.assets and scene.backdrop. Move the tile
// as a whole and keep it alive for the duration of render_scene().
struct CompiledTile {
    std::string tile_id, atmosphere_preset;
    uint64_t seed = 0;
    GeoReference georef;
    SatelliteSensorSpec sensor = sensor_spec(SensorProfile::Naip);
    std::optional<double> sensor_altitude_m;
    Vec2 min_xy, max_xy;
    int rows = 0, cols = 0;
    std::optional<RegionalDEM> regional_dem; // the finest region level when the tile has no survey of its own
    std::optional<RegionSpec> region;
    bool clouds_in_orbital = false; // survey aircraft fly in clear air unless asked
    DetailPasses passes;
    std::vector<std::filesystem::path> inputs;
    std::vector<InstanceMeta> instances;
    std::vector<std::unique_ptr<AssetGeometry>> prototypes;
    std::shared_ptr<const TerrainEventField> event_field;
    RenderScene scene;

    float elevation(Vec2 xy) const;
    void set_atmosphere(std::string_view preset);
};

// An explicit pass enables every stage through that pass, overriding tile flags.
CompiledTile compile_tile(const std::filesystem::path& path, const KnowledgeLibrary& knowledge = KnowledgeLibrary{},
                          std::optional<DetailPass> pass = std::nullopt);

} // namespace sierra
