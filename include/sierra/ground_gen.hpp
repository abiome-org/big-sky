#pragma once

#include "sierra/geom_ops.hpp"

#include <array>
#include <functional>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

// Instanced 3D ground: a palette of small prototypes (stones, clods, needles, leaves, blades), the plants
// between ankle and head height, and a population engine that lays them over any surface described by a callback.
//
// tile.json "ground" block
// ------------------------
// Every field is optional, and so is the block. Without a field the tile compiler infers its value from
// landcover_u8, albedo_rgbnir_f32, vegetation, tree props, roads and waterways.
//
//   "ground": {
//     "biome": "montane_conifer",   // a name from ground_biome_name()
//     "detail_density": 1.0,        // GroundQuery::detail_density, 0 leaves the ground bare
//     "wear_f32": "wear.f32",       // 0 untouched .. 1 trodden or driven bare
//     "gravel_f32": "gravel.f32",   // 0 native soil .. 1 full aggregate cover
//     "canopy_f32": "canopy.f32",   // 0 open sky .. 1 closed tree canopy
//     "burn_f32": "burn.f32",       // 0 unburned .. 1 burned to mineral soil
//     "moisture_f32": "moisture.f32",     // 0 dry .. 1 saturated. Also wets the shading of the terrain
//     "understory_f32": "understory.f32", // 0 open floor .. 1 dense saplings and shrubs
//     "refuse_f32": "refuse.f32",         // 0 clean .. 1 strewn with rubbish
//     "rows": 321, "cols": 321      // shared by all rasters
//   }
//
// Rubbish lies only where "refuse_f32" says so. Without "understory_f32", saplings and shrubs grow only where "biome"
// names a wild one.
//
// Raster paths are relative to tile.json. Each file holds rows * cols little-endian float32 values,
// row-major from the north-west corner, edge-inclusive over the tile bounds like the DEM.
namespace sierra::ground {

enum class GroundBiome : uint8_t {
    Default = 0,
    MontaneConifer,
    TemperateBroadleaf,
    MediterraneanSavanna,
    BorealTaiga,
    AridChaparral,
    PostWildfireBurn,
    CampEarth,          // Trodden dirt, gravel, wheel ruts, sparse verge weeds
    InformalSettlement, // Packed earth, rubble and grit, scattered dry grass
    RiparianValley
};
inline constexpr size_t kGroundBiomeCount = 10;

// Snake case, e.g. "montane_conifer". Parsing throws std::invalid_argument on an unknown name.
GroundBiome parse_ground_biome(std::string_view name);
std::string_view ground_biome_name(GroundBiome biome);

// Semantic part tags: 1 terrain.ground, 2 terrain.cliff_rock, 3 terrain.grass_lawn.
enum class GroundFamily : uint8_t {
    SoilClods = 0,   // 1: clods, crumbs, pebbles and low hummocks
    GravelCarpet,    // 1: crushed aggregate over a bed of fines
    ConiferDuff,     // 1: needle thatch, twigs, bark flakes and cones on a humus mound
    BroadleafLitter, // 1: curled leaves, sticks and leaf mold
    TurfFine,        // 3: sward for cells near 0.5 m
    TurfMed,         // 3: sward for cells near 1 m
    TurfCoarse,      // 3: sward for cells near 2 m, with wider blades
    Bunchgrass,      // 3: cured tussocks with green basal shoots and seed heads
    MossCushion,     // 3: pillowed moss and lichen
    ScreeTalus,      // 2: stratified slabs, blocks and chips
    RiverCobble,     // 1: water-worn cobbles and shingle. Local +X points downstream
    RiparianSedge,   // 3: arching sedge and rush clumps
    BurnCharDebris   // 1: charred wood, scorched clods and ash pockets
};
inline constexpr size_t kGroundFamilyCount = 13;

// The layers above the ground cover. Shrubs, saplings and ferns are prototypes whose sub_instances point at a shared
// shoot or frond elsewhere in the palette.
enum class GroundStratum : uint8_t {
    Fern = 0,         // Arching fronds, to 0.9 m
    Forb,             // Broad-leaved herbs and wildflowers in small colonies, 0.15 to 0.45 m
    WoodlandGrass,    // Loose tufts of long, lax blades
    ConiferSeedling,  // 0.2 to 0.5 m
    ConiferSapling,   // 0.7 to 1.6 m
    BroadleafSapling, // 0.8 to 1.7 m
    Bramble,          // Interlaced arching canes
    Shrub,            // Many crooked stems under small stiff leaves, 0.9 to 1.8 m
    WillowThicket,    // Upright whips with narrow leaves, 1.3 to 2.2 m
    TwigFall,         // Fallen twigs, broken branches and curls of bark
    LeafDrift,        // Leaves heaped along an obstacle. Local +X runs along it
    Refuse            // Cans, bottles, card, film, shards and offcuts
};
inline constexpr size_t kGroundStratumCount = 12;

struct GroundFamilyInfo {
    uint32_t first = 0, count = 0; // Range in GroundPalette::prototypes
    float radius = .5f;            // Footprint radius in metres at unit scale
    float height = 0;              // Tallest point above z = 0 at unit scale
    PartId part = 1;
    bool live = false;             // Chlorophyll-bearing, so tinting preserves the NIR plateau
    Vec3 albedo{.1f};              // Mean linear RGB seen from the zenith
    float nir = .15f;              // Mean 850 nm reflectance seen from the zenith
};

// Prototypes are authored in metres, centred on the origin with z = 0 at grade. At unit scale every stone,
// needle and blade has its true size, so scale instances uniformly and stay within about 0.4 to 1.6 near a
// camera. To cover a wider cell use more instances, or a coarser turf class. Edges thin out irregularly and roots or skirts
// reach 1.5 to 4 cm below grade.
//
// Meshes of broken stone and earth leave Mesh::normals empty: vertices are shared and shading is faceted.
struct GroundPalette {
    GroundBiome biome = GroundBiome::Default;
    std::vector<Prototype> prototypes;
    std::array<GroundFamilyInfo, kGroundFamilyCount> families{};
    std::array<GroundFamilyInfo, kGroundStratumCount> strata{};

    // Registers materials named "ground/<biome>/...". Rendering needs the same library (or a copy of it):
    // RenderScene::materials for terrain prototypes, AssetGeometry::custom_materials for asset prototypes.
    // Rebuilding a biome reuses its material ids.
    static GroundPalette build(MaterialLibrary& library, Seed seed, GroundBiome biome, bool include_forbs = true);

    const GroundFamilyInfo& info(GroundFamily f) const { return families[size_t(f)]; }
    std::span<const Prototype> variants(GroundFamily f) const {
        return std::span(prototypes).subspan(info(f).first, info(f).count);
    }
    const GroundFamilyInfo& info(GroundStratum s) const { return strata[size_t(s)]; }
    std::span<const Prototype> variants(GroundStratum s) const {
        return std::span(prototypes).subspan(info(s).first, info(s).count);
    }
    AssetStats stats() const; // Unique triangles, curve segments and resident bytes
};

// The surface at one point. Defaults describe open, dry, untouched soil far from any feature.
struct GroundSample {
    float z = 0;             // Top of the visible surface, including any draped road mesh
    Vec3 normal{0, 0, 1};
    float slope_deg = -1;    // Negative: derived from the normal
    uint8_t part = 1;        // Landcover: 1 soil, 2 rock, 3 grass. Nothing grows on other codes
    // Signed distance in metres to buildings, slabs and paved roads, negative inside. No instance is centred
    // where this is negative, and footprints shrink to stay clear. Do not include unpaved roads.
    float paving_clearance = std::numeric_limits<float>::infinity();
    // Signed distance to the nearest road edge, negative on the carriageway.
    float road_dist = std::numeric_limits<float>::infinity();
    float road_half_width = 0;    // Places wheel tracks and the crown of an unpaved road. Zero omits them
    bool road_unpaved = false;    // Gravel or dirt: ground cover also lies on the carriageway
    float road_gravel = 1;        // 0 .. 1, the stone spread on an unpaved road. `gravel` can add more
    uint32_t road_instance_id = 0; // Given, with part 5, to aggregate on the carriageway
    // Signed distance to the waterline, negative in the water.
    float water_dist = std::numeric_limits<float>::infinity();
    Vec2 flow_dir{1, 0};     // Downstream direction near water
    // Signed distance to the nearest trunk, rock or log. Herbs crowd around them, and nothing woody grows inside.
    float shelter_dist = std::numeric_limits<float>::infinity();
    // Distance to a building, wall or fence, where eaves drip and litter lodges. Leave out roads.
    float wall_dist = std::numeric_limits<float>::infinity();
    float wear = 0, gravel = 0, canopy = 0, burn = 0, moisture = 0; // 0 .. 1
    float understory = 0, refuse = 0; // 0 .. 1
    float drift = 0;         // 0 .. 1, litter banked against an obstacle
    bool has_albedo_prior = false;
    Vec4 albedo_rgbnir;      // Measured or macro-scale linear RGB + 850 nm reflectance
};
using GroundSampler = std::function<GroundSample(Vec2)>; // Called from several threads at once

struct GroundQuery {
    Vec2 min_xy, max_xy;     // For other outlines return paving_clearance < 0 outside
    GroundSampler sample;
    Seed seed;
    float detail_density = 1;       // Scales cover and the instance budget
    size_t max_instances = 160'000; // Budget at detail_density = 1. Large areas use wider cells to meet it
};

struct GroundPopulation {
    // One group per palette prototype, in the same order. Groups may be empty.
    std::vector<InstanceGroup> groups;
    float cell_m = 1;       // Open-terrain cell. Edges, roads and banks subdivide to about 0.5 m
    size_t candidates = 0;  // Placements before the budget was applied

    size_t count() const;
    size_t count(const GroundPalette& palette, GroundFamily family) const;
    size_t count(const GroundPalette& palette, GroundStratum stratum) const;
};

// Deterministic in the query seed. Throws std::invalid_argument on an empty domain or a missing sampler.
GroundPopulation populate_ground(const GroundPalette& palette, const GroundQuery& query);

// Move the prototypes that have instances into a scene, along with the shoots they are built from, e.g.
// RenderScene::terrain_prototypes and terrain_instances or TerrainBuildResult::scatter_prototypes and scatter_instances.
void append_ground(GroundPalette&& palette, GroundPopulation&& population, std::vector<Prototype>& prototypes,
                   std::vector<InstanceGroup>& instances);

} // namespace sierra::ground
