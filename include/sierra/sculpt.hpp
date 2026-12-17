#pragma once

#include "sierra/mesh_io.hpp"
#include "sierra/plugin.hpp"

namespace sierra {

// Heights are additive metres in the destination DEM's row order. A mask
// may stand alone or attenuate both the deltas and selected brush strokes.
struct HeightPatch {
    int row = 0, col = 0, rows = 0, cols = 0;
    std::vector<float> heights, mask;
};

enum class TerrainOp {
    Raise,
    Lower,
    Flatten,
    Smooth,
    Pinch,
    Terrace,
    NoiseDisplace,
    CarveChannel,
    GradePad,
    HydraulicErosion,
    ThermalErosion,
    Paint
};
struct TerrainStroke {
    TerrainOp op = TerrainOp::Raise;
    Vec2 center{};
    std::vector<Vec2> path{};                       // Optional polyline replaces center.
    float radius = 1, strength = 1, hardness = 0; // Hardness = fraction with full influence.
    float height = 0, spacing = 1;                // Target elevation and terrace/noise wavelength.
    Vec2 half_extents{};                          // GradePad rectangle. Radius is the outer feather.
    float angle_deg = 0;
    int mask = -1; // Optional index into SculptLayer::patches.
    uint64_t seed = 0;
    int iterations = 1, droplets = 4000, steps = 48;
    float talus_deg = 33, capacity = 4, evaporation = .025f, inertia = .15f;
    float min_slope_deg = 0, max_slope_deg = 90; // Mask in the currently sculpted surface.
    int material = -1, landcover = -1;
    Vec3 albedo{-1};
    float moisture = -1, wear = -1, snow_m = -1, burn = -1;
};

enum class MeshOp { Grab, Inflate, Crease, Flatten, Smooth, ClayBuild, ChiselCrack, BendTwist };
struct MeshStroke {
    MeshOp op = MeshOp::Grab;
    size_t mesh = 0;
    Vec3 center{}, axis{0, 0, 1}, delta{};
    float radius = 1, strength = 1, hardness = 0;
    float edge_length = 0; // Target edge length in metres. Zero preserves topology.
    float width = .05f;    // Chisel / crease half width across axis.
    float angle_deg = 0;
};

enum class TubeOp { Pose, Bend, Twist, Radius, Flare, Prune, Graft };
struct TubeStroke {
    TubeOp op = TubeOp::Pose;
    size_t graph = 0, node = 0;
    Vec3 delta{}, axis{0, 0, 1};
    float angle_deg = 0, falloff_m = 0; // Bend/twist build gradually along the branch.
    float scale = 1, flare = 0, radius = .02f, attachment_distance = .35f;
    std::vector<size_t> meshes{}; // Empty selects meshes matching skeleton parts.
};

enum class InstanceOp { Add, Move, Rotate, Scale, Delete, Replace, Prune };
struct InstanceEdit {
    InstanceOp op = InstanceOp::Add;
    uint32_t id = 0;
    std::filesystem::path source{}; // Local mesh or trusted native .so plugin.
    Vec3 position{};              // Move/add in world metres. Z is relative when seated.
    Vec3 axis{0, 0, 1};
    float angle_deg = 0, scale = 1;
    bool seat = true, grade = true, preserve_structure = false;
    Vec2 pad_half_extents{};
    float blend_width = 1;
    float radius = 0; // Prune instances whose anchors are in this XY disk.
    std::string kind{};
};

struct SculptLayer {
    uint64_t seed = 42;
    std::vector<HeightPatch> patches;
    std::vector<TerrainStroke> terrain;
    std::vector<MeshStroke> meshes;
    std::vector<TubeStroke> tubes;
    std::vector<InstanceEdit> instances;

    static SculptLayer load(const std::filesystem::path&);
    void save(const std::filesystem::path&, bool binary_patches = false) const;
};

AssetGeometry load_sculpt_asset(const std::filesystem::path&, Seed seed = {}, const AssetParams& = {},
                                const EnvState& = {});
void sculpt_mesh(Mesh&, const MeshStroke&, const AttrBakeOptions& = {});
void sculpt_tubes(AssetGeometry&, const TubeStroke&, Seed seed = {}, const TubeMeshOptions& = {});
// Recover edits even after Blender has retessellated a terrain-only crop.
// The returned north-up mask contains only changed DEM samples.
std::optional<HeightPatch> capture_terrain_patch(const CompiledTile&, const AssetGeometry& edited,
                                                 float tolerance_m = .0005f);
void sculpt_terrain(Mesh& dem, int rows, int cols, const SculptLayer&);
void apply_sculpt_layer(AssetGeometry&, const SculptLayer&, const AttrBakeOptions& = {});
// The owner stores added prototypes at stable addresses for RenderScene.
// Replay into a fresh compile, or use sculpted_tile for an independent copy.
void apply_sculpt_layer(RenderScene&, std::vector<std::unique_ptr<AssetGeometry>>& owner, const SculptLayer&,
                        int rows = 0, int cols = 0);
void apply_sculpt_layer(CompiledTile&, const SculptLayer&);
CompiledTile sculpted_tile(const CompiledTile&, const SculptLayer&);

} // namespace sierra
