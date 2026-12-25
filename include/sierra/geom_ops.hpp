#pragma once

#include "sierra/geometry.hpp"
#include "sierra/rng.hpp"

#include <functional>
#include <span>

namespace sierra {

struct TubeMeshOptions {
    int radial_segments_base = 16;
    int radial_segments_min = 5;
    int subdivisions_per_segment = 2;
    float bark_ridge_depth = 0.0f;     // Radial fissure displacement (fraction of radius)
    float bark_ridge_freq = 12.0f;     // Circumferential ridge frequency
    float bark_vertical_scale = 2.5f;  // Vertical stretch of fissures
    float root_flare_height = 1.6f;    // Height over which base root buttressing fades
    float root_flare_lobes = 5.0f;
    bool cap_tips = true;
    float branch_collar = 0; // Extra radial growth at lateral junctions
};

struct SweepKnot {
    Vec3 position;
    Vec2 scale{1};
};

struct SweepOptions {
    Vec3 up{0, 0, 1}; // Initial profile +Y, projected perpendicular to the path
    int steps_per_span = 4;
    bool closed_profile = true;
    bool cap_ends = false; // For convex closed profiles
    MaterialId material = 0;
    PartId part = 0;
};

struct RockOptions {
    int subdivisions = 3;              // Icosphere subdivision depth (3 => 1280 tris, 4 => 5120 tris)
    int fracture_planes = 10;          // Flat angular cleavage planes for realistic granite
    float fracture_strength = 0.28f;
    float ridge_strength = 0.14f;
    float micro_roughness = 0.04f;
    float flatten_bottom = 0.25f;
    MaterialId material = mat_id(BuiltinMaterial::SierraGranite);
    PartId part = 0;
};

struct BrickWallOptions {
    float length = 4.0f;
    float height = 2.6f;
    float thickness = 0.22f;
    float brick_length = 0.215f;
    float brick_height = 0.065f;
    float mortar_joint = 0.010f;
    float mortar_recess = 0.005f;
    float brick_bevel = 0.004f;
    float position_jitter = 0.0025f;
    float tilt_jitter_rad = 0.012f;
    MaterialId brick_material = mat_id(BuiltinMaterial::WeatheredRedBrick);
    MaterialId mortar_material = mat_id(BuiltinMaterial::LimeMortar);
    PartId brick_part = 0;
    PartId mortar_part = 0;

    struct Opening {
        float x_min = 0.0f, x_max = 0.0f;
        float z_min = 0.0f, z_max = 0.0f;
        bool soldier_lintel = true;
    };
    std::vector<Opening> openings;
};

struct AttrBakeOptions {
    bool compute_curvature = true;
    bool compute_ao = true;
    bool compute_height = true;
    bool compute_sky_exposure = true;
    float ground_z = 0.0f;
    int ao_samples = 12;
    float ao_radius = 1.5f;
};

struct TerrainBuildResult {
    Mesh terrain_mesh;
    std::vector<CurveSet> ground_curves;
    std::vector<Prototype> scatter_prototypes;
    std::vector<InstanceGroup> scatter_instances;
};

// An asset standing on a terrain patch, in the patch's frame.
struct GroundObstacle {
    const AssetGeometry* asset = nullptr;
    Mat4 transform;
};

namespace geom_ops {

void compute_normals(Mesh& mesh);
void compute_tangents(Mesh& mesh);
void ensure_attrs(Mesh& mesh);
void append_mesh(Mesh& dst, const Mesh& src, const Mat4& xform = Mat4::identity(),
                 float color_jitter_offset = 0.0f);

Mesh make_box(const Vec3& half_extents, MaterialId mat, PartId part = 0, int subdiv = 1);
Mesh make_beveled_box(const Vec3& half_extents, float bevel, MaterialId mat, PartId part = 0);
Mesh make_cylinder(float radius_bottom, float radius_top, float height, int radial_segs,
                   int height_segs, MaterialId mat, PartId part = 0, bool capped = true);
Mesh make_hollow_cylinder(float inner_radius, float outer_radius, float length, int radial_segs,
                          int length_segs, MaterialId mat, PartId part = 0);
Mesh make_corrugated_sheet(float width, float length, float amplitude, float wavelength,
                           float thickness, int samples_x, int samples_y, MaterialId mat, PartId part = 0);
Mesh make_displaced_rock(Seed seed, const Vec3& radii, const RockOptions& opts);
Mesh make_brick_wall(Seed seed, const BrickWallOptions& opts);

// Keep quads and shared vertices until the final triangulation. Boundary edges
// follow the cubic B-spline rule. Faces must have consistent winding.
using Quad = std::array<uint32_t, 4>;
Mesh catmull_clark(std::span<const Vec3> vertices, std::span<const Quad> faces,
                   int levels, MaterialId mat, PartId part = 0);

// Counterclockwise XY section on an interpolating 3D spline. Parallel transport
// avoids frame flips on vertical runs. UVs measure distance around and along it.
Mesh sweep_profile(std::span<const Vec2> profile, std::span<const SweepKnot> path,
                   const SweepOptions& options = {});

// Bridson sampling in the half-open rectangle [lo, hi), in metres.
std::vector<Vec2> poisson_disk(Seed seed, Vec2 lo, Vec2 hi, float separation);

// Convert a hierarchical TubeGraph into a continuous displaced mesh (bark, wood, pipes).
Mesh mesh_tube_graph(const TubeGraph& graph, const TubeMeshOptions& opts, Seed seed);

// Populate geometric weathering attributes (curvature, AO, height_above_ground, sky_exposure, drip_factor) for shading.
// An asset generator calls this when its meshes, curves and instances are final, vertex colours included. Nothing but
// attributes may follow from the result, because a GeometryOnlyScope leaves it out: LoadedAssetPlugin::generate throws
// if the geometry changes afterwards.
void populate_surface_attrs(AssetGeometry& asset, const AttrBakeOptions& opts = {});

// The same under any scope, for generators that have geometry or vertex colours to add or change after the bake.
void bake_surface_attrs(AssetGeometry& asset, const AttrBakeOptions& opts = {});

// While one is active, this thread wants assets for their geometry alone, as for an export. The bake is most of the
// work of generating an asset, so populate_surface_attrs leaves it out and the attributes have no meaning.
class GeometryOnlyScope {
    bool outer_;

public:
    explicit GeometryOnlyScope(bool active = true);
    ~GeometryOnlyScope();
    static bool active();
    GeometryOnlyScope(const GeometryOnlyScope&) = delete;
    GeometryOnlyScope& operator=(const GeometryOnlyScope&) = delete;
};

// Compute bounding box & memory/primitive statistics (including two-level instanced counts).
AABB compute_mesh_bounds(const Mesh& m);
AABB compute_asset_bounds(const AssetGeometry& asset);
AssetStats compute_asset_stats(const AssetGeometry& asset);

// Build a natural Sierra terrain patch around an asset, applying cutouts/berms/pads and
// scattering local grass/litter/pebbles so contact seams look photographic.
//
// With a material library, the scatter comes from sierra::ground and registers its materials there.
// The scatter must then be rendered with that library, or a copy made after this call. It keeps clear
// of whatever the obstacles rest on the ground. Without obstacles it keeps clear of asset_bounds,
// except under a tree (pine duff accent).
TerrainBuildResult build_terrain_patch(const TerrainHint& hint,
                                       const std::vector<CutoutVolume>& cutouts,
                                       const AABB& asset_bounds,
                                       Seed seed,
                                       MaterialLibrary* materials = nullptr,
                                       std::span<const GroundObstacle> obstacles = {});

// Query ground height at (x, y) under the same TerrainHint + CutoutVolume fields.
float sample_terrain_height(float x, float y, const TerrainHint& hint,
                            const std::vector<CutoutVolume>& cutouts, Seed seed);

} // namespace geom_ops
} // namespace sierra
