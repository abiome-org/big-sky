#pragma once

#include "sierra/material.hpp"
#include "sierra/math.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sierra {

struct TerrainEventField;

using PartId = uint16_t;

struct PartInfo {
    std::string name;
    std::string semantic_class; // e.g. "tree.trunk", "tree.foliage", "building.wall", "culvert.concrete"
};

// Per-vertex physical/environmental weathering attributes.
struct SurfaceAttrs {
    float curvature = 0.0f;           // + convex edge/ridge, - concave crevice
    float ao = 1.0f;                  // 0 occluded crevice .. 1 open
    float height_above_ground = 1.0f; // meters above local ground (z = 0)
    float sky_exposure = 1.0f;        // 0 sheltered .. 1 open sky
    float drip_factor = 0.0f;         // 0 .. 1 water runoff / streak intensity
    float moisture = 0.0f;            // 0 dry .. 1 saturated/wet
    float color_jitter = 0.0f;        // -1 .. +1 per-element tint variation
    float wear = 0.0f;                // 0 fresh .. 1 aged/chipped/soot/rust
};

// Compact per-instance physical/visual state (keeps instancing intact under state changes).
struct InstanceState {
    uint32_t instance_id = 0;
    PartId part_override = 0;         // 0 => keep prototype part
    MaterialId material_override = 0; // 0 => keep prototype material
    Vec3 tint_scale{1.0f, 1.0f, 1.0f};
    float nir_scale = 1.0f;
    float weathering = 0.0f;
    float moisture = 0.0f;
    float scorch = 0.0f;
    float snow = 0.0f;
    float char_temp_k = 0.0f;         // Glowing ember / active burn temperature (K); 0 = ambient
};

// North-up, edge-inclusive grids sharing a world-space footprint. Landcover
// codes are semantic part IDs. Zero leaves classification to the terrain.
struct TerrainRaster {
    Vec2 min_xy, max_xy;
    int albedo_rows = 0, albedo_cols = 0;
    int landcover_rows = 0, landcover_cols = 0;
    std::vector<Vec4> albedo_rgbnir;
    std::vector<uint8_t> landcover;
    std::array<MaterialId, 15> materials{};
    std::vector<float> moisture; // 0 dry .. 1 saturated, empty where unmapped
    int moisture_rows = 0, moisture_cols = 0;
};

struct Mesh {
    std::string name;
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec3> tangents;
    std::vector<Vec2> uvs;
    std::vector<SurfaceAttrs> attrs;
    std::vector<uint32_t> indices; // 3 uint32_t per triangle

    // Optional per-face overrides; if empty, default_material / default_part apply.
    std::vector<MaterialId> face_materials;
    std::vector<PartId> face_parts;

    MaterialId default_material = 0;
    PartId default_part = 0;
    bool double_sided = false;

    // Optional measured linear RGB and 850 nm reflectance, sampled at the mesh vertices.
    std::vector<Vec4> vertex_albedo;
    float albedo_blend = 1.0f;
    std::shared_ptr<const TerrainRaster> terrain_raster;
    std::shared_ptr<const TerrainEventField> event_field;

    size_t triangle_count() const { return indices.size() / 3; }
    bool empty() const { return positions.empty() || indices.empty(); }
};

// Native Embree curve collection (pine needles, grass blades, twigs, wires).
// Vertex layout is Vec4(x, y, z, radius), directly compatible with Embree curve buffers.
struct CurveSet {
    enum class CurveType : uint8_t {
        FlatLinear = 0,  // Ribbon facing ray: ideal for pine needles & grass blades
        RoundBSpline     // Cylindrical B-spline: ideal for fine twigs, stems, wires
    };

    std::string name;
    CurveType type = CurveType::FlatLinear;
    std::vector<Vec4> vertices;       // xyz position + w radius
    std::vector<uint32_t> indices;    // start vertex index of each curve segment
    std::vector<float> vertex_tints;  // per-vertex color jitter (-1..1)
    std::vector<float> vertex_v;      // 0 at base .. 1 at tip along curve
    MaterialId material = 0;
    PartId part = 0;

    // Append a polyline of N >= 2 points (FlatLinear) or N >= 4 points (RoundBSpline).
    void add_strand(const std::vector<Vec3>& pts, const std::vector<float>& radii, float tint = 0.0f) {
        if (type == CurveType::FlatLinear) {
            if (pts.size() < 2 || pts.size() != radii.size()) return;
            uint32_t base = static_cast<uint32_t>(vertices.size());
            float inv_n = 1.0f / static_cast<float>(pts.size() - 1);
            for (size_t i = 0; i < pts.size(); ++i) {
                vertices.push_back({pts[i].x, pts[i].y, pts[i].z, radii[i]});
                vertex_tints.push_back(tint);
                vertex_v.push_back(static_cast<float>(i) * inv_n);
            }
            for (size_t i = 0; i + 1 < pts.size(); ++i) {
                indices.push_back(base + static_cast<uint32_t>(i));
            }
        } else {
            // RoundBSpline requires at least 4 control points; duplicate endpoints if 2-3 given.
            if (pts.size() < 2 || pts.size() != radii.size()) return;
            uint32_t base = static_cast<uint32_t>(vertices.size());
            std::vector<Vec3> cp;
            std::vector<float> cr;
            cp.reserve(pts.size() + 2);
            cr.reserve(radii.size() + 2);
            cp.push_back(pts.front());
            cr.push_back(radii.front());
            for (size_t i = 0; i < pts.size(); ++i) {
                cp.push_back(pts[i]);
                cr.push_back(radii[i]);
            }
            cp.push_back(pts.back());
            cr.push_back(radii.back());
            float inv_n = 1.0f / static_cast<float>(cp.size() - 1);
            for (size_t i = 0; i < cp.size(); ++i) {
                vertices.push_back({cp[i].x, cp[i].y, cp[i].z, cr[i]});
                vertex_tints.push_back(tint);
                vertex_v.push_back(static_cast<float>(i) * inv_n);
            }
            for (size_t i = 0; i + 3 < cp.size(); ++i) {
                indices.push_back(base + static_cast<uint32_t>(i));
            }
        }
    }

    size_t segment_count() const { return indices.size(); }
    bool empty() const { return indices.empty(); }
};

// Hierarchical connected skeleton (trunks, branches, roots, structural beams, pipes).
struct TubeGraph {
    struct Node {
        Vec3 pos{};
        float radius = 0.1f;
        int32_t parent = -1; // -1 for root node
        MaterialId material = 0;
        PartId part = 0;
        uint8_t order = 0;   // 0 = trunk, 1 = primary branch, 2 = secondary, 3 = twig
        float age = 1.0f;
        float flare = 0.0f;  // Root-flare lobe amplitude near base
    };

    std::string name;
    std::vector<Node> nodes;

    int32_t add_node(const Node& n) {
        int32_t id = static_cast<int32_t>(nodes.size());
        nodes.push_back(n);
        return id;
    }
};

// Terrain modification / excavation volume carried by an asset.
struct CutoutVolume {
    enum class Kind : uint8_t {
        FlattenPad = 0,     // Grade terrain smoothly to pad_z (e.g. house foundation)
        ChannelTrough,      // Carve an open channel / ditch down to floor_z (e.g. culvert approaches)
        TunnelHole,         // Remove terrain triangles inside a cylindrical/box tunnel barrel
        EmbankmentBerm      // Raise a road embankment / berm across the asset (e.g. road over culvert)
    };

    Kind kind = Kind::FlattenPad;
    Vec3 center{0, 0, 0};
    Vec3 axis_x{1, 0, 0};   // Local X axis in asset space
    Vec3 axis_y{0, 1, 0};   // Local Y axis in asset space
    Vec3 half_extents{2, 2, 2};
    float radius = 0.6f;    // Used by TunnelHole
    float target_z = 0.0f;  // Target elevation for pad/channel/berm crest
    float blend_width = 1.5f;
    MaterialId surface_material = 0; // Optional terrain material override (e.g. gravel roadbed)
};

struct InstanceGroup {
    uint32_t prototype_index = 0;
    std::vector<Mat4> transforms;
    std::vector<InstanceState> states;

    void add(const Mat4& xf, const InstanceState& st = {}) {
        transforms.push_back(xf);
        states.push_back(st);
    }
    size_t count() const { return transforms.size(); }
};

// Reusable prototype supporting two-level instancing (meshes + curves + nested sub-instances).
struct Prototype {
    std::string name;
    std::vector<Mesh> meshes;
    std::vector<CurveSet> curves;
    std::vector<InstanceGroup> sub_instances;
};

// Default environment hint when rendering a single asset for inspection.
struct TerrainHint {
    bool enabled = true;
    float patch_radius = 28.0f;
    float slope_deg = 3.0f;
    float relief_amplitude = 0.45f;
    MaterialId ground_material = mat_id(BuiltinMaterial::SierraSoil);
    MaterialId accent_material = mat_id(BuiltinMaterial::PineDuffLitter);
    float accent_radius = 4.0f;
    bool scatter_grass = true;
    float grass_density = 1.0f;
    float preferred_camera_dist = 14.0f;
    float preferred_target_z = 2.0f;
};

struct AssetStats {
    size_t unique_vertices = 0;
    size_t unique_triangles = 0;
    size_t unique_curve_segments = 0;
    size_t virtual_triangles = 0;
    size_t virtual_curve_segments = 0;
    size_t total_instances = 0;
    size_t skeleton_nodes = 0;
    size_t memory_bytes = 0;
};

struct AssetGeometry {
    std::string asset_name;
    std::string category;
    std::vector<PartInfo> parts;
    std::vector<Prototype> prototypes;
    std::vector<Mesh> meshes;
    std::vector<CurveSet> curves;
    std::vector<TubeGraph> skeletons;
    std::vector<InstanceGroup> instances;
    std::vector<CutoutVolume> cutouts;
    MaterialLibrary custom_materials;
    TerrainHint terrain_hint;
    AABB bounds;
    double estimated_mass_kg = 0.0;

    PartId register_part(std::string name, std::string semantic_class) {
        if (parts.empty()) parts.push_back({"default", "unknown"});
        PartId id = static_cast<PartId>(parts.size());
        parts.push_back({std::move(name), std::move(semantic_class)});
        return id;
    }

    uint32_t add_prototype(Prototype proto) {
        uint32_t idx = static_cast<uint32_t>(prototypes.size());
        prototypes.push_back(std::move(proto));
        return idx;
    }
};

} // namespace sierra
