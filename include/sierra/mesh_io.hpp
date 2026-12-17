#pragma once

#include "sierra/geom_ops.hpp"
#include "sierra/world.hpp"

namespace sierra {

struct MeshImportOptions {
    Mat4 transform{}; // Applied in Z-up metres after glTF's Y-up conversion.
    AttrBakeOptions bake{};
    MaterialId default_material = mat_id(BuiltinMaterial::DefaultNeutral);
};

struct MeshCrop {
    Vec2 min_xy, max_xy; // Tile-local metres, absolute DEM elevations retained.
};

struct MeshExportOptions {
    bool binary_ply = true;
    bool include_curves = true;
    bool include_terrain = true;
    bool include_assets = true;
    std::optional<MeshCrop> crop{};
};

// OBJ and PLY use Big Sky's Z-up metres. UV row zero is the top of an
// image internally, so OBJ's V coordinate is flipped on both boundaries.
AssetGeometry import_mesh(const std::filesystem::path&, const MeshImportOptions& = {});
void export_mesh(const std::filesystem::path&, const AssetGeometry&, const MeshExportOptions& = {});
void export_mesh(const std::filesystem::path&, const CompiledTile&, const MeshExportOptions& = {});

} // namespace sierra
