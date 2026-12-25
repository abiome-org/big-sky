#pragma once

#include "sierra/geom_ops.hpp"

#include <optional>

namespace sierra::geom_ops {

// Notes the state of the geometry when a generator on this thread first calls populate_surface_attrs.
struct BakeWatch {
    std::optional<uint64_t> geometry; // geometry_hash at that point
    BakeWatch* outer;

    BakeWatch();
    ~BakeWatch();
    BakeWatch(const BakeWatch&) = delete;
    BakeWatch& operator=(const BakeWatch&) = delete;
};

// Covers the meshes, curves and instances that hold anything, but not the surface attributes.
uint64_t geometry_hash(const AssetGeometry& asset);

} // namespace sierra::geom_ops
