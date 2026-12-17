#pragma once

#include "sierra/world.hpp"

namespace sierra {

struct DatasetAnnotation {
    InstanceMeta meta;
    PartId category_id = 0; // Most visible part of this instance
    std::array<uint32_t, semantic_classes.size()> part_pixels{};
    std::array<int, 4> bbox{}; // x, y, width, height in top-left pixel coordinates
    uint32_t visible_pixels = 0;
    uint32_t projected_pixels = 0;
    std::optional<double> visibility; // Requires RenderOptions::measure_visibility
    std::optional<double> occlusion;
    std::optional<double> smoke_optical_depth; // Mean at 550 nm over its visible pixels, when a plume is drawn
};

// Exact grayscale IDs. Returns false on dimension mismatch or values above 65535.
bool save_mask_u16_png(const std::string& path, const std::vector<uint32_t>& ids, int width, int height);
bool save_instance_id_png(const std::string& path, const std::vector<uint32_t>& ids, int width, int height);

std::vector<DatasetAnnotation> extract_dataset_annotations(const RenderResult& image,
                                                           const std::vector<InstanceMeta>& instances);

// Writes the masks, diagnostics, COCO, YOLO and acquisition manifest for a single view.
// The manifest maps 16-bit mask values back to original 32-bit instance IDs.
void export_dataset(const std::filesystem::path& directory, const std::string& image_name, const CompiledTile& tile,
                    const RenderResult& image, const CameraSpec& camera, const RenderOptions& options,
                    const SatelliteSensorSpec* sensor = nullptr);

} // namespace sierra
