#include "sierra/dataset.hpp"
#include "../core/json.hpp"

#include <fstream>
#include <iomanip>

namespace sierra {
namespace fs = std::filesystem;
namespace {
using json::quote;
using Counts = std::vector<uint32_t>;

std::ofstream output(const fs::path& name) {
    std::ofstream file(name);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << std::setprecision(16) << std::boolalpha;
    return file;
}

void categories(std::ostream& out) {
    out << "[";
    for (size_t id = 0; id < semantic_classes.size(); ++id) {
        if (id) out << ',';
        out << R"({"id":)" << id << R"(,"name":)" << quote(semantic_classes[id]) << '}';
    }
    out << ']';
}

void fields(std::ostream& out, const DatasetAnnotation& a, uint32_t mask_id) {
    auto& m = a.meta;
    auto [x, y, w, h] = a.bbox;
    out << R"("instance_id":)" << m.instance_id << R"(,"mask_id":)" << mask_id << R"(,"category_id":)"
        << a.category_id << R"(,"semantic_class":)" << quote(semantic_classes[a.category_id]) << R"(,"bbox":[)" << x
        << ',' << y << ',' << w << ',' << h << ']' << R"(,"visible_pixels":)" << a.visible_pixels
        << R"(,"projected_pixels":)" << a.projected_pixels << R"(,"visibility":)";
    if (a.visibility)
        out << *a.visibility;
    else
        out << "null";
    out << R"(,"occlusion":)";
    if (a.occlusion)
        out << *a.occlusion;
    else
        out << "null";
    if (a.smoke_optical_depth) out << R"(,"smoke_optical_depth":)" << *a.smoke_optical_depth;
    out << R"(,"kind":)" << quote(m.kind) << R"(,"height_m":)" << m.height_m << R"(,"area_m2":)" << m.area_m2
        << R"(,"group_id":)" << m.group_id;
    if (!m.species_id.empty())
        out << R"(,"species_id":)" << quote(m.species_id) << R"(,"crown_radius_m":)" << m.crown_radius_m
            << R"(,"health":)" << m.health;
    if (!m.roof_type.empty())
        out << R"(,"roof_type":)" << quote(m.roof_type) << R"(,"roof_material":)" << quote(m.roof_material)
            << R"(,"wall_material":)" << quote(m.wall_material) << R"(,"trim_material":)" << quote(m.trim_material);
    if (m.burn_severity > 0 || m.flood_depth_m > 0 || m.wind_damage > 0)
        out << R"(,"burn_severity":)" << m.burn_severity << R"(,"flood_depth_m":)" << m.flood_depth_m
            << R"(,"wind_damage":)" << m.wind_damage;
    out << R"(,"part_pixels":{)";
    bool first = true;
    for (size_t i = 0; i < a.part_pixels.size(); ++i)
        if (a.part_pixels[i]) {
            if (!first) out << ',';
            first = false;
            out << '"' << i << "\":" << a.part_pixels[i];
        }
    out << '}';
}

// Encode all object masks in a single column-major scan. COCO counts
// alternate background and foreground lengths, starting with background.
std::unordered_map<uint32_t, Counts> segmentation(const RenderResult& image) {
    std::unordered_map<uint32_t, Counts> runs;
    std::unordered_map<uint32_t, uint32_t> end;
    uint32_t i = 0;
    for (int x = 0; x < image.width; ++x)
        for (int y = 0; y < image.height; ++y, ++i) {
            auto id = image.instance_id[size_t(y) * image.width + x];
            if (!id) continue;
            auto& a = runs[id];
            auto& prev = end[id];
            if (a.empty() || prev < i)
                a.insert(a.end(), {i - prev, 1});
            else
                ++a.back();
            prev = i + 1;
        }
    for (auto& [id, a] : runs)
        if (end[id] < i) a.push_back(i - end[id]);
    return runs;
}

uint64_t fingerprint(const fs::path& input) {
    std::ifstream file(input, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read input " + input.string());
    uint64_t hash = 14695981039346656037ull;
    char block[65536];
    while (file) {
        file.read(block, sizeof block);
        for (int i = 0; i < file.gcount(); ++i) hash = (hash ^ uint8_t(block[i])) * 1099511628211ull;
    }
    if (!file.eof()) throw std::runtime_error("Read failure on " + input.string());
    return hash;
}

void provenance(std::ostream& out, const std::string& image, const CompiledTile& t, const CameraSpec& camera,
                const RenderOptions& opts, const SatelliteSensorSpec* sensor, float far, double depth_offset) {
    auto& g = t.georef;
    auto& sky = t.scene.sky;
    auto vec = [&](auto v) { out << '[' << v.x << ',' << v.y << ',' << v.z << ']'; };
    out << R"({"schema_version":1,"tile_id":)" << quote(t.tile_id) << R"(,"image":)" << quote(image)
        << R"(,"seed":)" << t.seed << R"(,"width":)" << camera.width << R"(,"height":)" << camera.height
        << R"(,"georef":{"origin_lat":)" << g.origin_lat << R"(,"origin_lon":)" << g.origin_lon
        << R"(,"datum_elevation_m":)" << g.datum_elevation_m << R"(,"crs":)" << quote(g.crs)
        << R"(},"bounds_xy":{"x_min":)" << t.min_xy.x << R"(,"y_min":)" << t.min_xy.y << R"(,"x_max":)"
        << t.max_xy.x << R"(,"y_max":)" << t.max_xy.y << R"(},"detail_passes":{"massing":)" << t.passes.massing
        << R"(,"materials":)" << t.passes.materials << R"(,"architectural_detail":)"
        << t.passes.architectural_detail << R"(,"micro_detail":)" << t.passes.micro_detail
        << R"(},"camera":{"position":)";
    vec(camera.position);
    out << R"(,"look_at":)";
    vec(camera.look_at);
    out << R"(,"up":)";
    vec(camera.up);
    out << R"(,"orthographic":)" << camera.orthographic << R"(,"gsd_meters":)" << camera.gsd_meters
        << R"(,"sensor_altitude_m":)" << camera.sensor_altitude_m << R"(,"vfov_deg":)" << camera.vfov_deg
        << R"(,"aperture_radius":)" << camera.aperture_radius << R"(,"focus_dist":)" << camera.focus_dist
        << R"(,"principal_point":[)" << camera.principal_point.x << ',' << camera.principal_point.y
        << R"(],"distortion":[)" << camera.distortion[0] << ',' << camera.distortion[1] << ','
        << camera.distortion[2] << ',' << camera.distortion[3] << ',' << camera.distortion[4]
        << R"(],"vignette":)" << camera.vignette;
    if (!camera.orthographic) {
        auto focal = camera.focal_length_px();
        out << R"(,"focal_length_px":[)" << focal.x << ',' << focal.y << ']';
    }
    if (camera.exposure_ev) out << R"(,"exposure_ev":)" << *camera.exposure_ev;
    out << R"(},"atmosphere":{"preset":)" << quote(t.atmosphere_preset) << R"(,"sun_elevation_deg":)"
        << sky.sun_elevation_deg << R"(,"sun_azimuth_deg":)" << sky.sun_azimuth_deg << R"(},"render":{"spp":)"
        << opts.spp << R"(,"max_bounces":)" << opts.max_bounces << R"(,"denoise":)" << opts.denoise << R"(,"seed":)"
        << opts.seed << (opts.gpu_denoise ? R"(,"gpu_denoise":true})" : "}");
    if (sensor) {
        out << R"(,"sensor":{"profile":)" << quote(sensor_profile_name(sensor->profile))
            << R"(,"sharpen_strength":)" << sensor->sharpen_strength
            << R"(,"mtf_nyquist":)" << sensor->mtf_nyquist << R"(,"pansharpen_ratio":)"
            << sensor->pansharpen_ratio << R"(,"snr_ref":)" << sensor->snr_ref << R"(,"read_noise_electrons":)"
            << sensor->read_noise_electrons << R"(,"bit_depth":)" << sensor->bit_depth << R"(,"seed":)"
            << sensor->seed << R"(,"dra":)" << sensor->dra << R"(,"color_profile":)" << quote(color_profile_name(sensor->color_profile)) << R"(,"atcor_strength":)" << sensor->atcor_strength
            << R"(,"black_percentile":)" << sensor->black_percentile << R"(,"white_percentile":)"
            << sensor->white_percentile;
        if (sensor->profile == SensorProfile::Naip) {
            if (sensor->line_spread) {
                auto& kernel = *sensor->line_spread;
                out << R"(,"line_spread":[)" << kernel[0];
                for (size_t i = 1; i < kernel.size(); ++i) out << ',' << kernel[i];
                out << ']';
            }
            auto b = sensor->display_black_dn;
            out << R"(,"display_black_dn":[)" << b.x << ',' << b.y << ',' << b.z << ',' << b.w << ']';
            auto g = sensor->display_gamma;
            out << R"(,"display_gamma":[)" << g.x << ',' << g.y << ',' << g.z << ',' << g.w << ']';
        }
        out << '}';
    }
    out << R"(,"depth_max_m":)" << far << R"(,"depth_offset_m":)" << depth_offset
        << R"(,"depth_bits":16,"depth_encoding":"distance_m = depth_offset_m + (65535 - DN) / 65534 * depth_max_m, 0 on miss")"
        << R"(,"semantic_mask":"semantic_mask.png","instance_mask":"instance_mask.png","mask_bits":16)"
        << R"(,"annotations_coco":"annotations_coco.json","annotations_yolo":"annotations_yolo.txt")"
        << R"(,"label_policy":"dominant visible PartId, YOLO uses same zero-based IDs including background")"
        << R"(,"visibility_policy":"visible / projected in-frame pixels, nearest-to-center sample")"
        << R"(,"inputs":[)";
    for (size_t i = 0; i < t.inputs.size(); ++i) {
        if (i) out << ',';
        out << R"({"path":)" << quote(t.inputs[i].string()) << R"(,"fnv1a64":")" << std::hex
            << fingerprint(t.inputs[i]) << std::dec << "\"}";
    }
    out << R"(],"categories":)";
    categories(out);
}
} // namespace

std::vector<DatasetAnnotation> extract_dataset_annotations(const RenderResult& image,
                                                           const std::vector<InstanceMeta>& instances) {
    int w = image.width, h = image.height;
    if (w <= 0 || h <= 0 || image.instance_id.size() != size_t(w) * h ||
        image.part_id.size() != image.instance_id.size())
        throw std::invalid_argument("Mismatched dataset ID buffers");
    const auto& smoke = image.smoke_optical_depth;
    if (!smoke.empty() && smoke.size() != image.part_id.size())
        throw std::invalid_argument("Mismatched dataset smoke buffer");
    std::map<uint32_t, DatasetAnnotation> records;
    for (auto& m : instances) {
        if (!m.instance_id || !records.emplace(m.instance_id, DatasetAnnotation{m}).second)
            throw std::invalid_argument("Invalid instance metadata ID");
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            uint32_t id = image.instance_id[i], part = image.part_id[i];
            if (part >= semantic_classes.size()) throw std::invalid_argument("Unknown dataset part ID");
            if (!id) continue;
            auto& a = records[id];
            a.meta.instance_id = id;
            ++a.part_pixels[part];
            if (!smoke.empty()) a.smoke_optical_depth = a.smoke_optical_depth.value_or(0) + smoke[i];
            auto& [x0, y0, x1, y1] = a.bbox;
            if (!a.visible_pixels++) {
                x0 = x;
                y0 = y;
            }
            x0 = std::min(x0, x);
            x1 = std::max(x1, x + 1);
            y0 = std::min(y0, y);
            y1 = y + 1;
        }
    std::vector<DatasetAnnotation> result;
    for (auto& [id, a] : records) {
        a.bbox[2] -= a.bbox[0];
        a.bbox[3] -= a.bbox[1];
        a.category_id = std::max_element(a.part_pixels.begin(), a.part_pixels.end()) - a.part_pixels.begin();
        if (a.smoke_optical_depth) *a.smoke_optical_depth /= a.visible_pixels;
        auto it = image.projected_pixels.find(id);
        if (it != image.projected_pixels.end() && it->second) {
            if (it->second < a.visible_pixels) throw std::runtime_error("Inconsistent silhouette counts");
            a.projected_pixels = it->second;
            a.visibility = double(a.visible_pixels) / it->second;
            a.occlusion = 1 - *a.visibility;
        }
        result.push_back(std::move(a));
    }
    return result;
}

void export_dataset(const fs::path& dir, const std::string& image_name, const CompiledTile& t,
                    const RenderResult& image, const CameraSpec& camera, const RenderOptions& opts,
                    const SatelliteSensorSpec* sensor) {
    const int w = image.width, h = image.height;
    auto records = extract_dataset_annotations(image, t.instances);
    if (w != camera.width || h != camera.height || image.depth.size() != size_t(w) * h ||
        image.normal.size() != size_t(w) * h ||
        (!image.thermal_k.empty() && image.thermal_k.size() != image.depth.size()))
        throw std::invalid_argument("Dataset camera and AOV dimensions must match");
    std::unordered_map<uint32_t, uint32_t> codes{{0, 0}};
    for (auto& a : records)
        if (a.visible_pixels && a.meta.instance_id <= UINT16_MAX) codes[a.meta.instance_id] = a.meta.instance_id;
    uint32_t next = 1;
    for (auto& a : records)
        if (a.visible_pixels && a.meta.instance_id > UINT16_MAX) {
            while (codes.contains(next)) ++next;
            if (next > UINT16_MAX) throw std::runtime_error("More than 65535 visible instances in one mask");
            codes[a.meta.instance_id] = next++;
        }
    auto mask = image.instance_id;
    for (auto& id : mask) id = codes.at(id);
    std::vector<uint32_t> smoke;
    for (float depth : image.smoke_optical_depth) smoke.push_back(uint32_t(std::lround(std::min(depth * 1000, 65535.f))));
    fs::create_directories(dir);
    float far = std::max(1.f, *std::max_element(image.depth.begin(), image.depth.end()) * 1.02f);
    if (!save_mask_u16_png(dir / "semantic_mask.png", image.part_id, w, h) ||
        !save_mask_u16_png(dir / "instance_mask.png", mask, w, h) ||
        !save_part_id_png(dir / "semantic_vis.png", image.part_id, w, h) ||
        !save_instance_id_png(dir / "instance_vis.png", image.instance_id, w, h) ||
        !save_depth_png(dir / "depth.png", image.depth, w, h, far) ||
        (!image.thermal_k.empty() && !save_thermal_png(dir / "thermal.png", image.thermal_k, w, h)) ||
        (!smoke.empty() && !save_mask_u16_png(dir / "smoke_optical_depth.png", smoke, w, h)) ||
        !save_normal_png(dir / "normal.png", image.normal, w, h))
        throw std::runtime_error("Cannot write dataset AOVs to " + dir.string());
    auto runs = segmentation(image);
    auto coco = output(dir / "annotations_coco.json"), yolo = output(dir / "annotations_yolo.txt");
    auto manifest = output(dir / "manifest.json");
    provenance(manifest, image_name, t, camera, opts, sensor, far, image.depth_offset_m);
    if (!image.thermal_k.empty()) manifest << R"(,"thermal_map":"thermal.png")";
    if (!smoke.empty())
        manifest << R"(,"smoke_map":"smoke_optical_depth.png","smoke_encoding":"optical_depth_550nm = DN / 1000, smoke in front of the surface")";
    if (t.event_field && !t.event_field->empty()) {
        const auto& field = *t.event_field;
        auto peak = [](const std::vector<float>& values) {
            return values.empty() ? 0.f : *std::max_element(values.begin(), values.end());
        };
        manifest << R"(,"event_fields":{"max_burn_severity":)" << peak(field.burn_severity)
                 << R"(,"max_water_depth_m":)" << peak(field.water_depth_m)
                 << R"(,"max_wetness":)" << peak(field.wetness) << '}';
    }
    manifest << R"(,"instances":[)";
    coco << R"({"images":[{"id":1,"file_name":)" << quote(image_name) << R"(,"width":)" << w << R"(,"height":)" << h
         << R"(}],"categories":)";
    categories(coco);
    coco << R"(,"annotations":[)";
    size_t visible = 0;
    for (auto& a : records) {
        auto id = a.meta.instance_id;
        if (&a != records.data()) manifest << ',';
        manifest << '{';
        fields(manifest, a, a.visible_pixels ? codes.at(id) : 0);
        manifest << '}';
        if (!a.visible_pixels) continue;
        if (visible++) coco << ',';
        coco << R"({"id":)" << id << R"(,"image_id":1,"iscrowd":0,"area":)" << a.visible_pixels << ',';
        fields(coco, a, codes.at(id));
        coco << R"(,"segmentation":{"size":[)" << h << ',' << w << R"(],"counts":[)";
        const auto& counts = runs.at(id);
        for (size_t j = 0; j < counts.size(); ++j) {
            if (j) coco << ',';
            coco << counts[j];
        }
        coco << "]}}";
        auto [x, y, bw, bh] = a.bbox;
        yolo << a.category_id << ' ' << (x + .5 * bw) / w << ' ' << (y + .5 * bh) / h << ' ' << double(bw) / w
             << ' ' << double(bh) / h << '\n';
    }
    coco << "]}\n";
    manifest << "]}\n";
    coco.close();
    yolo.close();
    manifest.close();
}
} // namespace sierra
