#pragma once

#include "sierra/renderer.hpp"
#include "../core/json.hpp"

namespace sierra {

inline Vec3d parse_position(std::string_view xyz) {
    std::array<double, 3> p;
    for (size_t i = 0; i < p.size(); ++i) {
        auto end = xyz.find(',');
        auto token = xyz.substr(0, end);
        auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), p[i]);
        if (ec != std::errc{} || ptr != token.data() + token.size() || !std::isfinite(p[i]) ||
            ((i == 2) != (end == xyz.npos)))
            throw std::invalid_argument("Expected X,Y,Z");
        if (end != xyz.npos) xyz.remove_prefix(end + 1);
    }
    return {p[0], p[1], p[2]};
}

// Returns whether the profile locks the field of view (disables automatic framing).
inline bool load_lens_profile(CameraSpec& camera, const std::filesystem::path& path,
                              int width, int height) {
    auto lens = json::read(path);
    auto& fields = lens.as<json::Value::Object>();
    if (fields.empty()) throw std::runtime_error("Empty lens profile");
    for (const auto& [key, value] : fields)
        if (key != "image_size" && key != "focal_length_px" && key != "principal_point" &&
            key != "distortion" && key != "vfov_deg" && key != "focus_dist" &&
            key != "aperture_radius" && key != "vignette" && key != "exposure_ev")
            throw std::runtime_error("Unknown lens profile field " + key);
    if (lens.find("image_size")) {
        auto& size = lens.items("image_size");
        if (size.size() != 2) throw std::runtime_error("Expected image_size [width,height]");
        int w = size[0].number<int>(), h = size[1].number<int>();
        if (w <= 0 || h <= 0) throw std::runtime_error("Expected positive image dimensions");
        auto resized = [](double pixels) {
            if (pixels > INT32_MAX / 4) throw std::runtime_error("Requested image too large");
            return std::max(1, int(std::round(pixels)));
        };
        camera.width = width ? width : height ? resized(double(w) * height / h) : w;
        camera.height = height ? height : width ? resized(double(h) * width / w) : h;
        // Resampling a calibrated frame keeps both fields of view fixed.
        camera.pixel_aspect = float(double(w) * camera.height / (double(h) * camera.width));
        if (lens.find("focal_length_px")) {
            if (lens.find("vfov_deg")) throw std::runtime_error("Specify focal_length_px or vfov_deg");
            auto& f = lens.items("focal_length_px");
            if (f.size() != 2) throw std::runtime_error("Expected focal_length_px [fx,fy]");
            float fx = f[0].number<float>(), fy = f[1].number<float>();
            if (fx <= 0 || fy <= 0) throw std::runtime_error("Expected positive focal lengths");
            camera.pixel_aspect *= fy / fx;
            camera.vfov_deg = rad_to_deg(2 * std::atan(.5f * h / fy));
        }
    } else if (lens.find("focal_length_px")) {
        throw std::runtime_error("focal_length_px requires image_size");
    }
    if (lens.find("principal_point")) {
        auto& p = lens.items("principal_point");
        if (p.size() != 2) throw std::runtime_error("Expected principal_point [cx,cy]");
        camera.principal_point = {p[0].number<float>(), p[1].number<float>()};
    }
    if (lens.find("distortion")) {
        auto& d = lens.items("distortion");
        if (d.size() != 5) throw std::runtime_error("Expected distortion [k1,k2,p1,p2,k3]");
        for (size_t i = 0; i < d.size(); ++i) camera.distortion[i] = d[i].number<float>();
    }
    camera.vfov_deg = lens.get("vfov_deg", camera.vfov_deg);
    camera.focus_dist = lens.get("focus_dist", camera.focus_dist);
    camera.aperture_radius = lens.get("aperture_radius", camera.aperture_radius);
    camera.vignette = lens.get("vignette", camera.vignette);
    if (auto exposure = lens.find("exposure_ev")) camera.exposure_ev = exposure->number<float>();
    return lens.find("vfov_deg") || lens.find("focal_length_px");
}

// One photographic exposure for the whole frame, in stops. `incident` is the luminance of a white card in the open
// under the same sun and sky, or 0 when it is not known.
inline float metered_exposure(const std::vector<Vec3>& hdr, float incident = 0) {
    if (hdr.empty()) return 0;
    std::vector<float> luminance;
    luminance.reserve(hdr.size());
    double sum = 0;
    for (auto color : hdr) {
        luminance.push_back(std::max(1e-5f, dot(color, {.2126f, .7152f, .0722f})));
        sum += std::log2(luminance.back());
    }
    // Stops that bring a quantile of the frame to a scene luminance
    auto bring = [&](double quantile, float to) {
        auto at = luminance.begin() + ptrdiff_t(quantile * double(luminance.size() - 1));
        std::nth_element(luminance.begin(), at, luminance.end());
        return std::log2(to / *at);
    };
    // The log average limits the influence of glints and the solar disk without clipping highlights.
    float reflected = float(std::log2(.18) - sum / hdr.size());
    // A frame of smoke, snow or cloud has no shadows to weigh against its whites, and the average alone would turn
    // them grey. The exposure therefore never leaves the brightest hundredth of the frame below white.
    if (!(incident > 0)) return std::max(reflected, bring(.99, 1));
    // The average also turns a dark forest and pale sand into the same grey. An incident reading keeps them apart,
    // within what the display can hold: the AgX curve shows .09, .28 and 2.2 as .38, .58 and .89, and .0085 as .055.
    float open = -std::log2(incident), reading = lerpf(reflected, open, .4f);
    // Whites come out white: clouds and paint in the sun reach the shoulder of the curve, and a white card just does.
    float whites = std::min(bring(.995, 2.2f), open + 1.1f);
    float ev = std::max({reading, bring(.5, .09f), whites, bring(.04, .0085f)});
    // Under a closed canopy the shade has to stay dark, or whatever the sun still reaches would bleach. No photographer
    // opens up by more than a stop and a half over the reading.
    return std::min({ev, bring(.5, .28f), reading + 1.5f});
}

} // namespace sierra
