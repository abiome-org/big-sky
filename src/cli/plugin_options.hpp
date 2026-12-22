#pragma once

#include "sierra/atmosphere.hpp"
#include "sierra/plugin.hpp"

#include <charconv>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sierra::cli {

inline constexpr auto plugin_usage = R"(
  --plugin FILE.so              Load a runtime extension plugin (e.g. science.so)
  --clouds COVER --cloud-base M --cloud-depth M --cloud-scale M --cloud-od TAU
  --cloud-seed N --cirrus TAU
)";

struct PluginOptions {
    std::vector<std::string> plugins;
    std::vector<std::function<void(AtmosphereSpec&)>> overrides;
    bool clouds = false; // cover asked for on the command line

    void apply(AtmosphereSpec& p) const {
        for (const auto& path : plugins) {
            std::string err;
            if (!load_plugin(path, &err))
                throw std::runtime_error("Cannot load plugin " + path + ": " + err);
        }
        for (const auto& set : overrides) set(p);
    }

    template <class Next>
    bool parse(std::string_view arg, Next next) {
        auto number = [&]<class T>(T) {
            T v{};
            std::string s(next());
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec != std::errc{} || end != s.data() + s.size() || !std::isfinite(v))
                throw std::invalid_argument("Invalid value for " + std::string(arg));
            return v;
        };
        using A = AtmosphereSpec;
        constexpr std::pair<std::string_view, float A::*> fields[] = {
            {"--clouds", &A::cumulus_coverage},
            {"--cloud-base", &A::cumulus_altitude_m},
            {"--cloud-depth", &A::cumulus_thickness_m},
            {"--cloud-scale", &A::cumulus_scale_m},
            {"--cloud-od", &A::cumulus_od},
            {"--cirrus", &A::cirrus_od},
            {"--cirrus-cover", &A::cirrus_coverage},
            {"--cirrus-top", &A::cirrus_altitude_m},
            {"--cirrus-scale", &A::cirrus_scale_m},
        };
        if (arg == "--plugin") {
            plugins.emplace_back(next());
            return true;
        }
        for (auto [flag, field] : fields) {
            if (arg == flag) {
                clouds |= field == &A::cumulus_coverage || field == &A::cirrus_od;
                overrides.push_back([field, v = number(0.f)](A& p) { p.*field = v; });
                return true;
            }
        }
        if (arg == "--cloud-seed") {
            overrides.push_back([seed = number(uint64_t{})](A& p) { p.cloud_seed = seed; });
            return true;
        }
        return false;
    }
};

} // namespace sierra::cli
