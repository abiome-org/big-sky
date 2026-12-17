#pragma once

#include "sierra/rng.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sierra::cli {

struct AtcorRange {
    float min = 1.0f;
    float max = 1.0f;

    float sample(uint64_t seed, uint64_t index = 0) const {
        if (min == max) return min;
        return Rng(Seed::from_u64(seed).child("atcor", index)).range(min, max);
    }
};

// Parse a single atcor fraction ("0.8") or inclusive range ("0.6..1" or "0.6,1").
inline AtcorRange parse_atcor(std::string_view text) {
    auto number = [&](std::string_view s) {
        float v = 0;
        auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (ec != std::errc{} || end != s.data() + s.size() || !std::isfinite(v) || v < 0.0f || v > 1.0f)
            throw std::invalid_argument("--atcor values must be in [0,1]");
        return v;
    };
    size_t sep = text.find("..");
    size_t sep_len = 2;
    if (sep == std::string_view::npos) {
        sep = text.find(',');
        sep_len = 1;
    }
    if (sep == std::string_view::npos) {
        float v = number(text);
        return {v, v};
    }
    float lo = number(text.substr(0, sep));
    float hi = number(text.substr(sep + sep_len));
    if (lo > hi) throw std::invalid_argument("--atcor range minimum must not exceed maximum");
    return {lo, hi};
}

} // namespace sierra::cli
