#include "sierra/events.hpp"

#include <cmath>
#include <fstream>

namespace sierra {

Spectrum12 blackbody_radiance_12(float temperature_k) {
    Spectrum12 out(0.0f);
    if (!(temperature_k > 420.0f) || !std::isfinite(temperature_k)) return out;

    // Planck's law: B_lambda(T) proportional to lambda^-5 / (exp(c2 / (lambda * T)) - 1),
    // with c2 = h*c/k_B = 1.438776877e7 nm*K.
    // Normalize relative to a 1500 K reference at 600 nm so incandescent flames (~1400-1750 K)
    // produce crisp HDR display radiance (~5-30) while preserving exact physical spectral ratios
    // between visible bands (400-720 nm) and 850 nm NIR (smoldering char glows much brighter in NIR).
    // The renderer projects every spectrum as a multiple of daylight, in which a flat one is
    // white. Dividing by the CIE D65 distribution, continued past 780 nm by the solar spectrum,
    // gives a flame the colour it has beside sunlit ground. Values are relative to 600 nm.
    constexpr double daylight[Spectrum12::kBands] = {.919, 1.165, 1.288, 1.164, 1.111, 1,
                                                     .930, .870,  .684,  .704,  .57,   .47};
    constexpr double c2_nm_k = 1.438776877e7;
    auto planck_raw = [&](double nm, double T) {
        double x = c2_nm_k / (nm * T);
        if (x > 700.0) return 0.0;
        double l_um = nm * 1e-3;
        double l5 = l_um * l_um * l_um * l_um * l_um;
        return 1.0 / (l5 * std::expm1(x));
    };

    const double ref_600 = planck_raw(600.0, 1500.0);
    constexpr double ref_display_radiance = 12.0; // Linear HDR units at 600 nm for 1500 K blackbody
    const double scale = ref_display_radiance / std::max(ref_600, 1e-30);
    const double T = std::clamp(double(temperature_k), 420.0, 25000.0);

    for (int i = 0; i < Spectrum12::kBands; ++i) {
        double b = planck_raw(double(Spectrum12::kWavelengthsNm[i]), T) * scale / daylight[i];
        out.v[i] = float(std::min(b, 1e5));
    }
    return out;
}

bool save_event_grid_f32(const std::filesystem::path& path, const std::vector<float>& grid) {
    if (grid.empty()) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(grid.data()), std::streamsize(grid.size() * sizeof(float)));
    return bool(out);
}

} // namespace sierra
