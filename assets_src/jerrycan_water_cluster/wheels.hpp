#pragma once

// Spoked wheels and other running gear shared by the bicycle, the motorcycle and the handcart.

#include "models.hpp"

namespace goods {
// Wheel in the XZ plane with its axle along Y through the origin.
struct WheelSpec {
    float radius = .35f, tyre = .019f, rim = .014f, hub = .018f, hub_width = .07f;
    int spokes = 32;
    float spoke_radius = .001f, dish = .028f;
};
inline void spoked_wheel(Frame f, CurveSet& wires, const WheelSpec& w, M rubber, M rim, M hub) {
    Frame axle = f.local(rx(kHalfPi));
    float mid = w.radius - w.tyre;
    std::vector<Ring> carcass;
    for (int i = 0; i <= 12; ++i) {
        float a = kTwoPi * i / 12 + kPi;
        carcass.push_back(disc(mid + w.tyre * std::cos(a), w.tyre * std::sin(-a)));
    }
    std::reverse(carcass.begin(), carcass.end());
    loft(axle, carcass, rubber, {.sides = 48, .uv = {0, .2f}, .crease = 2});
    float r = mid - .8f * w.tyre;
    loft(axle, {disc(r - w.rim, -.45f * w.rim), disc(r - .2f * w.rim, -.95f * w.rim), disc(r + .35f * w.rim, -1.05f * w.rim), disc(r + .35f * w.rim, 1.05f * w.rim),
                disc(r - .2f * w.rim, .95f * w.rim), disc(r - w.rim, .45f * w.rim), disc(r - w.rim, -.45f * w.rim)}, rim, {.sides = 48, .uv = {0, kRaised}, .crease = .5f});
    float h = w.hub_width / 2;
    turn(axle, {{0, -h - .012f}, {.005f, -h - .012f}, {.005f, -h}, {w.hub * 1.7f, -h + .004f}, {w.hub * 1.7f, -h + .008f}, {w.hub, -h + .016f}, {w.hub, h - .016f}, {w.hub * 1.7f, h - .008f}, {w.hub * 1.7f, h - .004f}, {.005f, h}, {.005f, h + .012f}, {0, h + .012f}},
         hub, {.sides = 16, .uv = {0, kRaised}});
    for (int k = 0; k < w.spokes; ++k) {
        float a = kTwoPi * k / w.spokes, side = k % 2 ? 1 : -1, lead = (k / 2) % 2 ? .95f : -.95f, b = a + lead;
        Vec3 in{1.5f * w.hub * std::cos(b), side * std::min(w.dish, h), 1.5f * w.hub * std::sin(b)}, out{(r - w.rim) * std::cos(a), 0, (r - w.rim) * std::sin(a)};
        wires.add_strand({f.xf.transform_point(in), f.xf.transform_point(out)}, {w.spoke_radius, w.spoke_radius});
    }
}
// Part of a mudguard: an arc in the XZ plane from angle a to b.
inline void mudguard(Frame f, float radius, float width, float a, float b, M paint) {
    auto m = sheet(6, 20, paint, f.part, {width, radius * std::abs(b - a)}, {0, kRaised}, [&](float u, float v) {
        float th = lerpf(a, b, v), s = 2 * u - 1, r = radius - .5f * width * s * s * .7f;
        return Vec3{r * std::cos(th), s * width / 2, r * std::sin(th)};
    });
    m.double_sided = true;
    f.add(m);
}
} // namespace goods
