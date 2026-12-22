#pragma once

// Fruit and vegetables for sacks and crates.

#include "models.hpp"

namespace goods {
struct Produce {
    const char* name;
    Vec3 radii;
    Vec3 rgb, second;
    float nir, rough;
};
inline const Produce& produce(std::string_view name) {
    static constexpr Produce kinds[]{{"tomatoes", {.031f, .031f, .027f}, {.32f, .018f, .008f}, {.36f, .1f, .015f}, .5f, .25f},
                                     {"potatoes", {.042f, .031f, .028f}, {.26f, .165f, .085f}, {.17f, .105f, .055f}, .5f, .85f},
                                     {"onions", {.034f, .034f, .031f}, {.2f, .035f, .05f}, {.3f, .11f, .08f}, .5f, .4f},
                                     {"oranges", {.036f, .036f, .035f}, {.48f, .15f, .012f}, {.4f, .2f, .02f}, .6f, .4f},
                                     {"mangoes", {.056f, .038f, .034f}, {.28f, .24f, .03f}, {.36f, .1f, .02f}, .6f, .35f},
                                     {"cabbages", {.085f, .085f, .072f}, {.16f, .27f, .08f}, {.3f, .38f, .17f}, .55f, .55f},
                                     {"maize", {.019f, .019f, .085f}, {.5f, .34f, .06f}, {.42f, .25f, .04f}, .55f, .5f},
                                     {"peppers", {.028f, .028f, .044f}, {.045f, .15f, .02f}, {.24f, .03f, .012f}, .5f, .22f}};
    for (auto& k : kinds)
        if (name == k.name) return k;
    return kinds[0];
}
inline M produce_skin(Kit& kit, const Produce& p) {
    float s = kit.salt(p.name);
    return kit.skin(p.name, B::DarkInterior, p.rgb, p.nir, p.rough, [=](Vec2 q) {
        float broad = cloud(q, 18, s), fine = noise(q, 150, 150, s + 1);
        return Skin{lerp(p.rgb, p.second, saturate(.4f + 1.5f * broad)) * (1 + .25f * fine), p.nir, saturate(p.rough + .15f * broad), 0, {.08f * fine, .08f * noise(q, 150, 150, s + 2)}};
    });
}
// One fruit resting on z = 0.
inline void fruit(Frame f, Seed key, const Produce& p, M mat) {
    Rng r(key);
    Vec3 n = r.unit_sphere() * 13;
    std::vector<Ring> rings;
    for (int i = 0; i <= 8; ++i) {
        float a = kPi * i / 8 - kHalfPi;
        rings.push_back({p.radii.x * std::cos(a), p.radii.y * std::cos(a), p.radii.z * (1 + std::sin(a))});
    }
    float wobble = p.rough > .8f ? .5f : p.radii.x > .08f ? .35f : .16f;
    loft(f, rings, mat, {.sides = 12, .uv = {n.x, n.y}, .crease = 2, .warp = [&](Vec3 q) {
        float k = 1 + wobble * gradient_noise(q / p.radii.x * .8f + n);
        return Vec3{q.x * k, q.y * k, q.z};
    }});
}
// Heaps fruit over a rectangle of the given half extents. `crown` is the rise in the middle.
inline void heap(Kit& kit, std::span<const size_t> fruits, const Produce& p, Seed key, const Mat4& base, Vec2 half, float crown, bool round = false) {
    Rng r(key);
    float dx = 1.86f * p.radii.x, dy = 1.7f * p.radii.y;
    int nx = std::max(1, int(half.x / dx)), ny = std::max(1, int(half.y / dy)), k = 0;
    for (int j = -ny; j <= ny; ++j)
        for (int i = -nx; i <= nx; ++i) {
            float x = (i + (j & 1 ? .5f : 0)) * dx + r.range(-.2f, .2f) * p.radii.x;
            float y = j * dy + r.range(-.2f, .2f) * p.radii.y;
            float yaw = r.range(0, kTwoPi), roll = r.range(-.7f, .7f), dz = r.range(-.2f, .35f), shade = r.range(.75f, 1.15f), size = r.range(.88f, 1.1f);
            float u = x / half.x, v = y / half.y, e = round ? u * u + v * v : std::max(u * u, v * v);
            if (e > 1) continue;
            kit.put(fruits[size_t(k++) % fruits.size()], base * at(x, y, crown * (1 - e) + dz * p.radii.z) * rz(yaw) * rx(roll) * Mat4::scale(Vec3(size)), Vec3(shade));
        }
}
// Two shapes of the fruit, for `heap`.
inline std::array<size_t, 2> fruit_models(Kit& kit, PartId part, const Produce& p) {
    M mat = produce_skin(kit, p);
    std::array<size_t, 2> out{};
    for (int k = 0; k < 2; ++k) out[k] = kit.model(p.name, part, [&](Frame f) { fruit(f, kit.seed.child(p.name, k), p, mat); });
    return out;
}
} // namespace goods
