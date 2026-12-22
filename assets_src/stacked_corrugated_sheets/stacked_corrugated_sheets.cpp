#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Loose stack of corrugated roofing sheets along X, held down with stones and an old tyre.
// Parameters: sheets (3 to 18), rust (0 to 1).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "stacked_corrugated_sheets", "object.industrial", seed, env);
    auto part = kit.part("Sheets", "object.industrial"), weight = kit.part("Weights", "object.industrial");
    int count = int(clampf(in.get_float("sheets", 10), 3, 18));
    float rust = clampf(in.get_float("rust", .5f), 0, 1);
    Rng r(seed.child("sheets"));
    constexpr float L = 2.4f, W = .84f, pitch = .076f, depth = .009f;
    size_t models[2];
    float s = kit.salt("sheet");
    for (int k = 0; k < 2; ++k) {
        float amount = k ? saturate(rust + .28f) : .55f * rust;
        M mat = kit.skin(k ? "rusted_sheet" : "zinc_sheet", B::GalvanizedSteel, {.3f, .305f, .3f}, .3f, .5f, [=](Vec2 p) {
            // Rust follows the valleys, the ends and old nail lines.
            float broad = cloud(p, 2.2f, s + k), valley = .5f - .5f * std::cos(kTwoPi * p.x / pitch), spangle = noise(p, 60, 60, s + 4), end = std::exp(-std::min(p.y, L - p.y) / .09f);
            float nail = 0;
            for (float y : {.15f, .8f, 1.6f, 2.25f}) nail = std::max(nail, 1 - smoothstep(.01f, .1f, length(Vec2{std::remainder(p.x, 3 * pitch), (p.y - y) * .45f})));
            float o = smoothstep(.45f, .72f, amount + .75f * broad + .03f * valley + .25f * end + .22f * nail + .3f * noise(p, 23, 2.6f, s + 5) + .12f * noise(p, 70, 40, s + 8));
            Vec3 oxide = lerp({.05f, .021f, .014f}, {.19f, .072f, .026f}, saturate(.4f + 1.1f * noise(p, 26, 5, s + 6) + 1.2f * broad));
            float hole = float(nail > .93f);
            return Skin{lerp(lerp(Vec3{.3f, .305f, .3f} * (1 + .14f * spangle + .2f * broad), oxide, o), Vec3(.01f), hole), lerpf(.32f, .17f, o), lerpf(.42f, .93f, o), .85f * (1 - o), {.05f * spangle, .1f * o * noise(p, 90, 90, s + 7)}};
        });
        Vec3 n = r.unit_sphere() * 9;
        models[k] = kit.model("Sheet", part, [&](Frame f) {
            for (float side : {1.f, -1.f}) // both faces, a sheet's thickness apart
                f.add(sheet(66, 5, mat, f.part, {W, L}, {}, [&](float u, float v) {
                    float x = side > 0 ? u : 1 - u, curl = .018f * gradient_noise({x * 1.4f, v * 1.8f, n.x}) + .05f * k * smoothstep(.9f, 1, x) * smoothstep(.75f, 1, v);
                    // Along X, so v runs over the length.
                    return Vec3{L * (v - .5f), W * (.5f - x), depth * std::sin(kTwoPi * W * x / pitch) + curl + .0009f * side};
                }));
        });
    }
    M wood = kit.timber("bearer_wood", {.19f, .13f, .075f});
    for (int k = 0; k < 2; ++k) kit.group("Bearers", weight).weathered_timber(seed.child("bearer", k), {(k - .5f) * 1.5f, -.48f, .03f}, {(k - .5f) * 1.5f + .05f, .46f, .03f}, {.038f, .04f}, wood);
    float z = .082f, yaw = 0, dx = 0, dy = 0;
    for (int k = 0; k < count; ++k) {
        // Nested corrugations hold the sheets in line until one near the top is dragged askew.
        bool askew = k == count - 1 || (k > count / 2 && r.chance(.25f));
        float slip = r.range(-.05f, .05f), shade = r.range(.82f, 1.1f);
        int lane = r.range_int(-1, 1);
        dx = slip + (askew ? r.range(-.22f, .22f) : 0);
        dy = lane * pitch * .5f * float(r.chance(.3f));
        yaw = askew ? r.range(-.09f, .09f) : r.range(-.004f, .004f);
        kit.put(models[r.chance(rust) ? 1 : 0], at(dx, dy, z) * rz(yaw), Vec3(shade));
        z += askew ? .015f : .0065f;
    }
    M stone = kit.concrete("rough_stone", {.2f, .185f, .16f}), rubber = kit.rubber("weight_tyre", .31f, .19f, .45f);
    tyre(kit.group("Tyre", weight).local(at(.55f, .02f, z + .004f) * rz(.7f)), .31f, .19f, rubber, 40);
    for (int k = 0; k < 3; ++k) {
        float x = -.95f + .34f * k + r.range(-.05f, .05f), y = r.range(-.25f, .25f), size = r.range(.08f, .12f);
        Mesh rock = geom_ops::make_displaced_rock(seed.child("stone", k), {size, .8f * size, .6f * size}, {.subdivisions = 2, .material = stone, .part = weight});
        kit.group("Stones", weight).offset(x, y, z + .43f * size).add(rock);
    }
    return kit.finish(9.f * count + 20, 3.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_corrugated_sheets", "object.industrial", "Stack of corrugated roofing sheets weighted with stones", generate)
