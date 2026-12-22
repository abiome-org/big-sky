#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Cooking-gas cylinders of mixed sizes. Parameters: count (1 to 10), color (blue, red, green, orange, grey or mixed).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "gas_cylinder_bottles", "object.household", seed, env);
    auto part = kit.part("Gas cylinders", "object.household");
    int count = std::clamp(int(in.get_float("count", 4)), 1, 10);
    std::string color = in.get_string("color", "mixed");
    Rng r(seed.child("bottles"));
    constexpr std::pair<std::string_view, Vec3> paints[]{{"blue", {.03f, .1f, .3f}}, {"red", {.25f, .013f, .01f}}, {"green", {.035f, .17f, .075f}}, {"orange", {.4f, .09f, .01f}}, {"grey", {.24f, .25f, .25f}}};
    M brass = kit.plain("valve_brass", B::GalvanizedSteel, {.33f, .23f, .09f}, .38f, .38f), hose_rubber = kit.plastic("gas_hose", {.38f, .1f, .02f}, .4f);
    std::vector<Vec3> placed;
    for (int k = 0; k < count; ++k) {
        int size = r.range_int(0, 9), hue = r.range_int(0, 4);
        float rust = r.range(.12f, .58f), yaw = r.range(0, kTwoPi);
        for (int i = 0; i < 5; ++i)
            if (paints[i].first == color) hue = i;
        float radius = size < 4 ? .15f : size < 8 ? .152f : .185f, height = size < 4 ? .47f : size < 8 ? .6f : 1.25f;
        if (size == 0) radius = .125f, height = .34f;
        Vec2 best{};
        float score = 1e9f;
        for (int t = 0; t < 70; ++t) {
            float a = r.range(0, kTwoPi), d = r.range(0, .25f + .12f * count);
            Vec2 p{1.5f * d * std::cos(a), .6f * d * std::sin(a)};
            bool ok = std::all_of(placed.begin(), placed.end(), [&](Vec3 q) { return length(p - Vec2{q.x, q.y}) > q.z + radius + .02f; });
            if (ok && length(p) < score) score = length(p), best = p;
        }
        if (score > 1e8f) continue;
        placed.push_back({best.x, best.y, radius});
        M paint = kit.enamel("cylinder_" + std::to_string(k), paints[hue].second * r.range(.8f, 1.2f), .3f, rust, .34f);
        gas_cylinder(kit.group("Cylinder", part).offset(best.x, best.y, -.008f).local(rz(yaw)), seed.child("cylinder", k), radius, height, paint, brass);
        if (k == 0) { // the one in use keeps its regulator and hose
            float top = height - .1f;
            Frame h = kit.group("Regulator", part).offset(best.x, best.y, -.008f);
            turn(h.offset(0, 0, top + .092f), {{.016f, 0}, {.034f, .006f}, {.034f, .02f}, {.012f, .03f}, {0, .03f}}, brass, {.sides = 16, .uv = {0, kRaised}});
            tube(h, {{0, .02f, top + .105f}, {.02f, .1f, top + .12f}, {.07f, radius + .06f, top - .06f}, {.1f, radius + .09f, .16f}, {.17f, radius + .14f, .022f}, {.38f, radius + .2f, .018f}, {.55f, radius + .08f, .018f}}, .0065f, hose_rubber, 8, 5);
        }
    }
    return kit.finish(22.f * count, 2.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("gas_cylinder_bottles", "object.household", "Painted and rusting cooking-gas cylinders", generate)
