#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Pails and washing basins, some full, some nested. Parameters: buckets (0 to 6), basins (0 to 5).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "plastic_bucket_basin_set", "object.household", seed, env);
    auto part = kit.part("Pails and basins", "object.household"), water = kit.part("Water in vessels", "object.household");
    int buckets = std::clamp(int(in.get_float("buckets", 3)), 0, 6), basins = std::clamp(int(in.get_float("basins", 3)), 0, 5);
    Rng r(seed.child("set"));
    int first = r.range_int(0, 7);
    M colours[8];
    for (int k = 0; k < 8; ++k) colours[k] = kit.plastic("household_" + std::to_string(k), household_colour(first + 3 * k), .55f, .36f);
    M wire = kit.steel("bail_wire", .35f);
    M surface = mat_id(B::ShallowWater);

    std::vector<Vec3> taken; // x, y and reach
    auto free_spot = [&](float reach) {
        Vec2 best{};
        float score = 1e9f;
        for (int k = 0; k < 90; ++k) {
            float a = r.range(0, kTwoPi), d = r.range(0, .95f);
            Vec2 p{1.25f * d * std::cos(a), .7f * d * std::sin(a)};
            bool ok = std::all_of(taken.begin(), taken.end(), [&](Vec3 q) { return length(p - Vec2{q.x, q.y}) > q.z + reach + .025f; });
            if (ok && length(p) < score) score = length(p), best = p;
        }
        taken.push_back({best.x, best.y, reach});
        return best;
    };
    auto fill = [&](Frame f, float radius, float level) {
        f.as(water).add(sheet(20, 1, surface, water, {1, 1}, {}, [&](float u, float v) {
            return Vec3{radius * v * std::cos(-kTwoPi * u), radius * v * std::sin(-kTwoPi * u), level};
        }));
    };

    if (basins) {
        // The largest holds water, and the others nest in a second pile.
        float big = r.range(.27f, .32f), yaw = r.range(0, kTwoPi);
        Vec2 p = free_spot(big);
        Frame f = kit.group("Full basin", part).offset(p.x, p.y, -.004f).local(rz(yaw));
        basin(f, big, .17f, colours[0]);
        fill(f, .905f * big, .12f);
        if (basins > 1) {
            Vec2 q = free_spot(.26f);
            for (int k = 1; k < basins; ++k) {
                float turned = r.range(0, kTwoPi), slip = r.range(-.05f, .05f), size = .255f - .012f * k;
                basin(kit.group("Nested basins", part).offset(q.x, q.y, .032f * (k - 1) - .004f).local(rz(turned) * rx(slip)), size, .14f, colours[k]);
            }
        }
    }
    for (int k = 0; k < buckets; ++k) {
        float radius = r.range(.135f, .16f), height = 1.85f * radius, yaw = r.range(0, kTwoPi), fall = r.chance(.5f) ? -1.28f : 1.28f;
        bool toppled = k == buckets - 1 && buckets > 2, full = !toppled && r.chance(.5f), nest = !toppled && !full && r.chance(.5f);
        Vec2 p = free_spot(toppled ? 1.15f * radius : radius);
        Mat4 pose = toppled ? at(p.x, p.y, .87f * radius) * rz(yaw) * rx(kHalfPi - .13f) * at(0, 0, -.5f * height) : at(p.x, p.y, -.004f) * rz(yaw);
        Frame f = kit.group("Pail", part).local(pose);
        bucket(f, radius, height, colours[(k + 4) % 8], wire, toppled ? .9f : fall);
        if (full) fill(f, .93f * radius, .8f * height);
        if (nest) bucket(f.offset(0, 0, .06f), .97f * radius, height, colours[(k + 6) % 8], wire, -fall);
    }
    // A dipper mug hooks over the first basin.
    if (basins) {
        Frame f = kit.group("Dipper", part).offset(taken[0].x + taken[0].z - .02f, taken[0].y, .115f).local(rz(.4f) * ry(.35f));
        turn(f, {{0, .003f}, {.036f, .002f}, {.04f, .006f}, {.046f, .085f}, {.05f, .087f}, {.046f, .089f}, {.043f, .085f}, {.037f, .009f}, {0, .007f}}, colours[2], {.sides = 20, .uv = {0, kRaised}});
        tube(f, {{.045f, 0, .078f}, {.075f, 0, .072f}, {.078f, 0, .035f}, {.043f, 0, .022f}}, .005f, colours[2], 8, 4);
    }
    return kit.finish(4 + 9.f * basins, 2.3f);
}
} // namespace

SIERRA_DEFINE_ASSET("plastic_bucket_basin_set", "object.household", "Coloured plastic pails and washing basins, full or nested", generate)
