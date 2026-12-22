#include "../jerrycan_water_cluster/produce.hpp"

namespace {
using namespace goods;

// Slatted crates of produce on a sloping display with empties stacked beside it. Parameters: crates on display
// (2 to 8), empties (0 to 5).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "wooden_market_crates", "object.commercial", seed, env);
    auto part = kit.part("Crates", "object.commercial"), food = kit.part("Produce", "object.commercial");
    Rng r(seed.child("crates"));
    int count = int(clampf(in.get_float("crates", 6), 2, 8)), empties = int(clampf(in.get_float("empties", 3), 0, 5));
    M wood = kit.timber("crate_wood", {.33f, .225f, .125f}, .4f, .3f);
    constexpr Vec3 size{.52f, .36f, .23f};
    size_t crates[2];
    for (int k = 0; k < 2; ++k) crates[k] = kit.model("Crate", part, [&](Frame f) { slat_crate(f, seed.child("crate", k), size, wood); });
    int columns = (count + 1) / 2, first = r.range_int(0, 7);
    constexpr const char* names[]{"tomatoes", "cabbages", "oranges", "onions", "mangoes", "peppers", "potatoes", "maize"};
    float left = -.5f * (columns - 1) * .56f;
    for (int c = 0; c < columns; ++c) {
        // The back crate stands on an upturned one, and both tip towards the customer.
        float x = left + .56f * c, yaw = r.range(-.04f, .04f), tip = r.range(.16f, .22f);
        kit.put(crates[c % 2], at(x, -.24f, .222f) * rz(yaw) * rx(kPi));
        for (int row = 0; row < 2 && 2 * c + row < count; ++row) {
            const Produce& p = produce(names[(first + 2 * c + row) % 8]);
            Mat4 pose = row ? at(x, -.235f, .27f) * rz(yaw) * rx(-tip) : at(x, .2f, .02f) * rz(yaw) * rx(-.1f);
            kit.put(crates[(c + row) % 2], pose);
            heap(kit, fruit_models(kit, food, p), p, seed.child("heap", 2 * c + row), pose * at(0, 0, size.z - 1.7f * p.radii.z), {.235f, .155f}, .045f);
        }
    }
    for (int k = 0; k < empties; ++k) {
        float yaw = r.range(-.14f, .14f), dx = r.range(-.03f, .03f), shade = r.range(.75f, 1.05f);
        kit.put(crates[k % 2], at(left + .56f * columns + .08f + dx, -.2f, (size.z + .009f) * k - .004f) * rz(kHalfPi + yaw), Vec3(shade));
    }
    return kit.finish(14.f * count, 2.8f);
}
} // namespace

SIERRA_DEFINE_ASSET("wooden_market_crates", "object.commercial", "Slatted crates of fruit and vegetables on a street display", generate)
