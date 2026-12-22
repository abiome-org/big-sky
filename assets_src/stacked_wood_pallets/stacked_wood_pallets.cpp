#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Stack of shipping pallets with one stood against it. Parameters: count (1 to 14), leaning (0 omits the upright one).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "stacked_wood_pallets", "object.industrial", seed, env);
    auto part = kit.part("Pallets", "object.industrial");
    Rng r(seed.child("stack"));
    int count = int(clampf(in.get_float("count", 7), 1, 14));
    M wood = kit.timber("pallet_wood", {.25f, .175f, .1f});
    size_t models[3];
    for (int k = 0; k < 3; ++k) models[k] = kit.model("Pallet", part, [&](Frame f) { pallet(f, seed.child("pallet", k), wood, k == 2 ? 8 : -1); });
    float z = -.012f;
    for (int k = 0; k < count; ++k, z += .1445f) {
        float dx = r.range(-.03f, .03f), dy = r.range(-.03f, .03f), yaw = r.range(-.03f, .03f), askew = k == count - 1 ? r.range(-.14f, .14f) : 0, shade = r.range(.7f, 1.2f), warm = r.range(.95f, 1.06f);
        int pick = k == count - 1 ? 2 : r.range_int(0, 1);
        bool turned = r.chance(.5f);
        kit.put(models[pick], at(dx, dy, z) * rz(yaw + askew + (turned ? kPi : 0)), Vec3{shade * warm, shade, shade / warm});
    }
    if (in.get_float("leaning", 1) > .5f) {
        // Stood on its long edge against the +Y side.
        float yaw = r.range(-.08f, .08f), dx = r.range(-.12f, .12f);
        kit.put(models[0], at(dx, .64f, .39f) * rz(yaw) * rx(kHalfPi + .2f) * at(0, 0, -.07f), Vec3(.92f));
    }
    return kit.finish(22.f * count, 3.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_wood_pallets", "object.industrial", "Stack of weathered shipping pallets", generate)
