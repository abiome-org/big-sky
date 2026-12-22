#include "../jerrycan_water_cluster/litter.hpp"

namespace {
using namespace goods;

// Windblown litter thinning out from a drift at -Y, as it collects along a wall, fence or gutter.
// Parameters: pieces (15 to 140), spread in metres along X (1 to 5).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "plastic_refuse_scatter", "object.debris", seed, env);
    auto part = kit.part("Litter", "object.debris");
    Rng r(seed.child("scatter"));
    int count = int(clampf(in.get_float("pieces", 62), 15, 140));
    float half = .5f * clampf(in.get_float("spread", 3), 1, 5);
    Litter kinds = litter(kit, part, false);
    struct Eddy {
        float x, reach;
    } eddies[3];
    for (auto& e : eddies) e = {r.range(-.75f, .75f) * half, r.range(.16f, .4f) * half};
    for (int k = 0; k < count; ++k) {
        const Eddy& e = eddies[r.range_int(0, 2)];
        bool loose = r.chance(.38f);
        float gx = std::sqrt(-2 * std::log(1 - .999f * r.uniform())), depth = r.uniform(), ux = r.range(-half, half), turn_ = r.range(0, kTwoPi), yaw = r.range(0, kTwoPi), tip = r.range(-.12f, .12f), size = r.range(.7f, 1.25f), shade = r.range(.7f, 1.1f);
        float x = clampf(loose ? ux : e.x + e.reach * gx * std::cos(turn_), -half, half), y = -.5f + (loose ? 1.5f : .5f) * depth * depth;
        bool flat = r.chance(.66f);
        auto& pool = flat ? kinds.flat : kinds.small;
        int pick = r.range_int(0, int(pool.size()) - 1);
        kit.put(pool[pick], at(x, y, flat ? -.004f : -.006f) * rz(yaw) * ry(tip) * Mat4::scale(Vec3(flat ? size : 1)), Vec3(shade));
    }
    return kit.finish(2, 2.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("plastic_refuse_scatter", "object.debris", "Drift of windblown bags, wrappers, bottles and cans", generate)
