#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Site ladder. Parameters: height in metres (2 to 5), lying (1 lays it on the ground along X). It leans towards -Y
// with its feet near the origin. `reach` is the wall's distance behind the feet, by default a quarter of the height.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "timber_extension_ladder", "object.industrial", seed, env);
    auto part = kit.part("Ladder", "object.industrial");
    Rng r(seed.child("ladder"));
    float height = clampf(in.get_float("height", 3.2f), 2, 5), reach = clampf(in.get_float("reach", height / 4), .2f, 2), len = std::hypot(height, reach);
    bool lying = in.get_float("lying", 0) > .5f;
    M wood = kit.timber("ladder_wood", {.26f, .175f, .1f}), pale = kit.timber("replaced_rung", {.34f, .24f, .14f}, .4f, .15f), rope = kit.plastic("rope", {.05f, .16f, .3f}, .5f, .7f), steel = kit.steel("ferrule", .5f);
    // Built standing along +Z with its face to +Y.
    Mat4 pose = lying ? at(-len / 2, 0, .02f) * ry(kHalfPi) * rz(kHalfPi) : at(0, 0, -.025f) * rx(std::atan2(reach, height));
    Frame f = kit.group("Ladder", part).local(pose);
    auto half = [&](float z) { return lerpf(.235f, .185f, z / len); };
    for (float s : {-1.f, 1.f}) {
        f.weathered_timber(seed.child("stile", s > 0), {s * half(0), 0, 0}, {s * half(len), 0, len}, {.019f, .034f}, wood, false, .006f);
        f.box({s * half(0), 0, .03f}, {.045f, .075f, .06f}, steel, .003f);
        // Paint spatter and hand wear are in the skin, and lashings mark a repaired stile.
        if (s > 0)
            for (int k = 0; k < 6; ++k) {
                float z = .38f * len + .012f * k, w = half(z);
                tube(f, {{w - .026f, -.04f, z}, {w + .026f, -.04f, z + .003f}, {w + .026f, .04f, z + .005f}, {w - .026f, .04f, z + .007f}, {w - .026f, -.04f, z + .009f}}, .0055f, rope, 6, 3);
            }
    }
    int rungs = int((len - .3f) / .29f), odd = r.range_int(1, std::max(1, rungs - 2));
    for (int k = 0; k <= rungs; ++k) {
        float z = .26f + .29f * k, w = half(z) + .035f, tilt = r.range(-.006f, .006f);
        bar(f, {-w, 0, z + tilt}, {w, 0, z - tilt}, .0145f, k == odd ? pale : wood, 10, r.range(-.4f, .4f));
    }
    return kit.finish(4.5f * len, 1.5f * height);
}
} // namespace

SIERRA_DEFINE_ASSET("timber_extension_ladder", "object.industrial", "Timber site ladder, leaning or laid on the ground", generate)
