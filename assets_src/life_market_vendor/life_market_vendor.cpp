#include "../life_pedestrian_walker/people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_market_vendor", "person", env);
    people(scene, seed, params, Pose::Sell);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_market_vendor", "person", "Aproned vendor reaching for goods", generate)
