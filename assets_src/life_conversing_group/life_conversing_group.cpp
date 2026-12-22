#include "../life_pedestrian_walker/people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_conversing_group", "person", env);
    people(scene, seed, params, Pose::Talk);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_conversing_group", "person", "Neighbours in conversation", generate)
