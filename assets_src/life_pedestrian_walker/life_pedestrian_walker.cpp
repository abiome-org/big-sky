#include "people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_pedestrian_walker", "person", env);
    people(scene, seed, params, Pose::Walk);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_pedestrian_walker", "person", "Pedestrian in mid stride", generate)
