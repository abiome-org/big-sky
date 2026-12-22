#include "../life_pedestrian_walker/people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_field_worker", "person", env);
    people(scene, seed, params, Pose::Work);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_field_worker", "person", "Worker with a tool case", generate)
