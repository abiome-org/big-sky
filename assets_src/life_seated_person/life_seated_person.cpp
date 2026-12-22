#include "../life_pedestrian_walker/people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_seated_person", "person", env);
    people(scene, seed, params, Pose::Sit);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_seated_person", "person", "Seated figure leaning over knees", generate)
