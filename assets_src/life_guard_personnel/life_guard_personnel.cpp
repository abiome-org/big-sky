#include "../life_pedestrian_walker/people.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_guard_personnel", "person", env);
    people(scene, seed, params, Pose::Watch);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_guard_personnel", "person", "Helmeted sentry on watch", generate)
