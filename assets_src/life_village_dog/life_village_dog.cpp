#include "../life_pedestrian_walker/herd.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_village_dog", "animal", env);
    herd(scene, seed, params, Species::Dog);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_village_dog", "animal", "Village dog at rest or trotting", generate)
