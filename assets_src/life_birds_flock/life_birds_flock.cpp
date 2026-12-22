#include "../life_pedestrian_walker/birds.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_birds_flock", "animal", env);
    birds(scene, seed, params, false);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_birds_flock", "animal", "Perching or soaring flock", generate)
