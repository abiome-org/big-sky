#include "../life_pedestrian_walker/herd.hpp"

namespace {
using namespace life;

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    Scene scene(out, "life_cattle_herd", "animal", env);
    herd(scene, seed, params, Species::Cow);
    return scene.finish();
}
} // namespace

SIERRA_DEFINE_ASSET("life_cattle_herd", "animal", "Grazing cattle", generate)
