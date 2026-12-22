#include "../jerrycan_water_cluster/produce.hpp"

namespace {
using namespace goods;

// Woven sacks piled against a wall, with an open one standing in front. Parameters: count (3 to 14), open
// (0 omits the open sack), produce (potatoes, onions, maize, ...), label.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "stacked_produce_sacks", "object.commercial", seed, env);
    auto part = kit.part("Sacks", "object.commercial"), food = kit.part("Produce", "object.commercial");
    Rng r(seed.child("sacks"));
    constexpr const char* words[]{"RICE", "MAIZE", "SUGAR", "FLOUR", "BEANS"};
    constexpr Vec3 inks[]{{.28f, .025f, .02f}, {.02f, .07f, .28f}, {.02f, .16f, .05f}, {.03f, .03f, .035f}};
    std::string label = in.get_string("label", words[r.range_int(0, 4)]);
    int ink = r.range_int(0, 3), count = int(clampf(in.get_float("count", 9), 3, 14));
    Vec3 cloth = r.chance(.3f) ? Vec3{.36f, .4f, .44f} : Vec3{.52f, .5f, .44f};
    SackShape shape{.length = .8f, .width = .48f, .height = .2f, .slump = .45f};
    M weave = kit.weave("printed_sack", cloth, .6f, inks[ink], label, shape), plain = kit.weave("plain_sack", {.43f, .36f, .26f}, .5f, {}, "");
    size_t sacks[3];
    for (int k = 0; k < 3; ++k) sacks[k] = kit.model("Sack", part, [&](Frame f) { sack(f, seed.child("sack", k), shape, weave); });
    // Courses run front to back, bonded so that each sack sits in the dip between two below it.
    int across = 2, k = 0;
    while (across * (across + 1) / 2 < count) ++across;
    for (int layer = 0; k < count; ++layer) {
        int n = across - layer;
        for (int i = 0; i < n && k < count; ++i, ++k) {
            float x = (i - .5f * (n - 1)) * .49f + r.range(-.025f, .025f);
            float y = r.range(-.05f, .05f), yaw = r.range(-.07f, .07f), pitch = r.range(-.03f, .03f), shade = r.range(.82f, 1.04f);
            bool turned = r.chance(.5f);
            int pick = r.range_int(0, 2);
            kit.put(sacks[pick], at(x, y - .1f, .168f * layer - .012f) * ry(pitch) * rz(kHalfPi + yaw + (turned ? kPi : 0)), Vec3(shade));
        }
    }
    if (in.get_float("open", 1) > .5f) {
        const Produce& p = produce(in.get_string("produce", "potatoes"));
        float x = .5f * across * .49f + .3f, y = .22f;
        Vec3 n = r.unit_sphere() * 9;
        // The mouth is rolled down over a full sack.
        std::vector<Ring> rings;
        for (Vec2 q : {Vec2{0, .0f}, Vec2{.16f, -.006f}, Vec2{.205f, .02f}, Vec2{.235f, .12f}, Vec2{.24f, .26f}, Vec2{.225f, .4f}, Vec2{.215f, .44f}, Vec2{.235f, .43f}, Vec2{.25f, .455f}, Vec2{.245f, .485f}, Vec2{.22f, .5f}, Vec2{.2f, .485f}, Vec2{.196f, .43f}, Vec2{0, .425f}})
            rings.push_back({q.x, .88f * q.x, q.y});
        loft(kit.group("Open sack", part).offset(x, y, -.01f), rings, plain, {.sides = 30, .crease = 1.3f, .warp = [&](Vec3 v) {
            float a = std::atan2(v.y, v.x), s = 1 + .1f * gradient_noise(v * 6 + n) + .035f * gradient_noise({7 * std::cos(a), 7 * std::sin(a), v.z * 4}) * smoothstep(.2f, .45f, v.z);
            return Vec3{v.x * s, v.y * s, v.z + .02f * gradient_noise({2 * std::cos(a), 2 * std::sin(a), n.x}) * smoothstep(.35f, .45f, v.z)};
        }});
        auto kinds = fruit_models(kit, food, p);
        heap(kit, kinds, p, seed.child("heap"), at(x, y, .405f), {.2f, .175f}, .055f, true);
        for (int i = 0; i < 3; ++i) { // strays
            float a = r.range(.3f, 2.6f), d = r.range(.32f, .55f), yaw = r.range(0, 6);
            kit.put(kinds[i % 2], at(x + d * std::cos(a), y + d * std::sin(a), -.004f) * rz(yaw));
        }
    }
    return kit.finish(48.f * count, 3.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_produce_sacks", "object.commercial", "Pile of printed woven sacks with one open sack of produce", generate)
