#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Sandbag wall. Parameters: shape (nest: a U open to -Y with a firing gap to +Y; wall: straight along X),
// length in metres along X (1.5 to 6), height (0.4 to 1.6), color (tan or green).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "sandbag_bunker_revetment", "object.military", seed, env);
    auto part = kit.part("Sandbags", "object.military"), lintel = kit.part("Timber", "object.military");
    Rng r(seed.child("bags"));
    bool nest = in.get_string("shape", "nest") != "wall";
    float length_ = clampf(in.get_float("length", 3.2f), 1.5f, 6), height = clampf(in.get_float("height", 1.12f), .4f, 1.6f);
    Vec3 cloth = in.get_string("color", "tan") == "green" ? Vec3{.085f, .1f, .05f} : Vec3{.25f, .195f, .12f};
    SackShape shape{.length = .54f, .width = .32f, .height = .15f, .slump = .75f, .around = 18, .along = 14};
    M fabric = kit.weave("sandbag_cloth", cloth, .45f, {}, "", shape), tie = kit.weave("tie", cloth * .7f, .4f, {}, "");
    size_t bags[4];
    for (int k = 0; k < 4; ++k)
        bags[k] = kit.model("Sandbag", part, [&](Frame f) {
            sack(f, seed.child("bag", k), shape, fabric);
            // Tied neck.
            tube(f, {{.255f, 0, .035f}, {.285f, .008f, .034f}, {.315f, .02f, .02f}}, .016f, fabric, 7, 2);
            tube(f, {{.274f, -.019f, .035f}, {.274f, 0, .054f}, {.274f, .019f, .035f}, {.274f, 0, .017f}, {.274f, -.018f, .034f}}, .004f, tie, 5, 2);
        });
    constexpr float course = .118f, stretch = .47f;
    int courses = std::max(2, int(height / course));
    auto put = [&](Vec3 p, float yaw) {
        float turn_ = r.range(-.08f, .08f), jx = r.range(-.02f, .02f), jy = r.range(-.02f, .02f), dz = r.range(-.006f, .006f), tip = r.range(-.05f, .05f), shade = r.range(.72f, 1.16f), warm = r.range(.95f, 1.05f);
        int pick = r.range_int(0, 3);
        bool flip = r.chance(.5f);
        kit.put(bags[pick], at(p + Vec3{jx, jy, dz}) * rz(yaw + turn_ + (flip ? kPi : 0)) * ry(tip), Vec3{shade * warm, shade, shade / warm});
    };
    // Straight run from a to b, bonded in stretchers, with headers every third course. It steps back as it rises.
    auto run = [&](Vec2 a, Vec2 b, Vec2 inward, float gap0, float gap1) {
        Vec2 d = b - a;
        float len = length(d);
        d = d / len;
        float yaw = std::atan2(d.y, d.x);
        for (int c = 0; c < courses; ++c) {
            bool header = c % 3 == 2;
            float step = header ? .29f : stretch, z = c * course - .022f, set = .012f * c;
            int n = std::max(1, int(std::round(len / step)));
            for (int row = 0; row < (header ? 1 : 2); ++row)
                for (int k = 0; k <= n; ++k) {
                    float t = (k + (c % 2 ? 0 : .5f)) * len / n;
                    if (t > len + .01f) continue;
                    if (t > gap0 && t < gap1 && c >= courses - 4 && c < courses - 1) continue; // firing gap
                    if (c == courses - 1 && row && k % 4 == 1) continue;                       // the top course is ragged
                    Vec2 p = a + d * t + inward * (set + (header ? .16f : .3f * row));
                    put({p.x, p.y, z}, yaw + (header ? kHalfPi : 0));
                }
        }
    };
    float hx = length_ / 2;
    if (nest) {
        float depth = 1.7f, mid = length_ / 2;
        run({-hx, .9f}, {hx, .9f}, {0, -1}, mid - .42f, mid + .42f);
        run({-hx + .02f, .55f}, {-hx + .02f, .9f - depth}, {1, 0}, 9, 9);
        run({hx - .02f, .9f - depth}, {hx - .02f, .55f}, {-1, 0}, 9, 9);
        M wood = kit.timber("lintel_wood", {.19f, .13f, .075f});
        for (int k = 0; k < 2; ++k) kit.group("Lintel", lintel).weathered_timber(seed.child("lintel", k), {-.72f, .86f - .24f * k, (courses - 1) * course - .035f}, {.72f, .85f - .24f * k, (courses - 1) * course - .035f}, {.07f, .024f}, wood, false, .004f);
    } else run({-hx, .16f}, {hx, .16f}, {0, -1}, 9, 9);
    for (int k = 0; k < 3; ++k) { // slipped off
        float x = r.range(-hx, hx), yaw = r.range(0, 3);
        put({x, (nest ? 1.38f : .62f) + .08f * k, -.02f}, yaw);
    }
    return kit.finish(18.f * length_ * courses, 4.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("sandbag_bunker_revetment", "object.military", "Sandbag fighting position or straight revetment", generate)
