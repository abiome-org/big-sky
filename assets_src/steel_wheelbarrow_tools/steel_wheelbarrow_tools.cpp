#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Builder's wheelbarrow facing +X with a shovel and pick, and a mortar pan with a trowel beside it.
// Parameters: load (none, sand or bricks), tools (0 omits the loose tools).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "steel_wheelbarrow_tools", "object.industrial", seed, env);
    auto part = kit.part("Wheelbarrow", "object.industrial"), tool = kit.part("Tools", "object.industrial");
    Rng r(seed.child("barrow"));
    std::string load = in.get_string("load", r.chance(.5f) ? "sand" : "none");
    constexpr Vec3 paints[]{{.03f, .13f, .07f}, {.28f, .022f, .016f}, {.025f, .08f, .22f}, {.45f, .24f, .02f}};
    M paint = kit.enamel("tray_enamel", paints[r.range_int(0, 3)], .3f, .5f), tubework = kit.steel("frame_tube", .5f), rubber = kit.rubber("barrow_tyre", .185f, .09f, .3f), grip = kit.plastic("grips", {.02f, .02f, .02f}, .04f, .5f), wood = kit.timber("tool_handle", {.3f, .2f, .115f}), blade = kit.steel("blade", .4f);
    Frame f = kit.group("Wheelbarrow", part);
    // Pressed tray, deeper at the wheel.
    auto tray = [](float grow, float lift) {
        return std::vector<Ring>{{0, 0, .36f + lift, 0, .08f}, {.27f + grow, .19f + grow, .36f + lift, .09f, .08f}, {.31f + grow, .22f + grow, .385f + lift, .1f, .09f}, {.44f + grow, .32f + grow, .64f, .13f, .1f}};
    };
    auto slope = [](Vec3 p) { return Vec3{p.x, p.y, p.z + .09f * (p.x - .08f) * smoothstep(.36f, .64f, p.z) - .05f * (p.x - .1f)}; };
    loft(f, tray(0, 0), paint, {.sides = 32, .uv = {0, kRaised}, .crease = 1.2f, .warp = slope});
    auto lining = tray(-.004f, .004f);
    std::reverse(lining.begin(), lining.end());
    float s = kit.salt("lining");
    M inner = kit.skin("mortar_lining", B::DarkPaintedWood, {.2f, .15f, .11f}, .2f, .9f, [s](Vec2 p) {
        float crust = smoothstep(-.05f, .2f, cloud(p, 7, s)), fine = noise(p, 120, 120, s + 1);
        return Skin{lerp(Vec3{.13f, .06f, .035f} * (1 + .5f * cloud(p, 16, s + 2)), Vec3{.27f, .255f, .225f} * (1 + .2f * fine), crust), .25f, .92f, 0, {.25f * fine, .25f * noise(p, 110, 110, s + 3)}};
    });
    loft(f, lining, inner, {.sides = 32, .uv = {0, kRaised}, .crease = 1.2f, .warp = slope});
    std::vector<Vec3> rim;
    for (int k = 0; k <= 40; ++k) {
        float a = kTwoPi * k / 40, c = std::cos(a), q = std::sin(a);
        Vec3 p{.1f + .443f * std::copysign(safe_pow(std::abs(c), .55f), c), .323f * std::copysign(safe_pow(std::abs(q), .55f), q), .64f};
        rim.push_back(slope(p));
    }
    tube(f, rim, .008f, paint, 7, 1);
    for (float w : {-1.f, 1.f}) {
        // One tube runs from grip to axle, and a second bends into the leg.
        tube(f, {{-.86f, w * .3f, .6f}, {-.6f, w * .29f, .5f}, {-.2f, w * .2f, .36f}, {.25f, w * .14f, .3f}, {.62f, w * .09f, .2f}, {.7f, w * .085f, .185f}}, .0155f, tubework, 9, 4);
        bar(f, {-.88f, w * .302f, .608f}, {-.74f, w * .296f, .553f}, .021f, grip, 12);
        tube(f, {{-.05f, w * .17f, .35f}, {-.2f, w * .2f, .3f}, {-.24f, w * .23f, .06f}, {-.26f, w * .235f, -.006f}, {-.36f, w * .235f, -.008f}, {-.4f, w * .23f, .06f}, {-.42f, w * .235f, .42f}}, .0125f, tubework, 9, 4);
        bar(f, {.62f, w * .09f, .2f}, {.42f, w * .16f, .46f}, .009f, tubework, 8);
    }
    bar(f, {-.31f, -.23f, .16f}, {-.31f, .23f, .16f}, .009f, tubework, 8);
    Frame g = f.local(at(.7f, .045f, .183f) * rx(kHalfPi));
    tyre(g, .185f, .09f, rubber, 34);
    turn(g, {{0, .02f}, {.05f, .02f}, {.1f, .035f}, {.12f, .012f}, {.125f, .078f}, {.1f, .055f}, {.05f, .07f}, {0, .07f}}, paint, {.sides = 24, .uv = {0, kRaised}});
    bar(f, {.7f, -.1f, .183f}, {.7f, .1f, .183f}, .01f, tubework, 8);

    if (load == "sand") {
        M sand = kit.skin("sand", B::SierraSoil, {.32f, .235f, .14f}, .4f, .95f, [s](Vec2 p) { return Skin{Vec3{.235f, .162f, .09f} * (1 + .25f * cloud(p, 9, s + 5) + .12f * noise(p, 400, 400, s + 6)), .4f, .95f, 0, {.3f * cloud(p, 30, s + 7), .3f * cloud(p, 30, s + 8)}}; });
        f.add(sheet(22, 18, sand, part, {.86f, .62f}, {}, [&](float u, float v) {
            Vec2 e{2 * u - 1, 2 * v - 1}, q{e.x * std::sqrt(1 - .4f * e.y * e.y), e.y * std::sqrt(1 - .4f * e.x * e.x)};
            float d = std::max(std::abs(e.x), std::abs(e.y));
            return slope({.1f + .405f * q.x, .283f * q.y, .6f + .15f * (1 - d * d) + .015f * gradient_noise({4 * u, 4 * v, s})});
        }));
    } else if (load == "bricks") {
        M clay = kit.skin("brick", B::DarkInterior, {.185f, .053f, .026f}, .3f, .93f, [s](Vec2 p) { return Skin{Vec3{.185f, .053f, .026f} * (1 + .5f * cloud(p, 12, s + 9)), .3f, .93f, 0, {.3f * noise(p, 200, 200, s + 10), 0}}; });
        size_t brick = kit.model("Brick", part, [&](Frame q) { block(q, {.215f, .1025f, .065f}, .004f, clay, {.sides = 4, .uv = {0, kRaised}}); });
        for (int k = 0; k < 16; ++k) {
            float x = .1f + (k % 3 - 1) * .2f + r.range(-.03f, .03f), y = ((k / 3) % 3 - 1) * .13f + r.range(-.02f, .02f), z = .42f + .068f * (k / 6), yaw = r.range(-.4f, .4f), tip = r.range(-.18f, .18f), shade = r.range(.7f, 1.2f);
            kit.put(brick, at(x, y, z) * rz(yaw) * ry(tip), Vec3(shade));
        }
    }
    auto shovel = [&](Frame q) { // blade at the origin, handle along +Z
        q.add(sheet(8, 8, blade, tool, {.24f, .3f}, {0, kRaised}, [](float u, float v) {
            float x = 2 * u - 1, w = .12f * (v < .4f ? safe_pow(1 - sqr(1 - v / .4f), .5f) : 1);
            return Vec3{x * w, .035f * x * x + .02f * v, .3f * v};
        }));
        bar(q, {0, .02f, .26f}, {0, .012f, .5f}, .019f, blade, 10);
        bar(q, {0, .012f, .45f}, {0, 0, 1.36f}, .0165f, wood, 10);
        bar(q, {-.06f, 0, 1.37f}, {.06f, 0, 1.37f}, .015f, wood, 9);
    };
    // The shovel lies across the tray.
    shovel(kit.group("Shovel", tool).local(along({.52f, .1f, .73f}, {-.5f, -.16f, .66f}) * rz(kHalfPi)));
    if (in.get_float("tools", 1) > .5f) {
        Frame t = kit.group("Loose tools", tool);
        // Pick on the ground.
        Vec3 a{-.35f, .62f, .018f}, b{.5f, .74f, .045f};
        bar(t, a, b, .018f, wood, 10, 0, 1.12f);
        Vec3 side = normalize(cross(b - a, Z)), head = lerp(a, b, .96f);
        tube(t, {head - side * .27f - Z * .03f + (a - b) * .05f, head - side * .13f + (b - a) * .015f, head, head + side * .13f + (b - a) * .015f, head + side * .25f - Z * .03f + (a - b) * .05f}, .0135f, blade, 7, 3);
        turn(t.local(along(head - normalize(b - a) * .035f, head)), {{.024f, 0}, {.03f, .01f}, {.03f, .06f}, {.022f, .07f}, {0, .07f}}, blade, {.sides = 10, .uv = {0, kRaised}});
        // Mortar pan with a trowel standing in it.
        M cement = kit.concrete("wet_mortar", {.19f, .182f, .165f}, .55f);
        Frame pan = t.offset(-.55f, .72f, -.006f);
        basin(pan, .25f, .11f, inner);
        turn(pan, {{.215f, .06f}, {.15f, .075f}, {.06f, .1f}, {0, .105f}}, cement, {.sides = 22, .crease = 2, .warp = [](Vec3 p) { return p + Vec3{0, 0, .02f * gradient_noise(p * 14)}; }});
        pan.poly(std::vector<Vec3>{{.02f, .02f, .16f}, {.09f, -.03f, .1f}, {.1f, .06f, .1f}}, blade);
        pan.poly(std::vector<Vec3>{{.1f, .06f, .099f}, {.09f, -.03f, .099f}, {.02f, .02f, .159f}}, blade);
        tube(pan, {{.05f, .017f, .135f}, {.01f, .02f, .2f}, {-.02f, .02f, .205f}}, .005f, blade, 6, 3);
        bar(pan, {-.01f, .02f, .204f}, {-.12f, .02f, .235f}, .012f, wood, 9);
    }
    return kit.finish(26, 2.8f);
}
} // namespace

SIERRA_DEFINE_ASSET("steel_wheelbarrow_tools", "object.industrial", "Builder's wheelbarrow with shovel, pick and mortar pan", generate)
