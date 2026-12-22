#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Ribbed polyethylene tank on an angle-iron or timber tower. Parameters: height of the deck in metres (1 to 6),
// volume in litres (500 to 5000), style (steel or timber), color (black, blue, green or white).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "elevated_water_tank_stand", "utility.water_tank", seed, env);
    auto tower = kit.part("Tower", "utility.support"), tank = kit.part("Tank", "utility.water_tank"), pipe = kit.part("Pipework", "utility.water_pipe"), foot = kit.part("Footings", "utility.support");
    float deck = clampf(in.get_float("height", 2.6f), 1, 6), volume = clampf(in.get_float("volume", 1500), 500, 5000);
    bool timber = in.get_string("style", "steel") == "timber";
    std::string color = in.get_string("color", "black");
    Rng r(seed.child("tower"));
    float radius = .56f * std::cbrt(volume / 1500) + .02f, height = volume / 1000 / (kPi * radius * radius), half = radius * .86f;
    M steel = kit.enamel("tower_paint", {.13f, .14f, .13f}, .16f, .42f), wood = kit.timber("tower_timber", {.18f, .125f, .075f}), concrete = kit.concrete("footing"), zinc = kit.steel("pipe", .22f);
    M poly = kit.plastic("tank_shell", color == "blue" ? Vec3{.025f, .1f, .3f} : color == "green" ? Vec3{.03f, .11f, .06f} : color == "white" ? Vec3{.5f, .5f, .46f} : Vec3{.026f, .027f, .03f}, color == "black" ? .04f : .45f, .45f, .35f);
    M joint = timber ? wood : steel;

    Frame t = kit.group("Tower", tower), f = kit.group("Footings", foot);
    float splay = .07f * deck;
    auto leg = [&](float x, float y, float z) { return Vec3{x * (half + splay * (1 - z / deck)), y * (half + splay * (1 - z / deck)), z}; };
    int tiers = std::max(1, int(std::lround(deck / 1.35f)));
    // Rolled angle: two thin flanges, drawn as crossed flats.
    auto angle = [&](Vec3 a, Vec3 b, float size, Vec3 up) {
        if (timber) return t.weathered_timber(seed.child("spar", uint64_t(std::abs(a.x * 97 + a.z * 31 + b.y * 13) * 100)), a, b, Vec2(size * .75f), wood, false, .008f);
        Vec3 u = normalize(b - a), side = normalize(cross(up, u)), top = cross(u, side);
        t.beam(a, b, size, .006f, joint, top, .001f);
        t.beam(a + side * (size / 2 - .003f) + top * (size / 2), b + side * (size / 2 - .003f) + top * (size / 2), .006f, size, joint, top, .001f);
    };
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f}) {
            Vec3 base = leg(x, y, 0);
            block(f.offset(base.x, base.y, -.3f), {.34f, .34f, .37f}, .02f, concrete, {.sides = 8, .uv = {x + 3 * y, 0}});
            angle(leg(x, y, .03f), leg(x, y, deck), timber ? .09f : .06f, {x, y, 0});
        }
    for (int k = 0; k < tiers; ++k) {
        float lo = deck * k / tiers + .12f, hi = deck * (k + 1) / tiers - .06f;
        for (int side = 0; side < 4; ++side) {
            float a = kHalfPi * side + kPi / 4, b = a + kHalfPi;
            auto corner = [&](float th, float z) { return leg(std::copysign(1.f, std::cos(th)), std::copysign(1.f, std::sin(th)), z); };
            angle(corner(a, hi), corner(b, hi), timber ? .06f : .045f, Z);
            angle(corner(a, lo), corner(b, hi - .05f), timber ? .05f : .036f, Z);
            if (!timber) angle(corner(b, lo), corner(a, hi - .05f), .036f, Z);
        }
    }
    // Deck of planks on two bearers.
    float edge = radius + .1f;
    for (float y : {-half, half}) t.beam({-edge, y, deck + .03f}, {edge, y, deck + .03f}, .06f, .08f, joint, Z, .003f);
    int planks = int(2 * edge / .165f);
    for (int k = 0; k < planks; ++k) {
        float x = -edge + (k + .5f) * 2 * edge / planks, over = r.range(0, .05f), over2 = r.range(0, .05f);
        board(t, seed.child("deck", k), {x, -edge - over, deck + .09f}, {x, edge + over2, deck + .09f}, .148f, .038f, wood);
    }

    // Moulded shell: hoops, a domed shoulder and a screw lid.
    float z0 = deck + .109f;
    std::vector<Ring> shell{disc(0, 0), disc(radius - .03f, 0), disc(radius - .008f, .012f), disc(radius, .04f)};
    int hoops = std::max(4, int(height / .17f));
    for (int k = 0; k < hoops; ++k) {
        float z = .06f + (height - .08f) * k / hoops, p = (height - .08f) / hoops;
        for (Vec2 q : {Vec2{0, .1f}, Vec2{-.016f, .24f}, Vec2{-.016f, .42f}, Vec2{0, .56f}, Vec2{.002f, .8f}}) shell.push_back(disc(radius + q.x, z + q.y * p));
    }
    for (int k = 1; k <= 7; ++k) {
        float a = kHalfPi * k / 7;
        shell.push_back(disc(lerpf(.2f, radius, std::cos(a)), height + .24f * radius * std::sin(a)));
    }
    Frame s = kit.group("Tank", tank).offset(0, 0, z0);
    loft(s, shell, poly, {.sides = 48, .uv = {r.range(0, 20), kRaised}, .crease = 1.1f});
    float crown = height + .24f * radius;
    turn(s, {{.215f, crown - .012f}, {.215f, crown + .03f}, {.205f, crown + .042f}, {.1f, crown + .05f}, {0, crown + .052f}}, poly, {.sides = 28, .uv = {4, kRaised}});
    for (int k = 0; k < 8; ++k) s.local(rz(kTwoPi * k / 8)).box({.217f, 0, crown + .012f}, {.012f, .03f, .034f}, poly, .003f);
    Frame g = kit.group("Pipework", pipe);
    float px = radius * .55f, py = -std::sqrt(radius * radius - px * px);
    tube(g, {{px, py + .02f, z0 + .08f}, {px, py - .12f, z0 + .08f}, {px, py - .16f, z0 + .03f}, {px, py - .16f, z0 - .4f}, {px, py - .16f, .75f}, {px, py - .14f, .4f}, {px, py - .14f, -.08f}}, .0165f, zinc, 10, 4);
    turn(g.offset(px, py - .06f, z0 + .08f).local(rx(kHalfPi)), {{.0f, -.028f}, {.026f, -.028f}, {.028f, 0}, {.026f, .028f}, {0, .028f}}, zinc, {.sides = 12});
    g.box({px, py - .06f, z0 + .125f}, {.012f, .09f, .008f}, kit.enamel("valve_red", {.35f, .03f, .02f}, .35f, .15f), .002f);
    tube(g, {{px, py - .155f, .62f}, {px, py - .27f, .62f}, {px, py - .3f, .59f}, {px, py - .3f, .54f}}, .012f, zinc, 8, 4);
    tube(g, {{-px, py + .02f, z0 + height - .06f}, {-px, py - .08f, z0 + height - .06f}, {-px, py - .1f, z0 + height - .12f}, {-px, py - .1f, z0 - .1f}}, .013f, zinc, 8, 4);
    // Ladder on the +X face.
    Vec3 foot_x = leg(1, 0, 0), head_x = leg(1, 0, deck);
    for (float y : {-.17f, .17f}) bar(t, {foot_x.x + .2f, y, -.05f}, {head_x.x + .13f, y, deck + .75f}, .013f, steel, 8);
    for (float z = .3f; z < deck + .1f; z += .29f) {
        float x = lerpf(foot_x.x + .2f, head_x.x + .13f, (z + .05f) / (deck + .8f));
        bar(t, {x, -.17f, z}, {x, .17f, z}, .009f, steel, 7);
    }
    return kit.finish(260 + volume, 6.5f);
}
} // namespace

SIERRA_DEFINE_ASSET("elevated_water_tank_stand", "utility.water_tank", "Polyethylene water tank on a braced tower with ladder and pipes", generate)
