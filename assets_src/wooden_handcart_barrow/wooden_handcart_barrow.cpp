#include "../jerrycan_water_cluster/wheels.hpp"

namespace {
using namespace goods;

// Two-wheeled plank cart with its shafts towards +X, propped level. Parameters: load (none, sacks or crates),
// length of the deck in metres (1.2 to 2.4).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "wooden_handcart_barrow", "object.commercial", seed, env);
    auto part = kit.part("Handcart", "object.commercial"), run = kit.part("Running gear", "object.commercial"), cargo = kit.part("Load", "object.commercial");
    float length = clampf(in.get_float("length", 1.75f), 1.2f, 2.4f), w = .46f, deck = .62f;
    std::string load = in.get_string("load", "none");
    Rng r(seed.child("cart"));
    M wood = kit.timber("deck_wood", {.2f, .135f, .078f}), painted = kit.timber("painted_board", Vec3{.05f, .14f, .17f} * r.range(.8f, 1.3f), .3f, .5f), steel = kit.steel("axle_steel", .6f), rubber = kit.rubber("cart_tyre", .29f, .13f, .3f), rim = kit.enamel("rim", {.36f, .34f, .28f}, .4f, .42f);
    Frame f = kit.group("Deck", part);
    for (float s : {-1.f, 1.f}) { // rails run on into the shafts
        f.weathered_timber(seed.child("shaft", s > 0), {-length / 2, s * .36f, deck}, {length / 2 + .78f, s * .3f, deck + .1f}, {.034f, .045f}, wood, false, .012f);
        bar(f, {length / 2 + .5f, s * .318f, deck + .07f}, {length / 2 + .78f, s * .3f, deck + .1f}, .026f, wood, 10);
    }
    bar(f, {length / 2 + .7f, -.32f, deck + .09f}, {length / 2 + .7f, .32f, deck + .09f}, .019f, steel, 10);
    int planks = int(length / .15f);
    for (int k = 0; k < planks; ++k) {
        float x = -length / 2 + (k + .5f) * length / planks, a = r.range(-.015f, .02f), b = r.range(-.015f, .02f), dz = r.range(0, .004f);
        board(f, seed.child("plank", k), {x, -w - a, deck + .058f + dz}, {x, w + b, deck + .058f + dz}, length / planks - r.range(.004f, .014f), .024f, wood);
    }
    // Low sides on stakes.
    for (float s : {-1.f, 1.f}) {
        for (int k = 0; k < 2; ++k) board(f, seed.child("side", 2 * k + (s > 0)), {-length / 2 - .01f, s * (w - .015f), deck + .15f + .13f * k}, {length / 2, s * (w - .015f), deck + .15f + .13f * k}, .02f, .115f, k ? painted : wood);
        for (float x : {-.42f, 0.f, .42f}) f.box({x * length, s * (w + .012f), deck + .13f}, {.045f, .035f, .33f}, wood, .003f, x);
    }
    for (int k = 0; k < 2; ++k) board(f, seed.child("tail", k), {-length / 2 - .012f, -w + .02f, deck + .15f + .13f * k}, {-length / 2 - .012f, w - .02f, deck + .15f + .13f * k}, .02f, .115f, k ? painted : wood);
    // Car wheels on a welded axle.
    Frame g = kit.group("Running gear", run);
    float x = -.1f * length, R = .29f, hub = R - .004f;
    bar(g, {x, -.6f, hub}, {x, .6f, hub}, .022f, steel, 12);
    for (float s : {-1.f, 1.f}) {
        Frame q = g.local(at(x, s * .53f, hub) * rx(-s * kHalfPi) * rz(r.range(0, 6)) * at(0, 0, -.065f));
        tyre(q, R, .13f, rubber, 44, {s, 0});
        turn(q, {{.19f, .02f}, {.186f, .012f}, {.172f, .02f}, {.165f, .05f}, {.12f, .062f}, {.105f, .085f}, {.05f, .09f}, {.045f, .075f}, {0, .075f}}, rim, {.sides = 30, .uv = {s, kRaised}, .crease = .6f});
        turn(q, {{0, .035f}, {.165f, .035f}, {.18f, .11f}, {.19f, .118f}}, rim, {.sides = 30, .uv = {s, kRaised}, .crease = .6f});
        for (int k = 0; k < 5; ++k) bar(q, {.075f * std::cos(k * 1.2566f), .075f * std::sin(k * 1.2566f), .085f}, {.075f * std::cos(k * 1.2566f), .075f * std::sin(k * 1.2566f), .1f}, .009f, steel, 6);
        f.box({x, s * .36f, .5f * (hub + deck)}, {.06f, .07f, deck - hub}, wood, .004f, .3f * s);
        for (float d : {-1.f, 1.f}) f.beam({x + d * .24f, s * .36f, deck - .03f}, {x + d * .02f, s * .36f, hub + .02f}, .02f, .03f, steel);
    }
    // Prop legs hold the deck level while it is parked.
    for (float s : {-1.f, 1.f}) f.weathered_timber(seed.child("leg", s > 0), {length / 2 - .1f, s * .345f, deck}, {length / 2 - .02f, s * .37f, -.02f}, {.024f, .026f}, wood, false, .006f);

    float floor = deck + .072f;
    if (load == "sacks") {
        SackShape shape{.length = .78f, .width = .44f, .height = .19f, .slump = .5f};
        M weave = kit.weave("sack", {.5f, .48f, .42f}, .6f, {.28f, .03f, .02f}, "MAIZE", shape);
        size_t bag[2];
        for (int k = 0; k < 2; ++k) bag[k] = kit.model("Sack", cargo, [&](Frame q) { sack(q, seed.child("sack", k), shape, weave); });
        for (int layer = 0, k = 0; layer < 3; ++layer)
            for (float px : {-.27f, .27f}) {
                float yaw = r.range(-.12f, .12f), fade = r.range(.85f, 1.05f), dy = r.range(-.03f, .03f);
                kit.put(bag[k % 2], at(px * length * .82f, dy, floor + .165f * layer) * rz(kHalfPi + yaw + (k % 3 ? 0 : kPi)), Vec3(fade));
                ++k;
            }
    } else if (load == "crates") {
        size_t crate = kit.model("Crate", cargo, [&](Frame q) { slat_crate(q, seed.child("crate"), {.5f, .34f, .27f}, wood); });
        for (int k = 0; k < 5; ++k) kit.put(crate, at((k % 3 - 1) * .52f, k < 3 ? .2f : .18f, floor + (k < 3 ? 0 : .285f)) * rz(r.range(-.06f, .06f)));
        for (int k = 0; k < 3; ++k) kit.put(crate, at((k - 1) * .52f, -.2f, floor) * rz(r.range(-.06f, .06f)));
    }
    return kit.finish(95, 4.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("wooden_handcart_barrow", "object.commercial", "Two-wheeled plank handcart on car tyres, empty or loaded", generate)
