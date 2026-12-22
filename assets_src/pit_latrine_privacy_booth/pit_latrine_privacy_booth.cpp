#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Single latrine cubicle facing +Y with its vent pipe behind, and a tippy-tap for washing hands.
// Parameters: walls (sheet, plank or tarp), color, open (how far the door stands open, 0 to 1), tap (0 omits it).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "pit_latrine_privacy_booth", "utility.water", seed, env);
    auto part = kit.part("Latrine", "utility.structure"), wash = kit.part("Handwashing", "utility.water");
    Rng r(seed.child("booth"));
    constexpr const char* styles[]{"sheet", "plank", "tarp"};
    std::string style = in.get_string("walls", styles[r.range_int(0, 2)]), color = in.get_string("color", "");
    float open = clampf(in.get_float("open", r.range(.08f, .6f)), 0, 1);
    constexpr float w = .6f, d = .64f, low = 1.96f, high = 2.22f, floor = .1f;
    Vec3 tint = color == "blue" ? Vec3{.02f, .1f, .3f} : color == "green" ? Vec3{.03f, .13f, .06f} : color == "white" ? Vec3{.5f, .5f, .47f} : style == "tarp" ? Vec3{.02f, .11f, .36f} : Vec3{.3f, .3f, .29f};
    M wood = kit.timber("frame_wood", {.24f, .165f, .095f}), steel = kit.steel("hardware", .5f), slab = kit.concrete("slab", {.21f, .2f, .175f}, .15f), pvc = kit.plastic("vent_pipe", {.42f, .42f, .4f}, .5f, .45f);
    M zinc = color.empty() || style != "sheet" ? kit.steel("sheet_metal", .34f) : kit.enamel("painted_sheet", tint, .4f, .42f);
    M boards = kit.timber("wall_boards", {.21f, .145f, .085f});
    float s = kit.salt("tarp");
    M tarp = kit.skin("tarpaulin", B::DarkInterior, tint, .5f, .45f, [=, wear = kit.wear](Vec2 p) {
        float weave = std::sin(p.x * 1250) * std::sin(p.y * 1250), broad = cloud(p, 2, s), fold = noise(p, 1.6f, 6, s + 1), dirt = saturate(.7f * std::exp(-std::max(0.f, p.y) / .25f) + .3f * wear * (.6f + broad));
        return Skin{lerp(tint * (1 + .1f * weave + .22f * broad), {.16f, .118f, .076f}, dirt), .45f, .45f + .3f * dirt, 0, {.12f * fold, .4f * fold + .05f * weave}};
    });
    Frame f = kit.group("Booth", part);
    f.box({0, 0, floor / 2 - .02f}, {2 * w + .16f, 2 * d + .16f, floor + .04f}, slab, .012f);
    f.box({0, d + .21f, .02f}, {.62f, .28f, .08f}, slab, .01f);
    for (float x : {-w, w}) {
        f.weathered_timber(seed.child("back post", x > 0), {x, -d, -.03f}, {x, -d, low}, {.03f, .03f}, wood, false, .006f);
        f.weathered_timber(seed.child("front post", x > 0), {x, d, -.03f}, {x, d, high}, {.03f, .03f}, wood, false, .006f);
        f.beam({x, -d, low - .03f}, {x, d, high - .03f}, .05f, .05f, wood);
        f.beam({x, -d, 1.05f}, {x, d, 1.05f}, .045f, .035f, wood);
    }
    for (float z : {.18f, 1.05f, low - .04f}) f.beam({-w, -d, z}, {w, -d, z}, .045f, .04f, wood);
    f.beam({-w, d, high - .05f}, {w, d, high - .05f}, .05f, .05f, wood);
    // A wall of width `wide` standing on z = 0 of the frame with its outer face to +Y. `top(t)` is its height.
    auto wall = [&](Frame q, Seed key, float wide, auto top) {
        Rng k(key);
        if (style == "plank") {
            int n = int(std::round(wide / .115f));
            for (int i = 0; i < n; ++i) {
                float x = lerpf(-wide / 2, wide / 2, (i + .5f) / n), gap = k.range(.002f, .009f), short_ = k.range(0, .03f), tilt = k.range(-.004f, .004f);
                board(q, key.child("plank", i), {x - tilt, 0, k.range(0, .02f)}, {x + tilt, 0, top(x / wide + .5f) - short_}, wide / n - gap, .018f, boards, Y);
            }
        } else {
            bool cloth_ = style == "tarp";
            Vec3 o = k.unit_sphere() * 7;
            int n = cloth_ ? 16 : int(wide / .0126f);
            Mesh m = sheet(n, cloth_ ? 14 : 5, cloth_ ? tarp : zinc, q.part, {wide, 2}, {o.x, 0}, [&](float u, float v) {
                float x = wide * (.5f - u), z = v * top(.5f + x / wide), y = cloth_ ? .035f * gradient_noise({u * 3, v * 2.2f, o.y}) + .012f * std::sin(9 * u + o.x) * (1 - v) : .008f * std::sin(kTwoPi * x / .076f) + .01f * gradient_noise({2 * u, 3 * v, o.y});
                return Vec3{x, y, z};
            });
            m.double_sided = true;
            q.add(m);
            if (!cloth_)
                for (float z : {.1f, .95f, 1.8f})
                    for (float x = -wide / 2 + .06f; x < wide / 2; x += .23f) turn(q.local(at(x, .009f, z) * rx(-kHalfPi)), {{.009f, 0}, {.007f, .003f}, {0, .004f}}, steel, {.sides = 7, .uv = {x, kRaised}});
        }
    };
    float base = floor + .02f;
    wall(f.local(at(0, -d - .035f, base) * rz(kPi)), seed.child("back"), 2 * w + .06f, [&](float) { return low - base; });
    for (float side : {-1.f, 1.f}) // `t` runs along the wall's own x, which points to the front on one side only
        wall(f.local(at(side * (w + .035f), 0, base) * rz(-side * kHalfPi)), seed.child("side", side > 0), 2 * d + .04f, [&](float t) { return lerpf(low, high, side > 0 ? 1 - t : t) - base - .02f; });
    // Door hung on the -X post, with a ledge, a brace and a wooden turn-button.
    Frame door = f.local(at(-w + .04f, d + .035f, base + .03f) * rz(1.75f * open));
    constexpr float leaf = 2 * w - .08f, tall = 1.94f;
    wall(door.offset(leaf / 2, .012f, 0), seed.child("door"), leaf, [&](float) { return tall; });
    for (float z : {.14f, tall - .16f}) door.beam({0, -.016f, z}, {leaf, -.016f, z}, .025f, .08f, wood);
    door.beam({.03f, -.018f, .2f}, {leaf - .04f, -.018f, tall - .22f}, .022f, .07f, wood);
    for (float x : {.02f, leaf - .02f}) door.beam({x, -.016f, .02f}, {x, -.016f, tall - .02f}, .045f, .03f, wood);
    for (float z : {.14f, tall - .16f}) door.box({.06f, .03f, z}, {.2f, .006f, .035f}, steel, .001f);
    tube(door, {{leaf - .07f, .025f, .92f}, {leaf - .07f, .06f, .94f}, {leaf - .07f, .06f, 1.05f}, {leaf - .07f, .025f, 1.07f}}, .006f, steel, 7, 3);
    // Roof sheets fall to the back.
    float pitch = std::atan2(high - low, 2 * d), run = std::hypot(high - low, 2 * d) + .34f;
    M roof = kit.steel("roof_sheet", .48f);
    Frame rf = f.local(at(0, 0, .5f * (low + high) + .035f) * rx(pitch));
    for (float side : {1.f, -1.f})
        rf.add(sheet(112, 4, roof, part, {2 * w + .34f, run}, {side, 0}, [&](float u, float v) {
            float x = side * (2 * w + .34f) * (u - .5f);
            return Vec3{x, run * (v - .5f), .009f * std::sin(kTwoPi * x / .076f) + .006f * gradient_noise({3 * u, 2 * v, s}) + .0008f * side};
        }));
    // Vent behind, with a fly screen cowl.
    bar(f, {w * .45f, -d - .12f, -.02f}, {w * .45f, -d - .12f, 2.75f}, .055f, pvc, 16);
    turn(f.offset(w * .45f, -d - .12f, 2.73f), {{.055f, 0}, {.066f, .01f}, {.066f, .05f}, {.0f, .06f}}, pvc, {.sides = 16, .uv = {0, kRaised}});
    for (float z : {1.1f, 1.9f}) f.box({w * .45f, -d - .09f, z}, {.13f, .1f, .022f}, steel, .002f);

    if (in.get_float("tap", 1) > .5f) {
        // Tippy-tap: a can hung between forked sticks, tilted by a foot stick on a cord.
        Frame t = kit.group("Tippy-tap", wash).offset(w + .62f, d - .1f, 0);
        M stick = kit.timber("stick", {.16f, .105f, .06f}), can = kit.plastic("tap_can", {.5f, .33f, .025f}, .6f), cap = kit.plastic("tap_cap", {.3f, .015f, .012f}, .5f), cord = kit.plastic("cord", {.35f, .32f, .25f}, .5f, .7f);
        for (float s_ : {-1.f, 1.f}) {
            bar(t, {s_ * .34f, 0, -.06f}, {s_ * .32f, .01f, 1.05f}, .018f, stick, 8, 0, .8f);
            bar(t, {s_ * .322f, .01f, .98f}, {s_ * .37f, .02f, 1.14f}, .011f, stick, 7, 0, .7f);
        }
        bar(t, {-.44f, .005f, 1.06f}, {.43f, .012f, 1.055f}, .014f, stick, 8);
        // A five litre can is the twenty litre one at 0.62 scale.
        Frame q = t.local(at(0, .02f, .72f) * rz(kHalfPi) * ry(.12f) * Mat4::scale(Vec3(.62f)));
        jerrycan(q, seed.child("tap can"), can);
        jerrycan_cap(q, cap, can);
        tube(t, {{0, .01f, 1.07f}, {.004f, .02f, 1.02f}, {0, .02f, .965f}}, .003f, cord, 5, 2);
        tube(t, {{.0f, .1f, .955f}, {.01f, .22f, .6f}, {.0f, .3f, .1f}}, .0025f, cord, 5, 2);
        bar(t, {.0f, .02f, .0f}, {.0f, .42f, .13f}, .011f, stick, 7);
        tube(t, {{-.3f, .01f, 1.05f}, {-.29f, .025f, .85f}, {-.29f, .02f, .8f}}, .002f, cord, 5, 2);
        block(t.offset(-.29f, .02f, .74f), {.055f, .03f, .07f}, .01f, kit.plastic("soap", {.4f, .5f, .3f}, .6f, .5f), {.sides = 10, .uv = {0, kRaised}});
    }
    return kit.finish(240, 4.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("pit_latrine_privacy_booth", "utility.water", "Latrine cubicle in sheet, plank or tarpaulin with a tippy-tap", generate)
