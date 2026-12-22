#include "../jerrycan_water_cluster/wheels.hpp"

namespace {
using namespace goods;

// 125 cc commuter motorcycle along X with its front wheel at +X, resting on the side stand towards +Y.
// Parameters: color (red, black, blue, green or white), load (1 straps crates to the rack).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "commuter_motorcycle_parked", "vehicle.two_wheeler", seed, env);
    auto part = kit.part("Motorcycle", "vehicle.two_wheeler"), lamp = kit.part("Lamps", "vehicle.glass"), cargo = kit.part("Load", "object.commercial");
    Rng r(seed.child("motorcycle"));
    std::string color = in.get_string("color", "");
    constexpr std::pair<std::string_view, Vec3> paints[]{{"red", {.22f, .01f, .008f}}, {"black", {.012f, .012f, .013f}}, {"blue", {.012f, .045f, .2f}}, {"green", {.012f, .085f, .03f}}, {"white", {.46f, .46f, .43f}}};
    int hue = r.range_int(0, 4);
    for (int k = 0; k < 5; ++k)
        if (paints[k].first == color) hue = k;
    M paint = kit.enamel("tank_paint", paints[hue].second, .2f, .06f, .16f), frame_paint = kit.enamel("frame_paint", {.014f, .014f, .015f}, .03f, .22f, .35f), chrome = kit.steel("chrome", .14f, {.5f, .5f, .5f});
    M alloy = kit.steel("cast_alloy", .06f, {.3f, .3f, .295f}), rubber = kit.rubber("tyre", .3f, .08f, .12f), dark = kit.plastic("black_plastic", {.02f, .02f, .021f}, .04f, .5f, .6f), vinyl = kit.plastic("seat_vinyl", {.017f, .016f, .016f}, .05f, .42f, .8f);
    M glass = kit.plain("headlamp", B::GalvanizedSteel, {.62f, .63f, .62f}, .6f, .08f), red = kit.plastic("tail_lamp", {.3f, .008f, .006f}, .4f, .15f, .3f), amber = kit.plastic("indicator", {.5f, .15f, .01f}, .5f, .2f, .3f);
    Mat4 pose = at(0, 0, -.006f) * rx(-.17f);
    Frame f = kit.group("Chassis", part).local(pose);
    CurveSet& wires = kit.strands("Spokes and cables", part, chrome);
    const float R = .3f, steer = .38f;
    const Vec3 rear{-.6f, 0, R}, front{.68f, 0, R}, stem{.43f, 0, .82f}, crown{.475f, 0, .7f};
    Vec3 axis = normalize(stem - crown);
    Frame g = kit.group("Steering", part).local(pose * at(crown) * Mat4::rotation_axis(axis, steer) * at(-crown));

    WheelSpec rear_wheel{.radius = R, .tyre = .042f, .rim = .024f, .hub = .045f, .hub_width = .13f, .spokes = 36, .spoke_radius = .0018f, .dish = .05f}, front_wheel = rear_wheel;
    front_wheel.tyre = .037f;
    spoked_wheel(f.offset(rear.x, 0, rear.z), wires, rear_wheel, rubber, chrome, alloy);
    spoked_wheel(g.offset(front.x, 0, front.z), wires, front_wheel, rubber, chrome, alloy);

    // Telescopic fork with gaiters, bars, lamp and instruments.
    for (float s : {-1.f, 1.f}) {
        Vec3 off = Y * (s * .085f), low = front + off, high = crown + off;
        bar(g, low, lerp(low, high, .5f), .021f, alloy, 12);
        turn(g.local(along(lerp(low, high, .5f), high)), {{.022f, 0}, {.027f, .015f}, {.02f, .03f}, {.027f, .045f}, {.02f, .06f}, {.026f, .075f}, {.02f, .09f}, {.026f, .105f}, {.018f, .12f}, {.016f, .22f}}, dark, {.sides = 14, .uv = {0, kRaised}, .crease = 2});
        bar(g, lerp(low, high, .85f), high + axis * .13f, .016f, chrome, 10);
        tube(g, {stem + axis * .06f + Y * (s * .03f), stem + axis * .1f + Vec3{-.01f, s * .11f, .02f}, stem + axis * .16f + Vec3{-.03f, s * .25f, .03f}, stem + axis * .15f + Vec3{-.12f, s * .36f, .01f}, stem + axis * .14f + Vec3{-.2f, s * .385f, 0}}, .0115f, chrome, 10, 4);
        Vec3 grip = stem + axis * .148f + Vec3{-.13f, s * .364f, .008f};
        bar(g, grip, stem + axis * .138f + Vec3{-.24f, s * .397f, -.003f}, .0175f, dark, 12);
        tube(g, {grip + Vec3{.02f, -s * .02f, 0}, grip + Vec3{.05f, s * .02f, -.004f}, grip + Vec3{-.03f, s * .06f, -.012f}, grip + Vec3{-.12f, s * .075f, -.016f}}, .005f, alloy, 7, 4);
        // Mirrors.
        tube(g, {grip + Vec3{.02f, -s * .03f, .01f}, grip + Vec3{.03f, -s * .015f, .1f}, grip + Vec3{.0f, s * .03f, .2f}}, .0045f, dark, 7, 4);
        Frame m = g.local(at(grip + Vec3{0, s * .035f, .235f}) * ry(-kHalfPi) * Mat4::scale({.75f, 1.25f, 1}));
        turn(m, {{0, -.012f}, {.03f, -.01f}, {.042f, 0}, {.042f, .006f}}, dark, {.sides = 18, .uv = {0, kRaised}, .crease = 1});
        turn(m, {{.041f, .004f}, {0, .0042f}}, glass, {.sides = 18});
        // Indicators front and rear.
        for (bool tail : {false, true}) {
            Frame q = tail ? f.offset(-.83f, s * .1f, .66f) : g.offset(stem.x + .09f, s * .14f, stem.z - .02f);
            bar(q, {0, -s * .07f, 0}, {}, .006f, dark, 6);
            loft(q.as(lamp).local(ry(tail ? -kHalfPi : kHalfPi)), {disc(.012f, -.03f), disc(.028f, -.01f), disc(.03f, .005f), disc(.022f, .018f), disc(0, .022f)}, amber, {.sides = 14, .uv = {0, kRaised}, .crease = 1.2f});
        }
    }
    for (Vec3 p : {crown, stem}) g.box(p, {.055f, .215f, .028f}, alloy, .008f);
    Vec3 eye = stem + Vec3{.105f, 0, -.01f};
    turn(g.local(at(eye) * ry(kHalfPi - .05f)), {{0, -.1f}, {.045f, -.09f}, {.078f, -.045f}, {.088f, 0}, {.09f, .012f}, {.083f, .014f}}, hue == 1 ? paint : dark, {.sides = 26, .uv = {0, kRaised}, .crease = .9f});
    turn(g.as(lamp).local(at(eye) * ry(kHalfPi - .05f)), {{.084f, .011f}, {.06f, .024f}, {0, .031f}}, glass, {.sides = 26, .crease = 1.5f});
    for (float s : {-.045f, .045f}) turn(g.local(at(stem + Vec3{.03f, s, .085f}) * ry(-.45f)), {{0, -.03f}, {.03f, -.02f}, {.038f, .012f}, {.034f, .016f}, {0, .014f}}, dark, {.sides = 18, .uv = {0, kRaised}});
    mudguard(g.offset(front.x, 0, front.z), R + .04f, .105f, .35f, 2.5f, paint);
    mudguard(f.offset(rear.x, 0, rear.z + .03f), R + .055f, .14f, .7f, 2.85f, dark);

    // Tube frame around the engine.
    for (float s : {-1.f, 1.f}) {
        tube(f, {stem + Vec3{-.02f, s * .02f, -.06f}, {.1f, s * .06f, .7f}, {-.2f, s * .1f, .67f}, {-.55f, s * .105f, .69f}, {-.8f, s * .09f, .71f}}, .013f, frame_paint, 9, 4);
        tube(f, {{.36f, s * .025f, .66f}, {.28f, s * .06f, .42f}, {.22f, s * .09f, .24f}, {.02f, s * .1f, .215f}, {-.2f, s * .1f, .26f}, {-.28f, s * .1f, .66f}}, .012f, frame_paint, 9, 4);
        bar(f, rear + Y * (s * .095f), {-.2f, s * .1f, .31f}, .015f, frame_paint, 9); // swingarm
        Vec3 lo = rear + Vec3{.03f, s * .125f, .03f}, hi{-.48f, s * .125f, .66f};
        bar(f, lo, hi, .012f, chrome, 9);
        std::vector<Ring> coil;
        for (int k = 0; k <= 22; ++k) coil.push_back(disc(k % 2 ? .031f : .022f, .06f + .0105f * k));
        loft(f.local(along(lo, hi)), coil, chrome, {.sides = 12, .uv = {0, kRaised}, .crease = 3});
        bar(f, {-.06f, s * .08f, .26f}, {-.06f, s * .245f, .255f}, .011f, frame_paint, 8);
        bar(f, {-.06f, s * .16f, .256f}, {-.06f, s * .255f, .254f}, .02f, dark, 10);
        bar(f, {-.33f, s * .1f, .33f}, {-.34f, s * .22f, .345f}, .016f, dark, 9);
        // Side panel under the seat.
        f.add(sheet(8, 8, paint, part, {.3f, .22f}, {3 + s, kRaised}, [&](float u, float v) {
            // A square grid pressed into a rounded panel.
            float a = s > 0 ? 2 * u - 1 : 1 - 2 * u, c = 2 * v - 1, bulge = (1 - a * a) * (1 - c * c);
            float x = a * std::sqrt(1 - .3f * c * c), z = c * std::sqrt(1 - .3f * a * a);
            return Vec3{-.295f - .175f * x - .02f * z, s * (.1f + .04f * bulge), .565f + .11f * z - .02f * x};
        }));
    }
    // Engine: finned barrel, head, crankcase covers and carburettor.
    block(f.offset(.04f, 0, .235f), {.34f, .19f, .16f}, .035f, alloy, {.sides = 16, .uv = {0, kRaised}});
    for (float s : {-1.f, 1.f}) turn(f.local(at(.0f, s * .09f, .315f) * rx(-s * kHalfPi)), {{.092f, 0}, {.09f, .035f}, {.075f, .048f}, {.03f, .052f}, {0, .052f}}, alloy, {.sides = 26, .uv = {s, kRaised}, .crease = .9f});
    Frame barrel = f.local(at(.1f, 0, .37f) * ry(.32f));
    block(barrel, {.11f, .12f, .2f}, .02f, dark, {.sides = 8, .uv = {0, kRaised}});
    for (int k = 0; k < 9; ++k) block(barrel.offset(0, 0, .022f + .0205f * k), {k > 5 ? .175f : .155f, k > 5 ? .185f : .165f, .0055f}, .002f, alloy, {.sides = 8, .uv = {.3f * k, kRaised}});
    block(barrel.offset(0, 0, .198f), {.12f, .13f, .04f}, .012f, alloy, {.sides = 8, .uv = {4, kRaised}});
    tube(f, {{.04f, 0, .5f}, {-.02f, 0, .52f}, {-.1f, 0, .53f}}, .024f, dark, 10, 4);
    // Exhaust sweeps under the engine and back along the -Y side, clear of the stand.
    tube(f, {{.22f, -.03f, .5f}, {.31f, -.06f, .43f}, {.3f, -.11f, .27f}, {.18f, -.14f, .2f}, {-.12f, -.15f, .2f}, {-.35f, -.16f, .245f}}, .0165f, chrome, 12, 4);
    loft(f.local(along({-.33f, -.162f, .24f}, {-.93f, -.175f, .345f})), {disc(.018f, 0), disc(.042f, .06f), disc(.046f, .1f), disc(.046f, .54f), disc(.03f, .59f), disc(.012f, .6f), disc(.011f, .57f)}, chrome, {.sides = 20, .uv = {0, kRaised}, .crease = .8f});

    // Teardrop tank with knee recesses, and a stepped bench seat.
    f.add(sheet(28, 18, paint, part, {.75f, .5f}, {0, kRaised}, [&](float u, float v) {
        float a = -kTwoPi * u, x = lerpf(.4f, -.12f, v), full = safe_pow(std::sin(kPi * safe_pow(lerpf(.02f, .985f, v), .8f)), .42f);
        float w = lerpf(.135f, .085f, smoothstep(.45f, 1, v)) * full, h = lerpf(.115f, .07f, smoothstep(.5f, 1, v)) * full, s = std::sin(a), c = std::cos(a);
        return Vec3{x, w * std::copysign(safe_pow(std::abs(c), .75f), c), .775f - .035f * v + h * (s > 0 ? safe_pow(s, .8f) : .55f * s)};
    }));
    turn(f.offset(.2f, 0, .872f), {{.032f, 0}, {.032f, .012f}, {.026f, .016f}, {0, .016f}}, chrome, {.sides = 18, .uv = {0, kRaised}});
    f.add(sheet(20, 24, vinyl, part, {.45f, .72f}, {0, kRaised}, [&](float u, float v) {
        float x = lerpf(-.06f, -.78f, v), a = kPi * u, end = safe_pow(1 - safe_pow(std::abs(2 * v - 1), 9), .5f), w = lerpf(.1f, .135f, smoothstep(0, .35f, v)) * end;
        float top = .755f + .012f * std::sin(9 * v) + .035f * smoothstep(.5f, .62f, v) - .012f * smoothstep(.62f, 1, v), pleat = .0035f * std::abs(std::sin(v * 60)) * bump(u, .5f, .4f);
        return Vec3{x, -w * std::cos(a), .7f + (top - .7f + pleat) * safe_pow(std::sin(a), .38f) * lerpf(.6f, 1, end)};
    }));
    // Tail lamp, plate and grab rail with a carrier.
    f.as(lamp).box({-.86f, 0, .665f}, {.05f, .13f, .055f}, red, .012f);
    f.box({-.885f, 0, .55f}, {.004f, .17f, .11f}, kit.plastic("number_plate", {.52f, .4f, .05f}, .5f), .001f);
    float top = .775f;
    for (float s : {-1.f, 1.f}) tube(f, {{-.58f, s * .145f, .72f}, {-.68f, s * .15f, top}, {-.94f, s * .14f, top + .005f}, {-1.0f, s * .08f, top + .005f}, {-1.005f, 0, top + .005f}}, .0085f, chrome, 8, 4);
    for (float x : {-.76f, -.85f, -.94f}) bar(f, {x, -.143f, top}, {x, .143f, top}, .0055f, chrome, 7);
    if (in.get_float("load", 0) > .5f) {
        M wood = kit.timber("crate_wood", {.3f, .2f, .11f});
        for (int k = 0; k < 2; ++k) slat_crate(kit.group("Crates", cargo).local(pose).offset(-.83f, 0, top + .01f + .27f * k), seed.child("crate", k), {.34f, .46f, .26f}, wood);
    }
    // Stand on the +Y side, and cables from the bars.
    Vec3 pivot = pose.transform_point({-.02f, .11f, .22f});
    bar(kit.group("Stand", part), pivot, {.06f, pivot.y + .19f, -.004f}, .0095f, frame_paint, 8);
    kit.group("Stand", part).box({.065f, pivot.y + .2f, -.002f}, {.055f, .04f, .01f}, frame_paint, .002f);
    CurveSet& cables = kit.strands("Control cables", part, dark);
    for (float s : {-1.f, 1.f}) {
        Vec3 a = g.xf.transform_point(stem + axis * .15f + Vec3{-.1f, s * .34f, .01f}), c = f.xf.transform_point({.2f, s * .05f, .62f});
        cables.add_strand({a, lerp(a, c, .3f) + Vec3{.17f, 0, .06f}, lerp(a, c, .7f) + Vec3{.14f, 0, -.02f}, c}, {.0033f, .0033f, .0033f, .0033f});
    }
    return kit.finish(118, 3.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("commuter_motorcycle_parked", "vehicle.two_wheeler", "Small commuter motorcycle on its side stand", generate)
