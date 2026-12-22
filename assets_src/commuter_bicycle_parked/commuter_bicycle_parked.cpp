#include "../jerrycan_water_cluster/wheels.hpp"

namespace {
using namespace goods;

// Steel roadster along X with its front wheel at +X. Parameters: lean in degrees towards -Y (default rests on its
// stand), basket and rack (0 omits them), load (1 straps a sack to the rack).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "commuter_bicycle_parked", "vehicle.two_wheeler", seed, env);
    auto part = kit.part("Bicycle", "vehicle.two_wheeler"), cargo = kit.part("Load", "object.household");
    float lean = deg_to_rad(clampf(in.get_float("lean", 7), -30, 30));
    Rng r(seed.child("bicycle"));
    constexpr Vec3 paints[]{{.018f, .018f, .02f}, {.02f, .055f, .16f}, {.2f, .012f, .01f}, {.02f, .09f, .04f}, {.1f, .1f, .1f}};
    int hue = r.range_int(0, 4);
    M paint = kit.enamel("frame_enamel", paints[hue], .15f, .3f, .28f), chrome = kit.steel("chrome", .28f, {.45f, .45f, .45f}), rubber = kit.rubber("tyre", .35f, .04f, .12f), dark = kit.plastic("grips", {.022f, .02f, .019f}, .04f, .55f), leather = kit.plastic("saddle", {.05f, .026f, .014f}, .2f, .42f);
    // Leaning turns the machine about the contact line of its tyres.
    Mat4 pose = at(0, 0, -.004f) * rx(lean);
    Frame f = kit.group("Frame", part).local(pose);
    CurveSet& wires = kit.strands("Spokes", part, chrome);
    const float R = .35f, steer = r.range(-.35f, .35f);
    const Vec3 rear{-.52f, 0, R}, front{.56f, 0, R}, crank{-.07f, 0, .29f}, saddle{-.265f, 0, .83f}, head{.375f, 0, .85f}, fork{.42f, 0, .69f};
    WheelSpec wheel{.radius = R};
    spoked_wheel(f.offset(rear.x, 0, rear.z), wires, wheel, rubber, chrome, chrome);
    // Fork, bars, front wheel and basket swing about the head tube.
    Vec3 axis = normalize(head - fork);
    Mat4 swing = at(fork) * Mat4::rotation_axis(axis, steer) * at(-fork);
    Frame g = kit.group("Steering", part).local(pose * swing);
    spoked_wheel(g.offset(front.x, 0, front.z), wires, wheel, rubber, chrome, chrome);

    bar(f, saddle + Vec3{.03f, 0, -.1f}, crank, .0145f, paint, 12);
    bar(f, saddle + Vec3{.034f, 0, -.12f}, head - axis * .05f, .0135f, paint, 12);
    bar(f, crank, fork + axis * .03f, .0145f, paint, 12);
    bar(f, fork, head, .0175f, paint, 12);
    for (float s : {-1.f, 1.f}) {
        bar(f, rear + Y * (s * .05f), crank + Y * (s * .02f), .0085f, paint, 8);
        bar(f, rear + Y * (s * .05f), saddle + Vec3{.01f, s * .012f, -.1f}, .007f, paint, 8);
        tube(g, {fork + Vec3{0, s * .03f, -.02f}, fork + Vec3{.02f, s * .045f, -.1f}, lerp(fork, front, .7f) + Vec3{-.012f, s * .048f, 0}, front + Y * (s * .05f)}, .009f, paint, 9, 4);
        // Bars sweep back to the rider.
        tube(g, {head + axis * .07f, head + axis * .09f + Vec3{.03f, s * .09f, .01f}, head + axis * .1f + Vec3{.01f, s * .21f, .02f}, head + axis * .1f + Vec3{-.1f, s * .27f, 0}, head + axis * .09f + Vec3{-.2f, s * .285f, -.01f}}, .0105f, chrome, 10, 4);
        bar(g, head + axis * .098f + Vec3{-.1f, s * .271f, 0}, head + axis * .088f + Vec3{-.215f, s * .287f, -.012f}, .016f, dark, 12);
        tube(g, {head + axis * .07f + Vec3{.005f, s * .19f, .0f}, head + axis * .06f + Vec3{-.08f, s * .25f, -.01f}, head + axis * .05f + Vec3{-.16f, s * .27f, -.02f}}, .0045f, chrome, 7, 4);
        // Cranks and pedals.
        float a = 1.1f + (s > 0 ? kPi : 0);
        Vec3 end = crank + Vec3{.17f * std::cos(a), s * .075f, .17f * std::sin(a)};
        bar(f, crank + Y * (s * .055f), end, .0085f, chrome, 8);
        f.box(end + Y * (s * .05f), {.085f, .075f, .022f}, dark, .005f);
    }
    bar(g, fork, head + axis * .1f, .011f, chrome, 10);
    bar(f, saddle + Vec3{.03f, 0, -.12f}, saddle + Vec3{.005f, 0, .0f}, .0125f, chrome, 10);
    bar(f, crank - Y * .06f, crank + Y * .06f, .019f, chrome, 14);
    // Sprung saddle.
    f.add(sheet(16, 14, leather, part, {.3f, .27f}, {0, kRaised}, [&](float u, float v) {
        float x = lerpf(-.12f, .16f, v), w = lerpf(.095f, .022f, smoothstep(.15f, .8f, v)), a = kPi * u, c = -std::cos(a);
        float end = safe_pow(1 - safe_pow(std::abs(2 * v - 1), 8), .5f);
        return saddle + Vec3{x, c * w * end, .015f + .042f * safe_pow(std::sin(a), .5f) * end + .014f * sqr(v - .4f) * 4};
    }));
    for (float s : {-.045f, .045f}) turn(f.offset(saddle.x - .07f, s, saddle.z - .025f), {{.016f, 0}, {.018f, .01f}, {.016f, .02f}, {.018f, .03f}, {.016f, .045f}}, chrome, {.sides = 12, .crease = 2});
    // Chainwheel, chaincase and guards.
    turn(f.offset(crank.x, .04f, crank.z).local(rx(-kHalfPi)), {{0, 0}, {.09f, 0}, {.092f, .004f}, {0, .006f}}, chrome, {.sides = 28});
    f.add(sheet(24, 1, paint, part, {1.1f, .02f}, {0, kRaised}, [&](float u, float v) {
        float a = kTwoPi * u, big = std::cos(a) > 0 ? 1.f : 0.f;
        Vec3 c = big ? crank : rear;
        float rad = big ? .11f : .05f;
        return Vec3{c.x + rad * std::cos(a), .036f + .024f * (1 - v), c.z + rad * std::sin(a)};
    }, true));
    std::vector<Vec3> plate;
    for (int k = 0; k < 24; ++k) {
        float a = kTwoPi * k / 24;
        bool big = std::cos(a) > 0;
        Vec3 c = big ? crank : rear;
        plate.push_back({c.x + (big ? .11f : .05f) * std::cos(a), .06f, c.z + (big ? .11f : .05f) * std::sin(a)});
    }
    std::reverse(plate.begin(), plate.end());
    f.poly(plate, paint);
    mudguard(f.offset(rear.x, 0, rear.z), R + .022f, .055f, .1f, 2.95f, paint);
    mudguard(g.offset(front.x, 0, front.z), R + .022f, .055f, .55f, 2.9f, paint);
    for (float s : {-1.f, 1.f}) {
        wires.add_strand({f.xf.transform_point(rear + Y * (s * .05f)), f.xf.transform_point(rear + Vec3{-.355f, s * .026f, .09f})}, {.002f, .002f});
        wires.add_strand({g.xf.transform_point(front + Y * (s * .05f)), g.xf.transform_point(front + Vec3{-.33f, s * .026f, .13f})}, {.002f, .002f});
    }
    float top = rear.z + R + .055f;
    if (in.get_float("rack", 1) > .5f) {
        for (float s : {-1.f, 1.f}) {
            tube(f, {{rear.x - .2f, s * .01f, top}, {rear.x - .2f, s * .06f, top}, {rear.x - .1f, s * .065f, top}, {rear.x + .2f, s * .05f, top}, {rear.x + .235f, s * .02f, top - .01f}}, .005f, paint, 7, 4);
            bar(f, rear + Y * (s * .055f), {rear.x - .12f, s * .062f, top}, .0045f, paint, 7);
        }
        for (float x : {-.12f, -.02f, .08f}) bar(f, {rear.x + x, -.06f, top}, {rear.x + x, .06f, top}, .004f, paint, 6);
        if (in.get_float("load", 0) > .5f) {
            SackShape small{.length = .52f, .width = .34f, .height = .2f};
            sack(kit.group("Sack on the rack", cargo).local(pose).offset(rear.x, 0, top).local(rz(kHalfPi)), seed.child("sack"), small, kit.weave("sack", {.5f, .48f, .42f}, .6f, {.05f, .12f, .3f}, "RICE", small));
        }
    }
    if (in.get_float("basket", r.chance(.4f) ? 1.f : 0.f) > .5f) {
        CurveSet& mesh = kit.strands("Basket", part, chrome);
        Frame b = g.offset(head.x + .17f, 0, head.z - .13f);
        for (int k = 0; k <= 4; ++k) {
            float z = .055f * k, w = .13f + .02f * k / 4, l = .1f + .02f * k / 4;
            std::vector<Vec3> loop;
            for (Vec2 c : {Vec2{1, 1}, Vec2{-1, 1}, Vec2{-1, -1}, Vec2{1, -1}, Vec2{1, 1}}) loop.push_back(b.xf.transform_point({c.x * l, c.y * w, z}));
            for (size_t i = 1; i < loop.size(); ++i) mesh.add_strand({loop[i - 1], loop[i]}, {.0017f, .0017f});
        }
        for (int k = 0; k < 28; ++k) {
            float a = k / 28.f * 4, side = std::floor(a), t = 2 * (a - side) - 1;
            Vec2 c = side == 0 ? Vec2{t, 1} : side == 1 ? Vec2{1, t} : side == 2 ? Vec2{t, -1} : Vec2{-1, t};
            mesh.add_strand({b.xf.transform_point({c.x * .1f, c.y * .13f, 0}), b.xf.transform_point({c.x * .12f, c.y * .15f, .22f})}, {.0014f, .0014f});
        }
    }
    if (lean > 0 && lean < .2f) bar(kit.group("Stand", part), pose.transform_point({rear.x + .1f, -.05f, .24f}), {rear.x + .16f, -.05f - .24f * std::sin(lean) - .13f, -.006f}, .008f, chrome, 8);
    return kit.finish(18, 2.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("commuter_bicycle_parked", "vehicle.two_wheeler", "Steel roadster bicycle on its stand or leaned on a wall", generate)
