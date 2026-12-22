#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Frame-mounted generator set with its control panel to +Y, a fuel can and an outgoing cable.
// Parameters: color (red, yellow, green), size (0.8 to 1.6), can and cable (0 omits them).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "portable_field_generator", "utility.power", seed, env);
    auto part = kit.part("Generator", "utility.power"), extra = kit.part("Cable and can", "utility.power");
    Rng r(seed.child("generator"));
    std::string color = in.get_string("color", "");
    int hue = color == "red" ? 0 : color == "yellow" ? 1 : color == "green" ? 2 : r.range_int(0, 2);
    float size = clampf(in.get_float("size", 1), .8f, 1.6f);
    constexpr Vec3 paints[]{{.25f, .014f, .01f}, {.45f, .22f, .012f}, {.045f, .06f, .026f}};
    M paint = kit.enamel("tank_enamel", paints[hue], .3f, .16f, .25f), tubework = kit.enamel("frame_enamel", {.016f, .016f, .017f}, .04f, .25f, .4f), cast = kit.steel("cast_alloy", .12f, {.27f, .27f, .265f}), dark = kit.plastic("shroud", {.02f, .02f, .021f}, .04f, .45f, .7f), rubber = kit.plastic("mounts", {.02f, .019f, .018f}, .04f, .8f);
    M muffler = kit.steel("muffler", .5f), copper = kit.steel("windings", .1f, {.32f, .13f, .05f});
    float s = kit.salt("panel");
    M panel = kit.skin("control_panel", B::DarkInterior, {.05f, .05f, .052f}, .06f, .45f, [s](Vec2 p) {
        // Printed frames and captions around the fittings.
        float line = bump(std::min({p.x, p.y, .36f - p.x, .2f - p.y}), .01f, .0016f), text = std::max(lettering_centred("230 V", p, {.08f, .035f}, .011f, 1.1f), std::max(lettering_centred("ON", p, {.31f, .165f}, .009f, 1.1f), lettering_centred("3.5 KVA", p, {.2f, .178f}, .011f, 1.1f)));
        Vec3 c = lerp(Vec3{.05f, .05f, .052f}, Vec3{.5f, .5f, .48f}, std::max(line, text));
        return Skin{lerp(c, {.15f, .11f, .07f}, saturate(.25f + .5f * cloud(p, 12, s))), .08f, .5f, 0, {}};
    });
    M socket = kit.plastic("socket_blue", {.015f, .07f, .3f}, .4f, .4f), red = kit.plastic("switch_red", {.35f, .012f, .01f}, .5f, .35f), glass = kit.plain("meter", B::DarkInterior, {.5f, .5f, .47f}, .5f, .12f);
    Mat4 pose = Mat4::scale(Vec3(size));
    Frame f = kit.group("Generator", part).local(pose);
    constexpr float x = .34f, y = .25f, h = .56f;
    // Two hoops joined by rails.
    for (float sx : {-1.f, 1.f}) {
        tube(f, {{sx * x, -y, .3f}, {sx * x, -y, .06f}, {sx * x, -y + .05f, .015f}, {sx * x, 0, .012f}, {sx * x, y - .05f, .015f}, {sx * x, y, .06f}, {sx * x, y, .3f}, {sx * x, y, h - .06f}, {sx * x, y - .05f, h - .01f}, {sx * x, 0, h}, {sx * x, -y + .05f, h - .01f}, {sx * x, -y, h - .06f}, {sx * x, -y, .28f}}, .0145f, tubework, 10, 3);
        for (float sy : {-1.f, 1.f}) turn(f.offset(sx * (x - .02f), sy * (y - .07f), -.012f), {{0, 0}, {.03f, 0}, {.03f, .02f}, {.02f, .026f}}, rubber, {.sides = 14});
    }
    for (float sy : {-1.f, 1.f}) {
        bar(f, {-x, sy * y, .12f}, {x, sy * y, .12f}, .0135f, tubework, 10);
        bar(f, {-x, sy * y, h - .06f}, {x, sy * y, h - .06f}, .0135f, tubework, 10);
        f.box({0, sy * .12f, .075f}, {2 * x, .05f, .012f}, tubework, .002f);
    }
    // Fuel tank across the top.
    Frame t = f.offset(0, 0, .4f);
    loft(t, {{0, 0, 0, 0}, {.27f, .19f, 0, .06f}, {.3f, .215f, .02f, .07f}, {.305f, .22f, .05f, .07f}, {.312f, .228f, .056f, .07f}, {.312f, .228f, .062f, .07f}, {.305f, .22f, .068f, .07f}, {.3f, .212f, .105f, .07f}, {.26f, .17f, .135f, .08f}, {0, 0, .146f, 0}}, paint, {.sides = 32, .uv = {0, kRaised}, .crease = .8f});
    turn(t.offset(.05f, 0, .143f), {{.034f, 0}, {.034f, .018f}, {.028f, .024f}, {0, .025f}}, dark, {.sides = 20, .uv = {0, kRaised}});
    turn(t.offset(-.15f, .05f, .138f), {{.022f, 0}, {.02f, .008f}, {0, .009f}}, glass, {.sides = 14});
    // Engine at +X: finned cylinder, recoil starter, air filter and muffler.
    block(f.offset(.15f, -.01f, .085f), {.24f, .25f, .15f}, .03f, cast, {.sides = 16, .uv = {0, kRaised}});
    for (int k = 0; k < 8; ++k) block(f.local(at(.17f, -.08f, .24f) * rx(.5f) * at(0, 0, .015f * k)), {.17f, .16f, .005f}, .002f, cast, {.sides = 8, .uv = {k * .4f, kRaised}});
    block(f.local(at(.17f, -.08f, .235f) * rx(.5f)), {.12f, .11f, .14f}, .01f, cast, {.sides = 8, .uv = {3, kRaised}});
    turn(f.local(at(.275f, .0f, .205f) * ry(kHalfPi)), {{.13f, 0}, {.128f, .03f}, {.11f, .05f}, {.05f, .056f}, {.045f, .05f}, {0, .05f}}, dark, {.sides = 28, .uv = {0, kRaised}, .crease = .7f});
    for (int k = 0; k < 10; ++k) {
        float a = kTwoPi * k / 10;
        f.local(at(.327f, .078f * std::cos(a), .205f + .078f * std::sin(a)) * rx(a)).box({0, 0, 0}, {.008f, .034f, .009f}, rubber, .002f);
    }
    bar(f, {.31f, .115f, .3f}, {.31f, .175f, .3f}, .008f, rubber, 8);
    block(f.offset(.17f, .15f, .245f), {.15f, .09f, .12f}, .022f, dark, {.sides = 12, .uv = {1, kRaised}});
    // Alternator end bell with cooling slots over the windings.
    turn(f.local(at(.04f, -.01f, .18f) * ry(-kHalfPi)), {{.11f, 0}, {.115f, .01f}, {.115f, .16f}, {.1f, .19f}, {.045f, .2f}, {0, .2f}}, cast, {.sides = 28, .uv = {0, kRaised}, .crease = .7f});
    for (int k = 0; k < 14; ++k) {
        float a = kTwoPi * k / 14;
        f.local(at(-.03f, -.01f, .18f) * rx(a)).box({-.06f, 0, .1155f}, {.075f, .013f, .003f}, k % 2 ? copper : dark, .001f);
    }
    loft(f.local(at(-.27f, -.17f, .2f)* ry(kHalfPi)), {{0, 0, 0, 0}, {.06f, .042f, 0, .04f}, {.07f, .05f, .012f, .045f}, {.07f, .05f, .27f, .045f}, {.06f, .042f, .282f, .04f}, {0, 0, .282f, 0}}, muffler, {.sides = 24, .uv = {0, kRaised}, .crease = .8f});
    tube(f, {{.1f, -.14f, .28f}, {.05f, -.18f, .29f}, {-.02f, -.17f, .25f}}, .014f, muffler, 9, 3);
    tube(f, {{-.24f, -.21f, .2f}, {-.25f, -.255f, .2f}, {-.29f, -.285f, .21f}}, .012f, muffler, 9, 3);
    // Control panel with sockets, breaker and voltmeter, tilted to the user.
    Frame p = f.local(at(-.12f, y - .012f, .16f) * rx(-.06f));
    p.box({0, -.02f, .1f}, {.38f, .04f, .22f}, dark, .008f);
    p.add(sheet(1, 1, panel, part, {.36f, .2f}, {}, [](float u, float v) { return Vec3{.18f - .36f * u, .0012f, .2f * v}; }));
    Mat4 face = rx(-kHalfPi);
    for (float sx : {.1f, .01f}) {
        turn(p.local(at(sx, .001f, .095f) * face), {{.037f, 0}, {.036f, .012f}, {.03f, .022f}, {0, .024f}}, socket, {.sides = 20, .uv = {sx, kRaised}});
        p.box({sx, .02f, .135f}, {.045f, .012f, .012f}, socket, .003f);
    }
    turn(p.local(at(-.07f, .001f, .11f) * face), {{.028f, 0}, {.028f, .006f}, {.023f, .007f}}, dark, {.sides = 20, .uv = {0, kRaised}});
    turn(p.local(at(-.07f, .001f, .11f) * face), {{.024f, .004f}, {0, .0045f}}, glass, {.sides = 20});
    p.box({-.135f, .008f, .125f}, {.026f, .018f, .036f}, red, .003f);
    turn(p.local(at(-.135f, .001f, .06f) * face), {{.012f, 0}, {.012f, .014f}, {0, .016f}}, cast, {.sides = 12, .uv = {0, kRaised}});

    if (in.get_float("cable", 1) > .5f) {
        M cord = kit.plastic("power_cable", {.38f, .09f, .01f}, .5f, .5f);
        Frame g = kit.group("Cable", extra);
        Vec3 plug = pose.transform_point({-.11f, y + .035f, .25f});
        bar(g, plug, plug + Y * .07f, .021f, socket, 12);
        std::vector<Vec3> path{plug + Y * .07f, plug + Vec3{0, .14f, -.05f}, {plug.x - .02f, plug.y + .19f, .06f}, {plug.x - .06f, plug.y + .26f, .007f}};
        for (int k = 0; k <= 24; ++k) {
            float a = kTwoPi * k / 12 + 1, rad = .13f + .012f * std::sin(2.3f * k);
            path.push_back({plug.x - .16f + rad * std::cos(a), plug.y + .42f + rad * std::sin(a), .006f + .009f * float(k / 12)});
        }
        Vec3 e = path.back();
        path.push_back({e.x - .25f, e.y + .1f, .006f});
        path.push_back({e.x - .55f, e.y - .02f, .006f});
        path.push_back({e.x - .85f, e.y + .06f, .004f});
        tube(g, path, .0065f, cord, 7, 3);
    }
    if (in.get_float("can", 1) > .5f) {
        // Pressed-steel fuel can: a flat rectangular body with an X on each side and three handles.
        M can = kit.enamel("fuel_can", hue == 0 ? Vec3{.05f, .06f, .026f} : Vec3{.2f, .014f, .01f}, .2f, .32f);
        Frame q = kit.group("Fuel can", extra).local(at(x * size + .3f, .08f, -.006f) * rz(r.range(-.5f, .5f)));
        block(q, {.165f, .345f, .4f}, .035f, can, {.sides = 20});
        for (float sx : {-1.f, 1.f})
            for (float w : {-1.f, 1.f}) q.beam({sx * .083f, -.11f, w > 0 ? .08f : .33f}, {sx * .083f, .11f, w > 0 ? .33f : .08f}, .006f, .022f, can, X);
        for (float sx : {-.045f, 0.f, .045f}) tube(q, {{sx, -.1f, .395f}, {sx, -.09f, .435f}, {sx, 0, .44f}, {sx, .05f, .435f}, {sx, .06f, .395f}}, .008f, can, 7, 3);
        turn(q.local(at(0, .125f, .385f) * rx(-.5f)), {{.028f, 0}, {.028f, .035f}, {.032f, .036f}, {.032f, .05f}, {0, .052f}}, can, {.sides = 16, .uv = {0, kRaised}});
    }
    return kit.finish(62 * size, 2);
}
} // namespace

SIERRA_DEFINE_ASSET("portable_field_generator", "utility.power", "Frame-mounted generator with fuel can and cable", generate)
