#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Ground-level storage: a ribbed cylindrical tank on a block plinth and a caged 1000 litre container.
// Parameters: color (black, blue, green or white) of the tank, cube (0 omits the caged container).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "plastic_water_tanks_pair", "utility.water", seed, env);
    auto part = kit.part("Tanks", "utility.water.tank"), pipes = kit.part("Pipework", "utility.water.tank");
    Rng r(seed.child("tanks"));
    std::string color = in.get_string("color", "");
    int hue = color == "black" ? 0 : color == "blue" ? 1 : color == "green" ? 2 : color == "white" ? 3 : r.range_int(0, 3);
    constexpr Vec3 paints[]{{.016f, .016f, .017f}, {.018f, .1f, .32f}, {.025f, .13f, .06f}, {.45f, .45f, .42f}};
    M body = kit.plastic("tank_plastic", paints[hue], hue ? .45f : .04f, .45f, .6f), milk = kit.plastic("container_plastic", {.42f, .43f, .4f}, .6f, .35f, .6f), cage = kit.steel("cage", .2f), wood = kit.timber("container_pallet", {.22f, .155f, .09f}), block_ = kit.concrete("plinth"), pvc = kit.plastic("pipe", {.03f, .1f, .28f}, .4f, .45f), brass = kit.steel("tap", .1f, {.4f, .28f, .1f}), dark = kit.plastic("lid", {.02f, .02f, .02f}, .04f, .5f, .6f);
    bool cube = in.get_float("cube", 1) > .5f;
    Frame f = kit.group("Cylinder", part).offset(cube ? -.78f : 0, 0, 0);
    constexpr float R = .6f, base = .17f;
    // Plinth of blocks.
    for (int j = 0; j < 7; ++j)
        for (int i = 0; i < 4; ++i) {
            float dx = r.range(-.006f, .006f), dz = r.range(-.006f, .004f), x = (i - 1.5f) * .4f + (j % 2 ? .1f : -.1f) + dx, y = (j - 3) * .195f;
            if (x * x + y * y > .62f) continue;
            block(f.offset(x, y, base - .19f + dz), {.39f, .19f, .19f}, .006f, block_, {.sides = 4, .uv = {i + 4.f * j, 0}});
        }
    Frame t = f.offset(0, 0, base);
    std::vector<Ring> rings{disc(0, .012f), disc(R - .04f, .008f), disc(R - .012f, 0), disc(R, .018f)};
    for (int k = 0; k < 7; ++k) {
        float z = .07f + .17f * k;
        for (Vec2 q : {Vec2{0, 0}, Vec2{.017f, .018f}, Vec2{.02f, .035f}, Vec2{.017f, .052f}, Vec2{0, .07f}}) rings.push_back(disc(R - q.x, z + q.y));
    }
    for (Vec2 q : {Vec2{R, 1.25f}, Vec2{R - .02f, 1.3f}, Vec2{.47f, 1.39f}, Vec2{.3f, 1.44f}, Vec2{.24f, 1.45f}, Vec2{.24f, 1.5f}, Vec2{0, 1.5f}}) rings.push_back(disc(q.x, q.y));
    loft(t, rings, body, {.sides = 44, .crease = .75f});
    turn(t.offset(.02f, 0, 1.49f), {{.262f, -.01f}, {.27f, 0}, {.27f, .03f}, {.25f, .045f}, {.1f, .062f}, {0, .064f}}, hue ? body : dark, {.sides = 32, .uv = {0, kRaised}, .crease = .8f});
    for (int k = 0; k < 6; ++k) { // stiffening ribs on the shoulder
        float a = kTwoPi * k / 6 + .3f;
        t.beam({.3f * std::cos(a), .3f * std::sin(a), 1.445f}, {.52f * std::cos(a), .52f * std::sin(a), 1.37f}, .04f, .02f, body);
    }
    Frame q = kit.group("Pipework", pipes).offset(cube ? -.78f : 0, 0, 0);
    auto tap = [&](Frame g) { // outlet at the origin pointing to +Y
        turn(g.local(rx(-kHalfPi)), {{.034f, -.01f}, {.034f, .014f}, {.02f, .016f}, {.02f, .05f}, {0, .05f}}, dark, {.sides = 14, .uv = {0, kRaised}});
        bar(g, {0, .04f, 0}, {0, .11f, 0}, .012f, brass, 10);
        tube(g, {{0, .09f, 0}, {0, .14f, -.003f}, {0, .155f, -.045f}}, .011f, brass, 9, 3);
        bar(g, {0, .1f, 0}, {0, .1f, .04f}, .006f, brass, 7);
        g.box({.012f, .1f, .044f}, {.06f, .014f, .008f}, brass, .002f);
    };
    tap(q.offset(0, R - .002f, base + .155f));
    tube(q, {{-R - .11f, .02f, -.03f}, {-R - .11f, .02f, .5f}, {-R - .11f, .02f, 1.35f}, {-R - .08f, .02f, 1.47f}, {-R + .04f, .02f, 1.5f}, {-.42f, .02f, 1.53f}}, .017f, pvc, 9, 4);
    for (float z : {.5f, 1.15f}) q.box({-R - .06f, .02f, z}, {.12f, .05f, .02f}, cage, .002f);

    if (cube) {
        Frame c = kit.group("Caged container", part).local(at(.72f, .02f, -.014f) * rz(r.range(-.09f, .09f)));
        constexpr Vec3 size{.98f, .82f, .98f};
        constexpr float z0 = .15f;
        pallet(c, seed.child("pallet"), wood);
        block(c.offset(0, 0, z0), size, .09f, milk, {.sides = 28, .uv = {2, kRaised}});
        turn(c.offset(0, 0, z0 + size.z - .004f), {{.1f, 0}, {.1f, .03f}, {.085f, .036f}, {0, .036f}}, dark, {.sides = 26, .uv = {0, kRaised}});
        // Welded cage.
        float hx = size.x / 2 + .017f, hy = size.y / 2 + .017f;
        for (int k = 0; k < 5; ++k) {
            float z = z0 + .03f + .235f * k;
            std::vector<Vec3> loop;
            for (int i = 0; i <= 28; ++i) {
                float a = kTwoPi * i / 28, co = std::cos(a), si = std::sin(a);
                loop.push_back({hx * std::copysign(safe_pow(std::abs(co), .3f), co), hy * std::copysign(safe_pow(std::abs(si), .3f), si), z});
            }
            tube(c, loop, .0085f, cage, 6, 1);
        }
        for (int i = 0; i < 6; ++i)
            for (float s : {-1.f, 1.f}) bar(c, {(i - 2.5f) * .165f, s * (hy + .008f), z0}, {(i - 2.5f) * .165f, s * (hy + .008f), z0 + .98f}, .008f, cage, 6);
        for (int i = 0; i < 5; ++i)
            for (float s : {-1.f, 1.f}) bar(c, {s * (hx + .008f), (i - 2) * .165f, z0}, {s * (hx + .008f), (i - 2) * .165f, z0 + .98f}, .008f, cage, 6);
        for (float x : {-.24f, .24f}) bar(c, {x, -hy, z0 + 1}, {x, hy, z0 + 1}, .0085f, cage, 6);
        c.box({.18f, hy + .02f, z0 + .62f}, {.34f, .003f, .26f}, cage, .001f);
        tap(c.offset(0, hy - .02f, z0 + .09f));
    }
    return kit.finish(cube ? 1900 : 1000, 4);
}
} // namespace

SIERRA_DEFINE_ASSET("plastic_water_tanks_pair", "utility.water", "Ground-level cylindrical water tank and a caged container", generate)
