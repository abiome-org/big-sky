#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Pole rack hung with used tyres, a stack beside it, a compressor and the water basin used to find leaks.
// Parameters: tyres on the rack (2 to 6), compressor and sign (0 omits them).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "roadside_tire_repair_rack", "object.industrial", seed, env);
    auto part = kit.part("Rack", "object.industrial"), rubber_part = kit.part("Tyres", "object.industrial"), tools = kit.part("Tools", "object.industrial");
    Rng r(seed.child("rack"));
    int count = int(clampf(in.get_float("tyres", 5), 2, 6));
    M wood = kit.timber("pole_wood", {.2f, .135f, .08f}), steel = kit.steel("steel", .55f), brass = kit.steel("fittings", .1f, {.4f, .28f, .1f}), tread = kit.rubber("car_tyre", .32f, .19f, .35f), slim = kit.rubber("moto_tyre", .3f, .09f, .4f);
    float half = .16f * count + .22f;
    Frame f = kit.group("Rack", part);
    // Two A-frames carry the rail that the tyres hang on.
    constexpr float rail = 1.34f;
    for (float s : {-1.f, 1.f}) {
        for (float w : {-1.f, 1.f}) f.weathered_timber(seed.child("leg", int(2 * s + w + 3)), {s * half, w * .34f, -.04f}, {s * (half - .02f), -w * .05f, rail + .14f}, {.028f, .028f}, wood, false, .01f);
        f.weathered_timber(seed.child("tie", s > 0), {s * half, -.27f, .3f}, {s * half, .27f, .3f}, {.018f, .02f}, wood, false, .004f);
    }
    bar(f, {-half - .12f, 0, rail}, {half + .12f, 0, rail}, .024f, steel, 12);
    size_t car = kit.model("Car tyre", rubber_part, [&](Frame q) { tyre(q, .32f, .19f, tread, 44); }), moto = kit.model("Motorcycle tyre", rubber_part, [&](Frame q) { tyre(q, .3f, .09f, slim, 44); });
    float x = -.13f * count;
    for (int k = 0; k < count; ++k) {
        bool big = r.chance(.7f);
        float w = big ? .19f : .09f, bead = .62f * (big ? .32f : .3f), sway = r.range(-.05f, .05f), spin = r.range(0, 6), gap = r.range(.02f, .07f), shade = r.range(.8f, 1.3f);
        if (x + w > half - .05f) break;
        // The bead rests on the rail.
        kit.put(big ? car : moto, at(x, sway, rail + .024f - bead) * rz(sway) * ry(kHalfPi) * rz(spin), Vec3(shade));
        x += w + gap;
    }
    for (int k = 0; k < 4; ++k) {
        float dx = r.range(-.035f, .035f), dy = r.range(-.035f, .035f), spin = r.range(0, 6), shade = r.range(.8f, 1.35f);
        kit.put(car, at(half + .5f + dx, .02f + dy, .183f * k - .01f) * rz(spin), Vec3(shade));
    }
    { // One more leans on the stack.
        kit.put(moto, at(half + .5f, .385f, .285f) * rx(-kHalfPi + .22f) * rz(1.1f));
    }
    // Basin of dark water with a tube half submerged, and levers beside it.
    Frame g = kit.group("Basin", tools).offset(-.18f, .55f, -.006f);
    M tin = kit.enamel("basin_enamel", {.3f, .31f, .3f}, .4f, .5f);
    basin(g, .27f, .17f, tin);
    M water = kit.skin("dirty_water", B::DarkInterior, {.05f, .043f, .032f}, .03f, .05f, [s = kit.salt("water")](Vec2 p) { return Skin{{.05f, .043f, .032f}, .03f, .05f, 0, {.03f * noise(p, 20, 20, s), .03f * noise(p, 20, 20, s + 1)}}; });
    turn(g, {{.236f, .115f}, {0, .115f}}, water, {.sides = 28});
    std::vector<Vec3> inner;
    for (int k = 0; k <= 16; ++k) {
        float a = 4.4f * k / 16 - .4f;
        inner.push_back({.18f * std::cos(a) + .02f, .15f * std::sin(a), .1f + .1f * std::max(0.f, std::sin(a + .3f))});
    }
    tube(g, inner, .021f, kit.plastic("inner_tube", {.022f, .02f, .02f}, .04f, .5f, .5f), 10, 2);
    Frame t = kit.group("Hand tools", tools);
    for (int k = 0; k < 3; ++k) {
        float a = .25f + .3f * k;
        Vec3 p{.33f + .05f * k, .5f + .03f * k, .006f}, d{std::cos(a), std::sin(a), 0};
        tube(t, {p, p + d * .18f, p + d * .33f, p + d * .38f + Z * .02f}, .008f, steel, 8, 3);
    }
    bar(t, {.25f, .82f, .012f}, {.62f, .74f, .012f}, .011f, steel, 8);
    bar(t, {.42f, .61f, .012f}, {.46f, .95f, .012f}, .011f, steel, 8);

    if (in.get_float("compressor", 1) > .5f) {
        M red = kit.enamel("compressor_enamel", {.24f, .02f, .014f}, .3f, .4f), dark = kit.plastic("hose", {.02f, .02f, .02f}, .04f, .5f), cast = kit.steel("cast_iron", .4f, {.16f, .16f, .16f});
        Frame c = kit.group("Compressor", tools).offset(-half - .62f, .05f, 0).local(rz(.25f));
        loft(c.local(at(-.42f, 0, .3f) * ry(kHalfPi)), {disc(0, -.05f), disc(.09f, -.04f), disc(.15f, -.01f), disc(.17f, .05f), disc(.17f, .79f), disc(.15f, .85f), disc(.09f, .88f), disc(0, .89f)}, red, {.sides = 28, .uv = {0, kRaised}, .crease = .7f});
        for (float lx : {-.32f, .32f})
            for (float s : {-1.f, 1.f}) bar(c, {lx, s * .12f, .2f}, {lx * 1.05f, s * .19f, -.01f}, .012f, steel, 8);
        c.box({0, 0, .485f}, {.56f, .24f, .02f}, steel, .004f);
        block(c.offset(-.14f, 0, .49f), {.17f, .15f, .13f}, .03f, cast, {.sides = 12, .uv = {0, kRaised}});
        for (int k = 0; k < 6; ++k) block(c.offset(-.14f, 0, .62f + .017f * k), {.13f, .13f, .006f}, .002f, cast, {.sides = 8, .uv = {k * .3f, kRaised}});
        loft(c.local(at(.03f, 0, .575f) * ry(kHalfPi)), {disc(0, 0), disc(.07f, .002f), disc(.078f, .02f), disc(.078f, .19f), disc(.06f, .21f), disc(0, .21f)}, cast, {.sides = 20, .uv = {0, kRaised}});
        // Flywheel and belt.
        turn(c.local(at(-.14f, .09f, .56f) * rx(-kHalfPi)), {{.125f, 0}, {.13f, .004f}, {.13f, .024f}, {.125f, .028f}, {.1f, .02f}, {.03f, .02f}, {.03f, .034f}, {0, .034f}}, cast, {.sides = 28, .uv = {0, kRaised}});
        tube(c, {{-.14f, .104f, .69f}, {.13f, .104f, .625f}}, .006f, dark, 6, 1);
        tube(c, {{-.14f, .104f, .43f}, {.13f, .104f, .53f}}, .006f, dark, 6, 1);
        turn(c.local(at(.14f, .075f, .575f) * rx(-kHalfPi)), {{.045f, 0}, {.05f, .02f}, {.05f, .034f}, {0, .036f}}, steel, {.sides = 20, .uv = {0, kRaised}});
        bar(c, {.3f, 0, .46f}, {.3f, 0, .53f}, .009f, brass, 8);
        turn(c.local(at(.3f, .0f, .55f) * rx(-kHalfPi)), {{.028f, -.012f}, {.028f, .012f}, {0, .013f}}, brass, {.sides = 18, .uv = {0, kRaised}});
        std::vector<Vec3> hose{{.42f, 0, .4f}, {.5f, .08f, .25f}, {.5f, .2f, .04f}};
        for (int k = 0; k <= 26; ++k) {
            float a = kTwoPi * k / 11.f, rad = .17f + .012f * std::sin(1.7f * k);
            hose.push_back({.3f + rad * std::cos(a), .48f + rad * std::sin(a), .008f + .006f * (k / 11)});
        }
        tube(c, hose, .0075f, dark, 7, 3);
    }
    if (in.get_float("sign", 1) > .5f) {
        float s = kit.salt("sign");
        M paint = kit.skin("painted_tyre_sign", B::DarkPaintedWood, {.5f, .48f, .42f}, .4f, .6f, [s](Vec2 p) {
            Vec2 q = p + Vec2{noise(p, 11, 11, s), noise(p, 11, 11, s + 1)} * .009f;
            float ink = lettering_centred("TYRES", q, {.35f, .15f}, .16f, 1.2f), chip = smoothstep(.2f, .34f, cloud(p, 9, s + 2));
            Vec3 c = lerp(Vec3{.5f, .48f, .42f}, Vec3{.26f, .016f, .012f}, ink);
            return Skin{lerp(lerp(c, {.17f, .12f, .075f}, .75f * chip), {.17f, .125f, .08f}, saturate(.2f + .6f * cloud(p, 4, s + 3))), .4f, .7f, 0, {}};
        });
        Frame q = f.local(at(0, -.06f, rail + .1f) * ry(.03f));
        q.add(sheet(1, 1, paint, part, {.7f, .3f}, {}, [](float u, float v) { return Vec3{.35f - .7f * u, .013f, .3f * v}; }));
        q.box({0, 0, .15f}, {.7f, .022f, .3f}, wood, .002f);
        for (float s : {-1.f, 1.f}) f.box({s * .26f, -.084f, rail + .14f}, {.03f, .025f, .3f}, wood, .002f);
    }
    return kit.finish(140, 3.8f);
}
} // namespace

SIERRA_DEFINE_ASSET("roadside_tire_repair_rack", "object.industrial", "Roadside tyre repair rack with compressor and leak basin", generate)
