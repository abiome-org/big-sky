#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Fuel store: drums on their sides in a steel cradle with taps to +Y over a drip tray, and spares standing beside it.
// Parameters: style (rack, or standing for upright drums only), drums (2 to 8 standing), color (green, blue, red, black).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "steel_fuel_drum_rack", "utility.fuel", seed, env);
    auto part = kit.part("Drums", "utility.fuel"), rack = kit.part("Rack", "utility.fuel");
    Rng r(seed.child("drums"));
    bool cradle = in.get_string("style", "rack") != "standing";
    std::string color = in.get_string("color", "");
    int hue = color == "green" ? 0 : color == "blue" ? 1 : color == "red" ? 2 : color == "black" ? 3 : r.range_int(0, 3);
    constexpr Vec3 paints[]{{.045f, .06f, .025f}, {.015f, .055f, .2f}, {.24f, .014f, .01f}, {.016f, .016f, .017f}};
    M first = kit.enamel("drum_enamel", paints[hue], .2f, .3f), second = kit.enamel("old_drum_enamel", paints[(hue + 1) % 4] * .9f, .2f, .5f), steel = kit.enamel("rack_enamel", {.045f, .05f, .045f}, .1f, .42f), brass = kit.steel("tap_brass", .12f, {.38f, .26f, .09f});
    size_t models[2];
    for (int k = 0; k < 2; ++k) models[k] = kit.model("Drum", part, [&](Frame f) { drum(f, seed.child("drum", k), k ? second : first, first, {.sides = 40}); });
    auto put = [&](const Mat4& xf, int k) {
        float shade = r.range(.8f, 1.15f), spin = r.range(0, 6);
        kit.put(models[k], xf * rz(spin), Vec3(shade));
    };
    int standing = int(clampf(in.get_float("drums", cradle ? 3 : 5), 2, 8));
    float edge = 0;
    if (cradle) {
        Frame f = kit.group("Rack", rack);
        constexpr float half = .68f, rad = .295f;
        const float tier[]{.36f, 1.04f};
        for (float x : {-half, half})
            for (float y : {-.36f, .36f}) {
                f.box({x, y, .82f}, {.055f, .055f, 1.68f}, steel, .004f, .2f * x);
                f.box({x, y, -.004f}, {.14f, .14f, .012f}, steel, .002f);
            }
        for (float z : tier) {
            for (float y : {-.36f, .36f}) f.box({0, y, z}, {2 * half, .05f, .065f}, steel, .004f);
            for (float x : {-half, half}) f.box({x, 0, z}, {.05f, .72f, .05f}, steel, .004f);
            for (float c : {-.32f, .32f}) {
                // Chocks hold each drum on the rails.
                for (float s : {-1.f, 1.f})
                    for (float y : {-.36f, .36f}) f.beam({c + s * .12f, y, z + .03f}, {c + s * .23f, y, z + .12f}, .045f, .02f, steel);
                put(at(c, .46f, z + .032f + rad) * rx(kHalfPi), c < 0 ? 0 : z > 1);
                Frame t = f.offset(c, .445f, z + .032f + rad - .17f);
                bar(t, {}, {0, .1f, 0}, .013f, brass, 10);
                tube(t, {{0, .08f, 0}, {0, .13f, -.005f}, {0, .15f, -.05f}}, .0115f, brass, 9, 3);
                bar(t, {0, .085f, 0}, {0, .085f, .045f}, .007f, brass, 8);
                bar(t, {-.03f, .085f, .045f}, {.03f, .085f, .045f}, .006f, brass, 8);
            }
        }
        for (float x : {-half, half}) f.beam({x, -.34f, .4f}, {x, .34f, 1.02f}, .035f, .008f, steel, X);
        f.beam({-half, -.385f, .08f}, {half, -.385f, 1.55f}, .035f, .008f, steel, Y);
        // Tray under the taps, black with spilt fuel.
        Frame q = f.offset(0, .6f, -.006f);
        M oil = kit.plain("spilt_fuel", B::DarkInterior, {.008f, .007f, .006f}, .02f, .08f);
        loft(q, {{0, 0, .002f, 0}, {.6f, .17f, 0, .02f}, {.62f, .19f, .07f, .025f}, {.612f, .182f, .07f, .025f}, {.594f, .164f, .006f, .02f}, {0, 0, .007f, 0}}, steel, {.sides = 16, .crease = .5f});
        loft(q, {{.6f, .17f, .022f, .02f}, {0, 0, .022f, 0}}, oil, {.sides = 16});
        edge = half + .42f;
    }
    int columns = cradle ? 2 : (standing + 1) / 2;
    for (int k = 0; k < standing; ++k) {
        float jx = r.range(-.03f, .03f), jy = r.range(-.03f, .03f);
        int c = k % columns, row = k / columns;
        put(at((cradle ? edge : -.31f * (columns - 1)) + .62f * c + jx + (row % 2 ? .12f : 0), -.12f + .6f * row - (cradle ? .1f : .2f) + jy, -.012f), r.chance(.35f) ? 1 : 0);
    }
    // Hand pump in the first standing drum.
    Frame p = kit.group("Hand pump", rack).offset((cradle ? edge : -.31f * (columns - 1)) + .02f, -.24f, .86f);
    bar(p, {}, {0, 0, .3f}, .019f, steel, 12);
    turn(p.local(at(0, -.03f, .36f) * rx(-kHalfPi)), {{0, 0}, {.07f, 0}, {.075f, .008f}, {.075f, .05f}, {.07f, .06f}, {0, .06f}}, steel, {.sides = 22, .uv = {0, kRaised}});
    tube(p, {{0, .03f, .36f}, {0, .06f, .36f}, {.05f, .065f, .42f}, {.13f, .065f, .5f}}, .008f, steel, 8, 3);
    bar(p, {.13f, .06f, .5f}, {.13f, .15f, .5f}, .012f, first, 10);
    tube(p, {{.06f, 0, .36f}, {.15f, .02f, .36f}, {.21f, .04f, .28f}, {.24f, .08f, -.1f}, {.22f, .12f, -.45f}, {.16f, .18f, -.3f}}, .012f, kit.plastic("pump_hose", {.018f, .018f, .018f}, .04f, .5f, .6f), 8, 4);
    return kit.finish(180.f * (standing + (cradle ? 4 : 0)), 3.8f);
}
} // namespace

SIERRA_DEFINE_ASSET("steel_fuel_drum_rack", "utility.fuel", "Fuel drums in a tapped cradle with standing spares", generate)
