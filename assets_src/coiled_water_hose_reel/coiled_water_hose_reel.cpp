#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Garden or washdown hose. Parameters: style ("cart" on a wheeled reel, or "coil" thrown on the ground),
// tail in metres (0 to 4), color (green, blue, yellow).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "coiled_water_hose_reel", "object.household", seed, env);
    auto part = kit.part("Hose", "object.household"), reel = kit.part("Reel", "object.household");
    Rng r(seed.child("hose"));
    std::string color = in.get_string("color", "");
    bool cart = in.get_string("style", r.chance(.6f) ? "cart" : "coil") == "cart";
    int hue = color == "green" ? 0 : color == "blue" ? 1 : color == "yellow" ? 2 : r.range_int(0, 2);
    constexpr Vec3 colours[]{{.012f, .11f, .035f}, {.015f, .07f, .26f}, {.45f, .29f, .025f}};
    float tail = clampf(in.get_float("tail", 2.2f), 0, 4), d = .0105f;
    M hose = kit.plastic("hose", colours[hue], .4f, .3f, .7f), brass = kit.steel("brass", .08f, {.42f, .29f, .1f}), frame = kit.enamel("reel_enamel", {.06f, .075f, .07f}, .15f, .35f), dark = kit.plastic("reel_plastic", {.025f, .026f, .026f}, .05f, .5f);
    Frame f = kit.group("Hose", part);
    std::vector<Vec3> path;
    float exit_z = d;
    if (cart) {
        Frame g = kit.group("Reel", reel);
        constexpr float w = .38f, axle = .46f, rad = .21f;
        for (float s : {-1.f, 1.f}) {
            float x = s * w / 2;
            turn(g.local(at(x + s * .012f, 0, axle) * ry(s * kHalfPi)), {{0, -.004f}, {.07f, -.004f}, {.075f, .0f}, {.18f, -.006f}, {rad, -.012f}, {rad + .012f, -.006f}, {rad + .012f, .004f}, {rad, .008f}, {.18f, .002f}, {.075f, .01f}, {.05f, .02f}, {0, .022f}}, dark, {.sides = 34, .uv = {s, kRaised}, .crease = .9f});
            // Side frame: one tube from the toe over the axle to the handle.
            tube(g, {{x + s * .06f, .2f, .0f}, {x + s * .06f, .13f, .2f}, {x + s * .06f, 0, axle}, {x + s * .06f, -.13f, .72f}, {x + s * .06f, -.2f, .92f}}, .0125f, frame, 10, 4);
            bar(g, {x + s * .06f, 0, axle}, {x + s * .06f, -.21f, .1f}, .0115f, frame, 9);
            Frame q = g.local(at(x + s * .085f, -.21f, .1f) * ry(s * kHalfPi));
            turn(q, {{0, -.02f}, {.075f, -.02f}, {.1f, -.022f}, {.107f, -.01f}, {.107f, .01f}, {.1f, .022f}, {.075f, .012f}, {.03f, .012f}, {.03f, .02f}, {0, .02f}}, dark, {.sides = 26, .uv = {s, 0}});
        }
        bar(g, {-w / 2 - .06f, -.21f, .1f}, {w / 2 + .06f, -.21f, .1f}, .008f, frame, 8);
        bar(g, {-w / 2 - .065f, -.2f, .92f}, {w / 2 + .065f, -.2f, .92f}, .015f, dark, 12);
        bar(g, {-w / 2 - .065f, .2f, .004f}, {w / 2 + .065f, .2f, .004f}, .0125f, frame, 9);
        tube(g, {{w / 2 + .06f, 0, axle}, {w / 2 + .1f, 0, axle}, {w / 2 + .11f, .05f, axle + .03f}, {w / 2 + .11f, .12f, axle + .08f}, {w / 2 + .17f, .125f, axle + .085f}}, .008f, frame, 8, 4);
        bar(g, {-w / 2, 0, axle}, {w / 2, 0, axle}, .07f, dark, 18);
        // Two wound layers; the outer one is the working hose.
        int turns = int((w - .02f) / (2.05f * d));
        for (int layer = 0; layer < 2; ++layer) {
            std::vector<Vec3> coil;
            float R = .125f + .019f * layer * 2;
            int n = layer ? int(.7f * turns) : turns;
            for (int k = 0; k <= n * 10; ++k) {
                float a = kTwoPi * k / 10, x = -w / 2 + .012f + d + 2.05f * d * k / 10, wob = .0035f * std::sin(1.7f * k);
                coil.push_back({x, (R + wob) * std::cos(a), axle + (R + wob) * std::sin(a)});
            }
            if (layer) {
                // Off the drum at the front and down to the ground.
                Vec3 end = coil.back();
                coil.push_back(end + Vec3{.004f, .02f, -.1f});
                coil.push_back(end + Vec3{.012f, .07f, -.24f});
                coil.push_back({end.x + .02f, end.y + .16f, .06f});
                path.insert(path.end(), coil.begin(), coil.end());
            } else tube(f, coil, d, hose, 7, 1);
        }
        exit_z = d - .003f;
    } else {
        for (int k = 0; k <= 84; ++k) {
            float a = kTwoPi * k / 14, R = .27f + .035f * gradient_noise({.35f * k / 14.f * 5, 1.3f, 0}) + .02f * std::sin(.9f * k / 14);
            path.push_back({(R + .02f) * std::cos(a) + .012f * std::sin(k * .31f), R * std::sin(a), d - .003f + .0165f * (k / 14) * (.75f + .25f * std::sin(a * 1.5f))});
        }
    }
    // The tail snakes out towards +Y.
    Vec3 from = path.back();
    int steps = int(tail / .16f);
    float x = from.x, y = from.y, way = 1.25f;
    for (int k = 0; k < steps; ++k) {
        way = clampf(way + r.range(-.75f, .75f), .1f, 2.7f);
        x += .16f * std::cos(way);
        y += .16f * std::sin(way);
        path.push_back({x, y, exit_z});
    }
    tube(f, path, d, hose, 7, 2);
    Vec3 dir = normalize(path.back() - path[path.size() - 2]);
    dir.z = 0;
    Vec3 tip = path.back();
    turn(f.local(along(tip - normalize(dir) * .02f, tip + normalize(dir))), {{d + .003f, 0}, {d + .0045f, .006f}, {d + .0045f, .045f}, {.009f, .055f}, {.0075f, .1f}, {.0095f, .104f}, {.006f, .106f}, {0, .1f}}, brass, {.sides = 12, .uv = {0, kRaised}});
    return kit.finish(cart ? 11 : 5, 2.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("coiled_water_hose_reel", "object.household", "Water hose on a wheeled reel or coiled on the ground", generate)
