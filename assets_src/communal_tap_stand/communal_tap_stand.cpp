#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

void bib_tap(Frame f, M brass, bool drips, M water, PartId wet) {
    bar(f, {0, 0, 0}, {0, .055f, 0}, .0115f, brass, 10);
    turn(f.offset(0, .058f, -.016f), {{0, 0}, {.017f, .002f}, {.019f, .014f}, {.016f, .034f}, {.011f, .04f}, {.011f, .05f}, {0, .05f}}, brass, {.sides = 14, .uv = {0, kRaised}});
    tube(f, {{0, .06f, 0}, {0, .095f, .003f}, {0, .118f, -.012f}, {0, .121f, -.045f}}, .0095f, brass, 10, 4);
    bar(f, {0, .058f, .03f}, {0, .058f, .056f}, .004f, brass, 8);
    bar(f, {-.032f, .058f, .056f}, {.032f, .058f, .056f}, .0048f, brass, 8);
    if (drips) bar(f.as(wet), {0, .121f, -.045f}, {.004f, .124f, -.42f}, .0035f, water, 6);
}

// Public standpipe on a drained concrete apron. Parameters: taps (1 to 6), style (post or wall).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "communal_tap_stand", "utility.water_point", seed, env);
    auto slab = kit.part("Apron", "utility.water_point"), pipe = kit.part("Standpipe", "utility.water_pipe"), can = kit.part("Water can", "object.household"), wet = kit.part("Water", "object.household");
    int taps = std::clamp(int(in.get_float("taps", 4)), 1, 6);
    bool wall = in.get_string("style", taps > 2 ? "wall" : "post") == "wall";
    Rng r(seed.child("tap"));
    M concrete = kit.concrete("apron_concrete", {.22f, .207f, .182f}, .45f), rough = kit.concrete("plinth_concrete", {.235f, .22f, .192f}, .12f);
    M zinc = kit.steel("standpipe_steel", .3f), brass = kit.plain("worn_brass", B::GalvanizedSteel, {.36f, .245f, .09f}, .4f, .34f), film = mat_id(B::ShallowWater);
    float width = wall ? .7f + .34f * taps : 1.3f, depth = 1.25f;

    // Apron dished towards an outlet at -X, with a kerb that holds the spill.
    auto fall = [&](float x, float y) { return .062f + .02f * x / width + .016f * std::abs(y) / depth - .02f * std::exp(-(x * x + y * y) / .09f); };
    Frame a = kit.group("Apron", slab);
    float w = width / 2, d = depth / 2;
    a.add(sheet(28, 22, concrete, slab, {width - .2f, depth - .2f}, {2.2f, kRaised}, [&](float u, float v) {
        Vec3 p{(u - .5f) * (width - .2f), (v - .5f) * (depth - .2f), 0};
        p.z = fall(p.x, p.y) + .003f * gradient_noise(p * 9);
        return p;
    }));
    auto kerb = [&](Vec3 from, Vec3 to, uint64_t k) {
        Vec3 u = to - from;
        float len = length(u);
        block(a.local(Mat4::from_basis(u / len, cross(Z, u / len), Z, (from + to) * .5f)).offset(0, 0, -.16f), {len, .11f, .29f}, .014f, rough, {.sides = 8, .uv = {3.1f * k, 0}});
    };
    kerb({-w, d - .05f, 0}, {w, d - .05f, 0}, 1);
    kerb({-w, -d + .05f, 0}, {w, -d + .05f, 0}, 2);
    kerb({w - .05f, -d + .1f, 0}, {w - .05f, d - .1f, 0}, 3);
    kerb({-w + .05f, -d + .1f, 0}, {-w + .05f, -.09f, 0}, 4);
    kerb({-w + .05f, .09f, 0}, {-w + .05f, d - .1f, 0}, 5);
    block(a.offset(0, 0, -.16f), {width - .12f, depth - .12f, .2f}, .01f, rough, {.sides = 4});
    // Runnel that carries the waste water past the kerb.
    for (float s : {-1.f, 1.f}) block(a.offset(-w - .3f, s * .085f, -.12f), {.66f, .05f, .2f}, .012f, rough, {.sides = 4, .uv = {7 + s, 0}});
    a.box({-w - .3f, 0, -.03f}, {.66f, .14f, .1f}, concrete, .004f);
    // Standing water where the slab dips.
    kit.group("Spill", wet).add(sheet(24, 4, film, wet, {1, 1}, {}, [&](float u, float v) {
        float th = -kTwoPi * u, reach = (.27f + .07f * std::sin(3 * th + 1)) * v;
        return Vec3{1.25f * reach * std::cos(th), reach * std::sin(th), fall(.2f, .2f) - .0085f};
    }));

    Frame p = kit.group("Standpipe", pipe);
    int running = r.range_int(0, taps - 1);
    if (wall) {
        block(kit.group("Tap wall", slab).offset(0, -.36f, .02f), {width - .36f, .17f, .84f}, .02f, rough, {.sides = 8, .uv = {11, 0}});
        for (int k = 0; k < taps; ++k) {
            float x = (k - .5f * (taps - 1)) * .34f;
            bib_tap(p.offset(x, -.275f, .7f), brass, k == running, film, wet);
            turn(p.offset(x, -.276f, .7f).local(rx(-kHalfPi)), {{.026f, 0}, {.024f, .005f}, {.011f, .006f}}, zinc, {.sides = 14, .uv = {0, kRaised}});
        }
        tube(p, {{w - .28f, -.5f, -.1f}, {w - .28f, -.5f, .5f}, {w - .28f, -.5f, .74f}, {w - .32f, -.47f, .79f}, {w - .38f, -.42f, .8f}}, .0165f, zinc, 10, 4);
    } else {
        block(kit.group("Tap post", slab).offset(0, -.2f, .02f), {.2f, .2f, .98f}, .025f, rough, {.sides = 8, .uv = {11, 0}});
        for (int k = 0; k < taps; ++k) {
            float yaw = taps == 1 ? 0 : k * kTwoPi / taps;
            Frame q = p.offset(0, -.2f, .78f).local(rz(yaw));
            bib_tap(q.offset(0, .1f, 0), brass, k == running, film, wet);
        }
        tube(p, {{.02f, -.32f, -.1f}, {.02f, -.32f, .5f}, {.02f, -.318f, .9f}, {.015f, -.29f, .95f}}, .0165f, zinc, 10, 4);
    }
    // One can stands under the open tap.
    M yellow = kit.plastic("can_yellow", {.5f, .31f, .025f}, .58f);
    float x = wall ? (running - .5f * (taps - 1)) * .34f : 0;
    jerrycan(kit.group("Can under the tap", can).offset(x - .094f, wall ? -.15f : .02f, fall(x, -.1f) - .004f).local(rz(r.range(-.12f, .12f))), seed.child("can"), yellow);
    return kit.finish(620, 3);
}
} // namespace

SIERRA_DEFINE_ASSET("communal_tap_stand", "utility.water_point", "Public water taps over a kerbed concrete apron with a runnel", generate)
