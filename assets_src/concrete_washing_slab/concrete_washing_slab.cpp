#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Communal laundry slab: sloping scrub boards either side of a drain. Parameters: length in metres (1.4 to 4).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "concrete_washing_slab", "utility.water_point", seed, env);
    auto slab = kit.part("Washing slab", "utility.water_point"), goods_part = kit.part("Washing things", "object.household"), wet = kit.part("Water", "object.household");
    float length = clampf(in.get_float("length", 2.4f), 1.4f, 4), w = length / 2, d = .82f;
    Rng r(seed.child("slab"));
    M base = kit.concrete("slab_concrete", {.225f, .212f, .185f}, .2f), washed = kit.concrete("scrubbed_concrete", {.27f, .256f, .226f}, .46f);
    Frame f = kit.group("Slab", slab);
    block(f.offset(0, 0, -.2f), {length + .3f, 2 * d + .24f, .285f}, .022f, base, {.sides = 8});
    // Two benches with cast ribs that slope towards the middle drain.
    int bays = std::max(1, int(std::lround(length / .8f)));
    for (float s : {-1.f, 1.f})
        for (int k = 0; k < bays; ++k) {
            float bay = length / bays, x0 = -w + k * bay + .03f, x1 = x0 + bay - .06f;
            auto surface = [&](float u, float v) {
                float y = lerpf(.2f, .72f, v), rib = .007f * safe_pow(std::max(0.f, std::sin(kTwoPi * v * 9)), .7f) * bump(v, .5f, .44f) * bump(u, .5f, .47f);
                return Vec3{s > 0 ? lerpf(x1, x0, u) : lerpf(x0, x1, u), s * y, .3f + .22f * v + rib};
            };
            f.add(sheet(10, 72, washed, slab, {bay, .57f}, {3.f * k + s, kRaised}, surface));
            Frame b = f;
            for (float x : {x0 - .012f, x1 + .012f}) {
                const Vec3 cheek[]{{x, s * .17f, .02f}, {x, s * .75f, .02f}, {x, s * .75f, .56f}, {x, s * .17f, .33f}};
                for (float side : {-.018f, .018f}) {
                    std::vector<Vec3> q;
                    for (Vec3 p : cheek) q.push_back(p + X * side);
                    if (side * s < 0) std::reverse(q.begin(), q.end());
                    std::reverse(q.begin(), q.end());
                    b.poly(q, base);
                }
                b.beam({x, s * .17f, .33f}, {x, s * .75f, .56f}, .037f, .01f, base, Z, .003f);
                b.box({x, s * .75f, .29f}, {.037f, .012f, .54f}, base, .003f);
                b.box({x, s * .17f, .175f}, {.037f, .012f, .31f}, base, .003f);
            }
            b.box({(x0 + x1) / 2, s * .735f, .29f}, {bay, .05f, .54f}, base, .008f, .1f * k);
            b.box({(x0 + x1) / 2, s * .205f, .18f}, {bay - .06f, .035f, .24f}, base, .006f, -.1f * k);
        }
    // Central drain: wet channel, a film of suds and an outlet pipe.
    f.box({0, 0, .078f}, {length + .06f, .3f, .02f}, washed, .003f);
    kit.group("Water film", wet).add(sheet(30, 3, mat_id(B::ShallowWater), wet, {1, 1}, {}, [&](float u, float v) {
        float x = lerpf(-w, w, u), half = .09f + .035f * gradient_noise({x * 2.3f, 1.7f, 0});
        return Vec3{x, (2 * v - 1) * half, .0905f};
    }));
    turn(f.offset(-w - .14f, 0, .062f).local(ry(-kHalfPi)), {{.035f, -.05f}, {.035f, .12f}, {.031f, .12f}, {.031f, -.05f}}, kit.plastic("drain_pipe", {.25f, .24f, .22f}, .35f), {.sides = 16});

    // Things left mid-wash.
    Frame g = kit.group("Washing things", goods_part);
    M soap = kit.plain("bar_soap", B::DarkInterior, {.5f, .36f, .13f}, .55f, .5f), cloth = kit.cloth("wet_cloth", household_colour(r.range_int(0, 7)));
    float x = r.range(-.5f, .5f) * w;
    block(g.offset(x, .62f, .476f).local(rx(.39f)), {.085f, .05f, .028f}, .009f, soap, {.sides = 8});
    Vec3 n = r.unit_sphere() * 9;
    auto heap = sheet(20, 18, cloth, goods_part, {.42f, .5f}, {}, [&](float u, float v) {
        float a = u - .5f, b = v - .5f, y = -.44f + .42f * b;
        float rim = 1 - smoothstep(.12f, .5f, std::sqrt(a * a + b * b)), lump = .075f * rim * (1 + 1.1f * gradient_noise({a * 5, b * 5, n.x}));
        return Vec3{x * -.6f + .36f * a + .03f * gradient_noise({b * 6, n.y, 0}), y, .3f + .22f * (std::abs(y) - .2f) / .52f + .012f + std::max(0.f, lump)};
    });
    heap.double_sided = true;
    g.add(heap);
    basin(kit.group("Basin", goods_part).offset(w + .02f, .5f, .082f), .26f, .15f, kit.plastic("basin", household_colour(r.range_int(0, 7)), .5f));
    return kit.finish(1350 * length / 2.4f, 3.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_washing_slab", "utility.water_point", "Concrete laundry slab with ribbed scrub boards and a wet drain", generate)
