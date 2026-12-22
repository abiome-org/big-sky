#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Tied bundles of reinforcing bar along X on timber bearers. Parameters: length in metres (2.5 to 6), bundles (1 to 3).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "bundled_rebar_steel", "object.industrial", seed, env);
    auto part = kit.part("Bars", "object.industrial"), bearer = kit.part("Bearers", "object.industrial");
    float length_ = clampf(in.get_float("length", 4.4f), 2.5f, 6);
    int bundles = int(clampf(in.get_float("bundles", 2), 1, 3));
    Rng r(seed.child("bars"));
    float s = kit.salt("bar");
    // Rolled ribs, with fresh oxide over blue mill scale.
    M steel = kit.skin("ribbed_bar", B::DarkPaintedWood, {.13f, .06f, .035f}, .18f, .8f, [s](Vec2 p) {
        float broad = cloud(p, 2, s), fine = noise(p, 70, 70, s + 1), rust = saturate(.62f + 1.1f * broad + .4f * fine);
        return Skin{lerp(Vec3{.05f, .05f, .056f}, lerp(Vec3{.085f, .036f, .021f}, Vec3{.24f, .1f, .04f}, saturate(.5f + fine + broad)), rust), lerpf(.1f, .2f, rust), lerpf(.5f, .92f, rust), .5f * (1 - rust), {0, .55f * std::sin(p.y * 560 + 120 * p.x)}};
    });
    M wire = kit.steel("tie_wire", .4f, {.2f, .2f, .2f}), wood = kit.timber("bearer_wood", {.2f, .135f, .08f}), tag = kit.plastic("mill_tag", {.5f, .33f, .02f}, .5f);
    Frame dunnage = kit.group("Bearers", bearer);
    for (int k = 0; k < 3; ++k) {
        float x = (k - 1) * .34f * length_ + r.range(-.06f, .06f), yaw = r.range(-.05f, .05f), w = .18f * bundles + .2f;
        dunnage.weathered_timber(seed.child("bearer", k), {x - w * yaw, -w, .035f}, {x + w * yaw, w, .035f}, {.045f, .045f}, wood);
    }
    Frame f = kit.group("Bars", part);
    for (int b = 0; b < bundles; ++b) {
        float cy = (b - .5f * (bundles - 1)) * .33f, radius = b == 1 ? .0065f : .008f, shift = r.range(-.15f, .15f), yaw = r.range(-.02f, .02f), base = .08f;
        Vec3 n = r.unit_sphere() * 7;
        // Hexagonal packing in a lens-shaped section. Bars splay beyond the outer ties.
        int rows = 6, count = 0;
        for (int j = 0; j < rows; ++j) {
            int across = 9 - std::abs(j - 1) - (j > 2 ? j - 2 : 0);
            for (int i = 0; i < across; ++i, ++count) {
                float y = (i - .5f * (across - 1)) * 2.25f * radius + r.range(-.002f, .002f), z = base + radius + j * 1.9f * radius, end = r.range(-.05f, .05f), start = r.range(-.05f, .05f);
                bool top = j >= 4 || i == 0 || i == across - 1;
                float loose = r.chance(.12f) && top ? r.range(-.18f, .18f) : 0, droop = r.range(.4f, 1);
                std::vector<Vec3> path;
                for (int k = 0; k <= 6; ++k) {
                    float t = k / 6.f, x = lerpf(-length_ / 2 + start, length_ / 2 + end, t) + shift, out_ = smoothstep(.76f, 1, std::abs(2 * t - 1));
                    float splay = 1 + 1.1f * out_, wave = .006f * gradient_noise({x * 1.4f, 3.f * i + n.x, 5.f * j + n.y});
                    path.push_back({x, cy + yaw * x + y * splay + wave + loose * (t > .5f ? out_ : 0), std::max(.004f + radius, z * (1 - .5f * droop * out_ * (1 - .1f * j)) + wave)});
                }
                tube(f, path, radius, steel, 5, 1, r.range(-.4f, .4f));
            }
        }
        for (float x : {-.36f, -.12f, .13f, .36f}) {
            std::vector<Vec3> loop;
            for (int k = 0; k <= 10; ++k) {
                float a = kTwoPi * k / 10;
                loop.push_back({x * length_ + shift + .008f * std::sin(a), cy + yaw * x * length_ + radius * 10.6f * std::cos(a), base + radius * 6.1f + radius * 6.3f * std::sin(a)});
            }
            tube(f, loop, .0025f, wire, 5, 1);
        }
        f.box({-.36f * length_ + shift, cy + .09f, base + .02f}, {.05f, .003f, .08f}, tag, .001f, .3f * b);
    }
    // Offcuts and a coil of tie wire.
    for (int k = 0; k < 3; ++k) {
        float x = r.range(-1.2f, 1.2f), y = .3f + .2f * bundles + r.range(0, .3f), a = r.range(-.6f, .6f), len = r.range(.3f, .9f);
        tube(f, {{x, y, .004f}, {x + len * std::cos(a), y + len * std::sin(a), .006f}}, .007f, steel, 6, 1);
    }
    std::vector<Vec3> coil;
    for (int k = 0; k <= 60; ++k) {
        float a = kTwoPi * k / 12, rad = .11f + .008f * std::sin(k * 2.1f);
        coil.push_back({.3f * length_ + rad * std::cos(a), .42f + .2f * bundles + rad * std::sin(a), .004f + .012f * (.5f + .5f * std::sin(k * 1.3f))});
    }
    tube(f, coil, .0018f, wire, 5, 1);
    return kit.finish(260.f * bundles, 4);
}
} // namespace

SIERRA_DEFINE_ASSET("bundled_rebar_steel", "object.industrial", "Tied bundles of ribbed reinforcing bar on bearers", generate)
