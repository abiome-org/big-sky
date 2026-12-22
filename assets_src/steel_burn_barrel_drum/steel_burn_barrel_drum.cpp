#include "../jerrycan_water_cluster/litter.hpp"

namespace {
using namespace goods;

// Open drum used for burning waste, raised on bricks, with ash raked out at its foot. Parameter: ash (0 to 1).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "steel_burn_barrel_drum", "object.debris", seed, env);
    auto part = kit.part("Barrel", "object.debris"), waste = kit.part("Ash and waste", "object.debris");
    Rng r(seed.child("barrel"));
    float ash = clampf(in.get_float("ash", .8f), 0, 1), s = kit.salt("scorch");
    // Fire strips the paint from the middle up. Below it the drum rusts, and holes punched for draught glow black.
    M burnt = kit.skin("scorched_steel", B::DarkPaintedWood, {.1f, .045f, .026f}, .15f, .9f, [s](Vec2 p) {
        float broad = cloud(p, 4, s), fine = noise(p, 80, 80, s + 1), run = noise(p, 40, 3, s + 2), z = p.y;
        Vec3 rust = lerp({.05f, .022f, .015f}, {.2f, .078f, .028f}, saturate(.45f + broad + .5f * fine + .5f * run));
        Vec3 paint = Vec3{.03f, .06f, .12f} * (1 + .3f * broad);
        float bare = smoothstep(-.1f, .15f, z - .12f + .5f * broad + .15f * fine), pale = bump(z + .25f * broad, .5f, .24f), soot = smoothstep(.62f, .86f, z + .3f * broad + .1f * run);
        Vec3 c = lerp(paint, rust, bare);
        c = lerp(c, {.2f, .15f, .12f}, .5f * pale * bare); // heat-whitened scale
        c = lerp(c, {.012f, .011f, .01f}, .85f * soot);
        float hole = 1 - smoothstep(.016f, .019f, length(Vec2{std::remainder(p.x, .3f), z - .1f}));
        hole = std::max(hole, 1 - smoothstep(.016f, .019f, length(Vec2{std::remainder(p.x + .15f, .3f), z - .22f})));
        return Skin{lerp(c, Vec3(.003f), hole), lerpf(.16f, .02f, soot), .92f, 0, {.12f * fine, .12f * noise(p, 75, 75, s + 4)}};
    });
    M char_ = kit.plain("char", B::DarkInterior, {.012f, .011f, .01f}, .02f, .95f);
    M grey = kit.skin("ash", B::DampSoil, {.2f, .195f, .185f}, .2f, .95f, [s](Vec2 p) {
        float broad = cloud(p, 8, s + 5), chip = noise(p, 90, 90, s + 6);
        return Skin{lerp(Vec3{.12f, .115f, .106f} * (1 + .3f * broad), Vec3(.014f), smoothstep(.12f, .3f, chip + .4f * broad)), .15f, .95f, 0, {.5f * chip, .5f * noise(p, 85, 85, s + 7)}};
    });
    M clay = kit.skin("brick", B::DarkInterior, {.185f, .053f, .026f}, .3f, .93f, [s](Vec2 p) { return Skin{lerp(Vec3{.185f, .053f, .026f}, Vec3(.02f), saturate(.3f + 1.4f * cloud(p, 9, s + 9))), .2f, .93f, 0, {.3f * noise(p, 200, 200, s + 10), 0}}; });
    Frame f = kit.group("Barrel", part);
    for (int k = 0; k < 3; ++k) {
        float a = kTwoPi * k / 3 + .4f, yaw = r.range(-.3f, .3f);
        block(f.local(at(.2f * std::cos(a), .2f * std::sin(a), -.015f) * rz(a + yaw)), {.215f, .1025f, .065f}, .004f, clay, {.sides = 4, .uv = {float(k), kRaised}});
    }
    float tip = r.range(-.03f, .03f), turned = r.range(0, 6);
    Mat4 pose = at(0, 0, .05f) * rx(tip) * rz(turned);
    drum(f.local(pose), seed.child("drum"), burnt, char_, {.lid = false, .dent = .8f});
    // Half-burnt waste inside.
    Frame g = kit.group("Ash", waste);
    auto level = sheet(20, 8, grey, waste, {1.6f, .27f}, {}, [&](float u, float v) {
        float a = kTwoPi * u, d = .275f * (1 - v);
        return Vec3{d * std::cos(a), d * std::sin(a), .6f + .05f * (1 - sqr(d / .275f)) + .03f * gradient_noise({7 * d * std::cos(a), 7 * d * std::sin(a), s})};
    }, true);
    for (size_t i = 0; i < level.positions.size(); ++i) level.uvs[i] = {level.positions[i].x, level.positions[i].y};
    g.add(level);
    M stick = kit.skin("charred_wood", B::DarkInterior, {.03f, .025f, .02f}, .04f, .95f, [s](Vec2 p) {
        float k = smoothstep(-.1f, .2f, cloud(p, 5, s + 12));
        return Skin{lerp(Vec3{.014f, .012f, .011f}, Vec3{.12f, .085f, .055f}, k), lerpf(.02f, .2f, k), .95f, 0, {.4f * noise(p, 60, 30, s + 13), .4f * noise(p, 30, 60, s + 14)}};
    });
    for (int k = 0; k < 6; ++k) {
        // Each stick rests on the rim.
        float a = r.range(0, 6), past = r.range(.9f, 1.6f), b = a + r.range(2.2f, 4), thick = r.range(.009f, .021f);
        Vec3 foot{.16f * std::cos(b), .16f * std::sin(b), .58f}, rim{.25f * std::cos(a), .25f * std::sin(a), .955f};
        bar(g, foot, lerp(foot, rim, past), thick, stick, 7);
    }
    Litter kinds = litter(kit, waste, false);
    for (int k = 0; k < 9; ++k) {
        float a = r.range(0, 6), d = .1f * std::sqrt(r.uniform()), yaw = r.range(0, 6), tip = r.range(-.6f, .6f), shade = r.range(.08f, .8f);
        auto& pool = k % 3 ? kinds.flat : kinds.small;
        int pick = r.range_int(0, int(pool.size()) - 1);
        kit.put(pool[pick], at(d * std::cos(a), d * std::sin(a), .67f) * rz(yaw) * ry(tip) * Mat4::scale(Vec3(.62f)), Vec3(shade));
    }
    if (ash > .02f) {
        float way = r.range(0, 6), size = .32f + .3f * ash;
        Vec2 c{.42f * std::cos(way), .42f * std::sin(way)};
        auto spill = sheet(26, 9, grey, waste, {1, 1}, {}, [&](float u, float v) {
            float a = kTwoPi * u, d = size * (1 - v), edge = size * (.72f + .5f * gradient_noise({1.6f * std::cos(a), 1.6f * std::sin(a), s}));
            return Vec3{c.x + d * std::cos(a), c.y + d * std::sin(a), .055f * ash * (1 - sqr(d / edge)) + .012f * gradient_noise({16 * d * std::cos(a), 16 * d * std::sin(a), s}) - .012f};
        }, true);
        for (size_t i = 0; i < spill.positions.size(); ++i) spill.uvs[i] = {spill.positions[i].x, spill.positions[i].y};
        geom_ops::compute_tangents(spill);
        g.add(spill);
        for (int k = 0; k < 8; ++k) {
            float a = r.range(0, 6), d = r.range(.2f, .8f), yaw = r.range(0, 6), shade = r.range(.06f, .6f);
            auto& pool = k % 2 ? kinds.flat : kinds.small;
            int pick = r.range_int(0, int(pool.size()) - 1);
            kit.put(pool[pick], at(c.x + d * std::cos(a), c.y + d * std::sin(a), .0f) * rz(yaw), Vec3(shade));
        }
    }
    return kit.finish(28, 2.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("steel_burn_barrel_drum", "object.debris", "Scorched burn barrel on bricks with raked-out ash", generate)
