#include "../jerrycan_water_cluster/litter.hpp"

namespace {
using namespace goods;

// Painted drum used as a street bin, slung between posts, with rubbish spilling over. Parameters: fill (0 to 1.3), color,
// text lettered on the side.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "street_trash_bin_drum", "object.debris", seed, env);
    auto part = kit.part("Bin", "object.debris"), waste = kit.part("Rubbish", "object.debris");
    Rng r(seed.child("bin"));
    float fill = clampf(in.get_float("fill", 1.05f), 0, 1.3f), s = kit.salt("paint");
    std::string color = in.get_string("color", ""), text = in.get_string("text", "KEEP CLEAN");
    int hue = color == "green" ? 0 : color == "blue" ? 1 : color == "yellow" ? 2 : r.range_int(0, 2);
    constexpr Vec3 paints[]{{.02f, .15f, .055f}, {.018f, .085f, .27f}, {.45f, .25f, .015f}};
    Vec3 rgb = paints[hue], ink = hue == 2 ? Vec3{.02f, .02f, .02f} : Vec3{.55f, .54f, .5f};
    float girth = kTwoPi * .2925f; // the loft measures u from +X, so +Y is a quarter turn on
    float shift = Rng(seed.child("drum")).unit_sphere().y * 23;
    M paint = kit.skin("lettered_drum", B::DarkPaintedWood, rgb, .35f, .4f, [=](Vec2 p) {
        float broad = cloud(p, 2.8f, s), chips = cloud(p, 13, s + 1) + .5f * noise(p, 70, 70, s + 2), run = noise(p, 50, 3, s + 3);
        float bare = smoothstep(.56f, .64f, .34f + .8f * chips + .5f * broad + .2f * smoothstep(.12f, 0, p.y)), halo = smoothstep(.3f, .7f, .34f + .6f * chips + .5f * broad + .35f * run);
        // Seen from outside, u climbs to the right.
        Vec2 q = Vec2{p.x - shift - .25f * girth, p.y} + Vec2{noise(p, 12, 12, s + 4), noise(p, 12, 12, s + 5)} * .007f;
        float letter = lettering_centred(text, q, {0, .46f}, std::min(.095f, .62f / text_width(text, 1)), 1.15f);
        Vec3 c = lerp(rgb * (1 + .25f * broad), ink, .92f * letter);
        c = lerp(lerp(c, {.17f, .075f, .03f}, .5f * halo), lerp(Vec3{.06f, .027f, .017f}, Vec3{.2f, .08f, .03f}, saturate(.5f + run + .4f * chips)), bare);
        float grime = saturate(.55f * std::exp(-std::max(0.f, p.y) / .1f) + .15f + .3f * broad);
        return Skin{lerp(c, {.14f, .1f, .065f}, .7f * grime), lerpf(.35f, .17f, bare), lerpf(.42f, .9f, std::max(bare, grime)), 0, {.1f * bare * noise(p, 110, 110, s + 6), .1f * bare * noise(p, 110, 110, s + 7)}};
    });
    M steel = kit.enamel("post_enamel", {.05f, .055f, .055f}, .1f, .45f), inside = kit.steel("inside", .85f);
    Frame f = kit.group("Bin", part);
    for (float x : {-1.f, 1.f}) {
        bar(f, {x * .37f, 0, -.05f}, {x * .37f, 0, .8f}, .024f, steel, 12);
        turn(f.offset(x * .37f, 0, .8f), {{.024f, 0}, {.02f, .012f}, {0, .018f}}, steel, {.sides = 12, .uv = {0, kRaised}});
        bar(f, {x * .28f, 0, .6f}, {x * .4f, 0, .6f}, .013f, steel, 9);
    }
    // Slung low between the posts and tipped a little to the street.
    Mat4 pose = at(0, 0, .6f) * rx(r.range(-.1f, -.02f)) * at(0, 0, -.52f);
    drum(f.local(pose), seed.child("drum"), paint, inside, {.lid = false, .dent = .7f});
    if (fill > .02f) {
        float level = .85f * std::min(fill, 1.f);
        M core = kit.film("core", {.03f, .03f, .032f}, .05f, .5f);
        Vec3 n = r.unit_sphere() * 7;
        kit.group("Core", waste).local(pose).add(sheet(20, 7, core, waste, {1.6f, .27f}, {0, kRaised}, [&](float u, float v) {
            float a = kTwoPi * u, d = .275f * (1 - v);
            return Vec3{d * std::cos(a), d * std::sin(a), level - .06f + .1f * std::max(0.f, fill - .7f) * v + .07f * gradient_noise({9 * d * std::cos(a) + n.x, 9 * d * std::sin(a), n.y})};
        }, true));
        Litter kinds = litter(kit, waste, true);
        for (int k = 0; k < 2 && fill > .8f; ++k) {
            float yaw = r.range(0, 6), tip = r.range(-.35f, .35f);
            kit.put(kinds.sacks[(k + hue) % 3], pose * at(k ? .1f : -.08f, k ? .06f : -.08f, level - .06f + .02f * k) * rz(yaw) * rx(tip) * Mat4::scale(Vec3(.62f)));
        }
        for (int k = 0; k < 24; ++k) {
            float a = r.range(0, 6.28f), d = .24f * std::sqrt(r.uniform()), yaw = r.range(0, 6), tip = r.range(-.8f, .8f), up = r.range(0, .09f), shade = r.range(.7f, 1.1f);
            auto& pool = k % 2 ? kinds.flat : kinds.small;
            int pick = r.range_int(0, int(pool.size()) - 1);
            kit.put(pool[pick], pose * at(d * std::cos(a), d * std::sin(a), level + up * fill) * rz(yaw) * ry(tip) * Mat4::scale(Vec3(.8f)), Vec3(shade));
        }
        for (int k = 0; k < int(13 * fill * fill); ++k) {
            float a = r.range(0, 6.28f), d = r.range(.38f, .95f), yaw = r.range(0, 6), shade = r.range(.7f, 1.1f);
            auto& pool = k % 3 ? kinds.flat : kinds.small;
            int pick = r.range_int(0, int(pool.size()) - 1);
            kit.put(pool[pick], at(d * std::cos(a), d * std::sin(a), -.004f) * rz(yaw), Vec3(shade));
        }
    }
    return kit.finish(32, 2.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("street_trash_bin_drum", "object.debris", "Lettered drum used as a street litter bin", generate)
