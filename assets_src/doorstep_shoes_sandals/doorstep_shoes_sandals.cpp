#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Half width of a right sole, for t from heel (0) to toe (1), and the bend of its centre line.
float sole_half(float t) { return .5f * (.062f + .036f * smoothstep(.35f, .72f, t) - .012f * bump(t, .42f, .3f)) * safe_pow(1 - safe_pow(std::abs(2 * t - 1), 5), .5f); }
float even(float s) { return .5f - .5f * std::cos(kPi * s); } // crowds samples towards heel and toe
float sole_bend(float t) { return .012f * std::sin(kPi * (t - .15f)) - .01f * t * t; }

void slab(Frame f, float length, float lift, float thick, M top, M side, float spring) {
    auto rise = [&](float t) { return spring * sqr(std::max(0.f, t - .72f) / .28f) * .03f; };
    constexpr int n = 22;
    f.add(sheet(6, n, top, f.part, {.1f, length}, {0, kRaised}, [&](float u, float s) {
        float t = even(s), w = sole_half(t);
        return Vec3{sole_bend(t) + (2 * u - 1) * w, (t - .5f) * length, lift + thick + rise(t) - .003f * (1 - sqr(2 * u - 1)) * bump(t, .2f, .25f)};
    }));
    for (float s : {-1.f, 1.f})
        f.add(sheet(n, 2, side, f.part, {length, thick}, {}, [&](float u, float v) {
            float t = even(s > 0 ? u : 1 - u), w = sole_half(t);
            return Vec3{sole_bend(t) + s * w * (1 + .05f * std::sin(kPi * v)), (t - .5f) * length, lift + rise(t) + thick * v};
        }));
}
void flip_flop(Frame f, float length, M foam, M edge, M strap) {
    slab(f, length, 0, .017f, foam, edge, .4f);
    Vec3 toe{sole_bend(.8f) - .008f, .29f * length, .018f};
    for (float s : {-1.f, 1.f}) {
        Vec3 end{sole_bend(.42f) + s * sole_half(.42f) * .93f, -.09f * length, .016f};
        std::vector<SweepKnot> k{{toe}, {toe + Vec3{s * .006f, -.012f, .022f}, Vec2(1.1f)}, {(toe + end) * .5f + Vec3{s * .017f, 0, .043f}, Vec2(1.6f)}, {end + Vec3{s * .003f, .012f, .022f}, Vec2(1.3f)}, {end}};
        const Vec2 band[]{{.0045f, -.0012f}, {.0045f, .0012f}, {-.0045f, .0012f}, {-.0045f, -.0012f}};
        f.add(geom_ops::sweep_profile(band, k, {.up = Z, .steps_per_span = 4, .cap_ends = true, .material = strap, .part = f.part}));
    }
}
void slide(Frame f, float length, M foam, M edge, M strap) {
    slab(f, length, 0, .02f, foam, edge, .3f);
    for (float side : {0.f, 1.f})
        f.add(sheet(14, 5, strap, f.part, {.17f, .08f}, {0, kRaised}, [&](float u, float v) {
            float t = lerpf(.5f, .76f, v), a = side ? 1 - u : u, th = kPi * a, w = sole_half(t) + .004f - .003f * side;
            return Vec3{sole_bend(t) - w * std::cos(th), (t - .5f) * length, .012f + (.052f - .01f * v - .003f * side) * safe_pow(std::sin(th), .6f)};
        }));
}
// Closed shoe: a trainer, or an ankle boot when `shaft` is above zero.
void shoe(Frame f, float length, float shaft, M upper, M sole, M lining, M lace) {
    slab(f, length, 0, .026f, sole, sole, .5f);
    constexpr int n = 24, m = 16;
    auto crest = [&](float t) { return .026f + lerpf(.068f + shaft, .04f, smoothstep(.36f, .78f, t)) * safe_pow(1 - safe_pow(std::max(0.f, t - .55f) / .45f, 3.4f), .5f) + .012f * bump(t, .02f, .12f); };
    for (bool inner : {false, true})
        f.add(sheet(m, n, inner ? lining : upper, f.part, {.22f, length}, {0, kRaised}, [&](float u, float s) {
            float t = even(s), a = inner ? 1 - u : u, th = kPi * a, open = 1 - smoothstep(.4f, .5f, t), w = sole_half(std::clamp(t, .0015f, .9985f)) * 1.02f + .002f;
            float up = crest(t);
            // The throat is left open: the walls stop short of the middle and stand up.
            float arch = safe_pow(std::sin(th), .55f), x = -std::cos(th);
            x = lerpf(x, std::copysign(std::max(std::abs(x), .62f), x + 1e-5f), open);
            float z = .02f + (up - .02f) * lerpf(arch, saturate(1.7f * std::sin(th)), open), in = inner ? .003f : 0;
            float heel = t < .06f ? smoothstep(0, .06f, t) : 1;
            return Vec3{sole_bend(t) + x * (w - in) * lerpf(1, .82f, smoothstep(.03f, .1f + shaft, z) * open), (t - .5f) * length + .004f * (1 - heel) + in * (t < .5f ? 1 : -1), z - in};
        }));
    for (int k = 0; k < 4; ++k) {
        float t = .47f + .055f * k, z = crest(t) + .002f, y = (t - .5f) * length;
        tube(f, {{sole_bend(t) - .02f, y - .006f, z - .008f}, {sole_bend(t), y, z}, {sole_bend(t) + .02f, y + .006f, z - .008f}}, .0022f, lace, 5, 3);
    }
}

// Footwear taken off at a threshold, toes mostly towards -Y. Parameters: pairs (1 to 10), mat (1 adds a reed mat).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "doorstep_shoes_sandals", "object.household", seed, env);
    auto part = kit.part("Footwear", "object.household");
    int pairs = std::clamp(int(in.get_float("pairs", 5)), 1, 10);
    Rng r(seed.child("shoes"));
    M black = kit.plastic("black_foam", {.022f, .022f, .024f}, .04f, .75f), white = kit.plastic("white_foam", {.5f, .49f, .45f}, .6f, .7f);
    if (in.get_float("mat", 0) > .5f) {
        M reed = kit.cloth("reed_mat", {.33f, .22f, .1f}, {.16f, .045f, .03f}, -.09f);
        kit.group("Reed mat", part).add(sheet(20, 12, reed, part, {1.1f, .6f}, {}, [&](float u, float v) {
            return Vec3{(u - .5f) * 1.1f, (v - .5f) * .6f, .006f + .008f * std::abs(gradient_noise({u * 3, v * 2, 4.2f}))};
        }));
    }
    float x = -.15f * (pairs - 1);
    for (int k = 0; k < pairs; ++k) {
        int kind = r.range_int(0, 9), hue = r.range_int(0, 7);
        float size = r.range(.8f, 1.08f), length = .27f * size, yaw = kPi + r.range(-.4f, .4f), row = r.range(-.09f, .09f) + .15f * float(k % 2);
        if (r.chance(.25f)) size *= .72f, length *= .72f; // a child's
        std::string id = std::to_string(k);
        M hueful = kit.plastic("strap_" + id, household_colour(hue), .5f, .5f), leather = kit.plastic("leather_" + id, hue % 2 ? Vec3{.055f, .03f, .017f} : Vec3{.03f, .028f, .027f}, .2f, .55f);
        for (int side = 0; side < 2; ++side) {
            float turn_out = r.range(-.22f, .22f), dx = r.range(-.012f, .025f), dy = r.range(-.05f, .05f);
            bool over = kind < 5 && r.chance(.12f);
            Mat4 pose = at(x + (side ? -1 : 1) * (.058f + dx), row + dy, over ? .021f : -.002f) * rz(yaw + turn_out) * Mat4::scale({side ? -size : size, size, size});
            if (over) pose = pose * ry(kPi);
            Frame f = kit.group("Pair", part).local(pose);
            if (kind < 5) flip_flop(f, .27f, k % 2 ? hueful : black, k % 3 ? white : black, k % 2 ? black : hueful);
            else if (kind < 7) slide(f, .27f, black, k % 2 ? white : black, hueful);
            else shoe(f, .28f, kind == 9 ? .065f : 0, kind == 8 ? hueful : leather, kind == 8 ? white : black, black, white);
        }
        x += r.range(.25f, .36f);
    }
    return kit.finish(.5f * pairs, 1.5f);
}
} // namespace

SIERRA_DEFINE_ASSET("doorstep_shoes_sandals", "object.household", "Flip-flops, slides, trainers and boots left at a door", generate)
