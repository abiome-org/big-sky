#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

enum Garment { Shirt, Trousers, Towel, Dress, Bedsheet };

// Cloth hung over a line along X at height `top`, folded once. The hem swings and the folds deepen downward.
struct Hanging {
    Kit& kit;
    PartId part;
    void panel(Frame f, Seed key, float width, float drop, M mat, const std::function<Vec2(float)>& edges, float swing) const {
        Vec3 n = Rng(key).unit_sphere() * 13;
        int nx = std::clamp(int(width * 34), 8, 44), ny = std::clamp(int(drop * 18), 6, 26);
        auto m = sheet(nx, ny, mat, part, {width, drop}, {n.x * 3, n.y * 3}, [&](float u, float v) {
            Vec2 e = edges(1 - v);
            float x = lerpf(e.x, e.y, u), low = 1 - v;
            float fold = (.012f + .034f * low) * (std::sin(x * 27 + n.x) * .6f + 1.6f * gradient_noise({x * 6, low * 1.3f, n.y}));
            return Vec3{x + .02f * low * gradient_noise({x * 4, low * 3, n.z}), fold + swing * low * low, -drop * low + .012f * std::sin(9 * u + n.y) * low};
        });
        m.double_sided = true;
        f.add(m);
    }
    void hang(Frame f, Seed key, Garment kind, float w, M mat) const {
        Rng r(key);
        float swing = r.range(-.05f, .09f);
        auto whole = [&](float drop, std::function<Vec2(float)> edge) { panel(f, key, w, drop, mat, edge, swing); };
        switch (kind) {
        case Shirt: // pegged at the hem, so the sleeves dangle
            whole(.66f, [w](float t) { float b = .5f * w * (1 - .06f * std::sin(kPi * t)) * (t > .93f ? 1 - 4 * (t - .93f) : 1); return Vec2{-b, b}; });
            for (float s : {-1.f, 1.f})
                panel(f.offset(s * .46f * w, .004f, -.44f), key.child("sleeve", s > 0), .2f, .27f, mat, [s](float t) { float c = s * (.02f + .1f * t); return Vec2{c - .085f + .02f * t, c + .085f - .02f * t}; }, swing);
            break;
        case Trousers:
            whole(.3f, [w](float t) { float b = .5f * w * (1 + .1f * t); return Vec2{-b, b}; });
            for (float s : {-1.f, 1.f})
                panel(f.offset(s * .27f * w, 0, -.29f), key.child("leg", s > 0), .22f, .7f, mat, [w](float t) { float b = .27f * w * (1 - .28f * t); return Vec2{-b, b}; }, 1.5f * swing);
            break;
        case Dress:
            whole(1.02f, [w](float t) { float b = .5f * w * (.72f - .25f * std::exp(-sqr((t - .32f) / .12f)) + .55f * smoothstep(.3f, 1, t)); return Vec2{-b, b}; });
            break;
        default: { // folded over the line, with the rear fall shorter
            float drop = kind == Towel ? .62f : 1.12f;
            whole(drop, [w](float) { return Vec2{-w / 2, w / 2}; });
            panel(f.offset(0, -.012f, 0), key.child("rear"), w, .8f * drop, mat, [w](float) { return Vec2{-w / 2, w / 2}; }, -.4f * swing);
        }
        }
    }
};

// Parameters: length of the line in metres (2 to 6), load (0 to 1), tub (0 omits the washing tub).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "laundry_tub_drying_rack", "object.household", seed, env);
    auto frame = kit.part("Line posts", "object.household"), wash = kit.part("Laundry", "object.household"), tub = kit.part("Wash tub", "object.household");
    float length = clampf(in.get_float("length", 3.6f), 2, 6), load = saturate(in.get_float("load", .85f)), top = 1.78f;
    Rng r(seed.child("line"));
    M pole = kit.timber("pole", {.17f, .115f, .068f}), cord = kit.plain("cord", B::DarkInterior, {.16f, .15f, .12f}, .3f, .9f), peg = kit.timber("peg", {.36f, .25f, .14f}, .45f, .2f);
    Frame posts = kit.group("Posts", frame);
    float sag = .05f + .05f * load;
    auto line = [&](float x) { return top - sag * (1 - sqr(2 * x / length)); };
    for (float s : {-1.f, 1.f}) {
        float lean = r.range(.03f, .09f), tilt = r.range(-.04f, .04f);
        Vec3 foot{s * (length / 2 + lean * 1.1f), tilt, -.05f}, head{s * length / 2, 0, top + .09f};
        posts.weathered_timber(seed.child("post", s > 0), foot, head, {.034f, .031f}, pole, true, .018f);
        // A forked prop takes the pull of the line.
        posts.weathered_timber(seed.child("prop", s > 0), {s * (length / 2 + .62f), .16f * s, -.05f}, {s * (length / 2 + .015f), .02f * s, 1.3f}, {.021f, .02f}, pole, true, .02f);
        for (int k = 0; k < 3; ++k) turn(posts.offset(s * length / 2 + s * .003f, 0, top - .02f + .012f * k), {{.039f, -.004f}, {.043f, 0}, {.039f, .004f}}, cord, {.sides = 12, .crease = 2});
    }
    std::vector<Vec3> rope;
    for (int i = 0; i <= 12; ++i) {
        float x = length * (i / 12.f - .5f);
        rope.push_back({x, 0, line(x)});
    }
    tube(posts, rope, .0032f, cord, 6, 1);

    constexpr Vec3 dyes[]{{.5f, .49f, .45f}, {.045f, .075f, .2f}, {.36f, .045f, .04f}, {.05f, .19f, .2f}, {.45f, .27f, .05f}, {.21f, .045f, .16f}, {.035f, .035f, .04f}, {.1f, .2f, .06f}, {.5f, .3f, .28f}};
    M cloths[9];
    int shift = r.range_int(0, 8);
    for (int k = 0; k < 9; ++k) {
        Vec3 a = dyes[(k + shift) % 9], b = dyes[(3 * k + shift + 4) % 9];
        cloths[k] = k % 3 == 1 ? kit.cloth("cloth_" + std::to_string(k), a, b, k == 4 ? -.05f : .035f) : kit.cloth("cloth_" + std::to_string(k), a);
    }
    Hanging rack{kit, wash};
    Frame clothes = kit.group("Laundry", wash);
    float x = -length / 2 + .16f, limit = x + load * (length - .3f);
    for (int k = 0; x < limit && k < 14; ++k) {
        int pick = r.range_int(0, 9);
        Garment kind = pick < 4 ? Shirt : pick < 6 ? Trousers : pick < 7 ? Dress : pick < 9 ? Towel : Bedsheet;
        float w = kind == Shirt ? r.range(.44f, .58f) : kind == Trousers ? r.range(.36f, .44f) : kind == Dress ? r.range(.5f, .62f) : kind == Towel ? r.range(.42f, .6f) : r.range(1, 1.3f);
        float gap = r.range(.02f, .11f), slope = 0;
        if (x + w > length / 2 - .1f) break;
        float cx = x + w / 2;
        slope = std::atan2(line(cx + .2f) - line(cx - .2f), .4f);
        Frame f = clothes.offset(cx, 0, line(cx)).local(ry(-slope));
        rack.hang(f, seed.child("item", k), kind, w, cloths[k % 9]);
        for (float s : {-.4f, .4f}) clothes.box({cx + s * w, 0, line(cx + s * w) + .012f}, {.01f, .016f, .062f}, peg, .002f, s);
        x += w + gap;
    }

    if (in.get_float("tub", 1) > .5f) {
        // Zinc tub with the next load in grey water, and one wrung cloth over the rim.
        M zinc = kit.steel("zinc", .18f), suds = kit.plain("suds", B::DarkInterior, {.3f, .31f, .3f}, .3f, .12f);
        float a = r.range(.1f, .4f);
        Frame f = kit.group("Wash tub", tub).offset(-length / 2 + .95f, .78f, -.006f).local(rz(a));
        turn(f, {{0, .012f}, {.27f, .012f}, {.275f, 0}, {.285f, .002f}, {.315f, .1f}, {.32f, .104f}, {.322f, .112f}, {.355f, .245f}, {.366f, .25f}, {.366f, .262f}, {.352f, .262f}, {.345f, .245f}, {.31f, .1f}, {.28f, .018f}, {0, .016f}}, zinc, {.sides = 40, .crease = .7f});
        for (float s : {-1.f, 1.f}) tube(f, {{s * .356f, -.07f, .2f}, {s * .39f, -.055f, .215f}, {s * .39f, .055f, .215f}, {s * .356f, .07f, .2f}}, .006f, zinc, 7, 3);
        f.add(sheet(28, 5, suds, tub, {.3f, .3f}, {}, [&](float u, float v) {
            float th = -kTwoPi * u, d = .335f * v, lump = .045f * smoothstep(.1f, .6f, fbm({d * std::cos(th) * 6, d * std::sin(th) * 6, 3.3f}, 3) + .3f) * (1 - v * v);
            return Vec3{d * std::cos(th), d * std::sin(th), .205f + lump};
        }));
        auto drape = sheet(16, 16, cloths[2], wash, {.34f, .6f}, {}, [&](float u, float v) {
            float s = (v - .45f) * .56f, x0 = (u - .5f) * .32f * (1 - .25f * std::abs(s)), over = std::abs(s);
            float z = .268f - std::max(0.f, over - .02f) * (s < 0 ? .5f : .86f) + .014f * std::sin(x0 * 60 + s * 9);
            return Vec3{x0, -.36f - s * (s < 0 ? .75f : .35f) + .006f * std::sin(40 * x0), std::max(z, .01f)};
        });
        drape.double_sided = true;
        f.add(drape);
        M pail = kit.plastic("pail", household_colour(shift), .5f), bail = kit.steel("bail", .4f);
        bucket(kit.group("Pail", tub).offset(-length / 2 + 1.62f, .86f, -.004f), .15f, .27f, pail, bail, 1.25f);
    }
    return kit.finish(24, 4.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("laundry_tub_drying_rack", "object.household", "Washing on a line between two poles, with a zinc tub", generate)
