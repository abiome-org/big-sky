#pragma once

#include "life_common.hpp"

namespace life {
inline void flight(Body b, M wing, M tip, float s, float beat) {
    Vec3 elbow{-.022f, s * .153f, .031f + beat * .14f};
    Vec3 wrist{.042f, s * .299f, .062f + beat * .294f};
    Vec3 end{-.094f, s * .51f, .019f + beat * .568f};
    b.sweep(wing,
            {{{0, s * .032f, .038f}, .089f, .032f},
             {elbow, .091f, .021f},
             {wrist, .055f, .012f},
             {(wrist + end) * .5f, .043f, .007f},
             {end, .004f, .002f}},
            14, .016f, X);
    // The overlapping inner secondaries make a continuous trailing edge. The
    // tips of the outer primaries separate under load.
    for (int j = 0; j < 13; j++) {
        float u = j / 12.f;
        Vec3 root = j < 7 ? lerp(Vec3{.012f, s * .05f, .038f}, wrist, u * 1.94f) : wrist;
        Vec3 p = j < 7 ? root + Vec3{-.155f, .053f * s, -.017f} : lerp(wrist + Vec3{-.16f, s * .03f, -.021f}, end, (j - 6) / 6.f);
        b.sweep(j < 8 ? wing : tip, {{root, .014f, .004f}, {(root + p) * .5f, .025f, .004f}, {p, .006f, .001f}}, 7, 0,
                Vec3{.707f, -s * .707f, 0}, false);
    }
}

inline void birds(Scene& sc, Seed seed, const AssetParams& in, bool farm) {
    bool flying = !farm && in.get_string("mode") == "soaring";
    if (flying) sc.out.terrain_hint.enabled = false;
    auto species = in.get_string("species", flying ? "gull" : "pigeon");
    bool gull = species == "gull", crow = species == "crow";
    Rng group(seed.child("flock"));
    int lo = farm ? 4 : 2, hi = farm ? 7 : 5;
    int count = std::clamp(int(in.get_float("count", group.range_int(lo, hi))), lo, hi);
    M red = sc.dye("comb", {.41f, .018f, .008f});
    M dark = sc.dye("primary", {.021f, .022f, .025f});
    M beak = sc.dye("bill", {.589f, .281f, .057f});
    M green = sc.dye("hackle", {.015f, .047f, .04f});
    M leg = sc.dye("feet", farm || gull ? Vec3{.48f, .221f, .041f} : Vec3{.31f, .093f, .073f});
    for (int i = 0; i < count; i++) {
        Rng r(seed.child("bird", i));
        bool rooster = farm && i == 0, peck = farm && !rooster && r.chance(.67f);
        float x = 0, y = (i - .5f * (count - 1)) * (gull ? .57f : .406f);
        if (farm) {
            x = (i % 3 - 1) * .774f + r.range(-.103f, .103f);
            y = (i / 3 - .5f * ((count - 1) / 3)) * .682f + r.range(-.114f, .114f);
        } else if (flying) {
            x = r.range(-1.44f, 1.44f);
            y *= 2.65f;
        } else
            y += r.range(-.059f, .059f);
        float yaw = farm ? r.range(0, kTwoPi) : r.range(-.36f, .36f);
        if (!farm && !flying && i % 3 == 1) yaw += kPi;
        float scale = (farm ? 1.1f : gull ? 1.06f : crow ? .841f : .68f) * r.range(.887f, 1.11f);
        float height = flying ? r.range(.03f, .78f) : 0;
        Body b(sc, farm ? "Poultry" : gull ? "Gull" : crow ? "Crow" : "Pigeon", {x, y, height}, yaw, scale, farm ? 1.49f : .89f);
        constexpr Vec3 plumage[] = {{.305f, .103f, .032f}, {.596f, .525f, .403f}, {.063f, .038f, .024f}, {.42f, .216f, .063f}};
        Vec3 color = farm ? plumage[r.range_int(0, 3)] : gull ? Vec3{.705f, .69f, .63f} : Vec3{.152f, .172f, .208f};
        M feather = crow ? dark : sc.dye("breast", color);
        M wing = crow ? dark : sc.dye("coverts", gull ? Vec3{.319f, .357f, .382f} : color * .714f);
        M neck = rooster ? sc.dye("hackle", {.419f, .107f, .019f}) : farm || gull || crow ? feather : green;
        M bill = crow || (!farm && !gull) ? dark : beak;
        float z = farm ? .227f : .147f;
        float h = farm ? .103f : .074f;
        b.sweep(feather,
                {{{-.182f, 0, z + .031f}, .031f, .037f},
                 {{-.107f, 0, z + .012f}, h * .78f, h * .88f},
                 {{.007f, 0, z}, h * .91f, h},
                 {{.112f, 0, z + .007f}, h * .771f, h * .874f},
                 {{.165f, 0, z + .027f}, .028f, .034f}},
                14, .034f);
        float reach = flying ? .232f : peck ? .226f : .151f;
        Vec3 head{reach, r.range(-.029f, .029f), peck ? .059f : flying ? .198f : z + (rooster ? .22f : farm ? .155f : .114f)};
        b.sweep(neck,
                {{{.043f, 0, z + .018f}, h * .75f, h * .84f},
                 {{.118f, 0, z + (peck ? -.016f : .049f)}, h * .606f, h * .7f},
                 {(Vec3{.121f, 0, z + .052f} + head) * .5f, .045f, .046f},
                 {head, .033f, .031f}},
                12, .035f);
        auto skull = b.at(head, r.range(-.411f, .411f), peck ? .815f : .099f);
        skull.oval(neck, {}, {.052f, .039f, .046f}, 12);
        skull.sweep(bill,
                    {{{.031f, 0, -.006f}, .019f, .015f},
                     {{.062f, 0, -.009f}, .011f, .009f},
                     {{gull || crow ? .115f : .083f, 0, -.016f}, .003f}},
                    9);
        if (farm) {
            for (int j = -2; j <= 2; j++)
                skull.oval(red, {j * .012f, 0, .048f}, {.011f, .006f, (rooster ? .027f : .014f) - .003f * j}, 7);
            skull.oval(red, {.034f, 0, -.037f}, {.013f, .017f, rooster ? .041f : .023f});
        }
        float beat = r.range(-.36f, .298f);
        for (float s : sides) {
            skull.oval(dark, {.017f, s * .037f, .006f}, Vec3(.006f), 7);
            if (flying)
                flight(b, wing, dark, s, beat);
            else {
                b.sweep(wing,
                        {{{-.215f, s * .047f, z + .038f}, .006f, .005f},
                         {{-.085f, s * h * .652f, z + .026f}, .027f, h * .487f},
                         {{.031f, s * h * .712f, z + .018f}, .031f, h * .617f},
                         {{.082f, s * h * .604f, z + .022f}, .021f, .033f}},
                        11, .04f);
                Vec3 heel{-.046f, s * .038f, farm ? .097f : .051f};
                Vec3 foot{s * .029f, s * .041f, .008f};
                b.line(feather, {.013f, s * .038f, z - .038f}, heel, .032f, .015f);
                b.line(crow ? dark : leg, heel, foot, .009f, .006f);
                for (int j = -1; j <= 1; j++) b.line(crow ? dark : leg, foot, foot + Vec3{.053f, j * .024f, -.01f}, .005f, .002f);
            }
        }
        for (int j = -3; j <= 3; j++) {
            float lift = farm ? (rooster ? .205f : .137f) : .041f;
            b.sweep(rooster ? green : wing,
                    {{{-.116f, 0, z + .019f}, .019f, .014f},
                     {{-.192f, j * .012f, z + lift * .78f}, .019f, .016f},
                     {{rooster ? -.278f : -.237f, j * .018f, z + lift}, .017f, .01f},
                     {{rooster ? -.363f : -.262f, j * .021f, z + lift - (rooster ? .096f : .003f)}, .008f, .004f}},
                    7);
        }
    }
}
} // namespace life
