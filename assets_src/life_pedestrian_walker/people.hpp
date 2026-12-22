#pragma once

#include "life_common.hpp"

namespace life {
enum class Pose { Walk, Talk, Sell, Sit, Work, Watch };

inline void portrait(Body f, M skin, M lip, M hair, M cloth, M dark, int cover, bool beard) {
    // Chin, jaw angle, cheekbones, temples and vault, relative to eye level.
    f.sweep(skin,
            {{{.054f, 0, -.113f}, .024f, .025f},
             {{.036f, 0, -.098f}, .053f, .05f},
             {{.014f, 0, -.066f}, .067f, .076f},
             {{.002f, 0, -.025f}, .077f, .09f},
             {{-.005f, 0, .004f}, .076f, .089f},
             {{-.007f, 0, .025f}, .078f, .098f},
             {{-.012f, 0, .075f}, .076f, .093f},
             {{-.014f, 0, .112f}, .048f, .058f},
             {{-.01f, 0, .124f}, .016f, .022f}},
            20, 0, Y, true, true);
    f.sweep(skin,
            {{{.09f, 0, -.047f}, .014f, .01f},
             {{.098f, 0, -.038f}, .016f, .014f},
             {{.089f, 0, -.008f}, .01f, .012f},
             {{.082f, 0, .023f}, .009f}},
            10);
    f.oval(lip, {.089f, 0, -.069f}, {.005f, .023f, .006f});
    for (float s : sides) {
        f.oval(skin, {-.008f, s * .076f, -.014f}, {.016f, .01f, .032f});
        auto eye = f.at({.076f, s * .032f, 0}, s * .36f);
        eye.oval(dark, {.002f, 0, 0}, {.004f, .014f, .0045f});
        eye.line(hair, {.006f, -s * .018f, .014f}, {.005f, s * .02f, .017f}, .0045f, .002f);
        f.line(hair, {-.01f, s * .072f, .05f}, {.023f, s * .072f, -.007f}, .018f, .008f);
    }
    if (beard)
        f.sweep(hair,
                {{{.052f, 0, -.123f}, .029f, .028f},
                 {{.04f, 0, -.1f}, .057f, .055f},
                 {{.018f, 0, -.081f}, .068f, .073f},
                 {{-.01f, 0, -.047f}, .07f, .056f}},
                14, .065f, Y, true, true);
    f.sweep(hair,
            {{{-.065f, 0, -.064f}, .053f, .03f},
             {{-.059f, 0, .015f}, .076f, .063f},
             {{-.022f, 0, .064f}, .088f, .11f},
             {{-.019f, 0, .109f}, .074f, .092f},
             {{-.006f, 0, .136f}, .036f, .058f},
             {{-.01f, 0, .14f}, .013f, .02f}},
            18, .07f, Y, true, true);
    if (cover == 0) return;
    if (cover == 1) {
        f.oval(hair, {-.109f, 0, .012f}, {.059f, .054f, .062f}, 14);
        f.oval(cloth, {-.111f, 0, -.026f}, {.035f, .044f, .021f});
        f.sweep(hair, {{{-.119f, 0, -.25f}, .019f}, {{-.143f, 0, -.15f}, .04f}, {{-.112f, 0, -.02f}, .035f}}, 12, .13f);
    } else if (cover == 2) {
        f.sweep(cloth,
                {{{-.039f, 0, -.22f}, .147f, .097f},
                 {{-.046f, 0, -.15f}, .118f, .101f},
                 {{-.047f, 0, -.062f}, .095f, .074f},
                 {{-.034f, 0, .019f}, .1f, .092f},
                 {{-.008f, 0, .071f}, .101f, .117f},
                 {{-.019f, 0, .131f}, .072f, .086f},
                 {{-.016f, 0, .152f}, .022f, .035f}},
                18, .063f, Y, true, true);
    } else if (cover == 5) {
        // A sun hat with a turned-down brim and a darker sweat band.
        f.sweep(cloth,
                {{{-.01f, 0, .02f}, .184f, .204f},
                 {{-.01f, 0, .029f}, .181f, .201f},
                 {{-.01f, 0, .052f}, .098f, .116f},
                 {{-.01f, 0, .134f}, .091f, .106f},
                 {{-.01f, 0, .15f}, .068f, .082f},
                 {{-.01f, 0, .146f}, .03f, .046f}},
                22, .028f, Y, false, true);
        f.sweep(dark, {{{-.01f, 0, .054f}, .102f, .12f}, {{-.01f, 0, .079f}, .101f, .119f}}, 18);
    } else {
        bool helmet = cover == 4;
        float k = helmet ? 1.095f : 1;
        f.sweep(cloth,
                {{{-.012f, 0, helmet ? .027f : .04f}, .097f * k, .12f * k},
                 {{-.013f, 0, .057f}, .099f * k, .122f * k},
                 {{-.018f, 0, .101f}, .09f * k, .111f * k},
                 {{-.012f, 0, .143f}, .056f * k, .069f * k},
                 {{-.012f, 0, .152f}, .017f, .027f}},
                18, 0, Y, true, true);
        if (!helmet)
            f.at({.1f, 0, .05f}, 0, .13f).oval(cloth, {}, {.083f, .088f, .006f}, 16);
        else
            for (float s : sides) f.line(dark, {-.007f, s * .1f, .008f}, {.046f, s * .043f, -.112f}, .009f);
    }
}

inline void shoe(Body f, M upper, M outsole, bool boot) {
    f.sweep(outsole, {{{.045f, 0, -.006f}, .052f, .13f}, {{.045f, 0, .012f}, .057f, .139f}, {{.046f, 0, .026f}, .056f, .137f}}, 16);
    f.sweep(upper,
            {{{.044f, 0, .021f}, .056f, .136f},
             {{.043f, 0, .05f}, .055f, .131f},
             {{.021f, 0, .078f}, .052f, .101f},
             {{-.008f, 0, .11f}, .05f, .068f},
             {{-.008f, 0, boot ? .19f : .124f}, .048f, .056f}},
            14, .027f, Y, true, true);
    for (int j = 0; j < 4; ++j)
        f.line(outsole, {.055f + j * .011f, -.028f, .102f - .006f * j}, {.059f + j * .011f, .028f, .102f - .006f * j}, .003f);
}

inline void person(Scene& sc, Seed seed, const AssetParams& in, Pose pose, Vec3 origin, float yaw, bool speaking) {
    Rng r(seed.child("wardrobe"));
    bool walk = pose == Pose::Walk, sit = pose == Pose::Sit, sell = pose == Pose::Sell, work = pose == Pose::Work,
         watch = pose == Pose::Watch;
    auto style = in.get_string("style", "casual");
    bool safety = !watch && !sell && (work || style == "workwear" || style == "industrial" || style == "dock");
    bool utility = safety || watch;
    bool jacket = utility || style == "urban" || sc.env.season < .23f || r.chance(.3f);
    bool bag = walk && in.get_float("backpack", r.chance(.39f)) > .5f;
    int cover = watch ? 4 : safety ? (r.chance(.56f) ? 4 : 3) : sell ? (r.chance(.5f) ? 2 : 3) : r.range_int(0, style == "informal" || style == "rural" ? 3 : 2);
    if (cover == 2 && style == "urban") cover = 3;
    if (style == "rural" && !utility && !sell && (cover == 3 || cover == 0)) cover = 5;
    constexpr Vec3 hues[] = {{.036f, .105f, .158f}, {.35f, .096f, .042f}, {.56f, .505f, .418f},
                             {.046f, .118f, .095f}, {.215f, .27f, .325f}, {.235f, .044f, .061f},
                             {.061f, .058f, .064f}, {.49f, .264f, .064f}, {.153f, .102f, .19f}};
    constexpr Vec3 denim[] = {
        {.022f, .033f, .048f}, {.066f, .1f, .142f}, {.184f, .136f, .082f}, {.042f, .042f, .044f}, {.11f, .097f, .075f}};
    constexpr Vec3 skinTones[] = {
        {.105f, .043f, .026f}, {.18f, .073f, .039f}, {.292f, .138f, .073f}, {.405f, .198f, .124f}, {.515f, .287f, .18f}};
    Vec3 tone = skinTones[r.range_int(0, 4)];
    M skin = sc.dye("skin", tone, .79f, .51f), lip = sc.dye("lips", tone * Vec3{.8f, .52f, .54f});
    M dark = sc.dye("charcoal", {.013f, .011f, .01f}, .85f, .09f);
    M hair = sc.dye("hair", Vec3{.078f, .052f, .037f} * r.range(.13f, .93f));
    Vec3 green{.1f, .099f, .058f};
    Vec3 top = watch ? green : hues[r.range_int(0, 8)];
    if (!watch) top = lerp(top, {.145f, .13f, .11f}, r.range(.09f, .24f));
    if (!utility && style == "rural") top = lerp(top, {.176f, .138f, .084f}, .33f);
    M shirt = sc.dye("cotton", top);
    M pants = sc.dye("twill", watch ? green * .7f : denim[r.range_int(0, 4)]);
    M trim = sc.dye("rib", top * .65f);
    Vec3 vest = r.chance(.52f) ? Vec3{.66f, .175f, .018f} : Vec3{.54f, .59f, .051f};
    M accent = sc.dye("canvas", watch ? green * .55f : safety ? vest : hues[r.range_int(0, 8)] * .76f);
    M leather = sc.dye("leather", utility ? Vec3{.065f, .04f, .024f} : Vec3{.029f, .025f, .024f}, .82f, .17f);
    Rng p(seed.child("posture"));
    float scale = sit ? 1 : p.range(.906f, 1.076f);
    float side = p.chance(.5f) ? 1 : -1;
    Body f(sc, "Adult", origin, yaw, scale, 72);
    float seat = clampf(in.get_float("seat_height", .45f), .38f, .55f);
    float shift = sit ? .012f : walk ? .018f : p.range(.036f, .067f);
    Vec3 hip{0, side * shift, sit ? seat + .094f : walk ? .889f : .924f};
    float stride = p.range(.188f, .292f);
    float build = p.range(.94f, 1.065f);
    float lean = sit ? p.range(.13f, .29f) : sell ? p.range(.18f, .30f) : walk ? .074f : p.range(-.035f, .058f);
    auto torso = f.at(hip, walk ? side * .15f : p.range(-.145f, .145f), lean);
    // The shoulders counter-tilt against the weight-bearing hip.
    if (!walk && !sit) {
        float tilt = -side * shift * .85f;
        Vec3 lateral = torso.frame.transform_vector(Y), up = torso.frame.transform_vector(Z);
        torso.frame = Mat4::from_basis(torso.frame.transform_vector(X), lateral * std::cos(tilt) + up * std::sin(tilt),
                                       up * std::cos(tilt) - lateral * std::sin(tilt), f.frame.transform_point(hip));
    }
    f.oval(pants, hip, {.12f, .165f * build, .102f}, 16);
    for (float s : sides) {
        float k = s * side;
        Vec3 joint = hip + Y * (s * .084f) + Z * (sit ? 0 : k * shift * .17f);
        Vec3 foot{sit ? .39f + k * .066f : walk ? stride * k : k * .084f, s * (sit ? .164f : walk ? .084f : watch ? .154f : .119f), 0};
        bool trailing = walk && k < 0;
        Vec3 knee = sit ? Vec3{.425f, s * .147f, seat + .052f}
                        : Vec3{foot.x * .49f + (trailing ? .129f
                                                : k < 0  ? .069f
                                                         : .03f),
                               s * .103f, .49f - (trailing ? .039f : 0)};
        float pitch = trailing ? .36f : 0;
        if (trailing) foot.z = .181f * std::sin(pitch);
        shoe(f.at(foot, s * (walk ? .063f : .18f), pitch), leather, dark, utility);
        Vec3 ankle = foot + Z * (utility ? .144f : .091f);
        Vec3 thigh = knee - joint, shin = ankle - knee;
        f.sweep(pants,
                {{joint - thigh * .12f, .067f, .073f},
                 {joint, .086f, .092f},
                 {joint + thigh * .34f, .093f, .102f},
                 {joint + thigh * .71f, .077f, .084f},
                 {knee - thigh * .09f, .074f, .077f},
                 {knee, .069f, .078f},
                 {knee + shin * .085f, .074f, .075f},
                 {knee + shin * .18f, .066f, .068f},
                 {knee + shin * .37f, .069f, .077f},
                 {knee + shin * .73f, .057f, .062f},
                 {knee + shin * .87f, .064f, .067f},
                 {knee + shin * .93f, .056f, .06f},
                 {ankle, .063f, .069f}},
                14, .072f);
    }
    torso.sweep(shirt,
                {{{0, 0, -.04f}, .195f * build, .151f},
                 {{0, 0, .024f}, .191f * build, .145f},
                 {{.009f, 0, .066f}, .184f * build, .138f},
                 {{.004f, 0, .095f}, .166f * build, .124f},
                 {{0, 0, .127f}, .177f * build, .127f},
                 {{-.005f, 0, .2f}, .159f * build, .116f},
                 {{0, 0, .34f}, .18f * build, .132f},
                 {{0, 0, .43f}, .182f * build, .13f},
                 {{0, 0, .492f}, .19f * build, .105f},
                 {{0, 0, .532f}, .149f * build, .081f},
                 {{0, 0, .562f}, .084f, .072f}},
                20, .053f, Y, true, true);
    torso.line(skin, {0, 0, .515f}, {.029f, 0, .676f}, .072f, .059f, 14);
    torso.line(trim, {0, 0, .545f}, {.004f, 0, .571f}, .088f, .082f, 16);
    // Listeners look into the circle. Hands lead the gaze at a stall.
    float turn = pose == Pose::Talk ? -std::sin(yaw - std::atan2(origin.y, origin.x) - kPi) + p.range(-.09f, .09f)
                                    : sell ? side * .18f : p.range(-.34f, .34f);
    auto head = torso.at({.046f, 0, .705f}, turn, sell ? .21f : sit ? -.12f : work ? .16f : p.range(-.1f, .108f));
    M hat = cover == 5 ? sc.dye("straw", {.44f, .302f, .143f}, .96f, .56f) : accent;
    portrait(head, skin, lip, hair, hat, dark, cover, cover != 1 && cover != 2 && r.chance(.37f));
    if (!sell && !utility) {
        // Button placket and a stitched breast pocket follow the swell of the chest.
        torso.sweep(trim,
                    {{{.117f, 0, .19f}, .011f, .004f},
                     {{.133f, 0, .34f}, .012f, .005f},
                     {{.13f, 0, .434f}, .012f, .005f},
                     {{.087f, 0, .528f}, .012f, .005f}},
                    8);
        for (float z : {.257f, .34f, .423f}) torso.oval(leather, {z < .3f ? .127f : .134f, 0, z}, {.003f, .005f, .005f}, 7);
        torso.sweep(
            trim, {{{.111f, .087f, .292f}, .029f, .007f}, {{.112f, .087f, .321f}, .046f, .013f}, {{.111f, .087f, .404f}, .046f, .016f}},
            10, .038f);
    }
    if (sell || utility) {
        float hem = sell ? -.214f : .07f;
        torso.sweep(accent,
                    {{{sell ? .045f : .009f, 0, hem}, sell ? .21f : .192f, sell ? .178f : .15f},
                     {{.009f, 0, .117f}, .193f, .151f},
                     {{0, 0, .29f}, .188f, .145f},
                     {{.003f, 0, .441f}, .195f, .144f}},
                    18, .035f);
        for (float s : sides) {
            torso.sweep(accent,
                        {{{.12f, s * .088f, .403f}, .032f, .015f},
                         {{.084f, s * .103f, .521f}, .032f, .012f},
                         {{0, s * .108f, .55f}, .031f, .016f},
                         {{-.093f, s * .096f, .506f}, .032f, .014f},
                         {{-.116f, s * .092f, .407f}, .032f, .014f}},
                        9);
        }
        if (sell) {
            torso.sweep(trim, {{{.009f, 0, .103f}, .2f, .159f}, {{.009f, 0, .135f}, .199f, .157f}}, 20);
            torso.sweep(trim, {{{.153f, 0, .205f}, .072f, .009f}, {{.149f, 0, .27f}, .084f, .017f}, {{.147f, 0, .321f}, .083f, .014f}},
                        12, .07f);
        } else if (watch) {
            for (int j = -1; j < 2; j++)
                torso.sweep(pants,
                            {{{.143f, j * .08f, .16f}, .036f, .032f},
                             {{.141f, j * .08f, .285f}, .04f, .039f},
                             {{.146f, j * .08f, .32f}, .038f, .033f}},
                            10);
        } else if (utility) {
            M tape = sc.dye("safety tape", {.62f, .64f, .55f});
            for (float h : {.163f, .235f})
                torso.sweep(tape, {{{0, 0, h}, .197f, .159f}, {{0, 0, h + .034f}, .197f, .159f}}, 20, 0, Y, true, true);
        }
    }
    if (bag) {
        torso.sweep(accent,
                    {{{-.183f, 0, .106f}, .106f, .061f},
                     {{-.19f, 0, .144f}, .156f, .099f},
                     {{-.19f, 0, .334f}, .144f, .095f},
                     {{-.166f, 0, .475f}, .136f, .066f},
                     {{-.153f, 0, .497f}, .077f, .048f}},
                    16, .044f, Y, true, true);
        torso.oval(trim, {-.265f, 0, .227f}, {.064f, .125f, .101f});
    }
    for (float s : sides) {
        float k = s * side;
        if (bag)
            torso.sweep(trim,
                        {{{-.157f, s * .102f, .42f}, .025f},
                         {{-.055f, s * .122f, .543f}, .026f},
                         {{.054f, s * .124f, .538f}, .025f},
                         {{.115f, s * .14f, .403f}, .023f},
                         {{.075f, s * .172f, .292f}, .021f},
                         {{-.152f, s * .13f, .174f}, .022f}},
                        8);
        Vec3 shoulder{0, s * .171f * build, .476f - k * .013f};
        float swing = walk ? k * stride : 0;
        float relax = p.range(-.026f, .026f);
        Vec3 elbow{-.041f - swing * .36f + relax, s * .228f, .181f + .17f * std::abs(swing)};
        Vec3 wrist{.045f - .83f * swing + relax, s * .214f, -.065f + .29f * std::abs(swing) - .17f * swing};
        if (sit) {
            elbow = {.119f, s * .204f, .202f};
            wrist = {.365f, s * .14f, .193f};
        } else if (sell) {
            elbow = {.119f, s * .245f, .212f};
            wrist = {k > 0 ? .37f : .267f, s * .18f, k > 0 ? .137f : .021f};
        } else if (speaking && k > 0) {
            elbow = {.063f, s * .261f, .204f};
            wrist = {.284f, s * .202f, .326f};
        } else if (watch || (!walk && k < 0)) {
            elbow = {-.015f, s * .234f, .181f + relax};
            wrist = {.179f, s * (watch ? .052f : .128f), watch ? .18f + .034f * k : .096f};
        }
        if (work && k > 0) {
            elbow = {.012f, s * .298f, .19f};
            wrist = {.032f, s * .324f, -.079f};
        }
        Vec3 upper = elbow - shoulder, lower = wrist - elbow;
        Vec3 cuff = shoulder + upper * .68f;
        if (jacket) {
            torso.sweep(shirt,
                        {{shoulder - upper * .18f, .045f},
                         {shoulder, .071f},
                         {cuff, .068f},
                         {elbow, .063f},
                         {elbow + lower * .12f, .067f},
                         {elbow + lower * .34f, .063f},
                         {elbow + lower * .83f, .056f},
                         {wrist, .043f}},
                        12, .079f);
        } else {
            torso.sweep(shirt, {{shoulder - upper * .19f, .036f}, {shoulder, .069f}, {shoulder + upper * .51f, .071f}, {cuff, .074f}},
                        12, .068f);
            torso.sweep(skin,
                        {{shoulder + upper * .5f, .049f},
                         {elbow, .043f},
                         {elbow + lower * .25f, .046f},
                         {elbow + lower * .69f, .035f},
                         {wrist, .025f}},
                        10);
        }
        Vec3 palm = wrist + normalize(lower) * .058f;
        Vec3 fingers = palm + normalize(lower) * .03f - Z * .019f;
        torso.sweep(skin, {{wrist - normalize(lower) * .023f, .025f}, {palm, .023f, .044f}, {fingers, .018f, .034f}}, 9);
        Vec3 across = normalize(cross(normalize(lower), Y));
        for (int j = 0; j < 4; ++j) {
            Vec3 root = fingers + across * ((j - 1.5f) * .016f);
            Vec3 knuckle = root + normalize(lower) * .02f - Z * .009f;
            float curl = .015f + .004f * j;
            Vec3 tip = knuckle + normalize(lower) * (.024f - .004f * std::abs(j - 1)) - Y * (s * curl) - Z * .008f;
            torso.sweep(skin, {{root, .0095f}, {knuckle, .008f}, {tip, .006f}}, 6, 0, Y, false);
        }
        torso.line(skin, wrist, palm + Vec3{.024f, -s * .019f, .015f}, .019f, .011f);
        if (jacket) torso.line(trim, wrist - normalize(lower) * .031f, wrist, .049f, .044f, 12);
        if (work && k > 0) {
            auto kit = torso.at(palm);
            kit.sweep(dark,
                      {{{-.082f, 0, -.082f}, .011f}, {{-.067f, 0, 0}, .012f}, {{.067f, 0, 0}, .012f}, {{.082f, 0, -.082f}, .011f}}, 8);
            kit.sweep(leather,
                      {{{0, 0, -.29f}, .092f, .204f},
                       {{0, 0, -.265f}, .103f, .22f},
                       {{0, 0, -.106f}, .098f, .218f},
                       {{0, 0, -.071f}, .087f, .19f}},
                      16);
            kit.sweep(trim, {{{0, 0, -.14f}, .105f, .225f}, {{0, 0, -.107f}, .105f, .225f}}, 16);
        }
    }
}

inline void people(Scene& sc, Seed seed, const AssetParams& in, Pose pose) {
    if (pose != Pose::Talk) return person(sc, seed, in, pose, {}, 0, false);
    Rng r(seed.child("circle"));
    int count = std::clamp(int(in.get_float("count", r.range_int(2, 3))), 2, 3);
    for (int i = 0; i < count; i++) {
        float a = kTwoPi * i / count + r.range(-.11f, .11f);
        float radius = r.range(.58f, .684f);
        float yaw = a + kPi + r.range(-.22f, .22f);
        person(sc, seed.child("speaker", i), in, pose, {radius * std::cos(a), radius * std::sin(a), 0}, yaw, i == 0);
    }
}
} // namespace life
