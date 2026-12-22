#pragma once

// Objects that several goods assets have in common. Each stands on z = 0 of its frame.

#include "goods.hpp"

namespace goods {

// 20 litre water can, 0.29 x 0.19 x 0.42 m, with the neck at +X.
inline void jerrycan(Frame f, Seed key, M body, float dent = .5f) {
    Vec3 n = Rng(key).unit_sphere() * 17;
    std::vector<Ring> rings{{0, 0, .006f, 0}, {.115f, .065f, .004f, .03f}, {.133f, .083f, 0, .035f}, {.144f, .094f, .012f, .035f}};
    for (int k = 0; k < 5; ++k) { // moulded hoops
        float z = .045f + .056f * k;
        for (Vec2 q : {Vec2{0, 0}, Vec2{.0045f, .008f}, Vec2{.0045f, .024f}, Vec2{0, .032f}}) rings.push_back({.145f - q.x, .095f - q.x, z + q.y, .034f});
    }
    for (Ring g : {Ring{.144f, .094f, .322f, .035f}, Ring{.136f, .083f, .342f, .034f}, Ring{.122f, .055f, .357f, .03f}, Ring{.115f, .03f, .366f, .025f}, Ring{0, 0, .368f, 0}})
        rings.push_back(g);
    loft(f, rings, body, {.sides = 20, .uv = {n.x, 0}, .crease = 1.2f, .warp = [&](Vec3 p) {
        // Thin walls bulge with the water and buckle when empty.
        float k = dent * std::sin(kPi * saturate(p.z / .35f));
        return p + Vec3{p.x * .06f, p.y * .16f, 0} * (k * (.4f + gradient_noise(p * 9 + n)));
    }});
    tube(f, {{-.112f, 0, .352f}, {-.108f, 0, .388f}, {-.085f, 0, .409f}, {-.02f, 0, .414f}, {.03f, 0, .404f}, {.046f, 0, .38f}, {.048f, 0, .355f}}, .0125f, body, 9, 3);
}
inline void jerrycan_cap(Frame f, M cap, M neck) {
    auto g = f.offset(.094f, 0, .356f);
    turn(g, {{.0235f, -.01f}, {.0235f, .02f}, {.0265f, .02f}, {.0265f, .024f}}, neck, {.sides = 16});
    turn(g, {{.029f, .023f}, {.03f, .027f}, {.03f, .043f}, {.027f, .046f}, {.0f, .046f}}, cap, {.sides = 18, .uv = {0, kRaised}});
}

// Tapered pail with a rolled rim. `radius` is at the rim. The bail lies against the side unless it is raised.
inline void bucket(Frame f, float radius, float height, M body, M wire, float bail = -1.25f) {
    float foot = .74f * radius, t = .0035f;
    auto wall = [&](float z) { return lerpf(foot, radius, z / height); };
    turn(f, {{0, .008f}, {foot - .012f, .008f}, {foot - .006f, 0}, {foot, .001f}, {wall(.3f * height), .3f * height}, {wall(.78f * height), .78f * height},
             {wall(.78f * height) + .005f, .785f * height}, {wall(.82f * height) + .005f, .82f * height}, {wall(.83f * height), .83f * height},
             {radius, height - .008f}, {radius + .008f, height - .007f}, {radius + .009f, height}, {radius - t, height}, {wall(.3f * height) - t, .3f * height},
             {foot - t, .014f}, {0, .012f}}, body, {.sides = 30, .crease = .5f});
    if (!wire) return;
    std::vector<Vec3> arc;
    for (int i = 0; i <= 12; ++i) {
        float a = kPi * i / 12, r = radius + .013f;
        Vec3 p{r * std::cos(a), 0, r * std::sin(a)};
        arc.push_back(Vec3{0, 0, .9f * height} + rx(bail).transform_vector(p));
    }
    tube(f, arc, .0022f, wire, 6, 1);
    for (float s : {-1.f, 1.f}) f.box({s * (radius + .005f), 0, .9f * height}, {.012f, .03f, .035f}, body, .004f);
}
// Wide shallow washing basin.
inline void basin(Frame f, float radius, float height, M body) {
    float foot = .62f * radius;
    turn(f, {{0, .007f}, {foot - .01f, .007f}, {foot - .005f, 0}, {foot, 0}, {foot + .02f, .012f}, {.8f * radius, .45f * height}, {.93f * radius, .9f * height},
             {radius, .93f * height}, {radius + .012f, .93f * height}, {radius + .014f, height}, {radius - .004f, height}, {.93f * radius - .006f, .94f * height},
             {.8f * radius - .005f, .45f * height}, {foot, .016f}, {0, .012f}}, body, {.sides = 36, .crease = .7f});
}

// 200 litre steel drum: rolling hoops, chimes and bungs. Radius 0.292 m, height 0.88 m.
struct DrumOptions {
    bool lid = true;
    float dent = .35f;
    int sides = 36;
};
inline void drum(Frame f, Seed key, M body, M inside, const DrumOptions& o = {}) {
    constexpr float r = .2855f, h = .88f;
    Rng rng(key);
    Vec3 n = rng.unit_sphere() * 23;
    std::vector<Vec4> dents;
    for (int i = 0; i < 4; ++i) {
        float a = rng.range(0, kTwoPi), z = rng.range(.08f, .8f), reach = rng.range(.07f, .17f);
        dents.push_back({r * std::cos(a), r * std::sin(a), z, reach});
    }
    auto warp = [&](Vec3 p) {
        float in = 0;
        for (Vec4 d : dents) in = std::max(in, (1 - smoothstep(0, d.w, length(p - d.xyz()))) * d.w * .16f);
        float k = 1 - o.dent * in / r + .004f * gradient_noise(p * 5 + n);
        return Vec3{p.x * k, p.y * k, p.z};
    };
    std::vector<Ring> rings;
    auto add = [&](std::initializer_list<Vec2> v) { for (Vec2 p : v) rings.push_back(disc(p.x, p.y)); };
    add({{0, .018f}, {r - .01f, .018f}, {r - .008f, .003f}, {r + .003f, 0}, {r + .007f, .006f}, {r + .003f, .014f}, {r, .02f}, {r, .16f}});
    for (float z : {h / 3, 2 * h / 3}) add({{r, z - .022f}, {r + .006f, z - .013f}, {r + .0095f, z}, {r + .006f, z + .013f}, {r, z + .022f}, {r, z + .12f}});
    add({{r, h - .02f}, {r + .003f, h - .014f}, {r + .007f, h - .006f}, {r + .003f, h}, {r - .007f, h - .002f}, {r - .01f, h - .018f}});
    if (o.lid) add({{r - .05f, h - .02f}, {r - .06f, h - .016f}, {0, h - .015f}});
    LoftOptions lo{.sides = o.sides, .uv = {n.y, 0}, .crease = .95f, .warp = warp};
    loft(f, rings, body, lo);
    if (o.lid) {
        turn(f.offset(.19f, 0, h - .017f), {{.036f, 0}, {.034f, .009f}, {.028f, .009f}, {.028f, .013f}, {0, .013f}}, body, {.sides = 14});
        turn(f.offset(-.2f, .02f, h - .017f), {{.018f, 0}, {.017f, .009f}, {0, .009f}}, body, {.sides = 12});
    } else {
        lo.uv.y = 3;
        loft(f, {disc(r - .01f, h - .018f), disc(r - .006f, h - .03f), disc(r - .003f, .5f * h), disc(r - .003f, .03f), disc(0, .024f)}, inside, lo);
    }
}

// EUR pallet, 1.2 x 0.8 x 0.144 m, long side along X.
inline void pallet(Frame f, Seed key, M wood, int missing = -1) {
    int k = 0;
    auto lath = [&](Vec3 a, Vec3 b, float w, float t) {
        if (k++ != missing) board(f, key.child("lath", k), a, b, w, t, wood);
    };
    for (float y : {-.35f, 0.f, .35f}) lath({-.6f, y, .011f}, {.6f, y, .011f}, y == 0 ? .145f : .1f, .022f);
    for (float x : {-.5275f, 0.f, .5275f}) {
        for (float y : {-.35f, 0.f, .35f}) f.box({x, y, .061f}, {.145f, y == 0 ? .145f : .1f, .078f}, wood, .003f, .35f * std::sin(9 * x + 5 * y));
        lath({x, -.4f, .111f}, {x, .4f, .111f}, .145f, .022f);
    }
    for (float y : {-.3275f, -.165f, 0.f, .165f, .3275f}) lath({-.6f, y, .133f}, {.6f, y, .133f}, std::abs(y) > .3f || y == 0 ? .145f : .1f, .022f);
}

// Bottle standing upright: PET when `waist` is above zero, otherwise glass.
inline void bottle(Frame f, float radius, float height, M body, M cap, float waist = .06f, int sides = 14) {
    float r = radius, h = height, w = r * (1 - waist), neck = std::min(.0135f, .42f * r);
    turn(f, {{0, .006f}, {.7f * r, .001f}, {.92f * r, .004f}, {r, .03f * h}, {r, .3f * h}, {w, .36f * h}, {w, .5f * h}, {r, .56f * h}, {r, .66f * h},
             {.8f * r, .78f * h}, {.5f * r, .86f * h}, {neck, .91f * h}, {neck, .955f * h}}, body, {.sides = sides, .crease = 1.2f});
    turn(f, {{neck, .945f * h}, {neck + .0025f, .947f * h}, {neck + .002f, h}, {0, h}}, cap, {.sides = std::max(8, sides - 4), .uv = {0, kRaised}});
}

// Slatted produce crate, open on top.
inline void slat_crate(Frame f, Seed key, Vec3 size, M wood, int slats = 3) {
    float x = size.x / 2, y = size.y / 2, t = .009f, w = size.z / (slats + .55f * (slats - 1));
    for (float sx : {-1.f, 1.f})
        for (float sy : {-1.f, 1.f}) f.box({sx * (x - .02f - t), sy * (y - .02f - t), size.z / 2 + .004f}, {.036f, .036f, size.z + .008f}, wood, .003f, .2f * sx * sy);
    for (int k = 0; k < slats; ++k) {
        float z = w / 2 + k * w * 1.55f;
        for (float s : {-1.f, 1.f}) {
            board(f, key.child("long", 2 * k + (s > 0)), {-x, s * (y - t / 2), z}, {x, s * (y - t / 2), z}, t, w, wood);
            board(f, key.child("short", 2 * k + (s > 0)), {s * (x - t / 2), -y + t, z}, {s * (x - t / 2), y - t, z}, t, w, wood);
        }
    }
    for (int k = 0; k < 4; ++k) {
        float v = (k - 1.5f) * size.y / 4.1f;
        board(f, key.child("floor", k), {-x + t, v, .008f}, {x - t, v, .008f}, size.y / 4.8f, .008f, wood);
    }
}

// LPG cylinder with a foot ring, a welded waist and a valve guard.
inline void gas_cylinder(Frame f, Seed key, float radius, float height, M paint, M steel) {
    float r = radius, dome = .55f * r, lo = .05f, hi = height - .1f, u = Rng(key).range(0, 40);
    turn(f, {{.82f * r, 0}, {.84f * r, .001f}, {.84f * r, .055f}, {.8f * r, .055f}, {.8f * r, .002f}}, paint, {.sides = 28, .uv = {u, 0}});
    std::vector<Ring> body;
    for (int i = 0; i <= 5; ++i) body.push_back(disc(r * std::sin(kHalfPi * i / 5), lo + dome * (1 - std::cos(kHalfPi * i / 5)) - .02f));
    float mid = .5f * (lo + hi);
    for (Vec2 p : {Vec2{r, mid - .012f}, Vec2{r + .003f, mid - .006f}, Vec2{r + .003f, mid + .006f}, Vec2{r, mid + .012f}}) body.push_back(disc(p.x, p.y));
    for (int i = 5; i >= 0; --i) body.push_back(disc(r * std::sin(kHalfPi * i / 5), hi - dome * (1 - std::cos(kHalfPi * i / 5)) + .02f));
    loft(f, body, paint, {.sides = 32, .uv = {u, .1f}, .crease = .9f});
    // Guard ring with two hand holes, carried on straps.
    float g = std::min(.62f * r, .11f);
    for (int k = 0; k < 2; ++k) {
        auto m = sheet(14, 1, paint, f.part, {g * 2.6f, .05f}, {u, .4f}, [&](float a, float v) {
            float th = kPi * k + .25f + a * (kPi - .5f);
            return Vec3{g * std::cos(th), g * std::sin(th), hi + .06f + .045f * v};
        });
        m.double_sided = true;
        f.add(m);
        for (float a : {.35f, 2.79f}) {
            float th = kPi * k + a;
            f.beam({g * std::cos(th), g * std::sin(th), hi - .035f}, {g * std::cos(th), g * std::sin(th), hi + .07f}, .025f, .005f, paint, {std::cos(th), std::sin(th), 0});
        }
    }
    turn(f, {{.02f, hi + .01f}, {.017f, hi + .04f}, {.012f, hi + .045f}, {.012f, hi + .075f}, {.02f, hi + .078f}, {.02f, hi + .09f}, {0, hi + .092f}}, steel, {.sides = 12});
    bar(f, {0, 0, hi + .055f}, {.035f, 0, hi + .055f}, .008f, steel, 8);
}
} // namespace goods
