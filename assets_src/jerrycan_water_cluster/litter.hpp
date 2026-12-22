#pragma once

// Refuse that several assets share: crumpled bags, wrappers, squashed bottles, cans and card.

#include "models.hpp"

namespace goods {
// Thin crumpled film lying on the ground, seen from both sides.
inline void film(Frame f, Seed key, Vec2 size, float loft_, M mat, int n = 7) {
    Vec3 o = Rng(key).unit_sphere() * 21;
    auto m = sheet(n, n, mat, f.part, size, {o.x, o.y}, [&](float u, float v) {
        Vec2 e{2 * u - 1, 2 * v - 1};
        float ragged = 1 + .45f * gradient_noise({2.2f * e.x, 2.2f * e.y, o.z}), fold = gradient_noise({3.1f * u, 3.1f * v, o.x}), crease = std::abs(gradient_noise({5.5f * u, 5.5f * v, o.y}));
        // Corners turn under and the middle traps air.
        float round = std::sqrt(1 - .42f * sqr(e.x * e.y));
        return Vec3{.5f * size.x * e.x * ragged * round + .1f * size.x * fold, .5f * size.y * e.y * ragged * round, .003f + loft_ * std::max(0.f, .45f + fold + .8f * crease) * (1 - .55f * std::max(sqr(e.x), sqr(e.y)))};
    });
    m.double_sided = true;
    f.add(m);
}
// Knotted refuse sack, about 0.55 m across at size 1.
inline void refuse_sack(Frame f, Seed key, float size, M mat) {
    Rng r(key);
    Vec3 o = r.unit_sphere() * 17;
    float squash = r.range(.7f, 1);
    std::vector<Ring> rings;
    for (Vec2 p : {Vec2{0, .01f}, Vec2{.14f, 0}, Vec2{.23f, .03f}, Vec2{.275f, .1f}, Vec2{.27f, .19f}, Vec2{.23f, .27f}, Vec2{.165f, .33f}, Vec2{.09f, .37f}, Vec2{.035f, .395f}, Vec2{.022f, .41f}, Vec2{.05f, .45f}, Vec2{.075f, .49f}, Vec2{0, .455f}})
        rings.push_back(disc(p.x * size, p.y * size * squash));
    loft(f, rings, mat, {.sides = 34, .uv = {o.x, kRaised}, .crease = 3, .warp = [&](Vec3 p) {
        Vec3 q = p / size;
        float a = std::atan2(q.y, q.x), neck = smoothstep(.2f, .4f, q.z);
        float bulge = .42f * gradient_noise(q * 5 + o) + .3f * gradient_noise(q * 12 + o), pleat = .2f * neck * gradient_noise({4.5f * std::cos(a), 4.5f * std::sin(a), o.y});
        float k = 1 + (bulge + pleat) * (.6f + .4f * neck);
        return Vec3{p.x * k + .05f * size * neck * o.x / 17, p.y * k, p.z * (1 + .22f * gradient_noise({3 * q.x, 3 * q.y, o.z}) * float(q.z > .1f))};
    }});
}
inline void squashed_can(Frame f, Seed key, M paint, M metal) {
    Vec3 o = Rng(key).unit_sphere() * 9;
    LoftOptions lo{.sides = 14, .uv = {o.x, kRaised}, .crease = .8f, .warp = [&](Vec3 p) {
        float mid = std::sin(kPi * saturate(p.z / .115f));
        return Vec3{p.x * (1 - .35f * mid), p.y * (1 + .1f * mid), p.z} + Vec3{.02f * mid * gradient_noise(p * 30 + o), 0, 0};
    }};
    Frame g = f.local(at(0, 0, .025f) * ry(kHalfPi) * at(0, 0, -.058f));
    turn(g, {{.022f, 0}, {.026f, .004f}, {.032f, .012f}, {.032f, .1f}, {.027f, .112f}, {.0265f, .115f}}, paint, lo);
    turn(g, {{.0265f, .115f}, {.024f, .111f}, {0, .111f}}, metal, {.sides = 14});
    turn(g, {{0, .006f}, {.018f, .006f}, {.022f, 0}}, metal, {.sides = 14});
}
// Bottle on its side, flattened by a foot or a wheel.
inline void crushed_bottle(Frame f, Seed key, M body, M cap, float flat) {
    Vec3 o = Rng(key).unit_sphere() * 9;
    Mesh tmp;
    Frame g{tmp, f.part};
    bottle(g, .034f, .24f, body, cap, .1f, 12);
    for (auto& p : tmp.positions) {
        float along_ = p.z - .12f, k = std::abs(along_) < .095f ? flat : 1;
        float dent = 1 + .5f * gradient_noise({p.x * 14 + o.x, p.y * 14, p.z * 16 + o.y}) * float(std::abs(along_) < .09f);
        p = Vec3{along_, p.y * dent * lerpf(1.25f, 1, k), .034f * k + p.x * k * dent + .003f};
    }
    geom_ops::compute_normals(tmp);
    geom_ops::compute_tangents(tmp);
    f.add(tmp);
}
// Flattened or half-open carton.
inline void card(Frame f, Seed key, Vec2 size, M mat, float lift) {
    Vec3 o = Rng(key).unit_sphere() * 9;
    auto m = sheet(8, 6, mat, f.part, size, {o.x, kRaised}, [&](float u, float v) {
        float flap = std::max(0.f, u - .68f) / .32f;
        return Vec3{size.x * (u - .5f) * (1 - .1f * flap), size.y * (v - .5f), .004f + lift * flap * size.x * .5f + .05f * std::max(0.f, gradient_noise({2.4f * u + o.x, 2.4f * v, o.y}) + .1f)};
    });
    m.double_sided = true;
    f.add(m);
}

// The whole kit of litter, drawn once and scattered as instances.
struct Litter {
    std::vector<size_t> flat;  // film, wrappers and card
    std::vector<size_t> small; // cans, bottles and pots
    std::vector<size_t> sacks;
};
inline Litter litter(Kit& kit, PartId part, bool with_sacks) {
    Litter out;
    Seed s = kit.seed.child("litter");
    constexpr Vec3 films[]{{.5f, .5f, .47f}, {.025f, .11f, .34f}, {.018f, .018f, .02f}, {.42f, .05f, .12f}, {.03f, .2f, .15f}, {.5f, .3f, .03f}};
    for (int k = 0; k < 6; ++k) {
        M mat = kit.film("film_" + std::to_string(k), films[k], k == 2 ? .05f : .55f, .4f);
        kit.materials.tune(mat, [&](PhysicalMaterial& m) {
            m.mat_class = MaterialClass::ThinFoliage;
            m.transmittance = Spectrum12::from_rgb_and_nir(films[k] * .35f, .25f);
        });
        Vec2 size = k < 3 ? Vec2{.3f, .24f} : Vec2{.13f, .085f};
        out.flat.push_back(kit.model("Film", part, [&](Frame f) { film(f, s.child("film", k), size, k < 3 ? .05f : .012f, mat, k < 3 ? 9 : 5); }));
    }
    M board_ = kit.carton("card", {.05f, .04f, .035f}, "FRAGILE", {.185f, .11f, .054f});
    for (int k = 0; k < 2; ++k) out.flat.push_back(kit.model("Card", part, [&](Frame f) { card(f, s.child("card", k), k ? Vec2{.31f, .22f} : Vec2{.19f, .13f}, board_, k ? .5f : .2f); }));
    M metal = kit.steel("can_metal", .25f, {.42f, .42f, .41f}), cap = kit.plastic("bottle_cap", {.03f, .09f, .32f}, .5f);
    M pet = kit.clear("pet", {.66f, .76f, .78f}), green = kit.clear("green_pet", {.2f, .5f, .22f});
    M paints[]{kit.enamel("can_red", {.32f, .016f, .012f}, .4f, .2f), kit.enamel("can_blue", {.02f, .07f, .28f}, .4f, .2f)};
    for (int k = 0; k < 2; ++k) out.small.push_back(kit.model("Can", part, [&](Frame f) { squashed_can(f, s.child("can", k), paints[k], metal); }));
    for (int k = 0; k < 3; ++k) out.small.push_back(kit.model("Bottle", part, [&](Frame f) { crushed_bottle(f, s.child("bottle", k), k == 1 ? green : pet, cap, k == 2 ? .35f : .8f); }));
    if (with_sacks) {
        constexpr Vec3 colours[]{{.012f, .012f, .013f}, {.02f, .055f, .17f}, {.46f, .45f, .42f}};
        for (int k = 0; k < 3; ++k) {
            M mat = kit.film("sack_" + std::to_string(k), colours[k], k ? .45f : .03f, k ? .35f : .16f);
            out.sacks.push_back(kit.model("Refuse sack", part, [&](Frame f) { refuse_sack(f, s.child("sack", k), 1, mat); }));
        }
    }
    return out;
}
} // namespace goods
