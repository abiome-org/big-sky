#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

void pot(Frame f, float radius, float height, M metal, bool lid) {
    float r = radius, h = height;
    turn(f, {{0, 0}, {.8f * r, 0}, {.93f * r, .02f}, {r, .3f * h}, {r, .75f * h}, {.95f * r, h - .01f}, {1.06f * r, h}, {1.06f * r, h + .003f}, {.93f * r, h - .004f}, {.97f * r, .5f * h}, {0, .02f}}, metal, {.sides = 32, .crease = .75f});
    if (lid) {
        turn(f, {{1.05f * r, h + .003f}, {1.05f * r, h + .01f}, {.9f * r, h + .016f}, {.45f * r, h + .04f}, {.012f, h + .046f}, {.01f, h + .056f}, {.022f, h + .062f}, {.02f, h + .074f}, {0, h + .076f}}, metal, {.sides = 32, .uv = {0, kRaised}, .crease = .8f});
    }
    for (float s : {-1.f, 1.f}) tube(f, {{s * .97f * r, -.035f, .74f * h}, {s * (r + .03f), -.028f, .76f * h}, {s * (r + .03f), .028f, .76f * h}, {s * .97f * r, .035f, .74f * h}}, .0045f, metal, 7, 3);
}
void kettle(Frame f, M metal, M grip) {
    turn(f, {{0, 0}, {.085f, 0}, {.1f, .012f}, {.106f, .05f}, {.098f, .09f}, {.07f, .125f}, {.045f, .134f}, {.045f, .14f}, {.02f, .148f}, {.008f, .15f}, {.012f, .166f}, {0, .17f}}, metal, {.sides = 28, .crease = .8f});
    tube(f, {{.09f, 0, .045f}, {.13f, 0, .07f}, {.148f, 0, .115f}, {.165f, 0, .128f}}, .0125f, metal, 9, 4);
    tube(f, {{-.075f, 0, .112f}, {-.085f, 0, .18f}, {-.04f, 0, .225f}, {.04f, 0, .225f}, {.085f, 0, .18f}, {.075f, 0, .112f}}, .006f, grip, 8, 4);
}

// Kitchen corner: a charcoal stove, a three-stone fire, pots, a stool and split firewood.
// Parameters: hearth (0 omits the three-stone fire), firewood (0 to 1), lit (0 to 1).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "charcoal_brazier_pots", "object.household", seed, env);
    auto stove = kit.part("Charcoal stove", "object.household"), ware = kit.part("Cooking pots", "object.household"), fuel = kit.part("Fuel", "object.household");
    bool hearth = in.get_float("hearth", 1) > .5f;
    float firewood = saturate(in.get_float("firewood", .8f)), lit = saturate(in.get_float("lit", .6f));
    Rng r(seed.child("kitchen"));
    M tin = kit.steel("stove_tin", .62f, {.2f, .19f, .18f}), clay = kit.plain("fired_clay", B::WeatheredRedBrick, {.26f, .115f, .06f}, .34f, .9f);
    M clean = kit.cookware("aluminium", .25f), sooty = kit.cookware("sooty_aluminium", .95f), enamel = kit.enamel("enamelware", household_colour(r.range_int(0, 7)), .4f, .12f, .2f);
    M wood = kit.timber("firewood", {.21f, .135f, .075f}, .36f, .35f), bark = kit.plain("bark", B::PonderosaBarkOuter, {.075f, .052f, .036f}, .18f, .92f), black = kit.plain("grip", B::DarkInterior, {.02f, .019f, .018f}, .03f, .6f);
    float glow_salt = kit.salt("coals");
    M coal = kit.skin("coals", B::DarkInterior, {.03f, .028f, .026f}, .05f, .95f, [=](Vec2 p) {
        float ash = smoothstep(.0f, .45f, cloud(p, 26, glow_salt));
        return Skin{lerp({.018f, .017f, .016f}, {.4f, .38f, .35f}, .8f * ash), lerpf(.02f, .4f, ash), .95f};
    });
    size_t lump = kit.model("Charcoal", fuel, [&](Frame f) {
        RockOptions o{.subdivisions = 1, .fracture_planes = 7, .fracture_strength = .4f, .material = coal, .part = fuel};
        Mesh m = geom_ops::make_displaced_rock(seed.child("coal"), {.024f, .017f, .014f}, o);
        for (auto& uv : m.uvs) uv = uv + Vec2{3, 3};
        f.add(m);
    });
    auto embers = [&](Vec3 c, float radius, int count) {
        for (int k = 0; k < count; ++k) {
            Vec2 d = r.disk() * radius;
            Vec3 axis = r.unit_sphere();
            float turn_by = r.range(0, kPi), size = r.range(.7f, 1.3f);
            kit.put(lump, at(c.x + d.x, c.y + d.y, c.z + .012f * (1 - length(d) / radius)) * Mat4::rotation_axis(axis, turn_by) * Mat4::scale(size));
            if (lit > 0 && k % 3 == 0) kit.out.instances[lump].states.back().char_temp_k = 780 + 260 * lit;
        }
    };

    // Waisted tin stove with a clay liner, an air door and three pot rests.
    Frame s = kit.group("Stove", stove).offset(-.42f, .05f, -.012f);
    turn(s, {{0, .012f}, {.145f, .012f}, {.15f, 0}, {.153f, .003f}, {.118f, .15f}, {.121f, .154f}, {.118f, .158f}, {.168f, .27f}, {.174f, .272f}, {.174f, .28f}, {.16f, .28f}}, tin, {.sides = 32, .crease = .5f});
    turn(s, {{.166f, .277f}, {.162f, .288f}, {.14f, .288f}, {.13f, .275f}, {.098f, .205f}, {0, .2f}}, clay, {.sides = 28, .crease = .9f});
    s.box({0, .137f, .07f}, {.095f, .012f, .068f}, black, .002f);
    s.local(at(-.052f, .147f, .07f) * rz(.95f)).box({.05f, 0, 0}, {.1f, .003f, .075f}, tin, .001f);
    for (float x : {-1.f, 1.f}) tube(s, {{x * .15f, -.03f, .235f}, {x * .2f, -.03f, .245f}, {x * .2f, .03f, .245f}, {x * .15f, .03f, .235f}}, .004f, tin, 7, 3);
    for (int k = 0; k < 3; ++k) s.local(rz(.5f + kTwoPi * k / 3)).box({.135f, 0, .292f}, {.055f, .012f, .028f}, tin, .002f);
    embers({-.42f, .05f, .222f}, .095f, 26);
    bool cooking = r.chance(.75f);
    if (cooking) pot(kit.group("Pot on the stove", ware).offset(-.42f, .05f, .294f).local(rz(r.range(0, 3))), .15f, .15f, sooty, true);
    else kettle(kit.group("Kettle on the stove", ware).offset(-.42f, .05f, .294f).local(rz(r.range(0, 3))), sooty, black);

    if (hearth) {
        Frame h = kit.group("Hearth stones", stove);
        M stone = kit.plain("burnt_stone", B::SierraGranite, {.085f, .078f, .07f}, .1f, .92f);
        for (int k = 0; k < 3; ++k) {
            float a = .4f + kTwoPi * k / 3;
            RockOptions o{.subdivisions = 2, .fracture_planes = 9, .fracture_strength = .3f, .material = stone, .part = stove};
            h.offset(.32f + .2f * std::cos(a), .1f + .2f * std::sin(a), .055f).add(geom_ops::make_displaced_rock(seed.child("hearth", k), {.1f, .085f, .1f}, o), .2f * k);
        }
        for (int k = 0; k < 5; ++k) { // sticks fed in from the open sides
            float a = .4f + kTwoPi * ((k % 3) + .5f) / 3 + r.range(-.2f, .2f), len = r.range(.38f, .6f), thick = r.range(.012f, .024f);
            Vec3 in_end{.32f + .05f * std::cos(a), .1f + .05f * std::sin(a), .035f}, out_end{.32f + len * std::cos(a), .1f + len * std::sin(a), .012f + thick * .6f};
            kit.group("Burning sticks", fuel).weathered_timber(seed.child("stick", k), in_end, out_end, Vec2(thick), k % 2 ? bark : wood, true, .012f);
        }
        embers({.32f, .1f, .012f}, .12f, 34);
        pot(kit.group("Pot on the hearth", ware).offset(.32f, .1f, .135f).local(rz(.6f)), .175f, .2f, sooty, r.chance(.6f));
    }
    // Clean pots stacked aside, a spoon and an enamel bowl.
    Frame p = kit.group("Pots aside", ware);
    pot(p.offset(-.08f, -.42f, -.003f), .165f, .13f, clean, false);
    pot(p.offset(-.075f, -.415f, .024f).local(rz(1.1f)), .14f, .12f, clean, true);
    turn(p.offset(.2f, -.4f, -.002f), {{0, .004f}, {.05f, 0}, {.055f, .003f}, {.11f, .052f}, {.116f, .054f}, {.114f, .058f}, {.106f, .054f}, {.05f, .009f}, {0, .008f}}, enamel, {.sides = 30, .crease = .8f});
    tube(p, {{.15f, -.42f, .05f}, {.2f, -.38f, .035f}, {.33f, -.29f, .085f}}, .0055f, wood, 7, 4);
    // Low stool.
    Frame st = kit.group("Stool", stove).offset(-.45f, .62f, 0).local(rz(r.range(-.5f, .5f)));
    board(st, seed.child("seat"), {-.17f, 0, .235f}, {.17f, 0, .235f}, .22f, .028f, wood);
    for (float x : {-.12f, .12f}) board(st, seed.child("stool leg", x > 0), {x, -.095f, .11f}, {x, .095f, .11f}, .024f, .225f, wood, Z);

    // Split billets, corded in a low stack. The bark side shows on some.
    int billets = int(26 * firewood);
    Frame pile = kit.group("Firewood", fuel);
    for (int k = 0, row = 0, col = 0; k < billets; ++k) {
        int across = 7 - row;
        float len = r.range(.36f, .47f), thick = r.range(.026f, .038f), x = .72f + (col - .5f * across) * .078f, y = -.3f + r.range(-.03f, .03f), dz = r.range(-.008f, .008f), skew = r.range(-.05f, .05f);
        pile.weathered_timber(seed.child("billet", k), {x, y - len / 2, .03f + row * .062f + dz}, {x + skew, y + len / 2, .03f + row * .062f - dz}, {thick, .85f * thick}, k % 3 ? wood : bark, k % 3 == 0, .01f);
        if (++col > across) col = 0, ++row;
    }
    return kit.finish(38, 2.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("charcoal_brazier_pots", "object.household", "Charcoal stove, three-stone fire, cooking pots, stool and firewood", generate)
