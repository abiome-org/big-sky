#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Field stores on a pallet: wooden ammunition boxes, steel cans and ration cartons.
// Parameters: stock (0 to 1), pallet (0 stacks them on the ground), color (green, tan).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "military_ammo_ration_cases", "object.military", seed, env);
    auto part = kit.part("Stores", "object.military"), base = kit.part("Pallet", "object.military");
    Rng r(seed.child("stores"));
    float stock = clampf(in.get_float("stock", .85f), 0, 1);
    bool tan = in.get_string("color", "green") == "tan", raised = in.get_float("pallet", 1) > .5f;
    Vec3 olive = tan ? Vec3{.22f, .165f, .095f} : Vec3{.05f, .062f, .026f};
    float s = kit.salt("stencil"), w = kit.wear;
    // Stencilled deal boards: paint worn off the arrises and handled places.
    M crate = kit.skin("stencilled_box", B::WeatheredTimber, olive, .25f, .8f, [=](Vec2 p) {
        float grain = noise(p, 3, 150, s), broad = cloud(p, 5, s + 1), rub = smoothstep(.5f, .7f, .35f * w + .7f * broad + .4f * grain), seam = bump(std::remainder(p.y - .015f, .1f), 0, .004f);
        float ink = 0;
        if (p.y < 1 && p.y > 0) {
            float x = std::remainder(p.x, .9f); // half the girth, so the long sides are marked and the ends are not
            ink = std::max(lettering_centred("7.62 MM", {x, p.y}, {0, .175f}, .036f, 1.1f), std::max(lettering_centred("840 CTG", {x, p.y}, {0, .115f}, .028f, 1), lettering_centred("LOT 4-81", {x, p.y}, {0, .07f}, .02f, 1)));
        }
        Vec3 c = olive * (1 + .3f * grain + .35f * broad);
        c = lerp(c, {.5f, .42f, .1f}, .8f * ink);
        c = lerp(c, Vec3{.2f, .145f, .085f} * (1 + .4f * grain), rub) * (1 - .75f * seam);
        return Skin{c, .25f, .82f, 0, {0, .25f * grain}};
    });
    M can = kit.enamel("can_enamel", olive * .9f, .2f, .32f, .5f), rope = kit.weave("rope", {.3f, .23f, .13f}, .5f, {}, ""), steel = kit.steel("hasps", .45f), wood = kit.timber("pallet_wood", {.22f, .155f, .09f});
    M ration = kit.carton("ration_carton", {.05f, .045f, .035f}, "RATION 24H", {.2f, .125f, .063f}, .03f, .72f);
    constexpr Vec3 box{.56f, .34f, .23f}, tin{.155f, .28f, .19f}, card_{.42f, .3f, .24f};
    size_t crates[2], cans, cartons;
    for (int k = 0; k < 2; ++k)
        crates[k] = kit.model("Ammunition box", part, [&](Frame f) {
            block(f, box, .004f, crate, {.sides = 4, .uv = {1.8f * k - .285f, 0}});
            for (float x : {-.2f, .2f})
                for (float z : {.012f, box.z - .012f}) f.box({x, 0, z}, {.05f, box.y + .03f, .026f}, crate, .003f, .2f);
            for (float side : {-1.f, 1.f}) {
                f.box({side * (box.x / 2 + .008f), 0, .14f}, {.018f, .22f, .045f}, crate, .003f, -.3f);
                tube(f, {{side * (box.x / 2 + .012f), -.09f, .14f}, {side * (box.x / 2 + .045f), -.05f, .1f}, {side * (box.x / 2 + .05f), .05f, .098f}, {side * (box.x / 2 + .012f), .09f, .14f}}, .0075f, rope, 7, 4);
                f.box({side * .15f, box.y / 2 + .004f, .185f}, {.028f, .006f, .07f}, steel, .001f);
                turn(f.local(at(side * .15f, box.y / 2 + .006f, .17f) * rx(-kHalfPi)), {{.011f, 0}, {.011f, .012f}, {0, .013f}}, steel, {.sides = 10, .uv = {0, kRaised}});
            }
        });
    cans = kit.model("Ammunition can", part, [&](Frame f) {
        block(f, {tin.x - .008f, tin.y - .008f, tin.z - .025f}, .012f, can, {.sides = 12});
        block(f.offset(0, 0, tin.z - .03f), {tin.x, tin.y, .024f}, .006f, can, {.sides = 12, .uv = {1, kRaised}});
        for (float sgn : {-1.f, 1.f}) block(f.local(at(sgn * (tin.x / 2 - .006f), 0, .08f) * ry(sgn * kHalfPi)), {.1f, .19f, .005f}, .002f, can, {.sides = 8, .uv = {sgn, kRaised}}); // pressed panels
        tube(f, {{0, -.07f, tin.z - .008f}, {0, -.066f, tin.z + .012f}, {0, -.04f, tin.z + .016f}, {0, .04f, tin.z + .016f}, {0, .066f, tin.z + .012f}, {0, .07f, tin.z - .008f}}, .0045f, can, 7, 3);
        f.box({0, tin.y / 2 + .004f, tin.z - .05f}, {.045f, .01f, .075f}, can, .002f, .3f);
        f.box({0, -tin.y / 2 - .002f, tin.z - .035f}, {.06f, .008f, .03f}, can, .002f);
    });
    cartons = kit.model("Ration carton", part, [&](Frame f) {
        block(f, card_, .006f, ration, {.sides = 8, .uv = {-.214f, 0}});
        f.box({0, 0, card_.z + .0006f}, {card_.x - .004f, .05f, .0012f}, kit.plastic("tape", {.2f, .135f, .06f}, .5f, .3f), 0);
    });
    if (raised) pallet(kit.group("Pallet", base).offset(0, 0, -.014f), seed.child("pallet"), wood);
    float floor = raised ? .131f : -.012f;
    auto put = [&](size_t m, Vec3 p, float yaw) {
        float shade = r.range(.82f, 1.12f), turn_ = r.range(-.035f, .035f), dx = r.range(-.008f, .008f);
        kit.put(m, at(p + Vec3{dx, 0, floor}) * rz(yaw + turn_), Vec3(shade));
    };
    // Two columns of wooden boxes, and cartons with cans on top at the other end.
    int tall = std::max(1, int(std::round(4 * stock)));
    for (int l = 0; l < tall; ++l)
        for (float y : {-.19f, .19f})
            if (l < tall - 1 || y < 0 || stock > .95f) put(crates[l % 2], {-.3f, y, l * (box.z + .013f)}, y < 0 ? kPi : 0);
    int rows = std::max(1, int(std::round(3 * stock)));
    for (int l = 0; l < rows; ++l)
        for (float y : {-.17f, .17f})
            if (l < rows - 1 || y < 0) put(cartons, {.28f, y, l * (card_.z + .002f)}, 0);
    float shelf = (rows - 1) * (card_.z + .002f);
    for (int k = 0; k < 2; ++k) put(cans, {.17f + .18f * k, .19f, shelf}, 0);
    // A few taken off the stack for use.
    for (int k = 0; k < 3; ++k) {
        float x = -.35f + .2f * k + r.range(-.02f, .02f), yaw = r.range(-.35f, .35f);
        put(cans, {x, .68f, -floor - .008f}, yaw);
    }
    put(crates[0], {.42f, .75f, -floor - .01f}, .35f);
    return kit.finish(420 * stock + 40, 3);
}
} // namespace

SIERRA_DEFINE_ASSET("military_ammo_ration_cases", "object.military", "Pallet of ammunition boxes, cans and ration cartons", generate)
