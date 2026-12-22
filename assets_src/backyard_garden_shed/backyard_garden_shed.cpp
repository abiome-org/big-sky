#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr float kGroove = .1525f;

struct Finishes {
    MaterialId iron, treated, stud, ash, barrow, terracotta, compost, leaf, bloom;
    explicit Finishes(StructureKit& kit) {
        auto& m = kit.materials;
        iron = m.finish(B::StandingSeamSteel, "black_hinge_iron", {.024f, .023f, .022f}, .038f, .5f);
        m.tune(iron, [](PhysicalMaterial& p) { p.weathering_tint = {.1f, .085f, .06f}; }); // black enamel chalks instead of rusting
        treated = m.finish(B::WeatheredTimber, "treated_pine", {.19f, .165f, .105f}, .33f, .82f);
        stud = m.finish(B::WeatheredTimber, "shed_stud", {.34f, .225f, .125f}, .47f, .82f);
        ash = m.finish(B::WeatheredTimber, "ash_handle", {.33f, .21f, .105f}, .46f, .55f);
        barrow = m.finish(B::DarkPaintedWood, "barrow_green", {.03f, .085f, .042f}, .16f, .42f);
        m.tune(barrow, [](PhysicalMaterial& p) { p.micro_detail = D::None; });
        terracotta = m.finish(B::WeatheredRedBrick, "terracotta", {.25f, .1f, .052f}, .31f, .85f);
        compost = m.finish(B::DampSoil, "leaf_compost", {.031f, .02f, .012f}, .07f, .95f);
        float dull = .6f * kit.env.burn_severity;
        auto foliage = [&](const char* name, Vec3 rgb, float nir) {
            auto id = m.finish(B::LiveGrass, name, lerp(rgb, {.06f, .045f, .03f}, dull), nir * (1 - dull), .4f);
            m.tune(id, [&](PhysicalMaterial& p) {
                p.transmittance = Spectrum12::from_rgb_and_nir(rgb * Vec3{.75f, .95f, .5f}, .34f * (1 - dull));
            });
            return id;
        };
        leaf = foliage("garden_leaf", {.042f, .083f, .026f}, .5f);
        bloom = foliage("marigold_petal", {.62f, .21f, .02f}, .58f);
    }
};

// Leaf of the braced barn doors, drawn from its hinge toward the meeting stile. `way` is +1 for a hinge on the left.
void barn_leaf(const StructureKit& kit, const Finishes& fin, Frame hinge, Seed key, float w, float h, float way, float open) {
    auto f = hinge.local(Mat4::rotation_y(-way * open)).offset(way * w / 2, h / 2, 0);
    auto trim = f.as(kit.parts.trim);
    MaterialId red = kit.mat.wall, white = kit.mat.trim;
    constexpr int planks = 5;
    float pw = (w - .01f) / planks;
    for (int i = 0; i < planks; ++i)
        f.box({(i - (planks - 1) / 2.f) * pw, 0, 0}, {pw - .007f, h, .016f}, red, .002f, Rng(key.child("plank", i)).range(-.3f, .3f));
    f.box({0, 0, -.012f}, {w - .012f, h - .01f, .01f}, red, 0, -.8f);
    for (float e : {-1.f, 1.f}) {
        trim.box({e * (w / 2 - .047f), 0, .018f}, {.09f, h, .02f}, white, .002f);
        trim.box({0, e * (h / 2 - .047f), .018f}, {w - .18f, .09f, .02f}, white, .002f);
        float y = e > 0 ? h / 4 - .015f : -h / 4 - .02f, d = h / 4 - .08f, x = way * (w / 2 - .095f);
        trim.beam({-x, y - e * d, .017f}, {x, y + e * d, .017f}, .075f, .018f, white, {0, 0, 1}, .002f);
    }
    trim.box({0, -.02f, .018f}, {w - .18f, .09f, .02f}, white, .002f);
    auto strap = f.offset(-way * w / 2, 0, .03f).local(Mat4::scale({way, 1, 1}));
    for (float y : {-h / 2 + .24f, .02f, h / 2 - .24f}) {
        strap.box({.17f, y, .002f}, {.34f, .036f, .006f}, fin.iron, .002f);
        strap.poly({{.33f, y - .018f, .005f}, {.38f, y - .028f, .005f}, {.43f, y, .005f}, {.38f, y + .028f, .005f}, {.33f, y + .018f, .005f}}, fin.iron);
        strap.box({-.045f, y, .001f}, {.07f, .11f, .006f}, fin.iron, .002f);
        strap.rod({-.004f, y - .055f, .006f}, {-.004f, y + .055f, .006f}, .0085f, fin.iron);
        for (float x : {.07f, .17f, .28f}) strap.rod({x, y, .003f}, {x, y, .011f}, .0075f, kit.mat.metal, 8);
    }
}

void louvered_vent(const StructureKit& kit, Frame wall, Vec2 size) {
    MaterialId white = kit.mat.trim;
    wall.box({0, 0, .006f}, {size.x, size.y, .012f}, kit.mat.dark);
    for (float e : {-1.f, 1.f}) {
        wall.box({e * (size.x / 2 + .015f), 0, .014f}, {.05f, size.y + .08f, .036f}, white, .002f);
        wall.box({0, e * (size.y / 2 + .015f), .014f}, {size.x - .02f, .05f, .036f}, white, .002f);
    }
    for (float y = -size.y / 2 + .025f; y < size.y / 2; y += .042f)
        wall.offset(0, y, .016f).local(Mat4::rotation_x(.7f)).box({}, {size.x, .007f, .04f}, white);
}

void pot(Frame f, const StructureKit& kit, MaterialId clay, float k, bool filled = true) {
    const Vec2 body[]{{0, 0}, {.078f * k, 0}, {.112f * k, .17f * k}, {.13f * k, .17f * k}, {.134f * k, .215f * k}, {.118f * k, .215f * k}, {.1f * k, .03f * k}};
    f.lathe(body, clay, 26);
    if (filled) f.rod({0, 0, .17f * k}, {0, 0, .205f * k}, .114f * k, kit.mat.soil, 24);
}

// Unit-radius plant: twigs under a shell of folded leaves, some of them flower heads.
Prototype shrub(const StructureKit& kit, const Finishes& fin, PartId part, Seed key, int leaves, bool flowering) {
    Prototype p{"Shrub", {}, {}, {}};
    auto f = Frame{p.meshes.emplace_back(), part}.lifted(1);
    auto& twigs = p.curves.emplace_back();
    twigs.type = CurveSet::CurveType::RoundBSpline;
    twigs.material = mat_id(B::PonderosaBarkOuter);
    twigs.part = part;
    for (int i = 0; i < leaves; ++i) {
        Rng r(key.child("leaf", i));
        Vec3 d = r.unit_sphere(), stray = r.unit_sphere(), roll = r.unit_sphere();
        d.z = std::abs(d.z) * 1.05f - .12f;
        Vec3 c = d * ((.62f + .42f * safe_pow(r.uniform(), .6f)) * (1 + .3f * gradient_noise(d * 2.3f + kit.phase)));
        Vec3 out = normalize(d + stray * .75f + Vec3{0, 0, .3f}), side = normalize(cross(out, roll)), n = cross(side, out);
        float l = .16f * r.range(.7f, 1.3f), w = l * r.range(.24f, .34f), tint = r.range(-.8f, .7f);
        if (i % 14 == 0) twigs.add_strand({Vec3{d.x, d.y, 0} * .06f, c * Vec3{.35f, .35f, .5f}, c * .8f, c}, {.012f, .008f, .005f, .002f});
        Vec3 mid = c + out * (.48f * l) + n * (.35f * w), tip = c + out * l - n * (.3f * w); // folded along the midrib
        MaterialId blade = flowering && i % 6 == 0 ? fin.bloom : fin.leaf;
        f.poly({c, mid + side * w, tip}, blade, tint);
        f.poly({c, tip, mid - side * w}, blade, tint);
    }
    return p;
}

void wheelbarrow(const StructureKit& kit, const Finishes& fin, Frame f, Seed key) {
    // Lofted steel tray with a rolled rim. The nose leans over the wheel.
    auto shell = [&](float u, float v) {
        float c = std::cos(kTwoPi * u), s = std::sin(kTwoPi * u);
        auto square = [](float x) { return std::copysign(safe_pow(std::abs(x), .55f), x); };
        return Vec3{lerpf(.23f, .42f, v) * square(c) + (c > 0 ? .13f : -.02f) * v, lerpf(.17f, .31f, v) * square(s),
                    .34f + .24f * v + .035f * v * std::max(0.f, c)};
    };
    f.add(make_grid(48, 4, fin.barrow, f.part, shell));
    f.add(make_grid(48, 4, fin.barrow, f.part, [&](float u, float v) { return shell(1 - u, v) * Vec3{.985f, .985f, 1}; }));
    f.box({.03f, 0, .342f}, {.44f, .32f, .006f}, fin.barrow);
    for (int i = 0; i < 48; ++i) f.rod(shell(i / 48.f, 1), shell((i + 1) / 48.f, 1), .009f, fin.barrow, 8);
    for (float e : {-1.f, 1.f}) {
        f.beam({.62f, e * .09f, .22f}, {-.78f, e * .27f, .5f}, .036f, .036f, fin.ash);
        f.rod({-.62f, e * .25f, .468f}, {-.82f, e * .275f, .508f}, .021f, kit.mat.rubber, 14);
        const Vec3 leg[]{{-.1f, e * .18f, .35f}, {-.2f, e * .2f, .03f}, {-.27f, e * .2f, 0}, {-.34f, e * .2f, .03f}, {-.42f, e * .22f, .42f}};
        f.pipe(leg, .009f, fin.iron, 8);
        f.rod({.6f, e * .09f, .2f}, {.6f, e * .045f, .2f}, .02f, fin.iron, 10);
    }
    auto wheel = f.offset(.6f, 0, .2f).local(Mat4::rotation_x(kHalfPi));
    std::vector<Vec2> tire;
    for (int i = 0; i <= 12; ++i) tire.push_back({.15f + .042f * std::cos(kTwoPi * i / 12), .042f * std::sin(kTwoPi * i / 12)});
    wheel.lathe(tire, kit.mat.rubber, 32);
    wheel.rod({0, 0, -.028f}, {0, 0, .028f}, .115f, kit.mat.metal, 24);
    f.offset(.02f, 0, .5f).add(geom_ops::make_displaced_rock(key, {.37f, .27f, .15f}, {.subdivisions = 4, .fracture_planes = 0, .micro_roughness = .06f, .material = fin.compost, .part = f.part}));
}

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "backyard_garden_shed";
    asset.category = "building.residential";
    MaterialKit(asset).finish(B::DarkPaintedWood, "barn_red_siding", {.118f, .0165f, .0105f}, .33f, .64f);
    MaterialKit(asset).finish(B::AsphaltWeathered, "charcoal_three_tab", {.058f, .056f, .054f}, .075f, .93f);
    constexpr float glazing = .06f;
    auto p = StructureParams::from_asset_params(in, {
        .width = 3.6f, .depth = 2.8f, .eave_height = 2.32f, .roof_pitch_deg = 34.2f, .foundation_height = .2f,
        .wall_material = "barn_red_siding", .roof_material = "charcoal_three_tab", .window_ratio = glazing},
        {.width = {2, 7}, .depth = {1.6f, 5}, .eave_height = {1.9f, 3.4f}});
    p.native_door = .383f;
    StructureKit kit(asset, p, seed, env);
    Finishes fin(kit);
    const float hx = p.width / 2, hy = p.depth / 2, sill = clampf(p.foundation_height, .15f, .6f), floor = sill + .06f;
    MaterialId white = kit.mat.trim;

    auto roof = RoofSpec::from(p);
    if (!p.has("roof_material")) roof.covering = Covering::Shingle;
    roof.overhang = .2f;
    roof.rake = .17f;
    roof.fascia = .105f;
    roof.soffit = false;
    roof.gutter = Gutter::None;
    auto covering = kit.group("Roof", kit.parts.roof);
    auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
    scatter_roof_clutter(kit, covering, surface, seed.child("clutter"));

    // Double doors left of center and a sash light on the right. Elevation X runs to the right seen from outside.
    float door_w = std::min(1.52f, .42f * p.width), head = std::min(2.06f, p.eave_height - .26f), door_x = -.117f * p.width;
    float light = std::min(1.3f, std::sqrt(p.window_ratio / glazing)), light_x = .314f * p.width, light_y = std::min(floor + .86f, p.eave_height - .36f - .74f * light);
    WindowSpec sash{.width = .6f * light, .height = .74f * light, .columns = 2, .rows = 1, .recess = .05f, .casing = .068f, .cover = WindowCover::None, .room = 0};
    WindowSpec slider = sash;
    slider.sash = Sash::Sliding;
    slider.width = .7f * light;
    slider.height = .6f * light;
    slider.columns = 1;
    WallSpec siding{.material = kit.mat.wall, .covering = p.has("wall_material") ? covering_of(p.wall_material) : Covering::BoardBatten,
                    .thickness = 0, .corner_board = .092f};
    bool lit = light > .3f;
    for (auto side : kWallSides) {
        std::vector<Opening> holes;
        if (side == WallSide::Front) holes.push_back({.rect = Rect2D::at(door_x, sill, door_w, head - sill)});
        if (lit && side == WallSide::Front) holes.push_back(window_opening(light_x, light_y, sash));
        if (lit && side == WallSide::Left) holes.push_back(window_opening(0, floor + .89f, slider));
        auto wall = wall_frame(kit.group("Siding", kit.parts.wall), roof, side);
        auto area = roof_wall_area(roof, side, sill);
        add_wall(kit, wall, seed.child("wall", int(side)), area, siding, holes);
        auto extent = area.bounds();
        if (siding.covering == Covering::BoardBatten) {
            // The T1-11 sheet is grooved midway between battens.
            for (auto& h : holes) area.holes.push_back(h.rect);
            for (float x = extent.lo.x + kGroove; x < extent.hi.x; x += 2 * kGroove)
                wall.panel(area, rect_polygon({{x - .0045f, extent.lo.y}, {x + .0045f, extent.hi.y}}), [](Vec2) { return .0015f; }, kit.mat.dark);
        }
        wall.as(kit.parts.trim).box({0, sill + .03f, .015f}, {extent.size().x - .1f, .09f, .018f}, white, .002f);
        bool gable = roof.type == RoofType::Gable && (side == WallSide::Left || side == WallSide::Right);
        if (gable && p.ridge_height - p.eave_height > .7f)
            louvered_vent(kit, wall.as(kit.parts.trim).offset(0, p.ridge_height - .46f, .012f), {.24f, .3f});
        if (roof.type == RoofType::Gable && !gable) // rafter tails below the fascia
            for (float x = -hx; x <= hx + .01f; x += p.width / std::round(p.width / .44f))
                wall.as(kit.parts.frame).beam({x, p.eave_height - .085f, 0}, {x, p.eave_height - .085f - roof.overhang * (p.ridge_height - p.eave_height) / hy, roof.overhang - .02f},
                                              .038f, .085f, fin.stud, {0, 1, 0});
    }

    auto front = wall_frame(kit.group("Barn doors", kit.parts.door), roof, WallSide::Front);
    kit.record(StructureKit::Fixture::Kind::Door, front.offset(door_x, sill, 0), {door_w, head - sill});
    auto casing = front.as(kit.parts.trim);
    for (float e : {-1.f, 1.f}) casing.box({door_x + e * (door_w / 2 + .042f), (sill + head) / 2, .022f}, {.09f, head - sill, .03f}, white, .002f);
    casing.box({door_x, head + .05f, .025f}, {door_w + .24f, .1f, .036f}, white, .002f);
    casing.box({door_x, floor - .012f, -.03f}, {door_w, .03f, .12f}, fin.treated, .003f);
    float leaf_w = door_w / 2 - .006f, leaf_h = head - floor - .015f, ajar = saturate(in.get_float("door_open", .5f));
    barn_leaf(kit, fin, front.offset(door_x - door_w / 2 + .003f, floor + .005f, .012f), seed.child("leaf", 0), leaf_w, leaf_h, 1, 1.9f * ajar);
    barn_leaf(kit, fin, front.offset(door_x + door_w / 2 - .003f, floor + .005f, .006f), seed.child("leaf", 1), leaf_w, leaf_h, -1, 0);
    auto hasp = front.offset(door_x + .05f, 1.12f, .034f);
    hasp.box({}, {.13f, .04f, .006f}, fin.iron, .002f);
    const Vec3 pull[]{{.02f, -.19f, 0}, {.02f, -.165f, .038f}, {.02f, -.06f, .038f}, {.02f, -.035f, 0}};
    hasp.pipe(pull, .006f, fin.iron, 8);

    // Skids on paver blocks, with the floor, studs and shelving seen through the open leaf.
    auto base = kit.group("Blocks and skids", kit.parts.foundation);
    for (float y : {-hy + .28f, 0.f, hy - .28f}) {
        int bays = std::max(1, int(std::lround(p.width / 1.8f)));
        for (int i = 0; i <= bays; ++i) {
            Rng r(seed.child("block", i).child(int(y * 100) + 1000));
            float yaw = r.range(-.05f, .05f), tone = r.range(-.5f, .5f);
            base.offset(lerpf(-hx + .25f, hx - .25f, float(i) / bays), y, (sill - .58f) / 2).local(Mat4::rotation_z(yaw)).box({}, {.4f, .4f, sill + .32f}, kit.mat.concrete, .009f, tone);
        }
        base.box({0, y, sill - .085f}, {p.width + .02f, .09f, .095f}, fin.treated, .003f);
    }
    auto room = kit.group("Interior", kit.parts.interior);
    for (float x = -hx + .1f; x < hx; x += .2f) room.box({x, 0, floor - .035f}, {.196f, p.depth - .05f, .07f}, fin.stud, .002f, .3f * gradient_noise(kit.phase + Vec3{x * 9, 0, 0}));
    for (float x = -hx + .2f; x < hx - .1f; x += .4f) room.box({x, -hy + .07f, (floor + p.eave_height) / 2}, {.04f, .085f, p.eave_height - floor - .1f}, fin.stud);
    for (float z : {.95f, 1.45f}) room.box({0, -hy + .27f, z}, {.72f * p.width, .3f, .025f}, fin.stud);
    for (int i = 0; i < 14; ++i) {
        Rng r(seed.child("shelf", i));
        float x = (i / 13.f - .5f) * .65f * p.width, z = i % 2 ? .965f : 1.465f, h = r.range(.1f, .22f), rad = r.range(.05f, .08f);
        room.rod({x, -hy + .27f, z}, {x, -hy + .27f, z + h}, rad, std::array{fin.terracotta, kit.mat.metal, fin.barrow}[i % 3], 16);
    }
    room.box({.28f * p.width, -.46f * hy, .62f}, {.55f, .95f, .32f}, fin.barrow, .06f);

    // Plank ramp on sleepers.
    auto ramp = kit.group("Treated ramp", asset.register_part("Treated ramp", "building.deck")).offset(-door_x, hy + .03f, 0);
    float angle = std::atan2(floor - .05f, .95f);
    for (int i = 0; i < 7; ++i) {
        float y = .075f + i * .14f, tone = .5f * gradient_noise(kit.phase + Vec3{0, i * 1.7f, 0});
        ramp.offset(0, y, floor - .025f - y * std::tan(angle)).local(Mat4::rotation_x(-angle)).box({}, {door_w - .02f, .134f, .036f}, fin.treated, .003f, tone);
    }
    for (float x : {-.45f, 0.f, .45f}) ramp.beam({x * door_w, .02f, floor - .1f}, {x * door_w, .98f, -.02f}, .04f, .09f, fin.treated);

    Rect2D footprint{{-hx, -hy}, {hx, hy}}, pad{{-hx - .62f, -hy - .65f}, {hx + .62f, hy + 1.05f}};
    add_flatten_cutout(asset, p.site_context > 0 ? pad : footprint, 0, p.site_context > 0 ? 1.9f : .4f, 1.8f);
    if (p.site_context > 0) {
        PartId plants = asset.register_part("Garden plants", "vegetation.shrub"), gravel = asset.register_part("Gravel pad", "ground.gravel");
        bool alive = env.burn_severity < .5f && env.season > .12f, warm = env.season > .3f && env.season < .8f;
        std::array<size_t, 2> bushes{};
        for (int i : {0, 1}) bushes[i] = kit.repeat(shrub(kit, fin, plants, seed.child("shrub", i), i ? 1200 : 1500, i && warm));
        auto plant = [&](int kind, Vec3 at, Vec3 size, Seed key) {
            Rng r(key);
            float yaw = r.range(0, kTwoPi), tone = r.range(.8f, 1.12f), grow = r.range(.88f, 1.12f);
            if (alive) asset.instances[bushes[kind]].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::scale(size * grow), {.tint_scale = Vec3(tone)});
        };

        // Window box below the front light.
        if (lit) {
            auto box = wall_frame(kit.group("Window box", kit.parts.trim), roof, WallSide::Front).offset(light_x, light_y - .3f, .02f);
            float w = sash.width + .14f;
            box.box({0, .08f, .17f}, {w, .17f, .02f}, white, .003f);
            box.box({0, .005f, .09f}, {w - .02f, .02f, .16f}, white);
            for (float e : {-1.f, 1.f}) box.box({e * (w / 2 - .01f), .08f, .09f}, {.02f, .17f, .16f}, white, .003f);
            box.box({0, .13f, .09f}, {w - .05f, .02f, .14f}, kit.mat.soil);
            for (int i = -2; i <= 2; ++i) plant(i % 2 == 0, {-light_x + i * w * .195f, hy + .125f, light_y - .17f}, {.12f, .1f, .15f}, seed.child("window box", i + 2));
        }

        // Spade and bow rake against the wall, a loaded barrow, a watering can and clay pots.
        auto tools = kit.group("Garden tools", asset.register_part("Garden tools", "object.tool"));
        float lean_x = -door_x + door_w / 2 + .24f;
        auto spade = tools.offset(lean_x, hy + .33f, .03f).local(Mat4::rotation_x(.19f) * Mat4::rotation_y(.05f));
        spade.rod({0, 0, .28f}, {0, 0, 1.1f}, .0155f, fin.ash, 14);
        spade.box({0, 0, 1.13f}, {.12f, .026f, .03f}, fin.ash, .008f);
        spade.add(make_grid(8, 8, fin.barrow, tools.part, [](float u, float v) {
            float x = (1 - 2 * u) * (.045f + .055f * safe_pow(v, .4f));
            return Vec3{x, .012f * (1 - 100 * x * x), .3f * v};
        }));
        spade.rod({0, .006f, .2f}, {0, 0, .46f}, .02f, fin.barrow);
        auto rake = tools.offset(lean_x + .24f, hy + .38f, .03f).local(Mat4::rotation_x(.2f) * Mat4::rotation_y(-.03f));
        rake.rod({}, {0, 0, 1.5f}, .0155f, fin.ash, 14);
        rake.box({0, 0, 1.52f}, {.38f, .016f, .022f}, fin.iron, .003f);
        for (int i = -6; i <= 6; ++i) rake.rod({i * .03f, 0, 1.52f}, {i * .03f, .07f, 1.515f}, .0045f, fin.iron, 6);
        for (float e : {-1.f, 1.f}) rake.rod({e * .17f, 0, 1.52f}, {0, 0, 1.38f}, .005f, fin.iron, 6);
        wheelbarrow(kit, fin, tools.offset(-hx + .48f, hy + .62f, .02f).local(Mat4::rotation_z(1.32f)), seed.child("compost"));
        auto can = tools.offset(-door_x - 1.04f, hy + .72f, .02f).local(Mat4::rotation_z(2.6f));
        const Vec2 body[]{{0, 0}, {.108f, 0}, {.108f, .24f}, {.07f, .27f}, {0, .27f}};
        can.lathe(body, kit.mat.metal, 28);
        can.rod({.09f, 0, .05f}, {.33f, 0, .3f}, .017f, kit.mat.metal, 14);
        can.rod({.32f, 0, .29f}, {.36f, 0, .33f}, .03f, kit.mat.metal, 18);
        const Vec3 grip[]{{.06f, 0, .26f}, {0, 0, .36f}, {-.12f, 0, .31f}, {-.17f, 0, .18f}, {-.105f, 0, .06f}};
        can.pipe(grip, .008f, kit.mat.metal, 8);
        auto pots = kit.group("Clay pots", asset.register_part("Clay pots", "object.pot"));
        int planted = 0;
        for (Vec4 q : {Vec4{-door_x - 1.04f, hy + .26f, .02f, 1.35f}, {-door_x - 1.35f, hy + .2f, .02f, 1}, {hx + .25f, hy - .05f, .02f, 1.5f}, {hx + .3f, hy - .48f, .02f, 1.15f}}) {
            pot(pots.offset(q.x, q.y, q.z), kit, fin.terracotta, q.w);
            plant(q.w > 1.2f, q.xyz() + Vec3{0, 0, .2f * q.w}, Vec3{.19f, .19f, .24f} * q.w, seed.child("potted", planted++));
        }
        pot(pots.offset(hx + .22f, hy - .95f, .1f).local(Mat4::rotation_z(.7f) * Mat4::rotation_y(1.72f)), kit, fin.terracotta, .85f, false);
        for (int i = 0; i < 4; ++i) pot(pots.offset(hx + .28f, hy - 1.5f, .02f + .055f * i), kit, fin.terracotta, 1.05f, false);

        // Pea gravel held by landscape timbers, two flags, and planting along both sides.
        auto bed = kit.group("Gravel pad", gravel);
        Vec2 c = pad.center(), half = pad.size() * .5f;
        for (float e : {-1.f, 1.f}) {
            bed.box({e * half.x, c.y, .025f}, {.09f, 2 * half.y + .09f, .17f}, fin.treated, .004f);
            bed.box({0, c.y + e * half.y, .025f}, {2 * half.x - .09f, .09f, .17f}, fin.treated, .004f);
        }
        for (int i : {0, 1}) {
            Rng r(seed.child("flag", i));
            float dx = r.range(-.05f, .05f), yaw = r.range(-.08f, .08f), tone = r.range(-.6f, .4f);
            bed.offset(dx - door_x, pad.hi.y + .33f + .52f * i, .008f).local(Mat4::rotation_z(yaw)).box({}, {.44f, .44f, .06f}, kit.mat.concrete, .008f, tone);
        }
        bed.box({0, c.y, 0}, {2 * half.x, 2 * half.y, .1f}, mat_id(B::GravelRoad)); // covers the apron, which also fills its footprint
        std::array<size_t, 6> grit{};
        for (int i = 0; i < 6; ++i)
            grit[i] = kit.repeat({"Pea gravel", {geom_ops::make_displaced_rock(seed.child("pea", i), Vec3(1), {.subdivisions = 1, .flatten_bottom = .1f, .material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad), .part = gravel})}, {}, {}});
        for (int i = 0, n = int(690 * polygon_area(rect_polygon(pad))); i < n; ++i) {
            Rng r(seed.child("gravel", i));
            Vec2 q{r.range(pad.lo.x, pad.hi.x), 0};
            q.y = r.range(pad.lo.y, pad.hi.y);
            float u = r.uniform(), yaw = r.range(0, kTwoPi), tone = r.range(.55f, 1.35f), sy = r.range(.65f, 1), sz = r.range(.5f, .8f), s = lerpf(.0085f, .026f, u * u);
            int kind = r.range_int(0, 5);
            if (footprint.contains(q, -.25f) || !pad.contains(q, -.05f)) continue;
            asset.instances[grit[kind]].add(Mat4::translation({q.x, q.y, .05f + s * .1f}) * Mat4::rotation_z(yaw) * Mat4::scale({s, s * sy, s * sz}), {.tint_scale = Vec3(tone)});
        }
        add_feathered_apron(kit, pad, {.cover = ApronCover::Turf, .margin = 1.8f, .grass = 1.7f});
        for (auto& c : kit.group("Feathered apron", kit.parts.ground).mesh.vertex_albedo) c = {c.x * .62f, c.y * .92f, c.z * .6f, c.w * 1.5f};
        for (auto& c : asset.curves) // a watered lawn cures late
            if (c.name == "Cured rim grass" && env.season < .7f && env.burn_severity < .3f) c.material = mat_id(B::LiveGrass);
        int row = 0;
        for (Vec3 q : {Vec3{-hx - .95f, -.9f, .42f}, {-hx - 1, .1f, .36f}, {-hx - .92f, .95f, .3f}, {hx + .98f, -1.2f, .4f}, {hx + .94f, -.35f, .3f}})
            plant(row % 2, {q.x, q.y * hy / 1.4f, 0}, Vec3{1, 1, 1.35f} * q.z, seed.child("border", row)), ++row;
    }

    auto& hint = asset.terrain_hint;
    hint = {.patch_radius = 42, .slope_deg = 1.2f, .relief_amplitude = .35f, .ground_material = mat_id(B::MossLichen), .accent_material = mat_id(B::MossLichen),
            .accent_radius = 16, .grass_density = 7 * (1 - .85f * env.burn_severity), .preferred_camera_dist = 7.5f, .preferred_target_z = 1.35f};
    // Frame::add already measured heights, and instanced parts keep theirs.
    dress_facade(kit, {.front = hy, .keep_clear = {{{-door_x - door_w, hy}, {-door_x + door_w, hy + 1.6f}}}, .plain_front = false});
    return kit.finish(114 * p.width * p.depth, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f});
}
} // namespace

SIERRA_DEFINE_ASSET("backyard_garden_shed", "building.residential",
                    "Wooden garden shed with grooved and battened siding, strap-hinged double doors, gable shingle roof and gravel pad", generate)
