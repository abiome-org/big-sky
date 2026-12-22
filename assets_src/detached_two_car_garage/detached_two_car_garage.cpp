#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr float kGlazing = .05f, kDriveLength = 3.45f;
constexpr float sq(float x) { return x * x; }

struct Finishes {
    MaterialId stain, iron, enamel, recycling, rubber, broomed, soil, boxwood, spirea;
    explicit Finishes(StructureKit& kit) {
        auto& m = kit.materials;
        stain = m.finish(B::WeatheredTimber, "cedar_carriage_stain", {.19f, .084f, .036f}, .38f, .52f);
        iron = m.finish(B::StandingSeamSteel, "black_strap_iron", {.022f, .021f, .021f}, .035f, .48f);
        m.tune(iron, [](PhysicalMaterial& p) { p.weathering_tint = {.1f, .085f, .06f}; }); // powder coat chalks instead of rusting
        enamel = m.finish(B::DarkPaintedWood, "service_door_enamel", {.55f, .54f, .5f}, .58f, .42f);
        recycling = m.finish(B::DarkPaintedWood, "recycling_blue", {.018f, .05f, .115f}, .24f, .5f);
        for (auto id : {enamel, recycling}) m.tune(id, [](PhysicalMaterial& p) { p.micro_detail = D::None; });
        rubber = m.finish(B::AsphaltWeathered, "cart_rubber", {.025f, .025f, .025f}, .035f, .8f);
        broomed = m.finish(B::CastConcrete, "broomed_flatwork", {.24f, .226f, .196f}, .27f, .86f);
        soil = m.finish(B::DampSoil, "bark_mulch_bed", {.052f, .031f, .018f}, .12f, .95f);
        float dull = .6f * kit.env.burn_severity;
        auto foliage = [&](const char* name, Vec3 rgb, float nir) {
            auto id = m.finish(B::LiveGrass, name, lerp(rgb, {.06f, .045f, .03f}, dull), nir * (1 - dull), .4f);
            m.tune(id, [&](PhysicalMaterial& p) {
                p.transmittance = Spectrum12::from_rgb_and_nir(rgb * Vec3{.75f, .95f, .5f}, .34f * (1 - dull));
            });
            return id;
        };
        boxwood = foliage("boxwood_leaf", {.034f, .066f, .02f}, .47f);
        spirea = foliage("spirea_leaf", {.07f, .115f, .03f}, .52f);
    }
};

// A sectional overhead door dressed as a pair of carriage leaves. Section joints interrupt every applied board.
// The origin is at the bottom center of the opening.
void carriage_door(const StructureKit& kit, const Finishes& fin, Frame wall, Seed key, float width, float h) {
    auto trim = wall.as(kit.parts.trim);
    MaterialId white = kit.mat.trim, stain = fin.stain;
    for (float e : {-1.f, 1.f}) {
        trim.box({e * (width / 2 + .055f), h / 2, .016f}, {.115f, h, .034f}, white, .003f);
        trim.box({e * (width / 2 - .012f), h / 2, -.07f}, {.024f, h, .16f}, white);
        trim.box({e * (width / 2 - .035f), h / 2, -.045f}, {.03f, h, .012f}, fin.rubber);
    }
    trim.box({0, h + .065f, .018f}, {width + .3f, .15f, .04f}, white, .003f);
    trim.box({0, h + .148f, .034f}, {width + .36f, .024f, .075f}, white, .003f);
    trim.box({0, h - .012f, -.07f}, {width, .024f, .16f}, white);

    auto d = wall.offset(0, .012f, -.075f);
    const float section = (h - .035f) / 4, dw = width - .06f, leaf = dw / 2;
    Rng r(key);
    auto board = [&](Vec3 center, Vec3 size, float spread) { d.box(center, size, stain, .003f, spread * r.range(-3.f, 3.f)); };
    for (int i = 0; i < 4; ++i) {
        const float z0 = i * section + .003f, z1 = (i + 1) * section - .003f, mid = (z0 + z1) / 2, sh = z1 - z0;
        const bool lights = i == 3;
        if (!lights) d.box({0, mid, -.024f}, {dw, sh, .046f}, stain, .002f, -.5f);
        for (float e : {-1.f, 1.f}) {
            float c = e * leaf / 2, inner = leaf - .26f;
            for (float q : {-1.f, 1.f}) board({c + q * (leaf / 2 - .066f), mid, .012f}, {.125f, sh, .022f}, .1f);
            if (lights) {
                // The core stops short of four panes between muntins.
                float lo = z0 + .085f, hi = z1 - .1f;
                board({c, z0 + .042f, .012f}, {inner, .084f, .022f}, .1f);
                board({c, z1 - .05f, .012f}, {inner, .1f, .022f}, .1f);
                for (int k = 1; k < 4; ++k) board({c + inner * (k / 4.f - .5f), (lo + hi) / 2, .004f}, {.034f, hi - lo, .034f}, .08f);
                for (int k = 0; k < 4; ++k) {
                    float tilt = r.range(-.006f, .006f);
                    d.as(kit.parts.glass).offset(c + inner * ((k + .5f) / 4 - .5f), (lo + hi) / 2, -.004f).local(Mat4::rotation_x(tilt)).pane(inner / 4, hi - lo, kit.mat.glass);
                }
                for (float y : {z0 + .035f, z1 - .035f}) d.box({c, y, -.024f}, {leaf, .07f, .046f}, stain, .002f, -.5f);
                continue;
            }
            float lo = i == 0 ? z0 + .142f : z0, hi = i == 2 ? z1 - .122f : z1;
            if (i == 0) board({c, z0 + .07f, .012f}, {inner, .14f, .022f}, .1f);
            if (i == 2) board({c, z1 - .06f, .012f}, {inner, .12f, .022f}, .1f);
            constexpr int planks = 8;
            float pw = (leaf - .255f) / planks;
            for (int k = 0; k < planks; ++k) board({c + (k + .5f - planks / 2.f) * pw, (lo + hi) / 2, .003f}, {pw - .005f, hi - lo, .012f}, .14f);
            // One leg of the brace per section, rising from the meeting stile to the hinge stile.
            float zl = .145f, zh = 3 * section - .125f, a0 = std::max(zl, z0), a1 = std::min(zh, z1);
            auto brace = [&](float y) { return Vec3{e * lerpf(.13f, leaf - .13f, (y - zl) / (zh - zl)), y, .021f}; };
            if (a1 > a0) d.beam(brace(a0), brace(a1), .105f, .02f, stain, {0, 0, 1}, .003f, .25f);
        }
    }
    for (float e : {-1.f, 1.f}) {
        for (float y : {.3f, 3 * section - .16f}) {
            auto k = d.offset(e * (dw / 2 - .015f), y, .029f).local(Mat4::scale({-e, 1, 1}));
            k.poly({{.42f, -.015f, .004f}, {.48f, -.03f, .004f}, {.55f, 0, .004f}, {.48f, .03f, .004f}, {.42f, .015f, .004f}}, fin.iron);
            k.box({.21f, 0, 0}, {.42f, .036f, .009f}, fin.iron, .002f);
            for (float u : {.05f, .17f, .3f, .43f}) k.rod({u, 0, .003f}, {u, 0, .013f}, .009f, fin.iron, 8);
        }
        auto pull = d.offset(e * .075f, 1.02f, .03f);
        pull.box({}, {.045f, .27f, .007f}, fin.iron, .003f);
        const Vec3 grip[]{{0, -.1f, .002f}, {0, -.075f, .042f}, {0, .075f, .042f}, {0, .1f, .002f}};
        pull.pipe(grip, .008f, fin.iron, 8);
    }
    trim.box({0, .004f, -.09f}, {dw, .03f, .05f}, fin.rubber, .006f);
}

// Gooseneck conduit from a wall canopy to a spun shade.
void barn_light(const StructureKit& kit, Frame f, MaterialId iron) {
    f.rod({}, {0, 0, .028f}, .062f, iron, 24);
    const Vec3 neck[]{{0, 0, .02f}, {0, .05f, .1f}, {0, .1f, .22f}, {0, .06f, .34f}, {0, -.04f, .39f}, {0, -.09f, .39f}};
    f.pipe(neck, .0105f, iron);
    f.rod({0, -.13f, .39f}, {0, -.07f, .39f}, .038f, iron, 20);
    f.rod({0, -.21f, .39f}, {0, -.13f, .39f}, .17f, iron, 32, 0, .24f);
    f.rod({0, -.225f, .39f}, {0, -.21f, .39f}, .173f, iron, 32);
    f.rod({0, -.24f, .39f}, {0, -.2f, .39f}, .03f, kit.mat.plastic, 16);
}

void louvered_vent(const StructureKit& kit, Frame wall, Vec2 size) {
    MaterialId white = kit.mat.trim;
    wall.box({0, 0, .012f}, {size.x, size.y, .012f}, kit.mat.dark);
    for (float e : {-1.f, 1.f}) {
        wall.box({e * (size.x / 2 + .03f), 0, .03f}, {.085f, size.y + .14f, .036f}, white, .003f);
        wall.box({0, e * (size.y / 2 + .035f), .03f}, {size.x, .085f, .036f}, white, .003f);
    }
    for (float y = -size.y / 2 + .03f; y < size.y / 2; y += .06f)
        wall.offset(0, y, .026f).local(Mat4::rotation_x(.7f)).box({}, {size.x, .009f, .06f}, white);
}

// Unit-radius plant: twigs under a shell of folded leaves.
Prototype shrub(const StructureKit& kit, MaterialId leaf, PartId part, Seed key, int leaves, float size) {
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
        float l = size * r.range(.7f, 1.3f), w = l * r.range(.24f, .34f), tint = r.range(-.8f, .7f);
        if (i % 14 == 0) twigs.add_strand({Vec3{d.x, d.y, 0} * .06f, c * Vec3{.35f, .35f, .5f}, c * .8f, c}, {.012f, .008f, .005f, .002f});
        Vec3 mid = c + out * (.48f * l) + n * (.35f * w), tip = c + out * l - n * (.3f * w); // folded along the midrib
        MaterialId blade = leaf;
        f.poly({c, mid + side * w, tip}, blade, tint);
        f.poly({c, tip, mid - side * w}, blade, tint);
    }
    return p;
}

void wheeled_cart(const Finishes& fin, Frame f) {
    Mesh tub = geom_ops::make_beveled_box({.27f, .3f, .46f}, .035f, fin.recycling, f.part);
    for (Vec3& p : tub.positions) {
        float k = lerpf(.8f, 1.02f, (p.z + .46f) / .92f);
        p = {p.x * k, p.y * k + (p.z < 0 ? .02f : 0), p.z};
    }
    Mesh lid = geom_ops::make_beveled_box({.305f, .35f, .04f}, .03f, fin.recycling, f.part);
    for (Vec3& p : lid.positions) p.z += .035f * (1 - p.y * p.y / .12f);
    for (Mesh* m : {&tub, &lid}) {
        m->normals.clear();
        m->tangents.clear();
        geom_ops::compute_normals(*m);
    }
    f.offset(0, 0, .55f).add(tub);
    f.offset(0, .01f, 1.05f).local(Mat4::rotation_x(-.04f)).add(lid);
    f.box({0, 0, 1}, {.62f, .68f, .045f}, fin.recycling, .012f);
    f.rod({-.24f, -.39f, 1.02f}, {.24f, -.39f, 1.02f}, .016f, fin.recycling);
    for (float e : {-1.f, 1.f}) {
        f.rod({e * .22f, -.31f, 1}, {e * .22f, -.39f, 1.02f}, .015f, fin.recycling, 10);
        f.rod({e * .225f, -.25f, .125f}, {e * .28f, -.25f, .125f}, .125f, fin.rubber, 28);
        f.rod({e * .22f, -.25f, .125f}, {e * .284f, -.25f, .125f}, .07f, fin.recycling, 20);
    }
}

// Broom-finished flatwork with tooled joints, tire polish, cracks and old oil under both parking spots.
void driveway(const StructureKit& kit, Frame f, MaterialId concrete, Rect2D r, float bay, float top) {
    struct Spot { Vec2 p; float size, dark; };
    std::vector<Spot> spots;
    Rng oil_rng(kit.seed.child("oil"));
    for (int k = 0; k < 26; ++k) {
        float dx = oil_rng.normal(0, .17f), dy = oil_rng.normal(0, .34f), u = oil_rng.uniform(), dark = oil_rng.range(.35f, .85f);
        spots.push_back({{(k % 5 < 3 ? -bay : bay) + dx, r.lo.y + 1.5f + dy}, .025f + .17f * u * u * u, dark});
    }
    std::vector<Vec4> color;
    constexpr float step = .032f;
    const float half = r.size().x / 2, cross_joint = r.lo.y + 1.7f, aged = kit.env.age, low = .05f;
    auto slab = make_grid(int(2 * half / step), int(r.size().y / step), concrete, f.part, [&](float s, float t) {
        float x = lerpf(-half, half, s), y = lerpf(r.lo.y, r.hi.y, t), run = y - r.lo.y;
        Vec3 q = kit.phase + Vec3{x, y, 0};
        float jx = std::min(std::abs(x), half - std::abs(x) + .02f), jy = std::min(std::abs(y - cross_joint), run);
        float joint = 1 - smoothstep(.006f, .034f, std::min(jx, jy)), edge = std::min(half - std::abs(x), r.hi.y - y);
        float panel = value_noise({x > 0 ? 3.f : 7.f, y > cross_joint ? 2.f : 5.f, 1}) - .5f;
        float grime = .5f * gradient_noise(q * .8f) + .4f * gradient_noise(q * 2.3f) + .22f * gradient_noise(q * 9);
        float tire = 0, oil = 0;
        for (float lane : {-bay, bay})
            for (float d : {-.76f, .76f}) tire = std::max(tire, std::exp(-sq((x - lane - d - .03f * std::sin(y)) / .11f)));
        float diagonal = x - .9f - .42f * (run - 1.1f) - .16f * fbm(Vec3{y * 1.7f, 3, 1}, 4), across = run - 2.7f - .2f * fbm(Vec3{x * 1.3f, 9, 2}, 4);
        float crack = aged * saturate((x > .3f && run > .4f ? std::exp(-sq(diagonal / .012f)) : 0) + (x < -.1f ? std::exp(-sq(across / .011f)) : 0));
        for (auto& spot : spots)
            oil = std::max(oil, spot.dark * (1 - smoothstep(.45f, 1.25f, length(Vec2{x, y} - spot.p) / spot.size + .45f * gradient_noise(q * 11))));
        float halo = .28f * std::exp(-sq((x + bay) / .34f) - sq((run - 1.5f) / .62f)) * (1 + gradient_noise(q * 4));
        Vec3 c = Vec3{.255f, .24f, .208f} * ((1 + .22f * panel + .3f * grime * (.5f + aged)) * (1 - .16f * tire * (.6f + gradient_noise(q * Vec3{8, 1.2f, 1}))));
        c = lerp(c, {.052f, .046f, .04f}, saturate(oil * .85f + halo)) * ((1 - .45f * joint) * (1 - .62f * crack));
        float moss = (1 - smoothstep(0, .16f, edge + .08f * gradient_noise(q * 6))) * .5f * aged;
        c = lerp(c, {.075f, .078f, .045f}, moss) * (1 - .3f * kit.env.moisture);
        color.push_back(Vec4(c, luminance(c) * 1.12f));
        return Vec3{x, y, lerpf(top, low, t) - .009f * joint - .006f * crack + .003f * gradient_noise(q * 1.5f)};
    });
    slab.vertex_albedo = std::move(color);
    f.add(slab);
}

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "detached_two_car_garage";
    asset.category = "building.residential";
    MaterialKit own(asset);
    own.tune(own.finish(B::DarkPaintedWood, "slate_blue_lap", {.125f, .162f, .185f}, .25f, .55f), [](PhysicalMaterial& m) {
        m.micro_detail = D::StuccoTrowel; // brush marks, since the grain detail always runs upright
        m.bump_strength = .03f;
        m.bump_scale = 300;
    });
    own.tune(own.finish(B::DarkInterior, "weathered_wood_shingle", {.079f, .071f, .063f}, .105f, .93f), [](PhysicalMaterial& m) {
        m.micro_detail = D::ShingleRoof;
        m.bump_strength = .22f;
        m.bump_scale = 68;
    });
    const auto p = StructureParams::from_asset_params(in, {
        .width = 7.3f, .depth = 7, .eave_height = 2.746f, .roof_pitch_deg = 28.37f, .foundation_height = .147f,
        .wall_material = "slate_blue_lap", .roof_material = "weathered_wood_shingle", .window_ratio = kGlazing},
        {.width = {5.4f, 10}, .depth = {5, 12}, .eave_height = {2.5f, 4.5f}});
    // The gable faces the street, and structgen runs ridges along X. So the building is authored a quarter turn
    // around: its width spans the slopes.
    auto turned = p;
    std::swap(turned.width, turned.depth);
    if (!p.has("ridge_height") && p.roof_pitch_deg > 0)
        turned.ridge_height = p.eave_height + turned.roof_run() * std::tan(deg_to_rad(p.roof_pitch_deg));
    StructureKit kit(asset, turned, seed, env);
    kit.house = {{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}};
    Finishes fin(kit);
    const Mat4 quarter = Mat4::rotation_z(kHalfPi);
    constexpr auto street = WallSide::Right, west = WallSide::Front, rear = WallSide::Left, east = WallSide::Rear;
    const float hx = p.width / 2, hy = p.depth / 2, base = std::min(p.foundation_height, p.eave_height - 2.2f);
    const Rect2D footprint{{-hx, -hy}, {hx, hy}}, pad{{-hx, -hy}, {hx, hy + (p.site_context > 0 ? kDriveLength : 0)}};

    auto roof = RoofSpec::from(turned);
    if (!p.has("roof_material")) roof.covering = Covering::Shingle;
    roof.overhang = .36f;
    roof.rake = .32f;
    roof.fascia = .17f;
    auto covering = kit.group("Roof", kit.parts.roof).local(quarter);
    auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
    scatter_roof_clutter(kit, covering, surface, seed.child("clutter"));

    const float bay = .2055f * p.width, bay_width = std::min(3.f, (p.width - 2.06f) / 2), head = std::min(2.058f, p.eave_height - base - .45f);
    const float light = std::min(1.35f, std::sqrt(p.window_ratio / kGlazing)), entry_y = -.193f * p.depth;
    WindowSpec sash{.width = .92f * light, .height = 1.03f * light, .columns = 3, .rows = 1, .cover = WindowCover::None, .room = 0};
    WindowSpec pair = sash;
    pair.width = 1.3f * light;
    WallSpec siding{.material = kit.mat.wall, .covering = p.has("wall_material") ? covering_of(p.wall_material) : Covering::Lap, .thickness = 0, .corner_board = .125f};
    auto elevation = [&](std::string name, PartId part, WallSide side) { return wall_frame(kit.group(std::move(name), part).local(quarter), roof, side); };
    for (auto side : kWallSides) {
        std::vector<Opening> holes;
        auto window = [&](float x, const WindowSpec& w) {
            if (light > .3f) holes.push_back(window_opening(x, base + head - w.height, w));
        };
        if (side == street)
            for (float e : {-1.f, 1.f}) holes.push_back({.rect = Rect2D::at(e * bay, base, bay_width, head)});
        if (side == east) {
            holes.push_back(door_opening(entry_y, base, {.height = head, .leaf = DoorLeaf::Glazed, .stoop_drop = base, .room = 0, .material = fin.enamel}));
            window(.15f * p.depth, sash);
        }
        if (side == rear) window(0, pair);
        if (side == west) window(-.4f, sash);
        auto wall = elevation("Siding", kit.parts.wall, side);
        auto area = roof_wall_area(roof, side, base);
        add_wall(kit, wall, seed.child("wall", int(side)), area, siding, holes);
        if (side != street) wall.as(kit.parts.trim).box({0, base - .02f, .015f}, {area.bounds().size().x + .03f, .1f, .034f}, kit.mat.trim, .003f);
        if ((side == street || side == rear) && roof.type == RoofType::Gable && turned.ridge_height - p.eave_height > 1.5f)
            louvered_vent(kit, wall.as(kit.parts.trim).offset(0, turned.ridge_height - .92f, 0), {.6f, .66f});
    }
    auto front = elevation("Carriage doors", asset.register_part("Carriage doors", "building.garage_door"), street);
    auto lamps = elevation("Barn lights", asset.register_part("Barn lights", "building.lighting"), street);
    for (float e : {-1.f, 1.f}) {
        carriage_door(kit, fin, front.offset(e * bay, base, .004f), seed.child("carriage", e > 0), bay_width, head);
        barn_light(kit, lamps.offset(e * bay, base + head + .37f, .018f), fin.iron);
    }

    // Slab, workbench, shelving and a covered car seen through the lights.
    add_foundation_skirt(kit, footprint, base, .6f, .005f);
    auto room = kit.group("Interior", kit.parts.interior);
    room.box({0, 0, base - .05f}, {2 * hx - .04f, 2 * hy - .04f, .1f}, kit.mat.concrete);
    room.box({0, 0, p.eave_height - .12f}, {2 * hx - .2f, 2 * hy - .2f, .03f}, kit.mat.dark);
    float bench = 2 * hx - 1.9f;
    room.box({0, -hy + .55f, .95f}, {bench, .65f, .08f}, fin.stain, .004f);
    for (float z : {1.35f, 1.75f}) room.box({0, -hy + .36f, z}, {bench, .3f, .03f}, fin.stain);
    for (int i = 0; i < 22; ++i) {
        Rng r(seed.child("shelf", i));
        float h = r.range(.1f, .26f), w = r.range(.1f, .26f), x = r.range(-.48f, .48f) * bench, tint = r.range(-1, 1);
        room.box({x, -hy + .36f, (i % 2 ? 1.365f : 1.765f) + h / 2}, {w, .2f, h}, i % 3 ? fin.stain : fin.recycling, .004f, tint);
    }
    float car = std::min(4.2f, p.depth - 1.9f), car_y = hy - .8f - car / 2;
    room.box({-bay, car_y, .72f}, {1.75f, car, .62f}, kit.mat.metal, .16f);
    room.box({-bay, car_y - .4f, 1.18f}, {1.5f, .55f * car, .55f}, kit.mat.metal, .2f);

    add_flatten_cutout(asset, pad, 0, p.site_context > 0 ? 2.1f : .5f, 2);
    if (p.site_context > 0) {
        PartId paving = asset.register_part("Concrete driveway", "ground.driveway"), beds = asset.register_part("Foundation planting", "vegetation.shrub");
        Rect2D drive{{-hx + .35f, hy + .01f}, {hx - .35f, pad.hi.y}};
        auto flatwork = kit.group("Driveway", paving);
        driveway(kit, flatwork, fin.broomed, drive, bay, base - .02f);
        auto edges = kit.group("Slab edges", paving);
        for (float e : {-1.f, 1.f}) edges.beam({e * (drive.hi.x - .06f), drive.lo.y, base - .16f}, {e * (drive.hi.x - .06f), drive.hi.y, -.09f}, .118f, .26f, kit.mat.concrete);
        edges.box({0, drive.hi.y - .06f, -.09f}, {drive.size().x, .118f, .26f}, kit.mat.concrete);
        edges.box({hx + .85f, entry_y, -.0f}, {.75f, .95f, .12f}, kit.mat.concrete, .012f);
        wheeled_cart(fin, kit.group("Recycling cart", asset.register_part("Refuse carts", "object.bin")).offset(hx + .52f, -hy + .15f, .02f).local(Mat4::rotation_z(-kHalfPi + .06f)));

        add_feathered_apron(kit, pad, {.cover = ApronCover::Turf, .margin = 2, .grass = 1.4f});
        for (auto& c : kit.group("Feathered apron", kit.parts.ground).mesh.vertex_albedo) c = {c.x * .62f, c.y * .92f, c.z * .6f, c.w * 1.5f};
        for (auto& c : asset.curves) // a watered lawn cures late
            if (c.name == "Cured rim grass" && env.season < .7f && env.burn_severity < .3f) c.material = mat_id(B::LiveGrass);

        // Mulched beds with clipped boxwood and spirea along both sides, open at the service door.
        auto bed = kit.group("Mulch beds", beds);
        std::array<size_t, 4> chips{}, plants{};
        for (int i = 0; i < 4; ++i) {
            chips[i] = kit.repeat({"Bark chip", {geom_ops::make_displaced_rock(seed.child("chip", i), Vec3(1), {.subdivisions = 1, .flatten_bottom = .1f, .material = mat_id(B::PonderosaBarkOuter), .part = beds})}, {}, {}});
            plants[i] = kit.repeat(i < 2 ? shrub(kit, fin.boxwood, beds, seed.child("boxwood", i), 2600, .085f) : shrub(kit, fin.spirea, beds, seed.child("spirea", i), 1300, .15f));
        }
        auto open = [&](float side, float y) { return side < 0 || std::abs(y - entry_y) > .95f; };
        for (float e : {-1.f, 1.f}) {
            for (auto [lo, hi] : {std::pair{-hy, entry_y - .95f}, {entry_y + .95f, hy}}) {
                if (e < 0) lo = lo < entry_y ? -hy : hy, hi = hy; // one long bed
                if (hi - lo < .1f) continue;
                bed.add(make_grid(int((hi - lo) / .07f), 10, fin.soil, beds, [&](float u, float v) {
                    float y = lerpf(lo, hi, u), x = hx + .63f * (e > 0 ? 1 - v : v), rim = std::min({(y - lo) * 8, (hi - y) * 8, (hx + .63f - x) * 8, 1.f});
                    return Vec3{e * x, y, lerpf(-.03f, .065f, rim) + .015f * gradient_noise(kit.phase + Vec3{x, y, e} * 5)};
                }));
            }
            for (int i = 0, n = int(680 * p.depth); i < n; ++i) {
                Rng r(seed.child("mulch", i).child(int(e) + 1));
                float x = e * (hx + r.range(.03f, .6f)), y = r.range(-hy, hy), yaw = r.range(0, kTwoPi), s = r.range(.016f, .045f), flat = r.range(.25f, .6f), tone = r.range(.5f, 1.3f);
                int kind = r.range_int(0, 3);
                if (open(e, y)) asset.instances[chips[kind]].add(Mat4::translation({x, y, .065f}) * Mat4::rotation_z(yaw) * Mat4::scale({s, s * .6f, s * flat}), {.tint_scale = Vec3(tone)});
            }
            for (int i = 0, n = int(p.depth / .92f); i < n && env.burn_severity < .6f; ++i) {
                Rng r(seed.child("planting", i).child(int(e) + 1));
                bool box = e > 0 ? i > n / 2 : i % 2;
                float y = lerpf(-hy + .95f, hy - .8f, float(i) / std::max(1, n - 1)), yaw = r.range(0, kTwoPi), tone = r.range(.8f, 1.12f), grow = r.range(.88f, 1.12f);
                int kind = r.range_int(0, 1) + (box ? 0 : 2);
                if (open(e, y) && (e < 0 || y > entry_y))
                    asset.instances[plants[kind]].add(Mat4::translation({e * (hx + .41f), y, .04f}) * Mat4::rotation_z(yaw) * Mat4::scale(Vec3{.33f, .33f, .48f} * grow), {.tint_scale = Vec3(tone)});
            }
        }
    }

    asset.terrain_hint = {.patch_radius = 42, .slope_deg = 1.2f, .relief_amplitude = .35f, .ground_material = mat_id(B::MossLichen), .accent_material = mat_id(B::MossLichen),
                          .accent_radius = 16, .grass_density = 7 * (1 - .85f * env.burn_severity), .preferred_camera_dist = 15, .preferred_target_z = 1.95f};
    // Frame::add already measured heights, and instanced parts keep theirs.
    dress_facade(kit, {.front = hy, .keep_clear = {{{-hx, hy}, {hx, hy + 5}}}, .plain_front = false});
    return kit.finish(528 * p.width * p.depth, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f});
}
} // namespace

SIERRA_DEFINE_ASSET("detached_two_car_garage", "building.residential",
                    "Detached two-car garage with paneled carriage doors, lap siding, laminated-shingle gable and a stained concrete approach", generate)
