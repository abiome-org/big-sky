#include "sierra/structure_gen.hpp"

#include <optional>
#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr float kGlazing = .12f, kBand = .588f, kRibs = .42f, kAwningFall = .13f;

struct Finishes {
    MaterialId band, shutter, vinyl, door, cooler, tar, steel, resin, terracotta, leaf;
    explicit Finishes(StructureKit& kit) {
        auto& m = kit.materials;
        auto paint = [&](const char* name, Vec3 rgb, float nir, float rough) {
            auto id = m.finish(B::DarkPaintedWood, name, rgb, nir, rough);
            m.tune(id, [](PhysicalMaterial& p) { p.micro_detail = D::None; });
            return id;
        };
        // Homes leave the factory in two tones. Another cladding covers the whole wall.
        band = kit.params.has("wall_material") ? kit.mat.wall : m.tinted(kit.mat.wall, "sage_siding", {.27f, .41f, .43f});
        shutter = paint("shutter_green", {.034f, .07f, .058f}, .14f, .5f);
        vinyl = paint("skirting_vinyl", {.42f, .385f, .315f}, .5f, .55f);
        door = paint("almond_door", {.5f, .465f, .385f}, .58f, .46f);
        cooler = paint("cooler_enamel", {.36f, .315f, .235f}, .45f, .52f);
        resin = paint("resin_chair", {.075f, .16f, .15f}, .3f, .5f);
        tar = m.finish(B::AsphaltWeathered, "roof_mastic", {.09f, .088f, .084f}, .1f, .7f);
        steel = m.finish(B::StandingSeamSteel, "stair_enamel", {.036f, .035f, .033f}, .06f, .55f);
        m.tune(steel, [](PhysicalMaterial& p) { p.weathering_tint = {.1f, .085f, .06f}; });
        terracotta = m.finish(B::WeatheredRedBrick, "terracotta_pot", {.23f, .095f, .05f}, .3f, .84f);
        leaf = m.finish(B::LiveGrass, "geranium_leaf", {.042f, .088f, .03f}, .5f, .4f);
        m.tune(leaf, [](PhysicalMaterial& p) { p.transmittance = Spectrum12::from_rgb_and_nir({.031f, .084f, .015f}, .34f); });
    }
};

// Ribbed vinyl panels, bowed between their rails and muddied near grade, with louvered crawl-space vents.
void skirting(const StructureKit& kit, const Finishes& fin, Frame wall, float half, float top) {
    Vec3 phase = kit.phase + wall.xf.transform_vector({0, 0, 1}) * 5;
    wall.add(make_grid(int(2 * half / .0305f), 6, fin.vinyl, wall.part, [&](float s, float t, SurfaceAttrs& a) {
        float x = lerpf(-half, half, s), y = lerpf(-.3f, top, t), rib = std::lround((x + half) / .0305f) % 4 ? 0 : .013f;
        float panel = value_noise({std::floor(x / .406f), phase.y, 3}) - .5f, mud = std::exp(-7 * std::max(0.f, y)) * (.55f + .8f * gradient_noise(phase + Vec3{x * 2.2f, 1, y * 3}));
        a.wear = saturate(mud * (.5f + kit.env.age));
        a.color_jitter = clampf(.7f * panel - .8f * mud, -1, 1);
        return Vec3{x, y, rib + .02f * std::sin(kPi * t) * gradient_noise(phase + Vec3{x * .7f, 0, 0}) + .048f * panel * t * (1 - t)};
    }));
    for (float x = -half + 1.1f; x < half - .3f; x += 2.6f) {
        auto vent = wall.offset(x, .57f * top, .02f);
        vent.box({}, {.42f, .22f, .016f}, fin.vinyl, .004f, -.2f);
        vent.box({0, 0, .003f}, {.36f, .16f, .014f}, kit.mat.dark);
        for (int k = -3; k <= 3; ++k) vent.offset(0, k * .023f, .012f).local(Mat4::rotation_x(.7f)).box({}, {.36f, .003f, .02f}, fin.vinyl);
    }
}

// Expanded-steel landing and treads between channel stringers. Origin at grade below the threshold, +Y away from it.
void steel_stairs(Frame s, MaterialId steel, float top) {
    constexpr float half = .62f, landing = 1.12f, tread = .28f;
    const int treads = std::max(0, int(std::lround(top / .19f)) - 1);
    const float rise = top / (treads + 1), foot = landing + tread * treads;
    auto grate = [&](Vec3 c, Vec2 size) {
        for (float e : {-1.f, 1.f}) s.box(c + Vec3{0, e * size.y / 2, 0}, {size.x, .006f, .035f}, steel, .001f);
        for (float y = -size.y / 2 + .03f; y < size.y / 2; y += .03f) s.box(c + Vec3{0, y, .01f}, {size.x, .005f, .02f}, steel);
        for (float x = -size.x / 2 + .02f; x < size.x / 2; x += .1f) s.box(c + Vec3{x, 0, .012f}, {.006f, size.y, .012f}, steel);
    };
    grate({0, .04f + landing / 2, top}, {2 * half, landing});
    for (int i = 0; i < treads; ++i) grate({0, landing + tread * (i + .68f), top - rise * (i + 1)}, {2 * half - .03f, .26f});
    for (float e : {-1.f, 1.f}) {
        float x = e * half;
        s.box({x, .04f + landing / 2, top - .04f}, {.04f, landing, .1f}, steel, .004f);
        for (float y : {.1f, landing}) s.box({x, y, top / 2 - .04f}, {.04f, .04f, top}, steel, .003f);
        for (float z : {.48f, .93f}) {
            s.rod({x, .1f, top + z}, {x, landing, top + z}, .019f, steel);
            s.rod({x, landing, top + z}, {x, foot, z + .12f}, z > .5f ? .019f : .014f, steel);
        }
        for (float y : {.1f, landing}) s.rod({x, y, top}, {x, y, top + .93f}, .019f, steel);
        s.rod({x, foot, 0}, {x, foot, 1.05f}, .019f, steel);
        s.beam({x, landing, top - .07f}, {x, foot + .15f, -.03f}, .012f, .17f, steel);
    }
}

// Ribbed pans falling away from the wall to a gutter, carried by lattice posts.
void awning(const StructureKit& kit, Frame a, Seed key, float width, float depth, float top) {
    MaterialId white = kit.mat.trim;
    auto pitched = a.offset(0, 0, top).local(Mat4::rotation_x(-std::atan(kAwningFall)));
    float len = depth * std::sqrt(1 + kAwningFall * kAwningFall);
    int pans = std::max(1, int(std::lround(width / .305f)));
    for (int i = 0; i < pans; ++i) {
        Rng r(key.child("pan", i));
        float w = width / pans, x = (i + .5f) * w - width / 2, tone = r.range(-.35f, .35f);
        pitched.box({x, len / 2, .003f}, {w, len, .006f}, white, 0, tone);
        for (float e : {-1.f, 1.f}) pitched.box({x + e * (w / 2 - .008f), len / 2, .025f}, {.012f, len, .046f}, white, .002f, tone);
    }
    for (float e : {-1.f, 1.f}) pitched.box({e * (width / 2 - .01f), len / 2, .01f}, {.022f, len, .12f}, white, .003f);
    a.box({0, .015f, top + .02f}, {width + .04f, .03f, .11f}, white, .004f);
    const float eave = top - kAwningFall * depth, y = depth - .13f, head = eave + kAwningFall * .13f - .04f;
    a.box({0, depth + .035f, eave - .05f}, {width + .04f, .1f, .012f}, white, .003f);
    for (float e : {0.f, 1.f}) a.box({0, depth - .015f + .1f * e, eave - .01f}, {width + .04f, .006f, .09f}, white, .002f);
    a.box({0, y, head + .02f}, {width, .05f, .05f}, white, .003f);
    for (float x : {-width / 2 + .12f, -.75f, width / 2 - .12f}) {
        for (float d : {-.05f, .05f}) a.box({x + d, y, head / 2}, {.022f, .022f, head}, white, .002f);
        for (int k = 0; .2f + .155f * (k + 1) < head; ++k) {
            float f = k % 2 ? .045f : -.045f, z = .2f + .155f * k;
            a.rod({x - f, y, z}, {x + f, y, z + .15f}, .005f, white, 6);
        }
        a.box({x, y, .035f}, {.16f, .1f, .012f}, white, .002f);
    }
}

void resin_chair(Frame c, MaterialId resin) {
    c.offset(0, .02f, .42f).local(Mat4::rotation_x(.06f)).box({}, {.46f, .45f, .025f}, resin, .01f);
    for (int k = -2; k <= 2; ++k) c.offset(k * .092f, -.235f, .66f).local(Mat4::rotation_x(.24f)).box({}, {.068f, .014f, .46f}, resin, .006f);
    c.offset(0, -.29f, .88f).local(Mat4::rotation_x(.24f)).box({}, {.47f, .024f, .09f}, resin, .01f);
    for (float e : {-1.f, 1.f}) {
        c.box({e * .265f, 0, .64f}, {.055f, .48f, .02f}, resin, .008f);
        for (float d : {-1.f, 1.f}) c.rod({e * .22f, d * .2f, .42f}, {e * .265f, d * .245f, 0}, .022f, resin, 10, 0, .73f);
        c.rod({e * .255f, .21f, .42f}, {e * .265f, .2f, .64f}, .017f, resin, 10);
    }
}

// Two 100 lb propane cylinders on a pad and the meter pedestal beside them.
void utilities(const StructureKit& kit, const Finishes& fin, Frame a, float hx, float hy) {
    MaterialId white = kit.mat.trim, galv = kit.mat.metal;
    a.box({-hx - .3f, .57f, .03f}, {.62f, 1.05f, .09f}, kit.mat.concrete, .01f);
    a.box({-hx - .07f, .57f, 1.38f}, {.09f, .16f, .12f}, galv, .01f);
    for (int i = 0; i < 2; ++i) {
        auto c = a.offset(-hx - .32f, .35f + i * .44f, .07f);
        const Vec2 tank[]{{0, 0}, {.15f, 0}, {.15f, .04f}, {.186f, .12f}, {.186f, 1}, {.12f, 1.09f}, {.05f, 1.13f}, {0, 1.13f}};
        c.lathe(tank, white, 28);
        c.offset(0, 0, 1.17f).add(geom_ops::make_hollow_cylinder(.098f, .103f, .17f, 24, 1, white, a.part));
        c.rod({0, 0, 1.12f}, {0, 0, 1.22f}, .018f, kit.mat.rust, 8);
        c.rod({0, 0, 1.2f}, {.22f, .22f - .44f * i, 1.36f}, .006f, fin.steel, 6);
    }
    auto m = a.offset(-hx + .65f, hy + .75f, 0);
    m.box({0, 0, .6f}, {.11f, .09f, 1.5f}, galv, .003f);
    m.box({0, .02f, 1.28f}, {.36f, .15f, .72f}, galv, .008f);
    m.box({0, .1f, 1.08f}, {.3f, .012f, .27f}, galv, .003f, -.4f);
    m.rod({0, .09f, 1.45f}, {0, .135f, 1.45f}, .088f, galv, 24);
    m.rod({0, .12f, 1.45f}, {0, .165f, 1.45f}, .06f, white, 24);
    m.rod({0, .13f, 1.45f}, {0, .2f, 1.45f}, .078f, kit.mat.glass, 24);
}

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "manufactured_mobile_home";
    asset.category = "building.residential";
    MaterialKit own(asset);
    own.tune(own.finish(B::DarkPaintedWood, "almond_siding", {.5f, .465f, .385f}, .58f, .46f), [](PhysicalMaterial& m) { m.micro_detail = D::None; });
    own.tune(own.finish(B::StandingSeamSteel, "white_ribbed_roof", {.43f, .425f, .4f}, .42f, .46f), [](PhysicalMaterial& m) { m.weathering_tint = {.2f, .105f, .05f}; });
    auto p = StructureParams::from_asset_params(in, {
        .width = 18, .depth = 4.6f, .eave_height = 3.137f, .roof_pitch_deg = 9.37f, .porch_depth = 2.55f, .foundation_height = .735f,
        .wall_material = "almond_siding", .roof_material = "white_ribbed_roof", .window_ratio = kGlazing,
        .roof_hvac = 1, .roof_chimney = 1, .roof_antenna = 1},
        {.width = {8, 26}, .depth = {3, 6}, .eave_height = {2.6f, 4}});
    // The home carries its own cooler, furnace flue and dish. The generic layout must not repeat them.
    auto carries = [&](const char* tag, float& chance) { return Rng(seed.child(tag)).chance(std::exchange(chance, 0.f)); };
    const bool has_cooler = carries("cooler", p.roof_hvac), has_flue = carries("flue", p.roof_chimney), has_dish = carries("dish", p.roof_antenna);
    p.native_door = .597f;
    StructureKit kit(asset, p, seed, env);
    Finishes fin(kit);
    MaterialId white = kit.mat.trim;
    const float hx = p.width / 2, hy = p.depth / 2, base = std::min(p.foundation_height, p.eave_height - 2.35f), sx = hx / 9, sy = hy / 2.3f;
    const Rect2D footprint{{-hx, -hy}, {hx, hy}};

    auto roof = RoofSpec::from(p);
    if (!p.has("roof_material")) roof.covering = Covering::StandingSeam;
    roof.overhang = roof.rake = .1f;
    roof.fascia = .085f;
    roof.soffit = false;
    roof.gutter = Gutter::None;
    auto covering = kit.group("Roof", kit.parts.roof);
    auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
    const bool ribbed = roof.covering == Covering::StandingSeam;
    if (ribbed && roof.type == RoofType::Gable) { // a second rib between the seams, at the pitch of exposed-fastener steel
        float rise = (roof.ridge_z - roof.eave_z) / hy, run = (hy + roof.overhang) * std::sqrt(1 + rise * rise), half = hx + roof.rake;
        for (float s : {-1.f, 1.f}) {
            auto f = covering.slope({0, s * (hy + roof.overhang), roof.eave_z - roof.overhang * rise}, {0, s, 0}, rise);
            for (float x = -half + .2f + kRibs / 2; x < half; x += kRibs) f.box({x, run / 2, .012f}, {.014f, run, .026f}, kit.mat.roof, .002f);
        }
    }

    // Roof jacks sealed with mastic. Loose clutter keeps clear of them.
    auto vents = kit.group("Roof vents", asset.register_part("Roof vents", "building.vent"));
    std::vector<Vec3> fixed; // plan position and clearance
    auto jack = [&](float x, float y, float r, float clearance) {
        x *= sx, y *= sy;
        fixed.push_back({x, y, clearance});
        Vec3 n = surface.n(x, y);
        Rng g(seed.child("mastic", fixed.size()));
        auto seat = vents.offset(x, y, surface.z(x, y)).local(Mat4::rotation_x(-std::atan2(n.y, n.z)));
        for (int i = 0; i < 4; ++i) {
            float w = r * g.range(2.8f, 4.4f), l = r * g.range(2.8f, 4.6f), dx = r * g.range(-.6f, .6f), dy = r * g.range(-.6f, .6f), tone = g.range(-.5f, .5f);
            seat.box({dx, dy, .006f + .003f * i}, {w, l, .02f}, fin.tar, .005f, tone);
        }
        auto f = vents.offset(x, y, surface.z(x, y));
        f.rod({0, 0, -.02f}, {0, 0, .07f}, r * 1.9f, kit.mat.metal, 20, 0, .6f);
        return f;
    };
    for (Vec2 q : {Vec2{-4.6f, -.9f}, {-3.2f, -1.25f}, {4.9f, -.85f}}) jack(q.x, q.y, .042f, .4f).rod({}, {0, 0, .34f}, .03f, fin.steel, 16);
    for (Vec2 q : {Vec2{-5.6f, .7f}, {6.6f, .75f}}) {
        const Vec2 cap[]{{.13f, 0}, {.13f, .11f}, {.2f, .11f}, {.09f, .19f}, {0, .19f}};
        jack(q.x, q.y, .13f, .55f).lathe(cap, white);
    }
    if (has_flue) add_stovepipe(kit, jack(.35f, -.55f, .09f, .5f), .7f, .075f);
    std::ranges::replace(vents.mesh.face_materials, kit.mat.rust, kit.mat.metal); // a furnace flue is replaced before it rusts through
    if (has_dish) add_satellite_dish(kit, jack(-7.9f, .5f, .06f, .7f), seed.child("dish"), .28f);
    if (has_cooler) {
        auto unit = kit.group("Evaporative cooler", kit.parts.hvac);
        Vec2 q{2.4f * sx, -.62f * sy};
        add_evap_cooler(kit, unit.offset(q.x, q.y, surface.z(q.x, q.y) + .1f), seed.child("cooler unit"));
        std::ranges::replace(unit.mesh.face_materials, kit.mat.metal, fin.cooler);
        fixed.push_back({q.x, q.y, 1.15f});
    }
    auto open_roof = surface;
    open_roof.n = [&](float x, float y) {
        for (Vec3 f : fixed)
            if (length(Vec2{x - f.x, y - f.y}) < f.z) return Vec3{0, 0, -.01f}; // too steep for anything
        return surface.n(x, y);
    };
    if (ribbed) open_roof.z = [&](float x, float y) { return surface.z(x, y) + .028f; }; // loose sheets rest on the ribs
    scatter_roof_clutter(kit, covering, open_roof, seed.child("clutter"));

    // Two-tone walls. Elevation X runs to the right seen from outside, which is -X of the site on the street side.
    const float light = std::min(1.25f, std::sqrt(p.window_ratio / kGlazing)), door_x = -kit.entrance(.194f * hx, -.72f * hx, .72f * hx), door_h = 2.02f;
    struct Light { float x, width; bool bath = false; };
    const std::array<std::vector<Light>, 4> lights{{
        {{-1.9f, 1.62f}, {4.75f, .56f, true}, {7.15f, 1.12f}, {-7.05f, 1.62f}, {-4.35f, 1.12f}},
        {{0, 2.1f}},
        {{1.1f, 1.12f}, {-1.5f, .56f, true}, {6.7f, 1.12f}, {-5.4f, 1.62f}},
        {{.9f, .86f}}}};
    const std::array<std::optional<float>, 4> doors{-door_x, {}, .4f * hx, {}};
    const auto cladding = p.has("wall_material") ? covering_of(p.wall_material) : Covering::Lap;
    for (auto side : kWallSides) {
        const int i = int(side);
        const bool end = i % 2;
        const float half = end ? hy : hx;
        auto wall = wall_frame(kit.group("Siding", kit.parts.wall), roof, side);
        auto lower = WallArea::rectangle({{-half, base}, {half, base + kBand}}), upper = roof_wall_area(roof, side, base + kBand);
        std::vector<Opening> holes;
        std::vector<Rect2D> taken; // openings with their shutters
        if (doors[i]) {
            Rect2D r = Rect2D::at(*doors[i], base, .94f, door_h);
            lower.holes.push_back(r);
            upper.holes.push_back(r);
            taken.push_back(Rect2D::at(*doors[i], base, 1.2f, door_h));
            add_door_assembly(kit, wall.offset(*doors[i], base, 0), seed.child("door", i),
                              {.width = .94f, .height = door_h, .leaf = DoorLeaf::Glazed, .recess = .03f, .casing = .05f, .hinge_left = !end, .material = fin.door});
            auto lamp = wall.as(kit.parts.door).offset(*doors[i] - .7f, base + 1.72f, .05f);
            lamp.box({0, 0, -.02f}, {.1f, .16f, .03f}, fin.steel, .008f);
            lamp.rod({0, -.09f, .035f}, {0, .06f, .035f}, .048f, kit.mat.glass, 16);
            lamp.rod({0, .06f, .035f}, {0, .1f, .035f}, .06f, fin.steel, 16, 0, .33f);
        }
        for (auto l : lights[i]) {
            WindowSpec w{.width = l.width * light, .height = (l.bath ? .588f : 1.176f) * light, .columns = 1, .rows = l.bath ? 1 : 2, .recess = .05f, .casing = .045f};
            if (l.width > 1.3f) w.sash = Sash::Sliding, w.rows = 1;
            if (side == WallSide::Front && !l.bath) w.shutter = .34f, w.shutter_material = fin.shutter;
            float x = l.x * (end ? sy : sx), reach = w.width + 2 * w.shutter + .24f;
            Rect2D r = Rect2D::at(x, 0, reach, 1);
            bool clear = light > .25f && std::abs(x) + reach / 2 < half && std::ranges::none_of(taken, [&](auto& t) { return r.lo.x < t.hi.x && r.hi.x > t.lo.x; });
            if (!clear) continue;
            taken.push_back(r);
            holes.push_back(window_opening(x, base + 2.058f - w.height, w));
        }
        if (kit.params.window_count && kit.street(wall)) {
            // The generic rhythm needs to see the door that this wall leaves to its two bands.
            if (doors[i]) holes.push_back({.rect = taken.front()});
            holes = arrange_openings(kit, wall, upper, std::move(holes));
            std::erase_if(holes, [](auto& o) { return o.kind == Opening::Kind::Void; });
        }
        add_wall(kit, wall, seed.child("band", i), lower, {.material = fin.band, .covering = cladding, .thickness = 0, .corner_board = .07f}, {});
        add_wall(kit, wall, seed.child("wall", i), upper, {.material = kit.mat.wall, .covering = cladding, .thickness = 0, .corner_board = .07f}, holes);
        auto trim = wall.as(kit.parts.trim);
        auto belt = WallArea::rectangle({{-half, 0}, {half, 9}});
        if (doors[i]) belt.holes.push_back(taken.front());
        for (auto [y, h] : {std::pair{base - .012f, .055f}, {base + kBand, .034f}})
            trim.panel(belt, rect_polygon({{-half, y - h / 2}, {half, y + h / 2}}), [](Vec2) { return .026f; }, white, 0, kAllEdges);
        if (!end && roof.type == RoofType::Gable) trim.box({0, p.eave_height - .09f, .014f}, {2 * half, .06f, .026f}, white, .004f);
        auto skirt = wall_frame(kit.group("Vinyl skirting", kit.parts.foundation), roof, side).offset(0, 0, -.035f);
        skirting(kit, fin, skirt, half - .035f, base - .03f);
        skirt.box({0, base - .045f, .012f}, {2 * half - .07f, .05f, .03f}, white, .003f);
    }
    add_foundation_skirt(kit, footprint, base - .06f, .9f, -.09f);
    auto chassis = kit.group("Floor and frame", kit.parts.interior);
    chassis.box({0, 0, base + .02f}, {2 * hx - .24f, 2 * hy - .24f, .06f}, kit.mat.dark);

    const float floor = base + .025f;
    steel_stairs(kit.group("Entry stairs", kit.parts.stairs).offset(door_x, hy, 0), fin.steel, floor);
    auto blocks = kit.group("Rear steps", kit.parts.stairs);
    for (int i = 0, n = std::max(1, int(std::lround(floor / .21f)) - 1); i < n; ++i) {
        float top = floor * (n - i) / (n + 1);
        blocks.box({.4f * hx, -hy - .2f - .3f * i, (top - .25f) / 2}, {1.1f, .32f, top + .25f}, kit.mat.concrete, .012f);
    }
    const float awning_w = std::min(4.85f, 1.1f * hx), awning_x = std::max(door_x + .075f, -hx + awning_w / 2);
    if (p.porch_depth > .4f)
        awning(kit, kit.group("Awning", asset.register_part("Awning", "building.porch")).offset(awning_x, hy, 0), seed.child("awning"), awning_w, p.porch_depth, p.eave_height - .157f);

    const float margin = 2.3f;
    add_flatten_cutout(asset, footprint, 0, p.site_context > 0 ? margin + .1f : .4f, 2);
    if (p.site_context > 0) {
        PartId ground = asset.register_part("Gravel pad", "ground.gravel"), plants = asset.register_part("Potted plants", "vegetation.shrub");
        auto patio = kit.group("Patio slab", asset.register_part("Patio slab", "ground.paving"));
        auto objects = kit.group("Porch furniture", asset.register_part("Porch furniture", "object.furniture"));
        const float patio_x = awning_x - awning_w / 2, patio_d = std::max(1.2f, p.porch_depth);
        for (int i = 0; i < int(awning_w / .604f); ++i)
            for (int j = 0; j < int(patio_d / .604f); ++j) {
                Rng r(seed.child("paver", i).child(j));
                float dz = r.range(-.006f, .006f), tone = r.range(-.8f, .8f), tilt = r.range(-.008f, .008f);
                patio.offset(patio_x + .31f + i * .604f, hy + .36f + j * .604f, .02f + dz).local(Mat4::rotation_x(tilt)).box({}, {.594f, .594f, .09f}, kit.mat.concrete, .007f, tone);
            }
        utilities(kit, fin, kit.group("Propane and meter", asset.register_part("Propane and meter", "building.utility")), hx, hy);
        for (float e : {-1.f, 1.f})
            if (hy + 1.3f < hy + patio_d) resin_chair(objects.offset(door_x + (e < 0 ? -1.6f : -.95f), hy + 1.3f + .1f * e, .065f).local(Mat4::rotation_z(e * .4f)), fin.resin);

        Prototype geranium{"Geranium", {}, {}, {}};
        auto leaves = Frame{geranium.meshes.emplace_back(), plants}.lifted(1);
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("geranium", i));
            Vec3 d = r.unit_sphere(), stray = r.unit_sphere();
            d.z = std::abs(d.z);
            float reach = r.range(.5f, 1.05f), l = r.range(.17f, .3f), tone = r.range(-.8f, .7f);
            Vec3 c = d * reach, out = normalize(d + stray * .8f), side = normalize(cross(out, stray + Vec3{.01f, 0, 0})) * (.42f * l), fold = Vec3{0, 0, .12f * l};
            leaves.poly({c, c + out * (.5f * l) + side + fold, c + out * l}, fin.leaf, tone);
            leaves.poly({c, c + out * l, c + out * (.5f * l) - side + fold}, fin.leaf, tone);
        }
        const size_t bush = kit.repeat(std::move(geranium));
        int pot = 0;
        for (Vec2 q : {Vec2{door_x - .98f, 2.05f}, {door_x + .98f, 2.1f}, {door_x + 2, .42f}, {door_x + 1.6f, .32f}}) {
            Rng r(seed.child("pot", pot++));
            float k = r.range(.8f, 1.15f), yaw = r.range(0, kTwoPi), tone = r.range(.8f, 1.12f);
            Vec3 at{q.x, hy + q.y, .06f};
            const Vec2 clay[]{{0, 0}, {.115f * k, 0}, {.158f * k, .23f * k}, {.175f * k, .23f * k}, {.175f * k, .275f * k}, {.15f * k, .275f * k}, {.14f * k, .2f * k}};
            objects.offset(at.x, at.y, at.z).lathe(clay, fin.terracotta);
            objects.offset(at.x, at.y, at.z).rod({0, 0, .2f * k}, {0, 0, .25f * k}, .148f * k, kit.mat.soil, 20);
            if (env.season > .15f && env.burn_severity < .5f)
                asset.instances[bush].add(Mat4::translation(at + Vec3{0, 0, .25f * k}) * Mat4::rotation_z(yaw) * Mat4::scale(Vec3{.2f, .2f, .24f} * k), {.tint_scale = Vec3(tone)});
        }

        add_feathered_apron(kit, footprint, {.cover = ApronCover::Gravel, .margin = margin, .cell = .08f, .grass = .8f});
        std::array<size_t, 6> grit{};
        for (int i = 0; i < 6; ++i)
            grit[i] = kit.repeat({"Crushed rock", {geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), {.subdivisions = 1, .flatten_bottom = .1f, .material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad), .part = ground})}, {}, {}});
        const Rect2D paved{{patio_x, hy}, {patio_x + awning_w, hy + patio_d}};
        const float reach = margin * p.site_context;
        for (int i = 0, n = int(75 * (4 * (hx + reach) * (hy + reach) - 4 * hx * hy)); i < n; ++i) {
            Rng r(seed.child("crushed", i));
            float x = r.range(-1, 1) * (hx + reach), y = r.range(-1, 1) * (hy + reach), u = r.uniform(), yaw = r.range(0, kTwoPi), tone = r.range(.6f, 1.2f), flat = r.range(.5f, .8f), keep = r.uniform();
            float gap = std::max(std::abs(x) - hx, std::abs(y) - hy), s = lerpf(.009f, .034f, u * u);
            int kind = r.range_int(0, 5);
            if (gap < .02f || paved.contains({x, y}, .02f) || keep > smoothstep(reach, .4f * reach, gap)) continue;
            asset.instances[grit[kind]].add(Mat4::translation({x, y, .012f + .2f * s}) * Mat4::rotation_z(yaw) * Mat4::scale({s, .8f * s, s * flat}), {.tint_scale = Vec3(tone)});
        }
    }

    asset.terrain_hint = {.patch_radius = 42, .slope_deg = 1.2f, .relief_amplitude = .35f, .ground_material = mat_id(B::MossLichen), .accent_material = mat_id(B::MossLichen),
                          .accent_radius = 16, .grass_density = 7 * (1 - .85f * env.burn_severity), .preferred_camera_dist = 21, .preferred_target_z = 1.7f};
    // Frame::add already measured heights, and instanced parts keep theirs.
    std::vector<Rect2D> clear{{{door_x - 1, hy}, {door_x + 1, hy + 1.8f}}};
    if (p.site_context > 0) clear.push_back({{awning_x - awning_w / 2, hy}, {awning_x + awning_w / 2, hy + p.porch_depth}});
    dress_facade(kit, {.sheltered = p.porch_depth > .4f, .front = hy, .keep_clear = clear});
    return kit.finish(175 * p.width * p.depth, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f});
}
} // namespace

SIERRA_DEFINE_ASSET("manufactured_mobile_home", "building.residential",
                    "Single-wide manufactured home with lapped siding, ribbed steel roof, evaporative cooler, awning and steel entry stairs", generate)
