#include "sierra/structure_gen.hpp"

#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr float kGlazing = .3f, kLining = .26f, kFrontReach = 1, kRearReach = .35f, kBoard = .142f;

struct Finishes {
    MaterialId pine, glulam, decking, oak, cedar, steel, iron, linen, wool;
    explicit Finishes(StructureKit& kit) {
        auto& m = kit.materials;
        auto wood = [&](const char* name, Vec3 rgb, float nir, float rough) { return m.finish(B::WeatheredTimber, name, rgb, nir, rough); };
        pine = wood("clear_pine_lining", {.4f, .245f, .118f}, .5f, .52f);
        glulam = wood("glulam_rafter", {.27f, .155f, .075f}, .42f, .6f);
        decking = wood("weathered_decking", {.158f, .122f, .09f}, .28f, .82f);
        oak = wood("oak_floor", {.23f, .135f, .067f}, .4f, .42f);
        cedar = wood("adirondack_cedar", {.3f, .165f, .083f}, .45f, .7f);
        // The grain detail runs upright in world space, so stock that lies flat goes without it.
        for (auto id : {pine, glulam, decking, oak}) m.tune(id, [](PhysicalMaterial& p) { p.micro_detail = D::StuccoTrowel, p.bump_strength = .03f, p.bump_scale = 300; });
        steel = m.finish(B::GalvanizedSteel, "stainless_flue", {.44f, .44f, .43f}, .38f, .3f);
        iron = m.finish(B::StandingSeamSteel, "stove_black", {.02f, .02f, .021f}, .03f, .5f);
        m.tune(iron, [](PhysicalMaterial& p) { p.weathering_tint = {.1f, .085f, .06f}; });
        linen = m.finish(B::DarkInterior, "oat_linen", {.34f, .29f, .22f}, .5f, .95f);
        wool = m.finish(B::DarkInterior, "rust_wool", {.23f, .066f, .033f}, .44f, .97f);
    }
};

float jitter(const StructureKit& kit, float at, float spread) { return spread * gradient_noise(kit.phase + Vec3{at * 7.3f, at * 2.1f, 0}); }

// Two full-height glazed leaves between the center posts. Origin at the threshold.
void french_doors(const StructureKit& kit, const Finishes& fin, Frame wall, float width, float h) {
    kit.record(StructureKit::Fixture::Kind::Door, wall, {width, h});
    MaterialId dark = kit.street_door(wall, {.material = kit.mat.trim}).material;
    const float w = width / 2 - .015f;
    for (float s : {-1.f, 1.f}) {
        auto leaf = wall.as(kit.parts.door).offset(s * width / 4, 0, .02f);
        for (float e : {-1.f, 1.f}) leaf.box({e * (w / 2 - .055f), h / 2, 0}, {.11f, h, .05f}, dark, .003f);
        leaf.box({0, .12f, 0}, {w - .22f, .24f, .048f}, dark, .003f);
        leaf.box({0, h - .06f, 0}, {w - .22f, .12f, .048f}, dark, .003f);
        leaf.as(kit.parts.glass).offset(0, h / 2 + .06f, 0).pane(w - .2f, h - .34f, kit.mat.glass);
        float x = -s * (w / 2 - .055f);
        leaf.rod({x, .82f, .055f}, {x, 1.3f, .055f}, .011f, fin.steel);
        for (float y : {.88f, 1.24f}) leaf.rod({x, y, 0}, {x, y, .055f}, .008f, fin.steel, 8);
    }
}

// Raked back, sloped seat and broad arms. +Y is forward.
void adirondack_chair(const StructureKit& kit, Frame f, MaterialId cedar) {
    for (float s : {-1.f, 1.f}) {
        f.beam({s * .25f, .36f, .34f}, {s * .25f, -.52f, .035f}, .028f, .13f, cedar);
        f.box({s * .29f, .36f, .27f}, {.028f, .1f, .54f}, cedar, .003f);
        f.box({s * .34f, .05f, .555f}, {.14f, .78f, .026f}, cedar, .003f);
        f.beam({s * .3f, -.27f, .1f}, {s * .3f, -.33f, .54f}, .028f, .08f, cedar, {0, 1, 0});
    }
    for (int i = 0; i < 6; ++i) f.offset(0, .37f - i * .098f, .4f - i * .0338f).local(Mat4::rotation_x(.33f)).box({}, {.54f, .088f, .022f}, cedar, .003f, jitter(kit, i, .8f));
    for (int i = -3; i <= 3; ++i) {
        float h = .92f - .021f * i * i;
        f.offset(i * .078f, -.2f, .21f).local(Mat4::rotation_x(.42f) * Mat4::rotation_z(-i * .05f)).box({0, 0, h / 2}, {.07f, .02f, h}, cedar, .003f, jitter(kit, i + 9, .8f));
    }
    f.box({0, -.34f, .5f}, {.62f, .028f, .075f}, cedar, .003f);
}

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "a_frame_cabin";
    asset.category = "building.residential";
    MaterialKit own(asset);
    own.finish(B::WeatheredTimber, "ebonized_timber", {.034f, .025f, .018f}, .075f, .66f);
    // At the Fresnel level of smooth paint the steep slopes wash out to grey in low sun.
    own.tune(own.finish(B::DefaultNeutral, "charcoal_low_gloss_pan", {.024f, .025f, .027f}, .055f, .75f), [](PhysicalMaterial& m) {
        m.micro_detail = D::StuccoTrowel;
        m.bump_strength = .004f;
        m.bump_scale = 4;
        m.weathering_tint = {.08f, .068f, .052f};
        m.ior = 1.22f;
    });
    // Only the steep gable reaches down to the floor. Any other roof stands on side walls.
    const bool a_frame = in.get_string("roof_type", "gable") == "gable";
    auto p = StructureParams::from_asset_params(in, {
        .width = 8.13f, .depth = 7.5f, .eave_height = a_frame ? .46f : 3.3f, .roof_pitch_deg = a_frame ? 60.f : 30.f, .porch_depth = 2.7f, .foundation_height = .72f,
        .wall_material = "ebonized_timber", .roof_material = "charcoal_low_gloss_pan", .trim_material = "ebonized_timber", .window_ratio = kGlazing, .roof_chimney = 1},
        {.width = {6, 12}, .depth = {5, 14}, .eave_height = {.3f, 5}});
    const bool stove = Rng(seed.child("stove")).chance(std::exchange(p.roof_chimney, 0.f)); // carries its own flue
    // The gable faces the street, and structgen runs ridges along X. So the shell is authored a quarter turn
    // around: its width spans the slopes.
    auto turned = p;
    std::swap(turned.width, turned.depth);
    if (!p.has("ridge_height") && p.roof_pitch_deg > 0)
        turned.ridge_height = p.eave_height + turned.roof_run() * std::tan(deg_to_rad(p.roof_pitch_deg));
    StructureKit kit(asset, turned, seed, env);
    kit.house = {{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}};
    Finishes fin(kit);
    MaterialId dark = kit.mat.trim;
    const Mat4 quarter = Mat4::rotation_z(kHalfPi);
    constexpr auto street = WallSide::Right, rear = WallSide::Left;
    const float hx = p.width / 2, hy = p.depth / 2, floor = p.foundation_height;

    auto roof = RoofSpec::from(turned);
    if (!p.has("roof_material")) roof.covering = Covering::StandingSeam;
    roof.overhang = a_frame ? 0 : .4f;
    roof.rake = (kFrontReach + kRearReach) / 2;
    roof.fascia = .24f;
    roof.soffit = false;
    roof.gutter = Gutter::None;
    // The front overhang shelters the doors, so the roof sits forward of the walls.
    auto covering = kit.group("Roof", kit.parts.roof).local(quarter).offset((kFrontReach - kRearReach) / 2, 0, 0);
    auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
    std::vector<Vec3> fixed; // plan position and clearance of roof gear, in the roof frame

    const float apex = roof.ridge_z, pitch = (apex - roof.eave_z) / hx, secant = std::sqrt(1 + pitch * pitch);
    const bool gable = roof.type == RoofType::Gable;
    // Room outline under the linings.
    auto inner = roof;
    const float drop = kLining * (gable ? secant : 1.1f);
    inner.eave_z -= drop;
    inner.ridge_z -= drop;
    const auto outline = roof_wall_area(inner, street, floor);
    auto clear = [&](float z) { // half width of the room at a height
        auto strip = outline.cut(rect_polygon({{-hx, z}, {hx, z + .01f}}));
        return strip.empty() ? 0 : WallArea{strip, {}}.bounds().hi.x;
    };
    const float top = outline.bounds().hi.y;

    if (gable) {
        const float run = hx * secant, half = hy + roof.rake;
        auto framing = covering.as(asset.register_part("Rafters and sheathing", "building.framing"));
        for (float s : {-1.f, 1.f}) {
            auto f = framing.slope({0, s * hx, roof.eave_z}, {0, s, 0}, pitch);
            // Structural deck between the pans and tongue-and-groove pine seen from below.
            f.box({0, run / 2 - .19f, -.13f}, {2 * half - .1f, run - .4f, .19f}, dark);
            for (float v = .3f; v < run - .5f; v += .137f) f.box({0, v, -kLining + .008f}, {2 * half - .12f, .1345f, .02f}, fin.pine, .003f, jitter(kit, v * s, 1.4f));
            for (float x = half - .18f; x > -half + .3f; x -= 1.2f) f.beam({-s * x, .31f, -kLining - .11f}, {-s * x, run - .84f, -kLining - .11f}, .09f, .22f, fin.glulam);
            // Fixed skylight on a raised curb.
            Vec2 at{s * (s > 0 ? .2f : -.32f) * hy, .535f * run};
            auto w = covering.slope({0, s * hx, roof.eave_z}, {0, s, 0}, pitch).offset(at.x, at.y, 0);
            for (float e : {-1.f, 1.f}) {
                w.box({e * .43f, 0, .05f}, {.07f, 1.36f, .13f}, kit.mat.roof, .006f);
                w.box({0, e * .66f, .05f}, {.8f, .07f, .13f}, kit.mat.roof, .006f);
            }
            w.box({0, 0, .014f}, {.8f, 1.26f, .012f}, kit.mat.dark);
            w.as(kit.parts.glass).offset(0, 0, .1f).pane(.8f, 1.26f, kit.mat.glass);
            fixed.push_back({-s * at.x, s * (hx - at.y / secant), .85f});
        }
        framing.box({0, 0, apex - .66f}, {2 * half - .15f, .12f, .3f}, fin.glulam, .003f);
        float collar = lerpf(floor, apex, .683f);
        for (float x = half - .18f; x > -half + .3f; x -= 1.2f) framing.box({x, 0, collar}, {.07f, 2 * clear(collar) - .24f, .17f}, fin.glulam, .003f);
    }

    // Glazed street gable: posts and rails clipped to the room outline, with one pane per cell.
    auto wall = wall_frame(kit.group("Gable glazing", asset.register_part("Timber mullions", "building.window_frame")).local(quarter), roof, street);
    const float head = std::min(floor + 2.24f, apex - (.6f + drop / pitch) * pitch), sill = floor + .06f, tie = lerpf(floor, apex, .59f);
    const float door_half = std::clamp(clear(head) - .1f, .5f, 1.02f);
    auto stock = [&](Vec2 lo, Vec2 hi) { wall.panel(outline, rect_polygon({lo, hi}), [](Vec2) { return .09f; }, dark, 0, kAllEdges, -.08f); };
    std::vector<float> columns{0, door_half}, rows{sill, head};
    for (float x = door_half + 1.14f; x < clear(floor) - .3f; x += 1.14f) columns.push_back(x);
    for (float y = tie; y < top - .4f; y += 2) if (y > head + .5f) rows.push_back(y);
    for (float x : columns)
        for (float s : {-1.f, 1.f})
            if (x > 0 || s > 0) stock({s * x - .05f, x > 0 ? floor : head}, {s * x + .05f, top});
    for (float y : rows) stock({-hx, y - .07f}, {hx, y + .07f});
    for (auto& piece : outline.pieces)
        for (size_t i = 0; i < piece.size(); ++i) {
            Vec2 a = piece[i], b = piece[(i + 1) % piece.size()], d = (b - a) / length(b - a), in = Vec2{-d.y, d.x} * .06f;
            wall.beam({a.x + in.x, a.y + in.y, .005f}, {b.x + in.x, b.y + in.y, .005f}, .12f, .18f, dark);
        }
    columns.push_back(hx);
    rows.push_back(top);
    for (float s : {-1.f, 1.f})
        for (size_t i = 0; i + 1 < columns.size(); ++i)
            for (size_t j = 0; j + 1 < rows.size(); ++j) {
                if (i == 0 && j == 0) continue; // doors
                Rng r(seed.child("light", i * 8 + j).child(s > 0));
                float lean = r.range(-.004f, .004f), turn = r.range(-.004f, .004f), x0 = s * columns[i], x1 = s * columns[i + 1];
                for (auto& cell : outline.cut(rect_polygon({{std::min(x0, x1), rows[j]}, {std::max(x0, x1), rows[j + 1]}}))) {
                    std::vector<Vec3> glass;
                    for (Vec2 q : cell) glass.push_back({q.x, q.y, lean * (q.y - rows[j]) + turn * (q.x - x0)});
                    wall.as(kit.parts.glass).poly(glass, kit.mat.glass);
                }
            }
    french_doors(kit, fin, wall.offset(0, sill + .02f, 0), 2 * door_half - .1f, head - sill - .09f);
    for (float s : {-1.f, 1.f}) { // cylinder sconce beside each jamb post
        auto lamp = wall.as(kit.parts.door).offset(s * (door_half + .57f), head, .15f);
        lamp.rod({0, -.16f, 0}, {0, .1f, 0}, .05f, fin.iron, 20);
        lamp.box({0, -.03f, -.05f}, {.07f, .07f, .1f}, fin.iron, .004f);
    }

    const float light = std::min(1.3f, std::sqrt(p.window_ratio / kGlazing));
    WindowSpec slider{.width = 1.5f * light, .height = 1.15f * light, .sash = Sash::Sliding, .columns = 1, .rows = 1, .casing = .08f, .cover = WindowCover::None, .room = 0};
    WindowSpec loft_light = slider;
    loft_light.width = loft_light.height = .9f * light;
    for (auto side : kWallSides) {
        if (side == street) continue;
        std::vector<Opening> holes;
        if (light > .3f) holes.push_back(window_opening(0, floor + .78f, slider));
        if (light > .3f && side == rear) holes.push_back(window_opening(0, floor + 3.38f, loft_light));
        add_wall(kit, wall_frame(kit.group("Wall boards", kit.parts.wall).local(quarter), roof, side), seed.child("wall", int(side)), roof_wall_area(roof, side, floor - .26f),
                 {.material = kit.mat.wall, .covering = p.has("wall_material") ? covering_of(p.wall_material) : Covering::BoardBatten, .thickness = 0}, holes);
    }

    // Room seen through the glass: oak floor, sleeping loft, sofa group and a box stove. World axes from here on.
    auto room = kit.group("Room", kit.parts.interior);
    const float wide = clear(floor + .05f) + .1f, loft = floor + 2.56f, loft_y = -hy + 3.6f;
    for (float x = -wide; x < wide; x += kBoard) room.box({x + kBoard / 2, 0, floor - .012f}, {.14f, 2 * hy - .1f, .024f}, fin.oak, .002f, jitter(kit, x, 1.2f));
    if (float half = clear(loft + 1); half > .8f && loft_y < hy - 2) {
        half = clear(loft);
        for (float x = -half; x < half - .1f; x += kBoard) room.box({x + kBoard / 2, (loft_y - hy) / 2, loft}, {.14f, loft_y + hy - .1f, .03f}, fin.pine, .002f, jitter(kit, x, 1.2f));
        for (float y : {-.12f, -1.2f, -2.3f}) room.box({0, loft_y + y, loft - .12f}, {2 * half, .09f, .2f}, fin.glulam, .003f);
        float rail = clear(loft + .9f);
        for (float x = -rail; x < rail; x += .17f) room.box({x, loft_y - .05f, loft + .46f}, {.028f, .028f, .86f}, dark);
        room.box({0, loft_y - .05f, loft + .9f}, {2 * rail, .07f, .045f}, dark, .003f);
        for (float x : {-1.85f, -1.45f}) room.beam({x, loft_y + .75f, floor}, {x, loft_y + .06f, loft + .5f}, .05f, .09f, fin.pine);
        for (int i = 1; i < 9; ++i) room.box({-1.65f, loft_y + .75f - .062f * i, floor + .3f * i}, {.38f, .08f, .035f}, fin.pine, .003f);
    }
    const float sx = hx / 4.065f;
    auto sofa = room.offset(-2.05f * sx, hy - 2.05f, floor).local(Mat4::rotation_z(-1.25f));
    sofa.box({0, 0, .24f}, {1.9f, .86f, .3f}, fin.linen, .05f);
    sofa.box({0, -.36f, .55f}, {1.9f, .2f, .52f}, fin.linen, .07f);
    for (float e : {-1.f, 1.f}) {
        sofa.box({e * .93f, 0, .38f}, {.2f, .88f, .5f}, fin.linen, .06f);
        sofa.box({e * .42f, .05f, .45f}, {.8f, .7f, .16f}, fin.linen, .06f);
        sofa.offset(e * .62f, -.16f, .7f).local(Mat4::rotation_x(.4f)).box({}, {.42f, .14f, .4f}, fin.wool, .06f);
    }
    auto table = room.offset(-.55f * sx, hy - 1.65f, floor);
    table.box({.2f, 0, .008f}, {2.1f, 1.7f, .016f}, fin.wool, .004f);
    table.box({0, 0, .4f}, {1.05f, .55f, .05f}, fin.oak, .004f);
    for (float x : {-.4f, .4f})
        for (float y : {-.2f, .2f}) table.rod({x, y, 0}, {x, y, .38f}, .018f, fin.iron, 8);
    table.rod({0, 0, 2.7f}, {0, 0, std::max(2.8f, apex - .8f - floor)}, .004f, fin.iron, 6);
    table.rod({0, 0, 2.43f}, {0, 0, 2.73f}, .24f, fin.linen, 24, 0, .42f);
    room.box({.6f, -hy + .55f, floor + .45f}, {2.6f, .6f, .88f}, dark, .006f);
    room.box({.6f, -hy + .57f, floor + .91f}, {2.64f, .66f, .04f}, fin.oak, .004f);
    if (stove) {
        // The pipe leaves through the +X slope and tops out above the ridge.
        const Vec2 at{1.12f * sx, hy - 2.95f};
        const Vec2 on_roof{at.y - (kFrontReach - kRearReach) / 2, -at.x};
        const float hit = surface.z(on_roof.x, on_roof.y), cap = apex + .55f;
        room.box({at.x, at.y, floor + .02f}, {1.1f, 1, .04f}, mat_id(B::AsphaltWeathered), .006f);
        auto f = kit.group("Stove and flue", kit.parts.chimney).offset(at.x, at.y, 0), body = f.offset(0, 0, floor + .04f);
        body.box({0, 0, .5f}, {.56f, .46f, .6f}, fin.iron, .015f);
        body.box({0, 0, .82f}, {.62f, .52f, .035f}, fin.iron, .008f);
        body.box({0, .235f, .5f}, {.36f, .012f, .32f}, kit.mat.dark);
        for (float x : {-.22f, .22f})
            for (float y : {-.17f, .17f}) body.rod({x, y, 0}, {x, y, .22f}, .022f, fin.iron, 8, 0, 1.36f);
        f.rod({0, 0, floor + .87f}, {0, 0, hit - .1f}, .076f, fin.iron, 20);
        f.rod({0, 0, hit - .35f}, {0, 0, cap}, .1f, fin.steel, 28);
        for (float z = hit + .55f; z < cap - .25f; z += .92f) f.rod({0, 0, z}, {0, 0, z + .035f}, .107f, fin.steel, 28);
        f.rod({0, 0, hit - .22f}, {0, 0, hit + .34f}, .25f, kit.mat.roof, 28, 0, .45f);
        const Vec2 storm[]{{.15f, hit + .34f}, {.115f, hit + .39f}, {.1f, hit + .39f}}, hood[]{{0, cap + .1f}, {.17f, cap + .1f}, {.02f, cap + .19f}, {0, cap + .19f}};
        f.lathe(storm, fin.steel, 28);
        f.lathe(hood, fin.steel, 28);
        f.rod({0, 0, cap}, {0, 0, cap + .1f}, .135f, fin.steel, 28);
        for (float e : {-1.f, 1.f}) { // stays back to the slope
            Vec2 foot{at.x + e * .55f - .1f * sx, at.y + .75f};
            f.rod({e * .1f, .02f, apex + .1f}, {foot.x - at.x, .75f, surface.z(foot.y - (kFrontReach - kRearReach) / 2, -foot.x) + .02f}, .008f, fin.steel, 6);
        }
        fixed.push_back({on_roof.x, on_roof.y, .9f});
    }
    auto open_roof = surface;
    open_roof.n = [&](float x, float y) {
        for (Vec3 f : fixed)
            if (length(Vec2{x - f.x, y - f.y}) < f.z) return Vec3{0, 0, -.01f}; // too steep for anything
        return surface.n(x, y);
    };
    if (roof.covering == Covering::StandingSeam) open_roof.z = [&](float x, float y) { return surface.z(x, y) + .028f; }; // loose sheets rest on the ribs
    scatter_roof_clutter(kit, covering, open_roof, seed.child("clutter"));

    // Post-and-beam platform on concrete piers.
    const bool deck = p.porch_depth > .9f;
    const float deck_x = hx + (deck ? .255f : -.3f), deck_y = hy + (deck ? p.porch_depth : 0), stair = 1.05f;
    const PartId terrace = asset.register_part("Deck and stairs", "building.deck");
    auto piers = kit.group("Concrete piers", kit.parts.foundation);
    auto timber = kit.group("Deck framing", terrace);
    const int bents = std::max(2, int(std::lround((deck_y + hy) / 2.4f)));
    for (int j = 0; j <= bents; ++j) {
        float y = lerpf(-hy + .3f, deck_y - .3f, float(j) / bents);
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("pier", j * 4 + i));
            float x = std::array{-.873f, -.295f, .295f, .873f}[i] * hx, lift = r.range(-.02f, .02f), tone = r.range(-.5f, .5f);
            piers.rod({x, y, -.6f}, {x, y, .13f + lift}, .152f, kit.mat.concrete, 28, tone);
            piers.box({x, y, .135f + lift}, {.17f, .15f, .012f}, fin.steel, .002f);
            timber.box({x, y, (.13f + floor - .4f) / 2}, {.14f, .14f, floor - .53f}, dark, .003f);
        }
        timber.box({0, y, floor - .32f}, {2 * deck_x - .16f, .14f, .16f}, dark, .003f);
    }
    for (int i = -4; i <= 4; ++i) timber.box({i * .2275f * hx, (deck_y - hy) / 2, floor - .16f}, {.045f, deck_y + hy - .06f, .19f}, dark, .003f);
    for (float s : {-1.f, 1.f}) timber.box({s * .93f * hx, 0, floor - .15f}, {.05f, 2 * hy, .24f}, dark, .003f);
    timber.box({0, -hy, floor - .15f}, {1.82f * hx, .05f, .24f}, dark, .003f);
    timber.box({0, 0, floor - .055f}, {1.8f * hx, 2 * hy - .05f, .05f}, kit.mat.dark);

    if (deck) {
        int n = int((p.porch_depth - .05f) / kBoard);
        for (int i = 0; i < n; ++i) {
            // Two lengths meet over a joist, staggered from row to row.
            float y = hy + .15f + i * kBoard, cut = .2275f * hx * ((i * 3) % 5 - 2);
            timber.box({(cut - deck_x) / 2, y, floor - .02f}, {cut + deck_x - .003f, .137f, .036f}, fin.decking, .003f, jitter(kit, i, 1.4f));
            timber.box({(cut + deck_x) / 2, y, floor - .02f}, {deck_x - cut - .003f, .137f, .036f}, fin.decking, .003f, jitter(kit, i + 40, 1.4f));
        }
        timber.box({0, deck_y - .01f, floor - .15f}, {2 * deck_x, .04f, .235f}, dark, .003f);
        for (float s : {-1.f, 1.f}) timber.box({s * (deck_x - .02f), (hy + deck_y) / 2, floor - .15f}, {.04f, p.porch_depth, .235f}, dark, .003f);
        auto rail = [&](Vec3 a, Vec3 b) {
            int bays = std::max(1, int(std::lround(length(b - a) / 1.35f)));
            Vec3 along = normalize(b - a) * .07f;
            for (int i = 0; i <= bays; ++i) timber.box(lerp(a, b, float(i) / bays) + Vec3{0, 0, .4f}, {.088f, .088f, 1.22f}, dark, .003f);
            for (int i = 0; i < 8; ++i) timber.rod(a + Vec3{0, 0, .1f + .105f * i}, b + Vec3{0, 0, .1f + .105f * i}, .0028f, fin.steel, 5);
            timber.beam(a - along + Vec3{0, 0, 1.03f}, b + along + Vec3{0, 0, 1.03f}, .135f, .038f, fin.decking);
        };
        const float e = deck_x - .08f, y = deck_y - .08f;
        for (float s : {-1.f, 1.f}) {
            rail({s * stair, y, floor}, {s * e, y, floor});
            rail({s * e, std::max(hy + .5f, y - 1.42f), floor}, {s * e, y, floor});
        }
    }
    // Treads down to grade on cut stringers.
    const int treads = std::max(1, int(std::lround(floor / .18f)) - 1);
    const float rise = floor / (treads + 1), foot = .28f * treads;
    for (int i = 0; i < treads; ++i) {
        float z = floor - rise * (i + 1), y = deck_y + .14f + .28f * i;
        for (float d : {-.071f, .071f}) timber.box({0, y + d, z - .02f}, {2 * stair, .138f, .038f}, fin.decking, .003f, jitter(kit, i * 3 + d * 9, 1.4f));
        timber.box({0, y - .14f, z + .07f}, {2 * stair - .1f, .022f, .15f}, dark, .003f);
    }
    for (float s : {-1.f, 1.f}) {
        timber.beam({s * (stair - .04f), deck_y, floor - .24f}, {s * (stair - .04f), deck_y + foot + .04f, -.1f}, .045f, .26f, dark);
        if (!deck) continue;
        timber.box({s * stair, deck_y + foot - .06f, .42f}, {.088f, .088f, 1.05f}, dark, .003f);
        timber.beam({s * stair, deck_y - .08f, floor + 1}, {s * stair, deck_y + foot, .92f}, .07f, .045f, fin.decking);
    }

    const Rect2D pad{{-deck_x, -hy}, {deck_x, deck_y}};
    const float margin = 1.6f;
    add_flatten_cutout(asset, pad, 0, p.site_context > 0 ? margin + .1f : .4f, 2);
    if (p.site_context > 0) {
        if (deck) {
            auto chairs = kit.group("Deck chairs", asset.register_part("Deck chairs", "object.furniture"));
            for (float s : {-1.f, 1.f}) adirondack_chair(kit, chairs.offset(s * (hx - 1.38f), hy + .43f * p.porch_depth, floor).local(Mat4::rotation_z(s * .35f)), fin.cedar);
            chairs.box({hx - .52f, hy + 1.65f, floor + .42f}, {.46f, .46f, .03f}, fin.cedar, .004f);
            chairs.box({hx - .52f, hy + 1.65f, floor + .2f}, {.09f, .09f, .4f}, fin.cedar, .004f);
        }
        const PartId duff = asset.register_part("Needle duff", "ground.litter");
        add_feathered_apron(kit, pad, {.margin = margin, .cell = .08f, .grass = .6f});
        for (auto& c : kit.group("Feathered apron", kit.parts.ground).mesh.vertex_albedo) c = {c.x * .62f, c.y * .52f, c.z * .45f, c.w * .95f}; // needle duff over soil

        auto rocks = kit.group("Boulders", asset.register_part("Boulders", "ground.rock"));
        int index = 0;
        for (Vec2 q : {Vec2{-deck_x - .4f, hy + 1.7f}, {-deck_x - .25f, deck_y + .1f}, {deck_x + .45f, deck_y - .6f}, {1.75f, deck_y + .7f}, {-1.65f, deck_y + .85f}, {deck_x + .3f, -.55f * hy}, {-deck_x - .2f, -hy - .3f}}) {
            Rng r(seed.child("boulder", index++));
            float w = r.range(.2f, .46f), d = w * r.range(.7f, .95f), h = w * r.range(.55f, .8f), yaw = r.range(0, kTwoPi), tone = r.range(-.6f, .4f);
            rocks.offset(q.x, q.y, w * .15f).local(Mat4::rotation_z(yaw)).add(geom_ops::make_displaced_rock(seed.child("boulder shape", index), {w, d, h}, {.subdivisions = 4, .material = mat_id(B::SierraGranite), .part = rocks.part}), tone);
        }
        std::array<size_t, 5> litter{};
        for (int i = 0; i < 4; ++i)
            litter[i] = kit.repeat({"Pebble", {geom_ops::make_displaced_rock(seed.child("pebble", i), Vec3(1), {.subdivisions = 2, .flatten_bottom = .1f, .material = mat_id(i % 3 ? B::SierraGranite : B::GravelRoad), .part = duff})}, {}, {}});
        Prototype needles{"Fallen needles", {}, {}, {}};
        auto& strands = needles.curves.emplace_back();
        strands.material = mat_id(B::PonderosaNeedleDry);
        strands.part = duff;
        for (int i = 0; i < 80; ++i) {
            Rng r(seed.child("needle", i));
            Vec2 c = r.disk() * .24f;
            float yaw = r.range(0, kTwoPi), l = r.range(.08f, .16f), z = r.range(.004f, .02f), tone = r.range(-.8f, .8f);
            Vec3 a{c.x, c.y, z}, d{std::cos(yaw) * l, std::sin(yaw) * l, 0};
            strands.add_strand({a, a + d * .5f + Vec3{0, 0, .008f}, a + d}, {.0011f, .0011f, .0005f}, tone);
        }
        litter[4] = kit.repeat(std::move(needles));
        const float reach = margin * p.site_context;
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("litter", i));
            float x = r.range(-1, 1) * (deck_x + reach), y = r.range(-hy - reach, deck_y + reach), u = r.uniform(), yaw = r.range(0, kTwoPi), tone = r.range(.45f, 1.05f);
            int kind = i % 2 ? 4 : r.range_int(0, 3);
            if (pad.contains({x, y}, kind == 4 ? 0 : -.6f)) continue;
            float s = kind == 4 ? lerpf(.7f, 1.4f, u) : lerpf(.008f, .05f, u * u * u);
            asset.instances[litter[kind]].add(Mat4::translation({x, y, kind == 4 ? .02f : .015f + .2f * s}) * Mat4::rotation_z(yaw) * Mat4::scale({s, s * .85f, s * .7f}), {.tint_scale = Vec3(tone)});
        }
    }

    asset.terrain_hint = {.patch_radius = 42, .slope_deg = 1.2f, .relief_amplitude = .35f, .ground_material = mat_id(B::MossLichen), .accent_material = mat_id(B::MossLichen),
                          .accent_radius = 16, .grass_density = 7 * (1 - .85f * env.burn_severity), .preferred_camera_dist = 17, .preferred_target_z = 3.3f};
    dress_facade(kit, {.sheltered = true, .front = hy, .keep_clear = {pad}, .plain_front = false, .plain_sides = false});
    // Frame::add already measured heights, and instanced parts keep theirs.
    return kit.finish(508 * p.width * p.depth, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f});
}
} // namespace

SIERRA_DEFINE_ASSET("a_frame_cabin", "building.residential",
                    "Sixty-degree A-frame cabin with a glazed timber gable, standing-seam roof and raised deck on concrete piers", generate)
