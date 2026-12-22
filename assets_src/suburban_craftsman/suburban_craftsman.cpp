#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using M = MaterialId;
using Openings = std::vector<Opening>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr M dark = mat_id(B::DarkInterior), litter = mat_id(B::PineDuffLitter);
constexpr float wingDepth = 3.55f, mullion = .1f;

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
bool level(RoofType t) { return t == RoofType::Flat || t == RoofType::Parapet; }
bool gabled(RoofType t) { return t == RoofType::Gable || t == RoofType::Gambrel; }
int floors(const StructureParams& p) { return std::max(1, int(p.stories + .25f)); }

StructureParams parameters(const AssetParams& in) {
    auto p = StructureParams::from_asset_params(
        in,
        {.width = 12, .depth = 9.5f, .stories = 1.5f, .eave_height = 4.12f, .roof_pitch_deg = 30, .wing_ratio = .365f,
         .porch_depth = 2.08f, .foundation_height = .54f, .roof_chimney = 1},
        {.width = {10, 20}, .depth = {7.8f, 15}, .stories = {1, 3}, .eave_height = {3, 11}});
    // Round and fabric roofs have no counterpart on a rectangular frame house.
    if (p.roof_type == RoofType::Conical) p.roof_type = RoofType::Hip;
    if (p.roof_type == RoofType::Tent) p.roof_type = RoofType::Gable;
    p.foundation_height = clampf(p.foundation_height, .3f, 1.3f);
    float headroom = p.foundation_height + 2.6f * floors(p) + .35f;
    if (p.eave_height < headroom) {
        p.ridge_height += headroom - p.eave_height;
        p.eave_height = headroom;
    }
    if (p.porch_depth > 0) p.porch_depth = clampf(p.porch_depth, 1.5f, 3.4f);
    // Finishes of this house. Caller multipliers act on top of them.
    if (p.wall_material == "lap_siding") p.wall_tint = p.wall_tint * Vec3{.506f, .57f, .38f};
    if (p.roof_material == "shingle") p.roof_tint = p.roof_tint * Vec3{1.4f, 1.54f, 1.52f};
    return p;
}

struct Bungalow {
    StructureKit& kit;
    const bool stack; // drawn by the caller because the flue has a fixed place
    const bool wainscot, shutters;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const EnvState& env = kit.env;
    const float x = p.width / 2, y = p.depth / 2, sill = p.foundation_height, wear = kit.wear;
    const float yard = p.site_context > .01f ? p.site_context : 0;
    const int storeys = floors(p);
    const float storey = (p.eave_height - .35f - sill) / storeys;

    const PartId overhead = kit.asset.register_part("Carriage door", "building.garage");
    const PartId portico = kit.asset.register_part("Veranda", "building.porch");
    const PartId paving = kit.asset.register_part("Drive and walk", "ground.paving");
    const PartId mulch = kit.asset.register_part("Bark and edging", "ground.litter");
    const PartId shrub = kit.asset.register_part("Foundation planting", "vegetation.shrub");

    M paint(B base, const char* name, Vec3 rgb, float nir, float rough) const {
        return kit.materials.finish(base, name, rgb, nir, rough);
    }
    const M cream = kit.mat.trim, lead = kit.mat.flashing, concrete = kit.mat.concrete, mortar = kit.mat.mortar;
    const M cedar = paint(B::WeatheredTimber, "red_cedar", {.203f, .117f, .061f}, .468f, .7f);
    const M green = paint(B::DarkPaintedWood, "spruce_enamel", {.024f, .053f, .041f}, .135f, .56f);
    const M stain = paint(B::WeatheredTimber, "oiled_fir", {.153f, .054f, .018f}, .34f, .44f);
    const M bronze = paint(B::StandingSeamSteel, "bronze_rainware", {.049f, .043f, .034f}, .118f, .43f);
    const M brass = paint(B::GalvanizedSteel, "patinated_brass", {.49f, .255f, .064f}, .46f, .38f);
    const M parchment = paint(B::DarkInterior, "lamp_mica", {.32f, .262f, .188f}, .45f, .94f);
    const M turf = paint(B::LiveGrass, "fescue_blade", {.058f, .076f, .026f}, .66f, .48f);
    const M bark = paint(B::PineDuffLitter, "bark_bed", {.088f, .04f, .017f}, .159f, .94f);
    const M drive = paint(B::WeatheredConcrete, "broom_finished_concrete", {.3f, .265f, .205f}, .31f, .78f);

    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        s.rake = .68f;
        s.soffit = false;
        s.downspouts = false;
        // Steep lower slopes would drop a full overhang over the windows.
        auto z = roof_surface(s).z;
        s.overhang = .68f * std::min(1.f, .5f / std::max(.01f, z(0, y) - z(0, y + .68f)));
        return s;
    }();
    const RoofSurface top = roof_surface(roof);
    const float over = roof.type == RoofType::Arched || roof.type == RoofType::Parapet ? 0 : roof.overhang;
    const float eave = top.z(0, y + over) - .01f, slope = clampf((roof.ridge_z - roof.eave_z) / p.roof_run(), .36f, 1.04f);

    // Front-gabled carriage wing, flush with the left end of the house. Its frame runs X along the ridge toward the street.
    const bool garage = p.wing_ratio > .01f;
    const float wing = clampf(.5f * p.wing_ratio * p.width, 1.85f, std::min(3.4f, .3f * p.width)), gx = -x + wing;
    const bool valley = garage && storeys == 1 && !level(roof.type); // both roofs share one eave line
    const RoofSpec carriage = [this] {
        RoofSpec s = roof;
        s.type = level(roof.type) ? roof.type : RoofType::Gable;
        s.width = wingDepth;
        s.depth = 2 * wing;
        s.overhang = level(roof.type) ? .4f : .68f * std::min(1.f, .5f / (.68f * slope));
        s.eave_z = valley ? roof.eave_z : std::min(roof.eave_z - .45f, sill + 2.75f);
        float rise = s.type == RoofType::Parapet ? .35f : s.type == RoofType::Flat ? 0 : wing * slope;
        s.ridge_z = s.eave_z + (valley ? rise : std::min(rise, std::max(.1f, eave - .12f - s.eave_z)));
        return s;
    }();

    // Veranda and entry share the rest of the front.
    const float left = garage ? gx + wing + carriage.overhang + .22f : -std::min(3.6f, x - .3f);
    const float right = garage ? x - .12f : -left, span = right - left, center = (left + right) / 2;
    const float doorX = garage ? left + 1.33f : 0;
    std::array<size_t, 6> rocks{};

    // --- Walls ---

    // A bank of sash windows between shared mullions.
    void bank(Openings& holes, float u, float z, float width, float height, int count, bool leaves = true) const {
        width *= std::min(p.window_ratio / .18f, 1.7f);
        if (width < .45f) return;
        if (shutters && leaves) {
            holes.push_back(window_opening(u, z, {.width = width, .height = height, .sash = count > 1 ? Sash::Sliding : Sash::DoubleHung,
                                                  .rows = count > 1 ? 3 : 2, .shutter = .36f, .shutter_material = green}));
            return;
        }
        float each = (width - (count - 1) * mullion) / count;
        for (int i = 0; i < count; ++i)
            holes.push_back(window_opening(u + (i - .5f * (count - 1)) * (each + mullion), z,
                                           {.width = each, .height = height, .columns = 1, .rows = 1, .casing = mullion,
                                            .cover = i % 2 ? WindowCover::Blind : WindowCover::Curtain}));
    }

    // Three lights over one: the lower sash stays clear.
    void muntins(Frame f, const Openings& holes) const {
        for (auto& o : holes) {
            if (o.kind != Opening::Kind::Window || o.window.sash != Sash::DoubleHung || o.window.columns > 1) continue;
            float w = o.window.width - .05f, h = o.window.height - .035f;
            auto t = f.as(kit.parts.trim).offset(o.rect.center().x, o.rect.lo.y + .012f + .75f * h, .024f - o.window.recess);
            for (float s : {-1.f, 1.f}) t.box({s * w / 6, 0, 0}, {.022f, h / 2 - .05f, .03f}, cream, .002f);
        }
    }

    // Siding up to the plate, with cedar shakes, a belt course and knee braces in a gable above it.
    void elevation(Frame site, const RoofSpec& s, WallSide side, Seed key, float base, const Openings& holes) {
        WallArea area = roof_wall_area(s, side, base), attic = area;
        float belt = s.eave_z - .11f;
        bool end = side == WallSide::Left || side == WallSide::Right;
        for (auto& q : attic.pieces) q = clip_polygon(q, {0, -1}, -belt);
        std::erase_if(attic.pieces, [](auto& q) { return polygon_area(q) < .01f; });
        bool peaked = end && s.type != RoofType::Parapet && attic.bounds().size().y > .3f;
        if (peaked)
            for (auto& q : area.pieces) q = clip_polygon(q, {0, 1}, belt);
        auto f = wall_frame(site, s, side);
        auto cut = arrange_openings(kit, f, area, holes);
        add_wall(kit, f, key, area, {.corner_board = .128f}, cut);
        muntins(f, cut);
        if (!peaked) return;
        add_wall(kit, f, key.child("shakes"), attic, {.material = cedar, .covering = Covering::Shake}, {});
        float half = s.depth / 2, rise = s.ridge_z - belt;
        auto t = f.as(kit.parts.trim);
        t.box({0, belt - .06f, .03f}, {2 * half + .063f, .166f, .08f}, cream, .005f);
        t.box({0, belt + .04f, .05f}, {2 * half + .077f, .043f, .126f}, green, .004f);
        if (!gabled(s.type)) return;
        float h = clampf(.33f * rise, .25f, .6f);
        auto vent = t.offset(0, belt + .47f * rise, .03f);
        vent.box({}, {.67f, h, .05f}, dark);
        for (float k : {-1.f, 1.f}) {
            vent.box({k * .353f, 0, .02f}, {.068f, h + .118f, .088f}, cream, .004f);
            vent.box({0, k * (h / 2 + .027f), .02f}, {.743f, .056f, .088f}, cream, .003f);
        }
        for (float v = -h / 2 + .037f; v < h / 2; v += .057f)
            vent.offset(0, v, .035f).local(Mat4::rotation_x(.62f)).box({}, {.645f, .021f, .079f}, green, .002f);
        auto z = roof_surface(s).z;
        for (float u : {-.78f * half, 0.f, .78f * half}) {
            auto brace = f.as(kit.parts.frame).offset(u, z(0, u) - .223f, 0);
            brace.box({0, 0, .32f}, {.146f, .174f, .7f}, green, .005f);
            brace.box({0, -.265f, .105f}, {.141f, .571f, .141f}, green, .005f);
            brace.beam({0, -.49f, .116f}, {0, -.047f, .54f}, .109f, .121f, green, Y);
            brace.rod({0, 0, .67f}, {0, 0, .685f}, .026f, brass, 8);
        }
    }

    void walls() {
        auto site = kit.group("Siding and joinery", kit.parts.wall);
        for (auto side : kWallSides) {
            Openings holes;
            for (int k = 0; k < storeys; ++k) {
                float z = sill + k * storey + .7f;
                if (side == WallSide::Rear) {
                    bank(holes, -.63f * x, z, 1.91f, 1.47f, 2);
                    bank(holes, 0, z + .27f, 1.18f, 1.2f, 1);
                    bank(holes, .63f * x, z, 2.09f, 1.47f, 2);
                } else if (side != WallSide::Front) {
                    float front = side == WallSide::Right ? 1.f : -1.f;
                    bank(holes, front * .53f * y, z, 1.79f, 1.49f, 2);
                    bank(holes, -front * .49f * y, z, 1.83f, 1.49f, 2);
                } else if (k) { // seen from the street, u runs against world X
                    bank(holes, -.624f * x, z, 1.87f, 1.43f, 2);
                    bank(holes, garage ? -left - .99f : 0, z, 1.2f, 1.43f, 1);
                    if (!garage) bank(holes, .63f * x, z, 1.87f, 1.43f, 2);
                } else {
                    float room = right - doorX - 1.25f;
                    if (garage) bank(holes, -(right - .5f * room - .16f), z, std::min(2.85f, (room - .31f) / std::max(1.f, p.window_ratio / .18f)), 1.525f, 3, false);
                    else
                        for (float s : {-1.f, 1.f}) bank(holes, s * .58f * x, z, 2.15f, 1.525f, 2);
                    entrance(holes);
                }
            }
            elevation(site, roof, side, seed.child("wall", int(side)), sill, holes);
        }
        entry(wall_frame(site, roof, WallSide::Front).offset(-doorX, sill, 0));

        auto base = kit.group("Water table", kit.parts.foundation);
        base.box({0, 0, sill - .043f}, {2 * x + .22f, 2 * y + .22f, .079f}, concrete, .008f);
        if (garage) {
            auto wingSite = site.local(carriage_frame());
            float floor = .054f, width = 2 * wing - 1.04f;
            Openings door{{Opening::Kind::Void, Rect2D::at(0, floor, width, 2.48f)}}, flank;
            elevation(wingSite, carriage, WallSide::Right, seed.child("carriage"), floor, door);
            carriage_door(wall_frame(wingSite, carriage, WallSide::Right).offset(0, floor, 0), width, 2.48f);
            bank(flank, 0, sill + .95f, 1.43f, 1.14f, 2);
            elevation(wingSite, carriage, WallSide::Front, seed.child("flank"), sill, flank);
            elevation(wingSite, carriage, WallSide::Rear, seed.child("return"), sill, {});
            for (float s : {-1.f, 1.f})
                base.box({gx + s * (wing + .03f), y + wingDepth / 2 - .02f, sill - .043f}, {.17f, wingDepth - .06f, .079f}, concrete, .008f);
        }
        if (wainscot) stonework();
    }

    // Glazed fir door between two sidelights.
    void entrance(Openings& holes) const {
        holes.push_back(door_opening(-doorX, sill, {.width = .98f, .height = 2.2f, .leaf = DoorLeaf::Glazed, .material = stain}));
        for (float s : {-1.f, 1.f})
            holes.push_back(window_opening(-doorX + s * .72f, sill + .84f, {.width = .26f, .height = 1.36f, .sash = Sash::Fixed, .columns = 1, .rows = 4}));
    }
    void entry(Frame f) const {
        auto a = f.as(kit.parts.door);
        for (float s : {-1.f, 1.f}) {
            a.box({s * .72f, .36f, .01f}, {.26f, .72f, .05f}, green, .004f);
            a.box({s * .72f, .36f, .035f}, {.17f, .56f, .02f}, green, .006f);
        }
        // Dentil shelf over the lock rail, and a forged pull.
        a.box({0, 1.06f, -.045f}, {.76f, .1f, .05f}, stain, .004f);
        a.box({0, 1.12f, -.015f}, {.86f, .045f, .1f}, stain, .005f);
        for (int i = -2; i <= 2; ++i) a.box({i * .18f, 1.075f, -.012f}, {.044f, .06f, .06f}, stain, .004f);
        lantern(f.as(kit.parts.trim).offset(-1.13f, 1.8f, .02f));
    }

    // Mission lantern on a bracket arm, in the frame of its wall.
    void lantern(Frame f) const {
        f.box({}, {.128f, .246f, .05f}, green, .01f);
        f.rod({0, .09f, 0}, {0, .09f, .16f}, .016f, bronze);
        auto b = f.offset(0, -.075f, .14f);
        b.box({0, .13f, 0}, {.06f, .05f, .06f}, bronze, .004f);
        const Vec2 cap[]{{.162f, .094f}, {.043f, .161f}, {0, .162f}};
        b.local(Mat4::from_basis(X, Z * -1, Y, {})).lathe(cap, bronze, 4);
        b.box({0, -.038f, 0}, {.148f, .27f, .148f}, parchment, .009f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) b.box({s * .077f, -.041f, t * .077f}, {.014f, .283f, .014f}, bronze);
        for (float v : {-.185f, -.079f, .09f}) b.box({0, v, 0}, {.188f, .023f, .188f}, bronze, .003f);
    }

    // Four stacked sections of raised panels under a row of divided lights.
    void carriage_door(Frame f, float w, float h) const {
        auto t = f.as(kit.parts.trim), a = f.as(overhead);
        for (float s : {-1.f, 1.f}) {
            t.box({s * (w / 2 + .055f), h / 2, .02f}, {.132f, h, .07f}, cream, .004f);
            t.box({s * (w / 2 - .012f), h / 2, -.1f}, {.042f, h, .22f}, cream, .002f);
        }
        t.box({0, h - .01f, -.1f}, {w, .038f, .22f}, cream);
        t.box({0, h + .065f, .03f}, {w + .273f, .133f, .09f}, cream, .005f);
        t.box({0, h + .14f, .05f}, {w + .335f, .034f, .14f}, cream, .004f);
        a.as(kit.parts.interior).box({0, h / 2, -.5f}, {w + .5f, h + .4f, .03f}, dark);
        float step = h / 4, dx = w / 4;
        for (int j = 0; j < 4; ++j) {
            auto section = a.offset(0, (j + .5f) * step, -.115f);
            for (float s : {-1.f, 1.f}) section.box({0, s * (step - .093f) / 2, 0}, {w - .041f, .088f, .082f}, stain, .004f);
            for (int i = 0; i < 4; ++i) {
                auto bay = section.offset((i - 1.5f) * dx, 0, 0);
                float bw = dx - .15f, bh = step - .165f;
                for (float s : {-1.f, 1.f}) bay.box({s * (dx - .081f) / 2, 0, 0}, {.079f, step - .174f, .081f}, stain, .003f);
                if (j < 3) {
                    bay.box({0, 0, -.02f}, {bw + .01f, bh + .01f, .05f}, stain, .002f, .1f * (i % 2));
                    bay.box({0, 0, .012f}, {bw - .06f, bh - .06f, .024f}, stain, .009f);
                    continue;
                }
                for (int k = 0; k < 3; ++k) bay.as(kit.parts.glass).offset((k - 1) * bw / 3, 0, -.01f).pane(bw / 3, bh, kit.mat.glass);
                for (int k = 1; k < 3; ++k) bay.box({(k / 3.f - .5f) * bw, 0, 0}, {.024f, bh, .041f}, stain, .003f);
            }
        }
        for (float s : {-1.f, 1.f}) {
            lantern(f.as(kit.parts.trim).offset(s * (w / 2 + .3f), 2.04f, .03f));
            a.rod({s * .073f, .847f, -.05f}, {s * .073f, 1.09f, -.05f}, .018f, green);
            for (float v : {.192f, h - step - .07f}) {
                a.box({s * (w / 2 - .239f), v, -.063f}, {.398f, .049f, .023f}, green, .006f);
                for (int j = 0; j < 3; ++j) {
                    float u = s * (w / 2 - .078f - .146f * j);
                    a.rod({u, v, -.06f}, {u, v, -.043f}, .012f, bronze, 6);
                }
            }
        }
    }

    // --- Stone ---

    // Split ledgestone with broken corners, rather than uniformly scaled boulders.
    void quarry() {
        const M finishes[]{paint(B::SierraGranite, "river_stone", {.144f, .119f, .09f}, .168f, .7f),
                           paint(B::SierraGranite, "sandstone", {.225f, .108f, .062f}, .243f, .83f),
                           paint(B::SierraGranite, "buff_granite", {.261f, .244f, .222f}, .281f, .86f)};
        for (int i = 0; i < int(rocks.size()); ++i) {
            Prototype stone;
            stone.name = "Split ledgestone";
            auto block = geom_ops::make_beveled_box({.5f, .5f, .5f}, .084f, finishes[i % 3], kit.parts.foundation);
            Vec3 phase = Rng(seed.child("quarry", i)).unit_sphere() * 16;
            for (auto& q : block.positions) {
                Vec3 n = phase + q * 2.78f;
                q += Vec3{gradient_noise(n), gradient_noise(n + Y) * 2.7f, gradient_noise(n + Z)} * .107f;
            }
            geom_ops::compute_normals(block);
            stone.meshes.push_back(std::move(block));
            rocks[i] = kit.repeat(std::move(stone));
        }
    }
    // Random ashlar on the plane y = 0 of a frame whose Y points outward.
    void ledge(Frame a, Seed key, float width, float height, int rows) {
        float dz = height / rows;
        a.box({0, .018f, height / 2}, {width, .065f, height}, mortar);
        for (int j = 0; j < rows; ++j) {
            Rng r(key.child("course", j));
            float u = -width / 2;
            while (u < width / 2 - .01f) {
                float rest = width / 2 - u, w = r.range(.19f, .457f);
                if (rest - w < .16f) w = rest;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.54f, 1.21f));
                st.moisture = env.moisture * .48f * (1 - float(j) / rows);
                float depth = r.range(.084f, .128f), roll = r.range(-.027f, .027f);
                kit.asset.instances[rocks[r.range_int(0, 5)]].add(
                    a.xf * at(u + w / 2, .026f, (j + .5f) * dz) * Mat4::rotation_y(roll) * Mat4::scale({w - .009f, depth, dz - .007f}), st);
                u += w;
            }
        }
    }
    void stonework() {
        auto a = kit.group("Ledgestone wainscot", kit.parts.foundation);
        float h = sill - .07f;
        int rows = std::max(2, int(std::lround(h / .118f)));
        ledge(a.local(at(0, -y, 0) * Mat4::rotation_z(kPi)), seed.child("rear stone"), 2 * x, h, rows);
        for (float s : {-1.f, 1.f}) {
            ledge(a.local(at(s * x, 0, 0) * Mat4::rotation_z(-s * kHalfPi)), seed.child("end stone", s > 0), 2 * y, h, rows);
            if (garage)
                ledge(a.local(at(gx + s * wing, y + wingDepth / 2, 0) * Mat4::rotation_z(-s * kHalfPi)), seed.child("wing stone", s > 0), wingDepth, h, rows);
            // The veranda deck covers the front where there is one.
            float from = s < 0 && garage ? gx + wing : s * x, to = doorX + s * 1.06f;
            if (p.porch_depth <= 0 && std::abs(to - from) > .2f)
                ledge(a.offset((from + to) / 2, y, 0), seed.child("front stone", s > 0), std::abs(to - from), h, rows);
        }
    }

    // --- Roofs ---

    Mat4 carriage_frame() const { return at(gx, y + wingDepth / 2, 0) * Mat4::rotation_z(kHalfPi); }

    // Rafter tails under a level eave, between two abscissas of the wall frame.
    void tails(Frame site, const RoofSpec& s, WallSide side, float lo, float hi) const {
        if (s.type == RoofType::Parapet || s.type == RoofType::Arched || s.overhang < .1f || hi - lo < .1f) return;
        auto f = wall_frame(site, s, side).as(kit.parts.frame);
        auto z = roof_surface(s).z;
        float tip = z(0, s.depth / 2 + s.overhang) - .01f;
        int n = std::max(1, int(std::lround((hi - lo) / .486f)));
        for (int i = 0; i < n; ++i) {
            float u = lerpf(lo, hi, (i + .5f) / n);
            f.beam({u, s.eave_z - .17f, -.03f}, {u, tip - .17f, s.overhang - .045f}, .092f, .2f, green, Y, .005f);
            f.box({u, tip - .285f, s.overhang - .19f}, {.099f, .05f, .27f}, green, .004f);
        }
    }

    // From a gutter outlet back to the wall and down to a splash block. `wall` has its origin at grade.
    void downspout(Frame wall, float u, float z, float reach) const {
        auto a = wall.as(kit.parts.drainage);
        const Vec3 path[]{{u, z - .08f, reach + .06f}, {u, z - .2f, reach + .055f}, {u, z - .3f, reach - .02f}, {u, z - .5f, .17f},
                          {u, z - .6f, .15f}, {u, z - .8f, .147f}, {u, 1.4f, .147f}, {u, .42f, .147f}, {u, .28f, .16f}, {u, .15f, .4f}};
        a.pipe(path, .044f, bronze, 14);
        for (float h : {.45f, 1.57f, z - .85f}) {
            a.rod({u, h, .147f}, {u, h + .038f, .147f}, .05f, lead, 14);
            a.box({u, h + .019f, .075f}, {.141f, .038f, .15f}, bronze, .003f);
        }
        a.as(kit.parts.foundation).box({u, .02f, .6f}, {.339f, .081f, .69f}, concrete, .015f);
    }

    // Carry both slopes of the wing back over the main roof, up to the line where that roof rises above them.
    void saddle() {
        auto deck = kit.group("Valley roofing", kit.parts.roof);
        float half = wing + carriage.overhang, start = y + over, stretch = std::sqrt(1 + slope * slope);
        float low = carriage.eave_z - carriage.overhang * slope, rise = roof_surface(carriage).z(0, 0) - carriage.ridge_z;
        for (float s : {-1.f, 1.f}) {
            auto f = deck.slope({gx + s * half, start, low}, X * s, slope);
            // Distance back from the main eave at `d` metres in from the wing eave.
            auto meet = [&](float d) {
                float before = 0;
                for (float t = 0; t < start; t += .05f) {
                    float gap = low + d * slope + rise - top.z(gx + s * (half - d), start - t);
                    if (gap <= .001f) return t > 0 ? t - .05f * (1 - before / std::max(1e-5f, before - gap)) : 0;
                    before = gap;
                }
                return start;
            };
            // The surface frame points along +Y on the right slope and -Y on the left.
            auto place = [&](float t, float d) { return Vec2{-s * t, d * stretch}; };
            constexpr int strips = 24;
            WallArea area;
            Vec2 a{meet(0), 0};
            for (int i = 1, first = 0; i <= strips; ++i) {
                Vec2 b{meet(half * i / strips), half * i / strips};
                // Extend the strip while the valley stays straight.
                if (i < strips) {
                    float next = meet(half * (i + 1) / strips), run = (b.x - a.x) / (i - first);
                    if (std::abs(next - b.x - run) < .004f) continue;
                }
                Polygon2D q{place(0, a.y), place(a.x, a.y), place(b.x, b.y), place(0, b.y)};
                sort_polygon_ccw(q);
                if (std::abs(polygon_area(q)) > 1e-4f) area.pieces.push_back(q);
                Vec2 lo = place(a.x, a.y), hi = place(b.x, b.y);
                f.beam({lo.x, lo.y, rise + .006f}, {hi.x, hi.y, rise + .006f}, .24f, .014f, lead, Z);
                a = b;
                first = i;
            }
            M mat = kit.mat.roof;
            add_cladding(kit, f, area, seed.child("saddle", s > 0), roof.covering, mat);
            float crest = meet(half), butt = .19f;
            for (int i = 0; i * butt < crest; ++i) {
                float tone = .4f * gradient_noise(kit.phase + X * (i * 3.7f));
                f.box({-s * (i + .5f) * butt, half * stretch - .07f, rise + .02f}, {butt + .01f, .15f, .012f}, mat, .002f, tone);
            }
            if (env.snow_load < .02f) continue;
            Rect2D r = area.bounds();
            for (float u = r.lo.x; u < r.hi.x; u += .15f)
                for (float v = r.lo.y; v < r.hi.y; v += .15f)
                    f.panel(area, rect_polygon({{u, v}, {u + .15f, v + .15f}}), [&](Vec2 q) {
                        float drift = .5f + .35f * gradient_noise(f.xf.transform_point({q.x, q.y, 0}) * 1.1f);
                        return rise + .012f + .3f * env.snow_load * drift;
                    }, kit.mat.snow);
        }
    }

    void shed_dormer() {
        float inset = .22f, front = y - inset, base = top.z(0, front), crown = roof.ridge_z;
        float back = .7f; // the covering ends short of the ridge, already below the main slope
        float height = std::min(1.76f, .8f * (crown - base)), half = std::min(2.04f, .31f * span);
        RoofSpec s = roof;
        s.rake = .37f;
        // On a hipped roof the front slope narrows toward the ridge, and both cheeks have to land on it.
        float reach = roof.type == RoofType::Hip ? x - y + back - s.rake - .08f : x;
        half = std::min(half, reach);
        if (height < 1.1f || half < 1) return;
        float mid = clampf(center, half - reach, reach - half);
        s.type = RoofType::Shed;
        s.width = 2 * half;
        s.depth = front - back;
        s.eave_z = base + height;
        s.ridge_z = std::max(s.eave_z + .1f, top.z(0, back) + .02f);
        s.overhang = .438f;
        auto site = kit.group("Shed dormer", kit.parts.wall).offset(mid, (front + back) / 2, 0);
        // The rooms behind are shallow because the main slope climbs through them.
        Openings holes;
        bank(holes, 0, base + .3f, 2 * half - .6f, height - .62f, half < 1.6f ? 3 : 4, false);
        for (auto& o : holes) o.window.room = .2f;
        const WallSpec shakes{.material = cedar, .covering = Covering::Shake, .corner_board = .11f};
        for (auto side : {WallSide::Front, WallSide::Left, WallSide::Right}) {
            auto f = wall_frame(site, s, side);
            bool face = side == WallSide::Front;
            add_wall(kit, f, seed.child("dormer", int(side)), roof_wall_area(s, side, base - .05f), shakes, face ? holes : Openings{});
            if (face) {
                muntins(f, holes);
                f.box({0, base + .02f, .03f}, {2 * half + .1f, .05f, .12f}, lead, .003f);
            }
        }
        // Step flashing where the cheeks meet the main slope.
        for (float k : {-1.f, 1.f})
            for (float v = front; v > back + .3f; v -= .2f)
                site.as(kit.parts.roof).box({k * (half + .06f), v - (front + back) / 2, top.z(0, v) + .03f}, {.12f, .19f, .12f}, lead, .003f);
        auto cap = site.as(kit.parts.roof);
        add_roof_envelope(kit, cap, s, seed.child("dormer_roof"));
        tails(site, s, WallSide::Front, -half - .3f, half + .3f);
    }

    void roofs() {
        auto site = kit.group("Main roof", kit.parts.roof);
        add_roof_envelope(kit, site, roof, seed.child("roof"));
        auto timbers = kit.group("Rafter tails", kit.parts.frame);
        float end = x + (roof.type == RoofType::Hip || roof.type == RoofType::Mansard || roof.type == RoofType::Flat ? 0 : .6f);
        // Seen from the street, u runs against world X.
        tails(timbers, roof, WallSide::Front, -end, garage && valley ? -(gx + wing + .1f) : end);
        if (roof.type != RoofType::Shed) tails(timbers, roof, WallSide::Rear, -end, end);
        bool drained = roof.type != RoofType::Parapet;
        for (float s : {-1.f, 1.f}) {
            if (drained && roof.type != RoofType::Shed) downspout(wall_frame(site, roof, WallSide::Rear), s * (x - .2f), eave, over);
            if (drained && p.porch_depth <= 0 && (s < 0 || !garage)) downspout(wall_frame(site, roof, WallSide::Front), s * (x - .2f), eave, over);
        }
        if (garage) {
            // The covering starts where the main eave ends, or at the wall when that eave passes above it.
            RoofSpec s = carriage;
            float reach = level(s.type) ? s.type == RoofType::Flat ? s.overhang : 0 : s.rake, back = (valley ? over : 0) + reach;
            s.width = wingDepth - back;
            auto wingSite = kit.group("Carriage roof", kit.parts.roof).local(carriage_frame());
            add_roof_envelope(kit, wingSite.offset(back / 2, 0, 0), s, seed.child("carriage_roof"));
            float low = roof_surface(carriage).z(0, wing + carriage.overhang) - .01f, half = wingDepth / 2;
            tails(wingSite, carriage, WallSide::Front, -half - .3f, half - back + reach);
            tails(wingSite, carriage, WallSide::Rear, -half + back - reach, half + .3f);
            if (s.type != RoofType::Parapet) {
                downspout(wall_frame(wingSite, carriage, WallSide::Front), -half + .22f, low, carriage.overhang);
                if (s.type != RoofType::Flat) downspout(wall_frame(wingSite, carriage, WallSide::Rear), half - .22f, low, carriage.overhang);
            }
            if (valley) saddle();
        }
        bool half_storey = storeys == 1 && p.stories > 1.25f;
        if (half_storey && (gabled(roof.type) || roof.type == RoofType::Hip)) shed_dormer();
        fixtures();
    }

    void fixtures() {
        float cx = .684f * x, cy = -.22f * y, foot = top.z(cx, cy);
        auto flues = kit.group("Chimney and vents", kit.parts.chimney);
        if (stack) {
            auto shaft = flues.offset(cx, cy, foot);
            add_masonry_chimney(kit, shaft, seed.child("clinker"), {.94f, .7f}, p.ridge_height - foot + .85f, 2);
            // Flashing sheared to the roof slope
            Vec3 n = top.n(cx, cy);
            auto skirt = shaft.local(Mat4::from_basis(X - Z * (n.x / n.z), Y - Z * (n.y / n.z), Z, {}));
            skirt.box({0, 0, .02f}, {1.2f, .96f, .03f}, lead, .003f);
            skirt.box({0, 0, .06f}, {.985f, .745f, .3f}, lead, .004f);
        }
        for (float u : {-.73f, -.48f}) {
            auto vent = flues.offset(u * x, -.13f * y, top.z(u * x, -.13f * y));
            const Vec2 boot[]{{.24f, -.02f}, {.22f, .02f}, {.12f, .09f}, {.102f, .11f}, {.102f, .28f}, {.171f, .28f}, {.082f, .37f}, {0, .372f}};
            vent.lathe(boot, lead, 18);
        }
        // Loose items and equipment stay on the garden slope, clear of the stack, the vents and the dormer.
        auto garden = top;
        garden.bounds = {{-x + .1f, -y}, {cx - .85f, -.13f * y - .3f}};
        auto count = scatter_roof_clutter(kit, kit.group("Roof attachments", kit.parts.roof), garden, seed.child("clutter"));
        if (count.hvac_units == 0 && Rng(seed.child("condenser")).chance(p.roof_hvac)) {
            // A pitched roof cannot carry the condenser, so it stands on a pad behind the house.
            auto pad = kit.group("Condenser pad", kit.parts.hvac).local(at(.32f * x, -y - .68f, 0) * Mat4::rotation_z(kPi));
            pad.box({0, 0, -.06f}, {1.2f, .72f, .24f}, concrete, .012f);
            add_mini_split(kit, pad.offset(0, 0, .16f), seed.child("condenser"));
        }
    }

    // --- Veranda ---

    void veranda() {
        float deck = p.porch_depth > 0 ? p.porch_depth : .613f, z = sill - .031f;
        auto landing = kit.group("Veranda", portico).offset(doorX, y, 0);
        int risers = std::max(1, int(std::ceil(z / .18f)) - 1);
        for (int i = 0; i < risers; ++i) {
            float h = z * (risers - i) / (risers + 1);
            landing.box({0, deck + .166f + .331f * i, h / 2 - .11f}, {1.94f + i * .104f, .34f, h + .22f}, concrete, .011f);
            landing.box({0, deck + .183f + .331f * i, h - .018f}, {2.01f + i * .104f, .364f, .052f}, kit.mat.timber, .007f);
        }
        if (p.porch_depth <= 0) {
            landing.box({0, deck / 2, z / 2 - .12f}, {2.12f, deck, z + .24f}, concrete, .009f);
            return;
        }
        auto a = landing.offset(-doorX, 0, 0);
        a.box({center, deck / 2, z - .42f}, {span - .37f, deck, .71f}, concrete, .01f);
        a.box({center, deck, z - .144f}, {span - .342f, .089f, .193f}, green, .004f);
        int boards = int(std::lround(deck / .13f));
        for (int i = 0; i < boards; ++i) {
            Rng r(seed.child("floorboard", i));
            float v = (i + .5f) * deck / boards;
            a.box({center, v, z - .033f}, {span - .293f, deck / boards - .003f, .068f}, cedar, .004f, r.range(-.52f, .56f));
            for (float u = left + .28f; u < right - .22f; u += .602f) a.rod({u, v, z}, {u, v, z + .003f}, .0045f, green, 6);
        }

        // A lower pitch springs from under the main eave.
        RoofSpec s = roof;
        s.type = RoofType::Shed;
        s.rake = .28f;
        s.overhang = .62f;
        s.width = span - 2 * s.rake;
        s.depth = deck - .1f;
        float outer = s.depth + s.overhang, room = eave - .13f, low = std::min(sill + 2.69f, room - .06f * (outer - over));
        float pitch = clampf((room - low) / (outer - over), .05f, storeys > 1 ? .18f : .231f);
        s.eave_z = low + s.overhang * pitch;
        s.ridge_z = s.eave_z + s.depth * pitch;
        auto canopy = kit.group("Veranda roof", kit.parts.roof).offset(center, y + s.depth / 2, 0);
        add_roof_envelope(kit, canopy, s, seed.child("canopy"));
        tails(canopy, s, WallSide::Front, -span / 2 + .1f, span / 2 - .1f);

        float beam = low - .266f, postY = deck - .216f, soffit = beam + .175f;
        int slats = int(deck / .105f);
        for (int i = 0; i < slats; ++i)
            a.box({center, (i + .5f) * .105f, soffit}, {span - .58f, .103f, .034f}, cedar, .002f, std::sin(i * 47.f) * .28f);
        a.box({center, postY, beam + .08f}, {span - .46f, .249f, .295f}, cream, .006f);
        a.box({center, postY + .042f, beam + .194f}, {span - .33f, .275f, .066f}, green, .004f);
        a.box({center, postY + .067f, beam - .055f}, {span - .372f, .161f, .056f}, cream, .004f);
        for (float u : {left + .46f, right - .46f}) a.box({u, postY / 2, beam + .108f}, {.22f, postY, .26f}, cream, .005f);

        std::vector<float> posts{left + .47f, doorX + 1.159f, right - .47f};
        if (!garage) posts.insert(posts.begin() + 1, doorX - 1.159f);
        for (size_t i = 0; i < posts.size(); ++i) {
            pier(a.offset(posts[i], postY, 0), seed.child("pedestal", i), z + .74f, beam - .038f);
            if (i == 0 || std::abs((posts[i] + posts[i - 1]) / 2 - doorX) < .23f) continue;
            float width = posts[i] - posts[i - 1] - .546f;
            auto rail = a.offset((posts[i] + posts[i - 1]) / 2, postY, z);
            for (float h : {.152f, .636f}) rail.box({0, 0, h}, {width, .113f, .081f}, cream, .004f);
            rail.box({0, 0, .692f}, {width, .164f, .045f}, green, .006f);
            int n = int(width / .136f);
            for (int j = 0; j < n; ++j) rail.box({width * ((j + .5f) / n - .5f), 0, .394f}, {.051f, .057f, .451f}, cream, .003f);
        }
        auto mat = landing.offset(0, .398f, z + .014f);
        mat.box({}, {.924f, .561f, .023f}, green, .007f);
        for (int j = -11; j <= 11; ++j) mat.box({0, j * .021f, .016f}, {.858f, .02f, .009f}, litter);
        downspout(a.offset(0, postY + .12f, 0).facing({}, Y), -(right - .21f), low, outer - postY - .12f);
    }

    // Tapered box column on a ledgestone pedestal.
    void pier(Frame b, Seed key, float cap, float head) {
        b.box({0, 0, cap / 2 - .1f}, {.515f, .515f, cap + .2f}, mortar);
        for (int k = 0; k < 4; ++k)
            ledge(b.as(kit.parts.foundation).local(Mat4::rotation_z(k * kHalfPi)).offset(0, .241f, 0), key.child(k), .578f, cap - .02f, int(std::lround(cap / .137f)));
        b.box({0, 0, cap + .02f}, {.723f, .723f, .101f}, concrete, .013f);
        b.box({0, 0, cap + .1f}, {.554f, .554f, .069f}, green, .005f);
        b.box({0, 0, cap + .15f}, {.487f, .487f, .053f}, cream, .006f);
        float foot = cap + .16f, tip = head - .14f, half = (tip - foot) / 2;
        auto post = geom_ops::make_beveled_box({.221f, .221f, half}, .007f, cream, portico);
        for (auto& q : post.positions) {
            float taper = lerpf(1, .58f, (q.z + half) / (2 * half));
            q.x *= taper;
            q.y *= taper;
        }
        geom_ops::compute_normals(post);
        b.offset(0, 0, foot + half).add(post);
        b.box({0, 0, head - .15f}, {.328f, .328f, .052f}, cream, .006f);
        b.box({0, 0, head - .1f}, {.386f, .386f, .054f}, green, .005f);
        b.box({0, 0, head - .04f}, {.47f, .47f, .081f}, cream, .005f);
    }

    // --- Garden ---

    uint32_t sprig(Seed key, bool bloom) const {
        const M flower = paint(B::DryGrass, "salmon_florets", {.75f, .095f, .063f}, .62f, .68f);
        Prototype t;
        t.name = bloom ? "Azalea flowers" : "Evergreen spray";
        auto& twig = t.curves.emplace_back();
        twig.part = shrub;
        twig.material = kit.mat.timber;
        twig.type = CurveSet::CurveType::RoundBSpline;
        Frame f{t.meshes.emplace_back(), shrub};
        for (int j = 0; j < 5; ++j) {
            Rng r(key.child("bud", j));
            Vec3 start = Z * (j * .019f), tip = radial(j * 2.4f) * (j ? .107f : 0.f) + Z * r.range(.157f, .24f);
            twig.add_strand({{}, start + Z * .017f, lerp(start, tip, .52f), tip}, {.004f, .003f, .002f, .0008f});
            for (int k = 0; k < 15; ++k) {
                float wide = r.range(.011f, .021f), len = r.range(.048f, .082f), lift = r.range(-.026f, .052f), tint = r.range(-.89f, .37f);
                M leaf = r.chance(.45f) ? mat_id(B::PonderosaNeedleLive) : turf;
                Vec3 root = lerp(start, tip, .19f + k * .056f), dir = radial(k * 2.4f + j), half = cross(dir, Z) * wide;
                Vec3 end = root + dir * len + Z * lift, rib = lerp(root, end, .54f) + Z * .016f;
                // Two folded halves per blade
                for (float s : {-1.f, 1.f})
                    f.poly({root, lerp(root, rib, .77f) + half * s - Z * .006f, lerp(rib, end, .38f) + half * s - Z * .007f, end}, leaf, tint + k * .032f);
            }
            if (!bloom || j % 2) continue;
            for (int i = 0; i < 6; ++i) {
                Vec3 d = radial(i * kPi / 3) * .032f, v = cross(Z, d) * .45f;
                f.poly({tip, tip + d * .59f - v + Z * .015f, tip + d + Z * .011f, tip + d * .59f + v + Z * .015f}, flower, r.range(-.2f, .67f));
            }
            f.rod(tip, tip + Z * .019f, .005f, brass, 5);
        }
        return kit.asset.add_prototype(std::move(t));
    }
    Prototype bush(Seed key, uint32_t leaf, uint32_t flowers, bool flowering) const {
        Prototype t;
        t.name = flowering ? "Azalea" : "Evergreen";
        auto& stems = t.curves.emplace_back();
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.part = shrub;
        stems.material = kit.mat.timber;
        t.sub_instances = {{leaf, {}, {}}, {flowers, {}, {}}};
        for (int i = 0; i < 147; ++i) {
            Rng r(key.child("shoot", i));
            float h = r.range(-.46f, 1), reach = r.range(.158f, .434f), tone = r.range(.56f, 1.24f);
            Vec3 dir = radial(i * 2.4f) * std::sqrt(1 - h * h) + Z * h, tip = Z * .347f + dir * reach;
            stems.add_strand({-Z * .021f, Z * .176f, tip * .71f, tip}, {.011f, .007f, .003f, .0019f});
            auto f = Basis::from_normal(dir + Z * .48f);
            InstanceState st;
            st.tint_scale = Vec3(tone) * (.81f + .22f * h);
            st.instance_id = uint32_t(key.child("shoot", i).value);
            bool bud = flowering && r.chance(.32f) && h > .02f && env.season > .21f && env.season < .72f && env.snow_load < .1f;
            t.sub_instances[bud].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, tip) * Mat4::scale(r.range(.73f, 1.16f)), st);
        }
        return t;
    }
    Prototype tuft(Seed key, bool lawn) const {
        Prototype t;
        t.name = lawn ? "Mown fescue" : "Sedge";
        t.curves.resize(2);
        for (int j = 0; j < 2; ++j) {
            t.curves[j].part = kit.parts.grass;
            t.curves[j].material = j ? mat_id(B::DryGrass) : turf;
        }
        for (int i = 0; i < (lawn ? 159 : 123); ++i) {
            Rng r(key.child("blade", i));
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * (lawn ? .206f : .073f) - Z * .011f;
            float h = lawn ? r.range(.047f, .106f) : r.range(.146f, .413f), lean = r.range(.19f, .87f), w = r.range(.0013f, .0031f);
            Vec3 bow = (radial(i * 2.4f) + X * .21f) * h * lean;
            bool dry = r.chance(lawn ? .064f : .18f);
            float droop = r.range(.63f, 1.09f);
            t.curves[dry].add_strand({root, root + Z * h * .58f + bow * .18f, root + Z * h * .87f + bow * .68f, root + Z * h * droop + bow},
                                     {w, .96f * w, .64f * w, .00012f}, r.range(-.87f, .81f));
        }
        return t;
    }
    // Multi-stem trees frame the ends of the foundation bed. Their laterals carry the same sprays as the shrubs.
    void serviceberry(Seed key, Vec3 origin, float scale, uint32_t foliage) {
        CurveSet stems;
        stems.name = "Serviceberry stems";
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = mat_id(B::PonderosaBarkOuter);
        stems.part = shrub;
        InstanceGroup shoots{foliage, {}, {}};
        auto point = [&](Vec3 q) { return origin + q * scale; };
        float side = origin.x < 0 ? -1.f : 1.f; // leaders grow into the opening beyond the eaves
        for (int i = 0; i < 7; ++i) {
            Seed trunk = key.child("stem", i);
            Rng r(trunk);
            float h = r.range(2.65f, 4.5f), elbow = r.range(.29f, .78f), spread = r.range(.62f, 1.23f);
            Vec3 axis = radial(i * 2.4f), start = axis * .13f, middle = axis * elbow + Z * (h * .37f), crown = axis * spread + Z * h;
            crown.x = side * std::max(.22f, side * crown.x + .58f);
            stems.add_strand({point(start - Z * .18f), point(start + Z * .39f), point(middle), point(crown)},
                             {.063f * scale, .057f * scale, .036f * scale, .009f * scale});
            for (int j = 0; j < 14; ++j) {
                Seed branch = trunk.child("branch", j);
                Rng b(branch);
                float t = (j + b.uniform()) / 14, out = b.range(.38f, .99f), up = b.range(.18f, .56f);
                Vec3 fork = lerp(middle, crown, t), dir = radial(j * 2.4f + i), end = fork + dir * out * (1 - .57f * t) + Z * up;
                end.x = side * std::max(-.13f, side * end.x);
                Vec3 bend = lerp(fork, end, .52f) - Z * .093f;
                stems.add_strand({point(fork), point(bend), point(end)}, {.017f * scale, .011f * scale, .003f});
                for (int k = 0; k < 12; ++k) {
                    Rng bud(branch.child("leaf", k));
                    float along = bud.range(.09f, 1.04f), rise = bud.range(-.2f, 1.38f), tone = bud.range(.58f, 1.34f), size = bud.range(.97f, 1.64f);
                    if (bud.uniform() <= env.burn_severity * .93f) continue;
                    Basis e = Basis::from_normal(normalize(dir * .41f + radial(k * 2.4f) + Z * rise));
                    InstanceState st;
                    st.tint_scale = Vec3{.81f, 1.25f, .69f} * tone;
                    shoots.add(Mat4::from_basis(e.tangent, e.bitangent, e.normal, point(lerp(bend, end, along))) * Mat4::scale(scale * size), st);
                }
            }
        }
        kit.asset.curves.push_back(std::move(stems));
        kit.asset.instances.push_back(std::move(shoots));
    }

    void garden() {
        auto& groups = kit.asset.instances;
        auto path = kit.group("Drive and walks", paving);
        float front = y + (p.porch_depth > 0 ? p.porch_depth : .613f), far = y + lerpf(5.2f, 8.55f, yard), pavement = x + 1.57f;
        float margin = lerpf(1.2f, 5.5f, yard);
        auto slabs = [&](float u, float v, float width, int cols, int rows) {
            float dy = (far - v) / rows, dx = width / cols;
            path.box({u, (v + far) / 2, -.04f}, {width - .04f, far - v - .03f, .152f}, dark);
            for (int j = 0; j < rows; ++j)
                for (int i = 0; i < cols; ++i) {
                    Rng r(seed.child("slab", j).child(i));
                    path.box({u + (i + .5f - cols * .5f) * dx, v + (j + .5f) * dy, -.062f}, {dx - .015f, dy - .015f, .234f}, drive, .006f, r.range(-.29f, .26f));
                }
        };
        slabs(doorX, front + .656f, 1.538f, 1, 5);
        if (garage) slabs(gx, y + wingDepth, 2 * wing - .331f, 2, 3);
        int scores = int(std::ceil(pavement * 2 / 1.57f));
        for (int i = 0; i < scores; ++i)
            path.box({pavement * ((2 * i + 1.f) / scores - 1), far + .642f, -.062f}, {2 * pavement / scores - .009f, 1.276f, .234f}, drive, .005f,
                     .177f * std::sin(i * 45.f));

        uint32_t leaves = sprig(seed.child("leaves"), false), blossoms = sprig(seed.child("florets"), true);
        if (yard > .4f) {
            serviceberry(seed.child("east_tree"), {x + 1.64f, -y + .75f, 0}, 1.07f, leaves);
            serviceberry(seed.child("west_tree"), {-x - 1.64f, y - .79f, 0}, 1.16f, leaves);
        }
        std::array<size_t, 4> plants;
        for (int i = 0; i < 4; ++i) plants[i] = kit.repeat(bush(seed.child("shrub", i), leaves, blossoms, i % 2));
        size_t sedge = kit.repeat(tuft(seed.child("sedge"), false)), lawn = kit.repeat(tuft(seed.child("lawn"), true));
        Prototype bits;
        bits.name = "Bark mulch";
        Frame f{bits.meshes.emplace_back(), mulch};
        for (int i = 0; i < 42; ++i) {
            Rng r(seed.child("bark", i));
            Vec2 d = r.disk() * .165f;
            float z = r.range(-.014f, .017f), yaw = r.uniform() * kPi, tip = r.range(-.48f, .48f), l = r.range(.034f, .116f), w = r.range(.015f, .044f);
            f.local(at(d.x, d.y, z) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip)).box({}, {l, w, .017f}, mat_id(B::PonderosaBarkFissure), 0, r.range(-1, 1));
        }
        size_t chips = kit.repeat(std::move(bits));

        auto beds = kit.group("Planting beds", mulch);
        auto bed = [&](Seed key, Mat4 xf, float length, float width, float size) {
            if (length < .27f) return;
            beds.local(xf).box({length / 2, width / 2, -.07f}, {length, width, .225f}, bark, .023f);
            for (int i = 0; i < int(length * width * 25); ++i) {
                Rng r(key.child("mulch", i));
                float u = r.range(0, length), v = r.range(.02f, width), yaw = r.uniform() * kPi, turn = r.uniform() * kTwoPi;
                groups[chips].add(xf * at(u, v, .044f) * Mat4::rotation_z(yaw));
                if (r.chance(.26f)) groups[sedge].add(xf * at(u, v, .04f) * Mat4::rotation_z(turn) * Mat4::scale(r.range(.38f, .99f)));
            }
            int n = std::max(1, int(length / (size * .875f)));
            for (int i = 0; i < n; ++i) {
                Rng r(key.child("plant", i));
                float scale = size * r.range(.75f, 1.14f), h = scale * r.range(.69f, 1.42f) * (1 - .76f * env.burn_severity), v = r.range(.41f, .64f) * width;
                float red = r.range(.42f, 1.08f), leaf = r.range(.93f, 1.48f), blue = r.range(.61f, 1.04f);
                InstanceState st;
                st.tint_scale = {red, leaf, blue};
                groups[plants[r.range_int(0, 3)]].add(xf * at((i + .5f) * length / n, v, .03f) * Mat4::rotation_z(i * 2.4f) * Mat4::scale({scale, scale, h}), st);
            }
        };
        for (int s : {-1, 1}) {
            float reach = s > 0 ? x - doorX - 1.02f : doorX - (garage ? gx + wing : -x) - 1.02f;
            bed(seed.child("entry_bed", s + 1), Mat4::from_basis(X * float(s), Y, Z, {doorX + s * 1.04f, front, 0}), reach, 1.21f, .888f);
            float length = 2 * y + (s < 0 && garage ? wingDepth : front - y + .38f);
            bed(seed.child("side_bed", s + 1), Mat4::from_basis(Y, X * float(s), Z, {s * x, -y, 0}), length, 1.34f, 1.17f);
        }
        bed(seed.child("rear_bed"), Mat4::from_basis(X, -Y, Z, {-x, -y, 0}), 2 * x, .94f, .777f);
        if (garage) bed(seed.child("wing_bed"), at(gx + wing - .091f, y + wingDepth, 0), doorX - gx - wing - .86f, 1.107f, .669f);

        for (int i = 0; i < 9; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.part = paving;
            auto stone = geom_ops::make_displaced_rock(seed.child("step", i), {.352f, .238f, .103f}, o);
            for (auto& q : stone.positions) q.z = std::min(q.z, .051f + .006f * gradient_noise(q * 24));
            geom_ops::compute_normals(stone);
            path.offset(x + 1.715f + .068f * std::sin(3.f * i), y + 2.31f - .575f * i, .01f).add(stone);
        }

        auto& hint = kit.asset.terrain_hint;
        for (int i = 0; i < int((2 * x + 2 * margin) * (far + 1.5f * margin + y) * 21); ++i) {
            Rng r(seed.child("sod", i));
            float u = r.range(-x - margin, x + margin), v = r.range(-y - .4f * margin, far + 1.4f + .88f * margin), yaw = r.uniform() * kTwoPi;
            float edge = std::min(x + margin - std::abs(u), far + 1.4f + .88f * margin - v), h = r.range(.68f, 1.19f);
            if (r.uniform() > smoothstep(0, .55f * margin, edge)) continue;
            bool built = v < front + 1.077f && std::abs(u) < x + 1.14f;
            bool walk = (v >= far - .067f && v <= far + 1.37f && std::abs(u) < pavement + .058f) || (v < far + .076f && std::abs(u - doorX) < .85f) ||
                        (std::abs(u - x - 1.71f) < .33f && v > y - 2.45f && v < y + 2.55f);
            bool parking = garage && v < far + .076f && (std::abs(u - gx) < wing - .09f || (v < y + wingDepth + 1.04f && u < doorX && u > -x - 1.26f));
            if (built || walk || parking) continue;
            InstanceState st;
            st.tint_scale = {.73f, 1.21f, .86f};
            groups[lawn].add(at(u, v, geom_ops::sample_terrain_height(u, v, hint, kit.asset.cutouts, seed) + .015f) * Mat4::rotation_z(yaw) *
                                 Mat4::scale({1.27f, 1.27f, h + .51f * gradient_noise({u, v, 0})}),
                             st);
        }
        if (p.porch_depth <= 0) return;
        for (float s : {-1.f, 1.f}) {
            auto pot = kit.group("Terracotta pot", portico).offset(doorX + s * .966f, y + .453f, sill - .03f);
            const Vec2 body[]{{0, 0}, {.152f, 0}, {.205f, .28f}, {.224f, .28f}, {.224f, .35f}, {.196f, .35f}, {.193f, .33f}};
            pot.lathe(body, kit.mat.clay, 32);
            pot.rod({0, 0, .31f}, {0, 0, .335f}, .198f, mat_id(B::DampSoil), 32);
            groups[plants[1]].add(pot.xf * at(0, 0, .33f) * Mat4::rotation_z(2.617f * s) * Mat4::scale(.43f));
        }
    }

    void build() {
        kit.materials.tune(drive, [](PhysicalMaterial& m) { m.bump_scale = 104; });
        auto& asset = kit.asset;
        Rect2D house{{-x, -y}, {x, y}}, wingPad{{-x, y}, {gx + wing, y + wingDepth}}, approach{{-x, y}, {x, y + std::max(garage ? wingDepth : 0.f, p.porch_depth + .7f)}};
        add_foundation_skirt(kit, house, sill - .06f, .9f, .01f);
        if (garage) add_foundation_skirt(kit, wingPad, .06f, .8f, .01f);
        if (yard > 0) approach.hi.y = y + lerpf(5.2f, 8.55f, yard) + 1.3f;
        add_flatten_cutout(asset, house, 0, yard > 0 ? 2.2f : .5f, yard > 0 ? 2.9f : 1.5f);
        add_flatten_cutout(asset, approach, 0, yard > 0 ? 2.1f : .5f, yard > 0 ? 2.9f : 1.5f);
        auto& t = asset.terrain_hint;
        t.relief_amplitude = 0;
        t.slope_deg = .63f;
        t.ground_material = mat_id(B::MossLichen);
        t.accent_material = mat_id(B::SierraSoil);
        t.patch_radius = 46;
        t.accent_radius = 14;
        t.grass_density = 2.6f;
        t.preferred_target_z = 2.81f;
        quarry();
        walls();
        roofs();
        veranda();
        if (yard > 0) {
            // The rim has to stay on the graded pad, since the open ground beyond it slopes.
            add_feathered_apron(kit, {{-x - .3f, -y - .3f}, {x + .3f, approach.hi.y + .3f}}, {.cover = ApronCover::Turf, .margin = 1.9f, .cell = .1f, .grass = 0});
            garden();
        }
        std::erase_if(asset.instances, [](auto& g) { return g.count() == 0; });
        dress_facade(kit, {.sheltered = p.porch_depth > 0, .front = y, .keep_clear = {{{-x - .3f, y}, {x + .3f, approach.hi.y}}}, .plain_front = false, .plain_sides = !garage});
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "suburban_craftsman";
    asset.category = "building";
    auto p = parameters(in);
    bool stack = Rng(seed.child("stack?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    // The carriage wing pushes the entrance to the far side of its eave.
    if (p.wing_ratio > .01f) p.native_door = 1 - (2 * clampf(.5f * p.wing_ratio * p.width, 1.85f, std::min(3.4f, .3f * p.width)) + 2.23f) / p.width;
    StructureKit kit(asset, p, seed, env);
    auto flag = [&](const char* key, float fallback) { return in.get_float(key, fallback) >= .5f; };
    Bungalow{.kit = kit, .stack = stack, .wainscot = flag("wainscot", 1), .shutters = flag("shutters", 0)}.build();
    return kit.finish(420 * p.width * p.depth * floors(p));
}
} // namespace

SIERRA_DEFINE_ASSET("suburban_craftsman", "building",
                    "Craftsman bungalow with a stone-pier veranda, divided lights, shed dormer and carriage wing", generate)
