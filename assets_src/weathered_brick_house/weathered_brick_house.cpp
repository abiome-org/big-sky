#include "sierra/structure_gen.hpp"

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr MaterialId litter = mat_id(B::PineDuffLitter), glass = mat_id(B::ArchitecturalGlass);
// Bond grid of the library masonry. Bricks stand `proud` of the sheathing plane.
constexpr float unit = .2032f, course = .0677f, proud = .0095f;
constexpr float entry = -.3375f, porchHalf = 1.8f;

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

StructureParams parameters(const AssetParams& in) {
    auto p = StructureParams::from_asset_params(
        in,
        {.width = 9, .depth = 6.75f, .stories = 1, .eave_height = 3.69f, .roof_pitch_deg = 32, .porch_depth = 2.12f,
         .foundation_height = .525f, .wall_material = "brick", .roof_material = "standing_seam",
         .trim_material = "dark_trim", .roof_chimney = 1},
        {.width = {7.3f, 16}, .depth = {5.4f, 12}, .stories = {1, 3}, .eave_height = {2.9f, 11}});
    // Round and fabric roofs have no counterpart on a rectangular brick shell.
    if (p.roof_type == RoofType::Conical) p.roof_type = RoofType::Hip;
    if (p.roof_type == RoofType::Tent) p.roof_type = RoofType::Gable;
    p.foundation_height = clampf(p.foundation_height, .2f, 1.4f);
    float headroom = p.foundation_height + 2.85f * std::round(p.stories) + .24f;
    if (p.eave_height < headroom) {
        p.ridge_height += headroom - p.eave_height;
        p.eave_height = headroom;
    }
    if (p.porch_depth > 0) p.porch_depth = clampf(p.porch_depth, 1.6f, 3.6f);
    // Both faces of a corner share one bond grid.
    for (float* side : {&p.width, &p.depth}) *side = unit * std::round(*side / unit) - 2 * proud;
    // Finishes of this house. Caller multipliers act on top of them.
    if (p.wall_material == "brick") p.wall_tint = p.wall_tint * Vec3{1.12f, .94f, .89f};
    if (p.roof_material == "standing_seam") p.roof_tint = p.roof_tint * Vec3{1.12f, 1.25f, 1.26f};
    if (p.trim_material == "dark_trim") p.trim_tint = p.trim_tint * Vec3{.71f, 2.19f, 1.92f};
    return p;
}

struct Cottage {
    StructureKit& kit;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const EnvState& env = kit.env;
    const bool stack; // drawn here because the flue has a fixed place
    const float x = p.width / 2, y = p.depth / 2, bed = p.foundation_height, wear = kit.wear;
    const float yard = p.site_context > .01f ? p.site_context : 0;
    const int storeys = int(std::round(p.stories));
    const float belt = p.eave_height - .24f, storey = (belt - bed) / storeys;
    const bool level = p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet;

    const PartId porch = kit.asset.register_part("Portico", "building.porch");
    const PartId fuel = kit.asset.register_part("Woodpile", "building.firewood");
    const PartId gravel = kit.asset.register_part("Crushed rock and path", "ground.gravel");

    MaterialId paint(B base, const char* name, Vec3 rgb, float nir, float rough, Vec3 tint = Vec3(1)) const {
        return kit.materials.finish(base, name, rgb, nir, rough, tint);
    }
    const MaterialId green = kit.mat.trim, lumber = kit.mat.timber, lead = kit.mat.flashing, stone = kit.mat.concrete;
    const MaterialId cream = paint(B::DarkPaintedWood, "linseed_ivory", {.60f, .54f, .409f}, .61f, .64f);
    const MaterialId sage = paint(B::WeatheredTimber, "old_sage", {.163f, .194f, .146f}, .258f, .74f);
    const MaterialId brass = paint(B::GalvanizedSteel, "aged_brass", {.49f, .26f, .068f}, .43f, .35f);
    const MaterialId clinker = paint(B::WeatheredRedBrick, "high_fire", {.108f, .041f, .029f}, .16f, .69f, p.wall_tint);
    const MaterialId salmon = paint(B::WeatheredRedBrick, "soft_fire", {.291f, .119f, .069f}, .32f, .905f, p.wall_tint);
    const MaterialId footing = paint(B::WeatheredConcrete, "board_formed_concrete", {.215f, .202f, .175f}, .245f, .9f);

    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        s.rake = .4f;
        s.soffit = false;
        s.gutter = Gutter::HalfRound;
        s.downspouts = false;
        // Steep lower slopes would drop a full overhang over the windows.
        auto z = roof_surface(s).z;
        s.overhang = .54f * std::min(1.f, .36f / std::max(.01f, z(0, y) - z(0, y + .54f)));
        return s;
    }();
    const RoofSurface top = roof_surface(roof);
    const float eave = top.z(0, y + roof.overhang) - .01f;

    // --- Walls ---

    float glazing(float width, float room) const {
        float w = std::min(width * std::min(p.window_ratio / .18f, 1.8f), room);
        return std::floor(w / unit * 2 + .5f) * unit / 2;
    }
    Opening light(float u, float sill, float width) const {
        bool pair = width > 1.65f;
        return window_opening(std::round(u / unit * 2) * unit / 2, sill,
                              {.width = width, .height = 23 * course, .sash = pair ? Sash::Casement : Sash::DoubleHung,
                               .columns = pair ? 2 : 3, .rows = pair ? 4 : 2, .recess = .1f, .casing = 0,
                               .header = Header::Lintel, .frame = cream});
    }

    // Sort bricks by firing temperature, then darken the runs below sills and the splash zone.
    void weather(Frame f, Vec3 out, std::span<const Opening> holes) const {
        Mesh& m = f.mesh;
        for (size_t i = 0; i < m.face_materials.size(); ++i) {
            if (m.face_materials[i] != kit.mat.wall) continue;
            uint32_t v = m.indices[3 * i];
            float tone = m.attrs[v].color_jitter + (std::abs(dot(m.normals[v], out)) < .5f ? .2f : 0); // returns are cut darker
            if (tone < -.79f) m.face_materials[i] = clinker;
            if (tone > .86f) m.face_materials[i] = salmon;
        }
        Mat4 local = f.xf.inverse_affine();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 q = local.transform_point(m.positions[i]);
            float run = 0;
            for (auto& o : holes) {
                float below = o.rect.lo.y - q.y, edge = std::min(std::abs(q.x - o.rect.lo.x), std::abs(q.x - o.rect.hi.x));
                if (below > 0 && o.kind == Opening::Kind::Window)
                    run = std::max(run, (1 - smoothstep(.03f, .2f, edge)) * std::exp(-1.8f * below));
            }
            float splash = std::exp(-4 * std::max(0.f, q.y - bed));
            float patch = gradient_noise(kit.phase + q * Vec3{1.57f, 2.33f, 1});
            auto& a = m.attrs[i];
            a.wear = saturate(wear * (.16f + .42f * splash + .77f * run - .36f * patch));
            a.color_jitter = clampf(.76f * a.color_jitter + wear * (1.28f * patch - 1.47f * run - .45f * splash), -1, 1);
        }
    }

    void walls() {
        auto base = kit.group("Moulded plinth", kit.parts.foundation);
        base.box({0, 0, bed - .035f}, {2 * x + .13f, 2 * y + .13f, .07f}, stone, .009f);
        base.as(kit.parts.interior).box({0, 0, bed + .01f}, {2 * x - .5f, 2 * y - .5f, .03f}, kit.mat.dark);
        bool brick = covering_of(p.wall_material) == Covering::Brick;
        for (auto side : kWallSides) {
            bool end = side == WallSide::Left || side == WallSide::Right;
            Seed key = seed.child("wall", int(side));
            float half = end ? y : x;
            std::vector<Opening> holes;
            for (int k = 0; k < storeys; ++k) {
                float floor = bed + std::floor(k * storey / course) * course, sill = floor + 11 * course;
                auto glaze = [&](float u, float width, float room) {
                    if (float w = glazing(width, room); w > .4f) holes.push_back(light(u, sill, w));
                };
                float bay = .63f * x;
                if (end) {
                    for (float s : {-.5f, .5f}) glaze(s * y, 1.13f, y - .5f);
                } else if (side == WallSide::Rear) {
                    glaze(-bay, 1.35f, bay - .4f);
                    glaze(0, 1.8f, bay - .4f);
                    glaze(bay, 1.13f, bay - .4f);
                } else {
                    // Seen from the street, u runs against world X.
                    float room = 2 * std::min(bay + entry - .85f, x - bay - .3f);
                    glaze(bay, 1.35f, room);
                    glaze(-bay, 2.03f, 2 * std::min(bay - entry - .85f, x - bay - .3f));
                    if (k) glaze(-entry, 1.13f, 1.4f);
                    else holes.push_back(door_opening(-entry, bed, {.width = 5 * unit, .height = 34 * course, .leaf = DoorLeaf::Glazed,
                                                                    .recess = .09f, .casing = 0, .header = Header::Lintel, .material = green}));
                }
            }
            WallArea area = roof_wall_area(roof, side, bed), attic = area;
            for (auto& q : attic.pieces) q = clip_polygon(q, {0, -1}, -belt);
            std::erase_if(attic.pieces, [](auto& q) { return polygon_area(q) < .01f; });
            bool gabled = end && attic.bounds().size().y > .5f && p.roof_type != RoofType::Parapet;
            // End walls start one course lower, behind the plinth, so that their headers meet the stretchers around the quoin.
            Rect2D r{{-half - proud, bed - (end ? course : 0)}, {half + proud, gabled ? belt : area.bounds().hi.y}};
            auto shell = WallArea::rectangle(r);
            shell.inward_fall = area.inward_fall;
            auto f = wall_frame(kit.group("Brick elevation", kit.parts.wall), roof, side);
            holes = arrange_openings(kit, f, shell, std::move(holes));
            add_wall(kit, f, key, shell, {}, holes);
            if (brick) weather(f, f.xf.transform_vector(Z), holes);
            joinery(f, holes);
            if (gabled) gable(wall_frame(kit.group("Board and batten attic", kit.parts.frame), roof, side), key.child("attic"), attic);
        }
    }

    void joinery(Frame f, std::span<const Opening> holes) const {
        for (auto& o : holes) {
            if (o.kind == Opening::Kind::Shop) continue;
            Vec2 size = o.rect.size();
            bool window = o.kind == Opening::Kind::Window;
            auto a = f.as(window ? kit.parts.trim : kit.parts.door).offset(o.rect.center().x, o.rect.lo.y, 0);
            // Brick mould around the reveal, and a dressed limestone sill.
            for (float s : {-1.f, 1.f}) a.box({s * (size.x / 2 - .02f), size.y / 2, .006f}, {.05f, size.y, .045f}, window ? green : cream, .004f);
            a.box({0, size.y - .02f, .006f}, {size.x - .1f, .05f, .045f}, window ? green : cream, .004f);
            if (window) a.box({0, -.057f, .005f}, {size.x + .18f, .1f, .16f}, stone, .012f);
            else {
                // Boarded lower panel, and a lock rail with its letter plate.
                float leaf = size.x - .056f, rail = size.y / 2 - .055f;
                const MaterialId coat = kit.street_door(a, {.material = green}).material;
                for (int i = -2; i <= 2; ++i) a.box({i * .145f, .5f * rail + .05f, -.082f}, {.141f, rail - .22f, .03f}, coat, .004f, i * .12f);
                a.box({0, rail, -.085f}, {leaf - .19f, .13f, .046f}, coat, .004f);
                a.box({0, rail, -.06f}, {.262f, .071f, .014f}, brass, .005f);
                a.box({0, rail, -.052f}, {.219f, .028f, .004f}, kit.mat.dark);
                lantern(a.offset(-.8f, 1.85f, .02f));
            }
        }
    }

    void lantern(Frame a) const {
        a.box({}, {.116f, .197f, .04f}, kit.mat.dark, .01f);
        a.rod({0, .06f, 0}, {0, .06f, .21f}, .018f, kit.mat.dark);
        // Built upright below the bracket arm.
        auto b = a.local(Mat4::from_basis(X, Z, Y, {0, 0, .205f}));
        b.rod({0, 0, -.088f}, {0, 0, .06f}, .04f, kit.mat.dark);
        const Vec2 hood[]{{.138f, -.116f}, {.055f, -.048f}, {0, -.045f}};
        b.lathe(hood, green, 24);
        b.rod({0, 0, -.30f}, {0, 0, -.118f}, .067f, glass, 20);
        b.rod({0, 0, -.313f}, {0, 0, -.298f}, .077f, kit.mat.dark);
        b.rod({0, 0, -.24f}, {0, 0, -.11f}, .036f, cream);
        for (float s : {-1.f, 1.f}) b.rod({s * .071f, 0, -.305f}, {s * .071f, 0, -.116f}, .005f, brass);
    }

    void gable(Frame f, Seed key, const WallArea& area) const {
        add_wall(kit, f, key, area, {.material = sage, .covering = Covering::BoardBatten}, {});
        auto t = f.as(kit.parts.trim);
        t.box({0, belt + .02f, .02f}, {2 * y + .062f, .15f, .07f}, green, .006f);
        t.box({0, belt + .09f, .045f}, {2 * y + .086f, .044f, .1f}, cream, .005f);
        if (p.roof_type != RoofType::Gable && p.roof_type != RoofType::Gambrel) return;
        float rise = roof.ridge_z - belt, h = clampf(.32f * rise, .3f, .72f);
        auto vent = t.offset(0, belt + .18f + .4f * rise, .03f);
        vent.box({}, {.73f, h, .04f}, kit.mat.dark);
        for (float s : {-1.f, 1.f}) {
            vent.box({s * .38f, 0, .01f}, {.078f, h + .08f, .1f}, cream, .005f);
            vent.box({0, s * h / 2, .01f}, {.842f, .076f, .11f}, cream, .005f);
        }
        for (float v = -h / 2 + .07f; v < h / 2 - .04f; v += .069f)
            vent.offset(0, v, .025f).local(Mat4::rotation_x(.54f)).box({}, {.695f, .023f, .1f}, green, .003f);
    }

    // --- Roof ---

    // Mill-finished pans between the seams, with oxide starting at the eave, the seams and random scratches.
    void patina(Frame site, const RoofSpec& s, Seed key) const {
        if (s.covering != Covering::StandingSeam || s.type == RoofType::Arched) return;
        auto z = roof_surface(s).z;
        auto& finish = kit.materials.get(kit.mat.roof).reflectance;
        Vec3 rgb = finish.to_linear_srgb();
        Vec4 clean{rgb.x, rgb.y, rgb.z, finish.nir_850nm()}, oxide{.2f, .069f, .026f, .19f};
        bool gabled = s.type == RoofType::Gable || s.type == RoofType::Gambrel || s.type == RoofType::Shed;
        Vec2 reach = Vec2{s.width / 2, s.depth / 2} +
                     (s.type == RoofType::Parapet ? Vec2(-.2f) : Vec2{gabled ? s.rake : s.overhang, s.overhang});
        std::vector<Vec4> color;
        Vec3 n = kit.phase;
        int nx = int(2 * reach.x / .042f), ny = 2 * int(reach.y / .11f);
        auto g = make_grid(nx, ny, kit.mat.roof, kit.parts.roof, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q{lerpf(-reach.x, reach.x, u), lerpf(-reach.y, reach.y, v), 0};
            float along = (q.y > 0 ? reach.x - q.x : reach.x + q.x) - .2f; // the library sets its first seam at .2 m
            float pan = std::floor(along / .42f), seam = std::pow(std::abs(2 * (along / .42f - pan) - 1), 5.f);
            Rng r(key.child("pan", uint64_t(pan + 2)).child(q.y > 0));
            float tone = r.range(-.5f, .45f), attack = wear * r.range(.4f, 1.6f);
            float drop = reach.y - std::abs(q.y), side = q.y > 0 ? 9.f : -9.f;
            float wash = gradient_noise(n + Vec3{q.x * 11, q.y * 1.4f, side}) + .6f * gradient_noise(n + Vec3{q.x * 37, q.y * 4.7f, side});
            float rust = smoothstep(.16f, .95f, attack * (.12f + 1.25f * wash + .75f * std::exp(-5 * drop) + .4f * seam));
            color.push_back(clean * (1 + .32f * tone + .22f * wash) * (1 - rust) + oxide * rust);
            a.wear = .6f * rust;
            q.z = z(q.x, q.y) + .0035f + .0024f * gradient_noise(n + q * 3.1f) * (1 - seam);
            return q;
        });
        g.vertex_albedo = std::move(color);
        site.add(g);
    }

    // Exposed rafter ends below the fascia of a level eave, between two abscissas of the wall frame.
    void rafters(Frame site, const RoofSpec& s, WallSide side, float lo, float hi) const {
        if (s.type == RoofType::Parapet || s.type == RoofType::Arched || s.overhang < .1f) return;
        auto f = wall_frame(site, s, side);
        float at_wall = s.eave_z, tip = roof_surface(s).z(0, s.depth / 2 + s.overhang) - .01f;
        int n = std::max(1, int(std::lround((hi - lo) / .562f)));
        for (int i = 0; i < n; ++i) {
            float u = lerpf(lo, hi, (i + .5f) / n);
            f.beam({u, at_wall - .13f, -.05f}, {u, tip - .13f, s.overhang - .04f}, .069f, .168f, lumber, Y);
        }
    }

    // From a gutter outlet back to the wall and down to a splash block. `wall` has its origin at grade.
    void downspout(Frame wall, float u, float z, float reach) const {
        auto a = wall.as(kit.parts.drainage);
        const Vec3 path[]{{u, z - .08f, reach + .06f}, {u, z - .2f, reach + .055f}, {u, z - .3f, reach - .02f}, {u, z - .48f, .15f},
                          {u, z - .58f, .09f}, {u, z - .8f, .085f}, {u, 1.4f, .085f}, {u, .4f, .085f}, {u, .28f, .11f}, {u, .15f, .33f}};
        a.pipe(path, .044f, lead, 14);
        for (float h : {.48f, 1.6f, z - .85f}) {
            a.rod({u, h, .085f}, {u, h + .036f, .085f}, .05f, h < 1 && wear > .41f ? kit.mat.rust : kit.mat.metal, 14);
            a.box({u, h + .018f, .04f}, {.154f, .038f, .08f}, lead, .003f);
        }
        a.as(kit.parts.foundation).box({u, .02f, .56f}, {.36f, .1f, .74f}, footing, .015f);
    }

    void roofs() {
        auto site = kit.group("Main roof", kit.parts.roof);
        add_roof_envelope(kit, site, roof, seed.child("roof"));
        patina(kit.group("Main roof patina", kit.parts.roof), roof, seed.child("patina"));
        auto timbers = kit.group("Rafter ends and lookouts", kit.parts.frame);
        rafters(timbers, roof, WallSide::Rear, -x, x);
        if (p.roof_type != RoofType::Shed || p.porch_depth <= 0) rafters(timbers, roof, WallSide::Front, -x, x);
        if (p.roof_type == RoofType::Gable)
            for (float v = -y; v <= y + .01f; v += y / 4)
                for (float s : {-1.f, 1.f}) timbers.box({s * (x + .17f), v, top.z(0, v) - .12f}, {.46f, .081f, .126f}, lumber, .004f);
        if (p.roof_type != RoofType::Parapet && p.roof_type != RoofType::Shed)
            for (float s : {-1.f, 1.f}) downspout(wall_frame(site, roof, WallSide::Rear), s * (x - .24f), eave, roof.overhang);
        if (p.roof_type != RoofType::Parapet)
            for (float s : {-1.f, 1.f}) downspout(wall_frame(site, roof, WallSide::Front), s * (x - .24f), eave, roof.overhang);
        chimney();
        // Loose items and equipment stay on the garden slope, away from the porch gable and the flue.
        auto garden = top;
        garden.bounds = {{-x + .1f, -y}, {x - .1f, -.35f}};
        auto count = scatter_roof_clutter(kit, kit.group("Roof attachments", kit.parts.roof), garden, seed.child("clutter"));
        if (count.hvac_units == 0 && Rng(seed.child("condenser")).chance(p.roof_hvac)) {
            // A pitched roof cannot carry the condenser, so it stands on a pad behind the house.
            auto pad = kit.group("Condenser pad", kit.parts.hvac).local(at(.32f * x, -y - .62f, 0) * Mat4::rotation_z(kPi));
            pad.box({0, 0, -.06f}, {1.2f, .72f, .24f}, footing, .012f);
            add_mini_split(kit, pad.offset(0, 0, .16f), seed.child("condenser"));
        }
    }

    void chimney() {
        if (!stack) return;
        float cx = -.59f * x, cy = .37f * y, foot = top.z(cx, cy), height = p.ridge_height - foot + .88f;
        auto a = kit.group("Corbelled double flue", kit.parts.chimney).offset(cx, cy, foot);
        add_masonry_chimney(kit, a, seed.child("flue"), {.88f, .56f}, height, 2);
        // Flashing sheared to the roof slope
        Vec3 n = top.n(cx, cy);
        auto skirt = a.local(Mat4::from_basis(X - Z * (n.x / n.z), Y - Z * (n.y / n.z), Z, {}));
        skirt.box({0, 0, .04f}, {1.14f, .82f, .03f}, lead, .003f);
        skirt.box({0, 0, .08f}, {.925f, .605f, .3f}, lead, .004f);
        for (float u : {-.22f, .22f}) {
            for (float dx : {-.09f, .09f}) a.rod({u + dx, 0, height + .18f}, {u + dx, 0, height + .37f}, .01f, kit.mat.rust);
            const Vec2 cowl[]{{.17f, height + .35f}, {.05f, height + .41f}, {0, height + .415f}};
            a.offset(u, 0, 0).lathe(cowl, kit.mat.metal, 20);
        }
    }

    // --- Porch ---

    void stoop(Frame a, float edge, float half) const {
        auto steps = a.as(kit.parts.stairs);
        int n = std::max(1, int(std::ceil(bed / .19f)) - 1);
        for (int i = 0; i < n; ++i) {
            float h = (n - i) * (bed - .02f) / (n + 1), v = edge + .19f + .349f * i;
            steps.box({0, v, h / 2 - .1f}, {2 * half + .122f * i, .366f, h + .15f}, footing, .016f);
            steps.box({0, v + .014f, h - .01f}, {2 * half + .05f + .128f * i, .383f, .053f}, stone, .009f);
        }
    }

    void portico() {
        auto a = kit.group("Timber entry porch", porch).offset(entry, y, 0);
        float reach = p.porch_depth;
        if (reach <= 0) {
            a.as(kit.parts.stairs).box({0, .5f, bed / 2 - .16f}, {1.75f, 1, bed + .24f}, footing, .015f);
            stoop(a, .81f, .875f);
            return;
        }
        // The gable shares the main eave line. Under a level or vaulted roof it stays below the fascia instead,
        // and on a taller house below the upper windows.
        bool valley = storeys == 1 && !level && p.roof_type != RoofType::Arched;
        float pitch = clampf((roof.ridge_z - roof.eave_z) / p.roof_run(), .3f, .75f);
        if (!valley) pitch = .3f;
        float low = valley ? eave : storeys > 1 ? bed + storey + .06f : eave - porchHalf * pitch - .12f;
        RoofSpec s = roof;
        s.type = RoofType::Gable;
        s.overhang = .3f;
        s.rake = .35f;
        s.depth = 2 * (porchHalf - s.overhang);
        s.eave_z = low + s.overhang * pitch;
        s.ridge_z = low + porchHalf * pitch;
        // The ridge runs back until the main slope has risen above it.
        float front = y + reach, back = valley ? y + roof.overhang - porchHalf - .35f : y;
        s.width = front - back - 2 * s.rake;
        auto place = at(entry, (front + back) / 2, 0) * Mat4::rotation_z(kHalfPi);
        auto site = kit.group("Porch roof", kit.parts.roof).local(place);
        add_roof_envelope(kit, site, s, seed.child("porch_roof"));
        patina(kit.group("Porch roof patina", kit.parts.roof).local(place), s, seed.child("porch_patina"));

        Rng r(seed.child("deck"));
        float post = 1.359f, outer = reach - .43f, deck = bed - .026f, tie = low - .137f, edge = reach - .33f;
        a.as(kit.parts.foundation).box({0, edge / 2, (bed - .2f) / 2 - .15f}, {2.969f, edge, bed + .1f}, footing, .015f);
        int boards = int(std::round(edge / .141f));
        float pace = edge / boards;
        for (int i = 0; i < boards; ++i) {
            float v = (i + .5f) * pace;
            a.box({0, v, deck - .037f}, {3.073f, pace - .004f, .074f}, lumber, .004f, r.range(-.78f, .61f));
            for (float u : {-1.456f, -.731f, .731f, 1.456f}) a.rod({u, v, deck - .002f}, {u, v, deck + .001f}, .006f, kit.mat.metal, 7);
        }
        a.box({0, edge - .01f, deck - .131f}, {3.041f, .072f, .133f}, lumber, .005f);
        stoop(a, edge, .875f);
        doorstep(a.offset(0, 0, deck));
        float ridge = s.ridge_z - .02f, slope = pitch;
        for (float side : {-1.f, 1.f}) {
            float u = side * post;
            a.box({u, outer, (tie + deck) / 2}, {.165f, .17f, tie - deck}, lumber, .006f);
            a.box({u, outer, deck + .124f}, {.209f, .211f, .245f}, green, .005f);
            a.box({u, outer, deck + .256f}, {.223f, .229f, .044f}, lumber, .005f);
            a.box({u, outer, tie - .162f}, {.219f, .221f, .083f}, lumber, .006f);
            a.box({u, outer / 2, tie - .032f}, {.16f, outer + .17f, .197f}, lumber, .005f);
            a.beam({u, outer, tie - .692f}, {side * .734f, outer, tie - .052f}, .121f, .14f, lumber);
            a.beam({u, outer, tie - .692f}, {u, outer - .65f, tie - .064f}, .125f, .136f, lumber);
            a.beam({side * 1.61f, outer, low + .19f * slope - .1f}, {0, outer, ridge - .12f}, .151f, .162f, lumber);
            a.beam({side * 1.031f, outer, tie + .07f}, {0, outer, tie + .8f * porchHalf * slope}, .105f, .105f, lumber);
            for (float v = .12f; v < outer; v += .525f)
                a.beam({side * (porchHalf - .059f), v, low - .094f}, {0, v, ridge - .11f}, .071f, .14f, lumber);
            for (float z : {tie - .596f, tie - .047f, deck + .165f})
                a.rod({u, outer + .082f, z}, {u, outer + .114f, z}, .022f, kit.mat.metal, 8);
            float rail = outer - .085f;
            for (float z : {deck + .165f, deck + .759f}) a.box({u, rail / 2, z}, {.112f, rail, .084f}, green, .005f);
            a.box({u, rail / 2, deck + .818f}, {.147f, rail, .049f}, lumber, .006f);
            int balusters = int(rail / .153f);
            for (int j = 0; j < balusters; ++j)
                a.box({u, (j + .5f) * rail / balusters, deck + .466f}, {.045f, .045f, .563f}, sage, .003f);
        }
        float peak = ridge - .1f;
        a.box({0, outer, tie - .021f}, {3.084f, .181f, .205f}, lumber, .006f);
        a.box({0, outer, (tie + peak) / 2}, {.147f, .147f, peak - tie}, lumber, .005f);
        a.box({0, outer / 2, peak - .035f}, {.149f, outer + .3f, .224f}, lumber, .005f);
        a.box({0, outer + .1f, tie}, {.139f, .026f, .21f}, kit.mat.metal, .004f);
        for (float dz : {-.067f, .063f}) a.rod({0, outer + .11f, tie + dz}, {0, outer + .128f, tie + dz}, .017f, kit.mat.metal, 8);
    }

    // Coir mat and two frost-worn pots of ochre daisies.
    void doorstep(Frame a) const {
        a.box({0, .429f, .014f}, {.896f, .501f, .03f}, kit.mat.dark, .009f);
        for (int i = 0; i < 24; ++i) a.box({0, .21f + .019f * i, .029f}, {.853f, .0185f, .013f}, litter, .003f);
        auto ochre = paint(B::DryGrass, "ochre_ray_florets", {.71f, .318f, .031f}, .53f, .7f);
        auto leaf = mat_id(B::LiveGrass);
        for (int i = 0; i < 2; ++i) {
            auto pot = a.local(at(i ? -.89f : .914f, i ? .336f : .598f, 0) * Mat4::scale(i ? .77f : 1.f));
            const Vec2 body[]{{0, 0}, {.137f, 0}, {.2f, .266f}, {.219f, .266f}, {.219f, .33f}, {.193f, .33f}, {.19f, .31f}};
            pot.lathe(body, kit.mat.clay, 32);
            pot.rod({0, 0, .29f}, {0, 0, .315f}, .195f, mat_id(B::DampSoil), 32);
            if (env.burn_severity > .56f) continue;
            for (int j = 0; j < 24; ++j) {
                Rng r(seed.child("pot", i).child(j));
                Vec2 d = r.disk();
                float rise = r.range(.077f, .166f), reach = r.range(.093f, .249f), tint = r.range(-.88f, .36f);
                Vec3 root{.112f * d.x, .112f * d.y, .309f}, mid = root + Vec3{d.x * .081f, d.y * .081f, rise};
                Vec3 tip = mid + Vec3{d.x * .072f, d.y * .072f, reach};
                pot.rod(root, mid, .0039f, leaf, 5);
                pot.rod(mid, tip, .0023f, leaf, 5);
                auto blades = pot.as(kit.parts.grass);
                for (int k = 0; k < 6; ++k) {
                    Vec3 q = k < 3 ? lerp(root, mid, .35f + .21f * k) : lerp(mid, tip, .24f * (k - 3));
                    float phi = j + 2.4f * k, half = r.range(.012f, .027f), len = r.range(.065f, .145f), droop = r.range(-.034f, .064f);
                    Vec3 dir{std::cos(phi), std::sin(phi), 0}, side = cross(dir, Z) * half;
                    Vec3 rib = q + dir * (len * .44f) + Z * .045f, end = q + dir * len + Z * droop;
                    blades.poly({q, rib + side - Z * .009f, end}, leaf, tint);
                    blades.poly({q, end, rib - side - Z * .009f}, leaf, tint - .1f);
                }
                if (j % 2 || env.snow_load > .14f || env.season < .28f || env.season > .78f) continue;
                float nod = r.range(-1.22f, .48f), turn = r.range(-.93f, .93f);
                auto bloom = pot.local(Mat4::translation(tip) * Mat4::rotation_x(nod) * Mat4::rotation_y(turn));
                for (int k = 0; k < 11; ++k)
                    bloom.local(Mat4::rotation_z(k * kTwoPi / 11) * Mat4::rotation_y(.22f)).box({.019f, 0, 0}, {.024f, .009f, .003f}, ochre, .001f);
                bloom.rod({0, 0, -.003f}, {0, 0, .009f}, .011f, kit.mat.dark, 10);
            }
        }
    }

    // --- Yard ---

    // Clumps carry both fresh blades and straw, with seed heads on arching culms above them.
    Prototype tuft(Seed key, bool dry) const {
        Prototype t;
        t.name = dry ? "Cured fescue" : "Green fescue";
        t.curves.resize(2);
        for (int k = 0; k < 2; ++k) {
            t.curves[k].type = CurveSet::CurveType::FlatLinear;
            t.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            t.curves[k].part = kit.parts.grass;
        }
        Rng r(key);
        for (int i = 0; i < 88; ++i) {
            float angle = r.uniform() * kTwoPi, d = std::sqrt(r.uniform());
            Vec3 dir{std::cos(angle), std::sin(angle), 0}, root = dir * (d * .069f) - Z * .016f;
            float h = r.range(.14f, .385f) * (1 - .26f * d), w = r.range(.0011f, .0033f);
            Vec3 bow = (dir * (.22f + .65f * d) + X * .13f) * h;
            bool straw = r.chance(dry ? .91f : .13f + .31f * d);
            t.curves[straw].add_strand({root, root + Z * (.49f * h) + bow * .15f, root + Z * (.81f * h) + bow * .54f,
                                        root + Z * ((1.02f - .53f * d * d) * h) + bow},
                                       {w, .89f * w, .61f * w, .00011f}, r.range(-1, .69f));
        }
        for (int j = 0; j < 8; ++j) {
            Vec2 lean = r.disk() * .137f;
            Vec3 neck{lean.x + .043f, lean.y, r.range(.231f, .49f)}, tip = neck + normalize(neck) * r.range(.056f, .11f);
            t.curves[1].add_strand({-Z * .01f, neck * Vec3{.32f, .32f, .55f}, neck, tip}, {.0014f, .0011f, .0009f, .00031f}, -.51f);
            for (int n = 0; n < 10; ++n) {
                Vec3 root = lerp(neck, tip, .09f * n);
                float dx = r.range(-.011f, .011f), dy = r.range(-.011f, .011f);
                Vec3 head = root + Vec3{dx, dy, .022f};
                t.curves[1].add_strand({root, head, head + Z * .01f}, {.0004f, .00153f, .0001f}, r.range(-.6f, .69f));
            }
        }
        return t;
    }

    void drip_line() {
        constexpr int kinds = 9;
        std::array<size_t, kinds> grass, chips;
        for (int i = 0; i < kinds; ++i) {
            grass[i] = kit.repeat(tuft(seed.child("fescue", i), i >= 4));
            Prototype rock;
            rock.name = "Crushed rock";
            RockOptions o;
            o.subdivisions = 1;
            o.material = mat_id(i % 3 ? B::SierraGranite : B::GravelRoad);
            o.part = gravel;
            rock.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            chips[i] = kit.repeat(std::move(rock));
        }
        auto& groups = kit.asset.instances;
        auto strip = [&](Seed key, Mat4 frame, float len, float width) {
            width *= lerpf(.4f, 1, yard);
            for (int i = 0; i < int(len * 490 * yard); ++i) {
                Rng r(key.child("chip", i));
                float u = r.range(-len / 2, len / 2), v = std::abs(r.normal(.35f * width, .287f * width));
                float patch = gradient_noise(frame.transform_point({u, v, 0}) * 4.3f);
                if (v > width * 1.14f || r.uniform() > .81f + patch) continue;
                float radius = r.range(.007f, .032f), boulder = std::pow(r.uniform(), 13.f), yaw = r.uniform() * kTwoPi;
                float b = r.range(.53f, .98f), c = r.range(.31f, .69f);
                radius += .054f * boulder;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.36f, 1.09f));
                st.moisture = .23f * saturate(1 - v * 3);
                groups[chips[r.range_int(0, kinds - 1)]].add(
                    frame * at(u, v, .025f + radius * .05f) * Mat4::rotation_z(yaw) * Mat4::scale({radius, radius * b, radius * c}), st);
            }
            for (int i = 0; i < int(len * 34 * yard); ++i) {
                Rng r(key.child("grass", i));
                float u = r.range(-len / 2, len / 2);
                bool hugging = r.chance(.24f);
                float v = hugging ? r.range(.048f, .19f) : r.range(.31f * width, 1.16f * width);
                Vec3 q = frame.transform_point({u, v, 0});
                if (std::abs(std::abs(q.x) - (x - .239f)) < .229f && std::abs(q.y) - y < .94f) continue; // splash blocks
                float patch = gradient_noise(q * 1.72f) + .41f * gradient_noise(q * 7.2f);
                if (r.uniform() > .56f + 1.39f * patch) continue;
                bool live = r.chance(.327f + .73f * env.moisture + .4f * patch);
                float h = clampf(r.range(.22f, .88f) + .83f * patch, .16f, 1.28f) * (1 - .78f * saturate(env.burn_severity));
                float spread = r.range(.68f, 1.24f) * h, yaw = r.uniform() * kTwoPi;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.48f, 1.11f));
                groups[grass[live ? r.range_int(0, 3) : r.range_int(4, 8)]].add(
                    frame * at(u, v, .02f) * Mat4::rotation_z(yaw) * Mat4::scale({spread, spread, h}), st);
            }
        };
        float reach = std::max(p.porch_depth, 1.f);
        for (int s : {-1, 1}) {
            strip(seed.child("rake", s + 1), at(s * x, 0, 0) * Mat4::rotation_z(-s * kHalfPi), 2 * y + .72f, .86f);
            float start = entry + s * 1.519f;
            strip(seed.child("front_strip", s + 1), at((start + s * x) / 2, y, 0), x - s * start, 1.02f);
            strip(seed.child("porch_edge", s + 1), at(start, y + reach / 2 - .14f, 0) * Mat4::rotation_z(-s * kHalfPi), reach - .25f, .73f);
            strip(seed.child("path_edge", s + 1), at(entry + s * .957f, y + reach + .41f, 0) * Mat4::rotation_z(-s * kHalfPi), 1.53f, .35f);
        }
        strip(seed.child("rear_strip"), at(0, -y, 0) * Mat4::rotation_z(kPi), 2 * x, .969f);
        std::erase_if(groups, [](auto& g) { return g.count() == 0; });
    }

    void path() {
        auto a = kit.group("Split granite approach", gravel).offset(entry, y + p.porch_depth, 0);
        for (int i = 0; i < 3; ++i) {
            Rng r(seed.child("paver", i));
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_strength = .174f;
            o.part = gravel;
            auto flag = geom_ops::make_displaced_rock(seed.child("flag", i), {.67f, .261f, .137f}, o);
            for (auto& q : flag.positions) q.z = std::min(q.z, .063f + .007f * gradient_noise(q * 15));
            geom_ops::compute_normals(flag);
            geom_ops::compute_tangents(flag);
            float dx = r.range(-.1f, .1f), yaw = r.range(-.116f, .116f), tint = r.range(-.7f, .38f);
            a.local(at(dx + i * .048f, .8f + i * .47f, .008f) * Mat4::rotation_z(yaw)).add(flag, tint);
        }
    }

    // Split log lying along Y. Cambium and end grain follow the same radial distortion.
    void billet(Frame a, Rng& r, float radius, float len) const {
        float phase = r.uniform() * kTwoPi, flat = r.range(.32f, 1.05f);
        auto piece = [&](float scale, float start, float depth, MaterialId mat, float tint) {
            Mesh m = geom_ops::make_cylinder(radius, radius, depth, 19, 1, mat, fuel);
            for (auto& v : m.positions) {
                float angle = std::atan2(v.y, v.x);
                float ring = scale * (1 + .043f * std::sin(3 * angle + phase) + .064f * std::cos(7 * angle + phase));
                v.x = std::min(v.x, flat * radius) * ring;
                v.y *= ring;
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            a.local(at(0, start, 0) * Mat4::rotation_x(-kHalfPi)).add(m, tint);
        };
        piece(1, -len / 2, len, mat_id(B::PonderosaBarkOuter), r.range(-.82f, .89f));
        bool fresh = r.chance(.23f);
        piece(.905f, len / 2 - .005f, .006f, fresh ? mat_id(B::PonderosaSapwood) : lumber, r.range(-1, .31f));
        for (int i = 0; i < 3; ++i) {
            float angle = phase + i * 2.26f, from = r.range(.14f, .62f), width = r.range(.00037f, .00151f);
            Vec3 dir{std::min(flat, std::cos(angle)), 0, std::sin(angle)}, center = Y * (len / 2 + .0012f);
            a.rod(center + dir * (radius * from), center + dir * (radius * .93f), width, kit.mat.dark, 5);
        }
    }

    void firewood() {
        auto a = kit.group("Cordwood on sleepers", fuel).offset(.59f * x, y + .35f, 0);
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * .128f, .071f}, {1.68f, .104f, .17f}, lumber, .006f);
            a.local(at(s * .827f, 0, .345f) * Mat4::rotation_y(s * .046f)).box({}, {.067f, .109f, .842f}, lumber, .004f);
        }
        for (int j = 0; j < 6; ++j) {
            Rng r(seed.child("stack_row", j));
            float u = -.786f + .032f * (j % 2) + .206f * std::max(0, j - 3);
            while (u < .69f - .119f * std::max(0, j - 3)) {
                float radius = r.range(.052f, .087f), h = .212f + .113f * j + r.range(-.014f, .014f), v = r.range(-.04f, .032f);
                float lean = r.range(-.055f, .055f), roll = r.uniform() * kPi, len = r.range(.386f, .493f);
                billet(a.local(at(u + radius, v, h) * Mat4::rotation_x(lean) * Mat4::rotation_y(roll)), r, radius, len);
                u += radius * 1.92f;
            }
        }
    }

    void build() {
        // Shared sills, lintels and copings are dressed limestone on this house.
        kit.materials.tune(stone, [](PhysicalMaterial& m) {
            m.reflectance = Spectrum12::from_rgb_and_nir({.31f, .287f, .238f}, .34f);
            m.roughness = .84f;
        });
        Rect2D pad{{-x, -y}, {x, y}};
        add_foundation_skirt(kit, pad, bed - .06f, .85f, .03f, footing);
        walls();
        roofs();
        portico();
        auto& asset = kit.asset;
        add_flatten_cutout(asset, pad, 0, 1.3f, 3.2f);
        add_flatten_cutout(asset, {{entry - 1.4f, y}, {entry + 1.4f, y + p.porch_depth + 1.6f}}, 0, .3f, 3.2f);
        if (yard > 0) {
            add_feathered_apron(kit, pad, {.cover = ApronCover::Earth, .margin = 1.7f, .grass = .12f});
            drip_line();
            path();
            if (yard > .3f) firewood();
        }
        dress_facade(kit, {.sheltered = p.porch_depth > 0, .front = y, .keep_clear = {{{entry - 1.9f, y}, {entry + 1.9f, y + p.porch_depth + 1.6f}}}, .plain_front = false});
        auto& t = asset.terrain_hint;
        t.preferred_target_z = 2.31f;
        t.patch_radius = 50;
        t.accent_radius = 28;
        t.grass_density = 9;
        t.slope_deg = 1.42f;
        t.relief_amplitude = .61f;
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "weathered_brick_house";
    asset.category = "building";
    auto p = parameters(in);
    bool stack = Rng(seed.child("stack?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    p.native_door = .5f - entry / p.width;
    StructureKit kit(asset, p, seed, env);
    Cottage{.kit = kit, .stack = stack}.build();
    return kit.finish(900 * p.width * p.depth * std::round(p.stories));
}
} // namespace

SIERRA_DEFINE_ASSET("weathered_brick_house", "building",
                    "Sierra caretaker cottage with fired-clay running bond, divided lights and a cross-gabled steel roof",
                    generate)
