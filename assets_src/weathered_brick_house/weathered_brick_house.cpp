#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using geom_ops::append_mesh;
constexpr auto concrete = mat_id(B::WeatheredConcrete), stone = mat_id(B::CastConcrete);
constexpr auto lumber = mat_id(B::WeatheredTimber), dark = mat_id(B::DarkPaintedWood);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto steel = mat_id(B::StandingSeamSteel), glass = mat_id(B::ArchitecturalGlass);
constexpr auto shadow = mat_id(B::DarkInterior), clay = mat_id(B::WeatheredRedBrick);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float unit = .225f, course = .075f, bed = .525f, height = 39 * course;
constexpr float plate = bed + height, entry = -.3375f, porchHalf = 1.8f;
constexpr float overhang = .54f, verge = .40f, projection = 2.12f;

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

// Coordinates in a wall assembly run along the wall, out into the yard and up.
// Boxes use full timber stock dimensions. Local frames also handle sloping roof decks.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }

    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part),
                    frame * Mat4::translation(p), tint);
    }

    void rod(Vec3 a, Vec3 b, float radius, MaterialId mat, int sides = 12) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(mesh, geom_ops::make_cylinder(radius, radius, length(b - a), sides, 1, mat, part),
                    frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }

    void beam(Vec3 a, Vec3 b, float width, float depth, MaterialId mat) const {
        Vec3 axis = normalize(b - a);
        Vec3 side = normalize(cross(axis, Z));
        local(Mat4::from_basis(axis, side, cross(axis, side), (a + b) * .5f))
            .box({}, {length(b - a), width, depth}, mat, .004f);
    }

    // One interface per pane. ThinGlass already models both air/glass boundaries.
    void pane(Vec3 p, float w, float h, float lean) const {
        Mesh sheet;
        sheet.default_material = glass;
        sheet.default_part = part;
        sheet.positions = {{-w / 2, 0, -h / 2}, {-w / 2, 0, h / 2}, {w / 2, 0, h / 2}, {w / 2, 0, -h / 2}};
        sheet.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(mesh, sheet, frame * Mat4::translation(p) * Mat4::rotation_x(lean));
    }
};

struct Cottage {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    float x, y; // Half spans of the exterior brick faces.
    float pitch, wear;
    float eave() const { return plate + .24f - overhang * pitch; }
    float ridge() const { return plate + .24f + y * pitch; }
    PartId base = asset.register_part("Plinth and steps", "building.foundation");
    PartId brick = asset.register_part("Fired clay", "building.wall");
    PartId joint = asset.register_part("Lime pointing", "building.mortar");
    PartId trim = asset.register_part("Painted joinery", "building.window_frame");
    PartId glazing = asset.register_part("Window lights", "building.glass");
    PartId rooms = asset.register_part("Rooms and drapes", "building.interior");
    PartId door = asset.register_part("Entrance", "building.door");
    PartId porch = asset.register_part("Portico", "building.porch");
    PartId framing = asset.register_part("Siding and eave timbers", "building.framing");
    PartId roof = asset.register_part("Standing seams and flashing", "building.roof");
    PartId stack = asset.register_part("Flue", "building.chimney");
    PartId drains = asset.register_part("Rainwater goods", "building.drainage");
    PartId yard = asset.register_part("Apron and path", "ground.gravel");
    PartId weeds = asset.register_part("Bunchgrass", "vegetation.grass");
    PartId fuel = asset.register_part("Woodpile", "building.firewood");

    MaterialId finish(B from, const char* name, Vec3 rgb, float nir, float rough, Vec3 stain) {
        PhysicalMaterial m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = stain;
        return asset.custom_materials.register_material(m);
    }
    MaterialId cream =
        finish(B::DarkPaintedWood, "linseed_ivory", {.60, .54, .409}, .61, .64, {.19, .14, .085});
    MaterialId green =
        finish(B::DarkPaintedWood, "forest_enamel", {.032, .092, .073}, .124, .5, {.119, .118, .082});
    MaterialId sage = finish(B::WeatheredTimber, "old_sage", {.163, .194, .146}, .258, .74, {.072, .064, .042});
    MaterialId brass = finish(B::GalvanizedSteel, "aged_brass", {.49, .26, .068}, .43, .35, {.105, .085, .036});
    MaterialId cloth =
        finish(B::DarkInterior, "unbleached_linen", {.242, .203, .148}, .49, .96, {.21, .181, .144});
    MaterialId kiln =
        finish(B::WeatheredRedBrick, "old_facing_brick", {.213, .064, .039}, .25, .82, {.046, .035, .024});
    MaterialId mortar = finish(B::LimeMortar, "sand_lime", {.244, .213, .169}, .29, .90, {.085, .071, .05});
    MaterialId clinker =
        finish(B::WeatheredRedBrick, "high_fire", {.108, .041, .029}, .16, .69, {.061, .042, .029});
    MaterialId salmon =
        finish(B::WeatheredRedBrick, "soft_fire", {.291, .119, .069}, .32, .905, {.126, .093, .065});
    MaterialId lead =
        finish(B::GalvanizedSteel, "oxidized_zinc", {.201, .211, .205}, .24, .54, {.119, .079, .049});
    MaterialId pan =
        finish(B::StandingSeamSteel, "terne_plate", {.091, .118, .126}, .147, .48, {.24, .066, .018});

    Assembly group(const char* name, PartId part, Mat4 xf = {}) {
        Mesh& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }

    // A sash has a stepped outside stop, a putty fillet and divided, slightly
    // uneven panes. Widths include the stiles, so paired sashes share a jamb.
    void sash(Assembly a, Seed key, float w, float h, int nx, int nz, MaterialId paint) {
        constexpr float stile = .047f;
        float dx = (w - 2 * stile) / nx, dz = (h - 2 * stile) / nz;
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w - stile) / 2, 0, 0}, {stile, .055f, h}, paint, .0025f);
            a.box({0, 0, s * (h - stile) / 2}, {w - 2 * stile, .055f, stile}, paint, .0025f);
            a.box({s * (w / 2 - stile), .009f, 0}, {.014f, .02f, h - .08f}, paint, .003f);
            a.box({0, .009f, s * (h / 2 - stile)}, {w - .08f, .02f, .014f}, paint, .003f);
        }
        for (int i = 1; i < nx; i++) a.box({(i - .5f * nx) * dx, 0, 0}, {.023f, .039f, h - .09f}, paint, .003f);
        for (int j = 1; j < nz; j++) a.box({0, 0, (j - .5f * nz) * dz}, {w - .09f, .038f, .023f}, paint, .003f);
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nz; j++) {
                Rng r(key.child("pane", i).child(j));
                a.as(glazing).pane({(i + .5f - .5f * nx) * dx, -.007f, (j + .5f - .5f * nz) * dz}, dx + .002f,
                                   dz + .002f, r.range(-.009f, .009f));
            }
    }

    void window(Assembly a, Seed key, float w, float h) {
        Rng r(key.child("drapes"));
        a.as(base)
            .local(at(0, -.085f, .049f) * Mat4::rotation_x(-.08f))
            .box({}, {w + .177f, .376f, .112f}, stone, .012f);
        a.box({0, -.065f, .141f}, {w, .193f, .073f}, green, .006f);
        a.box({0, -.079f, h - .042f}, {w, .166f, .087f}, cream, .005f);
        a.box({0, .006f, h - .014f}, {w + .051f, .066f, .041f}, green, .004f);
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w / 2 - .04f), -.112f, h / 2 + .036f}, {.081f, .211f, h - .10f}, cream, .005f);
            a.box({s * (w / 2 - .021f), -.011f, h / 2 + .036f}, {.046f, .042f, h - .10f}, green, .003f);
            a.box({s * (w / 2 - .065f), -.044f, h / 2 + .036f}, {.035f, .051f, h - .16f}, cream, .004f);
        }
        int count = w > 1.65f ? 2 : 1;
        float width = (w - .15f - (count - 1) * .067f) / count;
        if (count == 2) a.box({0, -.083f, h / 2 + .04f}, {.073f, .17f, h - .18f}, cream, .005f);
        float sh = (h - .25f) / 2;
        for (int i = 0; i < count; i++) {
            float mid = (i - (count - 1) * .5f) * (width + .067f);
            for (int top = 0; top < 2; top++)
                sash(a.local(at(mid, top ? -.094f : -.144f, .17f + sh * (top + .5f))),
                     key.child("sash", i * 2 + top), width, sh + .008f, count == 2 ? 2 : 3, 2, cream);
            a.box({mid, -.105f, sh + .166f}, {width, .117f, .033f}, cream, .002f);
        }
        // Gathered linen hangs behind the window stool. Vary the draw and folds
        // independently on each side to leave views into the room.
        auto interior = a.as(rooms);
        interior.box({0, -.28f, .135f}, {w + .095f, .17f, .039f}, lumber, .005f);
        for (float s : {-1.f, 1.f}) {
            float draw = r.range(.095f, .37f) * w;
            int n = int(draw / .014f);
            Mesh drape;
            drape.default_material = cloth;
            drape.default_part = rooms;
            for (int i = 0; i <= n; i++) {
                float u = float(i) / n, fold = std::sin(draw * u * 73);
                float dx = s * (w * .51f - u * draw);
                float depth = -.406f + .034f * fold;
                drape.positions.push_back({dx - s * .04f * u, depth, .208f + .015f * fold});
                drape.positions.push_back({dx, depth - .014f * u, h + .034f});
                uint32_t j = 2 * i;
                if (i) drape.indices.insert(drape.indices.end(), {j - 2, j - 1, j, j, j - 1, j + 1});
            }
            append_mesh(a.mesh, drape, a.frame);
        }
    }

    void entrance(Assembly a) {
        for (float s : {-1.f, 1.f}) {
            a.box({s * .522f, -.115f, 1.14f}, {.084f, .232f, 2.286f}, cream, .005f);
            a.box({s * .487f, -.058f, 1.14f}, {.038f, .078f, 2.265f}, green, .003f);
        }
        a.box({0, -.095f, 2.278f}, {1.126f, .207f, .094f}, cream, .005f);
        a.box({0, -.026f, .019f}, {1.14f, .325f, .054f}, lumber, .006f);
        a.box({0, -.168f, .675f}, {.973f, .044f, 1.30f}, dark);
        for (int i = -3; i <= 3; i++)
            a.box({i * .138f, -.121f, .676f}, {.137f, .049f, 1.27f}, green, .004f, i * .12f);
        for (float s : {-1.f, 1.f}) {
            a.box({s * .44f, -.115f, 1.142f}, {.095f, .067f, 2.18f}, green, .004f);
            a.box({s * .197f, -.089f, .699f}, {.043f, .024f, .971f}, green, .003f);
        }
        for (float z : {.147f, 1.235f, 2.158f}) a.box({0, -.111f, z}, {.794f, .078f, .146f}, green, .005f);
        sash(a.local(at(0, -.118f, 1.697f)), seed.child("fanlight"), .80f, .79f, 3, 2, green);
        a.box({-.413f, -.073f, 1.012f}, {.067f, .022f, .223f}, brass, .01f);
        a.rod({-.413f, -.083f, 1.059f}, {-.413f, -.022f, 1.059f}, .017f, brass);
        a.rod({-.413f, -.041f, 1.059f}, {-.413f, .003f, 1.059f}, .037f, brass, 20);
        a.box({0, -.057f, 1.238f}, {.262f, .032f, .071f}, brass, .006f);
        a.box({0, -.039f, 1.238f}, {.219f, .006f, .028f}, shadow);
        // Enamel bracket lantern, glass chimney and conical rain hood.
        auto lamp = a.local(at(.795f, .03f, 1.853f));
        lamp.box({}, {.116f, .084f, .197f}, dark, .01f);
        lamp.rod({0, 0, .06f}, {0, .22f, .06f}, .018f, dark);
        lamp.rod({0, .205f, .06f}, {0, .205f, -.088f}, .04f, dark);
        append_mesh(a.mesh, geom_ops::make_cylinder(.138f, .055f, .068f, 24, 1, green, door),
                    lamp.frame * at(0, .205f, -.116f));
        lamp.rod({0, .205f, -.30f}, {0, .205f, -.118f}, .067f, glass, 20);
        lamp.rod({0, .205f, -.313f}, {0, .205f, -.298f}, .077f, dark);
        lamp.rod({0, .205f, -.24f}, {0, .205f, -.11f}, .036f, cream);
        for (float s : {-1.f, 1.f})
            lamp.rod({s * .071f, .205f, -.305f}, {s * .071f, .205f, -.116f}, .005f, brass);
    }

    using Opening = BrickWallOptions::Opening;
    void masonry(Assembly a, Seed key, float half, bool gable, std::vector<Opening> holes) {
        BrickWallOptions wall;
        wall.length = 2 * half + (gable ? unit : 0);
        wall.height = height;
        wall.thickness = .1075f;
        wall.brick_bevel = .0036f;
        wall.mortar_recess = .006f;
        wall.position_jitter = .0022f;
        wall.tilt_jitter_rad = .013f;
        wall.brick_part = brick;
        wall.mortar_part = joint;
        wall.mortar_material = mortar;
        wall.openings = holes;
        // Advance the end walls by half a module. Alternate the through brick
        // at each quoin so that its exposed end forms the next face's header.
        for (int j = 0; j < 39; j++) {
            float cut = gable ? (j % 2 ? 0 : unit / 2) : (j % 2 ? unit / 2 : 0);
            if (!gable && !cut) continue;
            for (float s : {-1.f, 1.f}) {
                float x0 = s * (half - cut), x1 = s * (half + unit);
                wall.openings.push_back(
                    {std::min(x0, x1), std::max(x0, x1), j * course, (j + 1) * course, false});
            }
        }
        Mesh wythe = geom_ops::make_brick_wall(key, wall);
        for (size_t i = 0; i < wythe.triangle_count(); i++) {
            auto& f = wythe.face_materials[i];
            if (f == mortar) {
                // make_brick_wall recesses the bed faces only. Recess the
                // transverse mortar face at exposed returns as well.
                for (int k = 0; k < 3; k++) {
                    float& u = wythe.positions[wythe.indices[i * 3 + k]].x;
                    u = clampf(u, -half + .012f, half - .012f);
                }
                continue;
            }
            float tint = wythe.attrs[wythe.indices[i * 3]].color_jitter;
            f = tint < -.79f ? clinker : (tint > .86f ? salmon : kiln);
        }
        Vec3 offset = Rng(key.child("stains")).unit_sphere() * 27;
        for (size_t i = 0; i < wythe.positions.size(); i++) {
            auto p = wythe.positions[i];
            auto& t = wythe.attrs[i];
            float run = 0;
            for (auto w : holes) {
                float below = w.z_min - p.z;
                if (below < 0 || w.z_min == 0) continue;
                float edge = std::min(std::abs(p.x - w.x_min), std::abs(p.x - w.x_max));
                float streak = 1 - smoothstep(.026f, .16f, edge);
                run = std::max(run, streak * std::exp(-1.8f * below));
            }
            float splash = std::exp(-p.z * 4);
            float patch = gradient_noise(offset + p * Vec3{1.57f, 1, 2.33f});
            float wash = gradient_noise(offset + p * Vec3{14, 1, 2.4f});
            run = saturate(run * (1 + .92f * wash));
            if (p.y > wall.thickness / 2 - .005f) {
                // Small spalls on the exposed arrises keep the bed lines from
                // reading as perfectly machined strips in grazing light.
                Vec3 q = p * 48 + offset;
                wythe.positions[i] +=
                    Vec3{gradient_noise(q), gradient_noise(q + Y), gradient_noise(q + Z)} * (.0036f * wear);
            }
            t.drip_factor = saturate(run * (.65f + wear) + .4f * splash);
            t.wear = saturate(wear * (.16f + .42f * splash + .77f * run - .36f * patch));
            t.moisture = saturate((.12f + env.moisture * .36f) * (splash + run));
            t.sky_exposure = .58f * (1 - smoothstep(height - .75f, height, p.z));
            t.color_jitter =
                clampf(t.color_jitter * .76f + wear * (1.28f * patch - 1.47f * run - .45f * splash), -1, 1);
            if (p.y < wall.thickness * .5f - wall.mortar_recess + .0002f)
                t.ao = .59f;
            else if (std::abs(wythe.normals[i].y) < .96f)
                t.curvature = .6f;
            t.ao *= 1 - .7f * run * wear;
        }
        append_mesh(a.mesh, wythe, a.frame * at(0, -wall.thickness / 2, 0));
        for (float s : {-1.f, 1.f})
            a.as(joint).box({s * (half - .068f), -.068f, height / 2}, {.112f, .112f, height}, mortar);

        // The inner leaf and plaster close the reveals around real openings.
        auto inside = a.as(rooms);
        float start = -half + .102f;
        auto infill = [&](float left, float right, float lo, float hi) {
            if (hi > lo && right > left)
                inside.box({(left + right) / 2, -.203f, (lo + hi) / 2}, {right - left, .19f, hi - lo},
                           concrete);
        };
        for (size_t i = 0; i < holes.size(); i++) {
            auto w = holes[i];
            infill(start, w.x_min, 0, height);
            infill(w.x_min, w.x_max, 0, w.z_min);
            infill(w.x_min, w.x_max, w.z_max, height);
            start = w.x_max;
            auto opening = a.local(at((w.x_min + w.x_max) / 2, 0, w.z_min));
            if (w.z_min == 0)
                entrance(opening.as(door));
            else
                window(opening.as(trim), key.child("window", i), w.x_max - w.x_min, w.z_max - w.z_min);
        }
        infill(start, half - .102f, 0, height);
    }

    void shell() {
        auto plinth = group("Board-formed footing", base);
        plinth.box({0, 0, (bed - .055f - .78f) / 2}, {2 * x + .055f, 2 * y + .055f, bed - .055f + .78f},
                   concrete, .016f);
        plinth.box({0, 0, bed - .032f}, {2 * x + .107f, 2 * y + .107f, .064f}, stone, .009f);
        auto inside = plinth.as(rooms);
        inside.box({0, 0, bed - .007f}, {2 * x - .43f, 2 * y - .43f, .041f}, dark);
        inside.box({0, 0, plate - .055f}, {2 * x - .29f, 2 * y - .29f, .12f}, shadow);
        inside.box({0, 0, bed + height / 2}, {2 * x - .44f, .146f, height}, shadow);
        for (float s : {-1.f, 1.f})
            inside.box({entry + s * 1.52f, 0, bed + height / 2}, {.128f, 2 * y - .38f, height}, shadow);

        auto light = [](float c, float w) -> Opening {
            return {c - w / 2, c + w / 2, 10 * course, 31 * course};
        };
        float bay = std::round(x * .63f / (unit / 2)) * (unit / 2);
        float end = std::round(y * .50f / (unit / 2)) * (unit / 2);
        masonry(group("Entrance elevation", brick, at(0, y, bed)), seed.child("front"), x, false,
                {light(-bay, 6 * unit),
                 {entry - 2.5f * unit, entry + 2.5f * unit, 0, 31 * course},
                 light(bay, 9 * unit)});
        masonry(group("Kitchen elevation", brick, at(0, -y, bed) * Mat4::rotation_z(kPi)), seed.child("back"),
                x, false, {light(-bay, 5 * unit), light(0, 8 * unit), light(bay, 6 * unit)});
        for (int s : {-1, 1})
            masonry(group("Gable wall", brick, at(s * x, 0, bed) * Mat4::rotation_z(-s * kHalfPi)),
                    seed.child("end", s + 1), y, true, {light(-end, 5 * unit), light(end, 5 * unit)});
    }

    void gables() {
        for (int s : {-1, 1}) {
            auto a =
                group("Board and batten attic", framing, at(s * x, 0, plate) * Mat4::rotation_z(-s * kHalfPi));
            Rng r(seed.child("siding", s + 1));
            int n = int(std::ceil(2 * y / .202f));
            float spacing = 2 * y / n;
            a.box({0, .008f, .024f}, {2 * y + .062f, .131f, .15f}, green, .006f);
            a.box({0, .062f, .094f}, {2 * y + .086f, .064f, .044f}, cream, .005f);
            for (int i = 0; i < n; i++) {
                float u = (i + .5f) * spacing - y;
                float h = ridge() - plate - pitch * std::abs(u) - .097f;
                a.box({u, -.021f, h / 2}, {spacing + .001f, .071f, h}, sage, .002f, r.range(-.94f, .94f));
                float b = h - pitch * spacing * .5f;
                if (i)
                    a.box({u - spacing / 2, .02f, b / 2}, {.042f, .039f, b}, sage, .003f, r.range(-.88f, .88f));
            }
            auto vent = a.local(at(0, .059f, .18f + .43f * y * pitch));
            vent.box({0, -.002f, 0}, {.732f, .045f, .712f}, shadow);
            for (float side : {-1.f, 1.f}) {
                vent.box({side * .381f, 0, 0}, {.078f, .103f, .796f}, cream, .005f);
                vent.box({0, 0, side * .363f}, {.842f, .112f, .076f}, cream, .005f);
            }
            for (int i = -4; i <= 4; i++)
                vent.local(at(0, .014f, i * .069f) * Mat4::rotation_x(-.54f))
                    .box({}, {.695f, .101f, .023f}, green, .003f);
        }
    }

    // Both roofs have the same pitch and eave line. In the sloped frame, v
    // measures horizontal run uphill. Their valleys are therefore 45° in plan.
    Mat4 slope(Vec3 along, Vec3 uphill, Vec3 origin) const {
        return Mat4::from_basis(along, uphill + Z * pitch, Z, origin);
    }

    template <class Valley> void roofing(Assembly a, Seed key, float lo, float hi, float run, Valley valley) {
        int count = int(std::round((hi - lo) / .456f));
        float spacing = (hi - lo) / count;
        for (int n = 0; n < count; n++) {
            Rng r(key.child("sheet", n));
            float left = lo + n * spacing, right = left + spacing;
            float tint = r.range(-.51f, .44f);
            float corrosion = wear * r.range(.29f, 1.26f);
            Vec3 origin = r.unit_sphere() * 41;
            Mesh sheet;
            sheet.default_part = roof;
            constexpr int cols = 16, rows = 44;
            for (int i = 0; i <= cols; i++) {
                float f = float(i) / cols, u = lerpf(left, right, f);
                float begin = valley(u);
                for (int j = 0; j <= rows; j++) {
                    float v = lerpf(begin, run, float(j) / rows);
                    float edge = std::exp(-7 * (v - begin));
                    float seam = std::pow(std::abs(2 * f - 1), 5.f);
                    Vec3 p = origin + Vec3{u * 9, v * 1.5f, 0};
                    float wash = gradient_noise(p) + .6f * gradient_noise(p * 3.9f);
                    float oxide = saturate(corrosion * (.14f + 1.23f * wash + .83f * edge + .57f * seam));
                    float wave = (.0024f * gradient_noise(p * .74f) + .0012f * wash) * (1 - seam);
                    float margin = std::min({u - lo, hi - u, v - begin, run - v});
                    float snow =
                        env.snow_load * (.064f + .023f * wash + .032f * edge) * smoothstep(0, .12f, margin);
                    sheet.positions.push_back({u, v, wave + snow});
                    SurfaceAttrs t;
                    t.wear = oxide;
                    t.drip_factor = oxide;
                    t.color_jitter = clampf(tint + .42f * wash - .34f * oxide, -1, 1);
                    sheet.attrs.push_back(t);
                    if (i == cols || j == rows) continue;
                    uint32_t k = i * (rows + 1) + j;
                    sheet.indices.insert(sheet.indices.end(),
                                         {k, k + rows + 1, k + 1, k + 1, k + rows + 1, k + rows + 2});
                    MaterialId mat = oxide > .83f ? rust : pan;
                    sheet.face_materials.insert(sheet.face_materials.end(), 2, mat);
                }
            }
            append_mesh(a.mesh, sheet, a.frame);
            float start = valley(left) + .013f;
            if (start >= run - .01f) continue;
            float len = run - start;
            a.box({left, start + len / 2, .016f}, {.012f, len, .044f}, pan, .002f, tint);
            a.box({left - .004f, start + len / 2, .039f}, {.023f, len, .012f}, pan, .002f, tint);
            for (float side : {-.105f, .105f}) {
                float u = (left + right) * .5f + side;
                float v = valley(u) + .023f;
                if (v < run) a.box({u, (v + run) / 2, .0015f}, {.016f, run - v, .006f}, pan, .0025f, tint);
            }
        }
    }

    void eaves(Assembly a, float lo, float hi, float run) {
        float mid = (hi + lo) / 2, len = hi - lo;
        a.box({mid, run / 2, -.025f}, {len, run, .042f}, lumber);
        a.box({mid, .036f, -.119f}, {len, .046f, .20f}, green, .004f);
        a.as(roof).box({mid, .009f, -.026f}, {len, .026f, .069f}, lead, .002f);
        int boards = int(std::ceil(overhang / .124f));
        float width = overhang / boards;
        for (int i = 0; i < boards; i++)
            a.box({mid, (i + .5f) * width, -.055f}, {len, width - .002f, .024f}, lumber, .003f, .2f * (i - 2));
        int bays = int(std::ceil(len / .562f));
        for (int i = 0; i < bays; i++) {
            float u = lo + (i + .5f) * len / bays;
            a.box({u, .523f, -.147f}, {.069f, .98f, .168f}, lumber, .004f);
        }
    }

    void rake(Assembly a, float u, float run) {
        a.box({u, run / 2, -.121f}, {.068f, run + .031f, .243f}, green, .006f);
        a.box({u, run / 2, -.187f}, {.082f, run + .036f, .043f}, cream, .003f);
        a.as(roof).box({u, run / 2, .008f}, {.117f, run + .051f, .043f}, lead, .004f);
        a.as(roof).box({u, run / 2, -.014f}, {.107f, run + .048f, .068f}, lead, .003f);
    }

    void roofs() {
        float half = x + verge, run = y + overhang;
        auto a = group("Main roof and intersecting porch gable", framing);
        for (int s : {-1, 1}) {
            auto main = a.local(slope(X, -s * Y, {0, s * run, eave()}));
            auto valley = [&](float u) { return s < 0 ? 0.f : std::max(0.f, porchHalf - std::abs(u - entry)); };
            roofing(main.as(roof), seed.child("main_roof", s + 1), -half, half, run, valley);
            if (s < 0)
                eaves(main, -half, half, run);
            else {
                eaves(main, -half, entry - porchHalf, run);
                eaves(main, entry + porchHalf, half, run);
                main.box({entry, (run + overhang) / 2, -.03f}, {2 * porchHalf, run - overhang, .045f}, lumber);
            }
            for (float side : {-1.f, 1.f}) {
                rake(main, side * half, run);
                for (float v = .27f; v < run; v += .79f)
                    main.box({side * (x + .17f), v, -.116f}, {.46f, .081f, .126f}, lumber, .004f);
            }
            auto metal = main.as(roof);
            metal.box({0, run - .091f, .058f}, {2 * half + .168f, .191f, .035f}, lead, .004f);
            for (float u = -half + .12f; u < half; u += .52f)
                metal.rod({u, run - .136f, .073f}, {u, run - .136f, .084f}, .011f, zinc, 8);

            float straight = projection - overhang;
            auto cross = a.local(slope(-Y, -s * X, {entry + s * porchHalf, y + projection, eave()}));
            roofing(cross.as(roof), seed.child("porch_roof", s + 1), 0, straight + porchHalf, porchHalf,
                    [=](float u) { return std::max(0.f, u - straight); });
            eaves(cross, 0, straight, porchHalf);
            cross.box({straight + porchHalf / 2, porchHalf / 2, -.028f}, {porchHalf, porchHalf, .042f}, lumber);
            rake(cross, 0, porchHalf);
            auto cap = cross.as(roof);
            cap.box({(straight + porchHalf) / 2, porchHalf - .09f, .057f},
                    {straight + porchHalf + .11f, .194f, .033f}, lead, .004f);
            cap.beam({straight, 0, .019f}, {straight + porchHalf, porchHalf, .019f}, .235f, .025f, lead);
        }
        a.as(roof).rod({-half - .092f, 0, ridge() + .07f}, {half + .092f, 0, ridge() + .07f}, .032f, lead, 20);
        a.as(roof).rod({entry, y + projection + .063f, eave() + porchHalf * pitch + .07f},
                       {entry, y + overhang - porchHalf, eave() + porchHalf * pitch + .07f}, .031f, lead, 20);
    }

    void chimney() {
        float cx = -x * .59f, cy = y * .37f;
        float foot = ridge() - pitch * cy, cap = ridge() + .68f;
        auto a = group("Corbelled double flue", stack, at(cx, cy, 0));
        float bottom = foot - .34f;
        a.box({0, 0, (bottom + cap) / 2}, {.879f, .541f, cap - bottom}, mortar);
        int courses = int(std::ceil((cap - bottom) / course));
        for (int i = 0; i < courses; i++) {
            Rng r(seed.child("flue", i));
            float h = cap - (i + .5f) * course;
            float out = i < 4 ? .02f * (4 - i) : 0;
            float hx = .447f + out, hy = .278f + out;
            for (int s : {-1, 1}) {
                // Stretchers and headers alternate around the corners.
                float len = hx - (i % 2) * .11f;
                int n = i % 2 ? 3 : 4;
                for (int j = 0; j < n; j++)
                    a.box({len * ((2 * j + 1.f) / n - 1), s * (hy - .055f), h},
                          {2 * len / n - .009f, .11f, .066f}, r.chance(.16f) ? clinker : clay, .004f,
                          r.range(-1, 1));
                float depth = hy - (1 - i % 2) * .11f;
                for (int j = 0; j < n - 1; j++)
                    a.box({s * (hx - .055f), depth * ((2 * j + 1.f) / (n - 1) - 1), h},
                          {.11f, 2 * depth / (n - 1) - .009f, .066f}, clay, .004f, r.range(-1, 1));
            }
            if (out) a.box({0, 0, h}, {2 * hx - .014f, 2 * hy - .014f, course}, mortar);
        }
        auto flashing = a.as(roof).local(slope(X, -Y, {0, 0, foot}));
        flashing.box({0, 0, .044f}, {1.18f, .89f, .024f}, lead, .005f);
        flashing.box({0, 0, .129f}, {.963f, .626f, .161f}, lead, .006f);
        flashing.box({0, 0, .21f}, {.989f, .655f, .042f}, steel, .005f);
        a.box({0, 0, cap + .06f}, {1.155f, .829f, .133f}, concrete, .015f);
        for (float side : {-1.f, 1.f}) {
            float u = side * .235f;
            a.rod({u, 0, cap + .112f}, {u, 0, cap + .33f}, .149f, clinker, 24);
            a.rod({u, 0, cap + .288f}, {u, 0, cap + .345f}, .163f, clay, 24);
            a.rod({u, 0, cap + .345f}, {u, 0, cap + .35f}, .131f, shadow, 24);
            for (float dx : {-.12f, .12f})
                a.rod({u + dx, 0, cap + .321f}, {u + dx, 0, cap + .51f}, .012f, rust);
            append_mesh(a.mesh, geom_ops::make_cylinder(.213f, .061f, .069f, 20, 1, steel, stack),
                        a.frame * at(u, 0, cap + .495f));
        }
    }

    void doorstep(Assembly a) {
        a.box({0, .429f, .014f}, {.896f, .501f, .03f}, dark, .009f);
        for (int i = 0; i < 24; i++)
            a.box({0, .21f + .019f * i, .029f}, {.853f, .0185f, .013f}, mat_id(B::PineDuffLitter), .003f);

        // Two frost-worn pots. Folded blades and seed heads rise from the
        // soil in the pot rather than from the floor of the porch.
        auto ochre = finish(B::DryGrass, "ochre_ray_florets", {.71, .318, .031}, .53, .7, {.38, .12, .016});
        auto leaf = mat_id(B::LiveGrass);
        for (int i = 0; i < 2; i++) {
            auto pot = a.local(at(i ? -.89f : .914f, i ? .336f : .598f, 0) * Mat4::scale(i ? .77f : 1.f));
            append_mesh(a.mesh, geom_ops::make_cylinder(.137f, .207f, .317f, 32, 1, clay, porch), pot.frame);
            pot.rod({0, 0, .266f}, {0, 0, .329f}, .219f, clay, 32);
            pot.rod({0, 0, .328f}, {0, 0, .33f}, .189f, mat_id(B::DampSoil), 32);
            pot.rod({0, 0, 0}, {0, 0, .024f}, .154f, clinker, 32);
            if (env.burn_severity > .56f) continue;
            for (int j = 0; j < 24; j++) {
                Rng r(seed.child("pot", i).child(j));
                Vec2 d = r.disk();
                Vec3 root{.112f * d.x, .112f * d.y, .319f};
                Vec3 mid = root + Vec3{d.x * .081f, d.y * .081f, r.range(.077f, .166f)};
                Vec3 top = mid + Vec3{d.x * .072f, d.y * .072f, r.range(.093f, .249f)};
                pot.rod(root, mid, .0039f, leaf, 5);
                pot.rod(mid, top, .0023f, leaf, 5);
                Mesh leaves;
                leaves.default_material = leaf;
                leaves.default_part = weeds;
                for (int k = 0; k < 6; k++) {
                    Vec3 p = k < 3 ? lerp(root, mid, .35f + .21f * k) : lerp(mid, top, .24f * (k - 3));
                    float phi = j + 2.4f * k;
                    Vec3 dir{std::cos(phi), std::sin(phi), 0}, side = cross(dir, Z) * r.range(.012f, .027f);
                    float len = r.range(.065f, .145f);
                    Vec3 center = p + dir * (len * .44f) + Z * .036f;
                    uint32_t n = leaves.positions.size();
                    leaves.positions.insert(leaves.positions.end(),
                                            {p, center + side, center + Z * .009f, center - side,
                                             p + dir * len + Z * r.range(-.034f, .064f)});
                    leaves.indices.insert(leaves.indices.end(), {n, n + 1, n + 2, n, n + 2, n + 3, n + 1, n + 4,
                                                                 n + 2, n + 2, n + 4, n + 3});
                }
                append_mesh(a.mesh, leaves, pot.frame, r.range(-.88f, .36f));
                if (j % 2 || env.snow_load > .14f || env.season < .28f || env.season > .78f) continue;
                auto bloom = pot.local(Mat4::translation(top) * Mat4::rotation_x(r.range(-1.22f, .48f)) *
                                       Mat4::rotation_y(r.range(-.93f, .93f)));
                for (int k = 0; k < 11; k++) {
                    auto petal = bloom.local(Mat4::rotation_z(k * kTwoPi / 11) * Mat4::rotation_y(.22f));
                    petal.box({.019f, 0, 0}, {.024f, .009f, .003f}, ochre, .001f);
                }
                bloom.rod({0, 0, -.003f}, {0, 0, .009f}, .011f, dark, 10);
            }
        }
    }

    void portico() {
        auto a = group("Timber entry porch", porch, at(entry, y, 0));
        Rng r(seed.child("deck"));
        float post = 1.359f, outer = 1.692f, deck = bed - .026f;
        float tie = eave() - .137f;
        auto steps = a.as(base);
        steps.box({0, .87f, .123f}, {2.969f, 1.786f, .61f}, concrete, .015f);
        for (int i = 0; i < 13; i++)
            a.box({0, .069f + i * .141f, deck - .037f}, {3.073f, .137f, .074f}, lumber, .004f,
                  r.range(-.78f, .61f));
        doorstep(a.local(at(0, 0, deck)));
        for (float u : {-1.456f, -.731f, .731f, 1.456f})
            for (int i = 0; i < 13; i++) {
                float v = .069f + i * .141f;
                a.rod({u, v, deck - .002f}, {u, v, deck + .001f}, .006f, steel, 7);
            }
        a.box({0, 1.783f, deck - .131f}, {3.041f, .072f, .133f}, lumber, .005f);
        for (int i = 0; i < 2; i++) {
            float h = (2 - i) * deck / 3;
            steps.box({0, 1.982f + .349f * i, h / 2 - .08f}, {1.75f + .122f * i, .366f, h + .16f}, concrete,
                      .016f);
            steps.box({0, 1.996f + .351f * i, h - .018f}, {1.798f + .128f * i, .383f, .053f}, stone, .009f);
        }
        for (float s : {-1.f, 1.f}) {
            float u = s * post;
            a.box({u, outer, (tie + deck) / 2}, {.165f, .17f, tie - deck}, lumber, .006f);
            a.box({u, outer, deck + .124f}, {.209f, .211f, .245f}, green, .005f);
            a.box({u, outer, deck + .256f}, {.223f, .229f, .044f}, lumber, .005f);
            a.box({u, outer, tie - .162f}, {.219f, .221f, .083f}, lumber, .006f);
            a.box({u, .864f, tie - .032f}, {.16f, 1.865f, .197f}, lumber, .005f);
            a.beam({u, outer, tie - .692f}, {s * .734f, outer, tie - .052f}, .121f, .14f, lumber);
            a.beam({u, outer, tie - .692f}, {u, 1.039f, tie - .064f}, .125f, .136f, lumber);
            a.beam({s * 1.61f, outer, eave() - .032f}, {0, outer, eave() + pitch * porchHalf - .16f}, .151f,
                   .162f, lumber);
            a.beam({s * 1.031f, outer, tie + .07f}, {0, outer, tie + pitch * 1.44f}, .105f, .105f, lumber);
            for (int j = 0; j < 4; j++) {
                float v = outer - j * .525f;
                a.beam({s * (porchHalf - .059f), v, eave() - .094f}, {0, v, eave() + porchHalf * pitch - .146f},
                       .071f, .14f, lumber);
            }
            for (float z : {tie - .596f, tie - .047f, deck + .165f})
                a.rod({u, outer + .082f, z}, {u, outer + .114f, z}, .022f, steel, 8);
            for (float z : {deck + .165f, deck + .759f})
                a.box({u, .805f, z}, {.112f, 1.61f, .084f}, green, .005f);
            a.box({u, .805f, deck + .818f}, {.147f, 1.61f, .049f}, lumber, .006f);
            for (int j = 0; j < 10; j++)
                a.box({u, .092f + j * .153f, deck + .466f}, {.045f, .045f, .563f}, sage, .003f);
        }
        a.box({0, outer, tie - .021f}, {3.084f, .181f, .205f}, lumber, .006f);
        float top = eave() + pitch * porchHalf - .121f;
        a.box({0, outer, (tie + top) / 2}, {.147f, .147f, top - tie}, lumber, .005f);
        a.box({0, .94f, top - .035f}, {.149f, 1.96f, .224f}, lumber, .005f);
        a.box({0, outer + .1f, tie}, {.139f, .026f, .21f}, steel, .004f);
        for (float dz : {-.067f, .063f})
            a.rod({0, outer + .11f, tie + dz}, {0, outer + .128f, tie + dz}, .017f, zinc, 8);
    }

    void gutters() {
        auto a = group("Half-round gutters and shoes", drains);
        TubeGraph pipe;
        pipe.name = "Downspouts";
        float z = eave() - .091f;
        auto trough = [&](Assembly b, float lo, float hi) {
            float mid = (lo + hi) / 2;
            for (int i = 0; i < 10; i++) {
                float ang = (i - 4.5f) * kPi / 10;
                b.local(Mat4::rotation_x(ang)).box({mid, 0, -.073f}, {hi - lo, .025f, .006f}, lead);
            }
            for (float d : {-.073f, .073f}) b.rod({lo, d, 0}, {hi, d, 0}, .009f, lead);
            for (float end : {lo, hi}) b.box({end, 0, -.035f}, {.007f, .148f, .073f}, lead, .002f);
            for (float u = lo + .27f; u < hi - .08f; u += .713f)
                b.box({u, -.009f, -.014f}, {.027f, .167f, .009f}, zinc, .002f);
        };
        for (int s : {-1, 1}) {
            auto side = a.local(at(0, s * (y + overhang + .061f), z));
            float limit = x + verge;
            if (s < 0)
                trough(side, -limit, limit);
            else {
                trough(side, -limit, entry - porchHalf - .043f);
                trough(side, entry + porchHalf + .043f, limit);
            }
            auto porchEdge =
                a.local(at(entry + s * (porchHalf + .059f), y + overhang, z) * Mat4::rotation_z(kHalfPi));
            trough(porchEdge, 0, projection - overhang);
            for (int end : {-1, 1}) {
                float u = end * (x - .239f);
                auto b = a.local(at(u, s * y, 0) * Mat4::scale({1, float(s), 1}));
                int parent = -1;
                constexpr float start = overhang + .061f;
                for (Vec3 p : {Vec3{0, start, z - .043f},
                               {0, start, z - .21f},
                               {0, start - .04f, z - .275f},
                               {0, .175f, z - .48f},
                               {0, .116f, z - .55f},
                               {0, .116f, z - .68f},
                               {0, .116f, .476f},
                               {0, .116f, .359f},
                               {0, .141f, .281f},
                               {0, .21f, .224f},
                               {0, .389f, .158f}}) {
                    parent = pipe.add_node({b.frame.transform_point(p), .046f, parent, lead, drains});
                }
                b.rod({0, start, z - .176f}, {0, start, z - .034f}, .059f, lead);
                for (float h : {.477f, 1.643f, z - .673f}) {
                    b.rod({0, .116f, h}, {0, .116f, h + .036f}, .052f, h < 1 && wear > .41f ? rust : zinc);
                    b.box({0, .048f, h + .018f}, {.154f, .103f, .038f}, lead, .003f);
                }
                append_mesh(b.mesh, geom_ops::make_hollow_cylinder(.043f, .048f, .041f, 20, 1, lead, drains),
                            b.frame * at(0, .36f, .169f) * Mat4::rotation_x(-1.925f));
                b.box({0, .583f, .009f}, {.359f, .74f, .099f}, concrete, .015f);
                for (float d : {-.159f, .159f}) b.box({d, .527f, .071f}, {.046f, .61f, .064f}, concrete, .01f);
            }
        }
        TubeMeshOptions opt;
        opt.subdivisions_per_segment = 4;
        opt.cap_tips = false;
        append_mesh(a.mesh, geom_ops::mesh_tube_graph(pipe, opt, seed.child("drains")));
        asset.skeletons.push_back(std::move(pipe));
    }

    // Local bunchgrass clumps carry both fresh blades and straw. Seed heads
    // sit on independent, arching culms above the main mass of the plant.
    Prototype tuft(Seed key, bool dry) {
        Prototype p;
        p.name = dry ? "Cured fescue" : "Green fescue";
        p.curves.resize(2);
        for (int k = 0; k < 2; k++) {
            p.curves[k].type = CurveSet::CurveType::FlatLinear;
            p.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            p.curves[k].part = weeds;
        }
        Rng r(key);
        for (int i = 0; i < 88; i++) {
            float angle = r.uniform() * kTwoPi;
            Vec3 dir{std::cos(angle), std::sin(angle), 0};
            float d = std::sqrt(r.uniform());
            Vec3 root = dir * (d * .069f) - Z * .016f;
            float h = r.range(.14f, .385f) * (1 - .26f * d);
            float w = r.range(.0011f, .0033f);
            Vec3 bow = (dir * (.22f + .65f * d) + X * .13f) * h;
            bool straw = r.chance(dry ? .91f : .13f + .31f * d);
            p.curves[straw].add_strand({root, root + Z * (.49f * h) + bow * .15f,
                                        root + Z * (.81f * h) + bow * .54f,
                                        root + Z * ((1.02f - .53f * d * d) * h) + bow},
                                       {w, .89f * w, .61f * w, .00011f}, r.range(-1, .69f));
        }
        for (int j = 0; j < 8; j++) {
            Vec2 lean = r.disk() * .137f;
            Vec3 top{lean.x + .043f, lean.y, r.range(.231f, .49f)};
            Vec3 tip = top + normalize(top) * r.range(.056f, .11f);
            auto& stalks = p.curves[1];
            stalks.add_strand({-Z * .01f, top * Vec3{.32f, .32f, .55f}, top, tip},
                              {.0014f, .0011f, .0009f, .00031f}, -.51f);
            for (int n = 0; n < 10; n++) {
                Vec3 root = lerp(top, tip, .09f * n);
                Vec3 head = root + Vec3{r.range(-.011f, .011f), r.range(-.011f, .011f), .022f};
                stalks.add_strand({root, head, head + Z * .01f}, {.0004f, .00153f, .0001f},
                                  r.range(-.6f, .69f));
            }
        }
        return p;
    }

    void apron() {
        constexpr int variants = 9;
        std::array<InstanceGroup, variants> grass, gravel;
        for (int i = 0; i < variants; i++) {
            grass[i].prototype_index = asset.add_prototype(tuft(seed.child("fescue", i), i >= 4));
            Prototype p;
            p.name = "Crushed rock";
            RockOptions opt;
            opt.subdivisions = 1;
            opt.material = mat_id(i % 3 ? B::SierraGranite : B::GravelRoad);
            opt.part = yard;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), opt));
            for (auto& t : p.meshes[0].attrs) t.height_above_ground = 0;
            gravel[i].prototype_index = asset.add_prototype(std::move(p));
        }
        auto strip = [&](Seed key, Mat4 frame, float len, float width) {
            for (int i = 0; i < int(len * 490); i++) {
                Rng r(key.child("chip", i));
                float u = r.range(-len / 2, len / 2);
                float v = std::abs(r.normal(.35f * width, .287f * width));
                if (v > width * 1.14f) continue;
                Vec3 p = frame.transform_point({u, v, 0});
                float patch = gradient_noise(p * 4.3f);
                if (r.uniform() > .81f + patch) continue;
                float radius = r.range(.007f, .032f) + .054f * std::pow(r.uniform(), 13.f);
                InstanceState st;
                st.tint_scale = Vec3(r.range(.36f, 1.09f));
                st.moisture = .23f * saturate(1 - v * 3);
                auto xf = frame * at(u, v, radius * .05f) * Mat4::rotation_z(r.uniform() * kTwoPi);
                gravel[r.range_int(0, variants - 1)].add(
                    xf * Mat4::scale({radius, radius * r.range(.53f, .98f), radius * r.range(.31f, .69f)}), st);
            }
            for (int i = 0; i < int(len * 34); i++) {
                Rng r(key.child("grass", i));
                float u = r.range(-len / 2, len / 2);
                float v = r.chance(.24f) ? r.range(.048f, .19f) : r.range(.31f * width, 1.16f * width);
                Vec3 p = frame.transform_point({u, v, 0});
                if (std::abs(std::abs(p.x) - (x - .239f)) < .229f && std::abs(p.y) - y < .94f) continue;
                float patch = gradient_noise(p * 1.72f) + .41f * gradient_noise(p * 7.2f);
                if (r.uniform() > .56f + 1.39f * patch) continue;
                bool live = r.chance(.327f + .73f * env.moisture + .4f * patch);
                float h = clampf(r.range(.22f, .88f) + .83f * patch, .16f, 1.28f);
                h *= 1 - .78f * saturate(env.burn_severity);
                float spread = r.range(.68f, 1.24f) * h;
                auto xf = frame * at(u, v, 0) * Mat4::rotation_z(r.uniform() * kTwoPi);
                InstanceState st;
                st.tint_scale = Vec3(r.range(.48f, 1.11f));
                grass[live ? r.range_int(0, 3) : r.range_int(4, 8)].add(xf * Mat4::scale({spread, spread, h}),
                                                                        st);
            }
        };
        for (int s : {-1, 1}) {
            strip(seed.child("rake", s + 1), at(s * x, 0, 0) * Mat4::rotation_z(-s * kHalfPi), 2 * y + .72f,
                  .86f);
            float start = entry + s * 1.519f;
            strip(seed.child("front_strip", s + 1), at((start + s * x) / 2, y, 0), x - s * start, 1.02f);
            strip(seed.child("porch_edge", s + 1), at(start, y + .92f, 0) * Mat4::rotation_z(-s * kHalfPi),
                  1.87f, .73f);
            strip(seed.child("path_edge", s + 1),
                  at(entry + s * .957f, y + 2.532f, 0) * Mat4::rotation_z(-s * kHalfPi), 1.53f, .35f);
        }
        strip(seed.child("rear_strip"), at(0, -y, 0) * Mat4::rotation_z(kPi), 2 * x, .969f);
        for (auto& g : grass)
            if (g.count()) asset.instances.push_back(std::move(g));
        for (auto& g : gravel)
            if (g.count()) asset.instances.push_back(std::move(g));

        auto path = group("Split granite approach", yard, at(entry, y, 0));
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("paver", i));
            RockOptions opt;
            opt.subdivisions = 2;
            opt.fracture_strength = .174f;
            opt.part = yard;
            auto flag = geom_ops::make_displaced_rock(seed.child("flag", i), {.67f, .261f, .137f}, opt);
            for (auto& p : flag.positions) p.z = std::min(p.z, .063f + .007f * gradient_noise(p * 15));
            geom_ops::compute_normals(flag);
            geom_ops::compute_tangents(flag);
            append_mesh(path.mesh, flag,
                        path.frame * at(r.range(-.1f, .1f) + i * .048f, 2.742f + i * .437f, -.004f) *
                            Mat4::rotation_z(r.range(-.116f, .116f)),
                        r.range(-.7f, .38f));
        }
    }

    void billet(Assembly a, Rng& r, float radius, float len) {
        // Distort both cambium and end grain with the same radial field.
        constexpr int sides = 19;
        float phase = r.uniform() * kTwoPi;
        float flat = r.range(.32f, 1.05f);
        auto piece = [&](float scale, float start, float depth, MaterialId material, float tint) {
            Mesh m = geom_ops::make_cylinder(radius, radius, depth, sides, 1, material, fuel);
            for (auto& v : m.positions) {
                float angle = std::atan2(v.y, v.x);
                float ring =
                    scale * (1 + .043f * std::sin(3 * angle + phase) + .064f * std::cos(7 * angle + phase));
                v.x = std::min(v.x, flat * radius) * ring;
                v.y *= ring;
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            append_mesh(a.mesh, m, a.frame * at(0, start, 0) * Mat4::rotation_x(-kHalfPi), tint);
        };
        piece(1, -len / 2, len, mat_id(B::PonderosaBarkOuter), r.range(-.82f, .89f));
        piece(.905f, len / 2 - .005f, .006f, r.chance(.23f) ? mat_id(B::PonderosaSapwood) : lumber,
              r.range(-1, .31f));
        for (int i = 0; i < 3; i++) {
            float angle = phase + i * 2.26f;
            Vec3 dir{std::min(flat, std::cos(angle)), 0, std::sin(angle)};
            Vec3 center = Y * (len / 2 + .0012f);
            a.rod(center + dir * (radius * r.range(.14f, .62f)), center + dir * (radius * .93f),
                  r.range(.00037f, .00151f), dark, 5);
        }
    }

    void firewood() {
        auto a = group("Cordwood on sleepers", fuel, at(x * .59f, y + .35f, 0));
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * .128f, .071f}, {1.68f, .104f, .17f}, lumber, .006f);
            a.local(at(s * .827f, 0, .345f) * Mat4::rotation_y(s * .046f))
                .box({}, {.067f, .109f, .842f}, lumber, .004f);
        }
        for (int j = 0; j < 6; j++) {
            Rng r(seed.child("stack_row", j));
            float u = -.786f + .032f * (j % 2) + .206f * std::max(0, j - 3);
            while (u < .69f - .119f * std::max(0, j - 3)) {
                float radius = r.range(.052f, .087f);
                float h = .212f + .113f * j + r.range(-.014f, .014f);
                auto log =
                    a.local(at(u + radius, r.range(-.04f, .032f), h) *
                            Mat4::rotation_x(r.range(-.055f, .055f)) * Mat4::rotation_y(r.uniform() * kPi));
                float len = r.range(.386f, .493f);
                billet(log, r, radius, len);
                u += radius * 1.92f;
            }
        }
    }

    void ground() {
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.half_extents = {x + 1.27f, y + 1.31f, 1};
        pad.blend_width = 3.2f;
        asset.cutouts.push_back(pad);
        pad.center = {entry, y + 1.985f, 0};
        pad.half_extents = {1.72f, 2.02f, 1};
        asset.cutouts.push_back(pad);
        apron();
        firewood();
        asset.terrain_hint.preferred_target_z = 2.31f;
        asset.terrain_hint.patch_radius = 50;
        asset.terrain_hint.accent_radius = 28;
        asset.terrain_hint.grass_density = 9.f;
        asset.terrain_hint.slope_deg = 1.42f;
        asset.terrain_hint.relief_amplitude = .61f;
    }

    void build() {
        shell();
        gables();
        portico();
        roofs();
        chimney();
        gutters();
        ground();
        for (auto& m : asset.meshes) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                auto& t = m.attrs[i];
                auto p = m.positions[i];
                t.height_above_ground = p.z;
                t.wear = saturate(t.wear + .09f * wear);
                if (p.z < plate && std::abs(p.x) < x && std::abs(p.y) < y) t.sky_exposure *= .21f;
                if (p.z < eave() - .25f && p.y >= y && p.y < y + projection &&
                    std::abs(p.x - entry) < porchHalf) {
                    float edge = std::min(y + projection - p.y, porchHalf - std::abs(p.x - entry));
                    t.sky_exposure *= 1 - .93f * smoothstep(0, .66f, edge);
                }
            }
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "weathered_brick_house";
    asset.category = "building";
    // Keep both faces on the same bond grid when the footprint changes.
    auto span = [&](const char* key, float nominal, float lo, float hi) {
        return unit * .5f * std::round(clampf(params.get_float(key, nominal), lo, hi) / unit);
    };
    Cottage cottage{asset,
                    seed,
                    env,
                    span("width", 9, 8.1f, 9.9f),
                    span("depth", 6.75f, 6.075f, 7.425f),
                    clampf(params.get_float("pitch", .625f), .49f, .75f),
                    saturate(.47f * env.age + .53f * env.weathering)};
    cottage.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "weathered_brick_house", "building",
    "Sierra caretaker cottage with fired-clay running bond, divided lights and a cross-gabled steel roof",
    generate)
