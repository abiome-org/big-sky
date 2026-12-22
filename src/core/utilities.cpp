#include "world_internal.hpp"

#include "sierra/structure_gen.hpp"

namespace sierra::tile {
namespace {
constexpr PartId infrastructure = 13;

float pin(int i, int count) {
    return (i - (count - 1) * .5f) * .85f;
}

// Sample along the length of the grain so checks are continuous around the UV
// seam. The end rings stay circular where the end grain meets the shaft.
void weather_timber(Mesh& shaft, int sides, int rings) {
    for (int row = 0; row <= rings; ++row) {
        float v = float(row) / rings;
        for (int column = 0; column <= sides; ++column) {
            int i = row * (sides + 1) + column;
            auto& p = shaft.positions[i];
            auto& attr = shaft.attrs[i];
            Vec3 radial = normalize(Vec3{p.x, p.y, 0});
            float grain = gradient_noise(radial * 5 + Vec3{0, 0, p.z * .64f});
            float check = smoothstep(.65f, .94f, value_noise(radial * 8 + Vec3{0, 0, p.z * .85f}));
            float end = smoothstep(0, .04f, std::min(v, 1 - v));
            p += radial * ((.006f * grain - .005f * check) * end);
            attr.height_above_ground = p.z - .45f;
            attr.moisture = .6f * (1 - smoothstep(0, .75f, attr.height_above_ground));
            attr.color_jitter = clampf(2 * grain - check, -1.f, 1.f);
            attr.ao = 1 - .8f * check;
            attr.drip_factor = check;
        }
    }
    geom_ops::compute_normals(shaft);
    for (int row = 0; row <= rings; ++row) {
        int i = row * (sides + 1);
        auto& n = shaft.normals;
        n[i] = n[i + sides] = normalize(n[i] + n[i + sides]);
    }
    geom_ops::compute_tangents(shaft);
}

void make_pole(AssetGeometry& a, float height, float radius, int count, bool lamp, bool detail, bool timber,
               MaterialId shaft, MaterialId steel, MaterialId ceramic) {
    using namespace geom_ops;
    auto& m = a.meshes.emplace_back();
    float top = height - (count ? .25f : 0);
    auto tube = [&](Vec3 base, float r0, float r1, float length, MaterialId mat, int n = 12) {
        append_mesh(m, make_cylinder(r0, r1, length, n, 1, mat, infrastructure), Mat4::translation(base));
    };
    auto block = [&](Vec3 center, Vec3 half, MaterialId mat, float bevel) {
        auto shape = detail ? make_beveled_box(half, bevel, mat, infrastructure)
                            : make_box(half, mat, infrastructure);
        append_mesh(m, shape, Mat4::translation(center));
    };
    if (detail && timber) {
        constexpr int sides = 40;
        int rings = int(clampf(std::ceil(height / .14f), 2, 192));
        auto trunk = make_cylinder(radius, .085f, top + .45f, sides, rings, shaft, infrastructure);
        weather_timber(trunk, sides, rings);
        append_mesh(m, trunk, Mat4::translation({0, 0, -.45f}));
    } else {
        tube({0, 0, -.45f}, radius, .085f, top + .45f, shaft, detail ? 24 : 10);
    }
    if (count) {
        float reach = pin(count - 1, count) + .16f;
        block({0, 0, top}, {reach, .065f, .069f}, shaft, .007f);
        if (detail) {
            auto bolt = [&](float x, float z, float half) {
                auto through = Mat4::translation({x, -half, z}) * Mat4::rotation_x(-kPi * .5f);
                append_mesh(m, make_cylinder(.01f, .01f, 2 * half, 8, 1, steel, infrastructure), through);
                for (float side : {-1.f, 1.f}) {
                    auto end = Mat4::translation({x, side * (half - .01f), z}) *
                               Mat4::rotation_x(-side * kPi * .5f);
                    append_mesh(m, make_cylinder(.023f, .023f, .018f, 6, 1, steel, infrastructure), end);
                }
            };
            bolt(0, top - .025f, .095f);
            if (count > 1) {
                bolt(0, top - .59f, .102f);
                for (float side : {-1.f, 1.f}) {
                    float x = .72f * reach * side;
                    auto brace = Vec3{x, 0, .59f};
                    auto xf = Mat4::translation(Vec3{0, .08f, top - .59f} + brace * .5f) *
                              Mat4::rotation_y(std::atan2(brace.x, brace.z));
                    append_mesh(m, make_box({.026f, .006f, length(brace) * .5f}, steel, infrastructure), xf);
                    bolt(x, top, .08f);
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            float x = pin(i, count);
            tube({x, 0, top + .067f}, .024f, .024f, .12f, steel);
            tube({x, 0, height - .127f}, .046f, .035f, .128f, ceramic);
            if (detail) {
                for (int j = 0; j < 3; ++j)
                    tube({x, 0, height - .12f + .037f * j}, .077f, .043f, .022f, ceramic, 18);
                tube({x, 0, height - .016f}, .048f, .048f, .012f, steel);
            }
        }
    }
    if (lamp) {
        float z = top - (count ? 2.3f : .32f);
        float r = lerpf(radius, .085f, (z + .45f) / (top + .45f));
        tube({0, 0, z - .08f}, r + .007f, r + .007f, .16f, steel);
        auto& mast = a.curves.emplace_back();
        mast.type = CurveSet::CurveType::RoundBSpline;
        mast.material = steel;
        mast.part = infrastructure;
        mast.add_strand({{0, 0, z}, {.23f, 0, z + .08f}, {.8f, 0, z + .66f}, {1.46f, 0, z + .74f},
                         {2, 0, z + .76f}, {2.1f, 0, z + .76f}},
                        {.052f, .048f, .04f, .036f, .034f, .034f});
        block({2.32f, 0, z + .77f}, {.37f, .165f, .077f}, steel, .045f);
        block({2.42f, 0, z + .686f}, {.21f, .13f, .023f}, ceramic, .016f);
    }
    a.bounds = compute_asset_bounds(a);
}

// A uniformly loaded, shallow span is parabolic. Uniform B-splines reproduce
// a quadratic with a constant 1/3-knot variance. Subtract that bias and extend
// the control polygon one knot at each end to land exactly on both pins.
void wire(CurveSet& c, Vec3 a, Vec3 b, float sag, float radius) {
    constexpr int segments = 4;
    uint32_t base = c.vertices.size();
    for (int i = -1; i <= segments + 1; ++i) {
        float t = float(i) / segments;
        Vec3 p = a + (b - a) * t;
        p.z -= 4 * sag * (t * (1 - t) + 1.f / (3 * segments * segments));
        c.vertices.emplace_back(p, radius);
    }
    for (int i = 0; i < segments; ++i) c.indices.push_back(base + i);
}
// Fittings and overhead lines ----------------------------------------------------------------------------------------

using structgen::Frame;
using structgen::make_grid;
using D = MicroDetailType;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};

struct Finish {
    std::string_view name;
    B base;
    Vec3 rgb;
    float nir, roughness;
    D detail;
    float bump, scale;
};
constexpr Finish kFinishes[] = {
    {"steel", B::GalvanizedSteel, {.27f, .28f, .28f}, .29f, .47f, D::CorrugatedMetal, .03f, 54},
    {"tank", B::GalvanizedSteel, {.25f, .27f, .275f}, .3f, .5f, D::StuccoTrowel, .015f, 90},
    {"black", B::DarkInterior, {.018f, .018f, .019f}, .03f, .55f, D::None, 0, 1},
    {"porcelain", B::DarkInterior, {.115f, .05f, .028f}, .12f, .2f, D::None, 0, 1},
    {"fibre", B::DarkInterior, {.32f, .3f, .25f}, .4f, .4f, D::None, 0, 1},
    {"copper", B::GalvanizedSteel, {.17f, .085f, .045f}, .25f, .5f, D::None, 0, 1},
    {"meter_grey", B::DarkPaintedWood, {.36f, .37f, .355f}, .42f, .55f, D::StuccoTrowel, .02f, 120},
    {"dish_white", B::DarkPaintedWood, {.55f, .55f, .52f}, .58f, .45f, D::None, 0, 1},
    {"guard_yellow", B::DarkPaintedWood, {.62f, .4f, .012f}, .62f, .42f, D::None, 0, 1},
    {"red", B::DarkPaintedWood, {.32f, .025f, .018f}, .5f, .5f, D::None, 0, 1},
    {"tape_blue", B::DarkPaintedWood, {.02f, .07f, .24f}, .3f, .4f, D::None, 0, 1},
    {"cord", B::LimeMortar, {.4f, .37f, .3f}, .48f, .9f, D::None, 0, 1},
    {"rope", B::LimeMortar, {.33f, .245f, .135f}, .44f, .95f, D::StuccoTrowel, .1f, 160},
    {"peg", B::WeatheredTimber, {.36f, .25f, .14f}, .48f, .85f, D::None, 0, 1},
};
MaterialId finish(Builder& b, std::string_view name) {
    if (!b.tile.passes.materials) return mat_id(B::DefaultNeutral);
    auto [it, fresh] = b.materials.try_emplace("utility/" + std::string(name));
    if (!fresh) return it->second;
    auto& f = *std::find_if(std::begin(kFinishes), std::end(kFinishes), [&](auto& x) { return x.name == name; });
    auto& lib = b.tile.scene.materials;
    auto m = lib.get(mat_id(f.base));
    m.name = it->first;
    m.mat_class = MaterialClass::OpaqueDielectric;
    m.reflectance = Spectrum12::from_rgb_and_nir(f.rgb, f.nir);
    m.roughness = f.roughness;
    m.metallic = 0;
    m.micro_detail = f.detail;
    m.bump_strength = f.bump;
    m.bump_scale = f.scale;
    m.weathering_tint = f.rgb * .5f + Vec3{.04f, .033f, .024f};
    m.coat_roughness = std::max(.6f, m.coat_roughness);
    return it->second = lib.register_material(std::move(m));
}
// Lamps burn by day as well, dimly enough to show their colour.
MaterialId bulb(Builder& b) {
    if (!b.tile.passes.materials) return mat_id(B::DefaultNeutral);
    auto [it, fresh] = b.materials.try_emplace("utility/bulb");
    if (!fresh) return it->second;
    PhysicalMaterial m;
    m.name = it->first;
    m.reflectance = Spectrum12::from_rgb_and_nir({.68f, .6f, .42f}, .6f);
    m.roughness = .14f;
    m.roughness_variation = 0;
    return it->second = b.tile.scene.materials.register_material(std::move(m));
}
MaterialId cloth(Builder& b) {
    if (!b.tile.passes.materials) return mat_id(B::DefaultNeutral);
    auto [it, fresh] = b.materials.try_emplace("utility/cloth");
    if (!fresh) return it->second;
    auto& lib = b.tile.scene.materials;
    auto m = lib.get(mat_id(B::DarkInterior));
    m.name = it->first;
    m.mat_class = MaterialClass::ThinFoliage;
    m.micro_detail = D::MembraneRoof;
    m.reflectance = Spectrum12::from_rgb_and_nir({.6f, .59f, .565f}, .62f);
    m.transmittance = Spectrum12::from_rgb_and_nir({.13f, .125f, .115f}, .16f);
    m.roughness = .9f;
    m.coat_roughness = .85f;
    m.bump_strength = .03f;
    m.bump_scale = 110;
    m.weathering_tint = {.17f, .125f, .078f};
    return it->second = lib.register_material(std::move(m));
}

constexpr float kPostRadius = .045f; // of a "timber_post"
// Along the shaft of a pole, which may lean.
Vec3 shaft_axis(const Builder::Pole& p) {
    float lean = deg_to_rad(p.fittings.lean_deg);
    return xyz(unit({p.arm.x, p.arm.y}) * std::sin(lean), std::cos(lean));
}
// Where a line is tied. Only a post for washing is short and has no arm.
float grip_radius(const Builder::Pole& p) { return p.height < 3.5f && !p.cables ? kPostRadius : .13f; }
float shaft_radius(float height, int cables, float radius, float z) {
    float top = height - (cables ? .25f : 0);
    return lerpf(radius, .085f, saturate((z + .45f) / (top + .45f)));
}

// What hangs on a pole, in its own frame: the arm runs along X and the lines leave along Y.
void fit_out(Builder& b, AssetGeometry& a, const std::vector<PoleEquipment>& equipment, float height, float radius, int cables, Seed seed) {
    auto& m = a.meshes.emplace_back();
    m.default_part = infrastructure;
    Frame f{m, infrastructure};
    auto steel = finish(b, "steel"), black = finish(b, "black"), porcelain = finish(b, "porcelain");
    auto shaft = [&](float z) { return shaft_radius(height, cables, radius, z); };
    auto band = [&](float z, float h = .045f) { f.rod({0, 0, z - h / 2}, {0, 0, z + h / 2}, shaft(z) + .006f, steel, 24); };
    // A ribbed insulator from a to c.
    auto bushing = [&](Vec3 p, Vec3 q, float r, int sheds) {
        f.rod(p, q, r * .55f, porcelain, 12);
        for (int i = 0; i < sheds; ++i) {
            Vec3 o = lerp(p, q, (i + .4f) / sheds), d = (q - p) * (.55f / sheds);
            f.rod(o, o + d, r, porcelain, 16, 0, .55f);
        }
        f.rod(q, q + normalize(q - p) * .035f, r * .35f, finish(b, "copper"), 8);
    };
    auto lead = [&](std::vector<Vec3> p, float r = .0065f) { f.pipe(p, r, black, 7); };
    const bool fused = std::find(equipment.begin(), equipment.end(), PoleEquipment::Cutout) != equipment.end();
    const float arm_z = height - .25f, can_top = height - 1.32f;
    const int phases = std::clamp(cables, 1, 2);
    auto phase_x = [&](int i) { return cables ? pin(phases == 1 ? cables / 2 : i * (cables - 1), cables) : (i ? .3f : -.3f); };
    auto fuse_at = [&](int i) { return Vec3{clampf(phase_x(i), -.62f, .62f) * .8f, -.16f, arm_z - .1f}; };
    size_t index = 0;
    for (auto kind : equipment) {
        auto key = seed.child("fitting", index++);
        Rng r(key);
        switch (kind) {
        case PoleEquipment::Transformer: {
            constexpr float rad = .235f, tall = .86f;
            auto tank = finish(b, "tank");
            float y = -(shaft(can_top) + rad + .075f), z0 = can_top - tall;
            auto can = f.offset(0, y, z0);
            can.lathe(std::vector<Vec2>{{0, 0}, {rad - .02f, 0}, {rad, .02f}, {rad, tall - .05f}, {rad + .014f, tall - .05f}, {rad + .014f, tall - .015f}, {rad * .8f, tall + .03f}, {0, tall + .05f}}, tank, 36);
            for (int i = 0; i < 11; ++i) { // cooling fins on the side away from the pole
                float t = kPi + kPi * (i + .5f) / 11;
                Vec3 d{std::cos(t), std::sin(t), 0};
                can.beam(d * (rad - .01f) + Z * .12f, d * (rad - .01f) + Z * (tall - .17f), .011f, .13f, tank, d, .002f);
            }
            for (float z : {.16f, tall - .16f}) { // hanger brackets
                can.box({0, rad + .035f, z}, {.17f, .1f, .07f}, steel, .004f);
                band(z0 + z, .06f);
            }
            can.box({0, -rad - .062f, .07f}, {.12f, .006f, .08f}, finish(b, "dish_white"), 0);
            can.rod({.12f, -rad + .02f, .06f}, {.12f, -rad - .06f, .06f}, .018f, steel, 10);
            for (int i = 0; i < phases; ++i) {
                float x = phases == 1 ? 0 : (i ? .11f : -.11f);
                Vec3 foot{x, y, can_top + .02f}, head{x * 1.5f, y - .02f, can_top + .3f};
                bushing(foot, head, .046f, 5);
                Vec3 from = fused ? fuse_at(i) + Vec3{0, -.07f, -.36f} : Vec3{phase_x(i), 0, height};
                Vec3 to = head + Vec3{0, 0, .03f};
                lead({from, lerp(from, to, .33f) + Vec3{0, -.05f, -.06f}, lerp(from, to, .72f) + Vec3{0, -.04f, .1f}, to});
            }
            for (int i = 0; i < 3; ++i) { // secondary terminals and the drip loops from them to the rack
                float t = kPi * (.18f + .1f * i);
                Vec3 d{std::cos(t), std::sin(t) * .5f - .2f, 0}, o = Vec3{0, y, can_top - .16f} + normalize(d) * rad, tip = o + normalize(d) * .07f;
                bushing(o, tip, .024f, 2);
                Vec3 rack{shaft(height - 1.25f) + .1f, 0, height - 1.25f - .035f * i};
                lead({tip, tip + Vec3{.1f, .02f, -.1f}, Vec3{rack.x + .14f, -.06f, can_top - .5f - .05f * i}, rack + Vec3{.12f, -.02f, -.12f}, rack}, .0085f);
            }
            std::vector<Vec3> earth; // bare copper to the ground rod
            for (float z = z0 - .02f; z > -.3f; z -= .6f) earth.push_back({-.02f, -shaft(z) - .004f, z});
            earth.push_back({-.02f, -shaft(0) - .004f, -.35f});
            f.pipe(earth, .004f, finish(b, "copper"), 6);
            f.box({-.02f, -shaft(1.1f) - .01f, 1.1f}, {.045f, .022f, 2.3f}, finish(b, "fibre"), .004f);
            break;
        }
        case PoleEquipment::Cutout:
            for (int i = 0; i < phases; ++i) {
                Vec3 o = fuse_at(i);
                f.box(o + Vec3{0, .06f, .06f}, {.05f, .16f, .03f}, steel, .003f);
                bushing(o + Vec3{0, 0, .05f}, o + Vec3{0, -.03f, -.33f}, .042f, 6);
                Vec3 hinge = o + Vec3{0, -.12f, -.37f}, head = o + Vec3{0, -.13f, .05f};
                f.beam(o + Vec3{0, -.02f, -.33f}, hinge, .03f, .012f, steel);
                f.beam(o + Vec3{0, 0, .055f}, head, .03f, .012f, steel);
                f.rod(hinge, head, .012f, finish(b, "fibre"), 12);
                f.rod(head - Z * .02f, head + Z * .025f, .017f, finish(b, "copper"), 10);
                Vec3 wire{phase_x(i), 0, height};
                lead({wire, lerp(wire, head, .5f) + Vec3{0, -.06f, .03f}, head});
            }
            break;
        case PoleEquipment::Meter: {
            float z = 1.62f, y = shaft(z), up = height - 1.4f;
            auto grey = finish(b, "meter_grey");
            f.box({0, y + .012f, z}, {.3f, .024f, .5f}, finish(b, "fibre"), .003f);
            f.box({0, y + .09f, z + .03f}, {.2f, .13f, .3f}, grey, .012f);
            auto dial = f.local(Mat4::from_basis({1, 0, 0}, -Z, Y, {0, y + .155f, z + .08f}));
            dial.lathe(std::vector<Vec2>{{.07f, 0}, {.07f, .02f}, {.066f, .05f}, {.05f, .072f}, {0, .082f}}, finish(b, "dish_white"), 28);
            dial.lathe(std::vector<Vec2>{{.0745f, 0}, {.0745f, .014f}, {.068f, .018f}}, steel, 28);
            f.box({0, y + .158f, z - .06f}, {.1f, .006f, .05f}, black, .001f);
            f.rod({0, y + .035f, z + .18f}, {0, shaft(up) + .035f, up}, .02f, grey, 14);
            for (float h = z + .5f; h < up; h += .85f) f.box({0, shaft(h) + .03f, h}, {.09f, .05f, .02f}, steel, .002f);
            f.rod({0, shaft(up) + .035f, up}, {0, shaft(up) + .1f, up + .07f}, .033f, grey, 14, 0, .8f); // weatherhead
            lead({{0, shaft(up) + .1f, up + .06f}, {.02f, shaft(up) + .2f, up - .02f}, {.1f, shaft(up) + .2f, up - .1f}, {shaft(up) + .1f, .05f, height - 1.27f}}, .0075f);
            f.rod({0, y + .035f, -.4f}, {0, y + .035f, z - .12f}, .016f, grey, 12);
            break;
        }
        case PoleEquipment::Dish: {
            float z = height * .7f, yaw = r.range(-.9f, .9f), size = r.range(.27f, .36f);
            band(z + .1f), band(z - .1f);
            Vec3 out{std::cos(yaw), std::sin(yaw), 0}, hub = Vec3{shaft(z) + .16f, 0, z};
            f.beam({shaft(z) - .01f, 0, z + .1f}, hub + Z * .04f, .04f, .02f, steel);
            f.beam({shaft(z) - .01f, 0, z - .1f}, hub - Z * .04f, .04f, .02f, steel);
            Vec3 aim = normalize(out + Z * .35f), side = normalize(cross(Z, aim)), o = hub + aim * .06f;
            auto d = f.local(Mat4::from_basis(side, cross(aim, side), aim, o));
            d.rod({0, 0, -.09f}, {0, 0, 0}, .045f, finish(b, "meter_grey"), 14);
            std::vector<Vec2> bowl;
            for (int i = 0; i <= 8; ++i) bowl.push_back({size * i / 8, .26f * size * i * i / 64});
            bowl.push_back({size + .007f, .26f * size + .004f});
            d.lathe(bowl, finish(b, "dish_white"), 40);
            d.rod({0, -size * .85f, .2f * size}, {0, -.03f, size * 1.05f}, .008f, steel, 8);
            d.box({0, 0, size * 1.08f}, {.05f, .05f, .1f}, finish(b, "meter_grey"), .008f);
            lead({o - aim * .08f, o - aim * .12f - Z * .12f, {shaft(z) + .012f, .02f, z - .42f}, {shaft(z * .5f) + .008f, .02f, z * .5f}, {shaft(1.8f) + .008f, .02f, 1.8f}}, .0045f);
            break;
        }
        case PoleEquipment::Loudspeaker: {
            float z = height - 1.75f;
            band(z);
            for (int way : {-1, 1}) {
                float turn = r.range(-.4f, .4f), dip = r.range(.05f, .16f);
                Vec3 aim = normalize(Vec3{std::sin(turn), way * std::cos(turn), -dip}), side = normalize(cross(Z, aim));
                auto h = f.local(Mat4::from_basis(side, cross(aim, side), aim, Vec3{0, way * (shaft(z) + .11f), z}));
                std::vector<Vec2> horn;
                for (int i = 0; i <= 9; ++i) {
                    float t = i / 9.f;
                    horn.push_back({.035f + .175f * std::pow(t, 2.1f), .05f + .3f * t});
                }
                horn.push_back({.218f, .352f});
                auto grey = finish(b, "meter_grey");
                h.lathe(horn, grey, 32);
                h.rod({0, 0, -.09f}, {0, 0, .07f}, .055f, grey, 20);
                h.rod({0, 0, .06f}, {0, 0, .22f}, .035f, grey, 16, 0, 1.6f);
                h.box({0, -.075f, .02f}, {.05f, .08f, .05f}, steel, .003f);
            }
            lead({{0, shaft(z) + .02f, z}, {.03f, shaft(z) + .02f, z - .3f}, {.03f, shaft(z * .5f) + .008f, z * .5f}, {.03f, shaft(1.9f) + .008f, 1.9f}}, .0045f);
            break;
        }
        case PoleEquipment::CableNest: {
            // Years of taps: slack coiled and tied to the pole, splices in tape and tails that lead nowhere.
            auto& c = a.curves.emplace_back();
            c.type = CurveSet::CurveType::RoundBSpline;
            c.material = black;
            c.part = infrastructure;
            float z = std::max(2.6f, height - 2.05f);
            for (int i = 0; i < 11; ++i) {
                float way = r.chance(.7f) ? 1.f : -1.f, wide = r.range(.11f, .27f), high = r.range(.16f, .34f), tilt = r.range(-.5f, .5f), dz = r.range(-.28f, .22f), thick = r.range(.0035f, .008f);
                float out = shaft(z) + r.range(.015f, .11f), turns = r.range(1.6f, 3.4f), start = r.range(0, kTwoPi), drift = r.range(-.06f, .06f), wob = r.range(0, 9);
                std::vector<Vec3> p;
                int n = int(turns * 16);
                for (int k = 0; k <= n; ++k) {
                    float t = start + kTwoPi * turns * k / n, w = 1 + .16f * gradient_noise(Vec3{t * .6f, wob, 0});
                    p.push_back({std::cos(t) * wide * w * std::cos(tilt) + drift * k / n, way * (out + .03f * std::sin(t * .5f + wob)) + std::cos(t) * wide * std::sin(tilt) * .4f, z + dz + std::sin(t) * high * w});
                }
                c.add_strand(p, std::vector<float>(p.size(), thick), r.range(-.5f, .5f));
            }
            for (int i = 0; i < 6; ++i) { // turns round the pole
                float dz = r.range(-.35f, .35f), pitch = r.range(-.09f, .09f), thick = r.range(.004f, .008f), start = r.range(0, kTwoPi), rr = shaft(z) + thick + r.range(0, .02f);
                std::vector<Vec3> p;
                for (int k = 0; k <= 30; ++k) {
                    float t = start + k * .32f;
                    p.push_back({std::cos(t) * rr, std::sin(t) * rr, z + dz + pitch * k / 15 + .02f * std::sin(3 * t)});
                }
                c.add_strand(p, std::vector<float>(p.size(), thick), 0);
            }
            for (int i = 0; i < 7; ++i) { // tails and downleads
                float t = r.range(0, kTwoPi), reach = r.range(.3f, 1.3f), thick = r.range(.003f, .006f), rr = shaft(z) + .02f, sway = r.range(.03f, .16f);
                Vec3 d{std::cos(t), std::sin(t), 0};
                std::vector<Vec3> p;
                for (int k = 0; k <= 7; ++k) {
                    float u = k / 7.f;
                    Vec3 stray = r.unit_sphere() * .02f;
                    p.push_back(d * (rr + sway * std::sin(kPi * u)) + Z * (z + .1f - reach * u) + stray);
                }
                c.add_strand(p, std::vector<float>(p.size(), thick), 0);
                f.rod(p[3], p[4], thick * 2.4f, finish(b, i % 3 ? "black" : "tape_blue"), 8);
            }
            for (int i = 0; i < 2; ++i) {
                float t = r.range(-.6f, .6f) + kPi * i, dz = r.range(-.75f, -.45f), tip = r.range(-.12f, .12f);
                Vec3 d{std::sin(t), std::cos(t), 0};
                f.local(Mat4::from_basis(cross(d, Z), d, Z, d * (shaft(z + dz) + .05f) + Z * (z + dz)) * Mat4::rotation_y(tip)).box({}, {.16f, .09f, .21f}, finish(b, i ? "fibre" : "meter_grey"), .008f);
            }
            band(z + .24f, .02f), band(z - .27f, .02f);
            break;
        }
        }
    }
}

// Washing ---------------------------------------------------------------------------------------------------------------

struct Garment {
    std::string_view name;
    std::vector<std::vector<Vec2>> outlines; // hanging, with the line along z = 0
    std::vector<Vec2> open;                  // height bands of the outline that are not sewn: hems, cuffs and necks
    std::vector<float> pegs;                 // where along the line
    enum { Double, Folded, Single } make = Double;
    float back = 0; // length of the rear fall of a folded piece
    int pattern = 0; // 0 plain, 1 stripes along the line, 2 checks, 3 border
};
constexpr std::array<std::string_view, 12> kWashing{"shirt", "tshirt", "trousers", "shorts", "towel", "sheet", "dress", "skirt", "blanket", "socks", "vest", "wrap"};

Garment garment(std::string_view name, int variant) {
    using P = std::vector<Vec2>;
    Garment g;
    g.name = name;
    auto mirror = [](P right) {
        for (size_t i = right.size(); i--;)
            if (right[i].x > 0) right.push_back({-right[i].x, right[i].y});
        return right;
    };
    if (name == "shirt" || name == "tshirt") {
        float arm = name == "shirt" ? .56f : .2f, w = .27f;
        if (variant % 3 < 2) { // pegged by the hem, so the sleeves fall past the shoulders
            g.outlines = {mirror({{0, -.655f}, {.075f, -.665f}, {.1f, -.7f}, {.17f, -.71f}, {.12f + arm * .32f, -.7f - arm}, {.245f + arm * .3f, -.66f - arm * .95f}, {w - .02f, -.46f}, {w, 0}, {0, 0}})};
            g.open = {{-.03f, .1f}, {-.72f - arm, -.64f - arm * .9f}};
            g.pegs = {-w + .02f, w - .02f};
        } else {
            g.outlines = {mirror({{0, -.7f}, {w, -.7f}, {w - .02f, -.22f}, {.17f + arm * .3f, -.2f - arm}, {.29f + arm * .32f, -.16f - arm * .95f}, {.23f, -.02f}, {.1f, 0}, {.07f, -.05f}, {0, -.07f}})};
            g.open = {{-.8f, -.68f}, {-.09f, .1f}};
            g.pegs = {-.19f, .19f};
        }
        g.pattern = variant % 3 == 1 && name == "shirt" ? 2 : 0;
    } else if (name == "trousers" || name == "shorts") {
        float leg = name == "trousers" ? 1.02f : .5f;
        if (variant % 3 < 2 || name == "shorts") {
            g.outlines = {mirror({{0, -.27f}, {.03f, -.32f}, {.045f, -leg}, {.2f, -leg}, {.235f, -.3f}, {.2f, 0}, {0, 0}})};
            g.pegs = {-.17f, .17f};
            g.open = {{-.03f, .1f}, {-leg - .05f, -leg + .03f}};
        } else { // by the cuffs, one leg beside the other
            g.outlines = {mirror({{0, -leg + .27f}, {.03f, -leg + .32f}, {.045f, 0}, {.2f, 0}, {.235f, -leg + .3f}, {.2f, -leg}, {0, -leg}})};
            g.pegs = {-.16f, -.07f, .07f, .16f};
            g.open = {{-.03f, .1f}, {-leg - .05f, -leg + .03f}};
        }
    } else if (name == "towel" || name == "sheet" || name == "blanket" || name == "wrap") {
        float w = name == "towel" ? .33f : name == "sheet" ? .82f : name == "blanket" ? .7f : .52f;
        float h = name == "towel" ? .74f : name == "sheet" ? 1.02f : name == "blanket" ? .92f : 1.12f;
        g.outlines = {P{{-w, -h}, {w, -h}, {w, 0}, {-w, 0}}};
        g.make = name == "towel" && variant % 2 ? Garment::Single : Garment::Folded;
        g.back = h * (name == "sheet" ? .94f : .42f + .2f * (variant % 3));
        for (int i = 0, n = std::max(1, int(w / .3f)); i <= n; ++i) g.pegs.push_back((2.f * i / n - 1) * (w - .04f));
        g.pattern = name == "towel" ? 1 + 2 * (variant % 2) : name == "blanket" ? 2 : name == "wrap" ? 3 : 0;
    } else if (name == "dress") {
        g.outlines = {mirror({{0, -1.08f}, {.4f, -1.04f}, {.2f, -.42f}, {.22f, -.2f}, {.32f, -.25f}, {.35f, -.15f}, {.2f, 0}, {.1f, 0}, {.07f, -.08f}, {0, -.11f}})};
        g.open = {{-1.2f, -1.0f}, {-.13f, .1f}};
        g.pegs = {-.16f, .16f};
        g.pattern = variant % 3 == 2 ? 3 : 0;
    } else if (name == "skirt") {
        g.outlines = {mirror({{0, -.72f}, {.39f, -.69f}, {.2f, 0}, {0, 0}})};
        g.open = {{-.8f, -.66f}, {-.03f, .1f}};
        g.pegs = {-.17f, .17f};
        g.pattern = variant % 3;
    } else if (name == "vest") {
        g.outlines = {mirror({{0, -.66f}, {.24f, -.66f}, {.23f, -.27f}, {.15f, -.2f}, {.14f, 0}, {.09f, 0}, {.075f, -.16f}, {0, -.2f}})};
        g.open = {{-.8f, -.64f}, {-.24f, .1f}};
        g.pegs = {-.115f, .115f};
    } else if (name == "socks") {
        for (float x : {-.13f, .13f}) {
            P one{{-.045f, 0}, {.045f, 0}, {.045f, -.24f}, {.12f, -.31f}, {.11f, -.38f}, {.03f, -.38f}, {-.045f, -.3f}};
            for (auto& p : one) p.x += x;
            std::reverse(one.begin(), one.end());
            g.outlines.push_back(one);
            g.pegs.push_back(x);
        }
        g.open = {{-.02f, .1f}};
    }
    return g;
}

// Signed distance to an outline, negative inside, and the nearest point on it.
std::pair<float, Vec2> outline_distance(const std::vector<Vec2>& p, Vec2 q) {
    float best = INFINITY;
    Vec2 at;
    bool inside = false;
    for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
        Vec2 a = p[j], e = p[i] - a, c = a + e * saturate(dot(q - a, e) / std::max(1e-9f, dot(e, e)));
        if (float d = length(q - c); d < best) best = d, at = c;
        if ((p[i].y > q.y) != (p[j].y > q.y) && q.x < p[i].x + (p[j].x - p[i].x) * (q.y - p[i].y) / (p[j].y - p[i].y)) inside = !inside;
    }
    return {inside ? -best : best, at};
}

// Hang a garment by its pegs in a steady breeze from -Y, and let it settle. Two sheets of cloth are sewn along the
// outline, or fall on either side of the line when a piece is thrown over it.
Mesh hang_out(const Garment& g, Seed seed, MaterialId material) {
    const bool coarse = g.outlines.size() == 1 && g.outlines[0][1].x > .5f;
    const float h = coarse ? .034f : .023f;
    struct Node {
        Vec3 p, old;
        Vec2 rest;
        float w = 1;
        int layer = 0;
    };
    struct Link { int a, b; float length, stiffness; };
    std::vector<Node> nodes;
    std::vector<Link> links;
    std::vector<uint32_t> faces;
    std::map<std::pair<int, int>, std::array<int, 2>> at;
    Rng r(seed);
    Vec3 q = r.unit_sphere() * 30;
    Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
    for (auto& o : g.outlines)
        for (Vec2 p : o) lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)}, hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
    int x0 = int(std::floor(lo.x / h)) - 1, x1 = int(std::ceil(hi.x / h)) + 1, y0 = int(std::floor(lo.y / h)) - 1;
    int layers = g.make == Garment::Single ? 1 : 2;
    for (int y = y0; y <= 0; ++y)
        for (int x = x0; x <= x1; ++x) {
            Vec2 c{x * h, y * h};
            float d = INFINITY;
            Vec2 edge;
            for (auto& o : g.outlines)
                if (auto [e, n] = outline_distance(o, c); e < d) d = e, edge = n;
            if (d > .5f * h) continue;
            bool rim = d > -.5f * h;
            if (rim) c = edge;
            bool sewn = g.make == Garment::Folded ? c.y > -.5f * h : rim && std::none_of(g.open.begin(), g.open.end(), [&](Vec2 o) { return c.y > o.x && c.y < o.y; });
            auto& ids = at[{x, y}];
            ids = {-1, -1};
            for (int k = 0; k < layers; ++k) {
                if (k && g.make == Garment::Folded && c.y < -g.back) continue;
                if (k && sewn) {
                    ids[1] = ids[0];
                    continue;
                }
                ids[k] = int(nodes.size());
                float side = layers == 1 ? 0 : k ? .006f : -.006f;
                Vec3 p{c.x * .97f, side + .004f * gradient_noise(q + Vec3{c.x * 9, c.y * 9, float(k)}), c.y};
                nodes.push_back({p, p, c, 1, k});
            }
        }
    auto id = [&](int x, int y, int k) {
        auto it = at.find({x, y});
        return it == at.end() ? -1 : it->second[k];
    };
    auto link = [&](int a, int c, float stiffness) {
        if (a < 0 || c < 0 || a == c) return;
        float l = length(nodes[a].rest - nodes[c].rest);
        if (l > 1e-4f) links.push_back({a, c, l, stiffness});
    };
    for (int x = x0 - 1; x <= x1; ++x) // from outside the outline, to close the cells whose first corner it cuts off
        for (int y = y0 - 1; y <= 0; ++y)
            for (int k = 0; k < layers; ++k) {
                int a = id(x, y, k), e = id(x + 1, y, k), n = id(x, y + 1, k), ne = id(x + 1, y + 1, k);
                link(a, e, 1), link(a, n, 1), link(a, ne, .55f), link(e, n, .55f);
                link(a, id(x + 2, y, k), .1f), link(a, id(x, y + 2, k), .1f);
                auto face = [&](int i, int j, int l) {
                    if (i < 0 || j < 0 || l < 0 || i == j || j == l || i == l) return;
                    if (k) std::swap(j, l);
                    faces.insert(faces.end(), {uint32_t(i), uint32_t(j), uint32_t(l)});
                };
                if (e >= 0 && n >= 0) {
                    face(a, e, n);
                    face(e, ne, n);
                } else if (ne >= 0) {
                    face(a, e, ne);
                    face(a, ne, n);
                }
            }
    for (auto& n : nodes) // the cloth runs over the line, or is nipped by its pegs
        for (float peg : g.pegs)
            if (n.rest.y > -.6f * h && (g.make == Garment::Folded || std::abs(n.rest.x - peg) < .022f)) {
                n.w = 0;
                n.p = n.old = {n.rest.x * (g.make == Garment::Folded ? .985f : .95f), n.p.y * .5f, g.make == Garment::Folded ? .006f : 0};
            }
    float breeze = r.range(1.6f, 3.6f), gust = r.range(.6f, 1);
    constexpr float dt = 1.f / 60;
    for (int step = 0; step < 84; ++step) {
        float now = step * dt;
        for (auto& n : nodes) {
            if (n.w == 0) continue;
            float swirl = gradient_noise(q + Vec3{n.rest.x * 2.6f, n.rest.y * 1.9f - now * 1.3f, now * .8f});
            float cross_wind = gradient_noise(q + Vec3{n.rest.x * 1.9f, n.rest.y * 2.6f, 7 + now * .5f});
            Vec3 force{1.6f * cross_wind, breeze * (1 + 1.5f * gust * swirl), -9.81f};
            Vec3 v = (n.p - n.old) * .965f;
            n.old = n.p;
            n.p += v + force * (dt * dt);
        }
        for (int pass = 0; pass < 15; ++pass) {
            for (auto& l : links) {
                auto &a = nodes[l.a], &c = nodes[l.b];
                float w = a.w + c.w;
                if (w == 0) continue;
                Vec3 d = c.p - a.p;
                float now_long = length(d);
                if (now_long < 1e-7f) continue;
                // Cloth folds rather than shortens.
                float stiff = now_long < l.length ? l.stiffness * .35f : l.stiffness;
                d = d * (stiff * (now_long - l.length) / (now_long * w));
                a.p += d * a.w;
                c.p -= d * c.w;
            }
            if (layers == 2)
                for (auto& [_, ids] : at) {
                    if (ids[0] < 0 || ids[1] < 0 || ids[0] == ids[1]) continue;
                    auto &a = nodes[ids[0]], &c = nodes[ids[1]];
                    float gap = c.p.y - a.p.y;
                    if (gap < .007f && a.w + c.w > 0) a.p.y -= (.007f - gap) * a.w / (a.w + c.w), c.p.y += (.007f - gap) * c.w / (a.w + c.w);
                }
        }
    }
    Mesh m;
    m.default_material = material;
    m.default_part = infrastructure;
    m.indices = std::move(faces);
    for (auto& n : nodes) {
        m.positions.push_back(n.p);
        m.uvs.push_back(n.rest);
        SurfaceAttrs a;
        float d = INFINITY;
        for (auto& o : g.outlines) d = std::min(d, -outline_distance(o, n.rest).first);
        a.color_jitter = (d < .02f ? -.35f : 0) + .15f * gradient_noise(q + Vec3{n.rest.x * 4, n.rest.y * 4, 1}); // hems are doubled
        a.height_above_ground = 1.5f;
        m.attrs.push_back(a);
        float k = 1;
        auto band = [](float x, float period, float width) { return std::abs(x / period - std::round(x / period)) * period < width / 2; };
        if (g.pattern == 1 && band(n.rest.y + .05f, .15f, .065f)) k = .42f;
        if (g.pattern == 2) k = (band(n.rest.x, .13f, .05f) ? .62f : 1.f) * (band(n.rest.y, .13f, .05f) ? .62f : 1.f);
        if (g.pattern == 3 && (n.rest.y < lo.y + .16f && n.rest.y > lo.y + .06f)) k = .4f;
        m.vertex_albedo.push_back({.6f * k, .59f * k, .565f * k, .62f * (.4f + .6f * k)});
    }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    return m;
}

AssetGeometry& washing(Builder& b, const std::string& item, int variant) {
    auto& slot = b.pole_models["washing/" + item + "/" + std::to_string(variant)];
    if (slot) return *slot;
    slot = &b.asset("washing_" + item);
    auto g = garment(item, variant);
    slot->category = "infrastructure.washing";
    slot->meshes.push_back(hang_out(g, Seed::from_string(item).child(variant), cloth(b)));
    if (!b.tile.passes.materials) slot->meshes.back().vertex_albedo.clear();
    auto& pegs = slot->meshes.emplace_back();
    pegs.default_part = infrastructure;
    Frame f{pegs, infrastructure};
    for (float x : g.pegs)
        for (float side : {-1.f, 1.f}) f.beam({x * .96f, side * .0075f, -.04f}, {x * .96f + .002f, side * .005f, .032f}, .011f, .007f, finish(b, "peg"), Y, .002f);
    slot->bounds = geom_ops::compute_asset_bounds(*slot);
    return *slot;
}
} // namespace

void read_utilities(Builder& b, const Value& root) {
    Fields tile(root, "");
    std::unordered_map<uint32_t, Vec2> supports;
    for (auto& v : tile.list("poles")) {
        auto id = v.instance_id();
        supports[id] = {v.number("x"), v.number("y")};
        auto& fittings = b.pole_fittings[id];
        fittings.equipment = v.choices<PoleEquipment>("equipment", kPoleEquipment);
        fittings.lean_deg = v.number_or("lean_deg", 0.f, 0, 45);
    }
    auto pole_end = [&](uint32_t id, const std::string& field) {
        if (!supports.contains(id)) invalid(field, "names pole " + std::to_string(id) + ", which does not exist");
        return LineEnd{.pole = id};
    };
    for (auto& v : tile.list("power_lines")) {
        auto& line = b.line_specs[v.instance_id()];
        line.kind = v.choice_or("kind", kLineKinds, LineKind::Hv);
        line.crossarms = v.has("poles");
        if (line.crossarms == v.has("ends")) invalid(v.field("ends"), "or poles must be given, and not both");
        if (line.crossarms) {
            auto ids = v.ids("poles");
            if (ids.size() != 2) invalid(v.field("poles"), "must name two poles");
            for (int i : {0, 1}) line.ends[i] = pole_end(ids[i], v.field("poles"));
        } else {
            auto ends = v.list("ends", {"pole", "xyz"});
            if (ends.size() != 2) invalid(v.field("ends"), "must hold two ends");
            for (int i : {0, 1}) {
                auto& end = ends[i];
                if (end.has("pole") == end.has("xyz")) invalid(end.where(), "must hold either pole or xyz");
                if (end.has("pole")) {
                    line.ends[i] = pole_end(end.number<uint32_t>("pole", 1), end.field("pole"));
                } else {
                    auto p = end.vector<3>("xyz");
                    line.ends[i].point = {p[0], p[1], p[2]};
                }
            }
            const auto &a = line.ends[0], &z = line.ends[1];
            if (a.pole ? a.pole == z.pole : !z.pole && length(a.point - z.point) <= 1e-3f)
                invalid(v.field("ends"), "must differ");
        }
        v.number_or("cables", 1, 1, 64);
        v.number_or("sag_m", 0.f, 0);
        v.positive_or("cable_radius_m", .008f);
        if (!v.has("hangs")) continue;
        if (line.kind != LineKind::Clothesline) invalid(v.field("hangs"), "need a line of kind clothesline");
        auto at = [&](const LineEnd& end) { return end.pole ? supports.at(end.pole) : Vec2{end.point.x, end.point.y}; };
        float span = length(at(line.ends[1]) - at(line.ends[0]));
        for (auto& item : v.list("hangs", {"s", "item", "tint"})) {
            Hang hang{.s = item.number("s", 0), .item = item.name("item")};
            if (std::find(kWashing.begin(), kWashing.end(), hang.item) == kWashing.end()) {
                std::string known;
                for (auto name : kWashing) known += (known.empty() ? "" : ", ") + std::string(name);
                invalid(item.field("item"), "must be one of " + known + ", not \"" + hang.item + "\"");
            }
            if (hang.s > span) invalid(item.field("s"), "lies past the end of the line at " + std::to_string(span) + " m");
            if (item.has("tint")) {
                auto rgb = item.vector<3>("tint", 0);
                hang.tint = {rgb[0], rgb[1], rgb[2]};
            }
            line.hangs.push_back(std::move(hang));
        }
    }
}

void Builder::pole(const Value& v, InstanceMeta& meta) {
    Vec2 xy{v.at("x").number<float>(), v.at("y").number<float>()};
    float height = meta.height_m = positive(v.at("height_m").number<float>(), "height_m");
    int count = v.get("cables", 0);
    if (count < 0 || count > 6) throw std::runtime_error("Invalid pole cable count");
    bool lamp = v.get("street_lamp", false);
    // Physical dimensions must be the same in massing and materials passes.
    auto name = v.get("material", "weathered_timber");
    float radius = name == "weathered_timber" ? .16f : .115f;
    auto key = "pole/" + std::to_string(height) + "/" + name + "/" + std::to_string(count) +
               (lamp ? "/lamp" : "");
    const bool post = name == "timber_post"; // a slender one, for washing or an awning
    if (post) radius = kPostRadius;
    const auto& fittings = pole_fittings.at(meta.instance_id);
    const bool dressed = !fittings.equipment.empty() && tile.passes.architectural_detail;
    if (dressed) key += "/" + std::to_string(meta.instance_id);
    auto& proto = pole_models[key];
    if (!proto) {
        proto = &asset(key);
        if (post) {
            Mesh shaft;
            shaft.default_part = infrastructure;
            Frame{shaft, infrastructure}.weathered_timber(Seed::from_u64(tile.seed).child("post", int(pole_models.size())), {0, 0, -.5f}, {0, 0, height},
                                                          Vec2(radius), material("weathered_timber", B::WeatheredTimber), true, .02f);
            proto->meshes.push_back(std::move(shaft));
            proto->bounds = geom_ops::compute_asset_bounds(*proto);
        } else {
            make_pole(*proto, height, radius, count, lamp, tile.passes.architectural_detail, name == "weathered_timber",
                      material(name, B::WeatheredTimber), material("galvanized_steel", B::GalvanizedSteel),
                      material("glazed_porcelain", B::LimeMortar));
        }
        if (dressed) {
            fit_out(*this, *proto, fittings.equipment, height, radius, count, Seed::from_u64(tile.seed).child("pole", meta.instance_id));
            proto->bounds = geom_ops::compute_asset_bounds(*proto);
        }
    }
    auto base = xyz(xy, v.get("ground_z", tile.elevation(xy)));
    auto xf = Mat4::translation(base) * Mat4::rotation_z(deg_to_rad(v.get("arm_azimuth_deg", 0.f)));
    auto top = base + Vec3{0, 0, height};
    if (fittings.lean_deg > 0) {
        xf = xf * Mat4::rotation_y(deg_to_rad(fittings.lean_deg));
        top = xf.transform_point({0, 0, height});
    }
    poles[meta.instance_id] = {top, xf.transform_vector({1, 0, 0}), height, count, fittings};
    meta.area_m2 = kPi * radius * radius;
    tile.scene.assets.push_back({proto, Mat4d::from_mat4(xf), {.instance_id = meta.instance_id}});
}

namespace {
// A line between any two of poles and points.
void overhead(Builder& b, const Value& v, const PowerLine& line, InstanceMeta& meta) {
    const LineKind kind = line.kind;
    auto& tile = b.tile;
    Rng r(Seed::from_u64(tile.seed).child("line", meta.instance_id));
    struct Grip {
        Vec3 p;          // where the line is made fast
        Vec3 axis = Z;   // of the pole
        const Builder::Pole* pole = nullptr;
    } ends[2];
    auto ground_at = [&](Vec3 p) { return tile.elevation({p.x, p.y}); };
    // Lines share a pole from the top down: conductors on the arm, the low-voltage rack, lamps, then telecom.
    auto below_top = [&](float height) {
        switch (kind) {
        case LineKind::Hv: return .12f;
        case LineKind::Lv:
        case LineKind::ServiceDrop: return 1.25f;
        case LineKind::Telecom: return 2.55f;
        case LineKind::Guy: return .45f;
        case LineKind::StringLight: return 1.95f;
        case LineKind::Clothesline: return height - 1.95f;
        case LineKind::Rope: return height - 2.1f;
        }
        return 0.f;
    };
    for (int i : {0, 1}) {
        if (!line.ends[i].pole) {
            ends[i].p = line.ends[i].point;
            continue;
        }
        auto& p = b.poles.at(line.ends[i].pole);
        ends[i].pole = &p;
        ends[i].axis = shaft_axis(p);
        ends[i].p = p.top - ends[i].axis * clampf(below_top(p.height), .1f, .75f * p.height);
    }
    // A line leaves a pole at its surface, on the side it goes to. The rack stands off along the arm, so that
    // consecutive spans meet on it.
    Vec3 middles[]{ends[0].p, ends[1].p};
    for (int i : {0, 1}) {
        auto* p = ends[i].pole;
        if (!p || kind == LineKind::Hv) continue;
        Vec3 way = middles[1 - i] - middles[i];
        way = normalize(way - ends[i].axis * dot(way, ends[i].axis));
        float rad = grip_radius(*p);
        if (kind == LineKind::Lv || kind == LineKind::ServiceDrop) ends[i].p += p->arm * (rad + .1f);
        else if (kind == LineKind::Telecom) ends[i].p -= p->arm * (rad + .06f);
        else ends[i].p += way * (rad + .015f);
    }
    const Vec3 origin = ends[0].p, delta = ends[1].p - origin;
    const float span = length(Vec2{delta.x, delta.y}), reach = length(delta);
    int given = v.get("cables", 1);
    float radius = positive(v.get("cable_radius_m", .008f), "cable_radius_m");
    float natural = std::min(span * span / (8 * 350), .04f * span); // as for the lines on crossarms
    float slack[] = {natural, .024f * span, .028f * span, 1.35f * natural + .004f * span, .0015f * span, .05f * span, .022f * span, .012f * span};
    float sag = v.get("sag_m", slack[size_t(kind)]);
    if (sag < 0) throw std::runtime_error("Negative power line sag");

    auto& model = b.asset("line_" + std::string(kLineKinds[size_t(kind)]));
    model.category = "infrastructure.line";
    auto& c = model.curves.emplace_back(); // the solver takes over this set, so it holds the spans and nothing else
    c.type = CurveSet::CurveType::RoundBSpline;
    c.part = infrastructure;
    const char* skin = kind == LineKind::Hv || kind == LineKind::Guy ? "steel" : kind == LineKind::Clothesline ? "cord" : kind == LineKind::Rope ? "rope" : "black";
    c.material = finish(b, skin);
    Mesh hardware;
    hardware.default_part = infrastructure;
    Frame f{hardware, infrastructure};
    auto steel = finish(b, "steel"), black = finish(b, "black"), porcelain = finish(b, "porcelain");
    const bool detail = tile.passes.architectural_detail;

    auto on_span = [&](Vec3 a, Vec3 e, float t) { return lerp(a, e, t) - Z * (4 * sag * t * (1 - t)); };
    // Strands laid round one another, `lay` metres to the turn.
    auto twisted = [&](Vec3 a, Vec3 e, int strands, float strand_radius, float lay) {
        float around = strands < 2 ? 0 : strand_radius * (strands == 2 ? 1.f : 1.16f);
        int n = std::max(8, int(std::ceil(length(e - a) / lay * 9)));
        for (int k = 0; k < strands; ++k) {
            std::vector<Vec3> p;
            for (int i = 0; i <= n; ++i) {
                float t = float(i) / n;
                Vec3 d = normalize(on_span(a, e, std::min(1.f, t + .01f)) - on_span(a, e, std::max(0.f, t - .01f))), side = normalize(cross(Z, d)), up = cross(d, side);
                float turn = kTwoPi * (k / float(strands) + t * length(e - a) / lay);
                p.push_back(on_span(a, e, t) + (side * std::cos(turn) + up * std::sin(turn)) * around);
            }
            c.add_strand(p, std::vector<float>(p.size(), strand_radius), strands > 1 ? .25f * k : 0);
        }
    };
    auto conductor = [&](Vec3 a, Vec3 e) { b.conductors.push_back({origin + a, origin + e, sag}); };
    auto toward = [&](int i) { return normalize(i ? on_span({}, delta, .97f) - delta : on_span({}, delta, .03f)); };
    // The house end of a drop: a short mast with a weatherhead, and the leads that loop down before they enter it.
    auto service_head = [&](int i) {
        Vec3 o = i ? delta : Vec3{}, d = toward(i), in = -normalize(Vec3{d.x, d.y, 0}), side = cross(Z, in);
        Vec3 mast = o + in * .16f;
        auto pipe = finish(b, "meter_grey");
        // It runs on down the wall, or through the roof, to a box. Eaves differ in height, and it has to reach them all.
        f.rod(mast - Z * 1.5f, mast + Z * .16f, .019f, pipe, 14);
        f.box(mast - Z * 1.6f, {.16f, .11f, .24f}, pipe, .012f);
        f.rod(mast + Z * .13f, mast + Z * .2f - in * .06f, .036f, pipe, 14, 0, .75f);
        f.rod(mast + Z * .02f, mast + Z * .045f, .026f, steel, 14);
        f.rod(mast + Z * .03f, o + in * .05f, .006f, steel, 8);
        f.rod(o + in * .055f - Z * .022f, o + in * .055f + Z * .022f, .021f, porcelain, 14);
        for (float z : {-.2f, -.5f, -1.2f}) f.box(mast + Z * z + in * .015f, {.07f, .07f, .018f}, steel, .003f);
        for (int k = 0; k < 2; ++k) {
            Vec3 e = mast + Z * .16f - in * .055f + side * (.016f * (2 * k - 1)), a = o + d * (.16f + .08f * k), low = lerp(a, e, .5f) - Z * (.2f + .05f * k) + side * (.05f * (2 * k - 1));
            f.pipe(std::vector<Vec3>{a, lerp(a, low, .6f) - Z * .03f, low, lerp(low, e, .55f) - Z * .03f, e}, .0055f, black, 8);
            f.rod(a - d * .035f, a + d * .035f, .011f, black, 8);
        }
    };
    // A clamp on the pole and the wedge that grips the cable.
    auto dead_end = [&](int i, float grip) {
        auto& e = ends[i];
        Vec3 o = i ? delta : Vec3{}, d = toward(i);
        if (e.pole) {
            Vec3 back = e.pole->top - e.axis * dot(e.pole->top - e.p, e.axis) - origin, out = normalize(o - back);
            f.rod(back + out * .06f, o, .0085f, steel, 8);
            f.box(back + out * .125f, {.06f, .06f, .14f}, steel, .004f);
        }
        f.rod(o - e.axis * .035f, o + e.axis * .035f, .026f, porcelain, 16);
        f.rod(o, o + d * .1f, .005f, steel, 6);
        f.rod(o + d * .09f, o + d * .3f, grip * 1.7f, steel, 10, 0, .75f);
    };

    switch (kind) {
    case LineKind::Hv: {
        // On the pins of a crossarm, or fanned out level where there is none.
        int count = given;
        for (auto& e : ends)
            if (e.pole && e.pole->cables) count = std::min(v.find("cables") ? given : e.pole->cables, e.pole->cables);
        Vec3 across = normalize(Vec3{-delta.y, delta.x, 0});
        auto place = [&](int i, int k) {
            auto* p = ends[i].pole;
            if (!p || !p->cables) return (i ? delta : Vec3{}) + across * pin(k, count) * .5f;
            int first = (p->cables - count) / 2;
            return p->top - origin + p->arm * pin(first + (dot(across, p->arm) < 0 ? count - 1 - k : k), p->cables);
        };
        for (int k = 0; k < count; ++k) {
            Vec3 a = place(0, k), e = place(1, k);
            wire(c, a, e, sag, radius);
            conductor(a, e);
            if (!detail) continue;
            for (Vec3 o : {a, e}) { // preformed ties
                Vec3 d = normalize((o.x == a.x && o.y == a.y ? e - a : a - e));
                f.rod(o, o + d * .16f, radius * 1.7f, steel, 8, 0, .8f);
            }
        }
        break;
    }
    case LineKind::Lv: {
        if (given == 1) twisted({}, delta, 4, radius, .5f);
        for (int k = 0; k < given; ++k) {
            Vec3 a = ends[0].axis * (-.2f * k), e = delta - ends[1].axis * (.2f * k);
            if (given > 1) wire(c, a, e, sag, radius * .75f);
            conductor(a, e);
            for (int i : {0, 1})
                if (given > 1 && detail && ends[i].pole) {
                    Vec3 o = i ? e : a;
                    f.rod(o - ends[i].axis * .035f, o + ends[i].axis * .035f, .034f, porcelain, 16);
                    f.rod(o - ends[i].pole->arm * .13f, o, .007f, steel, 8);
                }
        }
        if (detail)
            for (int i : {0, 1}) {
                if (given == 1) dead_end(i, 2.2f * radius);
                else if (ends[i].pole) f.beam((i ? delta : Vec3{}) + ends[i].axis * .1f - ends[i].pole->arm * .09f, (i ? delta : Vec3{}) - ends[i].axis * (.2f * given - .1f) - ends[i].pole->arm * .09f, .04f, .012f, steel, ends[i].pole->arm);
            }
        break;
    }
    case LineKind::ServiceDrop:
        twisted({}, delta, std::clamp(given + 1, 2, 4), radius * .72f, .32f);
        conductor({}, delta);
        if (detail)
            for (int i : {0, 1}) {
                if (!ends[i].pole) {
                    service_head(i);
                    continue;
                }
                dead_end(i, 1.6f * radius);
                Vec3 o = i ? delta : Vec3{}, d = toward(i), rack = o - ends[i].pole->arm * .05f - ends[i].axis * .09f; // tap onto the line
                f.pipe(std::vector<Vec3>{o + d * .32f, o + d * .24f - Z * .15f, o + d * .08f - Z * .2f, rack - Z * .06f, rack}, .0055f, black, 8);
            }
        break;
    case LineKind::Telecom:
        for (int k = 0; k < given; ++k) {
            Vec3 a = ends[0].axis * (-.16f * k), e = delta - ends[1].axis * (.16f * k);
            float thick = k ? radius : 1.9f * radius;
            wire(c, a, e, sag, radius * .55f);
            wire(c, a - Z * (thick + radius * .55f), e - Z * (thick + radius * .55f), sag, thick); // lashed under its messenger
            conductor(a, e);
            if (!detail) continue;
            for (int i : {0, 1}) {
                if (!ends[i].pole) continue;
                Vec3 o = i ? e : a;
                f.box(o, {.05f, .05f, .09f}, steel, .004f);
                f.rod(o + ends[i].pole->arm * .16f, o, .008f, steel, 8);
            }
            if (k) continue;
            // Slack stored on the span, and the case where it is spliced.
            float near = clampf(1.6f / span, .04f, .3f), t0 = r.chance(.5f) ? near : 1 - near;
            Vec3 o = on_span({}, delta, t0) - Z * (2.4f * thick), d = normalize(on_span({}, delta, t0 + .01f) - on_span({}, delta, t0 - .01f));
            f.rod(o - d * .29f, o + d * .29f, .062f, black, 18);
            for (float s : {-.3f, .3f}) f.rod(o + d * (s * .85f), o + d * s, .05f, black, 16, 0, .7f);
            if (r.chance(.65f) && span > 9) {
                float t1 = t0 < .5f ? t0 + 1.7f / span : t0 - 1.7f / span;
                Vec3 m = on_span({}, delta, t1) - Z * (.13f + thick);
                for (int turn = 0; turn < 3; ++turn) {
                    std::vector<Vec3> loop;
                    for (int i = 0; i <= 28; ++i) {
                        float u = kTwoPi * i / 28, w = .43f - .025f * turn;
                        loop.push_back(m + d * (std::cos(u) * w) + Z * (std::sin(u) * (.105f - .012f * turn)) + normalize(cross(Z, d)) * (.014f * (turn - 1)));
                    }
                    f.pipe(loop, thick * .7f, black, 8);
                }
            }
        }
        break;
    case LineKind::Guy: {
        wire(c, {}, delta, sag, radius * .7f);
        if (!detail) break;
        int low = delta.z < 0 ? 1 : 0;
        Vec3 head = low ? Vec3{} : delta, foot = low ? delta : Vec3{}, d = normalize(foot - head);
        for (int i : {0, 1})
            if (ends[i].pole) {
                Vec3 o = i ? delta : Vec3{}, w = i == low ? -d : d;
                f.box(o - w * .02f, {.05f, .05f, .11f}, steel, .005f);
                f.rod(o, o + w * .34f, radius * 1.5f, steel, 10, 0, .7f);
            }
        Vec3 egg = head + d * std::min(2.2f, reach * .3f); // strain insulator
        f.rod(egg - d * .09f, egg, .02f, porcelain, 14, 0, 2.f);
        f.rod(egg, egg + d * .09f, .04f, porcelain, 14, 0, .5f);
        if (ends[low].pole) break;
        float guard = std::min(2.4f, reach * .45f);
        f.rod(foot - d * (.16f + guard), foot - d * .16f, .024f, finish(b, "guard_yellow"), 14);
        f.rod(foot - d * .36f, foot + d * .7f, .0095f, steel, 10); // anchor rod
        std::vector<Vec3> eye;
        Vec3 side = normalize(cross(Z, d)), up = cross(d, side);
        for (int i = 0; i <= 16; ++i) eye.push_back(foot - d * .4f + (d * std::cos(kTwoPi * i / 16) + up * std::sin(kTwoPi * i / 16)) * .034f);
        f.pipe(eye, .008f, steel, 8);
        break;
    }
    case LineKind::StringLight: {
        wire(c, {}, delta, sag, radius * .5f);
        if (!detail) break;
        auto glass = bulb(b);
        int n = std::max(2, int(std::lround(reach / .62f)));
        for (int i = 0; i < n; ++i) {
            float t = (i + .5f) / n, tilt = r.range(-.18f, .18f), way = r.range(0, kTwoPi);
            Vec3 o = on_span({}, delta, t), down = normalize(Vec3{std::cos(way) * tilt, std::sin(way) * tilt, -1});
            f.rod(o - down * .008f, o + down * .055f, .014f, black, 12);
            Basis e = Basis::from_normal(down);
            f.local(Mat4::from_basis(e.tangent, e.bitangent, e.normal, o + down * .05f)).lathe(std::vector<Vec2>{{.012f, 0}, {.018f, .012f}, {.028f, .03f}, {.0315f, .046f}, {.028f, .063f}, {.016f, .075f}, {0, .079f}}, glass, 18);
        }
        for (int i : {0, 1}) f.rod(i ? delta : Vec3{}, (i ? delta : Vec3{}) + toward(i) * .07f, .006f, steel, 8);
        break;
    }
    case LineKind::Clothesline:
    case LineKind::Rope: {
        float thick = kind == LineKind::Rope ? radius * .9f : std::min(radius, .008f) * .42f;
        if (kind == LineKind::Rope) twisted({}, delta, 3, thick * .55f, .075f);
        else wire(c, {}, delta, sag, thick);
        if (!detail) break;
        for (int i : {0, 1}) { // hitched round the pole, or knotted to a hook
            Vec3 o = i ? delta : Vec3{}, d = toward(i);
            if (ends[i].pole) {
                Vec3 heart = o - normalize(Vec3{d.x, d.y, 0}) * (grip_radius(*ends[i].pole) + .015f);
                Basis e = Basis::from_normal(ends[i].axis);
                std::vector<Vec3> hitch;
                for (int k = 0; k <= 44; ++k) hitch.push_back(heart + (e.tangent * std::cos(k * .44f) + e.bitangent * std::sin(k * .44f)) * (1.21f * grip_radius(*ends[i].pole) + thick) + ends[i].axis * ((k - 22) * .0011f));
                f.pipe(hitch, thick, c.material, 7);
            } else {
                f.rod(o - d * .05f, o + d * .004f, .004f, steel, 8);
            }
            f.rod(o + d * .01f, o + d * .055f, thick * 2.3f, c.material, 10, 0, .7f);
            Vec3 tail = o + d * .03f;
            f.pipe(std::vector<Vec3>{tail, tail + Vec3{.01f, .02f, -.05f}, tail + Vec3{-.005f, .015f, -.12f}, tail + Vec3{.012f, .01f, -.17f}}, thick, c.material, 7);
        }
        break;
    }
    }
    float low = INFINITY;
    for (int i = 0; i <= 16; ++i) {
        Vec3 p = origin + on_span({}, delta, i / 16.f);
        meta.height_m = std::max(meta.height_m, p.z - ground_at(p) + radius);
        low = std::min(low, p.z);
    }
    meta.area_m2 = 2 * radius * span * given;
    if (!hardware.empty()) model.meshes.push_back(std::move(hardware));
    model.bounds = geom_ops::compute_asset_bounds(model);
    tile.scene.assets.push_back({&model, Mat4d::translation(Vec3d(origin)), {.instance_id = meta.instance_id}});
    if (!detail) return;
    for (size_t i = 0; i < line.hangs.size(); ++i) {
        auto& hang = line.hangs[i];
        Rng own(Seed::from_u64(tile.seed).child("washing", meta.instance_id).child(i));
        int variant = own.range_int(0, 2);
        float size = own.range(.9f, 1.06f), t = clampf(hang.s / std::max(1e-3f, span), 0, 1);
        Vec3 d = normalize(on_span({}, delta, std::min(1.f, t + .02f)) - on_span({}, delta, std::max(0.f, t - .02f)));
        // Everything on the tile blows the same way.
        constexpr Vec2 wind{.62f, .78f};
        if (cross2({d.x, d.y}, wind) < 0) d = -d;
        Vec3 across = normalize(cross(Z, d));
        auto xf = Mat4::from_basis(d * size, across * size, cross(d, across) * size, origin + on_span({}, delta, t));
        InstanceState state;
        state.instance_id = meta.instance_id;
        state.tint_scale = hang.tint;
        state.nir_scale = lerpf(1, luminance(hang.tint), .35f);
        tile.scene.assets.push_back({&washing(b, hang.item, variant), Mat4d::from_mat4(xf), state});
    }
}
} // namespace

void Builder::power_line(const Value& v, InstanceMeta& meta) {
    const auto& line = line_specs.at(meta.instance_id);
    if (!line.crossarms) return overhead(*this, v, line, meta);
    Pole a = poles.at(line.ends[0].pole), b = poles.at(line.ends[1].pole);
    int count = v.get("cables", std::min(a.cables, b.cables));
    if (count < 1 || count > std::min(a.cables, b.cables))
        throw std::runtime_error("Power line requires matching attachment points");
    Vec3 delta = b.top - a.top;
    Vec3 across{-delta.y, delta.x, 0};
    float span = positive(length(across), "Horizontal span");
    float radius = positive(v.get("cable_radius_m", .008f), "cable_radius_m");
    meta.height_m = std::max(a.height, b.height) + radius;
    meta.area_m2 = 2 * radius * span * count;
    // Default tension / weight per unit length is a 350 m catenary constant.
    float sag = v.get("sag_m", std::min(span * span / (8 * 350), .04f * span));
    if (sag < 0) throw std::runtime_error("Negative power line sag");
    auto& model = asset("power_line");
    auto& c = model.curves.emplace_back();
    c.type = CurveSet::CurveType::RoundBSpline;
    c.part = infrastructure;
    c.material = material("galvanized_steel", B::GalvanizedSteel);
    auto offset = [&](const Pole& p, int i) {
        int first = (p.cables - count) / 2;
        return p.arm * pin(first + (dot(across, p.arm) < 0 ? count - 1 - i : i), p.cables);
    };
    for (int i = 0; i < count; ++i) {
        Vec3 start = offset(a, i), end = delta + offset(b, i);
        wire(c, start, end, sag, radius);
        conductors.push_back({a.top + start, a.top + end, sag});
    }
    model.bounds = geom_ops::compute_asset_bounds(model);
    tile.scene.assets.push_back({&model, Mat4d::translation(Vec3d(a.top)), {.instance_id = meta.instance_id}});
}
} // namespace sierra::tile
