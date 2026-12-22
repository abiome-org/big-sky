#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

Vec3 polar(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

// Replace every interior corner of a polyline with a short bend, as a conduit
// bender or a pressed elbow would.
std::vector<Vec3> fillet(const std::vector<Vec3>& pts, float radius) {
    std::vector<Vec3> out{pts.front()};
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
        Vec3 in = pts[i - 1] - pts[i], on = pts[i + 1] - pts[i];
        float cut = std::min(radius, .47f * std::min(length(in), length(on)));
        Vec3 a = pts[i] + normalize(in) * cut, b = pts[i] + normalize(on) * cut;
        for (int k = 0; k <= 6; ++k) {
            float t = k / 6.f;
            out.push_back(lerp(lerp(a, pts[i], t), lerp(pts[i], b, t), t));
        }
    }
    out.push_back(pts.back());
    return out;
}

// Fabrication frame: everything is appended to one mesh, in a movable local frame.
struct Kit {
    Mesh& mesh;
    PartId part = 0;
    Mat4 frame{};

    Kit in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Kit at(Vec3 p) const { return in(Mat4::translation(p)); }
    Kit turn(float yaw) const { return in(Mat4::rotation_z(yaw)); }
    Kit as(PartId id) const { return {mesh, id, frame}; }

    void add(const Mesh& src, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, src, frame * xf, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(c), tint);
    }
    // Vertical frustum from z0 to z1.
    void drum(Vec3 c, float r0, float r1, float h, MaterialId mat, int sides = 24, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, h, sides, 1, mat, part), Mat4::translation(c), tint);
    }
    void ring(Vec3 c, float inner, float outer, float h, MaterialId mat, int sides = 32) const {
        add(geom_ops::make_hollow_cylinder(inner, outer, h, sides, 1, mat, part), Mat4::translation(c));
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 8, float tint = 0) const {
        auto f = Basis::from_normal(normalize(b - a));
        add(geom_ops::make_cylinder(r, r, length(b - a), sides, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    void sweep(const std::vector<Vec2>& profile, const std::vector<Vec3>& path, MaterialId mat, Vec3 up = Z,
               bool closed = true, bool caps = false, float tint = 0) const {
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2(1)});
        SweepOptions o;
        o.up = up;
        o.steps_per_span = 1;
        o.closed_profile = closed;
        o.cap_ends = caps;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(profile, knots, o), {}, tint);
    }
    void pipe(const std::vector<Vec3>& corners, float r, MaterialId mat, float bend = .12f, int sides = 12,
              float tint = 0) const {
        std::vector<Vec2> circle;
        for (int i = 0; i < sides; ++i) {
            Vec3 p = polar(kTwoPi * i / sides, r);
            circle.push_back({p.x, p.y});
        }
        auto path = fillet(corners, bend);
        Vec3 run = normalize(path[1] - path[0]);
        sweep(circle, path, mat, std::abs(run.z) > .9f ? X : Z, true, true, tint);
    }
    // Local X follows the member and local Z stays as near to `up` as it can.
    Kit along(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a), v = normalize(cross(up, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, Vec3 up = Z, float bevel = 0,
             float tint = 0) const {
        along(a, b, up).box({}, {length(b - a), w, h}, mat, bevel, tint);
    }
    void ibeam(Vec3 a, Vec3 b, float h, float w, MaterialId mat, Vec3 up = Z, float tint = 0) const {
        auto k = along(a, b, up);
        float len = length(b - a), flange = std::max(.008f, h * .055f);
        k.box({}, {len, std::max(.006f, h * .035f), h - 2 * flange}, mat, 0, tint);
        for (float s : {-1.f, 1.f}) k.box(Z * (s * (h - flange) * .5f), {len, w, flange}, mat, .0015f, tint);
    }
    void angle(Vec3 a, Vec3 b, float leg, MaterialId mat, Vec3 up = Z, float tint = 0) const {
        auto k = along(a, b, up);
        float len = length(b - a), t = std::max(.004f, leg * .1f);
        k.box({0, 0, t * .5f}, {len, leg, t}, mat, 0, tint);
        k.box({0, (t - leg) * .5f, leg * .5f}, {len, t, leg}, mat, 0, tint);
    }
};

// Regular surface with measured per-vertex reflectance.
Mesh sheet(int nx, int ny, MaterialId mat, PartId part, const std::function<Vec3(float, float)>& position,
           const std::function<Vec4(Vec3)>& reflectance) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            Vec3 p = position(float(i) / nx, float(j) / ny);
            m.positions.push_back(p);
            m.uvs.push_back({p.x, p.y});
            m.vertex_albedo.push_back(reflectance(p));
            if (i == nx || j == ny) continue;
            uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

struct Shop {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;

    MaterialId make(const char* name, B base, D detail, Vec3 rgb, float nir, float rough, float metal = 0,
                    float bump = .06f, float scale = 40, float coat = 0, Vec3 grime = {.12f, .105f, .08f}) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.coat_weight = coat;
        m.weathering_tint = grime;
        return asset.custom_materials.register_material(m);
    }
    // Meshes are addressed by reference while an assembly is built.
    Mesh& mesh(const char* name) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return m;
    }
    InstanceGroup repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }
    void finish(float ground_z) {
        AttrBakeOptions bake;
        bake.ground_z = ground_z;
        geom_ops::populate_surface_attrs(asset, bake);
        // Prototype heights are local to the prototype. Clear them so that
        // rising damp is only applied to parts built in place.
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Tank : Shop {
    float radius = clampf(params.get_float("diameter", 4) * .5f, 1.2f, 4);
    float total = clampf(params.get_float("height", 9), 6, 16);
    float roofZ = .14f;
    float eave = total - 1.74f, floorZ = eave - clampf(.36f * total, 2.4f, 5.f);
    float steel = floorZ - .40f; // Top of the main girders.
    float leg = radius * .70f, pad = radius + .55f;
    float dirt = saturate(.2f + .8f * env.weathering), old = saturate(env.age);

    PartId pRoof = asset.register_part("Rooftop slab", "building.roof");
    PartId pSteel = asset.register_part("Trestle steel", "infrastructure.steel_frame");
    PartId pStave = asset.register_part("Cedar staves", "utility.water_tank");
    PartId pHoop = asset.register_part("Tension hoops and lugs", "utility.tank_hoop");
    PartId pJoist = asset.register_part("Timber chime joists", "utility.tank_support");
    PartId pCap = asset.register_part("Shingled conical cap", "building.roof_shingle");
    PartId pPipe = asset.register_part("Riser and overflow", "utility.pipe");
    PartId pLadder = asset.register_part("Access ladder", "infrastructure.access");

    MaterialId cedar = make("silvered_cedar_stave", B::WeatheredTimber, D::WoodGrain, {.18f, .125f, .082f}, .30f, .84f, 0,
                            .16f, 46, 0, {.040f, .033f, .026f});
    MaterialId shingle = make("cedar_shingle", B::WeatheredTimber, D::WoodGrain, {.066f, .050f, .037f}, .16f, .88f, 0, .14f,
                              60, 0, {.045f, .038f, .029f});
    MaterialId timber = make("creosoted_joist", B::WeatheredTimber, D::WoodGrain, {.085f, .06f, .042f}, .17f, .86f, 0, .18f,
                             40);
    MaterialId paint = make("oxide_red_steel", B::RustedSteel, D::RustedMetal, {.074f, .036f, .027f}, .13f, .68f, 0, .06f,
                            34);
    MaterialId hoopMat = make("hoop_rod", B::RustedSteel, D::RustedMetal, {.088f, .058f, .042f}, .13f, .6f, .35f, .08f, 60);
    MaterialId zinc = make("hot_dip_steel", B::GalvanizedSteel, D::CorrugatedMetal, {.30f, .32f, .33f}, .28f, .5f, .72f,
                           .03f, 55);
    MaterialId jacket = make("riser_jacket", B::GalvanizedSteel, D::CorrugatedMetal, {.46f, .47f, .48f}, .46f, .4f, .8f,
                             .03f, 22);
    MaterialId membrane = make("granule_cap_sheet", B::AsphaltWeathered, D::StuccoTrowel, {.17f, .17f, .165f}, .2f, .92f, 0,
                               .1f, 55);
    MaterialId brick = mat_id(B::WeatheredRedBrick);
    MaterialId stone = make("coping_stone", B::CastConcrete, D::LimeMortar, {.27f, .255f, .22f}, .29f, .86f, 0, .15f, 45);
    MaterialId lead = make("lead_flashing", B::GalvanizedSteel, D::None, {.17f, .18f, .19f}, .2f, .6f, .4f);
    MaterialId black = mat_id(B::DarkInterior);

    void roof() {
        auto field = sheet(120, 120, membrane, pRoof,
                           [&](float u, float v) {
                               Vec3 p{lerpf(-pad, pad, u) * .95f, lerpf(-pad, pad, v) * .95f, roofZ};
                               p.z += .0025f * gradient_noise(p * 3);
                               return p;
                           },
                           [&](Vec3 p) {
                               float n = fbm(p * 1.2f + Vec3(6), 5), f = fbm(p * 6 + Vec3(2), 3);
                               float lap = p.x / .96f + 40.5f;
                               float seam = std::exp(-std::pow((lap - std::round(lap)) / .02f, 2.f));
                               float drip = std::exp(-std::pow((length(Vec2{p.x, p.y}) - radius) / .20f, 2.f));
                               float wet = saturate(smoothstep(.03f, .30f, n + .1f * f) + drip * (.5f + n));
                               float tide = std::exp(-std::pow((n + .1f * f - .03f) / .03f, 2.f));
                               Vec3 c = Vec3{.14f, .138f, .13f} * (1 + .28f * f - .45f * seam);
                               c = lerp(c, {.075f, .072f, .055f}, .66f * wet * dirt);
                               c = lerp(c, {.30f, .28f, .235f}, .34f * tide * dirt);
                               return Vec4{c, luminance(c) * 1.1f};
                           });
        field.name = "Roof membrane";
        asset.meshes.push_back(std::move(field));
        Kit k{mesh("Roof slab and brick edge"), pRoof};
        k.box({0, 0, (roofZ - .56f) * .5f}, {2 * pad - .16f, 2 * pad - .16f, roofZ + .50f}, stone);
        // Low brick kerb, laid in stretcher courses under stone coping.
        constexpr float bl = .203f, bh = .057f, joint = .011f;
        for (int side = 0; side < 4; ++side) {
            auto e = k.turn(side * kHalfPi).at({0, pad - .09f, 0});
            e.box({0, 0, -.13f}, {2 * pad - .02f, .165f, .62f}, mat_id(B::LimeMortar));
            int count = int((2 * pad) / (bl + joint));
            float step = 2 * pad / count;
            for (int row = 0; row < 7; ++row)
                for (int i = 0; i < count; ++i) {
                    Rng r(seed.child("kerb", side * 10000 + row * 200 + i));
                    float x = (i + .5f + (row % 2 ? .25f : -.25f)) * step - pad;
                    if (std::abs(x) > pad - .04f) continue;
                    float push = r.range(-.003f, .003f), tone = r.range(-.95f, .95f);
                    e.box({x, .006f + push, -.21f + row * (bh + joint)}, {step - joint, .17f, bh}, brick, .004f, tone);
                }
            int caps = std::max(2, int(std::round(2 * pad / .92f)));
            for (int i = 0; i < caps; ++i) {
                Rng r(seed.child("coping", side * 100 + i));
                float w = 2 * pad / caps, tone = r.range(-.5f, .5f);
                e.box({(i + .5f) * w - pad, .0f, .268f}, {w - .010f, .25f, .062f}, stone, .010f, tone);
            }
        }
    }

    void trestle(InstanceGroup& bolts) {
        Kit k{mesh("Trestle"), pSteel};
        float top = steel - .30f, mid = lerpf(roofZ, top, .50f);
        std::array<Vec3, 4> foot;
        for (int i = 0; i < 4; ++i) foot[i] = {(i == 0 || i == 3 ? 1.f : -1.f) * leg, (i < 2 ? 1.f : -1.f) * leg, 0};
        for (Vec3 p : foot) {
            k.as(pRoof).box(p + Z * (roofZ + .07f), {.60f, .60f, .20f}, stone, .025f);
            k.as(pRoof).box(p + Z * (roofZ + .015f), {.76f, .76f, .035f}, lead, .012f);
            k.box(p + Z * (roofZ + .182f), {.40f, .40f, .025f}, paint, .003f);
            k.ibeam(p + Z * (roofZ + .19f), p + Z * top, .21f, .205f, paint, X);
            for (float sx : {-1.f, 1.f})
                for (float sy : {-1.f, 1.f}) {
                    bolts.add(Mat4::translation(p + Vec3{sx * .155f, sy * .155f, roofZ + .195f}) * Mat4::scale(1.5f));
                    k.bar(p + Vec3{sx * .10f, sy * .108f, roofZ + .195f}, p + Vec3{sx * .10f, sy * .108f, roofZ + .36f}, .010f, .085f, paint, X);
                }
            k.box(p + Z * (top + .012f), {.27f, .27f, .024f}, paint, .002f);
        }
        for (int i = 0; i < 4; ++i) {
            Vec3 a = foot[i], b = foot[(i + 1) % 4], along = normalize(b - a);
            Vec3 out = normalize((a + b) * .5f);
            // Double-angle struts at mid-height and under the girders.
            for (float z : {mid, top - .16f})
                for (float s : {-1.f, 1.f})
                    k.angle(a + along * .1f + out * (s * .012f) + Z * z, b - along * .1f + out * (s * .012f) + Z * z, .076f, paint, s > 0 ? Z : -Z);
            auto tie = [&](float z0, float z1, float shift) {
                for (int d = 0; d < 2; ++d) {
                    Vec3 p = (d ? b : a) + Z * z0 + out * (shift + d * .034f), q = (d ? a : b) + Z * z1 + out * (shift + d * .034f);
                    Vec3 dir = normalize(q - p);
                    p += dir * .20f;
                    q = q - dir * .20f;
                    k.rod(p, q, .0135f, paint, 10);
                    // Turnbuckle: two bars around an open centre.
                    Vec3 c = lerp(p, q, .24f), side = normalize(cross(dir, out));
                    for (float s : {-1.f, 1.f}) k.bar(c - dir * .12f + side * (s * .024f), c + dir * .12f + side * (s * .024f), .014f, .022f, zinc, out);
                    for (float s : {-1.f, 1.f}) k.rod(c + dir * (s * .10f), c + dir * (s * .145f), .025f, zinc, 8);
                }
            };
            tie(roofZ + .36f, mid - .06f, .0f);
            tie(mid + .06f, top - .24f, .0f);
            for (Vec3 p : {a, b})
                for (float z : {roofZ + .42f, mid, top - .17f}) {
                    float s = length(p - a) < .01f ? 1.f : -1.f;
                    auto g = k.along(p + along * (s * .10f) + Z * z, p + along * (s * .32f) + Z * z, Z);
                    g.box({0, 0, 0}, {.22f, .011f, .26f}, paint, .002f);
                    for (float u : {-.06f, .05f})
                        for (float v : {-.07f, .07f})
                            bolts.add(g.frame * Mat4::translation({u, out.y + out.x > 0 ? .006f : -.006f, v}) * Mat4::rotation_x(out.y + out.x > 0 ? -kHalfPi : kHalfPi));
                }
        }
        // Main girders, cross beams, then the timber grillage the tank sits on.
        for (float s : {-1.f, 1.f}) k.ibeam({-leg - .42f, s * leg, steel - .15f}, {leg + .42f, s * leg, steel - .15f}, .28f, .17f, paint);
        for (int i = -2; i <= 2; ++i) k.ibeam({i * leg * .5f, -radius * .96f, steel + .08f}, {i * leg * .5f, radius * .96f, steel + .08f}, .16f, .11f, paint);
        auto j = k.as(pJoist);
        int joists = std::max(5, int(std::round(2 * radius / .36f)));
        for (int i = 0; i < joists; ++i) {
            Rng r(seed.child("joist", i));
            float y = ((i + .5f) / joists * 2 - 1) * (radius - .05f), half = std::sqrt(std::max(.05f, radius * radius * 1.03f - y * y));
            float extra = r.range(-.03f, .05f), tone = r.range(-.8f, .7f);
            j.box({0, y, floorZ - .125f}, {2 * half + extra, .098f, .235f}, timber, .008f, tone);
        }
    }

    float shellRadius(float z) const { return radius * (1 - .028f * (z - floorZ) / (eave - floorZ)); }

    void staves() {
        Mesh wall;
        wall.name = "Cedar stave shell";
        Kit k{wall, pStave};
        int count = std::max(24, int(std::round(kTwoPi * radius / .146f)));
        float bottom = floorZ - .055f, top = eave + .03f;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("stave", i));
            float tone = r.range(.72f, 1.30f), grey = r.range(.15f, .8f) * (.35f + .65f * old), wet = r.range(-.25f, .22f);
            float cut = r.range(-.014f, .014f), proud = r.range(-.0025f, .0025f), warm = r.range(.93f, 1.07f);
            bool replaced = r.chance(.045f);
            if (replaced) { grey *= .2f; tone = 1.35f; wet = -.35f; }
            Vec3 key = r.unit_sphere() * 60;
            float a0 = kTwoPi * i / count, width = kTwoPi / count;
            k.add(sheet(6, 54, cedar, pStave,
                        [&](float u, float v) {
                            float z = lerpf(bottom + cut, top, v);
                            // Eased arrises leave a V-groove at every joint.
                            // Columns crowd towards the edges to resolve it.
                            float s = saturate(.5f + (u - .5f) * 1.36f);
                            float edge = std::min(s, 1 - s) * width * radius;
                            float groove = .0085f * (1 - smoothstep(0, .009f, edge));
                            return polar(a0 + s * width, shellRadius(z) + proud - groove, z);
                        },
                        [&](Vec3 p) {
                            float h = (p.z - floorZ) / (eave - floorZ);
                            float a = std::atan2(p.y, p.x);
                            float grain = fbm(key + Vec3{a * radius * 60, p.z * 1.1f, 0}, 3);
                            float weep = fbm(Vec3{a * 7.3f, p.z * .34f, 3}, 4);
                            float under = std::exp(-14 * std::fmod(h * 6.3f, 1.f)) * smoothstep(-.05f, .25f, weep);
                            float around = std::cos(a * .5f - .4f);
                            float damp = saturate(dirt * (smoothstep(-.06f, .30f, weep + wet + .22f * (1 - h) - .06f * h) + .45f * std::exp(-h * 9)) * (1.05f + .9f * env.moisture));
                            float seepage = smoothstep(.012f, .001f, std::abs(std::remainder(a - a0, width)) * radius) * smoothstep(.9f, .1f, h);
                            Vec3 raw = Vec3{.122f * warm, .063f, .031f / warm} * tone, silver = Vec3{.080f, .068f, .055f} * tone;
                            Vec3 c = lerp(raw, silver, saturate(grey + .25f * grain + .12f * around)) * (1 + .32f * grain);
                            c = lerp(c, {.016f, .012f, .009f}, saturate(.9f * damp + .30f * under * dirt + .40f * seepage * dirt));
                            float moss = saturate(env.moisture * 1.6f * smoothstep(.12f, .42f, weep + .3f * std::exp(-h * 6)) * std::exp(-h * 3.2f));
                            c = lerp(c, {.055f, .068f, .026f}, moss * .6f);
                            return Vec4{c, lerpf(luminance(c) * 1.9f, .30f, moss * .5f)};
                        }));
        }
        // Close the shell from below and give the stave tops some thickness.
        asset.meshes.push_back(std::move(wall));
        Kit f{mesh("Tank floor and rim"), pStave};
        f.drum({0, 0, floorZ - .01f}, radius - .03f, radius - .03f, .05f, timber, 72);
        f.ring({0, 0, eave - .08f}, shellRadius(eave) - .075f, shellRadius(eave) - .006f, .105f, timber, 72);
    }

    void hoops() {
        Prototype lug;
        lug.name = "Malleable hoop lug";
        {
            Kit k{lug.meshes.emplace_back(), pHoop};
            k.box({0, .016f, 0}, {.12f, .030f, .05f}, hoopMat, .007f);
            for (float s : {-1.f, 1.f}) {
                k.rod({-.09f, .018f, s * .013f}, {.13f, .018f, s * .013f}, .0085f, hoopMat, 8);
                k.rod({s * .064f, .018f, s * .013f}, {s * .084f, .018f, s * .013f}, .0165f, zinc, 6);
            }
        }
        auto lugs = repeat(std::move(lug));
        Kit k{mesh("Tension hoops"), pHoop};
        // Hydrostatic load sets the pitch: hoops crowd towards the floor.
        constexpr int count = 15;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("hoop", i));
            float t = float(i) / (count - 1), z = floorZ + .10f + (eave - floorZ - .26f) * std::pow(t, 1.42f);
            float tilt = r.range(-.0035f, .0035f), heading = r.range(0, kTwoPi), start = (i % 3) * 2.05f + r.range(-.16f, .16f), tone = r.range(-.5f, .5f);
            float hr = shellRadius(z) + .0085f;
            std::vector<Vec3> ring;
            for (int j = 0; j <= 96; ++j) {
                float a = start + kTwoPi * j / 96;
                ring.push_back(polar(a, hr, z + tilt * radius * std::cos(a - heading)));
            }
            std::vector<Vec2> bar;
            for (int j = 0; j < 8; ++j) bar.push_back({.0105f * std::cos(kTwoPi * j / 8), .0105f * std::sin(kTwoPi * j / 8)});
            k.sweep(bar, ring, hoopMat, Z, true, true, tone);
            for (float half : {0.f, kPi}) {
                float a = start + half;
                Vec3 n = polar(a);
                lugs.add(Mat4::from_basis(cross(n, Z), n, Z, polar(a, hr - .003f, z + tilt * radius * std::cos(a - heading))));
            }
        }
        place(std::move(lugs));
    }

    void cap() {
        float brim = radius + .20f, z0 = eave - .035f, apex = total - .30f, crown = .15f;
        float run = brim - crown, rise = apex - z0, slope = std::hypot(run, rise);
        Kit k{mesh("Conical cap"), pCap};
        k.drum({0, 0, z0}, brim - .02f, crown * .6f, rise - .02f, timber, 72);
        k.ring({0, 0, z0 - .06f}, brim - .055f, brim - .025f, .085f, timber, 72);
        for (int i = 0; i < 24; ++i) k.turn(kTwoPi * i / 24).box({brim - .13f, 0, z0 - .045f}, {.20f, .045f, .07f}, timber, .004f);

        std::array<InstanceGroup, 4> pieces;
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("shingle", i));
            Prototype p;
            p.name = "Split cedar shingle";
            // Unit width, butt at the origin, tapering up-slope along +Y.
            Mesh m = geom_ops::make_beveled_box({.5f, .165f, .0065f}, .0012f, shingle, pCap);
            float cup = r.range(-.004f, .007f), chip = r.range(-.012f, .012f);
            for (Vec3& q : m.positions) {
                float v = (q.y + .165f) / .33f;
                if (q.z > 0) q.z *= lerpf(1, .15f, v);
                q.z += cup * (4 * q.x * q.x - .33f) * (1 - v) + .0065f;
                if (v < .1f) q.y += chip * q.x;
                q.y += .165f;
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            p.meshes.push_back(std::move(m));
            pieces[i] = repeat(std::move(p));
        }
        float exposure = .132f, pitch = std::atan2(rise, run);
        int courses = int((slope - .02f) / exposure);
        for (int c = 0; c < courses; ++c) {
            Rng row(seed.child("course", c));
            float s = c * exposure - .03f, r0 = brim - s * std::cos(pitch), z = z0 + s * std::sin(pitch);
            int count = std::max(9, int(kTwoPi * r0 / .135f));
            float offset = row.uniform();
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("cap", c * 1000 + i));
                float a = kTwoPi * (i + offset) / count, slip = r.range(-.010f, .008f), skew = r.range(-.022f, .022f), tone = r.range(.42f, 1.55f);
                int kind = r.range_int(0, 3);
                bool gone = r.chance(.012f * old + .35f * env.wind_damage);
                if (gone) continue;
                float wash = fbm(Vec3{std::cos(a) * 2, std::sin(a) * 2, z * 1.2f}, 3);
                Vec3 out = polar(a), up = normalize(Vec3{-out.x * std::cos(pitch), -out.y * std::cos(pitch), std::sin(pitch)});
                Vec3 side = normalize(cross(up, normalize(out * std::sin(pitch) + Z * std::cos(pitch))));
                Vec3 n = cross(side, up);
                float w = kTwoPi * r0 / count * r.range(.93f, .99f);
                InstanceState st;
                st.tint_scale = Vec3{1 + .1f * wash, 1, 1 - .1f * wash} * (tone * (1 + .55f * wash));
                pieces[kind].add(Mat4::from_basis(side, up, n, polar(a, r0, z) + up * slip + n * .010f) * Mat4::rotation_x(.045f) *
                                     Mat4::rotation_z(skew) * Mat4::scale({w, 1, 1}), st);
            }
        }
        for (auto& g : pieces) place(std::move(g));

        // Hinged inspection hatch on the ladder side of the cone.
        float ha = hatchAngle(), hs = slope * .30f;
        Vec3 out = polar(ha), up = normalize(Vec3{-out.x * std::cos(pitch), -out.y * std::cos(pitch), std::sin(pitch)});
        Vec3 n = normalize(out * std::sin(pitch) + Z * std::cos(pitch)), side = cross(up, n);
        auto h = k.in(Mat4::from_basis(side, up, n, polar(ha, brim - hs * std::cos(pitch), z0 + hs * std::sin(pitch)) + n * .06f));
        h.box({}, {.54f, .54f, .09f}, timber, .006f);
        h.box({0, 0, .055f}, {.61f, .61f, .024f}, lead, .008f);
        for (float s : {-.2f, .2f}) h.box({s, .27f, .072f}, {.05f, .13f, .010f}, hoopMat, .002f);
        h.pipe({{-.07f, -.27f, .06f}, {-.07f, -.27f, .11f}, {.07f, -.27f, .11f}, {.07f, -.27f, .06f}}, .008f, hoopMat, .02f, 6);

        // Lead cone, turned finial and lightning point.
        k.drum({0, 0, apex - .13f}, .30f, .075f, .185f, lead, 32);
        k.drum({0, 0, apex + .05f}, .062f, .042f, .055f, timber, 20);
        for (int i = 0; i < 8; ++i) {
            float a = -kHalfPi + kPi * i / 8, b = -kHalfPi + kPi * (i + 1) / 8;
            k.drum({0, 0, apex + .165f + .075f * std::sin(a)}, .075f * std::cos(a) + .001f, .075f * std::cos(b) + .001f, .075f * (std::sin(b) - std::sin(a)), lead, 20);
        }
        k.drum({0, 0, apex + .23f}, .012f, .003f, .07f, hoopMat, 10);
    }

    float hatchAngle() const { return 1.02f; }

    void plumbing() {
        Kit k{mesh("Riser, overflow and ladder"), pPipe};
        // Jacketed supply riser under the middle of the tank.
        k.drum({0, 0, roofZ - .02f}, .30f, .235f, .16f, lead, 32);
        k.drum({0, 0, roofZ}, .19f, .19f, floorZ - roofZ - .02f, jacket, 36);
        for (float z = roofZ + .30f; z < floorZ - .1f; z += .62f) {
            k.drum({0, 0, z}, .194f, .194f, .022f, zinc, 36);
            k.drum({0, 0, z + .28f}, .1915f, .1915f, .007f, jacket, 36, -.7f);
        }
        k.drum({0, 0, floorZ - .36f}, .25f, .25f, .03f, paint, 32);
        k.pipe({{.55f, -.35f, floorZ}, {.55f, -.35f, floorZ - .62f}, {.55f, -leg + .16f, floorZ - .62f}, {.55f, -leg + .16f, roofZ + .26f},
                {.55f, -leg - .22f, roofZ + .26f}}, .044f, zinc, .13f, 16);
        float aim = 2.62f;
        Vec3 o = polar(aim);
        k.pipe({o * (radius - .1f) + Z * (eave - .28f), o * (radius + .13f) + Z * (eave - .28f), o * (radius + .13f) + Z * (floorZ - .7f)}, .038f, zinc, .10f, 14);
        for (float z : {floorZ + .4f, floorZ + 1.5f, eave - .8f}) k.rod(o * (radius - .02f) + Z * z, o * (radius + .16f) + Z * z, .010f, hoopMat, 8);

        auto l = k.as(pLadder);
        Vec3 out = polar(hatchAngle()), side = cross(Z, out);
        auto place3 = [&](float s, float d, float z) { return side * s + out * (radius + d) + Z * z; };
        float reach = .30f;
        for (float s : {-.21f, .21f}) {
            l.pipe({place3(s, reach, roofZ), place3(s, reach, eave + .30f), place3(s, -.32f, eave + .30f + .33f)}, .019f, zinc, .2f, 10);
            l.box(place3(s, reach, roofZ + .008f), {.12f, .12f, .016f}, zinc, .003f);
            for (float z : {floorZ + .35f, floorZ + 1.7f, eave - .35f}) l.rod(place3(s, .0f, z), place3(s, reach, z), .011f, zinc, 8);
            l.rod(place3(s, reach, steel - .1f), place3(s, -.30f, steel - .1f), .013f, zinc, 8);
        }
        for (float z = roofZ + .30f; z < eave + .26f; z += .30f) l.rod(place3(-.21f, reach, z), place3(.21f, reach, z), .0105f, zinc, 8);
        for (float z = floorZ - 1.7f; z < eave + .1f; z += .74f) {
            std::vector<Vec3> arc;
            for (int i = 0; i <= 18; ++i) {
                float a = lerpf(-1.95f, 1.95f, i / 18.f);
                arc.push_back(place3(.35f * std::sin(a), reach + .13f + .36f * std::cos(a), z));
            }
            l.sweep({{-.003f, -.022f}, {.003f, -.022f}, {.003f, .022f}, {-.003f, .022f}}, arc, zinc, Z, true, true);
        }
        for (int i = 0; i < 5; ++i) {
            float a = lerpf(-1.35f, 1.35f, i / 4.f), s = .344f * std::sin(a), d = reach + .13f + .354f * std::cos(a);
            Vec3 n = normalize(side * std::sin(a) + out * std::cos(a));
            l.bar(place3(s, d, floorZ - 1.74f), place3(s, d, eave + .02f), .03f, .005f, zinc, n);
        }
    }

    void setting() {
        CutoutVolume grade;
        grade.half_extents = {pad + .4f, pad + .4f, 1};
        grade.blend_width = 3;
        grade.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(grade);
        auto& t = asset.terrain_hint;
        t.patch_radius = 26;
        t.slope_deg = .4f;
        t.relief_amplitude = .12f;
        t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
        t.scatter_grass = false;
        t.preferred_camera_dist = 16;
        t.preferred_target_z = total * .62f;
        asset.estimated_mass_kg = kPi * radius * radius * (eave - floorZ) * 1000. + 5200;
    }

    void build() {
        Prototype hex;
        hex.name = "Hex bolt and washer";
        {
            Kit k{hex.meshes.emplace_back(), pSteel};
            k.drum({0, 0, -.002f}, .021f, .021f, .006f, paint, 12);
            k.drum({0, 0, .004f}, .0145f, .0135f, .012f, paint, 6);
        }
        auto bolts = repeat(std::move(hex));
        roof();
        trestle(bolts);
        staves();
        hoops();
        cap();
        plumbing();
        place(std::move(bolts));
        setting();
        finish(0);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "rooftop_water_tank_wood";
    out.category = "structure.utility";
    out.meshes.reserve(64);
    Tank{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rooftop_water_tank_wood", "structure.utility",
                    "Cedar-stave rooftop water tank with hoops and shingled cap on a braced steel trestle",
                    generate_asset)
