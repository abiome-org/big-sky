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

struct Bank : Shop {
    float roofZ = .12f, seat = .80f, sump = 1.28f, head = 2.72f, deck = 3.12f;
    float cellW = 3.3f, cellD = 3.4f, gap = 1.0f;
    float hx = cellW * .5f, hy = cellD * .5f, cx = (gap + cellW) * .5f;
    float padX = 4.55f, padY = 2.85f;
    float dirt = saturate(.2f + .8f * env.weathering);
    bool frp = params.get_string("casing", "galvanized") == "frp";

    PartId pRoof = asset.register_part("Modified bitumen roof", "building.roof");
    PartId pCurb = asset.register_part("Roof edge", "building.wall");
    PartId pSteel = asset.register_part("Dunnage beams", "infrastructure.steel_frame");
    PartId pCasing = asset.register_part("Tower casing and basin", "mechanical.casing");
    PartId pLouver = asset.register_part("Air intake louvers", "mechanical.louver");
    PartId pFill = asset.register_part("Heat exchange fill", "mechanical.fill");
    PartId pFan = asset.register_part("Fans and drives", "mechanical.fan");
    PartId pShroud = asset.register_part("Fan cylinders and guards", "mechanical.fan_shroud");
    PartId pAccess = asset.register_part("Ladder, catwalk and rails", "infrastructure.access");
    PartId pPipe = asset.register_part("Insulated condenser water piping", "mechanical.pipe");
    PartId pPower = asset.register_part("Disconnects and conduit", "mechanical.electrical");

    MaterialId casing = make("g235_casing", B::GalvanizedSteel, D::CorrugatedMetal, {.37f, .39f, .40f}, .34f, .46f,
                             .72f, .02f, 34);
    MaterialId plastic = make("frp_panel", B::GalvanizedSteel, D::None, {.44f, .43f, .37f}, .48f, .52f);
    MaterialId blades = make("frp_louver", B::GalvanizedSteel, D::None, {.42f, .43f, .40f}, .46f, .5f);
    MaterialId zinc = make("hot_dip_steel", B::GalvanizedSteel, D::CorrugatedMetal, {.31f, .33f, .34f}, .28f, .50f,
                           .72f, .03f, 55);
    MaterialId primer = make("dunnage_enamel", B::GalvanizedSteel, D::RustedMetal, {.115f, .118f, .12f}, .16f, .56f, 0,
                             .05f, 40);
    MaterialId jacket = make("aluminum_jacket", B::GalvanizedSteel, D::CorrugatedMetal, {.52f, .535f, .55f}, .52f,
                             .36f, .85f, .02f, 25);
    MaterialId alloy = make("cast_aluminum_blade", B::GalvanizedSteel, D::None, {.40f, .41f, .42f}, .4f, .42f, .7f);
    MaterialId yellow = make("safety_yellow", B::GalvanizedSteel, D::None, {.60f, .33f, .022f}, .56f, .46f);
    MaterialId fill = make("pvc_fill", B::AsphaltWeathered, D::None, {.034f, .035f, .034f}, .05f, .55f);
    MaterialId black = mat_id(B::DarkInterior);
    MaterialId bitumen = make("granule_cap_sheet", B::AsphaltWeathered, D::StuccoTrowel, {.20f, .20f, .195f}, .22f, .92f,
                              0, .10f, 55);
    MaterialId rubber = make("neoprene", B::AsphaltWeathered, D::None, {.022f, .022f, .021f}, .03f, .8f);
    MaterialId motor = make("motor_blue", B::GalvanizedSteel, D::None, {.045f, .10f, .16f}, .22f, .45f);
    MaterialId enclosure = make("ansi61_enamel", B::GalvanizedSteel, D::None, {.38f, .395f, .39f}, .42f, .4f);
    MaterialId red = make("handwheel_red", B::GalvanizedSteel, D::None, {.38f, .03f, .02f}, .5f, .45f);
    MaterialId white = make("nameplate_white", B::GalvanizedSteel, D::None, {.60f, .60f, .58f}, .6f, .5f);
    MaterialId concrete = make("housekeeping_pad", B::CastConcrete, D::LimeMortar, {.27f, .26f, .23f}, .29f, .85f, 0,
                               .15f, 45);
    MaterialId rusted = mat_id(B::RustedSteel);
    MaterialId shell = frp ? plastic : casing;

    // Drift dries to white scale below every wet joint. Rust starts where the
    // zinc has gone at sheared edges, low on the panel.
    Vec4 stained(Vec3 base, Vec3 key, float across, float height, float run, float lime) const {
        float streak = fbm(key + Vec3{across * 11, height * .7f, 0}, 4);
        float cloud = fbm(key + Vec3{across * 1.8f, height * 1.5f, 5}, 3);
        float drop = 1 - height / run;
        float scale = saturate(dirt * lime * (.10f + 1.1f * smoothstep(.02f, .42f, streak + .25f * cloud) * (.35f + drop)));
        float soot = saturate(dirt * (.16f + .45f * cloud + .32f * smoothstep(.1f, -.4f, streak)));
        float rot = saturate(dirt * smoothstep(.20f, .42f, streak - .1f * cloud) * smoothstep(.62f, 1.f, drop) * .75f);
        Vec3 c = lerp(base * (1 + .13f * cloud), {.14f, .125f, .10f}, soot * .5f);
        c = lerp(c, {.50f, .49f, .455f}, scale * .6f);
        c = lerp(c, {.15f, .055f, .022f}, rot);
        return {c, luminance(c) * .92f + .02f};
    }
    // Flat stained panel on the local XZ plane, facing local +Y.
    void panel(const Kit& k, float w, float z0, float z1, MaterialId mat, Vec3 rgb, Vec3 key, float lime = 1) const {
        int nx = std::max(2, int(w / .045f)), nz = std::max(2, int((z1 - z0) / .06f));
        k.add(sheet(nx, nz, mat, k.part,
                    [&](float u, float v) { return Vec3{lerpf(w * .5f, -w * .5f, u), 0, lerpf(z0, z1, v)}; },
                    [&](Vec3 p) { return stained(rgb, key, p.x, p.z - z0, z1 - z0, lime); }));
    }

    void roof() {
        auto field = sheet(180, 116, bitumen, pRoof,
                           [&](float u, float v) {
                               Vec3 p{lerpf(-padX, padX, u) * .985f, lerpf(-padY, padY, v) * .975f, roofZ};
                               p.z += .002f * gradient_noise(p * 3);
                               return p;
                           },
                           [&](Vec3 p) {
                               float n = fbm(p * 1.1f + Vec3(3), 5), f = fbm(p * 5 + Vec3(8), 3);
                               float lap = p.y / .95f + 40;
                               float seam = std::exp(-std::pow((lap - std::round(lap)) / .022f, 2.f));
                               float under = smoothstep(.55f, -.1f, std::max(std::abs(std::abs(p.x) - cx) - hx, std::abs(p.y) - hy));
                               float wet = smoothstep(.06f, .30f, n + .12f * f + .16f * under);
                               float lime = std::exp(-std::pow((n + .12f * f + .16f * under - .05f) / .035f, 2.f));
                               Vec3 c = Vec3{.20f, .20f, .195f} * (1 + .28f * f + .16f * n - .46f * seam);
                               c = lerp(c, {.085f, .087f, .075f}, .62f * wet * dirt);
                               c = lerp(c, {.36f, .355f, .33f}, .42f * lime * dirt);
                               return Vec4{c, luminance(c) * 1.05f};
                           });
        field.name = "Cap sheet";
        asset.meshes.push_back(std::move(field));
        Kit k{mesh("Roof edge"), pCurb};
        k.box({0, 0, (roofZ - .43f) * .5f}, {2 * padX, 2 * padY, roofZ + .41f}, concrete, .01f);
        for (float s : {-1.f, 1.f}) {
            k.box({0, s * padY, roofZ - .035f}, {2 * padX + .05f, .05f, .16f}, zinc, .006f);
            k.box({s * padX, 0, roofZ - .035f}, {.05f, 2 * padY + .05f, .16f}, zinc, .006f);
        }
    }

    void dunnage(InstanceGroup& bolts) {
        Kit k{mesh("Dunnage"), pSteel};
        for (float y : {-1.38f, 1.38f}) {
            k.ibeam({-3.95f, y, .545f}, {3.95f, y, .545f}, .25f, .15f, primer);
            for (float x : {-3.55f, -1.2f, 1.2f, 3.55f}) {
                k.box({x, y, roofZ + .03f}, {.46f, .46f, .10f}, concrete, .02f);
                k.box({x, y, roofZ + .09f}, {.30f, .30f, .022f}, primer, .003f);
                k.box({x, y, .315f}, {.14f, .010f, .23f}, primer);
                for (float s : {-1.f, 1.f}) k.box({x + s * .065f, y, .315f}, {.010f, .14f, .23f}, primer);
                for (float s : {-1.f, 1.f}) {
                    k.box({x, y + s * .038f, .545f}, {.010f, .066f, .222f}, primer);
                    for (float t : {-1.f, 1.f}) bolts.add(Mat4::translation({x + s * .115f, y + t * .115f, roofZ + .10f}));
                }
            }
        }
        for (float s : {-1.f, 1.f})
            for (float o : {-1.5f, -.5f, .5f, 1.5f}) k.ibeam({s * cx + o, -1.86f, .735f}, {s * cx + o, 1.86f, .735f}, .13f, .10f, primer);
        // Spring isolators between the steel and the basin.
        for (float s : {-1.f, 1.f})
            for (float x : {-1.5f, 1.5f})
                for (float y : {-1.38f, 1.38f}) k.box({s * cx + x, y, .80f}, {.16f, .16f, .022f}, rubber, .004f);
    }

    void tower(int side, InstanceGroup& bolts) {
        Kit world{mesh(side < 0 ? "Tower west structure" : "Tower east structure"), pCasing};
        Kit skinWorld{mesh(side < 0 ? "Tower west skin" : "Tower east skin"), pCasing};
        Kit k = world.at({side * cx, 0, 0}), skin = skinWorld.at({side * cx, 0, 0});
        Vec3 metal = frp ? Vec3{.44f, .43f, .37f} : Vec3{.37f, .39f, .40f};
        Vec3 key{side * 17.f, 3, 9};

        // Cold-water basin with an outward lip under the louvers.
        k.box({0, 0, (seat + sump) * .5f}, {cellW - .02f, cellD + .16f, sump - seat - .02f}, shell, .008f);
        for (float z : {seat + .03f, sump - .02f}) {
            for (float s : {-1.f, 1.f}) {
                k.box({0, s * (hy + .095f), z}, {cellW + .05f, .055f, .05f}, shell, .006f, -.2f);
                k.box({s * (hx + .012f), 0, z}, {.05f, cellD + .24f, .05f}, shell, .006f, -.2f);
            }
        }
        k.box({0, 0, 2.0f}, {cellW - .5f, cellD - 1.1f, 1.7f}, black);
        for (int face = 0; face < 4; ++face) {
            bool intake = face % 2 == 0;
            float w = intake ? cellW : cellD, off = intake ? hy : hx;
            auto f = k.turn(face * kHalfPi).at({0, off, 0});
            auto g = skin.turn(face * kHalfPi).at({0, off, 0});
            Vec3 id = key + Vec3{face * 7.3f, face * 2.1f, 0};
            panel(g.at({0, intake ? .083f : .002f, 0}), w - .04f, seat + .055f, sump - .045f, shell, metal, id + Vec3(2), 1.1f);
            // Corner angles carry the fan deck down to the basin.
            for (float s : {-1.f, 1.f}) {
                f.box({s * (w * .5f - .04f), .008f, (sump + deck) * .5f}, {.09f, .014f, deck - sump}, shell, .002f, -.25f);
                for (float z = sump + .09f; z < deck; z += .22f)
                    bolts.add(f.frame * Mat4::translation({s * (w * .5f - .04f), .015f, z}) * Mat4::rotation_x(-kHalfPi));
            }
            if (intake) {
                panel(g, w - .02f, head, deck, shell, metal, id, .5f);
                f.box({0, .015f, head + .012f}, {w, .05f, .05f}, shell, .004f, -.3f);
                f.as(pFill).box({0, -.24f, (sump + head) * .5f}, {w - .16f, .03f, head - sump}, fill);
                for (int i = 0; i < 46; ++i)
                    f.as(pFill).box({(i - 22.5f) * (w - .2f) / 46, -.215f, (sump + head) * .5f}, {.018f, .03f, head - sump}, fill, 0, i % 2 ? .6f : -.6f);
                constexpr int count = 11;
                float step = (head - sump) / count;
                for (int bay = 0; bay < 3; ++bay) {
                    float bw = (w - .12f) / 3, x = (bay - 1) * bw;
                    for (int i = 0; i < count; ++i) {
                        Rng r(seed.child("louver", (side + 1) * 1000 + face * 100 + bay * 20 + i));
                        float z = sump + (i + .5f) * step, sag = r.range(-.004f, .004f), warp = r.range(-.007f, .007f);
                        float fade = r.range(.88f, 1.1f);
                        bool lost = r.chance(.25f * env.wind_damage);
                        if (lost) continue;
                        Vec3 paint = Vec3{params.get_float("louver_r", .345f), params.get_float("louver_g", .35f), params.get_float("louver_b", .315f)} * fade;
                        auto blade = sheet(22, 4, blades, pLouver,
                                           [&](float u, float v) {
                                               float lean = v - .5f;
                                               return Vec3{x + lerpf(bw * .5f - .02f, -bw * .5f + .02f, u),
                                                           -.035f - .115f * lean + .010f * std::sin(kPi * v) + warp * u,
                                                           z + .158f * lean + sag * std::sin(kPi * u)};
                                           },
                                           [&](Vec3 p) { return stained(paint, id + Vec3{0, 0, i * .13f}, p.x, p.z - z + .08f, .16f, 1.7f); });
                        blade.double_sided = true;
                        g.as(pLouver).add(blade);
                        f.as(pLouver).rod({x + bw * .5f - .02f, .021f, z - .078f}, {x - bw * .5f + .02f, .021f, z - .078f}, .007f, blades, 6);
                    }
                    if (bay) f.box({x - bw * .5f, -.03f, (sump + head) * .5f}, {.045f, .12f, head - sump}, shell, .003f, -.15f);
                }
            } else {
                panel(g, w - .02f, sump, deck, shell, metal, id, .8f);
                // Folded flanges stiffen the blind end in two lifts of three sheets.
                for (int i = 1; i < 3; ++i)
                    f.box({w * (i / 3.f - .5f), .017f, (sump + deck) * .5f}, {.045f, .034f, deck - sump - .02f}, shell, .003f, .15f);
                f.box({0, .020f, sump + .92f}, {w, .040f, .05f}, shell, .003f, .1f);
                for (int i = -1; i <= 1; ++i)
                    for (float z : {sump + .30f, sump + .61f, sump + 1.22f, sump + 1.53f})
                        f.box({i * w / 3, .006f, z}, {w / 3 - .16f, .012f, .035f}, shell, .005f, .2f);
                for (int i = 0; i < 30; ++i)
                    bolts.add(f.frame * Mat4::translation({(i - 14.5f) * w / 31, .041f, sump + .92f}) * Mat4::rotation_x(-kHalfPi));
            }
        }
        // Access door on the outer end wall, with dogs and a pull.
        auto door = k.turn(side > 0 ? -kHalfPi : kHalfPi).at({0, hx + .03f, sump + .47f});
        door.box({0, 0, 0}, {.76f, .03f, .80f}, shell, .012f, .5f);
        door.box({0, .017f, 0}, {.66f, .016f, .70f}, shell, .010f, .2f);
        for (float z : {-.27f, .27f}) {
            door.box({-.385f, .012f, z}, {.05f, .045f, .10f}, zinc, .004f);
            door.box({.36f, .024f, z}, {.10f, .024f, .03f}, zinc, .004f);
        }
        door.pipe({{.22f, .02f, -.08f}, {.22f, .065f, -.08f}, {.22f, .065f, .08f}, {.22f, .02f, .08f}}, .008f, zinc, .02f, 6);
        door.box({0, .028f, .14f}, {.26f, .003f, .15f}, white);
        door.box({0, .0295f, .19f}, {.22f, .003f, .03f}, motor);
        for (int i = 0; i < 3; ++i) door.box({-.02f * i, .0295f, .145f - i * .025f}, {.20f - .03f * i, .003f, .008f}, black);

        deckAndFan(k, skin, side, bolts);
    }

    void deckAndFan(const Kit& k, const Kit& skin, int side, InstanceGroup& bolts) {
        Vec3 key{side * 5.f, 21, 2};
        constexpr float throat = 1.17f;
        float top = deck + .80f;
        auto plate = sheet(74, 76, shell, pCasing,
                           [&](float u, float v) { return Vec3{lerpf(-hx - .03f, hx + .03f, u), lerpf(-hy - .03f, hy + .03f, v), deck + .012f}; },
                           [&](Vec3 p) {
                               float n = fbm(p * 2.3f + key, 4), f = fbm(p * 9 + key, 3);
                               float rim = std::exp(-7 * std::abs(length(Vec2{p.x, p.y}) - throat - .08f));
                               Vec3 c = Vec3{.33f, .345f, .35f} * (1 + .2f * f);
                               c = lerp(c, {.13f, .115f, .09f}, saturate(dirt * (.20f + .7f * n + .35f * rim)));
                               c = lerp(c, {.47f, .46f, .43f}, saturate(dirt * smoothstep(.12f, .4f, n - .2f * f) * .7f));
                               return Vec4{c, luminance(c)};
                           });
        // Open the deck under the fan so the plenum stays visible through it.
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < plate.indices.size(); i += 3) {
            Vec3 c = (plate.positions[plate.indices[i]] + plate.positions[plate.indices[i + 1]] + plate.positions[plate.indices[i + 2]]) / 3;
            if (length(Vec2{c.x, c.y}) > throat - .02f) kept.insert(kept.end(), {plate.indices[i], plate.indices[i + 1], plate.indices[i + 2]});
        }
        plate.indices = std::move(kept);
        skin.add(plate);
        for (float s : {-1.f, 1.f}) {
            k.box({0, s * (hy + .02f), deck - .03f}, {cellW + .08f, .035f, .085f}, shell, .004f, -.1f);
            k.box({s * (hx + .02f), 0, deck - .03f}, {.035f, cellD + .08f, .085f}, shell, .004f, -.1f);
            // Lift-off covers over the hot-water distribution basins.
            for (int i = 0; i < 3; ++i) {
                Rng r(seed.child("cover", (side + 1) * 10 + (s > 0) * 3 + i));
                float w = (cellW - .10f) / 3, tone = r.range(-.35f, .35f), skew = r.range(-.008f, .008f);
                auto c = k.at({(i - 1) * w, s * (hy - .20f), deck + .045f}).turn(skew);
                c.box({}, {w - .015f, .37f, .055f}, plastic, .012f, tone);
                c.box({0, 0, .030f}, {w - .14f, .22f, .012f}, plastic, .005f, tone + .1f);
                c.pipe({{-.07f, 0, .03f}, {-.07f, 0, .07f}, {.07f, 0, .07f}, {.07f, 0, .03f}}, .006f, zinc, .02f, 6);
            }
        }

        // Velocity-recovery cylinder: a bell mouth, a cylindrical throat and a flared lip.
        auto cylinder = [&](float offset, bool inside) {
            std::vector<Vec2> profile{{1.30f, deck + .012f}, {1.24f, deck + .05f}, {1.20f, deck + .13f}, {throat, deck + .26f},
                                      {throat, deck + .46f}, {1.19f, deck + .64f}, {1.225f, top}};
            constexpr int rows = 24;
            return sheet(96, rows, plastic, pShroud,
                         [&](float u, float v) {
                             float t = v * (profile.size() - 1);
                             int i = std::min(int(t), int(profile.size()) - 2);
                             float f = t - i;
                             float r = lerpf(profile[i].x, profile[i + 1].x, f) - offset;
                             return polar(kTwoPi * (inside ? 1 - u : u), r, lerpf(profile[i].y, profile[i + 1].y, f));
                         },
                         [&](Vec3 p) {
                             float a = std::atan2(p.y, p.x);
                             Vec3 around{std::cos(a) * 1.4f, std::sin(a) * 1.4f, 0};
                             float n = fbm(around * 6 + key + Z * (p.z * .5f), 4);
                             float seam = std::exp(-std::pow(std::sin(a * 2) / .014f, 2.f));
                             Vec3 c = Vec3{.50f, .49f, .43f} * (inside ? .62f : 1.f);
                             c = lerp(c * (1 - .3f * seam), {.15f, .13f, .10f}, saturate(dirt * (.13f + .75f * n + .28f * smoothstep(deck + .3f, deck, p.z))));
                             return Vec4{c, luminance(c) * 1.06f};
                         });
        };
        skin.as(pShroud).add(cylinder(0, false));
        skin.as(pShroud).add(cylinder(.022f, true));
        auto s = k.as(pShroud);
        s.ring({0, 0, top - .012f}, 1.198f, 1.248f, .026f, plastic, 72);
        s.ring({0, 0, deck + .44f}, throat - .002f, throat + .018f, .04f, zinc, 72);
        for (int i = 0; i < 4; ++i) s.turn(i * kHalfPi).box({throat + .035f, 0, deck + .42f}, {.05f, .075f, .72f}, plastic, .006f);
        for (int i = 0; i < 24; ++i) {
            float a = kTwoPi * (i + .5f) / 24;
            bolts.add(k.frame * Mat4::translation(polar(a, 1.285f, deck + .024f)));
        }

        // Drift eliminators, drive support, gear reducer and the fan itself.
        auto fan = k.as(pFan);
        fan.drum({0, 0, 2.52f}, 1.24f, 1.24f, .02f, black, 48);
        for (int i = -8; i <= 8; ++i) {
            float x = i * .135f, half = std::sqrt(std::max(0.f, 1.36f - x * x));
            fan.in(Mat4::translation({x, 0, 2.60f}) * Mat4::rotation_y(.6f)).box({}, {.012f, 2 * half, .12f}, fill, 0, .5f);
        }
        for (float y : {-.17f, .17f}) fan.bar({-1.34f, y, deck + .08f}, {1.34f, y, deck + .08f}, .06f, .10f, zinc);
        fan.drum({0, 0, deck + .10f}, .20f, .15f, .17f, motor, 24);
        fan.rod({.12f, 0, deck + .20f}, {1.33f, 0, deck + .20f}, .028f, zinc, 12);
        fan.drum({0, 0, deck + .27f}, .048f, .048f, .12f, zinc, 16);
        fan.drum({0, 0, deck + .33f}, .205f, .185f, .085f, alloy, 28);
        fan.drum({0, 0, deck + .415f}, .12f, .06f, .035f, alloy, 20);
        float phase = Rng(seed.child("phase", side + 1)).range(0, 1.f);
        for (int i = 0; i < 6; ++i) {
            auto b = fan.turn(phase + kTwoPi * i / 6).at({0, 0, deck + .372f});
            b.rod({.15f, 0, 0}, {.36f, 0, 0}, .026f, zinc, 10);
            for (float face : {-1.f, 1.f}) {
                Mesh blade;
                blade.default_material = alloy;
                blade.default_part = pFan;
                constexpr int nc = 8, ns = 14;
                for (int j = 0; j <= ns; ++j)
                    for (int c = 0; c <= nc; ++c) {
                        float t = float(j) / ns, q = float(c) / nc - .5f;
                        float r = lerpf(.27f, throat - .035f, t), chord = lerpf(.30f, .22f, t) * (.55f + .45f * smoothstep(0, .18f, t));
                        float twist = lerpf(.62f, .27f, t), thick = .017f * (1 - 4 * q * q) * (1 - .5f * t);
                        float lift = .022f * (1 - 4 * q * q) + face * thick;
                        blade.positions.push_back({r, q * chord * std::cos(twist) - lift * std::sin(twist), q * chord * std::sin(twist) + lift * std::cos(twist)});
                        if (j == ns || c == nc) continue;
                        uint32_t a = j * (nc + 1) + c, d = a + 1, e = a + nc + 1;
                        if (face > 0) blade.indices.insert(blade.indices.end(), {a, e, d, d, e, e + 1});
                        else blade.indices.insert(blade.indices.end(), {a, d, e, d, e + 1, e});
                    }
                b.add(blade);
            }
        }
        // Finned motor stands on the deck outside the cylinder.
        auto m = fan.at({1.45f, 0, deck + .20f});
        m.box({0, 0, -.13f}, {.30f, .30f, .06f}, zinc, .004f);
        m.rod({-.14f, 0, 0}, {.17f, 0, 0}, .098f, motor, 24);
        for (int i = 0; i < 16; ++i) {
            Vec3 d = polar(kTwoPi * i / 16, .105f);
            m.bar({-.10f, d.x, d.y}, {.12f, d.x, d.y}, .006f, .022f, motor, normalize(Vec3{0, d.x, d.y}));
        }
        m.rod({.17f, 0, 0}, {.20f, 0, 0}, .108f, motor, 24);
        m.box({0, .13f, .02f}, {.12f, .07f, .10f}, motor, .008f);

        // Welded wire guard, domed to clear the hub.
        CurveSet wire;
        wire.name = "Fan guard";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = zinc;
        wire.part = pShroud;
        auto dome = [&](float r) { return top + .024f + .06f * (1 - r * r / 1.5f); };
        for (int i = 1; i <= 20; ++i) {
            float r = i * .061f;
            std::vector<Vec3> loop;
            std::vector<float> size;
            for (int j = 0; j <= 50; ++j) {
                loop.push_back(k.frame.transform_point(polar(kTwoPi * j / 48, r, dome(r))));
                size.push_back(.0033f);
            }
            wire.add_strand(loop, size);
        }
        for (int i = 0; i < 16; ++i) {
            std::vector<Vec3> rib;
            std::vector<float> size;
            for (int j = 0; j <= 6; ++j) {
                float r = lerpf(i % 2 ? .24f : .05f, 1.235f, j / 6.f);
                rib.push_back(k.frame.transform_point(polar(kTwoPi * i / 16, r, dome(r) - .006f)));
                size.push_back(.0055f);
            }
            wire.add_strand(rib, size);
        }
        asset.curves.push_back(std::move(wire));
    }

    void access() {
        Kit k{mesh("Ladder, catwalk and rails"), pAccess};
        float half = gap * .5f, front = hy + .06f;
        // Bar grating bridges the two fan decks.
        for (float s : {-1.f, 1.f}) k.ibeam({s * (half - .03f), -hy, deck - .08f}, {s * (half - .03f), hy, deck - .08f}, .12f, .06f, zinc);
        for (float y = -hy + .02f; y < hy; y += .032f) k.box({0, y, deck + .015f}, {gap - .01f, .0048f, .03f}, zinc);
        for (float x = -half + .05f; x < half; x += .1f) k.box({x, 0, deck + .027f}, {.006f, cellD - .02f, .006f}, zinc);
        // Perimeter rail, interrupted at the ladder head by a spring gate.
        float ex = cx + hx - .03f, ey = hy - .01f, rail = deck + 1.07f;
        auto run = [&](Vec3 a, Vec3 b) {
            float len = length(b - a);
            int posts = std::max(1, int(std::round(len / 1.45f)));
            for (float z : {rail, deck + .56f}) k.rod(a + Z * z, b + Z * z, .0195f, zinc, 10);
            for (int i = 0; i <= posts; ++i) {
                Vec3 p = lerp(a, b, float(i) / posts);
                k.rod(p + Z * (deck - .10f), p + Z * rail, .0195f, zinc, 10);
                k.drum(p + Z * (rail - .02f), .021f, .021f, .042f, zinc, 10);
                k.box(p + Z * (deck + .02f), {.075f, .075f, .012f}, zinc, .002f);
            }
            k.bar(a + Z * (deck + .075f), b + Z * (deck + .075f), .005f, .10f, zinc);
        };
        run({-ex, -ey, 0}, {ex, -ey, 0});
        run({-ex, -ey, 0}, {-ex, ey, 0});
        run({ex, -ey, 0}, {ex, ey, 0});
        run({-ex, ey, 0}, {-.36f, ey, 0});
        run({.36f, ey, 0}, {ex, ey, 0});
        for (float z : {rail - .01f, deck + .56f}) k.rod({-.34f, ey, z}, {.34f, ey, z}, .016f, yellow, 10);
        k.rod({.33f, ey, deck + .5f}, {.33f, ey, rail}, .016f, yellow, 10);

        float y = front + .17f;
        for (float s : {-1.f, 1.f}) {
            k.pipe({{s * .225f, y, roofZ}, {s * .225f, y, deck + 1.06f}, {s * .30f, ey + .02f, deck + 1.06f}}, .021f, yellow, .14f, 10);
            for (float z : {.62f, 1.75f, 2.9f}) k.box({s * .225f, (y + front) * .5f, z}, {.012f, y - front + .06f, .05f}, yellow);
            k.box({s * .225f, y, roofZ + .008f}, {.10f, .12f, .014f}, yellow, .002f);
        }
        for (float z = roofZ + .30f; z < deck + .05f; z += .30f) k.rod({-.225f, y, z}, {.225f, y, z}, .0115f, yellow, 8);
        // Hooped cage, open towards the climber's step-off.
        auto hoop = [&](float a, float z) { return Vec3{.37f * std::sin(a), y + .10f + .40f * std::cos(a), z}; };
        for (float z : {2.24f, 2.86f, 3.48f, 4.10f}) {
            std::vector<Vec3> arc{{-.225f, y, z}};
            for (int i = 0; i <= 20; ++i) arc.push_back(hoop(lerpf(-1.85f, 1.85f, i / 20.f), z));
            arc.push_back({.225f, y, z});
            k.sweep({{-.004f, -.025f}, {.004f, -.025f}, {.004f, .025f}, {-.004f, .025f}}, arc, yellow, Z, true, true);
        }
        for (int i = 0; i < 7; ++i) {
            float a = lerpf(-1.55f, 1.55f, i / 6.f);
            Vec3 lo = hoop(a, 2.2f), hi = hoop(a, 4.13f), n = normalize(Vec3{std::sin(a), std::cos(a), 0});
            k.bar(lo - n * .008f, hi - n * .008f, .032f, .006f, yellow, n);
        }
    }

    void piping() {
        Kit k{mesh("Condenser water piping"), pPipe};
        auto insulated = [&](const std::vector<Vec3>& path, float r) {
            k.pipe(path, r, jacket, .30f, 28);
            // Draw bands and lap joints on the straight lengths.
            for (size_t i = 0; i + 1 < path.size(); ++i) {
                float len = length(path[i + 1] - path[i]);
                Vec3 d = normalize(path[i + 1] - path[i]);
                for (float s = .36f; s < len - .3f; s += .46f) {
                    Vec3 p = path[i] + d * s;
                    k.rod(p, p + d * .018f, r + .0035f, zinc, 28);
                    k.rod(p + d * .10f, p + d * .106f, r + .0018f, jacket, 28, -.6f);
                }
            }
        };
        auto flange = [&](Vec3 p, Vec3 d, float r) {
            for (float s : {-.03f, .012f}) k.rod(p + d * s, p + d * (s + .02f), r + .045f, primer, 24);
            auto f = Basis::from_normal(d);
            for (int i = 0; i < 8; ++i) {
                Vec3 o = f.tangent * std::cos(kTwoPi * i / 8) + f.bitangent * std::sin(kTwoPi * i / 8);
                k.rod(p + o * (r + .025f) - d * .045f, p + o * (r + .025f) + d * .047f, .009f, zinc, 6);
            }
        };
        float back = -hy - .34f, front = hy + .34f, up = deck + .30f, low = .42f;
        insulated({{-3.98f, back, low}, {3.98f, back, low}}, .128f);
        for (float s : {-1.f, 1.f}) {
            flange({s * 3.99f, back, low}, X * s, .10f);
            k.rod({s * 4.03f, back, low}, {s * 4.05f, back, low}, .145f, primer, 24);
            for (float y : {back, front}) {
                float x = s * (cx + hx - .26f);
                float into = y > 0 ? hy - .20f : -hy + .20f;
                float bottom = y > 0 ? roofZ - .03f : low;
                insulated({{x, y, bottom}, {x, y, up}, {x, into, up}, {x, into, deck + .06f}}, .092f);
                flange({x, y, 1.02f}, Z, .085f);
                flange({x, y, 1.15f}, Z, .085f);
                k.drum({x, y, 1.04f}, .115f, .115f, .10f, primer, 24);
                float out = y > 0 ? 1.f : -1.f;
                k.rod({x, y, 1.09f}, {x, y + out * .20f, 1.09f}, .016f, zinc, 10);
                for (int i = 0; i < 16; ++i) {
                    Vec3 a = polar(kTwoPi * i / 16, .085f), b = polar(kTwoPi * (i + 1) / 16, .085f);
                    k.rod({x + a.x, y + out * .20f, 1.09f + a.y}, {x + b.x, y + out * .20f, 1.09f + b.y}, .009f, red, 8);
                    if (i % 4 == 0) k.rod({x, y + out * .20f, 1.09f}, {x + a.x, y + out * .20f, 1.09f + a.y}, .007f, red, 6);
                }
                k.box({x, y - out * .16f, 2.15f}, {.05f, .20f, .05f}, zinc, .003f);
                k.rod({x, y, 2.13f}, {x, y, 2.17f}, .097f, zinc, 28);
                if (y > 0) k.as(pRoof).drum({x, y, roofZ - .01f}, .19f, .125f, .13f, rubber, 28);
            }
            k.pipe({{s * (cx - 1.2f), -hy + .4f, seat}, {s * (cx - 1.2f), -hy + .4f, .30f}, {s * (cx - 1.2f), back + .52f, .30f},
                    {s * (cx - 1.2f), back + .52f, roofZ - .02f}}, .075f, primer, .12f, 20);
        }
        for (float x : {-3.0f, -1.05f, 1.05f, 3.0f}) {
            k.box({x, back, .205f}, {.12f, .30f, .17f}, zinc, .004f);
            k.box({x, back, roofZ + .02f}, {.26f, .40f, .035f}, rubber, .008f);
        }
        // Basin equalizer and the copper make-up line with its float valve.
        flange({-.42f, .55f, 1.0f}, X, .055f);
        flange({.42f, .55f, 1.0f}, X, .055f);
        k.rod({-.56f, .55f, 1.0f}, {.56f, .55f, 1.0f}, .057f, primer, 20);
        k.pipe({{-.80f, hy + .22f, roofZ - .02f}, {-.80f, hy + .22f, 1.42f}, {-.80f, hy - .05f, 1.42f}}, .0165f, zinc, .05f, 10);

        auto e = k.as(pPower);
        for (float s : {-1.f, 1.f}) {
            auto b = e.turn(s > 0 ? -kHalfPi : kHalfPi).at({s * 1.12f, cx + hx + .10f, 1.95f});
            b.box({0, -.045f, 0}, {.10f, .05f, .52f}, zinc);
            b.box({0, .04f, 0}, {.27f, .13f, .42f}, enclosure, .01f);
            b.box({0, .109f, 0}, {.25f, .012f, .40f}, enclosure, .005f, .25f);
            b.box({.148f, .05f, .05f}, {.022f, .035f, .14f}, red, .004f);
            b.box({0, .1165f, .08f}, {.12f, .003f, .08f}, white);
            b.box({0, .118f, .105f}, {.12f, .003f, .025f}, red);
            b.pipe({{0, .02f, -.2f}, {0, .02f, -1.62f}, {0, -.30f, -1.62f}}, .0135f, zinc, .08f, 10);
            b.pipe({{0, .02f, .2f}, {0, .02f, 1.30f}, {0, -.24f, 1.30f}}, .0135f, zinc, .08f, 10);
        }
    }

    void setting() {
        CutoutVolume grade;
        grade.half_extents = {padX + .4f, padY + .4f, 1};
        grade.blend_width = 3;
        grade.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(grade);
        auto& t = asset.terrain_hint;
        t.patch_radius = 26;
        t.slope_deg = .4f;
        t.relief_amplitude = .12f;
        t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
        t.scatter_grass = false;
        t.preferred_camera_dist = 13;
        t.preferred_target_z = 2.1f;
        asset.estimated_mass_kg = 2 * 4100. + 1900 + padX * padY * 4 * .5 * 1500;
    }

    void build() {
        Prototype hex;
        hex.name = "Hex bolt and washer";
        {
            Kit k{hex.meshes.emplace_back(), pSteel};
            k.drum({0, 0, -.002f}, .017f, .017f, .005f, zinc, 12);
            k.drum({0, 0, .003f}, .0115f, .011f, .010f, zinc, 6);
        }
        auto bolts = repeat(std::move(hex));
        roof();
        dunnage(bolts);
        for (int side : {-1, 1}) tower(side, bolts);
        access();
        piping();
        place(std::move(bolts));
        setting();
        finish(0);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "rooftop_cooling_tower_bank";
    out.category = "structure.mechanical";
    out.meshes.reserve(64);
    Bank{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rooftop_cooling_tower_bank", "structure.mechanical",
                    "Two induced-draft cooling towers on steel dunnage with fan cylinders, catwalk and insulated risers",
                    generate_asset)
