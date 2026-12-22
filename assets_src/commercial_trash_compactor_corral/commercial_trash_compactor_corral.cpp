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

struct Corral : Shop {
    float hx = clampf(params.get_float("width", 7), 6.4f, 12) * .5f, hy = clampf(params.get_float("depth", 5), 4.6f, 9) * .5f;
    int courses = std::clamp(int(std::lround(params.get_float("height", 2.4f) / .2f)), 9, 16);
    float floorZ = .055f, thick = .194f, top = floorZ - .055f + courses * .2f;
    float apron = 2.05f, slabX = hx + .28f;
    float gateAngle = deg_to_rad(clampf(params.get_float("gate_open_deg", 38), 0, 100));
    float hinge = hx - .50f;
    float dirt = saturate(.22f + .78f * env.weathering);
    Vec3 green{params.get_float("paint_r", .016f), params.get_float("paint_g", .076f), params.get_float("paint_b", .034f)};

    PartId pSlab = asset.register_part("Stained apron and floor", "ground.concrete");
    PartId pWall = asset.register_part("CMU enclosure walls", "building.wall");
    PartId pCap = asset.register_part("Precast wall caps", "building.coping");
    PartId pGate = asset.register_part("Corrugated swing gates", "building.gate");
    PartId pBox = asset.register_part("Compactor receiver container", "utility.waste_container");
    PartId pRam = asset.register_part("Hydraulic charge box and chute", "utility.compactor");
    PartId pPower = asset.register_part("Power unit and controls", "utility.electrical");
    PartId pGuard = asset.register_part("Crash bollards", "infrastructure.barrier");
    PartId pWaste = asset.register_part("Baled card and refuse", "utility.refuse");
    PartId pWeeds = asset.register_part("Volunteer grasses", "vegetation.grass");

    MaterialId cmu = make("weathered_cmu", B::WeatheredConcrete, D::LimeMortar, {.235f, .215f, .18f}, .27f, .92f, 0, .24f, 60);
    MaterialId split = make("split_face_cmu", B::WeatheredConcrete, D::LimeMortar, {.18f, .125f, .088f}, .24f, .94f, 0, .30f, 46);
    MaterialId mortar = make("raked_mortar", B::LimeMortar, D::LimeMortar, {.165f, .155f, .135f}, .2f, .94f, 0, .2f, 70);
    MaterialId precast = make("precast_cap", B::CastConcrete, D::LimeMortar, {.29f, .275f, .24f}, .31f, .85f, 0, .14f, 45);
    MaterialId slabMat = make("broomed_concrete", B::CastConcrete, D::StuccoTrowel, {.25f, .235f, .205f}, .27f, .86f, 0, .07f, 60);
    MaterialId enamel = make("compactor_enamel", B::GalvanizedSteel, D::None, green, .16f, .47f, 0, 0, 1, 0, {.045f, .042f, .032f});
    MaterialId trimPaint = make("compactor_enamel_shade", B::GalvanizedSteel, D::None, green * .72f, .13f, .5f, 0, 0, 1, 0, {.045f, .042f, .032f});
    MaterialId deckSteel = make("corrugated_gate_deck", B::GalvanizedSteel, D::CorrugatedMetal, {.32f, .335f, .34f}, .3f, .5f, .6f, .02f, 34);
    MaterialId gateFrame = make("gate_frame_enamel", B::RustedSteel, D::RustedMetal, {.052f, .043f, .036f}, .09f, .62f, 0, .05f, 40);
    MaterialId zinc = make("hot_dip_steel", B::GalvanizedSteel, D::CorrugatedMetal, {.31f, .33f, .34f}, .28f, .5f, .72f, .03f, 55);
    MaterialId chrome = make("ram_rod_chrome", B::GalvanizedSteel, D::None, {.52f, .53f, .54f}, .5f, .16f, .95f);
    MaterialId yellow = make("bollard_yellow", B::GalvanizedSteel, D::None, {.60f, .34f, .02f}, .58f, .5f);
    MaterialId black = make("hose_rubber", B::AsphaltWeathered, D::None, {.018f, .018f, .018f}, .03f, .62f);
    MaterialId film = make("refuse_bag_film", B::AsphaltWeathered, D::None, {.012f, .012f, .013f}, .03f, .27f, 0, 0, 1, .4f);
    MaterialId red = make("signal_red", B::GalvanizedSteel, D::None, {.42f, .025f, .018f}, .5f, .42f);
    MaterialId white = make("label_white", B::GalvanizedSteel, D::None, {.60f, .60f, .57f}, .62f, .5f);
    MaterialId enclosure = make("ansi61_enamel", B::GalvanizedSteel, D::None, {.36f, .375f, .37f}, .4f, .42f);
    MaterialId card = make("old_corrugated_card", B::WeatheredTimber, D::StuccoTrowel, {.27f, .175f, .095f}, .42f, .92f, 0, .08f, 50);
    MaterialId wood = mat_id(B::WeatheredTimber), dark = mat_id(B::DarkInterior);

    // Enamel over mild steel. Chips open along edges and low on the panel, then
    // bleed downwards.
    Vec4 painted(Vec3 rgb, Vec3 key, float x, float z, float edge) const {
        float broad = fbm(key + Vec3{x * 1.3f, z * 1.2f, 0}, 3), fine = fbm(key + Vec3{x * 7, z * 7, 4}, 4);
        float run = fbm(key + Vec3{x * 13, z * .8f, 8}, 3);
        float scrape = smoothstep(.30f, .46f, fbm(key + Vec3{x * 1.1f, z * 26, 2}, 3));
        float near = std::exp(-edge * 11);
        float chip = smoothstep(.27f, .36f, fine + .42f * near * dirt + .10f * scrape - .10f * (1 - dirt));
        float bleed = smoothstep(.10f, .44f, run + .25f * near) * dirt;
        Vec3 c = lerp(rgb * (1 + .28f * broad), Vec3{.075f, .098f, .072f}, .16f * dirt + .12f * broad);
        c = lerp(c, rgb * 1.7f + Vec3(.012f), .40f * scrape * dirt);
        c = lerp(c, {.062f, .044f, .028f}, .48f * bleed);
        c = lerp(c, lerp(Vec3{.135f, .048f, .019f}, Vec3{.055f, .028f, .018f}, saturate(.5f + 1.6f * run)), chip);
        return {c, luminance(c) * 1.05f + .02f};
    }
    void paintedPanel(const Kit& k, float w, float h, Vec3 key, Vec3 rgb, float dent = .006f) const {
        int nx = std::max(4, int(w / .028f)), nz = std::max(4, int(h / .028f));
        k.add(sheet(nx, nz, enamel, k.part,
                    [&](float u, float v) {
                        float x = lerpf(w * .5f, -w * .5f, u), z = lerpf(0, h, v);
                        float hold = std::sin(kPi * u) * std::sin(kPi * v);
                        return Vec3{x, dent * hold * 2.4f * fbm(key + Vec3{x * 1.9f, z * 1.9f, 1}, 2), z};
                    },
                    [&](Vec3 p) { return painted(rgb, key, p.x, p.z, std::min({w * .5f - std::abs(p.x), p.z, h - p.z})); }));
    }

    void slab() {
        float y0 = -hy - .28f, y1 = hy + apron;
        Vec3 key = Rng(seed.child("stain")).unit_sphere() * 40;
        auto s = sheet(200, 200, slabMat, pSlab,
                       [&](float u, float v) {
                           Vec3 p{lerpf(-slabX, slabX, u), lerpf(y0, y1, v), floorZ};
                           p.z += .003f * gradient_noise(p * 2.7f) - .010f * smoothstep(hy - .3f, y1, p.y);
                           return p;
                       },
                       [&](Vec3 p) {
                           float n = fbm(p * 1.1f + key, 5), f = fbm(p * 6 + key, 3);
                           // Leachate leaves the gate opening and fans down the apron.
                           float reach = smoothstep(hy + apron, hy - .9f, p.y);
                           float streak = fbm(Vec3{p.x * 2.6f + .55f * fbm(p * .9f + key, 3), p.y * .32f, 7} + key, 4);
                           float leach = smoothstep(-.02f, .30f, streak + .10f * n) * reach;
                           float oil = 0;
                           for (Vec3 d : {Vec3{-1.5f, hy + .75f, .30f}, {.9f, hy + 1.2f, .22f}, {-1.75f, .9f, .42f}, {2.1f, hy + .5f, .16f}, {-.35f, hy + 1.5f, .13f}})
                               oil = std::max(oil, smoothstep(1.5f, .25f, length(Vec2{p.x - d.x, p.y - d.y}) / d.z + 1.1f * n + .5f * f));
                           float skid = 0;
                           for (float x : {-.62f, .62f, 1.7f})
                               skid = std::max(skid, std::exp(-std::pow((p.x - x - .05f * std::sin(p.y * 1.4f)) / .055f, 2.f)) * smoothstep(-.1f, .25f, n + .2f * f));
                           float splash = std::exp(-7 * std::abs(std::max(std::abs(p.x) - hx, -hy - p.y)));
                           Vec3 c = Vec3{.262f, .246f, .214f} * (1 + .22f * n + .16f * f);
                           c = lerp(c, {.105f, .088f, .062f}, saturate(dirt * (.85f * leach + .36f * splash + .30f * smoothstep(.0f, .35f, n))));
                           c = lerp(c, {.040f, .036f, .031f}, .85f * oil * dirt);
                           c = lerp(c, {.13f, .068f, .038f}, .45f * skid * dirt * smoothstep(hy - .4f, hy + .3f, p.y));
                           return Vec4{c, luminance(c) * 1.12f};
                       });
        s.name = "Apron and floor";
        asset.meshes.push_back(std::move(s));
        Kit k{mesh("Slab edge and joints"), pSlab};
        k.box({0, (y0 + y1) * .5f, (floorZ - .42f) * .5f}, {2 * slabX - .005f, y1 - y0 - .005f, floorZ + .39f}, slabMat, .008f);
        auto cut = [&](Vec3 a, Vec3 b) { k.bar(a + Z * (floorZ + .0015f), b + Z * (floorZ + .0015f), .008f, .003f, dark); };
        cut({-slabX, hy + .16f, 0}, {slabX, hy + .16f, 0});
        for (float x : {-slabX / 3, slabX / 3}) cut({x, hy + .16f, -.006f}, {x, y1, -.008f});
        cut({0, -hy + thick, 0}, {0, hy + .16f, 0});
        // Trench drain just inside the gates.
        float dy = hy - .42f;
        k.box({0, dy, floorZ + .002f}, {2 * hinge - .3f, .17f, .006f}, dark);
        for (float s2 : {-1.f, 1.f}) k.box({0, dy + s2 * .088f, floorZ + .004f}, {2 * hinge - .3f, .012f, .012f}, zinc);
        for (float x = -hinge + .17f; x < hinge - .15f; x += .032f) k.box({x, dy, floorZ + .005f}, {.013f, .165f, .008f}, zinc);
    }

    void walls() {
        Prototype plain, rough;
        plain.name = "Stretcher block";
        plain.meshes.push_back(geom_ops::make_beveled_box({.195f, .097f, .095f}, .0045f, cmu, pWall));
        rough.name = "Split-face block";
        {
            Mesh m;
            Kit k{m, pWall};
            k.box({0, 0, 0}, {.39f, .19f, .19f}, split, .004f);
            for (float face : {0.f, kPi}) {
                Vec3 key = Rng(seed.child("cleft", face > 0)).unit_sphere() * 30;
                auto cleft = sheet(20, 10, split, pWall,
                                   [&](float u, float v) {
                                       float x = lerpf(.192f, -.192f, u), z = lerpf(-.092f, .092f, v);
                                       float edge = smoothstep(0, .12f, std::min({u, 1 - u, v, 1 - v}));
                                       return Vec3{x, .094f + edge * (.013f + .022f * fbm(key + Vec3{x * 14, 0, z * 14}, 4)), z};
                                   },
                                   [](Vec3) { return Vec4{}; });
                cleft.vertex_albedo.clear();
                k.turn(face).add(cleft);
            }
            rough.meshes.push_back(std::move(m));
        }
        auto stretchers = repeat(std::move(plain)), clefts = repeat(std::move(rough));
        Kit core{mesh("Mortar and grouted core"), pWall};
        Kit caps{mesh("Wall caps"), pCap};
        auto run = [&](Vec3 a, Vec3 b, uint64_t tag, bool square) {
            float len = length(b - a), yaw = std::atan2(b.y - a.y, b.x - a.x);
            Mat4 base = Mat4::translation(a) * Mat4::rotation_z(yaw);
            float depth = square ? .39f : thick;
            core.in(base).box({len * .5f, 0, (top - .45f) * .5f}, {len - .012f, depth - .014f, top + .45f - .004f}, mortar);
            for (int c = -1; c < courses; ++c) {
                bool accent = c == courses - 3;
                float z = c * .2f + .1f;
                for (int i = 0;; ++i) {
                    float x0 = i * .4f - ((c + int(tag)) & 1 ? .2f : 0.f), x1 = std::min(len, x0 + .4f);
                    x0 = std::max(0.f, x0);
                    if (x0 > len - .03f) break;
                    if (x1 - x0 < .03f) continue;
                    Rng r(seed.child("block", tag * 100000 + (c + 1) * 500 + i));
                    float tone = r.range(.80f, 1.17f), warm = r.range(-.035f, .035f), push = r.range(-.002f, .002f), dz = r.range(-.0015f, .0015f);
                    Vec3 mid = a + (b - a) * ((x0 + x1) * .5f / len);
                    float soak = fbm(mid * 1.3f + Z * (z * .8f + 9), 3);
                    float low = smoothstep(.75f, .0f, z + .5f * soak), high = smoothstep(top - .5f, top, z);
                    float shade = tone * (1 - dirt * saturate(.40f * low + .20f * high + .42f * soak));
                    InstanceState st;
                    st.tint_scale = Vec3{shade * (1 + warm), shade, shade * (1 - warm - .08f * low * dirt)};
                    st.moisture = .45f * low * env.moisture;
                    Mat4 xf = base * Mat4::translation({(x0 + x1) * .5f, push, z + dz}) *
                              Mat4::scale({(x1 - x0 - .010f) / .39f, square ? .39f / thick : 1.f, 1});
                    (accent && !square ? clefts : stretchers).add(xf, st);
                }
            }
            int n = std::max(1, int(std::round(len / .8f)));
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("cap", tag * 100 + i));
                float w = len / n, tone = r.range(-.5f, .5f), tilt = r.range(-.004f, .004f);
                caps.in(base * Mat4::translation({(i + .5f) * w, 0, top + .034f}) * Mat4::rotation_x(tilt))
                    .box({}, {w - .009f, depth + .055f, .068f}, precast, .012f, tone);
            }
        };
        float in = thick * .5f;
        run({-hx, -hy + in, 0}, {hx, -hy + in, 0}, 0, false);
        run({-hx + in, -hy + thick + .01f, 0}, {-hx + in, hy - .40f, 0}, 1, false);
        run({hx - in, -hy + thick + .01f, 0}, {hx - in, hy - .40f, 0}, 3, false);
        for (float s : {-1.f, 1.f}) run({s * (hx - .195f) - .195f, hy - .2f, 0}, {s * (hx - .195f) + .195f, hy - .2f, 0}, s > 0 ? 4 : 6, true);
        place(std::move(stretchers));
        place(std::move(clefts));
    }

    void gates() {
        Kit skin{mesh("Gate deck sheets"), pGate};
        Kit k{mesh("Gate frames and hardware"), pGate};
        float leaf = hinge - .03f, lo = floorZ + .11f, hi = top - .14f, y = hy - .12f;
        for (float s : {-1.f, 1.f}) {
            // Local +X runs from hinge to latch; the outside face is on +Y or -Y
            // according to handedness.
            float swing = s < 0 ? gateAngle : -deg_to_rad(1.4f);
            Mat4 frame = Mat4::translation({s * hinge, y, 0}) * Mat4::rotation_z(s < 0 ? swing : kPi + swing);
            float out = s < 0 ? 1.f : -1.f;
            auto g = k.in(frame), d = skin.in(frame);
            k.rod({s * hinge, y, -.35f}, {s * hinge, y, top - .02f}, .057f, gateFrame, 24);
            k.drum({s * hinge, y, top - .02f}, .060f, .02f, .03f, gateFrame, 24);
            float a = .10f, b = leaf - .02f;
            for (float z : {lo, (lo + hi) * .5f, hi}) g.bar({a, 0, z}, {b, 0, z}, .05f, .05f, gateFrame, Z, .004f);
            for (float x : {a + .025f, b - .025f, (a + b) * .5f}) g.bar({x, 0, lo}, {x, 0, hi}, .05f, .05f, gateFrame, X, .004f);
            g.bar({a + .04f, -out * .012f, lo + .04f}, {b - .04f, -out * .012f, (lo + hi) * .5f - .03f}, .012f, .045f, gateFrame);
            g.bar({a + .04f, -out * .012f, (lo + hi) * .5f + .03f}, {b - .04f, -out * .012f, hi - .04f}, .012f, .045f, gateFrame);
            Vec3 key{s * 13, 4, 1};
            constexpr float pitch = .0762f;
            int waves = int((b - a) / pitch);
            auto deck = sheet(waves * 10, 40, deckSteel, pGate,
                              [&](float u, float v) {
                                  float x = lerpf(a - .01f, b + .01f, u), z = lerpf(lo - .06f, hi + .05f, v);
                                  float w = std::sin(kTwoPi * x / pitch);
                                  float bump = smoothstep(.45f, .75f, fbm(key + Vec3{x * 1.7f, z * 1.7f, 0}, 2) + .25f) * .012f;
                                  return Vec3{x, out * (.036f + .0095f * std::tanh(2.2f * w) - bump), z};
                              },
                              [&](Vec3 p) {
                                  float h = (p.z - lo) / (hi - lo), n = fbm(key + Vec3{p.x * 2, p.z * 1.6f, 0}, 4);
                                  float run = fbm(key + Vec3{p.x * 15, p.z * .7f, 5}, 3), tone = value_noise({std::floor((p.x - a) / .914f), s, 3}) - .5f;
                                  float rail = std::exp(-14 * std::max(0.f, std::min(std::abs(p.z - (lo + hi) * .5f), std::abs(p.z - hi))));
                                  float rust = saturate(dirt * (smoothstep(.12f, .42f, run + .30f * std::exp(-h * 5) + .22f * rail) + .8f * smoothstep(.10f, -.01f, h + .08f * n)));
                                  Vec3 c = Vec3{.30f, .31f, .305f} * (1 + .3f * n + .24f * tone);
                                  c = lerp(c, {.135f, .055f, .024f}, .82f * rust);
                                  c = lerp(c, {.13f, .11f, .08f}, .42f * dirt * smoothstep(.45f, 0, h));
                                  return Vec4{c, luminance(c) * .95f + .02f};
                              });
            deck.double_sided = true;
            d.add(deck);
            for (float z : {lo, (lo + hi) * .5f, hi})
                for (int i = 0; i * pitch * 2 < b - a - .05f; ++i) g.rod({a + .04f + i * pitch * 2, out * .040f, z}, {a + .04f + i * pitch * 2, out * .050f, z}, .0085f, zinc, 6);
            for (float z : {lo + .16f, hi - .16f}) {
                g.rod({0, 0, z - .08f}, {0, 0, z + .08f}, .068f, gateFrame, 20);
                g.box({.09f, 0, z}, {.14f, .014f, .12f}, gateFrame, .003f);
            }
            // Cane bolt and pull on the meeting stile.
            g.rod({b - .10f, out * .068f, floorZ + (s < 0 ? .05f : -.02f)}, {b - .10f, out * .068f, 1.12f}, .010f, zinc, 10);
            g.rod({b - .10f, out * .068f, 1.12f}, {b - .20f, out * .068f, 1.12f}, .010f, zinc, 10);
            for (float z : {.32f, .82f}) g.box({b - .10f, out * .058f, z}, {.06f, .04f, .035f}, zinc, .004f);
            g.pipe({{b - .28f, out * .04f, 1.0f}, {b - .28f, out * .10f, 1.0f}, {b - .28f, out * .10f, 1.26f}, {b - .28f, out * .04f, 1.26f}}, .011f, zinc, .03f, 8);
            g.box({b - .03f, out * .055f, 1.36f}, {.15f, .022f, .05f}, zinc, .004f);
            // Clearance placard: a red prohibition ring over a white field.
            auto sign = g.in(Mat4::translation({(a + b) * .5f, out * .052f, 1.66f}) * Mat4::rotation_x(-kHalfPi * out));
            sign.box({}, {.46f, .34f, .003f}, white, .001f);
            sign.box({0, .118f * out, .002f}, {.42f, .06f, .003f}, red);
            sign.ring({0, -.045f * out, .001f}, .062f, .082f, .004f, red, 32);
            sign.turn(.785f).in(Mat4::translation({-.032f * out, -.032f * out, .003f})).box({}, {.14f, .017f, .003f}, red);
        }
    }

    void container() {
        // Receiver body: x across the enclosure, doors on the +X end.
        float x0 = -.62f, x1 = hx - thick - .26f, y0 = -hy + thick + .32f, y1 = y0 + 2.12f, z0 = floorZ + .20f, z1 = floorZ + 2.02f;
        Kit k{mesh("Receiver frame"), pBox}, skin{mesh("Receiver plate"), pBox};
        float cx = (x0 + x1) * .5f, cy = (y0 + y1) * .5f, L = x1 - x0, W = y1 - y0, H = z1 - z0;
        k.box({cx, cy, (z0 + z1) * .5f}, {L - .02f, W - .02f, H - .02f}, trimPaint);
        paintedPanel(skin.at({cx, y1, z0}), L, H, {3, 8, 1}, green, .016f);
        paintedPanel(skin.at({cx, y0, z0}).turn(kPi), L, H, {13, 2, 7}, green, .016f);
        paintedPanel(skin.at({x1, cy, z0}).turn(-kHalfPi), W, H, {23, 5, 3}, green, .010f);
        paintedPanel(skin.at({x0, cy, z0}).turn(kHalfPi), W, H, {31, 9, 5}, green, .010f);
        // The lid ponds along the plate seams and holds blown litter.
        skin.add(sheet(int(L / .03f), int(W / .03f), enamel, pBox,
                       [&](float u, float v) {
                           Vec3 p{lerpf(x0, x1, u), lerpf(y0, y1, v), z1};
                           p.z += .012f * fbm(p * 1.6f, 2);
                           return p;
                       },
                       [&](Vec3 p) {
                           auto c = painted(green * 1.1f, {7, 40, 2}, p.x, p.y, std::min({p.x - x0, x1 - p.x, p.y - y0, y1 - p.y}));
                           float pond = smoothstep(.0f, .32f, fbm(p * 1.9f + Vec3(12), 4));
                           return Vec4{lerp(c.xyz(), Vec3{.11f, .088f, .058f}, .58f * pond * dirt), lerpf(c.w, .13f, .5f * pond)};
                       }));
        int bays = std::max(3, int(std::round(L / .58f)));
        for (int i = 0; i <= bays; ++i) {
            float x = lerpf(x0 + .04f, x1 - .04f, float(i) / bays);
            for (float s : {-1.f, 1.f}) k.box({x, s < 0 ? y0 - .035f : y1 + .035f, (z0 + z1) * .5f}, {.075f, .08f, H}, trimPaint, .006f);
            if (i && i < bays) k.box({x, cy, z1 + .022f}, {.07f, W, .05f}, trimPaint, .006f);
        }
        for (float s : {-1.f, 1.f}) {
            float y = s < 0 ? y0 - .035f : y1 + .035f;
            k.box({cx, y, z1 - .03f}, {L + .04f, .10f, .11f}, trimPaint, .008f);
            k.box({cx, y, z0 + .05f}, {L + .04f, .10f, .13f}, trimPaint, .008f);
            k.box({cx, cy + s * .48f, z0 - .07f}, {L + .22f, .07f, .16f}, trimPaint, .006f);
            for (float x : {x0 + .16f, x1 - .18f}) k.rod({x, cy + s * .62f, floorZ + .09f}, {x, cy + s * .80f, floorZ + .09f}, .09f, zinc, 24);
            // Ladder rungs, tarp hooks and a data plate.
            for (int i = 0; i < 9; ++i) k.box({x0 + .22f + i * (L - .44f) / 8, y + s * .055f, z1 - .06f}, {.022f, .03f, .06f}, trimPaint, .004f);
        }
        for (int i = 0; i < 5; ++i) k.rod({x1 - .52f, y1 + .10f, z0 + .25f + i * .32f}, {x1 - .20f, y1 + .10f, z0 + .25f + i * .32f}, .012f, trimPaint, 8);
        k.box({cx + .30f, y1 + .008f, z0 + H * .68f}, {.42f, .006f, .26f}, white);
        k.box({cx + .30f, y1 + .010f, z0 + H * .68f + .08f}, {.42f, .006f, .07f}, red);
        for (int i = 0; i < 3; ++i) k.box({cx + .29f - i * .02f, y1 + .010f, z0 + H * .68f - .005f - i * .045f}, {.34f - i * .05f, .006f, .016f}, dark);
        // Tailgate: hinge barrels, latch bar and ratchet binder.
        for (float z : {z0 + .3f, z0 + .95f, z0 + 1.55f}) k.rod({x1 + .04f, y0 - .02f, z - .08f}, {x1 + .04f, y0 - .02f, z + .08f}, .035f, trimPaint, 14);
        for (float z : {z0 + .5f, z0 + 1.35f}) k.box({x1 + .03f, cy, z}, {.05f, W, .09f}, trimPaint, .005f);

        chargeBox(x0, cy, z0);
    }

    void chargeBox(float face, float cy, float z0) {
        Kit k{mesh("Charge box and hopper frame"), pRam}, skin{mesh("Charge box and hopper plate"), pRam};
        float x1 = face - .07f, x0 = std::max(-hx + thick + .34f, x1 - 1.95f), L = x1 - x0, cx = (x0 + x1) * .5f, W = 1.62f, h = 1.12f, z1 = z0 + h;
        float y0 = cy - W * .5f, y1 = cy + W * .5f;
        k.box({cx, cy, (z0 + z1) * .5f - .02f}, {L - .02f, W - .02f, h + .02f}, trimPaint);
        paintedPanel(skin.at({cx, y1, z0 - .02f}), L, h, {51, 4, 2}, green, .008f);
        paintedPanel(skin.at({cx, y0, z0 - .02f}).turn(kPi), L, h, {57, 4, 2}, green, .008f);
        paintedPanel(skin.at({x0, cy, z0 - .02f}).turn(kHalfPi), W, h, {61, 4, 2}, green, .006f);
        for (float s : {-1.f, 1.f}) {
            float y = s < 0 ? y0 - .03f : y1 + .03f;
            for (float z : {z0 + .04f, z1 - .06f}) k.box({cx, y, z}, {L, .07f, .10f}, trimPaint, .006f);
            for (int i = 0; i < 4; ++i) k.box({lerpf(x0 + .05f, x1 - .05f, i / 3.f), y, (z0 + z1) * .5f}, {.07f, .07f, h - .1f}, trimPaint, .005f);
            k.box({cx, cy + s * .55f, floorZ + .09f}, {L + .1f, .12f, .18f}, trimPaint, .006f);
            // Ratchet binders draw the receiver tight to the charge box.
            k.rod({x1 - .30f, y + s * .07f, z0 + .55f}, {face + .28f, y + s * .20f, z0 + .55f}, .016f, zinc, 10);
            k.box({x1 + .05f, y + s * .13f, z0 + .55f}, {.17f, .055f, .055f}, zinc, .008f);
            k.box({x1 - .30f, y + s * .04f, z0 + .55f}, {.06f, .09f, .12f}, trimPaint, .006f);
        }
        k.box({x1 + .035f, cy, (z0 + z1) * .5f}, {.09f, W - .14f, h - .10f}, dark);

        // Hopper: a flared throat with the mouth turned to the front, guarded by a
        // half-raised loading door.
        float hz = std::max(top + .52f, z1 + 1.25f), ha = x0 + .34f, hb = x1 - .08f;
        std::array<Vec3, 4> lo{Vec3{ha + .10f, y0 + .06f, z1}, {hb - .10f, y0 + .06f, z1}, {hb - .10f, y1 - .06f, z1}, {ha + .10f, y1 - .06f, z1}};
        std::array<Vec3, 4> hi{Vec3{ha - .05f, y0 - .02f, hz}, {hb + .05f, y0 - .02f, hz}, {hb + .05f, y1 + .16f, z1 + .72f}, {ha - .05f, y1 + .16f, z1 + .72f}};
        auto plate = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 key) {
            float w = length(b - a), g = length(d - a);
            for (bool inner : {false, true}) {
                Vec3 n = normalize(cross(b - a, d - a)) * (inner ? .006f : .0f);
                skin.add(sheet(std::max(4, int(w / .035f)), std::max(4, int(g / .035f)), enamel, pRam,
                               [&](float u, float v) {
                                   float q = inner ? u : 1 - u;
                                   return lerp(lerp(a, b, q), lerp(d, c, q), v) + n;
                               },
                               [&](Vec3 p) {
                                   float u = dot(p - a, normalize(b - a)), v = p.z - a.z;
                                   auto col = painted(green, key, u, v, std::min({std::max(u, 0.f), std::max(w - u, 0.f), v}));
                                   // Loads polish and rust the inside of the throat.
                                   if (inner) return Vec4{lerp(col.xyz(), Vec3{.12f, .075f, .05f}, .6f), .13f};
                                   return col;
                               }));
            }
        };
        plate(lo[1], lo[0], hi[0], hi[1], {71, 2, 3});
        plate(lo[2], lo[1], hi[1], hi[2], {73, 2, 3});
        plate(lo[0], lo[3], hi[3], hi[0], {77, 2, 3});
        plate(lo[3], lo[2], hi[2], hi[3], {79, 2, 3});
        for (int i = 0; i < 4; ++i) {
            k.bar(hi[i], hi[(i + 1) % 4], .055f, .055f, trimPaint, Z, .006f);
            k.bar(lo[i], hi[i], .045f, .045f, trimPaint, X, .004f);
        }
        k.bar(lerp(lo[1], hi[1], .5f), lerp(lo[2], hi[2], .72f), .05f, .05f, trimPaint);
        k.bar(lerp(lo[0], hi[0], .5f), lerp(lo[3], hi[3], .72f), .05f, .05f, trimPaint);
        k.box({(ha + hb) * .5f, cy, z1 + .02f}, {hb - ha - .22f, W - .16f, .02f}, dark);
        // Hazard-striped sill under the mouth.
        for (int i = 0; i < 13; ++i) {
            float x = lerpf(ha, hb, (i + .5f) / 13);
            k.box({x, y1 + .192f, z1 + .72f}, {(hb - ha) / 13 - .001f, .006f, .058f}, i % 2 ? dark : yellow);
        }

        // Exposed cylinder and power pack behind the ram.
        auto p = k.as(pPower);
        p.rod({x0 - .16f, cy, z0 + .52f}, {x0 + .02f, cy, z0 + .52f}, .085f, trimPaint, 20);
        p.rod({x0 - .18f, cy, z0 + .52f}, {x0 - .16f, cy, z0 + .52f}, .10f, zinc, 20);
        float ux = x0 + .18f, uy = y1 + .40f;
        p.box({ux, uy, floorZ + .06f}, {.70f, .46f, .10f}, trimPaint, .006f);
        p.box({ux, uy, floorZ + .32f}, {.62f, .40f, .40f}, trimPaint, .012f);
        p.box({ux, uy, floorZ + .53f}, {.66f, .44f, .02f}, zinc, .003f);
        p.rod({ux - .26f, uy, floorZ + .69f}, {ux + .10f, uy, floorZ + .69f}, .115f, enclosure, 24);
        for (int i = 0; i < 14; ++i) {
            Vec3 d = polar(kTwoPi * i / 14, .121f);
            p.bar({ux - .22f, uy + d.x, floorZ + .69f + d.y}, {ux + .04f, uy + d.x, floorZ + .69f + d.y}, .006f, .02f, enclosure, normalize(Vec3{0, d.x, d.y}));
        }
        p.rod({ux + .10f, uy, floorZ + .69f}, {ux + .24f, uy, floorZ + .69f}, .06f, zinc, 16);
        p.drum({ux + .22f, uy + .12f, floorZ + .54f}, .04f, .04f, .13f, white, 16);
        for (int i = 0; i < 2; ++i) {
            float o = i * .07f;
            p.pipe({{ux + .20f, uy - .06f - o, floorZ + .72f}, {ux + .20f, uy - .06f - o, floorZ + 1.0f + o}, {ux + .05f, y1 + .06f, floorZ + 1.08f + o}, {x0 - .08f, y1 - .1f, floorZ + 1.02f + o},
                    {x0 - .12f, cy + .12f, z0 + .60f + o * .5f}}, .0145f, black, .16f, 10);
        }
        // Operator station on the front of the charge box.
        auto c = k.as(pPower).at({x1 - .42f, y1 + .07f, z0 + .70f});
        c.box({0, .06f, 0}, {.32f, .12f, .42f}, enclosure, .010f);
        c.box({0, .123f, 0}, {.30f, .008f, .40f}, enclosure, .004f, .3f);
        c.rod({.07f, .125f, .09f}, {.07f, .160f, .09f}, .026f, red, 18);
        c.rod({-.02f, .125f, .09f}, {-.02f, .145f, .09f}, .014f, trimPaint, 14);
        c.rod({-.09f, .125f, .09f}, {-.09f, .145f, .09f}, .014f, dark, 14);
        c.box({0, .128f, -.08f}, {.22f, .003f, .13f}, white);
        c.box({0, .130f, -.03f}, {.22f, .003f, .032f}, yellow);
        c.pipe({{0, .05f, -.2f}, {0, .05f, -.72f}, {-.4f, .05f, -.72f}}, .013f, zinc, .08f, 10);
    }

    void bollards() {
        Mesh skin;
        skin.name = "Crash bollards";
        Kit k{skin, pGuard};
        int index = 0;
        float yi = -hy + thick + 2.72f;
        for (Vec3 p : {Vec3{-hx + .10f, hy + .42f, 0}, {hx - .10f, hy + .42f, 0}, {-hx + .62f, yi + .45f, 0}, {.35f, yi, 0}}) {
            Rng r(seed.child("bollard", index++));
            float lean = r.range(-.02f, .02f), head = r.range(0, kTwoPi);
            Vec3 key = r.unit_sphere() * 30;
            constexpr float R = .084f, H = 1.05f;
            k.in(Mat4::translation(p) * Mat4::rotation_axis(polar(head), lean))
                .add(sheet(36, 60, yellow, pGuard,
                           [&](float u, float v) {
                               // Concrete-filled pipe, finished with a hand-struck dome.
                               float s = v * (H + .32f + .10f) - .32f;
                               float over = saturate((s - H) / .10f);
                               return polar(kTwoPi * u, R * std::cos(over * kHalfPi) + .0004f, std::min(s, H) + .06f * std::sin(over * kHalfPi));
                           },
                           [&](Vec3 q) {
                               float a = std::atan2(q.y, q.x);
                               Vec3 at{std::cos(a) * 1.2f, std::sin(a) * 1.2f, q.z * 3};
                               float n = fbm(key + at * 2, 4), s = fbm(key + Vec3{at.x * 2, at.y * 2, q.z * 38}, 3);
                               float hit = smoothstep(.12f, .34f, s + .3f * n) * smoothstep(.25f, .5f, q.z) * smoothstep(.95f, .7f, q.z);
                               float chip = smoothstep(.26f, .34f, n + .2f * std::exp(-q.z * 6));
                               Vec3 c = Vec3{.60f, .335f, .024f} * (1 + .2f * n);
                               c = lerp(c, {.045f, .04f, .035f}, .72f * hit * dirt);
                               c = lerp(c, {.13f, .05f, .022f}, chip * dirt);
                               c = lerp(c, {.16f, .12f, .07f}, .55f * dirt * smoothstep(.35f, .05f, q.z));
                               return Vec4{c, luminance(c) * 1.1f + .04f};
                           }));
        }
        asset.meshes.push_back(std::move(skin));
    }

    void refuse() {
        Kit k{mesh("Baled card, pallets and bags"), pWaste};
        // Strapped bale: individually crushed sheets, slightly proud of each other.
        auto bale = k.at({hx - 1.38f, hy - 1.42f, floorZ}).turn(.09f);
        auto pallet = [&](Kit p, uint64_t tag) {
            for (float y : {-.42f, 0.f, .42f}) p.box({0, y, .055f}, {1.16f, .045f, .085f}, wood, .003f);
            for (float z : {.007f, .107f})
                for (int i = 0; i < 7; ++i) {
                    if (z < .05f && i % 3) continue;
                    Rng r(seed.child("slat", tag * 20 + i));
                    float tone = r.range(-.9f, .9f), dx = r.range(-.008f, .008f);
                    p.box({(i - 3) * .175f + dx, 0, z}, {.095f, .98f, .016f}, wood, .002f, tone);
                }
        };
        pallet(bale, 1);
        float z = .118f;
        for (int i = 0; z < .94f; ++i) {
            Rng r(seed.child("card", i));
            float h = r.range(.007f, .026f), dx = r.range(-.02f, .02f), dy = r.range(-.02f, .02f), tone = r.range(-1, 1), wx = r.range(.98f, 1.07f), wy = r.range(.80f, .88f), yaw = r.range(-.012f, .012f);
            bool printed = r.chance(.10f);
            bale.at({dx, dy, z + h * .5f}).turn(yaw).box({}, {wx, wy, h}, printed ? white : card, .002f, tone);
            z += h * .93f;
        }
        for (float x : {-.36f, -.12f, .12f, .36f}) {
            for (float s : {-1.f, 1.f}) bale.box({x, s * .447f, .53f}, {.014f, .003f, .85f}, black);
            bale.box({x, 0, z + .006f}, {.014f, .894f, .003f}, black);
        }
        for (int i = 0; i < 3; ++i) pallet(k.at({hx - 2.72f, hy - 1.32f, floorZ + i * .124f}).turn(1.57f + .05f * i), 5 + i);

        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("bag", i));
            Vec3 key = r.unit_sphere() * 40;
            float s = r.range(.25f, .33f), yaw = r.range(0, 6);
            std::array<Vec3, 4> spots{Vec3{-hx + .62f, hy - .90f, 0}, {-hx + 1.13f, hy - .78f, 0}, {-hx + .80f, hy - 1.38f, 0}, {hx - 2.72f, hy - 1.30f, .372f}};
            Mesh bag = sheet(44, 30, film, pWaste,
                             [&](float u, float v) {
                                 float a = kTwoPi * u, t = v * kPi;
                                 float ring = std::sin(t), neck = smoothstep(.74f, .92f, v);
                                 Vec3 d{std::cos(a) * ring, std::sin(a) * ring, -std::cos(t)};
                                 float pleat = .10f * ridged_fbm(key + d * 2.2f, 4) + neck * .05f * std::sin(a * 9);
                                 float rad = s * (1 + pleat - .05f) * (1 - .34f * neck);
                                 float h = s * (.86f + .80f * d.z + .22f * neck);
                                 if (v > .97f) h += s * .22f;
                                 return Vec3{d.x * rad * 1.08f, d.y * rad, std::max(.002f, h)};
                             },
                             [](Vec3) { return Vec4{}; });
            bag.vertex_albedo.clear();
            k.at(spots[i] + Z * floorZ).turn(yaw).add(bag);
        }
        // Wall pack light over the charge box, on surface conduit.
        auto l = k.as(pPower).at({-1.2f, -hy + thick + .01f, top - .32f});
        l.box({0, .05f, 0}, {.30f, .10f, .22f}, gateFrame, .014f);
        l.in(Mat4::translation({0, .11f, -.02f}) * Mat4::rotation_x(-.35f)).box({}, {.26f, .05f, .15f}, white, .012f);
        l.pipe({{0, .02f, -.1f}, {0, .02f, -1.3f}, {.6f, .02f, -1.3f}}, .012f, zinc, .08f, 8);
    }

    void weeds() {
        std::array<InstanceGroup, 4> tufts;
        for (int v = 0; v < 4; ++v) {
            Prototype p;
            p.name = "Joint weed";
            p.curves.resize(2);
            for (int i = 0; i < 2; ++i) {
                p.curves[i].part = pWeeds;
                p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
            }
            float lush = saturate(.75f - 1.3f * std::abs(env.season - .42f)) * (1 - env.burn_severity);
            for (int i = 0; i < 46; ++i) {
                Rng r(seed.child("blade", v * 100 + i));
                Vec2 b = r.disk();
                Vec3 d{b.x, b.y, 0}, root = d * .035f - Z * .01f;
                float h = r.range(.07f, .25f), w = r.range(.0012f, .0028f), tint = r.range(-.7f, .7f);
                Vec3 tip = root + h * (d * .8f + Z * (1 - .5f * length_sq(d)));
                bool live = r.chance(.2f + .7f * lush);
                p.curves[live].add_strand({root, lerp(root, tip, .4f) + Z * .03f, tip}, {w, w * .8f, .0002f}, tint);
            }
            tufts[v] = repeat(std::move(p));
        }
        float y0 = -hy - .29f, y1 = hy + apron;
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("weed", i));
            float along = r.uniform(), off = std::abs(r.normal(0, .07f)), yaw = r.range(0, 6), size = r.range(.35f, 1.1f);
            int edge = r.range_int(0, 3), kind = r.range_int(0, 3);
            Vec3 p = edge < 2 ? Vec3{(edge ? 1 : -1) * (slabX + off), lerpf(y0, y1, along), 0}
                              : edge == 2 ? Vec3{lerpf(-slabX, slabX, along), y0 - off, 0} : Vec3{(along < .5f ? -1.f : 1.f) * (hx + .015f + off * .12f), lerpf(-hy, hy, std::fmod(along * 2, 1.f)), floorZ};
            if (gradient_noise(p * 1.1f + Vec3(4)) < -.02f) continue;
            if (edge == 3) size *= .5f;
            tufts[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, size * (1 - .5f * env.snow_load)}));
        }
        for (auto& t : tufts) place(std::move(t));
    }

    void setting() {
        CutoutVolume grade;
        grade.center = {0, apron * .5f, 0};
        grade.half_extents = {slabX + .3f, hy + apron * .5f + .4f, 1};
        grade.blend_width = 3;
        grade.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(grade);
        auto& t = asset.terrain_hint;
        t.patch_radius = 26;
        t.slope_deg = .4f;
        t.relief_amplitude = .12f;
        t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
        t.scatter_grass = false;
        t.preferred_camera_dist = 14;
        t.preferred_target_z = 1.1f;
        asset.estimated_mass_kg = (4 * hx + 4 * hy) * top * 290. + 4 * slabX * hy * .3 * 2350 + 5200;
    }

    void build() {
        slab();
        walls();
        gates();
        container();
        bollards();
        refuse();
        weeds();
        setting();
        finish(0);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "commercial_trash_compactor_corral";
    out.category = "structure.utility";
    out.meshes.reserve(64);
    Corral{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("commercial_trash_compactor_corral", "structure.utility",
                    "CMU refuse enclosure with corrugated swing gates, hydraulic compactor, bollards and stained apron",
                    generate_asset)
