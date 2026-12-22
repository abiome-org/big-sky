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

struct Patio : Shop {
    float hx = clampf(params.get_float("width", 7), 6, 14) * .5f, hy = clampf(params.get_float("depth", 4), 3.6f, 8) * .5f;
    float paveZ = .06f;
    float dirt = saturate(.15f + .7f * env.weathering);
    Vec3 canvasRgb{params.get_float("canvas_r", .60f), params.get_float("canvas_g", .535f), params.get_float("canvas_b", .41f)};

    PartId pPave = asset.register_part("Herringbone pavers", "ground.pavers");
    PartId pCurb = asset.register_part("Concrete edge band", "ground.curb");
    PartId pTable = asset.register_part("Bistro tables", "furniture.table");
    PartId pChair = asset.register_part("Curved-back metal chairs", "furniture.chair");
    PartId pCanvas = asset.register_part("Market umbrella canopies", "furniture.umbrella");
    PartId pPole = asset.register_part("Umbrella poles and ribs", "furniture.umbrella_frame");
    PartId pBase = asset.register_part("Cast-iron umbrella bases", "furniture.umbrella_base");
    PartId pBarrier = asset.register_part("Steel barrier stanchions", "infrastructure.barrier");
    PartId pScreen = asset.register_part("Fabric cafe screens", "infrastructure.screen");
    PartId pPot = asset.register_part("Terracotta planters", "furniture.planter");
    PartId pLeaf = asset.register_part("Planter foliage", "vegetation.shrub");
    PartId pBloom = asset.register_part("Geranium blooms", "vegetation.flower");
    PartId pWare = asset.register_part("Tableware", "furniture.tableware");

    MaterialId paver = make("clay_paver", B::WeatheredRedBrick, D::BrickMasonry, {.150f, .068f, .043f}, .27f, .88f, 0, .14f, 60);
    MaterialId charcoal = make("concrete_paver_charcoal", B::WeatheredConcrete, D::LimeMortar, {.088f, .083f, .077f}, .12f, .9f, 0, .18f, 60);
    MaterialId sand = make("joint_sand", B::SierraSoil, D::SoilGravel, {.095f, .082f, .062f}, .14f, .95f, 0, .2f, 70);
    MaterialId curb = make("edge_concrete", B::CastConcrete, D::LimeMortar, {.27f, .255f, .225f}, .29f, .86f, 0, .14f, 45);
    MaterialId enamel = make("chair_enamel", B::GalvanizedSteel, D::None,
                             {params.get_float("chair_r", .030f), params.get_float("chair_g", .098f), params.get_float("chair_b", .092f)}, .2f, .38f);
    MaterialId zincTop = make("brushed_zinc_top", B::GalvanizedSteel, D::None, {.40f, .41f, .415f}, .38f, .37f, .75f);
    MaterialId iron = make("cast_iron_enamel", B::RustedSteel, D::RustedMetal, {.030f, .030f, .030f}, .05f, .55f, 0, .05f, 45);
    MaterialId steel = make("satin_stanchion", B::GalvanizedSteel, D::None, {.45f, .455f, .46f}, .44f, .30f, .9f);
    MaterialId pole = make("oiled_eucalyptus", B::WeatheredTimber, D::WoodGrain, {.18f, .085f, .036f}, .36f, .55f, 0, .05f, 50, .2f);
    MaterialId terracotta = make("terracotta", B::WeatheredRedBrick, D::StuccoTrowel, {.30f, .115f, .058f}, .36f, .86f, 0, .05f, 40);
    MaterialId compost = make("potting_soil", B::DampSoil, D::SoilGravel, {.035f, .024f, .015f}, .07f, .95f, 0, .3f, 60);
    MaterialId china = make("glazed_china", B::GalvanizedSteel, D::None, {.62f, .61f, .58f}, .62f, .18f, 0, 0, 1, .5f);
    MaterialId coffee = make("coffee", B::DampSoil, D::None, {.016f, .008f, .004f}, .03f, .1f, 0, 0, 1, .4f);
    MaterialId print = make("menu_ink", B::AsphaltWeathered, D::None, {.045f, .035f, .032f}, .07f, .7f);
    MaterialId glass = mat_id(B::ArchitecturalGlass);

    MaterialId translucent(const char* name, Vec3 rgb, float nir, Vec3 through, float throughNir, float rough, float coat, D detail,
                           Vec3 grime) {
        auto m = asset.custom_materials.get(mat_id(B::PonderosaNeedleLive));
        m.name = name;
        m.mat_class = MaterialClass::ThinFoliage;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, throughNir);
        m.roughness = rough;
        m.coat_weight = coat;
        m.bump_strength = .04f;
        m.bump_scale = 60;
        m.weathering_tint = grime;
        return asset.custom_materials.register_material(m);
    }
    MaterialId canvas = translucent("acrylic_canvas", canvasRgb, .60f, canvasRgb * .22f, .20f, .88f, 0, D::None,
                                    {.30f, .26f, .19f});
    MaterialId screenCloth = translucent("screen_fabric", {.028f, .036f, .043f}, .22f, {.004f, .005f, .006f}, .03f, .84f, 0, D::None,
                                   {.05f, .046f, .038f});
    MaterialId leaf = translucent("boxwood_leaf", {.034f, .072f, .018f}, .49f, {.022f, .058f, .008f}, .38f, .42f, .28f, D::FoliageNeedle,
                                  {.06f, .055f, .03f});
    MaterialId young = translucent("geranium_leaf", {.052f, .108f, .026f}, .52f, {.035f, .085f, .012f}, .38f, .55f, .20f, D::FoliageNeedle,
                                   {.07f, .065f, .035f});
    MaterialId petal = translucent("geranium_petal", {.46f, .030f, .035f}, .58f, {.14f, .008f, .01f}, .3f, .6f, .1f, D::None,
                                   {.16f, .05f, .04f});

    void paving() {
        Prototype clay, dark;
        clay.name = "Chamfered clay paver";
        clay.meshes.push_back(geom_ops::make_beveled_box({.0982f, .0482f, .034f}, .0042f, paver, pPave));
        dark.name = "Charcoal soldier paver";
        dark.meshes.push_back(geom_ops::make_beveled_box({.0982f, .0482f, .034f}, .0042f, charcoal, pPave));
        auto field = repeat(std::move(clay)), border = repeat(std::move(dark));
        auto lay = [&](InstanceGroup& g, Vec2 p, float yaw, float len, uint64_t tag) {
            Rng r(seed.child("paver", tag));
            float tone = r.range(.66f, 1.32f), warm = r.range(-.11f, .11f), turn = r.range(-.007f, .007f);
            float tx = r.range(-.005f, .005f), ty = r.range(-.005f, .005f), lift = r.range(-.0014f, .0014f);
            Vec3 at{p.x, p.y, 0};
            float sink = .006f * fbm(at * .8f + Vec3(5), 3), stain = fbm(at * 1.5f + Vec3(11), 4);
            // Spills, gum and foot traffic between the tables.
            float shade = tone * (1 - dirt * saturate(.12f + .75f * stain));
            InstanceState st;
            st.tint_scale = Vec3{shade * (1 + warm), shade, shade * (1 - warm)};
            g.add(Mat4::translation({p.x, p.y, paveZ - .034f + sink + lift}) * Mat4::rotation_z(yaw + turn) * Mat4::rotation_x(tx) *
                      Mat4::rotation_y(ty) * Mat4::scale({len, 1, 1}), st);
        };
        constexpr float cell = .1f;
        int nx = int(std::lround((2 * hx - .4f) / cell)), ny = int(std::lround((2 * hy - .4f) / cell));
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                int c = ((x - y) % 4 + 4) % 4;
                Vec2 o{-hx + .2f + x * cell, -hy + .2f + y * cell};
                uint64_t tag = y * 1000 + x;
                // Cells 0,1 share a stretcher; 3 and the 2 above it share an upright.
                if (c == 0 && x + 1 < nx) lay(field, o + Vec2{cell, cell * .5f}, 0, 1, tag);
                else if (c == 0 || (c == 1 && x == 0)) lay(field, o + Vec2{cell * .5f, cell * .5f}, 0, .485f, tag);
                else if (c == 3 && y + 1 < ny) lay(field, o + Vec2{cell * .5f, cell}, kHalfPi, 1, tag);
                else if (c == 3 || (c == 2 && y == 0)) lay(field, o + Vec2{cell * .5f, cell * .5f}, kHalfPi, .485f, tag);
            }
        for (int s = 0; s < 2; ++s) {
            float side = s ? 1.f : -1.f;
            for (int i = 0; i < int(std::lround(2 * hx / cell)); ++i) lay(border, {-hx + (i + .5f) * cell, side * (hy - .1f)}, kHalfPi, 1, 200000 + s * 1000 + i);
            for (int i = 0; i < ny; ++i) lay(border, {side * (hx - .1f), -hy + .2f + (i + .5f) * cell}, 0, 1, 300000 + s * 1000 + i);
        }
        place(std::move(field));
        place(std::move(border));
        Kit k{mesh("Bedding and edge restraint"), pCurb};
        k.as(pPave).box({0, 0, (paveZ - .012f - .30f) * .5f}, {2 * hx + .02f, 2 * hy + .02f, .30f + paveZ - .012f}, sand);
        for (int side = 0; side < 4; ++side) {
            bool end = side % 2;
            float run = 2 * (end ? hy : hx) + .26f, off = (end ? hx : hy) + .068f;
            int n = int(std::round(run / 1.2f));
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("edge", side * 50 + i));
                float w = run / n, tone = r.range(-.5f, .5f);
                k.turn(side * kHalfPi).box({(i + .5f) * w - run * .5f, off, (paveZ - .30f) * .5f - .001f}, {w - .006f, .13f, paveZ + .30f}, curb, .010f, tone);
            }
        }
        // Windblown leaves gather in autumn.
        int fall = int(130 * smoothstep(.58f, .8f, env.season));
        if (!fall) return;
        Kit litter{mesh("Leaf litter"), pLeaf};
        MaterialId dry = mat_id(B::PonderosaNeedleDry);
        for (int i = 0; i < fall; ++i) {
            Rng r(seed.child("litter", i));
            float x = r.range(-hx, hx), y = r.range(-hy, hy), yaw = r.range(0, 6), curl = r.range(-.3f, .3f);
            litter.in(Mat4::translation({x, y, paveZ + .008f}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(curl)).add(blade(.075f, .05f, dry));
        }
    }

    Mesh blade(float len, float width, MaterialId mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = pLeaf;
        m.double_sided = true;
        m.positions = {{0, 0, 0}, {-width * .5f, len * .45f, width * .16f}, {0, len * .5f, 0}, {width * .5f, len * .45f, width * .16f}, {0, len, -len * .10f}};
        m.uvs = {{.5f, 0}, {0, .45f}, {.5f, .5f}, {1, .45f}, {.5f, 1}};
        m.indices = {0, 2, 1, 0, 3, 2, 1, 2, 4, 2, 3, 4};
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return m;
    }

    Prototype table() {
        Prototype p;
        p.name = "Round bistro table";
        Kit k{p.meshes.emplace_back(), pTable};
        constexpr float R = .36f, H = .735f;
        k.drum({0, 0, H - .010f}, R - .004f, R - .004f, .010f, zincTop, 56);
        k.ring({0, 0, H - .030f}, R - .008f, R, .032f, steel, 56);
        k.drum({0, 0, H - .034f}, R - .010f, R - .010f, .022f, iron, 40);
        k.drum({0, 0, H - .075f}, .045f, .15f, .045f, iron, 24);
        k.drum({0, 0, .12f}, .030f, .030f, H - .18f, iron, 24);
        k.drum({0, 0, .10f}, .058f, .034f, .09f, iron, 24);
        k.drum({0, 0, H - .13f}, .034f, .046f, .06f, iron, 24);
        for (int i = 0; i < 4; ++i) {
            auto f = k.turn(kHalfPi * i + .785f);
            f.pipe({{.02f, 0, .165f}, {.12f, 0, .15f}, {.23f, 0, .055f}, {.31f, 0, .026f}}, .019f, iron, .10f, 10);
            f.drum({.305f, 0, 0}, .028f, .024f, .022f, iron, 16);
        }
        return p;
    }

    Prototype chair() {
        Prototype p;
        p.name = "Curved-back bistro chair";
        Kit k{p.meshes.emplace_back(), pChair};
        // The sitter faces +Y. Seat pan: dished sheet on a hoop, with drain slots.
        constexpr float seat = .455f, R = .205f;
        for (bool under : {false, true}) {
            auto pan = sheet(48, 9, enamel, pChair,
                             [&](float u, float v) {
                                 float r = R * (.02f + .98f * v), a = kTwoPi * (under ? 1 - u : u);
                                 return polar(a, r, seat - .014f * (1 - v * v) - (under ? .003f : 0.f));
                             },
                             [](Vec3) { return Vec4{}; });
            // sheet() winds with outward v, so the upper face needs the reverse.
            pan.vertex_albedo.clear();
            for (size_t i = 0; i < pan.indices.size(); i += 3) std::swap(pan.indices[i + 1], pan.indices[i + 2]);
            geom_ops::compute_normals(pan);
            geom_ops::compute_tangents(pan);
            k.add(pan);
        }
        for (int i = -3; i <= 3; ++i) {
            float half = .13f - .009f * i * i;
            k.box({i * .036f, 0, seat - .0125f + .00025f * i * i}, {.008f, half * 2, .004f}, mat_id(B::DarkInterior), .002f);
        }
        auto loop = [&](float r, float z, float tube) {
            std::vector<Vec3> ring;
            std::vector<Vec2> prof;
            for (int i = 0; i <= 40; ++i) ring.push_back(polar(kTwoPi * i / 40, r, z));
            for (int i = 0; i < 10; ++i) prof.push_back({tube * std::cos(kTwoPi * i / 10), tube * std::sin(kTwoPi * i / 10)});
            k.sweep(prof, ring, enamel, Z, true, false);
        };
        loop(R, seat - .004f, .0105f);
        loop(.168f, .235f, .0065f);
        for (float s : {-1.f, 1.f}) {
            k.pipe({{s * .145f, .135f, seat - .015f}, {s * .152f, .150f, .30f}, {s * .185f, .205f, 0}}, .0105f, enamel, .12f, 10);
            k.drum({s * .185f, .205f, 0}, .0145f, .0135f, .02f, mat_id(B::DarkInterior), 10);
            k.drum({s * .180f, -.235f, 0}, .0145f, .0135f, .02f, mat_id(B::DarkInterior), 10);
        }
        // Rear legs and backrest are one tube, bent round the sitter's back.
        auto back = [&](float a, float z, float lean) { return Vec3{.205f * std::sin(a), -.075f - lean - .165f * std::cos(a), z}; };
        std::vector<Vec3> frame{{-.180f, -.235f, 0}, {-.176f, -.150f, .30f}, {-.190f, -.115f, seat}};
        std::vector<Vec3> arch;
        for (int i = 0; i <= 22; ++i) {
            float t = i / 22.f, a = lerpf(-1.36f, 1.36f, t), rise = std::pow(std::max(0.f, std::sin(kPi * t)), .42f);
            arch.push_back(back(a, lerpf(.60f, .845f, rise), .055f * rise));
        }
        frame.insert(frame.end(), arch.begin(), arch.end());
        frame.insert(frame.end(), {{.190f, -.115f, seat}, {.176f, -.150f, .30f}, {.180f, -.235f, 0}});
        k.pipe(frame, .0115f, enamel, .05f, 10);
        // Curved splats follow the same plan radius.
        for (float z : {.625f, .715f}) {
            std::vector<Vec3> rail;
            for (int i = 0; i <= 16; ++i) rail.push_back(back(lerpf(-1.22f, 1.22f, i / 16.f), z, .055f * (z - .5f) / .33f));
            k.sweep({{-.0025f, -.019f}, {.0025f, -.019f}, {.0025f, .019f}, {-.0025f, .019f}}, rail, enamel, Z, true, true);
        }
        for (float a : {-.55f, 0.f, .55f}) k.rod(back(a, seat - .01f, -.02f), back(a, .835f, .055f), .0062f, enamel, 8);
        return p;
    }

    void umbrella(Vec3 at, float heading, float tilt, int index) {
        Kit k{mesh("Umbrella frame"), pPole};
        auto u = k.at(at);
        // Cast base: a stepped plate, reeded dome and pinch-screw stem.
        auto b = u.as(pBase);
        b.drum({0, 0, paveZ - .002f}, .29f, .285f, .028f, iron, 48);
        b.drum({0, 0, paveZ + .026f}, .265f, .235f, .018f, iron, 48);
        b.drum({0, 0, paveZ + .044f}, .215f, .075f, .055f, iron, 48);
        for (int i = 0; i < 16; ++i) {
            float a = kTwoPi * i / 16;
            b.rod(polar(a, .215f, paveZ + .046f), polar(a, .080f, paveZ + .100f), .0085f, iron, 8);
        }
        b.drum({0, 0, paveZ + .09f}, .036f, .031f, .30f, iron, 24);
        b.ring({0, 0, paveZ + .37f}, .026f, .037f, .03f, iron, 24);
        b.rod({.03f, 0, paveZ + .31f}, {.085f, 0, paveZ + .31f}, .007f, steel, 8);
        b.drum({.085f, 0, paveZ + .297f}, .018f, .018f, .026f, iron, 12);

        constexpr float joint = 1.86f, R = 1.27f, rise = .41f;
        u.drum({0, 0, paveZ + .1f}, .021f, .021f, joint - paveZ - .1f, pole, 20);
        u.drum({0, 0, joint - .05f}, .028f, .028f, .10f, steel, 20);
        u.box({.045f, 0, 1.34f}, {.06f, .05f, .09f}, steel, .008f);
        u.rod({.07f, 0, 1.34f}, {.10f, 0, 1.34f}, .007f, steel, 8);
        u.rod({.10f, 0, 1.34f}, {.10f, 0, 1.26f}, .006f, steel, 8);

        auto head = u.in(Mat4::translation({0, 0, joint}) * Mat4::rotation_axis(polar(heading + kHalfPi), tilt) * Mat4::rotation_z(.2f + index * .31f));
        head.drum({0, 0, 0}, .021f, .021f, .66f, pole, 20);
        float hub = .56f, rim = hub - rise;
        head.drum({0, 0, hub - .05f}, .045f, .045f, .045f, pole, 20);
        head.drum({0, 0, .12f}, .043f, .043f, .05f, pole, 20);
        head.drum({0, 0, .66f}, .030f, .016f, .035f, pole, 16);
        head.drum({0, 0, .695f}, .022f, .008f, .035f, pole, 16);
        for (int i = 0; i < 8; ++i) {
            auto r = head.turn(kTwoPi * i / 8);
            r.bar({.04f, 0, hub - .03f}, {R - .01f, 0, rim - .015f}, .014f, .020f, pole);
            r.bar({.04f, 0, .145f}, {R * .52f, 0, lerpf(hub, rim, .52f) - .032f}, .012f, .016f, pole);
            r.drum({R - .012f, 0, rim - .025f}, .009f, .009f, .03f, steel, 8);
        }

        Mesh cloth;
        cloth.name = "Umbrella canopy";
        Kit c{cloth, pCanvas, head.frame};
        Vec3 key{index * 19.f, 6, 2};
        // Canvas hangs between ribs: chords in plan, a shallow belly in section.
        auto surface = [&](int gore, float s, float t) {
            float a0 = kTwoPi * gore / 8, a1 = a0 + kTwoPi / 8;
            Vec3 p = lerp(polar(a0, R * t), polar(a1, R * t), s);
            float belly = 4 * s * (1 - s);
            p.x *= 1 - .026f * belly * t * t;
            p.y *= 1 - .026f * belly * t * t;
            float wrinkle = .006f * std::sin((s * 3 + gore) * kTwoPi) * t * smoothstep(.55f, 1, t) + .008f * t * fbm(key + p * 3, 3);
            return Vec3{p.x, p.y, hub + .010f - rise * std::pow(t, 1.06f) - .040f * belly * t + .5f * wrinkle};
        };
        auto fade = [&](Vec3 p) {
            float r = length(Vec2{p.x, p.y}) / R;
            float n = fbm(key + p * 2.3f, 4), f = fbm(key + p * 11, 3);
            float seam = std::exp(-std::pow(std::sin(std::atan2(p.y, p.x) * 4) * r * R / .020f, 2.f));
            float soil = saturate(dirt * (.10f + .55f * smoothstep(.05f, .42f, n) + .25f * smoothstep(.72f, 1, r) + .14f * f));
            Vec3 col = canvasRgb * (1 + .04f * f - .20f * seam);
            col = lerp(col, {.21f, .18f, .125f}, soil * .55f);
            return Vec4{col, lerpf(.60f, .34f, soil * .55f)};
        };
        for (int g = 0; g < 8; ++g) {
            auto gore = sheet(18, 26, canvas, pCanvas, [&](float x, float v) { return surface(g, x, lerpf(.085f, 1, v)); }, fade);
            for (size_t i = 0; i < gore.indices.size(); i += 3) std::swap(gore.indices[i + 1], gore.indices[i + 2]);
            geom_ops::compute_normals(gore);
            geom_ops::compute_tangents(gore);
            gore.double_sided = true;
            c.add(gore);
            // Loose valance with a scalloped hem, stirring slightly in the breeze.
            auto flap = sheet(24, 5, canvas, pCanvas,
                              [&](float x, float v) {
                                  Vec3 p = surface(g, x, 1);
                                  float drop = .125f + .028f * std::abs(std::sin(x * kPi * 3)), sway = v * .022f * std::sin(x * 9 + g * 2.1f + index);
                                  Vec3 n = normalize(Vec3{p.x, p.y, 0});
                                  return p + n * (.004f + sway) - Z * (v * drop);
                              },
                              fade);
            flap.double_sided = true;
            c.add(flap);
        }
        // Raised wind vent at the crown.
        auto vent = sheet(48, 6, canvas, pCanvas,
                          [&](float x, float v) { return polar(-kTwoPi * x, lerpf(.024f, .27f, v), hub + .105f - .085f * std::pow(v, 1.1f) - .006f * std::abs(std::sin(x * kPi * 8)) * v); }, fade);
        vent.double_sided = true;
        c.add(vent);
        asset.meshes.push_back(std::move(cloth));
    }

    void barrier() {
        Kit k{mesh("Barrier stanchions"), pBarrier};
        Mesh cloth;
        cloth.name = "Cafe screens";
        Kit c{cloth, pScreen};
        auto post = [&](Vec3 p) {
            auto s = k.at(p + Z * paveZ);
            s.drum({0, 0, 0}, .175f, .170f, .014f, steel, 40);
            s.drum({0, 0, .014f}, .160f, .040f, .034f, steel, 40);
            s.drum({0, 0, .03f}, .0225f, .0225f, .90f, steel, 24);
            s.ring({0, 0, .855f}, .0225f, .030f, .05f, steel, 24);
            s.ring({0, 0, .155f}, .0225f, .030f, .04f, steel, 24);
            s.drum({0, 0, .93f}, .031f, .031f, .012f, steel, 24);
            s.drum({0, 0, .942f}, .030f, .012f, .020f, steel, 24);
        };
        int bay = 0;
        auto run = [&](Vec3 a, Vec3 b, int panels) {
            for (int i = 0; i <= panels; ++i) post(lerp(a, b, float(i) / panels));
            for (int i = 0; i < panels; ++i, ++bay) {
                Vec3 p = lerp(a, b, float(i) / panels), q = lerp(a, b, float(i + 1) / panels), d = normalize(q - p), n = cross(Z, d);
                float len = length(q - p), lo = paveZ + .175f, hi = paveZ + .88f;
                for (float z : {lo, hi}) k.rod(p + Z * z, q + Z * z, .0125f, steel, 14);
                Vec3 key{bay * 7.f, 1, 3};
                auto panel = sheet(56, 30, screenCloth, pScreen,
                                   [&](float u, float v) {
                                       float x = lerpf(.055f, len - .055f, u), z = lerpf(lo + .012f, hi - .010f, v);
                                       float wave = std::sin(kPi * v) * (.016f * std::sin(u * 7 + bay) + .010f * fbm(key + Vec3{u * 4, v * 3, 0}, 2));
                                       return p + d * x + Z * z + n * wave;
                                   },
                                   [&](Vec3 w) {
                                       float h = (w.z - lo) / (hi - lo), x = dot(w - p, d) / len, f = fbm(key + Vec3{x * 6, h * 5, 0}, 4);
                                       Vec3 col = Vec3{.010f, .015f, .019f} * (1 + .3f * f);
                                       float edge = std::min({x * len - .055f, len - .055f - x * len});
                                       bool stripe = (h > .845f && h < .885f) || (h > .115f && h < .155f);
                                       if (stripe && edge > .02f) col = {.50f, .46f, .37f};
                                       col = lerp(col, {.13f, .11f, .08f}, saturate(dirt * (.34f * smoothstep(.3f, 0, h) + .22f * f)));
                                       return Vec4{col, std::max(.22f, luminance(col))};
                                   });
                panel.double_sided = true;
                c.add(panel);
                for (float z : {lo, hi})
                    for (int e = 0; e < 5; ++e) k.bar(p + d * lerpf(.10f, len - .12f, e / 4.f) + Z * z, p + d * (lerpf(.10f, len - .12f, e / 4.f) + .035f) + Z * z, .031f, .031f, iron, Z, .006f);
            }
        };
        float bx = hx - .20f, by = hy - .20f;
        run({-bx, by, 0}, {-bx + 2.45f, by, 0}, 2);
        run({-bx, -by, 0}, {-bx, by - .46f, 0}, 2);
        run({bx - 2.35f, -by, 0}, {bx, -by, 0}, 2);
        asset.meshes.push_back(std::move(cloth));
    }

    void planters() {
        std::array<InstanceGroup, 5> sprigs;
        for (int v = 0; v < 5; ++v) {
            Prototype p;
            p.name = v < 3 ? "Boxwood sprig" : v == 3 ? "Geranium leaf stem" : "Geranium truss";
            Mesh& m = p.meshes.emplace_back();
            Kit k{m, pLeaf};
            Rng r(seed.child("sprig", v));
            CurveSet stem;
            stem.type = CurveSet::CurveType::RoundBSpline;
            stem.material = v < 3 ? mat_id(B::WeatheredTimber) : young;
            stem.part = pLeaf;
            float h = v < 3 ? .17f : .21f;
            float bend = r.range(.02f, .05f);
            auto axis = [&](float t) { return Vec3{bend * t * t, 0, h * t}; };
            stem.add_strand({axis(0), axis(.35f), axis(.7f), axis(1)}, {.0022f, .0018f, .0014f, .0008f});
            int count = v < 3 ? 26 : v == 3 ? 9 : 24;
            for (int i = 0; i < count; ++i) {
                float t = (i + .5f) / count, yaw = i * 2.39996f + r.range(-.3f, .3f), lift = r.range(.25f, .95f), size = r.range(.8f, 1.2f);
                if (v < 3) {
                    t = .12f + .88f * t;
                    k.in(Mat4::translation(axis(t)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lift)).add(blade(.030f * size, .017f * size, leaf), {}, r.range(-.5f, .5f));
                } else if (v == 3) {
                    // Petiole, then a broad pleated palmate blade.
                    Vec3 a = axis(.15f + .8f * t), dir = polar(yaw, 1, .7f), b = a + dir * (.045f * size);
                    stem.add_strand({a, lerp(a, b, .3f), lerp(a, b, .7f), b}, {.0011f, .001f, .001f, .0008f});
                    for (int l = 0; l < 5; ++l)
                        k.in(Mat4::translation(b) * Mat4::rotation_z(yaw - kHalfPi + (l - 2) * .62f) * Mat4::rotation_x(-.12f)).add(blade(.034f * size, .027f * size, young), {}, r.range(-.4f, .4f));
                } else {
                    Vec3 d = r.unit_sphere();
                    d.z = std::abs(d.z);
                    float twist = r.range(0, 6);
                    Mesh q = blade(.018f, .017f, petal);
                    q.default_part = pBloom;
                    auto f = Basis::from_normal(d);
                    k.add(q, Mat4::from_basis(f.tangent, f.bitangent, f.normal, axis(1) + d * .024f) * Mat4::rotation_z(twist) * Mat4::rotation_x(.5f));
                }
            }
            p.curves.push_back(std::move(stem));
            sprigs[v] = repeat(std::move(p));
        }
        Mesh clay;
        clay.name = "Terracotta troughs";
        Kit pot{clay, pPot};
        Kit bed{mesh("Planter soil and feet"), pPot};
        float bloom = saturate(1.3f - 3.2f * std::abs(env.season - .48f)) * (1 - env.burn_severity);
        float alive = 1 - .8f * env.burn_severity;
        struct Spot { Vec3 p; float yaw, len; };
        float bx = hx - .30f, by = hy - .27f;
        int index = 0;
        for (Spot s : {Spot{{bx - .52f, by, 0}, 0, 1.02f}, {{bx - 1.78f, by, 0}, 0, 1.02f}, {{bx - .02f, -.35f, 0}, kHalfPi, 1.1f}, {{-hx + 1.55f, -by, 0}, 0, 1.02f}}) {
            float L = s.len, W = .34f, H = .36f, ground = paveZ + .022f;
            Vec3 key{index * 9.f, 2, 5};
            Mat4 frame = Mat4::translation(s.p) * Mat4::rotation_z(s.yaw);
            auto t = pot.in(frame);
            auto lime = [&](Vec3 p) {
                float n = fbm(key + p * 4, 4), f = fbm(key + p * 17, 3), h = p.z / H;
                Vec3 col = Vec3{.30f, .115f, .058f} * (1 + .22f * n + .12f * f);
                col = lerp(col, {.42f, .34f, .27f}, saturate(dirt * (.8f * smoothstep(.02f, .35f, n + .2f * f) * smoothstep(1.f, .2f, h))));
                col = lerp(col, {.075f, .072f, .035f}, saturate(dirt * .7f * smoothstep(.28f, 0, h + .3f * n)));
                return Vec4{col, luminance(col) * 1.5f};
            };
            for (int side = 0; side < 4; ++side) {
                float w = side % 2 ? W : L, d = side % 2 ? L : W;
                // Battered walls under a rolled rim, with a pressed panel moulding.
                std::vector<Vec2> prof{{-.028f, 0}, {-.012f, H * .74f}, {-.012f, H * .78f}, {.012f, H * .80f}, {.014f, H * .97f}, {.004f, H}, {-.030f, H}, {-.034f, H * .84f}};
                t.turn(side * kHalfPi).add(sheet(40, 35, terracotta, pPot,
                                                 [&](float u, float v) {
                                                     float q = v * (prof.size() - 1);
                                                     int i = std::min(int(q), int(prof.size()) - 2);
                                                     Vec2 o = prof[i] + (prof[i + 1] - prof[i]) * (q - i);
                                                     float x = lerpf(1, -1, u), z = o.y, half = w * .5f + o.x;
                                                     float panel = smoothstep(.028f, .040f, std::min(half - std::abs(x * half) - .03f, std::min(z - .04f, H * .70f - z)));
                                                     return Vec3{x * half, d * .5f + o.x - .007f * saturate(panel) * (z < H * .74f ? 1.f : 0.f), ground + z};
                                                 },
                                                 [&](Vec3 p) { return lime(p + Vec3{side * 3.f, 0, -ground}); }));
            }
            auto b = bed.in(frame);
            b.box({0, 0, ground + H * .82f}, {L - .06f, W - .06f, .02f}, compost);
            b.box({0, 0, ground + .01f}, {L - .08f, W - .08f, .02f}, compost);
            for (float x : {-1.f, 1.f}) for (float y : {-1.f, 1.f}) b.box({x * (L * .5f - .11f), y * (W * .5f - .07f), paveZ + .008f}, {.07f, .07f, .034f}, terracotta, .008f);
            int stems = int(250 * alive);
            for (int i = 0; i < stems; ++i) {
                Rng r(seed.child("plant", index * 1000 + i));
                float x = r.range(-.5f, .5f) * (L - .10f), y = r.range(-.5f, .5f) * (W - .09f), yaw = r.range(0, kTwoPi), size = r.range(.75f, 1.3f), pick = r.uniform(), tone = r.range(.72f, 1.25f);
                float clump = fbm(key + Vec3{x * 5, y * 5, 1}, 2);
                bool flower = pick < .30f, spill = std::abs(y) > W * .30f;
                float lean = (spill ? .75f : .22f) * (y > 0 ? -1.f : 1.f) * r.range(.5f, 1.2f), sway = x / L * r.range(.2f, .8f);
                int kind = !flower ? r.range_int(0, 2) : r.chance(.42f * bloom) ? 4 : 3;
                float base = ground + H * .82f + (flower ? .06f : .015f) + (spill ? 0.f : .13f * saturate(.6f + clump) * r.uniform());
                InstanceState st;
                st.tint_scale = Vec3(kind == 4 ? 1.f : tone);
                st.scorch = env.burn_severity;
                sprigs[kind].add(frame * Mat4::translation({x, y, base}) * Mat4::rotation_x(lean) * Mat4::rotation_y(sway) * Mat4::rotation_z(yaw) * Mat4::scale(size * (1 + .3f * clump)), st);
            }
            ++index;
        }
        asset.meshes.push_back(std::move(clay));
        for (auto& g : sprigs) place(std::move(g));
    }

    void settings(const std::array<Vec3, 4>& tables) {
        Kit k{mesh("Tableware"), pWare};
        float z = paveZ + .737f;
        auto cup = [&](Vec3 p, float yaw) {
            auto c = k.at(p).turn(yaw);
            c.drum({0, 0, 0}, .042f, .072f, .010f, china, 32);
            c.drum({0, 0, .009f}, .024f, .041f, .055f, china, 28);
            c.drum({0, 0, .064f}, .036f, .036f, .0012f, coffee, 24);
            c.pipe({{.034f, 0, .052f}, {.060f, 0, .050f}, {.058f, 0, .026f}, {.030f, 0, .024f}}, .0036f, china, .015f, 8);
            c.rod({-.05f, -.045f, .013f}, {-.02f, .062f, .013f}, .0022f, steel, 6);
        };
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("setting", i));
            Vec3 t = tables[i] + Z * z;
            float a = r.range(0, kTwoPi);
            if (i != 2) cup(t + polar(a, .20f), a + 1);
            if (i % 2 == 0) cup(t + polar(a + 2.7f, .21f), a + 4);
            // Menu tent.
            auto m = k.at(t + polar(a + 1.35f, .09f)).turn(a);
            for (float s : {-1.f, 1.f}) {
                auto leafCard = m.in(Mat4::translation({0, s * .024f, .072f}) * Mat4::rotation_x(s * .32f));
                leafCard.box({}, {.10f, .0016f, .148f}, china);
                leafCard.box({0, s * .0012f, .040f}, {.07f, .0012f, .018f}, print);
                for (int l = 0; l < 4; ++l) leafCard.box({-.006f * (l % 2), s * .0012f, .012f - l * .019f}, {.066f - .012f * (l % 2), .0012f, .0045f}, print);
            }
            // Bud vase with a cutting from the planters.
            auto v = k.at(t + polar(a + 4.3f, .07f));
            v.drum({0, 0, 0}, .027f, .017f, .075f, china, 20);
            for (int j = 0; j < 7; ++j) v.in(Mat4::translation({0, 0, .07f}) * Mat4::rotation_z(j * .9f) * Mat4::rotation_x(.9f - .1f * j)).add(blade(.075f, .024f, leaf));
            v.drum({0, 0, .115f}, .012f, .021f, .016f, petal, 12);
            if (i == 1 || i == 2) {
                Vec3 g = t + polar(a + 5.4f, .24f);
                k.at(g).ring({0, 0, 0}, .029f, .031f, .11f, glass, 24);
                k.at(g).drum({0, 0, 0}, .030f, .030f, .006f, glass, 24);
            }
            if (i == 2) {
                auto n = k.at(t + polar(a + .2f, .20f)).turn(a + .7f);
                n.box({0, 0, .006f}, {.20f, .14f, .012f}, china, .004f);
                n.box({0, .035f, .0125f}, {.17f, .022f, .001f}, print);
                for (int l = 0; l < 5; ++l) n.box({l % 2 ? -.045f : .045f, .008f - l * .012f, .0125f}, {.078f, .005f, .001f}, print);
            }
        }
    }

    void furnish() {
        std::array<Vec3, 4> at{Vec3{-2.28f, .42f, 0}, {-.80f, -.88f, 0}, {.84f, .42f, 0}, {2.18f, -.72f, 0}};
        auto tables = repeat(table()), chairs = repeat(chair());
        std::array<int, 4> seats{3, 2, 3, 2};
        std::array<float, 4> start{.55f, 2.75f, -.35f, .95f};
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("table", i));
            float yaw = r.range(0, 1.5f);
            tables.add(Mat4::translation(at[i] + Z * paveZ) * Mat4::rotation_z(yaw));
            for (int s = 0; s < seats[i]; ++s) {
                float a = start[i] + kTwoPi * s / seats[i] + r.range(-.16f, .16f), reach = r.range(.50f, .66f), turn = r.range(-.28f, .28f), tone = r.range(.88f, 1.12f);
                Vec3 p = at[i] + polar(a, reach);
                InstanceState st;
                st.tint_scale = Vec3(tone);
                Mat4 pose = Mat4::translation(p + Z * paveZ) * Mat4::rotation_z(a + kHalfPi + turn);
                bool toppled = r.chance(.8f * env.wind_damage);
                if (toppled) pose = Mat4::translation(p + polar(a, .3f) + Z * (paveZ + .20f)) * Mat4::rotation_z(a + kHalfPi + turn) * Mat4::rotation_x(1.5f);
                chairs.add(pose, st);
            }
        }
        place(std::move(tables));
        place(std::move(chairs));
        settings(at);
        umbrella({-1.62f, -.22f, 0}, 2.45f, .23f, 0);
        umbrella({1.55f, -.12f, 0}, 2.05f, .19f, 1);
    }

    void setting() {
        CutoutVolume grade;
        grade.half_extents = {hx + .4f, hy + .4f, 1};
        grade.blend_width = 2.5f;
        grade.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(grade);
        auto& t = asset.terrain_hint;
        t.patch_radius = 22;
        t.slope_deg = .4f;
        t.relief_amplitude = .10f;
        t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
        t.scatter_grass = false;
        t.preferred_camera_dist = 10;
        t.preferred_target_z = 1.0f;
        asset.estimated_mass_kg = 4 * hx * hy * .068 * 2200 + 4 * 28 + 10 * 6.5 + 2 * 62 + 4 * 95 + 9 * 14;
    }

    void build() {
        paving();
        furnish();
        barrier();
        planters();
        setting();
        finish(0);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "outdoor_cafe_patio_set";
    out.category = "structure.urban";
    out.meshes.reserve(64);
    Patio{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("outdoor_cafe_patio_set", "structure.urban",
                    "Sidewalk cafe on herringbone pavers with bistro tables, tilted umbrellas, screens and planters",
                    generate_asset)
