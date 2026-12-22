#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Points = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Vec3 polar(float a, float r, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

// A mesh, a semantic part and a local frame to build in.
struct Pen {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Pen as(PartId id) const { return {mesh, id, xf}; }
    Pen to(const Mat4& t) const { return {mesh, part, xf * t}; }
    Pen off(float x, float y, float z) const { return to(at(x, y, z)); }
    // Elevation frame: +X along the wall, +Y outward at heading a, +Z up.
    Pen facing(float a, Vec3 origin) const {
        Vec3 n = polar(a, 1);
        return to(Mat4::from_basis(cross(n, Z), n, Z, origin));
    }
    void add(const Mesh& m, const Mat4& t = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, m, xf * t, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(c), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10, float r1 = -1) const {
        auto f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r1 < 0 ? r : r1, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Tube through a list of points with ball joints at the corners.
    void bend(const Points& path, float r, MaterialId id, int n = 10) const {
        for (size_t i = 0; i + 1 < path.size(); i++) {
            rod(path[i], path[i + 1], r, id, n);
            if (i) to(Mat4::translation(path[i])).lathe({{0, -r}, {r * .7f, -r * .7f}, {r, 0}, {r * .7f, r * .7f}, {0, r}}, id, n);
        }
    }
    void drum(float r0, float r1, float z0, float z1, MaterialId id, int n = 32, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, z1 - z0, n, 1, id, part), at(0, 0, z0), tint);
    }
    void ring(float r, float gauge, float z0, float z1, MaterialId id, int n = 48) const {
        add(geom_ops::make_hollow_cylinder(r - gauge, r, z1 - z0, n, 1, id, part), at(0, 0, z0));
    }
    static Mat4 along(Vec3 a, Vec3 b, Vec3 up = Z) {
        Vec3 u = normalize(b - a);
        if (std::abs(dot(u, up)) > .97f) up = std::abs(u.x) < .7f ? X : Y;
        Vec3 v = normalize(cross(up, u));
        return Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f);
    }
    // Rectangular bar from a to b, w across and h along the up vector.
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId id, Vec3 up = Z, float bevel = 0) const {
        add(geom_ops::make_beveled_box({length(b - a) * .5f, w * .5f, h * .5f}, bevel, id, part),
            along(a, b, up));
    }
    // Solid of revolution. The section runs from the bottom, out and up to
    // the top. A repeated point starts a new smoothing group.
    void lathe(const Outline& section, MaterialId id, int n = 32, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (size_t j = 0; j < section.size(); j++) {
            bool crease = j && length(section[j] - section[j - 1]) < 1e-6f;
            for (int i = 0; i < n; i++) {
                m.positions.push_back(polar(kTwoPi * i / n, section[j].x, section[j].y));
                if (!j || crease) continue;
                uint32_t c = j * n + i, d = j * n + (i + 1) % n, a = c - n, b = d - n;
                if (section[j - 1].x > 0) m.indices.insert(m.indices.end(), {a, b, d});
                if (section[j].x > 0) m.indices.insert(m.indices.end(), {a, d, c});
            }
        }
        add(m, {}, tint);
    }
    // Prism over a counterclockwise star-shaped section, z from 0 to h.
    void extrude(const Outline& o, float h, MaterialId id, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        Vec2 mid;
        for (Vec2 p : o) mid = mid + p / float(o.size());
        auto tri = [&](Vec3 a, Vec3 b, Vec3 c) {
            for (Vec3 p : {a, b, c}) {
                m.indices.push_back(m.positions.size());
                m.positions.push_back(p);
            }
        };
        for (size_t i = 0; i < o.size(); i++) {
            Vec2 a = o[i], b = o[(i + 1) % o.size()];
            Vec3 p{a.x, a.y, 0}, q{b.x, b.y, 0}, top = Z * h;
            tri({mid.x, mid.y, h}, p + top, q + top);
            tri({mid.x, mid.y, 0}, q, p);
            tri(p, q, q + top);
            tri(p, q + top, p + top);
        }
        add(m, {}, tint);
    }
    // Face a, b, c, d counterclockwise seen from its front.
    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, MaterialId id, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        m.positions = {a, b, c, d};
        float w = length(b - a), h = length(d - a);
        m.uvs = {{0, 0}, {w, 0}, {w, h}, {0, h}};
        m.indices = {0, 1, 2, 0, 2, 3};
        add(m, {}, tint);
    }
    // Parametric sheet, front side toward dP/du x dP/dv.
    template <class F> void sheet(int nu, int nv, MaterialId id, F point) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (int j = 0; j <= nv; j++)
            for (int i = 0; i <= nu; i++) {
                float u = float(i) / nu, v = float(j) / nv;
                SurfaceAttrs a;
                m.positions.push_back(point(u, v, a));
                m.attrs.push_back(a);
                m.uvs.push_back({u, v});
                if (i == nu || j == nv) continue;
                uint32_t k = j * (nu + 1) + i, b = k + nu + 1;
                m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
            }
        geom_ops::compute_tangents(m);
        add(m);
    }
};

struct Kit {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.65f * env.weathering + .35f * env.age);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 37;
    std::deque<Mesh> shop{};
    std::deque<CurveSet> loom{};
    std::vector<InstanceGroup> groups{};

    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump = .05f,
                      float metal = 0) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_strength = bump;
        if (metal > .5f) m.weathering_tint = {.15f, .082f, .042f};
        else {
            m.anisotropy = 0;
            m.coat_roughness = .5f; // Damp pores never form a glossy film
            m.weathering_tint = lerp(rgb * .5f, Vec3{.12f, .1f, .075f}, .6f);
        }
        return asset.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough = .46f) {
        auto m = asset.custom_materials.get(finish(name, B::StandingSeamSteel, rgb, nir, rough, D::LimeMortar, .003f));
        m.bump_scale = 400; // Fine orange peel, without the streaks of bare rolled metal
        return asset.custom_materials.set_material(m);
    }
    // Pigment under a clear glossy layer: cell glass, enamel, lens coatings.
    MaterialId glazed(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, B::DefaultNeutral, rgb, nir, rough, D::None, 0));
        m.coat_weight = .85f;
        m.coat_roughness = .06f;
        m.moisture_darkening = .05f;
        return asset.custom_materials.set_material(m);
    }

    Pen group(const char* name, PartId part, const Mat4& xf = {}) {
        auto& m = shop.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part, xf};
    }
    CurveSet& wires(const char* name, PartId part, MaterialId id, bool round = true) {
        auto& c = loom.emplace_back();
        c.name = name;
        c.part = part;
        c.material = id;
        c.type = round ? CurveSet::CurveType::RoundBSpline : CurveSet::CurveType::FlatLinear;
        return c;
    }
    // Repeated end knots carry the spline exactly onto its terminals.
    static void cable(CurveSet& c, float r, Points p) {
        Vec3 a = p.front(), b = p.back();
        p.insert(p.begin(), a);
        p.push_back(b);
        c.add_strand(p, std::vector<float>(p.size(), r));
    }
    size_t repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        groups.push_back(std::move(g));
        return groups.size() - 1;
    }

    size_t bolt = 0;
    void makeBolt(PartId part, MaterialId id) {
        Prototype p;
        p.name = "Hex bolt and washer";
        Pen a{p.meshes.emplace_back(), part};
        a.drum(.024f, .024f, -.004f, .004f, id, 12);
        a.drum(.017f, .017f, .004f, .02f, id, 6);
        a.drum(.01f, .01f, .02f, .032f, id, 8);
        bolt = repeat(std::move(p));
    }
    void bolted(Vec3 p, Vec3 n, float size = 1) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        Rng r(seed.child("bolt", groups[bolt].count()));
        if (r.chance(.6f * wear * wear)) st.material_override = mat_id(B::RustedSteel);
        groups[bolt].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), st);
    }

    // Glass-front photovoltaic module, face toward +Z, centred on the frame.
    void module(Pen p, float w, float h, int cols, int rows, MaterialId cell, MaterialId back, MaterialId frame,
                MaterialId bus) {
        constexpr float rim = .022f, deep = .035f;
        p.box({0, 0, -.008f}, {w - rim, h - rim, .008f}, back);
        for (float s : sides) {
            p.box({s * (w - rim) * .5f, 0, -deep * .5f}, {rim, h, deep}, frame, .0015f);
            p.box({0, s * (h - rim) * .5f, -deep * .5f}, {w - 2 * rim, rim, deep}, frame, .0015f);
        }
        float px = (w - 2 * rim - .016f) / cols, py = (h - 2 * rim - .016f) / rows;
        float chamfer = .09f * std::min(px, py);
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < cols; i++) {
                Vec3 c{(i + .5f - .5f * cols) * px, (j + .5f - .5f * rows) * py, -.0032f};
                float x = px * .5f - .0016f, y = py * .5f - .0016f, k = chamfer;
                Rng r(seed.child("cell", j * 64 + i));
                float tint = r.range(-.5f, .5f);
                p.quad(c + Vec3{-x, -y + k, 0}, c + Vec3{x, -y + k, 0}, c + Vec3{x, y - k, 0},
                       c + Vec3{-x, y - k, 0}, cell, tint);
                p.quad(c + Vec3{-x + k, -y, 0}, c + Vec3{x - k, -y, 0}, c + Vec3{x, -y + k, 0},
                       c + Vec3{-x, -y + k, 0}, cell, tint);
                p.quad(c + Vec3{-x, y - k, 0}, c + Vec3{x, y - k, 0}, c + Vec3{x - k, y, 0},
                       c + Vec3{-x + k, y, 0}, cell, tint);
            }
        for (int i = 0; i < cols; i++)
            for (float t : {-.27f, 0.f, .27f}) {
                float x = (i + .5f + t - .5f * cols) * px, y = h * .5f - rim - .01f;
                p.quad({x - .0011f, -y, -.0026f}, {x + .0011f, -y, -.0026f}, {x + .0011f, y, -.0026f},
                       {x - .0011f, y, -.0026f}, bus);
            }
        p.box({0, h * .36f, -.026f}, {.12f, .09f, .026f}, mat_id(B::DarkInterior), .004f);
    }
    // Frame with +Z tilted from vertical by `tilt` toward heading `a`, +X level.
    static Mat4 aimed(Vec3 c, float a, float tilt) {
        Vec3 n = polar(a, std::sin(tilt), std::cos(tilt)), x = normalize(cross(Z, n));
        return Mat4::from_basis(x, cross(n, x), n, c);
    }

    // Broken stone and rough grass where surfacing meets the native ground.
    std::array<size_t, 4> stones{};
    void makeStones(PartId rock, MaterialId a, MaterialId b) {
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = rock;
            o.material = i % 2 ? a : b;
            o.fracture_strength = .5f;
            auto rounded = geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o);
            // Split the shared vertices so crusher faces stay flat.
            auto& m = p.meshes.emplace_back();
            m.default_material = o.material;
            m.default_part = rock;
            for (uint32_t v : rounded.indices) {
                m.indices.push_back(m.positions.size());
                m.positions.push_back(rounded.positions[v]);
            }
            stones[i] = repeat(std::move(p));
        }
    }
    void stone(Rng& r, Vec3 p, float lo, float hi) {
        float s = lo + (hi - lo) * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
        float flat = r.range(.45f, .8f), tone = r.range(.6f, 1.12f);
        int kind = r.range_int(0, 3);
        InstanceState st;
        st.tint_scale = Vec3(tone);
        st.nir_scale = tone;
        groups[stones[kind]].add(Mat4::translation(p + Z * (s * .2f)) * Mat4::rotation_z(yaw) *
                                     Mat4::scale({s, s * .8f, s * flat}),
                                 st);
    }

    std::array<size_t, 4> tufts{};
    void makeTufts(PartId grass, float dryness = .22f) {
        float straw =
            saturate(dryness + .5f * std::abs(env.season - .4f) - .2f * env.moisture + .6f * env.burn_severity);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Unmown grass tuft";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto& c : p.curves) c.part = grass;
            for (int j = 0; j < 80; j++) {
                Rng r(seed.child("tuft", i).child(j));
                Vec2 d = r.disk();
                float h = r.range(.05f, .19f), w = r.range(.0013f, .003f), tint = r.range(-.8f, .8f);
                bool dead = r.chance(straw);
                Vec3 root{d.x * .12f, d.y * .12f, -.02f}, bow{d.x * .4f * h, d.y * .4f * h, 0};
                p.curves[dead].add_strand({root, root + bow * .3f + Z * (h * .6f), root + bow * 1.5f + Z * h},
                                          {w, w * .75f, .0002f}, tint);
            }
            std::erase_if(p.curves, [](auto& c) { return c.empty(); });
            tufts[i] = repeat(std::move(p));
        }
    }
    void tuft(Rng& r, Vec3 p, float scale = 1) {
        float s = scale * r.range(.55f, 1.35f) * (1 - .7f * env.burn_severity), yaw = r.uniform() * kTwoPi;
        int kind = r.range_int(0, 3);
        groups[tufts[kind]].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(s));
    }

    // Joint-bounded blocks. Many planar cuts and little ridge noise keep the
    // faces flat and the arrises sharp.
    std::array<size_t, 5> rocks{};
    void makeRocks(PartId part, MaterialId id, int detail = 4) {
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Angular boulder";
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = 15 + 2 * i;
            o.fracture_strength = .52f;
            o.ridge_strength = .035f;
            o.micro_roughness = .018f;
            o.flatten_bottom = .1f;
            o.material = id;
            o.part = part;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("boulder", i), Vec3(1), o));
            rocks[i] = repeat(std::move(p));
        }
    }
    void rock(Rng& r, Vec3 p, Vec3 size, float tip = .35f) {
        Vec3 axis = r.unit_sphere();
        float yaw = r.uniform() * kTwoPi, roll = r.range(-tip, tip), tone = r.range(.72f, 1.1f);
        float warm = r.range(-.05f, .05f);
        int kind = r.range_int(0, 4);
        InstanceState st;
        st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
        st.nir_scale = tone;
        groups[rocks[kind]].add(
            Mat4::translation(p) * Mat4::rotation_axis(axis, roll) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
    }

    // Settled snow on a level rectangle, thinning toward its edges.
    void drift(Pen p, Vec3 c, Vec2 size, MaterialId snow) {
        float deep = .3f * env.snow_load * std::min(.6f, std::min(size.x, size.y));
        if (deep < .004f) return;
        p.sheet(16, 16, snow, [&](float u, float v, SurfaceAttrs&) {
            float s = 2 * u - 1, t = 2 * v - 1;
            float dome = std::sqrt(std::max(0.f, (1 - std::pow(std::abs(s), 5.f)) * (1 - std::pow(std::abs(t), 5.f))));
            Vec3 q = c + Vec3{s * size.x * .5f, t * size.y * .5f, 0};
            q.z += deep * dome * (1 + .3f * gradient_noise(phase + q * 4));
            return q;
        });
    }
    MaterialId snowpack() {
        return finish("settled_snow", B::DefaultNeutral, {.82f, .86f, .92f}, .75f, .86f, D::SnowSparkle, .12f);
    }

    void ship() {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& c : loom)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
        // Splash from the ground and run-off below ledges soil the lowest and
        // the most sheltered faces first.
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.attrs.size(); i++) {
                auto& a = m.attrs[i];
                float z = m.positions[i].z, wall = 1 - std::abs(m.normals[i].z);
                a.wear = saturate(a.wear + wear * (.42f * smoothstep(.55f, 0, z) + .2f * (1 - a.ao)));
                a.drip_factor = saturate(.34f * wall * wear);
                a.moisture = saturate(a.moisture + .35f * env.moisture * smoothstep(.4f, 0, z));
            }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct GaugeStation : Kit {
    float wellR = clampf(params.get_float("well_diameter", 1.22f), .9f, 1.8f) * .5f;
    float stage = clampf(params.get_float("stage", .38f), .1f, 1.1f); // Water depth over the bed
    float bed = -clampf(params.get_float("bank_height", 2.1f), 1.5f, 3.2f);
    float water = bed + stage;
    float sill = .95f;                   // Gage house floor above the bank top
    float thalweg = 3.7f, halfBed = 2.1f; // Creek centreline and half width, running along X
    float run = 2.3f;                    // Horizontal length of each bank slope
    Vec3 well{0, .55f, 0};
    float sunward = deg_to_rad(118);

    PartId pipe = asset.register_part("Corrugated stilling well", "structure.stilling_well");
    PartId house = asset.register_part("Instrument gage house", "building.wall");
    PartId roof = asset.register_part("Gage house roof", "building.roof");
    PartId door = asset.register_part("Gage house door", "building.door");
    PartId stair = asset.register_part("Access platform", "building.stair");
    PartId intake = asset.register_part("Intake pipes", "structure.pipe");
    PartId staff = asset.register_part("Enameled staff gauge", "instrument.staff_gauge");
    PartId solar = asset.register_part("Photovoltaic supply", "solar.panel");
    PartId radio = asset.register_part("Yagi telemetry antenna", "infrastructure.antenna");
    PartId wiring = asset.register_part("Conduit and cabling", "infrastructure.conduit");
    PartId armor = asset.register_part("Riprap revetment", "geology.boulder");
    PartId cobble = asset.register_part("Streambed cobble", "geology.cobble");
    PartId creek = asset.register_part("Creek water", "water.stream");
    PartId weeds = asset.register_part("Bank grass", "vegetation.grass");
    PartId sedge = asset.register_part("Waterline sedge", "vegetation.sedge");

    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .52f + .1f * wear,
                             D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId white = paint("gage_house_white", {.62f, .62f, .585f}, .66f, .47f);
    MaterialId trim = paint("flashing_white", {.55f, .555f, .53f}, .6f, .5f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .7f, D::None);
    MaterialId enamel = glazed("vitreous_enamel", {.68f, .69f, .66f}, .72f, .22f);
    MaterialId tick = glazed("enamel_black", {.012f, .012f, .014f}, .02f, .24f);
    MaterialId cell = glazed("solar_panel", {.0062f, .0075f, .0125f}, .03f, .2f);
    MaterialId bus = finish("cell_busbar", B::GalvanizedSteel, {.2f, .2f, .2f}, .2f, .45f, D::None, 0, .6f);
    MaterialId alloy = finish("extruded_aluminum", B::GalvanizedSteel, {.46f, .475f, .48f}, .46f, .45f,
                              D::CorrugatedMetal, .03f, .78f);
    MaterialId timber = finish("treated_plank", B::WeatheredTimber, {.17f, .13f, .09f}, .28f, .84f, D::WoodGrain, .2f);
    MaterialId stoneFace = finish("quarried_riprap", B::SierraGranite, {.205f, .196f, .18f}, .235f, .82f,
                                  D::GraniteMineral, .3f);
    MaterialId wet = finish("wetted_cobble", B::SierraGranite, {.085f, .078f, .064f}, .09f, .5f, D::GraniteMineral, .2f);
    MaterialId sign = paint("placard_green", {.035f, .13f, .07f}, .3f);
    MaterialId snow = snowpack();

    // The hint carries no slope or relief, so this matches the rendered bank.
    float bank(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, asset.terrain_hint, asset.cutouts, seed);
    }
    float bank(float y) const { return bank(0, y); }

    bool clear(float x, float y, float s) const {
        bool inWell = length(Vec2{x - well.x, y - well.y}) < wellR + s * .6f;
        bool steps = x > W * .5f - .1f && x < W * .5f + 1.25f && y < well.y - .55f;
        return !inWell && !steps;
    }

    // --- Well ---------------------------------------------------------------
    void stillingWell() {
        auto p = group("Corrugated steel stilling well", pipe, at(well.x, well.y, 0));
        float lo = bed - .55f, hi = sill - .06f;
        // 68 x 13 mm annular corrugations, sampled six times per wave.
        constexpr float pitch = .0677f, depth = .0065f;
        int rows = int((hi - lo) / pitch * 6);
        p.sheet(84, rows, zinc, [&](float u, float v, SurfaceAttrs& a) {
            float z = lerpf(lo, hi, v), phi = kTwoPi * u;
            float r = wellR + depth * std::sin(kTwoPi * z / pitch);
            Vec3 q = polar(phi, r, z);
            Vec3 w{std::cos(phi), std::sin(phi), z};
            // Flood rings, silt and white rust sit at old high-water lines.
            float line = smoothstep(.75f, .0f, z - water + .22f * fbm(phase + w * 2.1f, 3));
            a.color_jitter = clampf(.6f * fbm(phase + w * 3, 3) - .75f * line, -1, 1);
            a.wear = saturate(.72f * wear * line + .2f * fbm(phase + w * 1.4f, 3));
            a.moisture = saturate(1.3f * smoothstep(.16f, 0, z - water));
            return q;
        });
        // Split couplers clamp the pipe lengths; the seam faces the bank.
        for (float z : {hi - .16f, water + .85f}) {
            p.ring(wellR + .017f, .0035f, z - .13f, z + .13f, zinc, 72);
            for (float t : {-.075f, .075f}) {
                p.ring(wellR + .024f, .008f, z + t - .012f, z + t + .012f, bright, 72);
                Vec3 q = polar(2.5f, wellR + .04f, z + t);
                p.to(Mat4::translation(q) * Mat4::rotation_z(2.5f)).box({}, {.05f, .11f, .036f}, zinc, .004f);
                bolted(p.xf.transform_point(q + cross(Z, polar(2.5f, 1)) * .055f), cross(Z, polar(2.5f, 1)), .55f);
            }
        }
        // Clean-out hatch just over the usual waterline, stream side.
        auto h = p.facing(2.05f, {0, 0, water + .55f});
        h.box({0, wellR + .012f, 0}, {.5f, .05f, .5f}, zinc, .006f);
        h.box({0, wellR + .042f, 0}, {.43f, .012f, .43f}, zinc, .004f);
        for (float s : sides)
            for (float t : {-.19f, 0.f, .19f}) bolted(h.xf.transform_point({s * .19f, wellR + .049f, t}), h.xf.transform_vector(Y), .6f);
        h.rod({-.05f, wellR + .08f, 0}, {.05f, wellR + .08f, 0}, .008f, bright, 8);
        for (float s : sides) h.rod({s * .05f, wellR + .045f, 0}, {s * .05f, wellR + .08f, 0}, .008f, bright, 8);

        // Two intakes at different depths, with flush valves above the bank toe.
        auto q = group("Intake pipes", intake, p.xf);
        float dx[] = {-.3f, .27f}, dz[] = {.12f, .34f};
        for (int i = 0; i < 2; i++) {
            float y0 = std::sqrt(wellR * wellR - dx[i] * dx[i]) - .05f, y1 = 2.05f + .32f * i;
            float z = bed + dz[i];
            q.rod({dx[i], y0, z + .05f}, {dx[i], y1, z}, .043f, zinc, 20);
            q.rod({dx[i], y0 + .03f, z + .05f}, {dx[i], y0 + .09f, z + .05f}, .075f, zinc, 24);
            q.rod({dx[i], y1 - .3f, z + .008f}, {dx[i], y1 - .22f, z + .006f}, .056f, rust, 8);
            auto s = q.to(Mat4::translation({dx[i], y1, z}) * Mat4::rotation_x(-kHalfPi));
            for (int k = 0; k < 9; k++) s.ring(.052f, .012f, .03f * k, .03f * k + .012f, bright, 24);
            for (int k = 0; k < 6; k++) s.rod(polar(k * kPi / 3, .046f, 0), polar(k * kPi / 3, .046f, .26f), .005f, bright, 6);
            q.bar({dx[i], y1 - .1f, z}, {dx[i], y1 - .1f, bed - .4f}, .05f, .05f, rust);
        }
    }

    // --- Gage house ----------------------------------------------------------
    static constexpr float W = 1.62f, L = 1.42f, tall = 2.05f, pitchRise = .34f;
    void gageHouse() {
        auto p = group("Welded steel gage house", house, at(well.x, well.y, sill));
        // Angle ring and gussets carry the box on the pipe.
        p.ring(wellR + .09f, .09f, -.1f, -.06f, zinc, 64);
        for (int i = 0; i < 8; i++) {
            float a = (i + .5f) * kPi / 4;
            auto g = p.facing(a, {0, 0, -.1f});
            g.to(Mat4::translation({-.005f, wellR, 0}) * Mat4::from_basis(Y, Z, X, {})).extrude({{0, 0}, {0, -.2f}, {.085f, 0}}, .01f, zinc);
            bolted(p.xf.transform_point(polar(a + .2f, wellR + .055f, -.1f)), -Z, .6f);
        }
        for (float s : sides) {
            p.box({s * (W * .5f - .05f), 0, -.03f}, {.08f, L, .06f}, zinc, .004f);
            p.box({0, s * (L * .5f - .05f), -.03f}, {W, .08f, .06f}, zinc, .004f);
        }
        p.box({0, 0, tall * .5f}, {W, L, tall}, white, .012f);
        // Folded seams and rivet lines stand proud of the 14 gauge sheet.
        for (float s : sides) {
            for (float x : {-W / 6, W / 6}) p.box({x, s * (L * .5f + .006f), tall * .5f}, {.02f, .014f, tall - .04f}, white, .003f);
            for (float t : sides) {
                p.box({s * (W * .5f + .002f), t * (L * .5f - .02f), tall * .5f}, {.01f, .06f, tall}, trim, .002f);
                p.box({s * (W * .5f - .02f), t * (L * .5f + .002f), tall * .5f}, {.06f, .01f, tall}, trim, .002f);
            }
            p.box({0, s * (L * .5f + .006f), .05f}, {W + .02f, .014f, .1f}, trim, .003f);
            // Louvred vents high on the stream and bank walls.
            auto v = p.facing(s * kHalfPi, {0, 0, 1.68f});
            v.box({0, L * .5f + .004f, 0}, {.4f, .01f, .3f}, black);
            for (int k = 0; k < 9; k++)
                v.to(Mat4::translation({0, L * .5f + .016f, -.13f + .0325f * k}) * Mat4::rotation_x(-.75f)).box({}, {.4f, .038f, .003f}, trim);
            for (float t : sides) {
                v.box({t * .21f, L * .5f + .016f, 0}, {.024f, .034f, .34f}, trim, .003f);
                v.box({0, L * .5f + .016f, t * .16f}, {.42f, .034f, .024f}, trim, .003f);
            }
        }
        // Station placard on the stream face, readable from a boat.
        auto c = p.facing(kHalfPi, {.46f, 0, 1.05f});
        c.box({0, L * .5f + .006f, 0}, {.34f, .005f, .24f}, sign, .001f);
        for (float z : {.07f, .02f, -.03f, -.075f}) c.box({0, L * .5f + .0095f, z}, {z > .06f ? .27f : .22f, .002f, z > .06f ? .028f : .01f}, enamel);

        // Gabled roof, ridge along X, with overhang, hemmed drip edge and cap.
        auto r = group("Pitched steel roof", roof, p.xf);
        float ox = W * .5f + .14f, oy = L * .5f + .17f, slope = std::atan2(pitchRise, L * .5f);
        for (float s : sides) {
            Outline tri{{-L * .5f, 0}, {L * .5f, 0}, {0, pitchRise}};
            r.to(Mat4::from_basis(Y, Z, X, {s > 0 ? W * .5f - .006f : -W * .5f, 0, tall})).extrude(tri, .006f, white);
            Vec3 ridge{0, 0, tall + pitchRise + .012f}, eave{0, s * oy, tall + pitchRise + .012f - oy * std::tan(slope)};
            Vec3 d = normalize(eave - ridge), n = normalize(cross(X, d) * -s);
            if (n.z < 0) n = n * -1.f;
            float run2 = length(eave - ridge);
            auto f = r.to(Mat4::from_basis(d, cross(n, d), n, ridge));
            f.box({run2 * .5f, 0, 0}, {run2, 2 * ox, .014f}, white, .003f);
            for (int k = 0; k <= 4; k++) f.box({run2 * .5f, (k - 2) * (ox - .012f) * .5f, .02f}, {run2, .012f, .03f}, trim, .002f);
            f.box({run2 - .002f, 0, -.012f}, {.008f, 2 * ox, .045f}, trim, .002f);
            drift(f, {run2 * .5f, 0, .01f}, {run2, 2 * ox}, snow);
        }
        r.rod({-ox - .01f, 0, tall + pitchRise + .014f}, {ox + .01f, 0, tall + pitchRise + .014f}, .042f, trim, 14);

        // Outward door on the downstream wall, padlocked over a hasp.
        auto d = group("Padlocked door", door, p.facing(0, {0, 0, 0}).xf);
        float f = W * .5f;
        d.box({0, f + .008f, .99f}, {.86f, .018f, 1.78f}, trim, .004f);
        d.box({0, f + .022f, .99f}, {.78f, .024f, 1.7f}, white, .006f);
        for (float z : {.42f, 1.02f, 1.6f}) {
            d.rod({-.4f, f + .03f, z - .055f}, {-.4f, f + .03f, z + .055f}, .011f, bright, 12);
            d.box({-.35f, f + .037f, z}, {.1f, .006f, .09f}, zinc, .001f);
        }
        d.box({.35f, f + .038f, 1.02f}, {.14f, .008f, .045f}, bright, .002f);
        d.rod({.36f, f + .04f, 1.02f}, {.36f, f + .068f, 1.02f}, .008f, bright, 10);
        d.box({.36f, f + .062f, .975f}, {.05f, .022f, .052f}, tick, .005f);
        d.bend({{.29f, f + .035f, .82f}, {.29f, f + .08f, .82f}, {.29f, f + .08f, .66f}, {.29f, f + .035f, .66f}}, .009f, bright, 10);
        d.box({0, f + .075f, 1.93f}, {.94f, .16f, .012f}, trim, .002f);
        d.box({-.06f, f + .036f, 1.42f}, {.2f, .003f, .14f}, enamel);
        d.box({-.06f, f + .038f, 1.455f}, {.17f, .002f, .03f}, tick);
        for (float z : {1.415f, 1.395f, 1.375f}) d.box({-.06f, f + .038f, z}, {.15f, .002f, .006f}, tick);
    }

    // --- Platform and steps from the bank -------------------------------------
    void access() {
        auto p = group("Access platform", stair, at(well.x, well.y, 0));
        float x0 = W * .5f + .02f, x1 = x0 + 1.12f, y0 = -.72f, y1 = .62f, deck = sill - .02f;
        for (float y : {y0, y1}) {
            p.bar({x0 - .2f, y, deck - .1f}, {x1, y, deck - .1f}, .045f, .1f, zinc);
            p.bar({x1 - .06f, y, deck - .72f}, {x0 + .36f, y, deck - .14f}, .045f, .045f, zinc);
            p.box({x1 - .06f, y, (deck - 1.8f) * .5f - .1f}, {.06f, .06f, deck + 1.6f}, zinc, .003f);
        }
        p.bar({x1, y0, deck - .1f}, {x1, y1, deck - .1f}, .045f, .1f, zinc);
        for (int i = 0; i < 28; i++) p.box({x0 + .02f + i * .04f, (y0 + y1) * .5f, deck - .018f}, {.005f, y1 - y0, .034f}, zinc);
        for (int i = 0; i < 13; i++) p.box({(x0 + x1) * .5f, y0 + .06f + i * .1f, deck - .004f}, {x1 - x0, .006f, .006f}, zinc);
        auto post = [&](Vec3 a) { p.rod(a - Z * .1f, a + Z * 1.05f, .021f, zinc, 10); };
        Points rail{{x0 + .06f, y1, deck}, {x1, y1, deck}, {x1, y0 + .0f, deck}};
        for (Vec3 a : rail) post(a);
        post({x1, (y0 + y1) * .5f, deck});
        for (float h : {.55f, 1.05f}) {
            Points q = rail;
            for (Vec3& a : q) a.z += h;
            p.bend(q, .021f, zinc, 12);
        }
        for (size_t i = 0; i + 1 < rail.size(); i++) p.bar(rail[i] + Z * .05f, rail[i + 1] + Z * .05f, .005f, .1f, zinc);
        // Plank steps descend toward the top of the bank.
        float mid = x0 + .56f;
        for (float s : sides) {
            Vec3 a{mid + s * .43f, y0, deck - .1f}, b{mid + s * .43f, y0 - 1.12f, -.12f};
            p.bar(a, b, .04f, .17f, zinc, X);
            p.rod(a + Z * .1f, a + Z * 1.15f, .021f, zinc, 10);
            Vec3 foot = b + Vec3{0, .12f, .15f};
            p.rod(foot - Z * .1f, foot + Z * 1.0f, .021f, zinc, 10);
            p.rod(a + Z * 1.15f, foot + Z * 1.0f, .021f, zinc, 12);
            p.rod(a + Z * .65f, foot + Z * .5f, .017f, zinc, 10);
        }
        for (int i = 1; i <= 4; i++) {
            float t = i / 5.f;
            p.box({mid, y0 - 1.12f * t + .02f, deck * (1 - t) - .01f}, {.82f, .25f, .042f}, timber, .005f, .3f * (i % 2) - .15f);
        }
        p.box({mid, y0 - 1.4f, -.03f}, {1.1f, .62f, .12f}, mat_id(B::WeatheredConcrete), .015f);
    }

    // --- Staff gauge ---------------------------------------------------------
    // Seven strokes per numeral, drawn as raised enamel. Wall frames run
    // right to left as seen by a reader.
    void numeral(Pen p, int digit, float h) {
        constexpr int strokes[] = {0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f};
        float w = h * .56f, t = h * .17f, y = .0012f;
        const Vec3 at[] = {{0, y, h * .5f}, {-w * .5f, y, h * .25f}, {-w * .5f, y, -h * .25f}, {0, y, -h * .5f},
                           {w * .5f, y, -h * .25f}, {w * .5f, y, h * .25f}, {0, y, 0}};
        for (int i = 0; i < 7; i++)
            if (strokes[digit] >> i & 1) {
                bool flat = i == 0 || i == 3 || i == 6;
                p.box(at[i], flat ? Vec3{w + t, .0012f, t} : Vec3{t, .0012f, h * .5f + t}, tick);
            }
    }
    void staffGauge() {
        float y = 2.55f, x = -1.35f, lo = bed - .02f;
        int plates = std::max(2, int(std::ceil(water + 1.35f - lo)));
        // Elevation frame, face toward the far bank with a slight lean from drift.
        auto p = group("Gauge backing", staff, at(x, y, 0) * Mat4::rotation_y(.012f) * Mat4::rotation_z(-.16f));
        p.box({0, -.075f, lo + plates * .5f - .3f}, {.09f, .09f, plates + .75f}, zinc, .006f);
        p.box({0, -.022f, lo + plates * .5f}, {.17f, .035f, plates + .04f}, timber, .004f);
        p.bar({0, -.1f, lo + plates * .82f}, {0, -1.25f, bank(y - 1.25f) - .15f}, .06f, .06f, zinc);
        auto g = group("Graduated enamel plates", staff, p.xf);
        for (int k = 0; k < plates; k++) {
            float z = lo + k;
            Rng r(seed.child("plate", k));
            float fade = r.range(-.12f, .12f);
            g.box({0, 0, z + .5f}, {.15f, .003f, .996f}, enamel, .0008f, fade);
            for (float s : {.025f, .5f, .975f})
                for (float t : sides) g.rod({t * .062f, 0, z + s}, {t * .062f, .005f, z + s}, .0065f, bright, 8);
            for (int i = 0; i < 50; i++) {
                // Two-centimetre bars, longer at each decimetre and half.
                float w = i % 5 == 0 ? .07f : .042f;
                g.box({.075f - w * .5f, .0018f, z + .01f + i * .02f}, {w, .0014f, .01f}, tick);
            }
            for (int i = 0; i < 10; i++) {
                numeral(g.off(i ? -.045f : -.053f, .0014f, z + .1f * i + .035f), i, .036f);
                if (!i) numeral(g.off(-.02f, .0014f, z + .035f), k + 1, .052f);
            }
        }
    }

    void power() {
        // Mast strapped to the upstream corner of the house.
        float x = -W * .5f - .07f, y = -.34f, top = sill + tall + 1.55f;
        auto p = group("Antenna and panel mast", radio, at(well.x, well.y, 0));
        p.rod({x, y, sill + .25f}, {x, y, top}, .027f, zinc, 16);
        for (float z : {sill + .5f, sill + 1.2f, sill + 1.9f}) {
            p.box({x + .035f, y, z}, {.075f, .1f, .04f}, zinc, .003f);
            for (float s : sides) bolted(p.xf.transform_point({x + .045f, y + s * .05f, z}), Y * s, .4f);
        }
        // Seven-element Yagi, horizontally polarized, aimed at the repeater.
        auto a = p.to(Mat4::translation({x, y, top - .1f}) * Mat4::rotation_z(2.72f));
        a.box({}, {.09f, .08f, .06f}, zinc, .005f);
        a.rod({-.42f, 0, .04f}, {1.05f, 0, .04f}, .0125f, alloy, 14);
        const float boom[] = {-.38f, -.14f, .08f, .29f, .52f, .76f, 1.0f}, span[] = {.42f, .38f, .335f, .325f, .315f, .305f, .29f};
        for (int i = 0; i < 7; i++) {
            a.rod({boom[i], -span[i], .054f}, {boom[i], span[i], .054f}, .0055f, alloy, 8);
            a.box({boom[i], 0, .05f}, {.03f, .034f, .026f}, black, .002f);
        }
        a.box({-.14f, 0, .005f}, {.06f, .07f, .06f}, black, .006f);
        auto s = group("Tilted solar module", solar, p.xf);
        Vec3 c{x, y, sill + tall + .78f};
        c += polar(sunward, .2f);
        auto m = s.to(aimed(c, sunward, .78f + .2f * env.wind_damage));
        for (float t : sides) m.box({t * .2f, 0, -.055f}, {.035f, .6f, .035f}, alloy, .002f);
        m.box({0, 0, -.088f}, {.5f, .05f, .035f}, zinc, .002f);
        module(m, 1.1f, .68f, 9, 4, cell, black, alloy, bus);
        s.bar({x, y, c.z - .34f}, c + polar(sunward, .06f, -.2f), .03f, .03f, zinc);
        s.bar({x, y, c.z}, c - Z * .07f, .04f, .04f, zinc);
        auto& w = wires("Coax and panel leads", wiring, black);
        auto g = [&](Vec3 q) { return p.xf.transform_point(q); };
        cable(w, .006f, {a.xf.transform_point({-.14f, 0, -.02f}), g({x - .06f, y - .02f, top - .32f}), g({x - .034f, y, top - .6f}),
                         g({x - .034f, y, sill + tall}), g({x - .03f, y - .02f, sill + 1.3f}), g({x + .05f, y - .12f, sill + 1.1f}), g({x + .1f, y - .12f, sill + 1.12f})});
        cable(w, .005f, {g(c - Z * .1f), g({x - .02f, y + .05f, c.z - .3f}), g({x, y + .034f, c.z - .7f}), g({x, y + .034f, sill + 1.4f}),
                         g({x + .05f, y + .1f, sill + 1.12f}), g({x + .1f, y + .1f, sill + 1.14f})});
        p.box({x + .055f, y - .12f, sill + 1.12f}, {.05f, .1f, .12f}, zinc, .004f);
        p.box({x + .055f, y + .1f, sill + 1.14f}, {.05f, .08f, .1f}, zinc, .004f);
        // Bubble-gage conduit down the revetment to the orifice in the stream.
        auto q = group("Orifice line conduit", wiring, p.xf);
        q.bend({{-.62f, L * .5f + .03f, sill + .3f}, {-.62f, L * .5f + .03f, sill - .5f}, {-.62f, .98f, .0f},
                {-.62f, 2.0f, bank(2.55f) + .12f}, {-.62f, 3.0f, bed + .1f}}, .024f, zinc, 12);
        q.box({-.62f, L * .5f + .03f, sill + .32f}, {.12f, .06f, .12f}, zinc, .006f);
    }

    // --- Creek and banks -----------------------------------------------------
    void site() {
        asset.terrain_hint.patch_radius = 26;
        asset.terrain_hint.slope_deg = 0;
        asset.terrain_hint.relief_amplitude = 0;
        asset.terrain_hint.ground_material = asset.terrain_hint.accent_material = mat_id(B::MossLichen);
        // The armored reach is straight. Bends carry the creek out of the scene
        // and small slumps scallop both banks between them.
        trough({0, thalweg}, 0, {8, halfBed}, run);
        trough({17, thalweg + 1.9f}, .2f, {11, halfBed * .92f}, run * 1.15f);
        trough({46, thalweg + 11.5f}, .38f, {21, halfBed}, run * 1.2f);
        trough({-17, thalweg + 1.5f}, -.17f, {11, halfBed * 1.06f}, run * 1.1f);
        trough({-46, thalweg + 4.5f}, -.05f, {21, halfBed}, run * 1.2f);
        for (int i = 0; i < 22; i++) {
            Rng q(seed.child("slump", i));
            float x = q.range(-14, 14), out = q.range(.2f, .75f), side = q.chance(.75f) ? 1 : -1;
            if (side < 0 && std::abs(x) < 5.5f) continue;
            float len = q.range(.25f, 1.1f), deep = q.range(.45f, .95f), blend = q.range(.7f, 1.5f);
            trough({x, thalweg + side * (halfBed + out)}, q.range(-.3f, .3f), {len, .2f}, blend, bed * deep);
        }

        // One level sheet; the banks themselves cut the shoreline.
        float reach = 25, edge = halfBed + 5;
        auto w = group("Shallow riffle", creek);
        w.sheet(620, 130, mat_id(B::ShallowWater), [&](float u, float t, SurfaceAttrs&) {
            // Vertices concentrate around the station.
            float s = 2 * u - 1, c = 2 * t - 1;
            float x = reach * s * (.34f + .66f * s * s), y = thalweg + edge * c * (.5f + .5f * c * c) + .0034f * x * x;
            Vec3 q = phase + Vec3{x * 1.7f, y * 4.2f, 0};
            float z = .013f * fbm(q, 4) + .006f * gradient_noise(q * 3.7f) + .003f * gradient_noise(phase + Vec3{x * 6, y * 9, 1});
            return Vec3{x, y, water + z};
        });

        makeRocks(armor, stoneFace);
        auto dry = rocks;
        makeRocks(cobble, wet, 2);
        auto submerged = rocks;
        makeStones(cobble, mat_id(B::GravelRoad), wet);
        makeTufts(weeds, .3f);
        rocks = dry;

        // Hand-placed armor: large keyed toe stones, then rough courses upslope.
        Rng r(seed.child("riprap"));
        for (int row = 0; row < 10; row++) {
            float y0 = thalweg - halfBed + .08f - row * .29f;
            float size = lerpf(.46f, .3f, row / 9.f);
            for (float x = -7.4f - .3f * (row % 2); x < 4.8f; x += size * .98f) {
                float dx = r.range(-.12f, .12f), dy = r.range(-.13f, .13f), s = size * r.range(.68f, 1.24f);
                float sy = s * r.range(.68f, 1), sz = s * r.range(.5f, .78f), sink = r.range(.1f, .3f);
                // The placed section ends raggedly rather than at a line.
                float taper = std::max(x, -.62f * x) - 3.5f + .1f * row + r.range(-.5f, .7f);
                if (taper > 1 || !clear(x + dx, y0 + dy, s)) continue;
                rock(r, {x + dx, y0 + dy, bank(x + dx, y0 + dy) + s * sink}, {s, sy, sz}, .5f);
            }
        }
        for (int i = 0; i < 420; i++) {
            // Chinking stones fill the voids and trail along the toe.
            float x = r.range(-4.8f, 4.8f), y = r.range(-.9f, 2.1f), s = r.range(.05f, .16f);
            if (!clear(x, y, s)) continue;
            rock(r, {x, y, bank(x, y) + s * .35f}, {s, s * .85f, s * .7f}, .8f);
        }
        for (int i = 0; i < 34; i++) {
            float x = r.range(-8.5f, 8.5f), t = r.uniform(), s = .1f + .26f * t * t, far = r.range(-.4f, 1.5f);
            float y = thalweg + halfBed + far;
            rock(r, {x, y, bank(x, y) + s * .12f}, {s, s * .8f, s * .62f}, .4f);
        }
        rocks = submerged;
        for (int i = 0; i < 1500; i++) {
            float x = r.range(-10, 10), y = thalweg + r.range(-1, 1) * (halfBed + .75f), t = r.uniform();
            float s = .035f + .13f * t * t * t * t + .05f * t;
            rock(r, {x, y, bank(x, y) + s * .1f}, {s, s * .82f, s * .5f}, .3f);
        }
        for (int i = 0; i < 26; i++) {
            float x = r.range(-7, 7), y = thalweg + r.range(-.85f, 1) * halfBed, s = r.range(.17f, .36f);
            if (std::abs(x + 1.35f) < .6f && y < 3.4f) continue;
            rock(r, {x, y, bank(x, y) + s * .2f}, {s, s * .8f, s * .62f}, .3f);
        }
        for (int i = 0; i < 5200; i++) {
            float x = r.range(-9, 9), y = thalweg + r.range(-1, 1) * (halfBed + 1.2f);
            stone(r, {x, y, bank(x, y)}, .012f, .05f);
        }

        // Rough grass on the banks, long and arching near the water.
        for (int i = 0; i < 15000; i++) {
            float x = r.range(-14, 14), y = r.range(-7.5f, 13), lush = r.uniform();
            float d = std::abs(y - thalweg) - halfBed;
            if (d < .3f + .5f * lush || !clear(x, y, .1f)) continue;
            float floor = bank(x, y);
            if (floor < water + .1f) continue;
            bool armored = y < thalweg && y > .35f && std::abs(x) < 4.1f;
            bool trodden = x > .5f && x < 2.4f && y < -1.2f && lush < .8f;
            if ((armored && lush < .93f) || trodden) continue;
            if (gradient_noise(phase + Vec3{x, y, 0} * .8f) < -.24f) continue;
            tuft(r, {x, y, floor - .01f}, lerpf(.7f, 1.7f, smoothstep(2.6f, .4f, d)));
        }
        sedges(r);
        for (int i = 0; i < 420; i++) {
            float x = r.range(.55f, 2.3f), y = -1.2f - 4 * r.uniform();
            stone(r, {x, y, 0}, .01f, .035f);
        }
        auto& h = asset.terrain_hint;
        h.accent_radius = 9;
        h.grass_density = 1;
        h.preferred_camera_dist = 14;
        h.preferred_target_z = .9f;
    }
    void trough(Vec2 c, float heading, Vec2 half, float blend, float floor = 0) {
        CutoutVolume v;
        v.kind = CutoutVolume::Kind::ChannelTrough;
        v.target_z = floor < 0 ? floor : bed;
        v.center = {c.x, c.y, v.target_z};
        v.axis_x = polar(heading, 1);
        v.axis_y = polar(heading + kHalfPi, 1);
        v.half_extents = {half.x, half.y, 3};
        v.blend_width = blend;
        v.surface_material = floor < 0 ? asset.terrain_hint.ground_material : mat_id(B::GravelRoad);
        asset.cutouts.push_back(v);
    }
    void sedges(Rng& r) {
        float straw = saturate(.12f + .7f * std::abs(env.season - .45f) + env.burn_severity);
        auto& live = wires("Green sedge", sedge, mat_id(B::LiveGrass), false);
        auto& dead = wires("Cured sedge", sedge, mat_id(B::DryGrass), false);
        for (int i = 0; i < 150; i++) {
            float side = r.chance(.3f) ? -1 : 1, x = r.range(-13, 13), out = r.range(.35f, 1.1f);
            float y = thalweg + side * (halfBed + out);
            if (side < 0 && std::abs(x) < 3.9f && !r.chance(.12f)) continue;
            if (!clear(x, y, .3f)) continue;
            int blades = r.range_int(35, 90);
            float size = r.range(.35f, .8f), floor = bank(x, y);
            if (floor < water - .08f) continue;
            for (int k = 0; k < blades; k++) {
                Vec2 d = r.disk();
                float h = size * r.range(.55f, 1.15f), width = r.range(.0016f, .0034f), tint = r.range(-.7f, .7f);
                Vec3 root{x + d.x * .13f, y + d.y * .13f, floor - .03f}, bow{d.x * .62f * h, d.y * .62f * h, 0};
                bow += Vec3{.12f * h, 0, 0};
                (r.chance(straw) ? dead : live)
                    .add_strand({root, root + bow * .2f + Z * (h * .5f), root + bow * .65f + Z * (h * .88f), root + bow * 1.25f + Z * (h * .86f)},
                                {width, width, width * .7f, .0002f}, tint);
            }
        }
    }

    void build() {
        makeBolt(house, bright);
        site();
        stillingWell();
        gageHouse();
        access();
        staffGauge();
        power();
        ship();
        // Water and bank dressing continue beyond the engineered footprint.
        asset.bounds = {{-3.7f, -2.1f, bed - .1f}, {3.7f, thalweg + .3f, sill + tall + 1.6f}};
        asset.estimated_mass_kg = 7850 * (kTwoPi * wellR * .0035 * (sill - bed)) + 980 + 2650 * 9.5;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stream_gauge_stilling_well";
    out.category = "structure.monitoring";
    GaugeStation s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "stream_gauge_stilling_well", "structure.monitoring",
    "Riverbank stream gauge with corrugated stilling well, steel gage house, staff gauge and telemetry on riprap",
    generate_asset)
