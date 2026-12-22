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
using geom_ops::append_mesh;
using Points = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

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
    Pen turn(float a) const { return to(Mat4::rotation_z(a)); }
    // Elevation frame: +X along the wall, +Y outward at heading a, +Z up.
    Pen facing(float a, Vec3 origin) const {
        Vec3 n = polar(a, 1);
        return to(Mat4::from_basis(cross(n, Z), n, Z, origin));
    }
    void add(const Mesh& m, const Mat4& t = {}, float tint = 0) const { append_mesh(mesh, m, xf * t, tint); }

    void box(Vec3 c, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(c), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10, float r1 = -1) const {
        auto f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r1 < 0 ? r : r1, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void drum(float r0, float r1, float z0, float z1, MaterialId id, int n = 32, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, z1 - z0, n, 1, id, part), at(0, 0, z0), tint);
    }
    void ring(float r, float gauge, float z0, float z1, MaterialId id, int n = 64) const {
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
    void girder(Vec3 a, Vec3 b, float w, float h, MaterialId id, Vec3 up = Z) const {
        auto s = to(along(a, b, up));
        float l = length(b - a);
        s.box({}, {l, .012f, h - .03f}, id);
        for (float e : {-1.f, 1.f})
            s.box({0, 0, e * (h * .5f - .009f)}, {l, w, .018f}, id);
    }
    // Rolled angle with its heel on the line a-b, legs opening toward `in`.
    void angle(Vec3 a, Vec3 b, float leg, float t, MaterialId id, Vec3 in) const {
        Vec3 u = normalize(b - a);
        in = normalize(in - u * dot(in, u));
        Vec3 side = cross(u, in), p = normalize(in + side), q = normalize(in - side);
        Vec3 c = (a + b) * .5f;
        float l = length(b - a) * .5f;
        add(geom_ops::make_box({l, leg * .5f, t * .5f}, id, part),
            Mat4::from_basis(u, p, cross(u, p), c + p * (leg * .5f)));
        add(geom_ops::make_box({l, leg * .5f, t * .5f}, id, part),
            Mat4::from_basis(u, q, cross(u, q), c + q * (leg * .5f)));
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
    template <class F> void sheet(int nu, int nv, MaterialId id, F point, float tint = 0) const {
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
        add(m, {}, tint);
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
        if (metal < .5f) {
            m.anisotropy = 0;
            m.weathering_tint = lerp(rgb * .5f, Vec3{.12f, .1f, .075f}, .6f);
        }
        return asset.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough = .46f) {
        return finish(name, B::StandingSeamSteel, rgb, nir, rough, D::CorrugatedMetal, .025f);
    }
    MaterialId tinted(const char* name, Vec3 through, float nir, float ior) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nir);
        m.ior = ior;
        return asset.custom_materials.register_material(m);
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
    size_t repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        groups.push_back(std::move(g));
        return groups.size() - 1;
    }

    // Tube guardrail with a mid rail and kick plate, posts at most 1.5 m apart.
    void railing(Pen p, const Points& path, MaterialId id, float h = 1.07f, bool toe = true) {
        for (size_t i = 0; i < path.size(); i++) {
            p.rod(path[i], path[i] + Z * h, .021f, id, 8);
            if (i + 1 == path.size()) break;
            Vec3 a = path[i], b = path[i + 1];
            int bays = std::max(1, int(std::ceil(length(b - a) / 1.5f)));
            for (int k = 1; k < bays; k++) {
                Vec3 q = lerp(a, b, float(k) / bays);
                p.rod(q, q + Z * h, .021f, id, 8);
            }
            p.rod(a + Z * h, b + Z * h, .023f, id, 8);
            p.rod(a + Z * (h * .54f), b + Z * (h * .54f), .017f, id, 8);
            if (toe) p.bar(a + Z * .06f, b + Z * .06f, .006f, .1f, id);
        }
    }

    // One metre of welded bar grating, bearing bars along Y.
    size_t grating = 0;
    void makeGrating(MaterialId id, PartId part) {
        Prototype p;
        p.name = "Welded bar grating";
        Pen g{p.meshes.emplace_back(), part};
        for (int i = 0; i < 25; i++)
            g.box({-.48f + .04f * i, 0, -.016f}, {.005f, 1, .032f}, id);
        for (int i = 0; i < 10; i++)
            g.box({0, -.45f + .1f * i, -.003f}, {1, .006f, .006f}, id);
        for (float s : {-1.f, 1.f})
            g.box({0, s * .497f, -.016f}, {1, .006f, .034f}, id);
        grating = repeat(std::move(p));
    }
    void grate(const Mat4& xf, float w, float d) { groups[grating].add(xf * Mat4::scale({w, d, 1})); }

    // Open-riser stair from the foot to the head of a straight flight.
    void flight(Pen p, Vec3 foot, Vec3 head, float width, MaterialId steel, MaterialId rail,
                bool guard = true) {
        Vec3 run = head - foot;
        int n = std::max(2, int(std::round(run.z / .19f)));
        Vec3 flat = normalize(Vec3{run.x, run.y, 0}), side = cross(Z, flat);
        for (float s : {-1.f, 1.f}) {
            Vec3 o = side * (s * width * .5f);
            p.bar(foot + o - Z * .06f, head + o - Z * .06f, .012f, .24f, steel);
            if (!guard) continue;
            Vec3 a = foot + o + flat * .1f, b = head + o;
            int posts = std::max(2, int(length(run) / 1.4f) + 1);
            for (int i = 0; i <= posts; i++) {
                Vec3 q = lerp(a, b, float(i) / posts);
                p.rod(q, q + Z * .98f, .019f, rail, 8);
            }
            p.rod(a + Z * .98f, b + Z * .98f, .022f, rail, 8);
            p.rod(a + Z * .52f, b + Z * .52f, .016f, rail, 8);
        }
        for (int i = 1; i < n; i++) {
            Vec3 c = foot + run * (float(i) / n);
            grate(Mat4::from_basis(side, -flat, Z, c), width - .02f, .27f);
            p.bar(c - side * (width * .5f - .01f) - flat * .13f,
                  c + side * (width * .5f - .01f) - flat * .13f, .03f, .012f, rail);
        }
    }

    // Broken stone and rough grass where surfacing meets turf.
    std::array<size_t, 4> stones{}, tufts{};
    void makeGround(PartId rock, PartId grass) {
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = rock;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = repeat(std::move(p));
        }
        float straw =
            saturate(.22f + .5f * std::abs(env.season - .4f) - .2f * env.moisture + .6f * env.burn_severity);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Unmown grass tuft";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto& c : p.curves)
                c.part = grass;
            for (int j = 0; j < 70; j++) {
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
    void stone(Rng& r, Vec3 p, float lo, float hi) {
        float s = lo + (hi - lo) * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
        float flat = r.range(.45f, .8f), tone = r.range(.55f, 1.15f);
        int kind = r.range_int(0, 3);
        InstanceState st;
        st.tint_scale = Vec3(tone);
        st.nir_scale = tone;
        groups[stones[kind]].add(Mat4::translation(p + Z * (s * .2f)) * Mat4::rotation_z(yaw) *
                                     Mat4::scale({s, s * .8f, s * flat}),
                                 st);
    }
    void tuft(Rng& r, Vec3 p, float scale = 1) {
        float s = scale * r.range(.55f, 1.35f) * (1 - .7f * env.burn_severity), yaw = r.uniform() * kTwoPi;
        int kind = r.range_int(0, 3);
        groups[tufts[kind]].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(s));
    }
    // Ragged margin along a closed outline. Offsets grow outward.
    void verge(const Outline& o, float stonesPerM, float tuftsPerM, float spread = .28f) {
        for (size_t i = 0; i < o.size(); i++) {
            Vec2 a = o[i], b = o[(i + 1) % o.size()], d = b - a;
            float l = length(d);
            Vec2 n{d.y / l, -d.x / l};
            Rng r(seed.child("verge", i));
            for (int k = 0; k < int(l * stonesPerM); k++) {
                float t = r.uniform(), e = r.normal(0, spread);
                Vec2 q = a + d * t + n * e;
                stone(r, {q.x, q.y, 0}, .008f, .04f);
            }
            for (int k = 0; k < int(l * tuftsPerM); k++) {
                float t = r.uniform(), e = std::abs(r.normal(0, spread * 2.4f)) + .03f;
                Vec2 q = a + d * t + n * e;
                if (gradient_noise(phase + Vec3{q.x, q.y, 0} * 1.1f) > -.12f) tuft(r, {q.x, q.y, 0});
            }
        }
    }

    // Rough-edged surfacing around a centre, boundary given by radius(theta).
    template <class F> Outline bed(Pen p, float z, MaterialId id, F radius, int spokes = 160) {
        auto reach = [&](float t) {
            Vec3 q = polar(t, 1);
            return radius(t) + .22f * fbm(phase + q * 6, 3) + .1f * gradient_noise(phase + q * 31);
        };
        p.sheet(spokes, 40, id, [&](float u, float v, SurfaceAttrs& a) {
            float t = -u * kTwoPi, r = reach(-kTwoPi * std::fmod(u, 1.f));
            float s = 1 - (1 - v) * (1 - v);
            Vec3 q = polar(t, std::max(.01f, r * s));
            float shoulder = smoothstep(.55f, .02f, r * (1 - s));
            q.z = z - (z + .05f) * shoulder * shoulder + .012f * fbm(phase + q * 1.9f, 3) * (1 - shoulder);
            a.color_jitter = clampf(.9f * fbm(phase + q * .8f, 4), -1, 1);
            return q;
        });
        Outline o;
        for (int i = 0; i < 48; i++) {
            float t = kTwoPi * i / 48;
            Vec3 q = p.xf.transform_point(polar(t, reach(t) - .1f));
            o.push_back({q.x, q.y});
        }
        return o;
    }

    void flatten(Vec3 c, Vec2 half, float blend, MaterialId surface = 0, float heading = 0) {
        CutoutVolume v;
        v.center = c;
        v.axis_x = polar(heading, 1);
        v.axis_y = polar(heading + kHalfPi, 1);
        v.half_extents = {half.x, half.y, 2};
        v.target_z = c.z;
        v.blend_width = blend;
        v.surface_material = surface;
        asset.cutouts.push_back(v);
    }
    void turf(float patch, float distance, float target) {
        auto& h = asset.terrain_hint;
        h.patch_radius = patch;
        h.slope_deg = .5f;
        h.relief_amplitude = .22f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = patch * .3f;
        h.grass_density = .8f;
        h.preferred_camera_dist = distance;
        h.preferred_target_z = target;
    }
    void close(double mass) {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& c : loom)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct RadarTower : Kit {
    float H = clampf(params.get_float("height", 18), 12, 30);
    bool radome =
        params.get_string("antenna", "open_array") == "radome" || params.get_float("radome", 0) > .5f;
    float azimuth = deg_to_rad(params.get_float("azimuth", 118));
    float foot = .5f * 6.4f, head = .5f * 4.5f;
    float R = 4.35f; // Circumradius of the octagonal gallery
    int bays = std::max(3, int(std::round(H / 4.4f)));
    float under = H - .52f, pier = .42f;
    Vec2 shelterAt{-7.4f, -.6f};

    PartId base = asset.register_part("Drilled piers and pads", "building.foundation");
    PartId legs = asset.register_part("Lattice legs and bracing", "structure.steel");
    PartId stair = asset.register_part("Caged stair tower", "building.stair");
    PartId gallery = asset.register_part("Octagonal gallery deck", "structure.deck");
    PartId rails = asset.register_part("Guardrail", "infrastructure.barrier");
    PartId mount = asset.register_part("Antenna pedestal and drive", "radar.pedestal");
    PartId dish = asset.register_part("Primary surveillance reflector", "radar.antenna");
    PartId iff = asset.register_part("Secondary interrogator array", "radar.antenna");
    PartId cover = asset.register_part("Geodesic radome", "radar.radome");
    PartId hut = asset.register_part("Equipment shelter", "building.wall");
    PartId roof = asset.register_part("Shelter roof", "building.roof");
    PartId door = asset.register_part("Shelter doors", "building.door");
    PartId hvac = asset.register_part("Cooling units", "building.hvac");
    PartId power = asset.register_part("Generator, fuel and cabling", "infrastructure.electrical");
    PartId lamp = asset.register_part("Obstruction and work lights", "infrastructure.light");
    PartId fence = asset.register_part("Chain-link fence", "infrastructure.barrier");
    PartId gravel = asset.register_part("Gravel compound", "ground.gravel");
    PartId grass = asset.register_part("Rough grass", "vegetation.grass");

    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f,
                             .52f + .1f * wear, D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId concrete =
        finish("poured_pier", B::CastConcrete, {.3f, .285f, .25f}, .33f, .85f, D::LimeMortar, .1f);
    MaterialId white = paint("antenna_white", {.64f, .64f, .61f}, .68f);
    MaterialId orange = paint("aviation_orange", {.6f, .125f, .017f}, .58f);
    MaterialId yellow = paint("safety_yellow", {.68f, .39f, .02f}, .62f);
    MaterialId grey = paint("machinery_grey", {.27f, .285f, .29f}, .3f);
    MaterialId chequer = finish("chequer_plate", B::GalvanizedSteel, {.25f, .262f, .265f}, .25f, .62f,
                                D::AsphaltPaving, .08f, .35f);
    MaterialId tan = finish("exposed_aggregate_wall", B::CastConcrete, {.33f, .29f, .225f}, .38f, .87f,
                            D::AsphaltPaving, .12f);
    MaterialId membrane =
        finish("shelter_membrane", B::DarkInterior, {.5f, .5f, .47f}, .5f, .7f, D::MembraneRoof, .06f);
    MaterialId brown = paint("door_bronze", {.075f, .058f, .044f}, .11f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .8f, D::None);
    MaterialId sail =
        finish("radome_membrane", B::StandingSeamSteel, {.67f, .67f, .645f}, .72f, .42f, D::LimeMortar, .01f);
    MaterialId red = tinted("beacon_red_lens", {.62f, .02f, .012f}, .7f, 1.5f);
    MaterialId stoneBed = mat_id(B::GravelRoad);

    size_t bolt = 0;
    void fastener() {
        Prototype p;
        p.name = "Structural bolt";
        Pen a{p.meshes.emplace_back(), legs};
        a.drum(.024f, .024f, -.004f, .004f, bright, 12);
        a.drum(.017f, .017f, .004f, .02f, bright, 6);
        a.drum(.01f, .01f, .02f, .032f, bright, 8);
        bolt = repeat(std::move(p));
    }
    void bolted(Vec3 p, Vec3 n) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        Rng r(seed.child("bolt", groups[bolt].count()));
        if (r.chance(.7f * wear * wear)) st.material_override = rust;
        groups[bolt].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), st);
    }

    float half(float z) const { return lerpf(foot, head, (z - pier) / (under - pier)); }
    Vec3 corner(int i, float z) const {
        constexpr float sx[] = {1, -1, -1, 1}, sy[] = {1, 1, -1, -1};
        float h = half(z);
        return {sx[i & 3] * h, sy[i & 3] * h, z};
    }
    float level(int k) const {
        // Bays shorten with height as the legs draw in.
        float t = float(k) / bays;
        return lerpf(pier, under, t * (1.12f - .12f * t));
    }

    void gusset(Pen p, Vec3 c, Vec3 u, Vec3 n, float w, float h) {
        Vec3 v = cross(n, u);
        p.to(Mat4::from_basis(u, v, n, c)).box({}, {w, h, .014f}, zinc);
        for (float x : {-.32f, 0.f, .32f})
            for (float y : {-.28f, .28f})
                bolted(c + u * (x * w) + v * (y * h) + n * .008f, n);
    }

    void lattice() {
        auto s = group("Lattice tower", legs);
        for (int i = 0; i < 4; i++) {
            Vec3 a = corner(i, pier), b = corner(i, under), in = normalize(Vec3{-a.x, -a.y, 0});
            s.angle(a, b, .235f, .024f, zinc, in);
            auto f = s.as(base).off(a.x, a.y, 0);
            f.drum(.52f, .52f, -1.2f, pier - .05f, concrete, 36);
            f.drum(.52f, .49f, pier - .05f, pier - .022f, concrete, 36);
            f.box({0, 0, pier - .008f}, {.6f, .6f, .034f}, zinc, .004f);
            for (int k = 0; k < 8; k++) {
                Vec3 q = polar(k * kPi / 4 + kPi / 8, .25f);
                bolted({a.x + q.x, a.y + q.y, pier + .01f}, Z);
            }
            // Leg splices.
            for (int k = 1; k < bays; k += 2) {
                Vec3 q = corner(i, level(k) + .55f);
                for (int e = 0; e < 2; e++) {
                    Vec3 n = e ? Vec3{a.x > 0 ? 1.f : -1.f, 0, 0} : Vec3{0, a.y > 0 ? 1.f : -1.f, 0};
                    Vec3 u = e ? Vec3{0, a.y > 0 ? -1.f : 1.f, 0} : Vec3{a.x > 0 ? -1.f : 1.f, 0, 0};
                    Vec3 c = q + u * .12f + n * .012f;
                    s.box(c, abs_v(u) * .2f + abs_v(n) * .014f + Z * .6f, zinc);
                    for (float z : {-.22f, -.12f, .12f, .22f})
                        for (float w : {-.055f, .055f})
                            bolted(c + u * w + Z * z + n * .008f, n);
                }
            }
        }
        for (int k = 0; k <= bays; k++) {
            float z = level(k);
            for (int i = 0; i < 4; i++) {
                Vec3 a = corner(i, z), b = corner(i + 1, z), u = normalize(b - a);
                Vec3 n = normalize(Vec3{(a.x + b.x), (a.y + b.y), 0});
                if (k) {
                    s.angle(a + u * .1f - n * .03f, b - u * .1f - n * .03f, .13f, .012f, zinc, -Z - n);
                    if (k < bays)
                        s.angle((a + b) * .5f - n * .03f,
                                (corner(i + 1, z) + corner(i + 2, z)) * .5f +
                                    normalize(corner(i, z) + corner(i + 3, z)) * 0.f,
                                .09f, .009f, zinc, -Z);
                }
                if (k == bays) continue;
                float z1 = level(k + 1);
                Vec3 c = corner(i, z1), d = corner(i + 1, z1), up = normalize(c - a);
                // X bracing, the two diagonals on opposite faces of the gusset.
                s.angle(a + u * .16f + up * .22f, d - u * .16f - up * .22f, .12f, .011f, zinc, -n + Z * .2f);
                s.angle(b - u * .16f + up * .22f - n * .03f, c + u * .16f - up * .22f - n * .03f, .12f, .011f,
                        zinc, -n - Z * .2f);
                Vec3 face = normalize(cross(u, up));
                if (dot(face, n) < 0) face = -face;
                float wa = length(b - a), wc = length(d - c), t = wa / (wa + wc);
                gusset(s, lerp(a, d, t) + n * .012f, u, face, .34f, .3f);
                for (auto [q, v] : {std::pair{a + u * .24f + up * .24f, u},
                                    {b - u * .24f + up * .24f, u},
                                    {c + u * .24f - up * .22f, u},
                                    {d - u * .24f - up * .22f, u}})
                    gusset(s, q + n * .012f, v, face, .38f, .36f);
                // Redundant members halve the unbraced leg length.
                Vec3 mid = lerp(a, d, t), l0 = lerp(a, c, .5f), l1 = lerp(b, d, .5f);
                s.angle(l0 + u * .08f, mid - u * .14f, .075f, .008f, zinc, -Z);
                s.angle(l1 - u * .08f, mid + u * .14f, .075f, .008f, zinc, -Z);
            }
        }
    }

    // Switchback stair inside the lattice behind an expanded-metal cage.
    void stairs() {
        auto s = group("Stair tower", stair);
        const float rise = 2.2f, run = 1.05f, w = .8f;
        int flights = std::max(2, int(std::round((H - .15f) / rise)));
        float dz = (H - .15f) / flights;
        auto& mesh = wires("Cage mesh", stair, zinc, false);
        for (int i = 0; i < flights; i++) {
            float side = i % 2 ? 1.f : -1.f, y = side * .46f, z = .15f + i * dz;
            Vec3 a{-side * run, y, z}, b{side * run, y, z + dz};
            flight(s, a, b, w, zinc, yellow);
            if (i + 1 == flights) break;
            Vec3 c{side * (run + .45f), 0, z + dz};
            grate(at(c.x, c.y, c.z), .9f, 1.84f);
            for (float e : {-1.f, 1.f}) {
                s.bar(c + Vec3{-.45f, e * .92f, -.05f}, c + Vec3{.45f, e * .92f, -.05f}, .012f, .14f, zinc);
                s.angle(c + Vec3{side * .3f, e * .92f, -.1f},
                        Vec3{side * half(c.z), e * std::min(.92f, half(c.z)), c.z - .1f}, .08f, .008f, zinc,
                        -Z);
            }
            float x = c.x + side * .45f;
            railing(s,
                    {{c.x - side * .3f, -.92f, c.z},
                     {x, -.92f, c.z},
                     {x, .92f, c.z},
                     {c.x - side * .3f, .92f, c.z}},
                    yellow);
        }
        // Cage posts and woven infill on the two long sides, open at grade.
        const float cx = run + .95f, cy = .98f, z0 = 2.5f, z1 = std::min(9.f, under - .6f);
        for (float x : {-cx, -.35f, .35f, cx})
            for (float y : {-cy, cy})
                s.box({x, y, z1 * .5f}, {.05f, .05f, z1}, zinc);
        for (float z = z0; z < z1 + .1f; z += (z1 - z0) / 3)
            for (float y : {-cy, cy})
                s.box({0, y, z}, {2 * cx, .04f, .04f}, zinc);
        for (float y : {-cy, cy})
            for (float t = -cx - z1 + z0; t < cx; t += .09f)
                for (float e : {-1.f, 1.f}) {
                    float lo = std::max(-cx, t), hi = std::min(cx, t + z1 - z0);
                    if (hi - lo < .02f) continue;
                    mesh.add_strand({{e * lo, y, z0 + lo - t}, {e * hi, y, z0 + hi - t}}, {.0022f, .0022f});
                }
    }

    Outline octagon(float r) const {
        Outline o;
        for (int i = 0; i < 8; i++) {
            Vec3 q = polar((i + .5f) * kPi / 4, r);
            o.push_back({q.x, q.y});
        }
        return o;
    }

    void deck() {
        auto s = group("Gallery framing", gallery);
        auto rim = octagon(R);
        // Plate girders on the leg heads, then purlins spanning to the rim.
        for (float e : {-1.f, 1.f}) {
            s.girder({-R * .9f, e * head, under + .12f}, {R * .9f, e * head, under + .12f}, .2f, .34f, zinc);
            s.girder({e * head, -R * .9f, under + .12f}, {e * head, R * .9f, under + .12f}, .2f, .34f, zinc);
        }
        for (int i = 0; i < 8; i++) {
            Vec2 a = rim[i], b = rim[(i + 1) % 8];
            s.girder({a.x, a.y, H - .14f}, {b.x, b.y, H - .14f}, .1f, .24f, zinc);
            Vec3 o = polar((i + .5f) * kPi / 4, 1);
            Vec3 tip = o * (R - .1f) + Z * (H - .27f), root = corner(i / 2, H - 2.3f);
            s.angle(root, tip, .11f, .01f, zinc, -Z);
        }
        for (float y = -R + .45f; y < R - .3f; y += .72f) {
            float reach =
                std::min(R * std::cos(kPi / 8), R * std::cos(kPi / 8) * std::sqrt(2.f) - std::abs(y));
            s.girder({-reach + .05f, y, H - .13f}, {reach - .05f, y, H - .13f}, .07f, .14f, zinc);
        }
        // Grating strips cut to the octagon, with a chequer plate drive bay.
        for (int i = 0; i < 9; i++) {
            float y0 = -R * .924f + i * (R * 1.848f / 9), y1 = y0 + R * 1.848f / 9,
                  edge = std::max(std::abs(y0), std::abs(y1));
            float reach = std::min(R * .924f, R * .924f * std::sqrt(2.f) - edge);
            int n = std::max(1, int(std::round(2 * reach)));
            for (int k = 0; k < n; k++) {
                float w = 2 * reach / n, x = -reach + (k + .5f) * w, y = (y0 + y1) * .5f;
                if (std::abs(x) < 1.95f + w * .5f - .02f && std::abs(y) < 1.8f) continue;
                grate(at(x, y, H), w - .012f, y1 - y0 - .012f);
            }
        }
        // Non-slip plate over the drive bay, laid in four sheets on the purlins.
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                s.box({x * 1.45f, y * 1.12f, H - .004f}, {2.88f, 2.22f, .012f}, chequer, .003f, .15f * x * y);
        // Chequer plate closes the wedges left by the square-cut strips.
        const float ap = R * .924f, flat = ap * std::sqrt(2.f);
        for (int i = 0; i < 9; i++) {
            float y0 = -ap + i * (2 * ap / 9), y1 = y0 + 2 * ap / 9;
            float r0 = std::min(ap, flat - std::abs(y0)), r1 = std::min(ap, flat - std::abs(y1));
            if (std::abs(r0 - r1) < .02f) continue;
            for (float e : {-1.f, 1.f}) {
                float lo = std::min(r0, r1);
                Vec3 a{e * lo, y0, H - .002f}, b{e * r0, y0, H - .002f}, c{e * r1, y1, H - .002f},
                    d{e * lo, y1, H - .002f};
                if (e > 0)
                    s.quad(a, b, c, d, zinc);
                else
                    s.quad(d, c, b, a, zinc);
            }
        }
        auto g = s.as(rails);
        Points loop;
        for (int i = 0; i <= 8; i++)
            loop.push_back({rim[i % 8].x * .985f, rim[i % 8].y * .985f, H});
        railing(g, loop, yellow, 1.1f);
    }

    void obstruction(Pen p, Vec3 q) {
        p.rod(q, q + Z * .55f, .02f, bright, 8);
        auto l = p.off(q.x, q.y, q.z + .55f);
        l.drum(.07f, .07f, 0, .06f, grey, 16);
        l.drum(.035f, .035f, .06f, .17f, orange, 12);
        l.sheet(18, 8, red, [](float u, float v, SurfaceAttrs&) {
            Vec3 e = polar(u * kTwoPi, .066f * std::cos(v * 1.53f));
            e.z = .06f + .16f * std::sin(v * kHalfPi);
            return e;
        });
    }

    void pedestal() {
        auto p = group("Pedestal and drive", mount, at(0, 0, H));
        p.drum(.98f, .98f, 0, .05f, grey, 48);
        p.drum(.78f, .56f, .05f, .62f, grey, 48);
        p.drum(.56f, .56f, .62f, 1.05f, grey, 48);
        for (int i = 0; i < 12; i++)
            p.turn(i * kPi / 6).box({.74f, 0, .22f}, {.3f, .022f, .36f}, grey);
        for (int i = 0; i < 24; i++)
            bolted(polar(i * kPi / 12, .9f, H + .05f), Z);
        p.drum(.68f, .68f, 1.02f, 1.14f, bright, 48);
        p.drum(.6f, .5f, 1.14f, 1.42f, grey, 48);
        // Twin drive motors on the ring gear housing.
        for (float s : {-1.f, 1.f}) {
            auto m = p.off(s * .82f, .12f, .55f);
            m.rod({0, 0, 0}, {0, 0, .56f}, .14f, orange, 24);
            m.rod({0, 0, .56f}, {0, 0, .64f}, .1f, grey, 24);
            m.box({0, 0, -.07f}, {.36f, .32f, .16f}, grey, .015f);
            for (int i = 0; i < 12; i++)
                m.turn(i * kPi / 6).box({.15f, 0, .28f}, {.03f, .01f, .46f}, orange);
        }
        p.box({-1.5f, -1.4f, .62f}, {.7f, .4f, 1.2f}, grey, .015f);
        p.box({-1.5f, -1.61f, .62f}, {.6f, .02f, 1.08f}, white, .006f);
        p.box({1.7f, -1.5f, .42f}, {.5f, .36f, .8f}, white, .015f);
    }

    // Doubly curved ASR reflector: strong curvature in azimuth, shaped in elevation.
    void reflector() {
        auto a = group("ASR reflector", dish, at(0, 0, H + 1.42f) * Mat4::rotation_z(azimuth));
        const float W = 2.55f, T = 1.36f, f = 2.35f, z0 = 1.5f;
        // Boresight +X, span along Y.
        auto face = [&](float y, float z) {
            float up = z > 0 ? .9f : 1.25f;
            return Vec3{-1.05f + (y * y + up * z * z) / (4 * f), y, z0 + z + .11f * z * z};
        };
        auto rim = [&](float t) {
            // Flattened superellipse outline.
            float c = std::cos(t), s = std::sin(t);
            float r = std::pow(std::pow(std::abs(c), 2.7f) + std::pow(std::abs(s), 2.7f), -1 / 2.7f);
            return Vec2{W * r * c, T * r * s};
        };
        auto height = [&](float y) {
            return T * std::pow(std::max(0.f, 1 - std::pow(std::abs(y) / W, 2.7f)), 1 / 2.7f);
        };
        auto width = [&](float z) {
            return W * std::pow(std::max(0.f, 1 - std::pow(std::abs(z) / T, 2.7f)), 1 / 2.7f);
        };
        // Horizontal feed-side wires 38 mm apart on vertical slats.
        for (float z = -T + .03f; z < T; z += .044f) {
            float w = width(z);
            if (w < .12f) continue;
            for (int i = 0; i < 18; i++) {
                float y0 = lerpf(-w, w, i / 18.f), y1 = lerpf(-w, w, (i + 1) / 18.f);
                a.bar(face(y0, z), face(y1, z), .02f, .006f, orange, X);
            }
        }
        for (int k = -8; k <= 8; k++) {
            float y = k * .3f, h = height(y);
            if (h < .1f) continue;
            for (int i = 0; i < 10; i++) {
                Vec3 p = face(y, lerpf(-h, h, i / 10.f)), q = face(y, lerpf(-h, h, (i + 1) / 10.f));
                a.bar(p - X * .035f, q - X * .035f, .02f, .06f, orange, X);
            }
        }
        for (int i = 0; i < 72; i++) {
            Vec2 p = rim(kTwoPi * i / 72), q = rim(kTwoPi * (i + 1) / 72);
            a.rod(face(p.x, p.y), face(q.x, q.y), .034f, orange, 10);
        }
        // Space-frame backing behind the mesh.
        auto back = [&](float y, float z) { return face(y, z) - X * (.62f - .1f * std::abs(y)); };
        const float ys[] = {-2.0f, -1.2f, -.4f, .4f, 1.2f, 2.0f}, zs[] = {-.8f, 0, .8f};
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 3; j++) {
                Vec3 b = back(ys[i], zs[j]);
                if (i < 5) a.rod(b, back(ys[i + 1], zs[j]), .026f, white, 8);
                if (j < 2) a.rod(b, back(ys[i], zs[j + 1]), .026f, white, 8);
                if (i < 5 && j < 2) a.rod(b, back(ys[i + 1], zs[j + 1]), .018f, white, 8);
                a.rod(b, face(ys[i], zs[j]) - X * .05f, .02f, white, 8);
                if (i < 5) a.rod(b, face(ys[i + 1], zs[j]) - X * .05f, .016f, white, 8);
                if (j < 2) a.rod(b, face(ys[i], zs[j + 1]) - X * .05f, .016f, white, 8);
            }
        // Turntable yoke, feed boom and stacked horns.
        a.as(mount).drum(.62f, .62f, 0, .08f, grey, 40);
        for (float s : {-1.f, 1.f}) {
            a.as(mount).bar({.35f, s * .42f, .05f}, back(s * .4f, -.8f) + Vec3{.1f, 0, 0}, .12f, .16f, white);
            a.rod({.45f, s * .35f, .06f}, back(s * .4f, 0), .045f, white, 12);
            a.rod({-.45f, s * .38f, .06f}, back(s * .4f, .8f), .04f, white, 12);
            a.rod({.4f, s * .3f, .05f}, {1.72f, s * .1f, 1.02f}, .038f, white, 12);
        }
        a.rod({.2f, 0, .1f}, {1.75f, 0, .95f}, .05f, white, 12);
        auto horn = a.to(at(1.76f, 0, 1.16f) * Mat4::rotation_y(-.12f));
        for (float z : {-.13f, .13f}) {
            horn.box({.17f, 0, z}, {.34f, .12f, .1f}, bright, .006f);
            horn.sheet(4, 4, bright, [&](float, float, SurfaceAttrs&) { return Vec3{0, 0, z}; });
            for (int i = 0; i < 4; i++) {
                float b0 = i * kHalfPi + kPi / 4, b1 = b0 + kHalfPi;
                Vec3 p{0, std::cos(b0) * .085f, z + std::sin(b0) * .07f},
                    q{0, std::cos(b1) * .085f, z + std::sin(b1) * .07f};
                Vec3 u{-.26f, std::cos(b0) * .24f, z + std::sin(b0) * .16f},
                    v{-.26f, std::cos(b1) * .24f, z + std::sin(b1) * .16f};
                horn.quad(p, q, v, u, bright);
                horn.quad(q, p, u, v, bright);
            }
        }
        horn.box({.4f, 0, 0}, {.12f, .1f, .42f}, bright, .006f);
        auto& guide = wires("Waveguide", mount, black);
        Mat4 t = a.xf;
        Points run{
            {1.98f, 0, .92f}, {1.5f, .1f, .62f}, {.8f, .14f, .34f}, {.25f, .12f, .15f}, {.1f, .1f, .02f}};
        for (auto& p : run)
            p = t.transform_point(p);
        guide.add_strand(run, {.03f, .03f, .03f, .03f, .03f});
        // Open-array monopulse bar carried above the reflector.
        auto m = a.as(iff).off(-.95f, 0, z0 + T + .75f);
        m.box({}, {.2f, 7.9f, .34f}, white, .03f);
        m.box({.108f, 0, 0}, {.03f, 7.7f, .26f}, sail, .01f);
        for (int i = -17; i <= 17; i++)
            m.box({-.11f, i * .225f, 0}, {.05f, .02f, .3f}, white);
        for (float s : {-1.f, 1.f}) {
            m.box({0, s * 3.96f, 0}, {.23f, .05f, .37f}, orange, .01f);
            m.rod({-.1f, s * 1.2f, -.12f}, back(s * 1.2f, .8f) - Vec3{-.95f, 0, z0 + T + .75f}, .032f, white,
                  10);
            m.rod({-.1f, s * .4f, -.12f}, back(s * .4f, .8f) - Vec3{-.95f, 0, z0 + T + .75f}, .032f, white,
                  10);
            m.rod({.06f, s * .8f, -.15f}, face(s * .8f, height(.8f) - .04f) - Vec3{-.95f, 0, z0 + T + .75f},
                  .026f, white, 10);
        }
        obstruction(a.as(lamp), {-1.2f, 0, z0 + T + .9f});
    }

    // Triangulated shell with sealed flange joints, truncated on a ring wall.
    void bubble() {
        const float rad = 3.55f, zc = 2.55f;
        auto c = group("Radome", cover, at(0, 0, H + zc));
        const float g = 1.618034f;
        std::vector<Vec3> v = {{-1, g, 0},  {1, g, 0},  {-1, -g, 0}, {1, -g, 0}, {0, -1, g},  {0, 1, g},
                               {0, -1, -g}, {0, 1, -g}, {g, 0, -1},  {g, 0, 1},  {-g, 0, -1}, {-g, 0, 1}};
        const int f[] = {0, 11, 5,  0, 5,  1, 0, 1, 7, 0, 7,  10, 0, 10, 11, 1, 5, 9, 5, 11,
                         4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3,  9,  4, 3,  4,  2, 3, 2, 6, 3,
                         6, 8,  3,  8, 9,  4, 9, 5, 2, 4, 11, 6,  2, 10, 8,  6, 7, 9, 8, 1};
        auto tilt = Mat4::rotation_axis({.3f, 1, .2f}, .37f);
        const int n = 3;
        for (int t = 0; t < 20; t++) {
            Vec3 a = tilt.transform_vector(normalize(v[f[3 * t]])),
                 b = tilt.transform_vector(normalize(v[f[3 * t + 1]])),
                 d = tilt.transform_vector(normalize(v[f[3 * t + 2]]));
            auto node = [&](int i, int j) {
                return normalize(a * float(n - i - j) + b * float(i) + d * float(j));
            };
            for (int i = 0; i < n; i++)
                for (int j = 0; i + j < n; j++)
                    for (int k = 0; k < (i + j + 1 < n ? 2 : 1); k++) {
                        Vec3 p = k ? node(i + 1, j) : node(i, j), q = k ? node(i + 1, j + 1) : node(i + 1, j),
                             s = node(i, j + 1);
                        if (std::max({p.z, q.z, s.z}) * rad < -zc + .3f) continue;
                        Rng r(seed.child("facet", t * 100 + i * 20 + j * 2 + k));
                        // Flat laminated panels, sagging a few millimetres at mid span.
                        c.sheet(
                            7, 7, sail,
                            [&](float x, float y, SurfaceAttrs& at) {
                                Vec3 m = p * (1 - x) + (q * (1 - y) + s * y) * x;
                                float edge = std::min({1 - x, x * y, x * (1 - y)});
                                Vec3 o = m * (rad - .012f * smoothstep(0, .3f, edge));
                                o.z = std::max(o.z, -zc + .28f);
                                at.color_jitter =
                                    -.35f * (1 - smoothstep(0, .05f, edge)) + .2f * fbm(phase + o, 2);
                                return o;
                            },
                            r.range(-.12f, .12f));
                        for (auto [e, h] : {std::pair{p, q}, {q, s}, {s, p}}) {
                            Vec3 x0 = e * (rad + .004f), x1 = h * (rad + .004f);
                            if (std::min(x0.z, x1.z) < -zc + .3f ||
                                e.x + 2 * e.y + 3 * e.z > h.x + 2 * h.y + 3 * h.z)
                                continue;
                            c.bar(x0, x1, .075f, .022f, white, x0 + x1, .004f);
                        }
                    }
        }
        float ring = std::sqrt(rad * rad - std::pow(zc - .28f, 2.f));
        c.as(gallery).ring(ring + .06f, .16f, -zc, -zc + .4f, grey, 80);
        c.as(gallery)
            .facing(kHalfPi, polar(kHalfPi, ring + .03f, -zc))
            .box({0, .06f, .95f}, {.8f, .3f, 1.75f}, white, .03f);
        obstruction(c.as(lamp), {0, 0, rad - .02f});
    }

    void shelter() {
        const float L = 6.4f, W = 3.1f, h = 2.95f;
        auto s = group("Equipment shelter", hut, at(shelterAt.x, shelterAt.y, 0) * Mat4::rotation_z(kHalfPi));
        s.as(base).box({0, 0, -.12f}, {L + .7f, W + .7f, .76f}, concrete, .03f);
        s.box({0, 0, .26f + h / 2}, {L - .2f, W - .2f, h}, black);
        for (int i = 0; i < 4; i++) {
            float a = i * kHalfPi, w = i % 2 ? L : W, out = i % 2 ? W / 2 : L / 2;
            auto f = s.facing(a, polar(a, out, .26f));
            int n = i % 2 ? 2 : 1;
            for (int k = 0; k < n; k++) {
                Rng r(seed.child("wall", i * 4 + k));
                f.box({(k - (n - 1) * .5f) * w / n, -.06f, h / 2}, {w / n - .015f, .12f, h - .01f}, tan,
                      .018f, r.range(-.2f, .2f));
            }
            // Smooth trim frames the exposed aggregate.
            for (float z : {.1f, h - .1f})
                f.box({0, .004f, z}, {w - .02f, .03f, .2f}, concrete, .01f);
        }
        s.as(roof).box({0, 0, .26f + h + .06f}, {L + .24f, W + .24f, .14f}, concrete, .02f);
        s.as(roof).box({0, 0, .26f + h + .135f}, {L + .1f, W + .1f, .02f}, membrane, .004f);
        // Lifting lugs, exhaust hood and a roof-mounted GPS timing antenna.
        for (float x : {-L * .36f, L * .36f})
            for (float y : {-W * .36f, W * .36f})
                s.as(roof).off(x, y, .26f + h + .14f).drum(.1f, .07f, 0, .07f, zinc, 14);
        auto hood = s.as(roof).off(1.5f, .3f, .26f + h + .14f);
        hood.box({0, 0, .12f}, {.72f, .72f, .26f}, zinc, .01f);
        hood.box({0, 0, .34f}, {.96f, .96f, .16f}, zinc, .03f);
        auto gps = s.as(iff).off(-2.5f, -.9f, .26f + h + .14f);
        gps.rod({}, {0, 0, .7f}, .022f, bright, 10);
        gps.drum(.09f, .05f, .7f, .84f, white, 18);
        s.as(roof).rod({-.6f, .5f, .26f + h}, {-.6f, .5f, .26f + h + .52f}, .05f, bright, 14);
        auto f = s.facing(-kHalfPi, polar(-kHalfPi, W / 2, .26f));
        for (float x : {-1.9f}) {
            f.as(door).box({x, .0f, 1.06f}, {1.1f, .06f, 2.16f}, concrete, .004f);
            f.as(door).box({x, .025f, 1.05f}, {.96f, .06f, 2.06f}, brown, .006f);
            f.as(door).rod({x + .36f, .1f, 1.05f}, {x + .24f, .1f, 1.05f}, .012f, bright, 8);
            f.as(door).box({x, .06f, 1.6f}, {.3f, .006f, .2f}, yellow);
            f.box({x, .32f, 2.3f}, {1.4f, .65f, .05f}, brown, .006f);
            f.as(lamp).box({x + .85f, .08f, 2.12f}, {.18f, .14f, .16f}, grey, .02f);
        }
        for (float x : {.35f, 1.75f}) {
            auto u = f.as(hvac).off(x, .02f, .12f);
            u.box({0, .27f, 1.02f}, {1.02f, .52f, 2.02f}, white, .02f);
            u.box({0, .53f, 1.3f}, {.86f, .02f, .92f}, black);
            for (int i = 0; i < 18; i++)
                u.box({0, .54f, .87f + .051f * i}, {.88f, .02f, .013f}, white);
            for (int i = 0; i < 8; i++)
                u.to(at(0, .535f, .2f + .06f * i) * Mat4::rotation_x(-.6f))
                    .box({}, {.78f, .06f, .005f}, white);
        }
        // Standby generator in a sound enclosure over its belly tank.
        auto g = group("Standby generator", power, at(-5.7f, 5.35f, 0));
        g.as(base).box({0, 0, -.1f}, {3.5f, 1.6f, .5f}, concrete, .02f);
        g.box({0, 0, .36f}, {3, 1.14f, .4f}, black, .015f);
        g.box({0, 0, 1.24f}, {2.9f, 1.12f, 1.36f}, tanEnamel(), .03f);
        for (float x : {-.92f, -.31f, .31f, .92f})
            for (float e : {-1.f, 1.f}) {
                g.box({x, e * .566f, 1.2f}, {.57f, .02f, 1.15f}, tanEnamel(), .008f, .1f);
                g.box({x + .2f, e * .585f, 1.2f}, {.04f, .02f, .12f}, black, .004f);
            }
        for (int i = 0; i < 14; i++)
            g.box({1.455f, 0, .75f + .07f * i}, {.03f, .9f, .025f}, black);
        g.rod({-.9f, 0, 1.9f}, {-.9f, 0, 2.35f}, .06f, rust, 16);
        g.rod({-.9f, 0, 2.33f}, {-.72f, 0, 2.47f}, .06f, rust, 16);
        // Ladder tray from the shelter to the tower and up a leg.
        auto t = group("Cable ladder", power);
        float x0 = shelterAt.x + W / 2, z = 2.65f;
        Vec3 leg = corner(1, z) + Vec3{.28f, -.5f, 0};
        auto tray = [&](Vec3 a, Vec3 b, Vec3 side) {
            for (float e : {-1.f, 1.f})
                t.bar(a + side * (e * .22f), b + side * (e * .22f), .03f, .09f, zinc);
            int n = int(length(b - a) / .3f);
            for (int i = 0; i <= n; i++) {
                Vec3 q = lerp(a, b, float(i) / std::max(1, n));
                t.rod(q - side * .22f, q + side * .22f, .013f, zinc, 6);
            }
        };
        tray({x0, leg.y, z}, {leg.x, leg.y, z}, Y);
        Vec3 top = corner(1, under) + Vec3{.28f, -.5f, 0};
        tray(leg, top, Y);
        t.box({(x0 + leg.x) * .5f, leg.y, z * .5f}, {.09f, .09f, z}, zinc);
        t.as(base).off((x0 + leg.x) * .5f, leg.y, 0).drum(.2f, .2f, -.6f, .08f, concrete, 20);
        auto& c = wires("Waveguide and power feeders", power, black);
        for (int i = 0; i < 6; i++) {
            float y = leg.y + (i - 2.5f) * .062f, w = i % 3 ? .017f : .027f;
            c.add_strand({{x0 - .1f, y, z + .04f},
                          {x0 + .8f, y, z + .035f},
                          {leg.x - .5f, y, z + .035f},
                          {leg.x - .08f, y, z + .15f},
                          {leg.x - .04f, y, z + .6f},
                          {top.x - .05f, y, top.z}},
                         {w, w, w, w, w, w});
        }
    }
    MaterialId enamel = 0;
    MaterialId tanEnamel() {
        if (!enamel) enamel = paint("generator_beige", {.43f, .395f, .31f}, .5f);
        return enamel;
    }

    void enclosure(Vec2 lo, Vec2 hi) {
        auto f = group("Fence frame", fence);
        auto& w = wires("Chain link", fence, zinc, false);
        auto& barb = wires("Barbed wire", fence, zinc, false);
        const float h = 2.13f;
        auto run = [&](Vec3 a, Vec3 b) {
            int n = std::max(1, int(std::round(length(b - a) / 3)));
            Vec3 u = normalize(b - a), out{u.y, -u.x, 0};
            float l = length(b - a);
            for (int i = 0; i <= n; i++) {
                Vec3 q = lerp(a, b, float(i) / n);
                bool end = i == 0 || i == n;
                f.rod(q - Z * .5f, q + Z * (h + .04f), end ? .044f : .03f, zinc, 10);
                f.as(base).off(q.x, q.y, 0).drum(.14f, .13f, -.5f, .045f, concrete, 14);
                f.rod(q + Z * h, q + out * .3f + Z * (h + .32f), .016f, zinc, 6);
            }
            f.rod(a + Z * h, b + Z * h, .021f, zinc, 8);
            for (int k = 1; k <= 3; k++) {
                Vec3 o = out * (.1f * k) + Z * (h + .105f * k);
                barb.add_strand({a + o, b + o}, {.0025f, .0025f});
            }
            // 60 mm diamond fabric.
            for (float t = -h; t < l; t += .085f)
                for (int e = 0; e < 2; e++) {
                    float s0 = std::max(0.f, t), s1 = std::min(l, t + h - .06f);
                    if (s1 - s0 < .02f) continue;
                    float z0 = s0 - t + .05f, z1 = s1 - t + .05f;
                    Vec3 p = e ? b - u * s0 : a + u * s0, q = e ? b - u * s1 : a + u * s1;
                    w.add_strand({p + Z * z0, q + Z * z1}, {.0019f, .0019f});
                }
        };
        // Double leaf gate on the access side.
        float gx = 3.4f, gw = 2.2f;
        run({lo.x, lo.y, 0}, {hi.x, lo.y, 0});
        run({hi.x, lo.y, 0}, {hi.x, hi.y, 0});
        run({hi.x, hi.y, 0}, {gx + gw, hi.y, 0});
        run({gx - gw, hi.y, 0}, {lo.x, hi.y, 0});
        run({lo.x, hi.y, 0}, {lo.x, lo.y, 0});
        for (float s : {-1.f, 1.f}) {
            Vec3 a{gx + s * (gw - .06f), hi.y, 0}, b{gx + s * .03f, hi.y, 0};
            for (float z : {.1f, 1.1f, h - .02f})
                f.rod(a + Z * z, b + Z * z, .021f, zinc, 8);
            for (Vec3 q : {a, b})
                f.rod(q + Z * .1f, q + Z * (h - .02f), .024f, zinc, 8);
            float l = std::abs(a.x - b.x);
            for (float t = -h; t < l; t += .085f)
                for (int e = 0; e < 2; e++) {
                    float s0 = std::max(0.f, t), s1 = std::min(l, t + h - .15f);
                    if (s1 - s0 < .02f) continue;
                    Vec3 u = normalize(b - a), p = e ? b - u * s0 : a + u * s0,
                         q = e ? b - u * s1 : a + u * s1;
                    w.add_strand({p + Z * (s0 - t + .1f), q + Z * (s1 - t + .1f)}, {.0019f, .0019f});
                }
            f.box({gx + s * 1.1f, hi.y + .03f, 1.45f}, {.5f, .006f, .36f}, s > 0 ? yellow : white, .001f);
        }
    }

    void site() {
        makeGround(gravel, grass);
        const Vec2 lo{-10.6f, -6.6f}, hi{6.8f, 7.6f};
        enclosure(lo + Vec2{.7f, .7f}, hi - Vec2{.7f, .7f});
        Vec2 c = (lo + hi) * .5f, half = (hi - lo) * .5f;
        auto g = group("Gravel compound", gravel, at(c.x, c.y, 0));
        auto edge = bed(
            g, .05f, stoneBed,
            [&](float t) {
                float x = std::abs(std::cos(t)) / half.x, y = std::abs(std::sin(t)) / half.y;
                return std::pow(std::pow(x, 9.f) + std::pow(y, 9.f), -1 / 9.f);
            },
            256);
        // Service drive through the gate, two compacted wheel tracks.
        const float far = hi.y + 4.6f;
        auto lane = [&](float u, float v) {
            float s = lerpf(hi.y - .7f, far, v), w = 2 + .5f * std::exp(-(s - hi.y) * 1.4f) +
                                                     .16f * fbm(phase + Vec3{u < .5f ? 3.f : 9.f, s, 0}, 3);
            return Vec3{3.4f + (2 * u - 1) * w, s, 0};
        };
        g.off(-c.x, -c.y, 0).sheet(28, 36, stoneBed, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q = lane(u, v);
            float off = std::abs(2 * u - 1) * 2, rut = std::exp(-std::pow((off - .88f) / .24f, 2.f));
            q.z = .05f - .045f * rut + .012f * fbm(phase + q * 2, 3) - .13f * smoothstep(1.6f, 2, off) -
                  .08f * smoothstep(.88f, 1, v);
            a.color_jitter = clampf(.6f * fbm(phase + q * 1.1f, 3) + .3f * rut, -1, 1);
            return q;
        });
        for (int i = 0; i < 420; i++) {
            Rng r(seed.child("shoulder", i));
            float v = r.uniform(), out = std::abs(r.normal(0, .45f));
            bool mid = r.chance(.2f), left = r.chance(.5f);
            Vec3 q = lane(mid ? .5f : (left ? 0.f : 1.f), v);
            if (q.y < hi.y + .4f) continue;
            q.x += (mid ? .3f : 1) * (left ? -out : out);
            tuft(r, q, mid ? .55f : 1.f);
        }
        verge(edge, 24, 13);
        for (int i = 0; i < 6500; i++) {
            Rng r(seed.child("loose", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y);
            stone(r, {x, y, .044f}, .008f, .036f);
            if (i % 23 == 0 && gradient_noise(phase + Vec3{x, y, 0} * .6f) > .1f) tuft(r, {x, y, .03f}, .8f);
        }
        auto p = group("Foot pads", base);
        p.box({-1.2f, 1.3f, -.02f}, {1.4f, 2.6f, .3f}, concrete, .015f);
        flatten({c.x, c.y, -.02f}, {half.x + 1.2f, half.y + 1.2f}, 5);
        flatten({3.4f, hi.y + 2.6f, -.02f}, {3, 3}, 4);
        turf(60, 36, H * .92f);
    }

    void build() {
        fastener();
        makeGrating(zinc, gallery);
        lattice();
        stairs();
        deck();
        if (radome)
            bubble();
        else {
            pedestal();
            reflector();
        }
        auto l = group("Gallery lights", lamp, at(0, 0, H));
        for (int i : {1, 5}) {
            Vec3 q = polar((i + .5f) * kPi / 4, R - .05f, 1.1f);
            obstruction(l, q);
        }
        shelter();
        site();
        close(7850 * (.0108 * 4 + .02) * H + 14500 + 2350 * (6.4 * 3.1 * .4 + 4 * .85 * 1.6) + 9000);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "airport_radar_radome_tower";
    out.category = "structure.aviation";
    RadarTower t{{out, seed, env, params}};
    t.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "airport_radar_radome_tower", "structure.aviation",
    "Galvanized lattice surveillance radar tower with open-mesh ASR reflector, IFF array and optional radome",
    generate_asset)
