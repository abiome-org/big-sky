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
    // Counterclockwise star-shaped section extruded between two heights.
    void prism(const Outline& p, float z0, float z1, MaterialId id, float tint = 0) const {
        Vec2 c;
        for (auto q : p)
            c += q * (1.f / float(p.size()));
        for (size_t i = 0; i < p.size(); i++) {
            Vec2 a = p[i], b = p[(i + 1) % p.size()];
            quad({a.x, a.y, z0}, {b.x, b.y, z0}, {b.x, b.y, z1}, {a.x, a.y, z1}, id, tint);
            Mesh m;
            m.default_material = id;
            m.default_part = part;
            m.positions = {{a.x, a.y, z1}, {b.x, b.y, z1}, {c.x, c.y, z1},
                           {b.x, b.y, z0}, {a.x, a.y, z0}, {c.x, c.y, z0}};
            m.indices = {0, 1, 2, 3, 4, 5};
            add(m, {}, tint);
        }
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

struct Beacon : Kit {
    float R = .5f * clampf(params.get_float("counterpoise_diameter", 12), 9, 18);
    float deck = clampf(params.get_float("deck_height", 3.42f), 2.9f, 6);
    float cone = clampf(params.get_float("cone_height", 3.1f), 2, 5);
    bool doppler = params.get_float("doppler_ring", 1) > .5f;
    bool dme = params.get_float("dme", 1) > .5f;
    float apothem = 2.72f, wall = deck - .34f;
    float walk = R - .82f, stairAt = deg_to_rad(38);
    static constexpr float gravelZ = .05f;

    PartId base = asset.register_part("Plinth and column footings", "building.foundation");
    PartId hut = asset.register_part("Octagonal equipment shelter", "building.wall");
    PartId door = asset.register_part("Shelter door", "building.door");
    PartId vent = asset.register_part("Louvers and wall-pack cooling", "building.hvac");
    PartId steel = asset.register_part("Counterpoise framing", "structure.steel");
    PartId plate = asset.register_part("Counterpoise deck", "structure.deck");
    PartId rails = asset.register_part("Perimeter guardrail", "infrastructure.barrier");
    PartId stair = asset.register_part("Access stair", "building.stair");
    PartId dome = asset.register_part("VOR antenna housing", "navaid.antenna");
    PartId ring = asset.register_part("Doppler sideband antennas", "navaid.antenna");
    PartId lamp = asset.register_part("Obstruction and door lights", "infrastructure.light");
    PartId power = asset.register_part("Service transformer and conduit", "infrastructure.electrical");
    PartId gravel = asset.register_part("Gravel pad and access track", "ground.gravel");
    PartId grass = asset.register_part("Rough grass", "vegetation.grass");

    MaterialId white = paint("deck_white_enamel", {.63f, .63f, .6f}, .66f, .52f);
    MaterialId tread = finish("deck_nonslip_grey", B::StandingSeamSteel, {.33f, .335f, .325f}, .36f, .78f,
                              D::AsphaltPaving, .07f);
    MaterialId gel = shell("gelcoat_white", {.68f, .675f, .64f}, .7f);
    MaterialId orange = shell("gelcoat_aviation_orange", {.62f, .135f, .018f}, .6f);
    MaterialId railWhite = paint("rail_white", {.64f, .64f, .61f}, .66f);
    MaterialId railOrange = paint("rail_orange", {.6f, .13f, .018f}, .58f);
    MaterialId panel =
        finish("precast_panel", B::CastConcrete, {.36f, .345f, .305f}, .39f, .82f, D::LimeMortar, .09f);
    MaterialId footing =
        finish("poured_footing", B::CastConcrete, {.29f, .272f, .235f}, .32f, .85f, D::LimeMortar, .1f);
    MaterialId zinc = mat_id(B::GalvanizedSteel);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId green = paint("transformer_green", {.045f, .085f, .05f}, .12f, .5f);
    MaterialId grey = paint("cabinet_grey", {.3f, .31f, .31f}, .33f);
    MaterialId blue = paint("door_blue_grey", {.1f, .145f, .175f}, .2f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .8f, D::None);
    MaterialId red = tinted("beacon_red_lens", {.62f, .02f, .012f}, .7f, 1.5f);
    MaterialId stoneBed = mat_id(B::GravelRoad);

    MaterialId shell(const char* name, Vec3 rgb, float nir) {
        auto id = finish(name, B::StandingSeamSteel, rgb, nir, .38f, D::LimeMortar, .012f);
        auto m = asset.custom_materials.get(id);
        m.coat_weight = .22f * (1 - .7f * wear);
        m.coat_roughness = .22f;
        m.density_kg_m3 = 1750;
        m.combustibility = .3f;
        return asset.custom_materials.set_material(m);
    }

    size_t bolt = 0;
    void fastener() {
        Prototype p;
        p.name = "Dome head bolt and washer";
        Pen a{p.meshes.emplace_back(), plate};
        a.drum(.02f, .02f, -.004f, .003f, zinc, 10);
        a.drum(.011f, .008f, .003f, .013f, zinc, 6);
        bolt = repeat(std::move(p));
    }
    void bolted(Vec3 p, Vec3 n = Z) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        Rng r(seed.child("bolt", groups[bolt].count()));
        if (r.chance(.75f * wear * wear)) st.material_override = rust;
        groups[bolt].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), st);
    }

    Outline octagon(float ap) const {
        Outline o;
        for (int i = 0; i < 8; i++) {
            Vec3 q = polar((i + .5f) * kPi / 4, ap / std::cos(kPi / 8));
            o.push_back({q.x, q.y});
        }
        return o;
    }

    void louver(Pen f, float w, float h) {
        f.box({0, .02f, h / 2}, {w, .05f, h}, black);
        for (float s : {-1.f, 1.f}) {
            f.box({s * w / 2, .045f, h / 2}, {.05f, .09f, h + .05f}, grey, .004f);
            f.box({0, .045f, h / 2 + s * h / 2}, {w + .05f, .09f, .05f}, grey, .004f);
        }
        int n = int(h / .075f);
        for (int i = 0; i < n; i++)
            f.to(at(0, .055f, (i + .5f) * h / n) * Mat4::rotation_x(-.7f))
                .box({}, {w - .04f, .085f, .004f}, grey);
    }

    void shelter() {
        auto p = group("Equipment shelter", hut);
        p.as(base).prism(octagon(apothem + .14f), -.7f, .19f, footing);
        p.prism(octagon(apothem - .09f), .15f, wall, black);
        float face = 2 * apothem * std::tan(kPi / 8);
        for (int i = 0; i < 8; i++) {
            float a = i * kPi / 4;
            Rng r(seed.child("face", i));
            auto f = p.facing(a, polar(a, apothem));
            // Two cast lifts with a chamfered reveal between them.
            float split = 1.62f;
            bool entry = i == 2;
            for (int k = 0; k < 2; k++) {
                float lo = k ? split + .012f : .19f, hi = k ? wall - .03f : split - .012f;
                float tint = r.range(-.25f, .25f);
                if (entry) {
                    if (k)
                        for (float s : {-1.f, 1.f})
                            f.box({s * (face / 2 + .5f) / 2, -.06f, (lo + 2.3f) / 2},
                                  {face / 2 - .55f, .12f, 2.3f - lo}, panel, .008f, tint);
                    else
                        for (float s : {-1.f, 1.f})
                            f.box({s * (face / 2 + .5f) / 2, -.06f, (lo + hi) / 2},
                                  {face / 2 - .55f, .12f, hi - lo}, panel, .008f, tint);
                    if (k)
                        f.box({0, -.06f, (2.3f + hi) / 2}, {face - .05f, .12f, hi - 2.31f}, panel, .008f,
                              tint);
                } else
                    f.box({0, -.06f, (lo + hi) / 2}, {face - .05f, .12f, hi - lo}, panel, .012f, tint);
                if (!entry)
                    for (float s : {-1.f, 1.f})
                        for (float t : {.2f, .8f})
                            f.rod({s * face * .33f, -.004f, lerpf(lo, hi, t)},
                                  {s * face * .33f, .0015f, lerpf(lo, hi, t)}, .022f, footing, 14);
            }
            // Corner pilaster with a sealed joint each side.
            auto c = p.facing(a + kPi / 8, polar(a + kPi / 8, apothem / std::cos(kPi / 8)));
            c.box({0, -.05f, (wall + .19f) / 2}, {.17f, .13f, wall - .19f}, panel, .02f,
                  r.range(-.15f, .15f));
            if (entry) entrance(f);
            if (i == 4 || i == 0) louver(f.as(vent).off(-.35f, 0, 1.95f), .8f, .6f);
            if (i == 3 || i == 1) wallPack(f.as(vent).off(.1f, 0, .62f));
            if (i == 5) switchgear(f.as(power));
        }
        // Drip edge and cable collar under the counterpoise.
        p.prism(octagon(apothem + .16f), wall - .03f, wall + .1f, footing);
    }

    void entrance(Pen f) {
        auto d = f.as(door);
        d.box({0, -.05f, 1.24f}, {1.12f, .1f, 2.13f}, grey, .004f);
        d.box({0, .004f, 1.23f}, {.96f, .05f, 2.04f}, blue, .006f);
        d.box({0, .012f, 1.23f}, {.965f, .045f, .006f}, black);
        for (float z : {.45f, 1.23f, 2.01f})
            d.rod({.49f, .034f, z - .06f}, {.49f, .034f, z + .06f}, .012f, zinc, 8);
        d.box({-.39f, .035f, 1.2f}, {.06f, .015f, .22f}, zinc, .003f);
        d.rod({-.39f, .075f, 1.24f}, {-.27f, .075f, 1.24f}, .011f, zinc, 8);
        d.box({0, .034f, 1.75f}, {.34f, .004f, .22f}, railWhite);
        d.box({0, .037f, 1.8f}, {.3f, .003f, .06f}, railOrange);
        for (int i = 0; i < 3; i++)
            d.box({0, .037f, 1.735f - .028f * i}, {.26f - .05f * (i % 2), .003f, .009f}, black);
        d.box({0, .19f, 2.42f}, {1.34f, .42f, .04f}, grey, .006f);
        auto l = f.as(lamp);
        l.box({.0f, .06f, 2.6f}, {.22f, .12f, .13f}, grey, .015f);
        l.box({.0f, .085f, 2.54f}, {.17f, .1f, .03f}, railWhite, .005f);
        f.as(base).box({0, .72f, -.04f}, {1.7f, 1.4f, .4f}, footing, .015f);
    }

    void wallPack(Pen f) {
        f.box({0, .25f, .85f}, {.98f, .46f, 1.72f}, grey, .015f);
        f.box({0, .485f, 1.12f}, {.82f, .012f, .85f}, black);
        for (int i = 0; i < 17; i++)
            f.box({0, .495f, .72f + .05f * i}, {.84f, .02f, .012f}, grey);
        for (int i = 0; i < 6; i++)
            f.to(at(0, .49f, .12f + .07f * i) * Mat4::rotation_x(-.6f)).box({}, {.74f, .06f, .004f}, grey);
        f.box({0, .25f, 1.735f}, {1.03f, .54f, .035f}, grey, .006f);
        for (float s : {-1.f, 1.f})
            f.box({s * .4f, .22f, -.05f}, {.05f, .42f, .08f}, zinc);
        f.rod({.42f, .3f, -.02f}, {.42f, .3f, -.6f}, .012f, railWhite, 8);
    }

    void switchgear(Pen f) {
        f.box({-.35f, .12f, 1.35f}, {.55f, .22f, .85f}, grey, .01f);
        f.box({-.35f, .235f, 1.35f}, {.49f, .012f, .79f}, grey, .004f, .2f);
        f.box({.35f, .1f, 1.5f}, {.36f, .18f, .5f}, grey, .01f);
        f.box({.53f, .12f, 1.5f}, {.03f, .05f, .16f}, railOrange, .004f);
        for (float x : {-.45f, -.25f, .35f})
            f.rod({x, .11f, -.2f}, {x, .11f, x > 0 ? 1.26f : .94f}, .027f, zinc, 10);
        f.rod({-.35f, .11f, 1.77f}, {-.35f, .11f, wall}, .027f, zinc, 10);
        f.rod({-.17f, .11f, 1.58f}, {.17f, .11f, 1.58f}, .02f, zinc, 10);
    }

    void counterpoise() {
        auto s = group("Counterpoise framing", steel);
        const int ribs = 24;
        float under = deck - .02f;
        for (int i = 0; i < ribs; i++) {
            float a = kTwoPi * i / ribs;
            s.girder(polar(a, apothem - .2f, under - .11f), polar(a, R - .04f, under - .11f), .09f, .2f,
                     zinc);
        }
        for (float r : {R - 1.15f, .5f * (R - 1.15f + apothem) + .1f}) {
            for (int i = 0; i < ribs; i++) {
                float a = kTwoPi * i / ribs, b = kTwoPi * (i + 1) / ribs;
                s.girder(polar(a, r, under - .3f), polar(b, r, under - .3f), .1f, .18f, zinc);
            }
        }
        for (int i = 0; i < 8; i++) {
            float a = (i + .5f) * kPi / 4, r = R - 1.15f;
            Vec3 foot = polar(a, r, .22f), head = polar(a, r, under - .39f);
            auto q = s.as(base).to(Mat4::translation(polar(a, r)) * Mat4::rotation_z(a));
            q.drum(.34f, .34f, -.9f, .17f, footing, 28);
            q.drum(.33f, .3f, .17f, .2f, footing, 28);
            s.to(Mat4::translation(polar(a, r)) * Mat4::rotation_z(a))
                .box({0, 0, .211f}, {.36f, .36f, .022f}, zinc, .003f);
            for (float x : {-1.f, 1.f})
                for (float y : {-1.f, 1.f})
                    bolted(q.xf.transform_point({x * .14f, y * .14f, .222f}));
            s.rod(foot, head, .084f, zinc, 20);
            for (float e : {-1.f, 1.f}) {
                Vec3 t = polar(a + e * kHalfPi, 1);
                s.rod(head - Z * .75f, head + t * .72f + Z * .02f, .03f, zinc, 10);
            }
            s.rod(head - Z * .8f, polar(a, R - .35f, under - .2f), .03f, zinc, 10);
        }
        // Rim channel.
        s.ring(R, .012f, deck - .24f, deck + .012f, white, 96);
        s.ring(R + .06f, .06f, deck - .24f, deck - .228f, white, 96);

        auto d = group("Counterpoise deck", plate);
        const float edges[] = {.0f, 2.05f, walk - .9f, walk, R - .012f};
        for (int k = 0; k < 4; k++)
            for (int i = 0; i < ribs; i++) {
                Rng r(seed.child("sheet", k * 100 + i));
                float a0 = kTwoPi * i / ribs, a1 = kTwoPi * (i + 1) / ribs;
                float r0 = edges[k] + (k ? .004f : 0), r1 = edges[k + 1] - .004f, gap = .0035f;
                float tint = r.range(-.32f, .22f), bow = r.range(-.006f, .004f);
                Vec3 shift = r.unit_sphere() * 9;
                d.sheet(
                    k ? 8 : 6, k == 3 ? 4 : 9, k == 3 ? tread : white,
                    [&](float u, float v, SurfaceAttrs& at) {
                        float rad = std::max(.02f, lerpf(r0, r1, v));
                        float g = std::min(gap / rad, .02f);
                        float a = lerpf(a1 - g, a0 + g, u);
                        Vec3 q = polar(a, rad, deck + bow * 16 * u * (1 - u) * v * (1 - v));
                        float joint = std::exp(-28 * rad * std::min(u, 1 - u) * (a1 - a0));
                        float run = fbm(phase + Vec3{a * 11, rad * .7f, 0}, 3);
                        at.color_jitter = clampf(.35f * fbm(shift + q * 1.3f, 3) -
                                                     wear * (.45f * joint + .5f * smoothstep(.05f, .5f, run)),
                                                 -1, 1);
                        at.wear = saturate(wear * (.3f * joint + .55f * smoothstep(.1f, .55f, run)));
                        return q;
                    },
                    tint);
            }
        d.drum(R - .03f, R - .03f, deck - .012f, deck - .006f, zinc, 96);
        // Lapped cover strips double as the ground plane's bonding jumpers.
        for (int i = 0; i < ribs; i++) {
            float a = kTwoPi * i / ribs;
            d.bar(polar(a, 1.5f, deck + .004f), polar(a, walk - .02f, deck + .004f), .055f, .005f, white);
            for (float r = 1.7f; r < walk - .1f; r += .42f)
                bolted(polar(a, r, deck + .007f));
        }
        for (float r : {2.05f, walk - .9f})
            d.ring(r + .028f, .056f, deck, deck + .0045f, white, 96);
        for (int i = 0; i < ribs * 4; i++)
            bolted(polar(kTwoPi * (i + .5f) / (ribs * 4), walk - .9f, deck + .005f));
    }

    void guardrail() {
        auto g = group("Guardrail", rails);
        const int posts = 32;
        float gate = .62f / R;
        for (int i = 0; i < posts; i++) {
            float a = stairAt + gate + (kTwoPi - 2 * gate) * i / posts,
                  b = stairAt + gate + (kTwoPi - 2 * gate) * (i + 1) / posts;
            auto c = (i / 4) % 2 ? railOrange : railWhite;
            Points path;
            for (int k = 0; k <= 3; k++)
                path.push_back(polar(lerpf(a, b, k / 3.f), R - .06f, deck));
            g.rod(path[0], path[0] + Z * 1.08f, .024f, c, 10);
            g.box(path[0] + Z * .008f, {.1f, .1f, .014f}, zinc, .002f);
            for (int k = 0; k < 3; k++) {
                g.rod(path[k] + Z * 1.08f, path[k + 1] + Z * 1.08f, .024f, c, 8);
                g.rod(path[k] + Z * .57f, path[k + 1] + Z * .57f, .018f, c, 8);
                g.bar(path[k] + Z * .06f, path[k + 1] + Z * .06f, .005f, .1f, c);
            }
        }
        Vec3 last = polar(stairAt - gate, R - .06f, deck);
        g.rod(last, last + Z * 1.08f, .024f, railWhite, 10);

        makeGrating(zinc, stair);
        auto s = group("Access stair", stair);
        Vec3 head = polar(stairAt, R + .02f, deck),
             foot = polar(stairAt, R + .02f + (deck - .15f) * .92f, .15f);
        flight(s, foot, head, .96f, zinc, railOrange);
        auto pad = s.as(base).to(Mat4::translation(polar(stairAt, length(Vec2{foot.x, foot.y}) + .32f)) *
                                 Mat4::rotation_z(stairAt));
        pad.box({0, 0, -.05f}, {1.5f, 1.5f, .4f}, footing, .02f);
    }

    void antenna() {
        auto a = group("VOR antenna housing", dome, at(0, 0, deck));
        a.drum(1.62f, 1.62f, 0, .03f, zinc, 64);
        a.ring(1.5f, .05f, .02f, .2f, zinc, 64);
        for (int i = 0; i < 32; i++)
            bolted(polar(kTwoPi * i / 32, 1.56f, deck + .03f));
        auto radius = [&](float t) {
            // Skirted cone, gently concave, closing in a blunt cap.
            float body = 1.44f - .98f * std::pow(t, .86f);
            float cap = t > .94f ? std::sqrt(std::max(0.f, 1 - std::pow((t - .94f) / .06f, 2.f))) : 1;
            return body * std::max(.02f, cap);
        };
        const int bands = 7;
        for (int k = 0; k < bands; k++) {
            Rng r(seed.child("band", k));
            float t0 = float(k) / bands, t1 = float(k + 1) / bands, tint = r.range(-.12f, .12f);
            a.sheet(
                72, k == bands - 1 ? 16 : 6, k % 2 ? orange : gel,
                [&](float u, float v, SurfaceAttrs& at) {
                    float t = lerpf(t0, t1, v), th = u * kTwoPi;
                    Vec3 q = polar(th, radius(t), .12f + cone * t);
                    float run = fbm(phase + Vec3{std::cos(th) * 9, std::sin(th) * 9, t * 1.3f}, 3);
                    at.color_jitter = clampf(
                        -.55f * wear * smoothstep(0, .5f, run) - .3f * wear * std::exp(-t * 14), -1, 1);
                    at.wear = .35f * wear * smoothstep(.05f, .5f, run);
                    return q;
                },
                tint);
            if (k) {
                float r0 = radius(t0) + .012f;
                a.ring(r0, .03f, .12f + cone * t0 - .012f, .12f + cone * t0 + .012f, k % 2 ? gel : orange,
                       72);
            }
        }
        for (int i = 0; i < 4; i++) {
            // Moulded panel joints run up the housing.
            float th = kPi / 4 + i * kHalfPi;
            for (int k = 0; k < 2 * bands - 1; k++) {
                float t0 = .5f * k / bands, t1 = .5f * (k + 1) / bands;
                a.bar(polar(th, radius(t0) + .004f, .12f + cone * t0),
                      polar(th, radius(t1) + .004f, .12f + cone * t1), .05f, .012f, k / 2 % 2 ? orange : gel,
                      polar(th, 1));
            }
        }
        float top = .12f + cone;
        if (dme) {
            a.drum(.13f, .11f, top - .06f, top + .1f, zinc, 20);
            a.drum(.062f, .058f, top + .1f, top + 1.55f, gel, 20);
            a.drum(.058f, .012f, top + 1.55f, top + 1.61f, gel, 20);
            for (float z : {.42f, .84f, 1.26f})
                a.off(0, 0, top + z).drum(.066f, .066f, 0, .03f, grey, 20);
        }
        auto l = a.as(lamp);
        for (float s : {-1.f, 1.f}) {
            Vec3 foot = polar(.4f, s * .27f, top - .26f);
            l.rod(foot, foot + Z * .5f, .016f, zinc, 8);
            l.off(foot.x, foot.y, foot.z + .5f).drum(.05f, .05f, 0, .05f, grey, 14);
            l.off(foot.x, foot.y, foot.z + .55f).drum(.032f, .032f, 0, .1f, railOrange, 14);
            l.off(foot.x, foot.y, foot.z + .55f).sheet(16, 8, red, [](float u, float v, SurfaceAttrs&) {
                float t = v * kHalfPi;
                Vec3 q = polar(u * kTwoPi, .052f * std::cos(t * .98f));
                q.z = .13f * std::sin(t);
                return q;
            });
        }
    }

    void sidebands() {
        if (!doppler) return;
        Prototype p;
        p.name = "Alford loop under a weather cover";
        Pen a{p.meshes.emplace_back(), ring};
        a.box({0, 0, .008f}, {.24f, .24f, .016f}, zinc, .003f);
        a.drum(.036f, .036f, .01f, .42f, gel, 14);
        a.drum(.075f, .19f, .38f, .43f, gel, 28);
        a.sheet(28, 8, gel, [](float u, float v, SurfaceAttrs&) {
            float t = v * kHalfPi;
            Vec3 q = polar(u * kTwoPi, .19f * std::cos(t * .995f));
            q.z = .43f + .085f * std::sin(t);
            return q;
        });
        a.ring(.195f, .02f, .418f, .438f, grey, 28);
        a.box({.1f, 0, .09f}, {.09f, .07f, .11f}, grey, .008f);
        size_t loop = repeat(std::move(p));
        const int n = 48;
        float r = walk - .36f;
        auto& cable = wires("Sideband feeders", ring, black);
        for (int i = 0; i < n; i++) {
            float t = kTwoPi * (i + .5f) / n;
            Rng rng(seed.child("loop", i));
            float lean = env.wind_damage > .3f && rng.chance(.3f * env.wind_damage)
                             ? rng.range(.2f, .9f)
                             : rng.range(-.012f, .012f);
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.88f, 1.04f));
            groups[loop].add(Mat4::translation(polar(t, r, deck)) * Mat4::rotation_z(t + kPi) *
                                 Mat4::rotation_x(lean),
                             st);
            cable.add_strand({polar(t, r - .15f, deck + .07f), polar(t, r - .22f, deck + .025f),
                              polar(t, r - .36f, deck + .02f)},
                             {.008f, .008f, .008f});
        }
        auto d = group("Feeder raceway", ring);
        for (int i = 0; i < 72; i++) {
            float t0 = kTwoPi * i / 72, t1 = kTwoPi * (i + 1) / 72;
            d.bar(polar(t0, r - .43f, deck + .035f), polar(t1, r - .43f, deck + .035f), .13f, .06f, grey, Z,
                  .004f);
        }
        for (int i = 0; i < 4; i++) {
            float t = kPi / 4 + i * kHalfPi + .07f;
            d.bar(polar(t, 1.6f, deck + .035f), polar(t, r - .45f, deck + .035f), .13f, .06f, grey, Z, .004f);
        }
    }

    void monitorPole(float a, float r) {
        auto p = group("Field monitor", ring, Mat4::translation(polar(a, r)) * Mat4::rotation_z(a + kPi));
        p.as(base).drum(.2f, .2f, -.6f, .09f, footing, 20);
        p.drum(.05f, .042f, .05f, 3.1f, gel, 14);
        p.box({0, 0, 2.2f}, {.012f, .012f, .012f}, zinc);
        p.rod({0, -.62f, 3.02f}, {0, .62f, 3.02f}, .014f, zinc, 8);
        for (float s : {-1.f, 1.f})
            p.rod({.0f, s * .62f, 3.02f}, {.0f, s * .3f, 3.1f}, .008f, zinc, 8);
        p.box({.09f, 0, 1.35f}, {.13f, .26f, .36f}, grey, .01f);
        p.rod({.07f, 0, .02f}, {.07f, 0, 1.18f}, .018f, zinc, 8);
        for (int i = 0; i < 3; i++)
            p.drum(.0525f, .0515f, .5f + i * .9f, .8f + i * .9f, orange, 14);
    }

    void service() {
        // Pad-mounted transformer, away from the stair.
        auto p =
            group("Pad-mounted transformer", power,
                  Mat4::translation(polar(deg_to_rad(208), R + 1.05f)) * Mat4::rotation_z(deg_to_rad(28)));
        p.as(base).box({0, 0, -.06f}, {1.6f, 1.5f, .42f}, footing, .02f);
        p.box({0, 0, .68f}, {1.12f, 1.02f, 1.06f}, green, .025f);
        p.box({0, 0, 1.225f}, {1.17f, 1.07f, .05f}, green, .012f);
        p.box({-.569f, 0, .7f}, {.02f, .92f, .94f}, green, .008f, .15f);
        p.box({-.582f, .0f, .7f}, {.01f, .008f, .94f}, black);
        p.box({-.585f, .2f, .92f}, {.006f, .2f, .15f}, railOrange);
        for (int i = 0; i < 9; i++)
            p.box({.61f, -.4f + .1f * i, .68f}, {.11f, .02f, .8f}, green);
        monitorPole(deg_to_rad(112), R + 1.6f);
        monitorPole(deg_to_rad(284), R + 1.6f);
        // Ground rods bonded to the ring conductor.
        auto& c = wires("Lightning down conductors", steel, rust);
        for (int i = 0; i < 4; i++) {
            float a = (2 * i + .5f) * kPi / 4 + .03f, r = R - 1.05f;
            c.add_strand({polar(a, r, deck - .4f), polar(a, r, deck * .6f), polar(a, r, .3f),
                          polar(a, r + .1f, .06f), polar(a, r + .5f, -.05f)},
                         {.007f, .007f, .007f, .007f, .007f});
        }
    }

    void site() {
        makeGround(gravel, grass);
        auto g = group("Gravel pad", gravel);
        float pad = R + 2.3f, reach = R + (deck - .15f) * .92f + 1.5f;
        auto edge = bed(g, gravelZ, stoneBed, [&](float t) {
            // Bulge toward the landing at the foot of the stair.
            float d = std::remainder(t - stairAt, kTwoPi);
            return lerpf(pad, reach, std::exp(-std::pow(d / .24f, 2.f)));
        });
        // The track leaves downhill of the shelter with two compacted ruts.
        const float heading = deg_to_rad(-24), far = pad + 5.4f;
        auto lane = [&](float u, float v) {
            float s = lerpf(pad - 1.2f, far, v), w = 1.75f + 1.6f * std::exp(-(s - pad + 1.2f) * .9f);
            w += .16f * fbm(phase + Vec3{s * .9f, u < .5f ? 3.f : 9.f, 0}, 3);
            return Vec3{s, (.5f - u) * 2 * w + .9f * std::sin((s - pad) * .13f), 0};
        };
        auto t = g.turn(heading);
        t.sheet(28, 90, stoneBed, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q = lane(u, v);
            float off = std::abs(2 * u - 1) * 1.75f;
            float rut = std::exp(-std::pow((off - .86f) / .22f, 2.f)),
                  crown = std::exp(-std::pow(off / .3f, 2.f));
            q.z = .045f - .05f * rut + .012f * fbm(phase + q * 2, 3) - .13f * smoothstep(1.35f, 1.75f, off) -
                  .06f * smoothstep(.93f, 1, v);
            a.color_jitter = clampf(.6f * fbm(phase + q * 1.1f, 3) + .3f * rut - .5f * crown, -1, 1);
            a.moisture = .5f * env.moisture * rut;
            return q;
        });
        for (int i = 0; i < 600; i++) {
            Rng r(seed.child("median", i));
            float v = r.uniform(), spread = r.normal(0, .17f);
            bool side = r.chance(.62f);
            float u = side ? (r.chance(.5f) ? -.02f : 1.02f) : .5f;
            Vec3 q = lane(u, v) + Vec3{0, side ? (u > .5f ? -1 : 1) * std::abs(spread) * 1.8f : spread, .02f};
            q = t.xf.transform_point(q);
            if (length(Vec2{q.x, q.y}) > pad + .2f) tuft(r, q, side ? 1.f : .6f);
        }
        for (int i = 0; i < 4600; i++) {
            Rng r(seed.child("loose", i));
            Vec2 d = r.disk();
            Vec3 q{d.x * pad, d.y * pad, gravelZ - .004f};
            if (length(d) * pad < apothem + .3f) continue;
            stone(r, q, .007f, .034f);
            if (i % 29 == 0 && length(d) > .55f && env.weathering > .25f) tuft(r, q, .5f);
        }
        std::erase_if(edge, [&](Vec2 q) {
            Vec3 d = polar(-heading, 1);
            return (q.x * d.x - q.y * d.y) > pad * .955f;
        });
        for (size_t i = 0; i + 1 < edge.size(); i++)
            margin(edge[i], edge[i + 1], i);

        flatten({0, 0, -.02f}, {pad + .8f, pad + .8f}, 4.5f);
        flatten(polar(heading, (pad + far) * .5f, -.02f), {(far - pad) * .5f + .6f, 3}, 4, 0, heading);
        turf(48, 24, deck * .85f);
    }
    void margin(Vec2 a, Vec2 b, size_t key) {
        Vec2 d = b - a;
        if (length(d) > 2) return;
        Vec3 n = normalize(Vec3{a.x, a.y, 0});
        Rng r(seed.child("margin", key));
        for (int k = 0; k < 40; k++) {
            float t = r.uniform(), e = r.normal(.05f, .3f);
            Vec2 q = a + d * t;
            stone(r, Vec3{q.x, q.y, -.01f} + n * e, .008f, .038f);
        }
        for (int k = 0; k < 26; k++) {
            float t = r.uniform(), e = std::abs(r.normal(0, .62f)) - .05f;
            Vec2 q = a + d * t;
            Vec3 at = Vec3{q.x, q.y, -.01f} + n * e;
            if (gradient_noise(phase + at * 1.1f) > -.15f) tuft(r, at);
        }
    }

    void build() {
        fastener();
        shelter();
        counterpoise();
        guardrail();
        antenna();
        sidebands();
        service();
        site();
        close(2350.0 * 8 * 2.25 * .16 * wall + 7850 * .006 * kPi * R * R + 9500);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "vor_dme_navigation_beacon";
    out.category = "structure.aviation";
    Beacon b{{out, seed, env, params}};
    b.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "vor_dme_navigation_beacon", "structure.aviation",
    "Doppler VOR/DME station with an elevated white counterpoise, banded antenna cone and octagonal shelter",
    generate_asset)
