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
    void drumAt(Vec3 p, float r, float h, MaterialId id) const {
        // Domed bollard, set below grade.
        off(p.x, p.y, p.z).drum(r, r, -.3f, h, id, 18);
        off(p.x, p.y, p.z + h).drum(r, r * .55f, 0, r * .45f, id, 18);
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
    // Flat marking of constant width, mitred along a polyline.
    void ribbon(const Outline& p, float w, float z, MaterialId id, bool closed = false) const {
        int n = int(p.size()), last = closed ? n : n - 1;
        auto edge = [&](int i, float s) {
            Vec2 a = p[closed ? (i + n - 1) % n : std::max(0, i - 1)], b = p[i % n],
                 c = p[closed ? (i + 1) % n : std::min(n - 1, i + 1)];
            Vec3 u = normalize(Vec3{b.x - a.x, b.y - a.y, 0}), v = normalize(Vec3{c.x - b.x, c.y - b.y, 0});
            if (!closed && i == 0) u = v;
            if (!closed && i == n - 1) v = u;
            Vec3 t = normalize(u + v), side{-t.y, t.x, 0};
            return Vec3{b.x, b.y, z} + side * (s * w * .5f / std::max(.35f, dot(t, u)));
        };
        for (int i = 0; i < last; i++)
            quad(edge(i, -1), edge(i + 1, -1), edge(i + 1, 1), edge(i, 1), id);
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

    // Jointed paving. Stain returns darkening and wetness at a plan position.
    template <class F>
    void paving(Pen p, Vec2 lo, Vec2 hi, float pitch, float z, MaterialId id, MaterialId joint, F stain) {
        Vec2 size = hi - lo;
        int nx = std::max(1, int(std::round(size.x / pitch))),
            ny = std::max(1, int(std::round(size.y / pitch)));
        float w = size.x / nx, d = size.y / ny;
        p.box({(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, z * .5f - .18f},
              {size.x - .02f, size.y - .02f, z + .35f}, joint);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("slab", j * 1000 + i));
                float tone = r.range(-.3f, .3f), lift = r.range(-.002f, .002f);
                Vec2 c{lo.x + (i + .5f) * w, lo.y + (j + .5f) * d};
                auto q = p.off(c.x, c.y, 0);
                int k = std::clamp(int(w * 2.4f), 3, 16);
                q.sheet(k, k, id, [&](float u, float v, SurfaceAttrs& a) {
                    Vec3 local{(u - .5f) * (w - .014f), (v - .5f) * (d - .014f), z + lift};
                    Vec2 s = stain(c.x + local.x, c.y + local.y);
                    a.color_jitter =
                        clampf(tone + .4f * fbm(phase + Vec3{c.x + local.x, c.y + local.y, 0} * .7f, 3) - s.x,
                               -1, 1);
                    a.moisture = s.y;
                    return local;
                });
                for (float e : {-1.f, 1.f}) {
                    q.box({e * (w - .02f) * .5f, 0, z - .1f}, {.006f, d - .014f, .196f}, id);
                    q.box({0, e * (d - .02f) * .5f, z - .1f}, {w - .014f, .006f, .196f}, id);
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

struct ControlTower : Kit {
    float H = clampf(params.get_float("height", 34), 24, 60); // Cab roof plus radome base
    int N = params.get_float("cab_sides", 12) < 10 ? 8 : 12;
    float roofZ = H - 1.7f, glassTop = roofZ - .62f, sill = glassTop - 2.85f, cabZ = sill - .82f;
    float junction = cabZ - 2.75f, shaft = junction - 1.75f;
    float r0 = 3.55f, r1 = 2.85f;                // Shaft apothem at grade and at the flare
    float cab = 4.3f, lean = .84f, walk = 5.95f; // Cab apothem, glass overhang, catwalk edge
    float half = std::tan(kPi / float(N));
    static constexpr float coreX = -5.05f, coreY = -.35f, coreW = 3.5f, coreD = 4.7f;
    float coreH = shaft - .9f;
    static constexpr float ax0 = 2.3f, ax1 = 15.6f, ay0 = -5.9f, ay1 = 3.9f, eave = 4.25f, floorZ = .16f;

    PartId base = asset.register_part("Raft and plinth", "building.foundation");
    PartId stem = asset.register_part("Ribbed precast shaft", "building.wall");
    PartId core = asset.register_part("Stair and elevator core", "building.stair");
    PartId flare = asset.register_part("Flared cab support and junction level", "building.wall");
    PartId annex = asset.register_part("Base mechanical annex", "building.wall");
    PartId trim = asset.register_part("Mullions, sills and copings", "building.window_frame");
    PartId glazing = asset.register_part("Glare-reducing glazing", "building.glass");
    PartId rooms = asset.register_part("Cab consoles and interiors", "building.interior");
    PartId cover = asset.register_part("Roof membranes", "building.roof");
    PartId deckPart = asset.register_part("Cab catwalk", "structure.deck");
    PartId rails = asset.register_part("Guardrail", "infrastructure.barrier");
    PartId radar = asset.register_part("Surface movement radar radome", "radar.radome");
    PartId whip = asset.register_part("VHF and UHF antennas", "infrastructure.antenna");
    PartId lamp = asset.register_part("Obstruction and area lights", "infrastructure.light");
    PartId hvac = asset.register_part("Rooftop and yard plant", "building.hvac");
    PartId door = asset.register_part("Doors", "building.door");
    PartId drains = asset.register_part("Scuppers and leaders", "building.drainage");
    PartId walkPart = asset.register_part("Walks and curbs", "ground.sidewalk");
    PartId lot = asset.register_part("Staff parking", "ground.asphalt");
    PartId gravel = asset.register_part("Gravel margin", "ground.gravel");
    PartId grass = asset.register_part("Rough grass", "vegetation.grass");

    MaterialId precast =
        finish("ribbed_precast", B::CastConcrete, {.4f, .375f, .32f}, .43f, .84f, D::LimeMortar, .07f);
    MaterialId rib =
        finish("precast_rib", B::CastConcrete, {.45f, .425f, .365f}, .48f, .83f, D::LimeMortar, .07f);
    MaterialId poured =
        finish("poured_plinth", B::CastConcrete, {.27f, .255f, .22f}, .3f, .86f, D::LimeMortar, .1f);
    MaterialId paver =
        finish("broomed_walk", B::CastConcrete, {.31f, .295f, .255f}, .34f, .86f, D::AsphaltPaving, .1f);
    MaterialId panel = paint("cab_panel_white", {.56f, .565f, .55f}, .6f, .42f);
    MaterialId accent = paint("fascia_slate", {.075f, .1f, .125f}, .16f, .42f);
    MaterialId bronze = paint("mullion_dark", {.032f, .034f, .036f}, .06f, .38f);
    MaterialId zinc = mat_id(B::GalvanizedSteel);
    MaterialId dull = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .55f,
                             D::CorrugatedMetal, .05f, .7f);
    MaterialId yellow = paint("safety_yellow", {.68f, .39f, .02f}, .62f);
    MaterialId white = paint("equipment_white", {.62f, .62f, .59f}, .66f);
    MaterialId orange = paint("aviation_orange", {.6f, .125f, .017f}, .58f);
    MaterialId grey = paint("equipment_grey", {.27f, .285f, .29f}, .3f);
    MaterialId desk = paint("console_laminate", {.13f, .12f, .105f}, .2f, .5f);
    MaterialId screen = display();
    MaterialId black = finish("shadow_black", B::DarkInterior, {.018f, .018f, .018f}, .024f, .85f, D::None);
    MaterialId carpet = finish("cab_carpet", B::DarkInterior, {.05f, .055f, .065f}, .09f, .95f, D::None);
    MaterialId membrane =
        finish("cab_membrane", B::DarkInterior, {.5f, .5f, .47f}, .51f, .7f, D::MembraneRoof, .06f);
    MaterialId gel =
        finish("radome_gelcoat", B::StandingSeamSteel, {.69f, .69f, .66f}, .72f, .4f, D::LimeMortar, .01f);
    MaterialId solar = tinted("cab_green_glass", {.63f, .78f, .69f}, .42f, 1.52f);
    MaterialId window = tinted("office_glass", {.4f, .5f, .5f}, .28f, 1.73f);
    MaterialId red = tinted("beacon_red_lens", {.62f, .02f, .012f}, .7f, 1.5f);
    MaterialId asphalt = mat_id(B::AsphaltWeathered);
    MaterialId joint = finish("joint_sealant", B::DarkInterior, {.06f, .055f, .048f}, .08f, .9f, D::None);
    MaterialId pads =
        finish("walkway_pad", B::DarkInterior, {.24f, .24f, .225f}, .26f, .88f, D::AsphaltPaving, .08f);
    MaterialId line = marking("edge_paint", {.6f, .6f, .56f}, .62f);
    MaterialId stoneBed = mat_id(B::GravelRoad);

    MaterialId display() {
        auto id = paint("console_display", {.022f, .05f, .075f}, .05f, .2f);
        auto m = asset.custom_materials.get(id);
        m.coat_weight = .6f;
        m.coat_roughness = .05f;
        return asset.custom_materials.set_material(m);
    }
    // The renderer scuffs materials with this name as thermoplastic striping.
    MaterialId marking(const char* name, Vec3 rgb, float nir) {
        return finish(name, B::AsphaltWeathered, rgb, nir, .7f, D::None, 0);
    }

    // Horizontal runs around an N-gon at a given apothem.
    void hoop(Pen p, float ap, float z, float depth, float h, MaterialId id) {
        for (int i = 0; i < N; i++) {
            auto f = p.facing(kHalfPi + i * kTwoPi / N, polar(kHalfPi + i * kTwoPi / N, ap, z));
            f.box({0, -depth * .5f, 0}, {2 * ap * half + .004f, depth, h}, id, .004f);
        }
    }
    Outline gon(float ap) const {
        Outline o;
        for (int i = 0; i < N; i++) {
            Vec3 q = polar(kHalfPi + (i + .5f) * kTwoPi / N, ap / std::cos(kPi / N));
            o.push_back({q.x, q.y});
        }
        return o;
    }
    Vec3 node(int i, float ap, float z) const {
        return polar(kHalfPi + (i + .5f) * kTwoPi / N, ap / std::cos(kPi / N), z);
    }

    void column() {
        auto p = group("Precast shaft", stem);
        const float c = 1 / std::cos(kPi / 8), t = std::tan(kPi / 8);
        int lifts = std::max(4, int(std::round((shaft - .5f) / 3.05f)));
        float dz = (shaft - .5f) / lifts;
        auto ap = [&](float z) { return lerpf(r0, r1, saturate(z / shaft)); };
        Outline foot;
        for (int i = 0; i < 8; i++) {
            Vec3 q = polar((i + .5f) * kPi / 4, (r0 + .42f) * c);
            foot.push_back({q.x, q.y});
        }
        p.as(base).prism(foot, -1.4f, .5f, poured);
        for (int i = 0; i < 8; i++) {
            float a = i * kPi / 4;
            for (int k = 0; k < lifts; k++) {
                float z0 = .5f + k * dz + .01f, z1 = z0 + dz - .02f;
                Rng r(seed.child("lift", i * 64 + k));
                float tint = r.range(-.22f, .22f);
                auto f = p.facing(a, {});
                f.sheet(
                    16, 14, precast,
                    [&](float u, float v, SurfaceAttrs& s) {
                        float z = lerpf(z0, z1, v), w = 2 * ap(z) * t;
                        float rim = std::min({u * w, (1 - u) * w, v * dz, (1 - v) * dz});
                        Vec3 q{(.5f - u) * w, ap(z) - .035f * (1 - smoothstep(0, .045f, rim)), z};
                        float run = fbm(phase + Vec3{q.x * 5 + i * 7, z * .22f, 0}, 3);
                        float below = std::exp(-(shaft - z) * .35f) + .55f * std::exp(-(z - .5f) * .9f);
                        s.color_jitter = clampf(.3f * fbm(phase + q * .8f + Vec3{i * 5.f, 0, 0}, 3) -
                                                    wear * (.55f * smoothstep(.05f, .5f, run) + .4f * below),
                                                -1, 1);
                        s.wear = .4f * wear * (smoothstep(.1f, .5f, run) + below);
                        return q;
                    },
                    tint);
                // Three standing ribs per facet, broken at the lift joints.
                for (float x : {-.29f, 0.f, .29f}) {
                    bool slot = x == 0 && (i == 2 || i == 1 || i == 6) && k % 2 == 1;
                    if (slot) continue;
                    Vec3 b{x * 2 * ap(z0) * t, ap(z0) + .04f, z0}, d{x * 2 * ap(z1) * t, ap(z1) + .04f, z1};
                    f.bar(b, d, .17f, .16f, rib, Y, .022f);
                }
                if ((i == 2 || i == 1 || i == 6) && k % 2 == 1)
                    slit(f, .5f * (z0 + z1), ap(.5f * (z0 + z1)), (ap(z1) - ap(z0)) / dz);
                Vec3 b = polar(a + kPi / 8, ap(z0) * c + .02f, z0),
                     d = polar(a + kPi / 8, ap(z1) * c + .02f, z1);
                p.bar(b, d, .42f, .3f, rib, polar(a + kPi / 8, 1), .035f);
            }
        }
        // Capital ring beneath the flare.
        for (int i = 0; i < 8; i++) {
            auto f = p.facing(i * kPi / 4, polar(i * kPi / 4, r1 + .22f));
            f.box({0, -.2f, shaft - .16f}, {2 * (r1 + .22f) * t, .42f, .34f}, rib, .025f);
        }
        // Entrance at the foot of the shaft.
        auto e = p.facing(kHalfPi, {0, ap(1.4f) + .1f, 0});
        e.as(annex).box({0, .02f, 1.62f}, {2.5f, .34f, 3.2f}, rib, .02f);
        entrance(e.off(0, .2f, floorZ));
    }

    void slit(Pen f, float z, float y, float slope) {
        auto s = f.to(at(0, y, z) * Mat4::rotation_x(-std::atan(slope)));
        s.as(rooms).box({0, .015f, 0}, {.5f, .01f, 1.9f}, black);
        for (float e : {-1.f, 1.f}) {
            s.as(trim).box({e * .31f, .05f, 0}, {.13f, .2f, 2.12f}, rib, .015f);
            s.as(trim).box({0, .05f, e * 1.f}, {.62f, .22f, .13f}, rib, .015f);
            s.as(trim).box({e * .235f, .05f, 0}, {.035f, .06f, 1.88f}, bronze);
        }
        s.as(trim).box({0, .05f, 0}, {.47f, .05f, .035f}, bronze);
        s.as(glazing).quad({.24f, .045f, -.94f}, {-.24f, .045f, -.94f}, {-.24f, .045f, .94f},
                           {.24f, .045f, .94f}, window);
    }

    void entrance(Pen f) {
        auto t = f.as(trim);
        f.as(rooms).box({0, .0f, 1.2f}, {1.9f, .02f, 2.4f}, black);
        for (float x : {-.96f, 0.f, .96f})
            t.box({x, .05f, 1.2f}, {.06f, .1f, 2.4f}, bronze, .004f);
        for (float z : {.05f, 2.12f, 2.4f})
            t.box({0, .05f, z}, {1.96f, .1f, z < .1f ? .16f : .06f}, bronze, .004f);
        f.as(glazing).quad({.95f, .04f, .1f}, {-.95f, .04f, .1f}, {-.95f, .04f, 2.38f}, {.95f, .04f, 2.38f},
                           window);
        for (float x : {-.09f, .09f})
            f.as(door).rod({x, .13f, .85f}, {x, .13f, 1.3f}, .014f, zinc, 10);
        auto c = f.as(annex);
        c.box({0, .82f, 2.72f}, {2.9f, 1.75f, .16f}, accent, .012f);
        c.box({0, .82f, 2.63f}, {2.7f, 1.6f, .02f}, panel);
        for (float x : {-1.2f, 1.2f})
            c.rod({x, 1.5f, 2.78f}, {x, .12f, 3.4f}, .016f, zinc, 8);
    }

    // Lift shaft and egress stair behind a full-height glazed slot.
    void stairCore() {
        auto p = group("Stair and elevator core", core, at(coreX, coreY, 0));
        p.as(base).box({0, 0, -.45f}, {coreW + .5f, coreD + .5f, 1.9f}, poured, .02f);
        const float slot = 1.25f, top = coreH;
        int lifts = std::max(3, int(std::round((top - .5f) / 3.05f)));
        float dz = (top - .5f) / lifts;
        for (int side = 0; side < 4; side++) {
            float a = side * kHalfPi, w = side % 2 ? coreW : coreD, out = side % 2 ? coreD / 2 : coreW / 2;
            auto f = p.facing(a, polar(a, out));
            bool glassy = side == 1;
            for (int k = 0; k < lifts; k++) {
                float z0 = .5f + k * dz;
                Rng r(seed.child("core", side * 64 + k));
                float tint = r.range(-.2f, .2f);
                auto slab = [&](float x, float pw) {
                    f.box({x, -.11f, z0 + dz * .5f}, {pw, .1f, dz - .02f}, precast, .01f, tint);
                    f.sheet(
                        int(pw * 4) + 2, 10, precast,
                        [&](float u, float v, SurfaceAttrs& s) {
                            Vec3 q{x + (.5f - u) * (pw - .02f), 0, z0 + .01f + v * (dz - .02f)};
                            float rim = std::min({u, 1 - u}) * pw, sag = std::min(v, 1 - v) * dz;
                            q.y = -.06f * (1 - smoothstep(0, .05f, std::min(rim, sag)));
                            float run = fbm(phase + Vec3{q.x * 4.3f + side * 9, q.z * .25f, 2}, 3);
                            float below = std::exp(-(top - q.z) * .6f) + .5f * std::exp(-(q.z - .5f) * .9f);
                            s.color_jitter =
                                clampf(.3f * fbm(phase + q * .7f, 3) -
                                           wear * (.55f * smoothstep(.05f, .5f, run) + .4f * below),
                                       -1, 1);
                            s.wear = .4f * wear * (smoothstep(.1f, .5f, run) + below);
                            return q;
                        },
                        tint);
                };
                if (glassy) {
                    float pw = (w - slot) * .5f;
                    for (float s : {-1.f, 1.f})
                        slab(s * (slot + pw) * .5f, pw - .015f);
                } else {
                    for (float s : {-1.f, 1.f})
                        slab(s * w * .25f, w * .5f - .015f);
                    for (float s : {-.375f, -.125f, .125f, .375f})
                        f.box({s * w, .035f, z0 + dz * .5f}, {.17f, .16f, dz - .03f}, rib, .022f, tint);
                }
            }
            // Joints between lifts read as dark sealed recesses.
            if (!glassy) f.box({0, -.12f, .5f + (top - .5f) * .5f}, {w - .1f, .05f, top - .55f}, joint);
            f.box({0, -.12f, top + .28f}, {w + (side % 2 ? 0.f : .0f), .24f, .6f}, precast, .012f);
            f.as(trim).box({0, -.1f, top + .6f}, {w + .12f, .36f, .05f}, accent, .006f);
        }
        auto f = p.facing(kHalfPi, {0, coreD / 2, 0});
        f.as(rooms).box({0, -1.9f, top * .5f}, {slot + .3f, .05f, top}, panel);
        for (float s : {-1.f, 1.f})
            f.as(rooms).box({s * (slot * .5f + .04f), -1, top * .5f}, {.05f, 1.8f, top}, panel);
        // Half landings and flights seen through the slot.
        int floors = int(top / 1.55f);
        for (int k = 0; k < floors; k++) {
            float z = .4f + k * 1.55f;
            f.as(rooms).box({0, k % 2 ? -.45f : -1.5f, z}, {slot + .2f, .8f, .18f}, poured);
            Vec3 a{(k % 2 ? 1.f : -1.f) * .3f, -.75f, z}, b{(k % 2 ? 1.f : -1.f) * .3f, -1.3f, z + 1.55f};
            if (k % 2 == 0) std::swap(a.y, b.y);
            if (k + 1 < floors) f.as(rooms).bar(a, b, .55f, .2f, poured, X);
            f.as(rails).rod({-slot * .5f, -.12f, z + 1}, {slot * .5f, -.12f, z + 1}, .02f, yellow, 8);
        }
        int lites = int((top - 1.2f) / 1.55f);
        float lh = (top - 1.2f) / lites;
        for (int k = 0; k < lites; k++) {
            float z0 = .7f + k * lh;
            f.as(trim).box({0, -.04f, z0}, {slot, .12f, .07f}, bronze, .004f);
            f.as(glazing).quad({slot * .5f, -.03f, z0 + .03f}, {-slot * .5f, -.03f, z0 + .03f},
                               {-slot * .5f, -.03f, z0 + lh - .03f}, {slot * .5f, -.03f, z0 + lh - .03f},
                               window);
        }
        for (float s : {-1.f, 0.f, 1.f})
            f.as(trim).box({s * slot * .5f, -.03f, .7f + (top - 1.2f) * .5f}, {.06f, .14f, top - 1.2f},
                           bronze, .004f);
        p.as(cover).box({0, 0, top + .1f}, {coreW - .3f, coreD - .3f, .1f}, membrane);
        // Lift motor room and smoke vent.
        p.as(hvac).box({.3f, -.9f, top + .55f}, {1.5f, 1.5f, .9f}, grey, .02f);
        p.as(hvac).box({.3f, -.9f, top + 1.03f}, {1.7f, 1.7f, .07f}, grey, .01f);
        p.as(hvac).box({-.7f, 1.1f, top + .4f}, {.9f, .9f, .5f}, dull, .015f);
        // Enclosed bridge at the head of the stair.
        p.box({coreW * .5f + .3f, 0, top - 1.35f}, {1.3f, 2.2f, 2.7f}, precast, .02f);
        // Leader down the shaded corner.
        p.as(drains).box({-coreW * .5f - .06f, coreD * .5f - .3f, top * .5f}, {.1f, .13f, top}, dull, .006f);
        for (float z = 1; z < top; z += 2.6f)
            p.as(drains).box({-coreW * .5f - .05f, coreD * .5f - .3f, z}, {.13f, .19f, .05f}, dull);
        auto s = p.facing(kPi, {-coreW * .5f, -1.1f, 0});
        s.as(door).box({0, .02f, 1.35f}, {1.1f, .08f, 2.2f}, grey, .005f);
        s.as(door).box({0, .05f, 1.33f}, {.94f, .06f, 2.08f}, accent, .005f);
        s.as(door).rod({.36f, .12f, 1.3f}, {.24f, .12f, 1.3f}, .012f, zinc, 8);
    }

    void support() {
        auto p = group("Cab support", flare);
        const int rows = 10;
        for (int i = 0; i < N; i++) {
            float a = kHalfPi + i * kTwoPi / N;
            auto f = p.facing(a, {});
            Rng r(seed.child("flare", i));
            float tint = r.range(-.1f, .1f);
            // Concave metal flare in two panels per facet, then the plumb junction wall.
            for (float s : {-1.f, 1.f})
                f.sheet(
                    5, rows, panel,
                    [&](float u, float v, SurfaceAttrs& at) {
                        float ap = lerpf(r1 + .06f, cab + .22f, std::pow(v, 1.45f));
                        float w = ap * half, x = s > 0 ? lerpf(w, .008f, u) : lerpf(-.008f, -w, u);
                        at.color_jitter = -.35f * wear * fbm(phase + Vec3{x * 4 + i * 3, v, 0}, 2);
                        return Vec3{x, ap, lerpf(shaft - .02f, junction, v)};
                    },
                    tint);
            float ap = cab + .22f, w = 2 * ap * half;
            f.box({0, ap - .08f, (junction + cabZ) * .5f - .1f}, {w, .06f, cabZ - junction}, joint);
            for (int k = 0; k < 2; k++) {
                float z0 = junction + .06f + k * 1.24f;
                for (float s : {-1.f, 1.f}) {
                    if (k && i % 3 == 0) continue;
                    f.box({s * w * .25f, ap - .025f, z0 + .61f}, {w * .5f - .016f, .05f, 1.22f}, panel, .008f,
                          tint + .04f * s);
                }
                if (k && i % 3 == 0) {
                    f.as(hvac).box({0, ap - .06f, z0 + .61f}, {w - .06f, .03f, 1.2f}, black);
                    for (int j = 0; j < 13; j++)
                        f.as(hvac)
                            .to(at(0, ap - .02f, z0 + .06f + j * .092f) * Mat4::rotation_x(-.7f))
                            .box({}, {w - .08f, .1f, .006f}, grey);
                    for (float s : {-1.f, 1.f})
                        f.as(hvac).box({s * (w * .5f - .03f), ap - .01f, z0 + .61f}, {.06f, .09f, 1.22f},
                                       grey);
                }
            }
            p.bar(node(i, ap + .005f, junction), node(i, ap + .005f, cabZ - .2f), .1f, .06f, panel,
                  polar(a + kPi / N, 1), .008f);
        }
        hoop(p, cab + .28f, junction + .02f, .12f, .1f, accent);
        p.prism(gon(cab + .2f), cabZ - .32f, cabZ - .05f, dull);
    }

    void catwalk() {
        // One wedge of bar grating clipped to the facet, repeated round the cab.
        const float in = cab + .1f, out = walk;
        Prototype g;
        g.name = "Catwalk grating wedge";
        Pen w{g.meshes.emplace_back(), deckPart};
        for (float y = in; y < out; y += .042f)
            w.box({0, y, -.016f}, {2 * y * half - .02f, .006f, .034f}, dull);
        for (float x = -out * half; x < out * half; x += .11f) {
            float y0 = std::max(in, std::abs(x) / half + .02f);
            if (out - y0 > .03f) w.box({x, (y0 + out) * .5f, -.002f}, {.007f, out - y0, .007f}, dull);
        }
        for (float y : {in, out})
            w.box({0, y, -.02f}, {2 * y * half - .01f, .01f, .05f}, dull);
        size_t wedge = repeat(std::move(g));
        auto s = group("Catwalk framing", deckPart);
        for (int i = 0; i < N; i++) {
            float a = kHalfPi + i * kTwoPi / N;
            groups[wedge].add(Mat4::from_basis(cross(polar(a, 1), Z), polar(a, 1), Z, {0, 0, cabZ}));
            Vec3 tip = node(i, out, cabZ - .14f), root = node(i, in - .1f, cabZ - .14f);
            s.girder(root, tip, .1f, .2f, dull);
            s.bar(node(i, in + .08f, cabZ - 1.35f), lerp(root, tip, .82f) - Z * .08f, .08f, .08f, dull);
            s.girder(node(i, out, cabZ - .14f), node(i + 1, out, cabZ - .14f), .09f, .2f, dull);
            s.girder(node(i, .5f * (in + out), cabZ - .12f), node(i + 1, .5f * (in + out), cabZ - .12f), .06f,
                     .12f, dull);
        }
        auto r = s.as(rails);
        Points loop;
        for (int i = 0; i <= N; i++)
            loop.push_back(node(i, out - .05f, cabZ));
        railing(r, loop, zinc, 1.1f);
        for (int i = 0; i < N; i++)
            r.rod(loop[i] + Z * .82f, loop[i + 1] + Z * .82f, .015f, zinc, 8);
    }

    void cabin() {
        auto p = group("Control cab", trim);
        float top = cab + lean;
        for (int i = 0; i < N; i++) {
            float a = kHalfPi + i * kTwoPi / N;
            auto f = p.facing(a, {});
            float w0 = cab * half, w1 = top * half;
            // Insulated sill wall below the glass.
            f.as(flare).box({0, cab - .07f, (cabZ + sill) * .5f}, {2 * w0 - .01f, .12f, sill - cabZ}, panel,
                            .008f);
            f.box({0, cab - .05f, sill}, {2 * w0 + .02f, .24f, .07f}, bronze, .008f);
            f.as(glazing).quad({w0, cab, sill + .03f}, {-w0, cab, sill + .03f}, {-w1, top, glassTop},
                               {w1, top, glassTop}, solar);
            p.bar(node(i, cab, sill), node(i, top, glassTop), .06f, .13f, bronze, polar(a + kPi / N, 1),
                  .01f);
            f.box({0, top - .03f, glassTop + .02f}, {2 * w1 + .02f, .16f, .09f}, bronze, .008f);
            // Mylar glare shades part drawn toward the sun.
            Rng r(seed.child("shade", i));
            float drop = r.range(.18f, .55f);
            if (r.chance(.22f)) {
                auto q = [&](float x, float t) {
                    return Vec3{x * lerpf(w1, w0, t) * .95f, lerpf(top, cab, t) - .16f,
                                lerpf(glassTop - .04f, sill, t)};
                };
                f.as(rooms).quad(q(1, drop), q(-1, drop), q(-1, 0), q(1, 0), shade);
                f.as(rooms).rod(q(-1, drop), q(1, drop), .014f, grey, 8);
            }
            // Console run with raked displays facing the controllers.
            float c = cab - .55f, cw = c * half;
            auto d = f.as(rooms);
            d.box({0, c - .3f, cabZ + .76f}, {2 * cw - .3f, .72f, .05f}, desk, .01f);
            d.box({0, c - .02f, cabZ + .4f}, {2 * cw - .1f, .08f, .76f}, desk);
            for (float x : {-.52f, .52f}) {
                auto m = d.to(at(x, c - .16f, cabZ + 1.02f) * Mat4::rotation_x(.28f));
                m.box({}, {.62f, .05f, .4f}, black, .01f);
                m.box({0, -.027f, 0}, {.58f, .006f, .36f}, screen);
                d.box({x, c - .42f, cabZ + .795f}, {.42f, .16f, .02f}, black, .004f);
            }
            if (i % 3 == 1) chair(d.off(.1f, c - 1.15f, cabZ + .02f));
        }
        auto in = p.as(rooms);
        in.prism(gon(cab - .14f), cabZ - .05f, cabZ + .02f, carpet);
        // The soffit seen through raked glass.
        in.prism(gon(top - .12f), glassTop - .02f, glassTop + .05f, desk);
        for (int i = 0; i < 4; i++) {
            Vec3 q = polar(kPi / 4 + i * kHalfPi, 2.9f);
            in.off(q.x, q.y, 0).drum(.085f, .085f, cabZ, glassTop, bronze, 18);
        }
        in.box({.6f, -.7f, cabZ + .55f}, {1.6f, 2.2f, 1.06f}, desk, .02f);
        railing(in, {{-.2f, .4f, cabZ + 1.06f}, {1.4f, .4f, cabZ + 1.06f}}, zinc, .35f, false);
        for (float x : {-1.6f, 0.f, 1.6f}) {
            in.box({x, 1.9f, glassTop - .28f}, {.9f, .06f, .5f}, black, .01f);
            in.box({x, 1.935f, glassTop - .28f}, {.84f, .008f, .44f}, screen);
        }
    }
    MaterialId shade = film();
    MaterialId film() {
        auto id = finish("glare_shade_film", B::DarkInterior, {.075f, .08f, .07f}, .12f, .5f, D::None);
        auto m = asset.custom_materials.get(id);
        m.mat_class = MaterialClass::ThinFoliage;
        m.transmittance = Spectrum12::from_rgb_and_nir({.12f, .13f, .1f}, .16f);
        return asset.custom_materials.set_material(m);
    }
    void chair(Pen c) {
        for (int i = 0; i < 5; i++)
            c.bar({0, 0, .06f}, polar(i * kTwoPi / 5, .3f, .05f), .04f, .03f, black);
        c.drum(.03f, .03f, .05f, .46f, zinc, 10);
        c.box({0, 0, .5f}, {.5f, .48f, .09f}, black, .035f);
        c.box({0, -.24f, .88f}, {.46f, .07f, .62f}, black, .03f);
    }

    void cabRoof() {
        float ap = cab + lean + .42f;
        auto p = group("Cab roof", cover);
        p.prism(gon(ap - .06f), glassTop + .06f, roofZ - .04f, panel);
        hoop(p.as(trim), ap, glassTop + .36f, .1f, .52f, accent);
        hoop(p.as(trim), ap + .03f, roofZ + .1f, .24f, .07f, panel);
        hoop(p.as(trim), ap - .02f, roofZ + .02f, .2f, .14f, panel);
        p.prism(gon(ap - .2f), roofZ - .05f, roofZ, membrane);
        // Low antenna rail inside the parapet.
        auto r = p.as(rails);
        Points loop;
        for (int i = 0; i <= N; i++)
            loop.push_back(node(i, ap - .32f, roofZ));
        railing(r, loop, zinc, 1.05f, false);

        // Surface movement radar under a gored fibreglass dome.
        const float rad = 1.32f, zc = 1.62f;
        auto d = group("ASDE radome", radar, at(-.55f, -.35f, roofZ));
        d.drum(1.02f, 1.02f, 0, .1f, grey, 40);
        d.drum(.78f, .7f, .1f, .62f, white, 40);
        for (int i = 0; i < 8; i++)
            d.turn(i * kPi / 4).box({.84f, 0, .3f}, {.2f, .03f, .42f}, white);
        d.drum(1.0f, 1.0f, .6f, .7f, grey, 40);
        for (int i = 0; i < 24; i++)
            d.turn(i * kPi / 12).box({.95f, 0, .715f}, {.03f, .03f, .03f}, zinc);
        const int gores = 10;
        for (int i = 0; i < gores; i++) {
            Rng q(seed.child("gore", i));
            d.sheet(
                10, 30, gel,
                [&](float u, float v, SurfaceAttrs& a) {
                    float phi = (i + u) * kTwoPi / gores, th = lerpf(-.79f, 1.5f, v);
                    float edge = std::min(u, 1 - u) * std::cos(th);
                    float r = rad - .012f * (1 - smoothstep(0, .05f, edge));
                    a.color_jitter = -.3f * (1 - smoothstep(0, .04f, edge)) -
                                     .3f * wear * smoothstep(.1f, .5f, fbm(phase + polar(phi, 4, th), 2));
                    Vec3 e = polar(phi, r * std::cos(th));
                    e.z = zc + r * std::sin(th);
                    return e;
                },
                q.range(-.07f, .07f));
        }
        d.off(0, 0, zc + rad - .02f).drum(.12f, .05f, 0, .05f, grey, 18);

        // Mast array on the parapet and equipment on the membrane.
        auto w = group("Antenna masts", whip, at(0, 0, roofZ));
        const float hs[] = {2.9f, 1.7f, 2.3f, 3.3f, 1.5f, 2.6f, 2.0f, 3.0f, 1.6f, 2.4f, 1.9f, 2.7f};
        for (int i = 0; i < N; i++) {
            Vec3 q = node(i, ap - .32f, 0);
            Rng r2(seed.child("whip", i));
            float bend = env.wind_damage * r2.range(0, .5f), h = hs[i % 12];
            auto m = w.to(Mat4::translation(q) * Mat4::rotation_x(bend));
            m.rod({}, {0, 0, 1.35f}, .024f, zinc, 10);
            m.box({0, 0, 1.0f}, {.09f, .09f, .06f}, zinc);
            if (i % 4 == 2) {
                // Folded dipole pair.
                for (float z : {1.5f, 2.15f}) {
                    m.rod({0, 0, 1.35f}, {0, 0, 2.5f}, .02f, zinc, 8);
                    m.rod({0, 0, z}, {.34f, 0, z}, .012f, zinc, 8);
                    m.rod({.34f, 0, z - .28f}, {.34f, 0, z + .28f}, .012f, zinc, 8);
                    m.rod({.4f, 0, z - .28f}, {.4f, 0, z + .28f}, .012f, zinc, 8);
                }
            } else {
                m.rod({0, 0, 1.3f}, {0, 0, 1.6f}, .032f, grey, 10);
                m.rod({0, 0, 1.55f}, {0, 0, 1.3f + h}, .02f, white, 10, .009f);
            }
        }
        auto h = p.as(hvac).off(2.2f, .6f, roofZ);
        h.box({0, 0, .1f}, {1.5f, 1.2f, .12f}, black);
        h.box({0, 0, .55f}, {1.36f, 1.05f, .8f}, white, .02f);
        for (int i = 0; i < 12; i++)
            h.box({0, .535f, .24f + .055f * i}, {1.2f, .015f, .014f}, grey);
        h.off(0, 0, .95f).ring(.42f, .05f, 0, .06f, grey, 32);
        h.off(0, 0, .95f).drum(.37f, .37f, 0, .02f, black, 32);
        for (int i = 0; i < 6; i++)
            h.off(0, 0, 1.0f).turn(i * kPi / 6).box({}, {.82f, .012f, .01f}, zinc);
        p.off(.3f, 2.6f, roofZ).box({0, 0, .14f}, {1.05f, .95f, .28f}, grey, .015f);
        p.off(.3f, 2.6f, roofZ).box({0, 0, .3f}, {1.13f, 1.03f, .06f}, dull, .012f);
        // Walkway pads, drains and the radar cable tray.
        for (int i = 0; i < N; i++) {
            Vec3 a = lerp(node(i, ap - 1.05f, roofZ), node(i + 1, ap - 1.05f, roofZ), .04f),
                 b = lerp(node(i, ap - 1.05f, roofZ), node(i + 1, ap - 1.05f, roofZ), .96f);
            if (i % 4 != 1) p.bar(a + Z * .012f, b + Z * .012f, .6f, .02f, pads);
        }
        for (float s : {-1.f, 1.f}) {
            p.as(drains).off(s * 3.1f, -s * 2.5f, roofZ).drum(.19f, .19f, 0, .03f, dull, 20);
            p.as(drains).off(s * 3.1f, -s * 2.5f, roofZ).drum(.12f, .06f, .03f, .15f, dull, 14);
        }
        p.as(whip).bar({.3f, -.1f, roofZ + .12f}, {1.55f, .4f, roofZ + .12f}, .22f, .07f, dull);
        p.as(whip).bar({-1.5f, .1f, roofZ + .12f}, {-3.1f, 2.f, roofZ + .12f}, .16f, .07f, dull);
        // Microwave link and light gun bracket.
        auto k = w.to(at(-3.1f, 2.1f, 0) * Mat4::rotation_z(2.3f));
        k.rod({}, {0, 0, 1.5f}, .045f, zinc, 12);
        k.to(at(.12f, 0, 1.2f) * Mat4::rotation_y(kHalfPi)).drum(.4f, .4f, 0, .24f, white, 32);
        for (float s : {-1.f, 1.f})
            beacon(p.as(lamp), {s * 1.5f - .3f, s * 2.6f, roofZ}, 3.1f);
        beacon(p.as(lamp), {-.55f, -.35f, roofZ + zc + rad}, .22f);
    }

    void beacon(Pen p, Vec3 q, float h) {
        p.rod(q, q + Z * h, h > 1 ? .036f : .02f, zinc, 10);
        auto l = p.off(q.x, q.y, q.z + h);
        l.drum(.1f, .1f, 0, .08f, grey, 18);
        l.drum(.05f, .05f, .08f, .24f, orange, 14);
        l.sheet(20, 9, red, [](float u, float v, SurfaceAttrs&) {
            Vec3 e = polar(u * kTwoPi, .095f * std::cos(v * 1.53f));
            e.z = .08f + .24f * std::sin(v * kHalfPi);
            return e;
        });
        l.ring(.105f, .012f, .07f, .1f, grey, 24);
    }

    // Punched bay with real depth behind the glass.
    void bay(Pen f, float w, bool lit, Rng& r) {
        const float s0 = 1.05f, s1 = 2.75f, t = .2f;
        float ow = w * .72f, side = (w - ow) * .5f, tint = r.range(-.18f, .18f);
        auto block = [&](float x, float z0, float z1, float bw) {
            f.box({x, -t * .5f, (z0 + z1) * .5f}, {bw - .012f, t, z1 - z0 - .012f}, precast, .01f, tint);
        };
        if (!lit) {
            block(0, floorZ, eave, w);
            for (float x : {-.3f, 0.f, .3f})
                f.box({x * w, .03f, (floorZ + eave) * .5f}, {.14f, .09f, eave - floorZ - .1f}, rib, .015f);
            return;
        }
        block(0, floorZ, s0, w);
        block(0, s1, eave, w);
        for (float e : {-1.f, 1.f})
            block(e * (ow + side) * .5f, s0, s1, side);
        f.as(trim).box({0, .02f, s0 + .01f}, {ow + .1f, .3f, .06f}, rib, .01f);
        for (float x : {-.5f, 0.f, .5f})
            f.as(trim).box({x * (ow - .05f), -.1f, (s0 + s1) * .5f}, {.05f, .08f, s1 - s0}, bronze, .003f);
        for (float z : {s0 + .05f, s1 - .03f})
            f.as(trim).box({0, -.1f, z}, {ow, .08f, .05f}, bronze, .003f);
        f.as(glazing).quad({ow * .5f, -.09f, s0 + .04f}, {-ow * .5f, -.09f, s0 + .04f},
                           {-ow * .5f, -.09f, s1}, {ow * .5f, -.09f, s1}, window);
        float blind = r.range(.1f, .8f);
        f.as(rooms).box({0, -.17f, s1 - blind * .5f}, {ow - .08f, .01f, blind}, panel);
    }

    void annexBlock() {
        auto p = group("Mechanical annex", annex);
        float cx = (ax0 + ax1) * .5f, cy = (ay0 + ay1) * .5f, w = ax1 - ax0, d = ay1 - ay0;
        p.as(base).box({cx, cy, -.32f}, {w + .16f, d + .16f, .98f}, poured, .015f);
        p.as(rooms).box({cx, cy, floorZ + .02f}, {w - .5f, d - .5f, .04f}, carpet);
        p.as(rooms).box({cx, cy - .6f, 2.2f}, {w - 4, .1f, 3.9f}, desk);
        p.as(rooms).box({cx, cy, eave - .25f}, {w - .42f, d - .42f, .1f}, desk);
        int sideBays = 3;
        for (int s = 0; s < 4; s++) {
            float a = s * kHalfPi, len = s % 2 ? w : d;
            auto f = p.facing(a, s % 2 ? Vec3{cx, s == 1 ? ay1 : ay0, 0} : Vec3{s ? ax0 : ax1, cy, 0});
            int n = s % 2 ? 5 : sideBays;
            for (int i = 0; i < n; i++) {
                Rng r(seed.child("bay", s * 16 + i));
                float x = ((i + .5f) / n - .5f) * len;
                bool plant = s == 1 && i <= 1;
                auto b = f.off(x, 0, 0);
                if (plant || (s == 3 && i % 2)) {
                    bay(b, len / n, false, r);
                    if (s == 1)
                        roller(b.as(door), i == 0);
                    else
                        louvers(b.as(hvac).off(0, .08f, 1.1f), 1.7f, 1.9f);
                } else
                    bay(b, len / n, s != 2, r);
            }
            // Parapet cap and shadow-line reveal.
            f.box({0, -.12f, eave + .27f}, {len + .02f, .26f, .55f}, rib, .015f);
            f.as(trim).box({0, -.1f, eave + .57f}, {len + .14f, .38f, .05f}, accent, .006f);
            if (s == 3)
                for (float x : {-.37f, .37f}) {
                    f.as(drains).box({x * len, .1f, eave + .05f}, {.3f, .2f, .3f}, dull, .01f);
                    f.as(drains).box({x * len, .07f, eave * .5f + .1f}, {.11f, .1f, eave - .1f}, dull, .006f);
                }
        }
        // Membrane with crickets shaded toward the scuppers.
        p.as(cover).sheet(50, 36, membrane, [&](float u, float v, SurfaceAttrs& s) {
            Vec3 q{lerpf(ax0 + .2f, ax1 - .2f, u), lerpf(ay0 + .2f, ay1 - .2f, v), 0};
            float pond =
                smoothstep(.12f, .45f, fbm(phase + q * .34f, 3)) + .7f * std::exp(-(q.y - ay0) * .8f);
            q.z = eave + .07f + .05f * v;
            s.color_jitter = clampf(-.8f * wear * pond, -1, 1);
            s.wear = .5f * wear * pond;
            s.moisture = .35f * env.moisture * pond;
            return q;
        });
        auto u = p.as(hvac).off(6.2f, -1.4f, eave + .1f);
        rooftopUnit(u, 2.9f, 1.8f, 1.5f);
        rooftopUnit(p.as(hvac).off(11.4f, -2.2f, eave + .1f), 2.3f, 1.6f, 1.3f);
        for (int i = 0; i < 3; i++) {
            auto v = p.as(hvac).off(4.6f + 3.6f * i, 2.2f, eave + .1f);
            v.drum(.2f, .16f, 0, .28f, dull, 24);
            v.drum(.3f, .3f, .3f, .38f, dull, 24);
            v.drum(.3f, .04f, .38f, .5f, dull, 24);
        }
        auto pipe = p.as(hvac);
        for (float y : {-.1f, .1f}) {
            pipe.rod({3.1f, y, eave + .32f}, {4.7f, y - 1, eave + .32f}, .06f, dull, 12);
            pipe.rod({7.7f, y - 1.6f, eave + .32f}, {10.2f, y - 2, eave + .32f}, .05f, dull, 12);
        }
        for (float x : {3.6f, 4.3f, 8.4f, 9.4f})
            pipe.box({x, x < 5 ? -.6f : -1.75f, eave + .19f}, {.12f, .6f, .16f}, black);
        p.as(cover).box({13.6f, 1.6f, eave + .3f}, {1.1f, 1, .4f}, dull, .02f);
    }
    void roller(Pen f, bool wide) {
        float w = wide ? 2.1f : 1, h = wide ? 2.9f : 2.2f;
        f.box({0, .06f, floorZ + h * .5f}, {w + .24f, .16f, h + .14f}, grey, .01f);
        f.box({0, .1f, floorZ + h * .5f}, {w, .13f, h}, accent, .004f);
        if (wide)
            for (int i = 0; i < 28; i++)
                f.box({0, .17f, floorZ + .06f + i * .1f}, {w - .04f, .018f, .06f}, accent, .006f);
        else
            f.rod({.36f, .2f, 1.25f}, {.24f, .2f, 1.25f}, .012f, zinc, 8);
        for (float s : {-1.f, 1.f})
            if (wide) f.as(rails).drumAt({s * (w * .5f + .4f), .75f, 0}, .085f, 1.1f, yellow);
    }
    void louvers(Pen f, float w, float h) {
        f.box({0, 0, h * .5f}, {w, .04f, h}, black);
        for (float s : {-1.f, 1.f})
            f.box({s * w * .5f, .04f, h * .5f}, {.06f, .12f, h + .06f}, grey, .004f);
        for (int i = 0; i < int(h / .1f); i++)
            f.to(at(0, .05f, .06f + i * .1f) * Mat4::rotation_x(-.7f)).box({}, {w, .11f, .006f}, grey);
    }
    void rooftopUnit(Pen u, float l, float d, float h) {
        u.box({0, 0, .1f}, {l - .2f, d - .2f, .2f}, black);
        u.box({0, 0, .2f + h * .5f}, {l, d, h}, white, .02f);
        u.box({0, 0, .2f + h}, {l + .06f, d + .06f, .05f}, grey, .01f);
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 3; i++)
                u.box({(i - 1) * l * .32f, s * (d * .5f + .006f), .2f + h * .5f}, {l * .3f, .014f, h - .14f},
                      white, .005f, -.1f);
        for (float x : {-l * .24f, l * .24f}) {
            u.off(x, 0, .2f + h).ring(d * .27f, .05f, 0, .09f, grey, 36);
            u.off(x, 0, .2f + h).drum(d * .24f, d * .24f, .02f, .04f, black, 36);
            for (int i = 0; i < 8; i++)
                u.off(x, 0, .29f + h).turn(i * kPi / 8).box({}, {d * .52f, .01f, .01f}, zinc);
        }
        u.box({l * .5f + .22f, 0, .2f + h * .6f}, {.44f, d * .8f, h * .5f}, dull, .02f);
    }

    void lightPole(Vec3 q, float a) {
        auto p = group("Area light", lamp, Mat4::translation(q) * Mat4::rotation_z(a));
        p.as(base).drum(.24f, .24f, -.8f, .62f, poured, 24);
        p.drum(.075f, .05f, .62f, 6.4f, bronze, 16);
        p.rod({0, 0, 6.3f}, {.6f, 0, 6.42f}, .03f, bronze, 8);
        p.box({.78f, 0, 6.42f}, {.62f, .3f, .08f}, bronze, .02f);
        p.box({.8f, 0, 6.376f}, {.5f, .24f, .012f}, white);
    }

    void site() {
        makeGround(gravel, grass);
        const float x0 = -8.6f, x1 = 18, y0 = -8.9f, y1 = 14.4f, front = 6.2f;
        // Gravel dripline strip round the buildings.
        auto g = group("Gravel margin", gravel, at((x0 + x1) * .5f, (y0 + y1) * .5f, 0));
        Vec2 h{(x1 - x0) * .5f, (y1 - y0) * .5f};
        auto edge = bed(
            g, .035f, stoneBed,
            [&](float t) {
                float x = std::abs(std::cos(t)) / h.x, y = std::abs(std::sin(t)) / h.y;
                return std::pow(std::pow(x, 10.f) + std::pow(y, 10.f), -.1f);
            },
            288);
        verge(edge, 20, 14);
        auto w = group("Walks", walkPart);
        auto worn = [&](float x, float y) {
            float s = fbm(phase + Vec3{x, y, 0} * .5f, 3);
            return Vec2{.4f * wear * smoothstep(.1f, .5f, s), .3f * env.moisture * smoothstep(.2f, .5f, s)};
        };
        paving(w, {-7.6f, 4.3f}, {16.4f, front}, 1.55f, .14f, paver, joint, worn);
        paving(w, {-1.5f, 3.4f}, {1.5f, 4.3f}, 1.5f, .14f, paver, joint, worn);
        w.box({4.4f, front + .08f, .02f}, {24.2f, .16f, .3f}, poured, .025f);
        // Staff parking and service drive.
        auto a = group("Parking", lot);
        a.box({4.4f, 10.15f, -.13f}, {24, 7.7f, .3f}, asphalt);
        a.sheet(150, 52, asphalt, [&](float u, float v, SurfaceAttrs& s) {
            Vec3 q{lerpf(-7.6f, 16.4f, u), lerpf(front + .16f, 13.99f, v), .045f};
            float bayX = std::abs(std::remainder(q.x - 1.4f, 2.7f)),
                  oil = std::exp(-(bayX * bayX * 3 + std::pow(q.y - 8.4f, 2.f) * 1.2f));
            oil *= smoothstep(-.1f, .4f, fbm(phase + q * 1.7f, 3));
            s.color_jitter = clampf(.8f * fbm(phase + q * .6f, 4) - 1.4f * wear * oil, -1, 1);
            s.moisture = env.moisture * std::exp(-v * 14);
            q.z -= .012f * std::exp(-v * 12);
            return q;
        });
        for (int i = 0; i <= 6; i++)
            a.ribbon({{.05f + 2.7f * i, front + .4f}, {.05f + 2.7f * i, front + 5.1f}}, .1f, .049f, line);
        for (int i = 0; i < 7; i++)
            a.ribbon({{-6.9f + .55f * i, front + .5f}, {-6.1f + .55f * i, front + 5.f}}, .12f, .049f, line);
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("stop", i));
            float turn = r.range(-.03f, .03f), tone = r.range(-.2f, .2f);
            a.to(at(1.4f + 2.7f * i, front + .75f, .045f) * Mat4::rotation_z(turn))
                .box({0, 0, .07f}, {1.75f, .17f, .14f}, poured, .025f, tone);
        }
        // Yard plant on housekeeping slabs behind the annex.
        auto y = group("Yard plant", hvac);
        y.as(base).box({6, -7.4f, -.05f}, {5.2f, 2, .4f}, poured, .02f);
        for (float x : {4.4f, 6.f, 7.6f}) {
            auto c = y.off(x, -7.4f, .15f);
            c.box({0, 0, .6f}, {1.25f, 1.1f, 1.2f}, white, .025f);
            for (float s : {-1.f, 1.f})
                for (int i = 0; i < 18; i++)
                    c.box({0, s * .553f, .12f + i * .058f}, {1.15f, .012f, .012f}, grey);
            c.off(0, 0, 1.2f).ring(.46f, .04f, 0, .05f, grey, 36);
            c.off(0, 0, 1.2f).drum(.42f, .42f, 0, .012f, black, 36);
            for (int i = 0; i < 8; i++)
                c.off(0, 0, 1.24f).turn(i * kPi / 8).box({}, {.9f, .01f, .01f}, zinc);
        }
        y.as(base).box({12.2f, -7.4f, -.05f}, {4, 1.9f, .4f}, poured, .02f);
        auto e = y.off(12.2f, -7.4f, .15f);
        e.box({0, 0, .25f}, {3.4f, 1.25f, .5f}, black, .015f);
        e.box({0, 0, 1.2f}, {3.3f, 1.2f, 1.4f}, generatorCoat, .03f);
        for (int i = -1; i <= 1; i++)
            for (float s : {-1.f, 1.f})
                e.box({i * 1.05f, s * .606f, 1.15f}, {.96f, .018f, 1.2f}, generatorCoat, .008f, .1f);
        e.rod({1.1f, 0, 1.9f}, {1.1f, 0, 2.5f}, .07f, mat_id(B::RustedSteel), 16);
        lightPole({17.1f, 6.9f, .035f}, 2.4f);
        lightPole({-8.1f, 6.9f, .035f}, .8f);
        for (int i = 0; i < 4; i++)
            w.as(rails).drumAt({-1.35f + .9f * i, front - .4f, .14f}, .07f, .95f, i % 3 ? zinc : yellow);
        for (int i = 0; i < 3600; i++) {
            Rng r(seed.child("loose", i));
            float x = r.range(x0, x1), v = r.range(y0, y1);
            if (v > 4 && v < 14.1f && x > -7.8f && x < 16.6f) continue;
            if (x > ax0 && x < ax1 && v > ay0 && v < ay1) continue;
            stone(r, {x, v, .03f}, .008f, .034f);
        }
        flatten({(x0 + x1) * .5f, (y0 + y1) * .5f, -.03f}, {h.x + .9f, h.y + .9f}, 6);
        turf(80, 60, H * .9f);
    }
    MaterialId generatorCoat = paint("generator_beige", {.43f, .395f, .31f}, .5f);

    void build() {
        column();
        stairCore();
        support();
        catwalk();
        cabin();
        cabRoof();
        annexBlock();
        site();
        close(2380 * (8 * 2.7 * .28 * shaft + 2 * (coreW + coreD) * .22 * coreH + 90) + 62000 +
              2380 * 2 * (13.3 + 9.8) * .2 * eave);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "airport_control_tower";
    out.category = "building.aviation";
    ControlTower t{{out, seed, env, params}};
    t.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("airport_control_tower", "building.aviation",
                    "Ribbed precast air traffic control tower with raked green-glass cab, catwalk, surface "
                    "radar radome and base annex",
                    generate_asset)
