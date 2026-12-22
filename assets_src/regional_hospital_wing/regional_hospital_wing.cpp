#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

struct Rect {
    float x0, y0, x1, y1;
    // Signed distance to the outline, positive inside.
    float inset(Vec3 p) const { return std::min({p.x - x0, x1 - p.x, p.y - y0, y1 - p.y}); }
};

template <class Point> Mesh grid(int nx, int ny, M id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            SurfaceAttrs a;
            m.positions.push_back(point(float(i) / nx, float(j) / ny, a));
            m.attrs.push_back(a);
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    m.uvs.resize(m.positions.size());
    geom_ops::compute_tangents(m);
    return m;
}

// A local drawing frame. Elevations face local +Y with Z up.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4 &t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &mesh, const Mat4 &t = {}, float tint = 0) const { append_mesh(m, mesh, xf * t, tint); }
    void box(Vec3 p, Vec3 size, M id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M id, int n = 10, float tint = 0) const {
        Basis f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    // Rectangular member from a to b, w across and h deep.
    void bar(Vec3 a, Vec3 b, float w, float h, M id, float bevel = 0, float tint = 0) const {
        Vec3 dir = normalize(b - a);
        Vec3 side = normalize(cross(std::abs(dir.z) > .99f ? Y : Z, dir));
        add(geom_ops::make_beveled_box(Vec3{length(b - a), w, h} * .5f, bevel, id, part),
            Mat4::from_basis(dir, side, cross(dir, side), (a + b) * .5f), tint);
    }
    void tube(const std::vector<Vec3> &path, float r, M id, int n = 10, int steps = 4) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; i++) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2{1, 1}});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = id;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
    // One sheet spanned by u and v. ThinGlass evaluates its full thickness here.
    void sheet(Vec3 p, Vec3 u, Vec3 v, M id, float tint = 0) const {
        add(grid(1, 1, id, part, [&](float s, float t, SurfaceAttrs &) { return p + u * s + v * t; }), {}, tint);
    }
};

struct Studio {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(env.weathering);
    float dry = saturate(.18f + 1.5f * std::abs(env.season - .42f) - .35f * env.moisture + .8f * env.burn_severity);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 31;

    Studio(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p, const char *name, const char *category)
        : out(o), seed(s), env(e), params(p) {
        out = {};
        out.asset_name = name;
        out.category = category;
        out.meshes.reserve(128); // Frames keep references into this vector.
    }

    M paint(const char *name, B base, Vec3 rgb, float nir, float rough, D detail, float bump = .03f,
            float scale = 24) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = lerp(rgb * .62f, {.105f, .088f, .066f}, .55f);
        return out.custom_materials.register_material(m);
    }
    M coated(const char *name, Vec3 rgb, float nir, float rough = .42f) {
        M id = paint(name, B::DarkPaintedWood, rgb, nir, rough, D::CorrugatedMetal, .012f, 21);
        auto m = out.custom_materials.get(id);
        m.density_kg_m3 = 7850;
        m.combustibility = 0;
        m.coat_weight = .22f;
        m.coat_roughness = .3f;
        return out.custom_materials.set_material(m);
    }
    PartId label(const char *name, const char *semantic) { return out.register_part(name, semantic); }
    Frame group(const char *name, PartId part, const Mat4 &xf = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto &g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }
    InstanceState vary(Rng &r, float spread) {
        InstanceState s;
        float v = 1 + r.range(-spread, spread);
        float warm = 1 + r.range(-spread, spread) * .25f;
        s.tint_scale = {v * warm, v, v / warm};
        s.nir_scale = v;
        return s;
    }

    // Site surfaces carry per-vertex reflectance so stains and worn paths
    // cross construction joints. point() edits the position and returns RGB+NIR.
    template <class Point> void ground(const char *name, PartId part, M id, Rect r, float step, Point point) {
        int nx = std::max(1, int(std::ceil((r.x1 - r.x0) / step)));
        int ny = std::max(1, int(std::ceil((r.y1 - r.y0) / step)));
        std::vector<Vec4> albedo;
        albedo.reserve((nx + 1) * (ny + 1));
        Mesh m = grid(nx, ny, id, part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{lerpf(r.x0, r.x1, u), lerpf(r.y0, r.y1, v), 0};
            albedo.push_back(point(p, a));
            return p;
        });
        m.name = name;
        m.vertex_albedo = std::move(albedo);
        // Feathered margins dive under the graded terrain. Drop what stays buried.
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < m.indices.size(); i += 3)
            if (std::max({m.positions[m.indices[i]].z, m.positions[m.indices[i + 1]].z,
                          m.positions[m.indices[i + 2]].z}) > -.15f)
                kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
        m.indices = std::move(kept);
        out.meshes.push_back(std::move(m));
    }
    Vec4 sod(Vec3 p) const {
        float patch = saturate(.5f + .9f * fbm(phase + p * .8f, 4));
        float straw = saturate(dry * .8f + .45f * (patch - .5f));
        return lerp4({.052f, .083f, .027f, .43f}, {.17f, .135f, .062f, .36f}, straw) * (.86f + .28f * patch);
    }
    static Vec4 lerp4(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

    // keep() returns the chance that a tussock survives at p.
    template <class Keep> void turf(PartId part, Rect r, float density, float height, Keep keep) {
        size_t first = out.instances.size();
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Mown turf tussock";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto &c : p.curves) c.part = part;
            for (int j = 0; j < 95; j++) {
                Rng q(seed.child("tussock", k).child(j));
                Vec2 d = q.disk();
                Vec2 bend = q.disk();
                float h = height * q.range(.45f, 1.2f), w = q.range(.0012f, .0027f);
                Vec3 root{d.x * .19f, d.y * .19f, -.012f}, tip{bend.x * .6f * h, bend.y * .6f * h, h};
                p.curves[q.chance(.75f * dry)].add_strand(
                    {root, root + tip * .55f + Z * (.1f * h), root + tip}, {w, .8f * w, .0002f}, q.range(-.8f, .8f));
            }
            std::erase_if(p.curves, [](const CurveSet &c) { return c.empty(); });
            repeat(std::move(p));
        }
        int n = int((r.x1 - r.x0) * (r.y1 - r.y0) * density);
        for (int i = 0; i < n; i++) {
            Rng q(seed.child("sod", i));
            float x = q.range(r.x0, r.x1), y = q.range(r.y0, r.y1), size = q.range(.7f, 1.3f);
            float yaw = q.range(0, kTwoPi);
            int kind = q.range_int(0, 4);
            if (!q.chance(keep(Vec3{x, y, 0}))) continue;
            out.instances[first + kind].add(at(x, y, .008f) * Mat4::rotation_z(yaw) *
                                                Mat4::scale({1, 1, size * (1 - .8f * env.burn_severity)}),
                                            vary(q, .2f));
        }
    }

    // Settled snow keeps to sheltered patches until the load covers them.
    void snow(PartId part, Rect r, float z) {
        if (env.snow_load < .05f) return;
        M id = paint("settled_snow", B::LimeMortar, {.82f, .85f, .89f}, .72f, .84f, D::SnowSparkle, .1f, 22);
        ground("Settled snow", part, id, r, .3f, [&](Vec3 &p, SurfaceAttrs &) {
            float edge = smoothstep(0, .35f, r.inset(p));
            p.z = z - .02f + edge * (.24f * (env.snow_load - .2f) + .06f * fbm(phase + p * .7f, 3));
            return Vec4{.82f, .85f, .89f, .72f};
        });
    }

    void pad(Rect r, float z, float blend) {
        CutoutVolume c;
        c.center = {(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, 0};
        c.half_extents = {(r.x1 - r.x0) / 2, (r.y1 - r.y0) / 2, 1};
        c.target_z = z;
        c.blend_width = blend;
        out.cutouts.push_back(c);
    }
    void finish(float target_z, float distance, float patch, float mass) {
        auto &h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.slope_deg = .5f;
        h.relief_amplitude = .12f;
        h.grass_density = 4;
        h.patch_radius = patch;
        h.accent_radius = patch * .4f;
        h.preferred_target_z = target_z;
        h.preferred_camera_dist = distance;
        out.estimated_mass_kg = mass;
        std::erase_if(out.meshes, [](const Mesh &m) { return m.empty(); });
        std::erase_if(out.curves, [](const CurveSet &c) { return c.empty(); });
        AttrBakeOptions bake;
        bake.ao_radius = .7f;
        geom_ops::populate_surface_attrs(out, bake);
        auto trim = [](std::vector<Mesh> &meshes) {
            for (auto &m : meshes) {
                m.positions.shrink_to_fit();
                m.normals.shrink_to_fit();
                m.tangents.shrink_to_fit();
                m.uvs.shrink_to_fit();
                m.attrs.shrink_to_fit();
                m.indices.shrink_to_fit();
                m.vertex_albedo.shrink_to_fit();
                m.face_materials.shrink_to_fit();
                m.face_parts.shrink_to_fit();
            }
        };
        trim(out.meshes);
        for (auto &p : out.prototypes) trim(p.meshes);
        for (auto &g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

// Stroke capitals on a 3x5 lattice, points a..o from the lower left, two letters per stroke.
std::string_view strokes(char c) {
    switch (c) {
    case 'A': return "ammoocgi";
    case 'B': return "ammnnllhghhffbba";
    case 'C': return "ommaac";
    case 'D': return "ammnnllffbba";
    case 'E': return "ammogiac";
    case 'F': return "ammogi";
    case 'G': return "ommaaccihi";
    case 'H': return "amcogi";
    case 'I': case '1': return "nb";
    case 'L': return "maac";
    case 'M': return "ammhhooc";
    case 'N': return "ammcco";
    case 'O': case '0': return "ammoocca";
    case 'P': return "ammooiig";
    case 'R': return "ammooiighc";
    case 'S': case '5': return "ommggiicca";
    case 'T': return "monb";
    case 'U': return "maacco";
    case 'V': return "mbbo";
    case 'Y': return "mhohhb";
    case '2': return "mooiiggaac";
    case '3': return "moocgiac";
    case '4': return "mggioc";
    case '6': return "ommaacciig";
    case '7': return "moob";
    case '8': return "ammooccagi";
    default: return "";
    }
}

// Letters face local +Y and advance toward local -X, centred on the frame origin.
void lettering(const Frame &f, std::string_view text, float height, float weight, float depth, M id) {
    float cell = height * .27f, pitch = 2 * cell + weight + height * .17f;
    float x = .5f * pitch * (float(text.size()) - 1) + cell;
    for (char c : text) {
        auto s = strokes(c);
        for (size_t i = 0; i + 1 < s.size(); i += 2) {
            auto point = [&](char k) {
                int n = k - 'a';
                return Vec3{x - cell * float(n % 3), 0, (height - weight) * (float(n / 3) / 4 - .5f)};
            };
            Vec3 a = point(s[i]), b = point(s[i + 1]), d = normalize(b - a);
            Vec3 side = cross(Y, d);
            f.add(geom_ops::make_box(Vec3{length(b - a) + weight * .98f, depth, weight} * .5f, id, f.part),
                  Mat4::from_basis(d, Y, -side, (a + b) * .5f));
        }
        x -= pitch;
    }
}

// Leaf shells around a clipped mound. places hold position and size.
void shrubs(Studio &s, PartId part, const std::vector<Vec4> &places) {
    auto leaf = s.out.custom_materials.get(mat_id(B::LiveGrass));
    leaf.name = "clipped_holly";
    leaf.reflectance = Spectrum12::from_rgb_and_nir({.04f, .068f, .026f}, .47f);
    leaf.transmittance = Spectrum12::from_rgb_and_nir({.028f, .055f, .012f}, .33f);
    M id = s.out.custom_materials.register_material(leaf);
    size_t first = s.out.instances.size();
    for (int k = 0; k < 3; k++) {
        Prototype p;
        p.name = "Clipped foundation shrub";
        auto &m = p.meshes.emplace_back();
        m.default_material = id;
        m.default_part = part;
        m.double_sided = true;
        for (int i = 0; i < 2600; i++) {
            Rng r(s.seed.child("leaf", k).child(i));
            Vec3 n = r.unit_sphere();
            n.z = std::abs(n.z);
            float shell = 1 - .4f * std::pow(r.uniform(), 2.f);
            Vec3 c = n * shell * (.44f * (1 + .22f * gradient_noise(n * 2.3f + Vec3(float(k * 7)))));
            Basis b = Basis::from_normal(normalize(n + r.unit_sphere() * .9f));
            float h = r.range(.013f, .024f);
            uint32_t q = m.positions.size();
            for (Vec3 v : {b.tangent * -h, b.bitangent * -h * .55f, b.tangent * h, b.bitangent * h * .55f}) m.positions.push_back(c + v);
            m.normals.resize(m.positions.size(), b.normal);
            SurfaceAttrs a;
            a.color_jitter = r.range(-.8f, .6f);
            m.attrs.resize(m.positions.size(), a);
            m.uvs.insert(m.uvs.end(), {{0, 0}, {.5f, .3f}, {1, 1}, {.5f, .7f}});
            m.indices.insert(m.indices.end(), {q, q + 1, q + 2, q, q + 2, q + 3});
        }
        s.repeat(std::move(p));
    }
    int i = 0;
    for (Vec4 p : places) {
        Rng r(s.seed.child("shrub", i++));
        float yaw = r.range(0, kTwoPi), k = p.w * r.range(.85f, 1.15f), tall = k * r.range(.85f, 1.05f);
        s.out.instances[first + r.range_int(0, 2)].add(at(p.x, p.y, p.z) * Mat4::rotation_z(yaw) * Mat4::scale({k, k, tall}), s.vary(r, .15f));
    }
}

struct Hospital : Studio {
    static constexpr float x = 16, y = 8, base = .15f, lobby = 4.35f, storey = 3.9f, module = 4;
    int levels = int(clampf(params.get_float("stories", 4), 2, 7));
    bool pad_deck = params.get_float("helipad", 1) > .5f;
    float roof = base + lobby + (levels - 1) * storey;
    float parapet = roof + .92f;
    Vec3 skin{params.get_float("facade_r", .43f), params.get_float("facade_g", .395f),
              params.get_float("facade_b", .325f)};

    M precast = paint("acid_etched_precast", B::CastConcrete, skin, .5f, .8f, D::StuccoTrowel, .05f, 60);
    M accent = paint("ribbed_precast_core", B::CastConcrete, skin * Vec3{.55f, .53f, .52f}, .29f, .84f,
                     D::StuccoTrowel, .06f, 60);
    M flat = paint("broomed_concrete", B::CastConcrete, {.27f, .256f, .225f}, .31f, .87f, D::LimeMortar, .09f, 34);
    M frame = coated("clear_anodized_aluminum", {.36f, .37f, .37f}, .42f, .34f);
    M dark_frame = coated("charcoal_mullion", {.047f, .05f, .054f}, .085f, .38f);
    M white = coated("white_composite_panel", {.61f, .61f, .585f}, .62f, .36f);
    M louver = coated("mechanical_louver_grey", {.255f, .265f, .27f}, .3f, .48f);
    M red = coated("emergency_red", {.44f, .022f, .021f}, .5f, .4f);
    M yellow = coated("safety_yellow", {.62f, .37f, .02f}, .64f, .45f);
    M orange = coated("rescue_orange", {.6f, .13f, .018f}, .6f, .45f);
    M green = coated("perimeter_light_green", {.02f, .24f, .06f}, .2f, .2f);
    M blue = coated("beacon_blue", {.02f, .055f, .32f}, .3f, .2f);
    M wall = paint("ward_wall_paint", B::LimeMortar, {.56f, .545f, .49f}, .6f, .8f, D::None);
    M tile = paint("ceiling_tile", B::LimeMortar, {.68f, .68f, .65f}, .68f, .9f, D::None);
    M lino = paint("resilient_floor", B::DarkPaintedWood, {.2f, .19f, .165f}, .28f, .42f, D::None);
    M linen = paint("hospital_linen", B::LimeMortar, {.6f, .61f, .62f}, .7f, .95f, D::None);
    M curtain = paint("privacy_curtain", B::LimeMortar, {.17f, .26f, .28f}, .5f, .95f, D::None);
    M blind = paint("window_blind", B::LimeMortar, {.52f, .5f, .45f}, .57f, .62f, D::None);
    M wood = paint("maple_veneer", B::PonderosaSapwood, {.33f, .2f, .1f}, .5f, .5f, D::WoodGrain, .03f, 14);
    M rubber = paint("epdm_rubber", B::DarkInterior, {.027f, .027f, .028f}, .036f, .82f, D::LimeMortar, .03f, 50);
    M stripe = paint("edge_paint", B::LimeMortar, {.57f, .56f, .52f}, .59f, .78f, D::None);
    M red_paint = paint("red_curb_paint", B::LimeMortar, {.21f, .012f, .01f}, .4f, .74f, D::LimeMortar, .05f, 40);
    M deck_coat = paint("helideck_coating", B::CastConcrete, {.135f, .15f, .142f}, .17f, .88f, D::AsphaltPaving, .1f, 30);
    M zinc = mat_id(B::GalvanizedSteel), black = mat_id(B::DarkInterior);
    M asphalt = mat_id(B::AsphaltWeathered);
    M glazing() {
        auto m = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "low_e_ribbon_glass";
        m.transmittance = Spectrum12::from_rgb_and_nir({.66f, .74f, .73f}, .32f);
        m.ior = 1.56f;
        return out.custom_materials.register_material(m);
    }
    M glass = glazing();
    M membrane() {
        M id = paint("tpo_membrane", B::DarkInterior, {.52f, .52f, .495f}, .6f, .7f, D::MembraneRoof, .05f, 12);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.19f, .17f, .135f};
        m.density_kg_m3 = 920;
        return out.custom_materials.set_material(m);
    }
    M ply = membrane();

    PartId walls = label("Precast envelope", "building.wall");
    PartId trim = label("Window framing and shades", "building.window_frame");
    PartId panes = label("Ribbon glazing", "building.glass");
    PartId rooms = label("Wards and lobby", "building.interior");
    PartId doors = label("Entrances", "building.door");
    PartId canopy = label("Ambulance canopy", "building.canopy");
    PartId signs = label("Emergency signage", "building.sign");
    PartId cover = label("Roof membrane and coping", "building.roof");
    PartId plant = label("Penthouse and plant", "building.hvac");
    PartId helideck = label("Rooftop helideck", "building.helipad");
    PartId marks = label("Helideck markings", "building.helipad_marking");
    PartId net = label("Perimeter safety net", "building.safety_net");
    PartId lamps = label("Deck and canopy lights", "building.light");
    PartId drive = label("Emergency drive", "ground.asphalt");
    PartId walk = label("Walks and curbs", "ground.sidewalk");
    PartId paintwork = label("Pavement markings", "ground.marking");
    PartId rig = label("Parked ambulance", "vehicle.ambulance");
    PartId green_part = label("Planting", "vegetation.shrub");
    PartId lawn = label("Lawn", "vegetation.grass");

    Hospital(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "regional_hospital_wing", "building.civic") {}

    // Precast face with rain washes sampled in building space.
    void panel(const Frame &f, float w, float h, M id, float tint) {
        f.box({0, -.115f, h / 2}, {w - .018f, .2f, h - .018f}, id, .008f, tint);
        int nx = std::max(2, int(w * 4)), nz = std::max(2, int(h * 5));
        f.add(grid(nx, nz, id, walls, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(.5f - u) * (w - .03f), 0, .015f + v * (h - .03f)};
            Vec3 q = phase + f.xf.transform_point(p) * Vec3{4, 4, .35f};
            float wash = saturate(.3f + fbm(q, 3)) * std::exp(-1.3f * (h - p.z));
            a.wear = wear * wash;
            a.color_jitter = clampf(tint + .25f * fbm(q * .3f, 2) - .7f * wear * wash, -1, 1);
            return p;
        }));
    }
    // Bands run between the head of one ribbon and the sill of the next.
    void band(const Frame &f, float w, float z, float h, uint64_t key) {
        Rng r(seed.child("precast", key));
        float t0 = r.range(-.3f, .3f), lip = .44f * h;
        panel(f.offset(0, 0, z), w, lip, precast, t0);
        panel(f.offset(0, -.025f, z + lip), w, h - lip, precast, t0 + .06f);
    }

    // One 4 m ribbon bay: glazing, shade, blinds and the room behind it.
    size_t bay(int kind, bool ground) {
        Rng r(seed.child("ward", kind + 16 * ground));
        Prototype p;
        p.name = ground ? "Ground floor glazing bay" : "Patient room ribbon bay";
        Frame in{p.meshes.emplace_back(), rooms};
        float sill = ground ? .42f : .95f, head = ground ? lobby - 1.05f : 2.85f;
        float ceiling = head + .12f, back = -3.35f;
        in.box({0, back / 2 - .15f, .02f}, {4, -back, .04f}, lino);
        in.box({0, back / 2 - .15f, ceiling + .03f}, {4, -back, .06f}, tile);
        in.box({0, back, ceiling / 2}, {4, .06f, ceiling}, wall, 0, r.range(-.6f, .3f));
        in.box({0, -.3f, sill / 2}, {4, .08f, sill}, wall);
        for (float s : {-1.f, 1.f}) in.box({s * 1.985f, back / 2 - .15f, ceiling / 2}, {.03f, -back, ceiling}, wall);
        for (float u : {-1.f, 1.f}) in.box({u, -1.7f, ceiling - .012f}, {.58f, 1.18f, .03f}, linen);
        if (ground) {
            in.box({.3f, -2.35f, .55f}, {2.3f, .62f, 1.1f}, wood, .02f);
            for (int i = 0; i < 4; i++) {
                float u = -1.5f + .92f * i;
                in.box({u, -.92f, .43f}, {.55f, .52f, .1f}, curtain, .03f);
                in.box({u, -.66f, .74f}, {.55f, .08f, .5f}, curtain, .03f);
                in.rod({u, -.9f, .03f}, {u, -.9f, .4f}, .03f, zinc, 8);
            }
        } else {
            float bed = r.range(-.8f, .5f);
            in.box({bed, -2.2f, .62f}, {.98f, 2, .2f}, linen, .06f);
            in.box({bed, -2.2f, .42f}, {.92f, 1.95f, .14f}, frame, .02f);
            in.box({bed, -3.24f, .85f}, {1.05f, .06f, .62f}, wood, .02f);
            in.box({bed, -2.98f, .77f}, {.6f, .34f, .13f}, linen, .05f);
            in.rod({bed + .85f, -2.7f, .05f}, {bed + .85f, -2.7f, 1.95f}, .014f, zinc, 8);
            in.box({bed + .85f, -2.7f, 1.6f}, {.3f, .12f, .24f}, dark_frame, .02f);
            float drape = r.range(.5f, 1.4f);
            in.add(grid(34, 2, curtain, rooms, [&](float u, float v, SurfaceAttrs &) {
                return Vec3{1.9f - drape * u, -1.35f + .05f * std::sin(u * 48), .4f + 2.3f * v};
            }));
        }
        auto f = in.as(trim);
        float glassline = -.13f;
        for (int i = 0; i < 4; i++) {
            float u = 1.5f - i, transom = ground ? 2.35f : head;
            f.as(panes).sheet({u + .5f, glassline, sill}, {-1, 0, 0}, {0, 0, transom - sill}, glass);
            if (ground) {
                f.as(panes).sheet({u + .5f, glassline, transom}, {-1, 0, 0}, {0, 0, head - transom}, glass);
                f.box({u, glassline, transom}, {.95f, .1f, .055f}, dark_frame, .004f);
            }
            f.box({u + .5f, glassline, (sill + head) / 2}, {.055f, .13f, head - sill}, dark_frame, .004f);
            float drop = r.chance(ground ? .25f : .72f) ? r.range(.15f, .95f) * (head - sill) : 0;
            if (drop <= 0) continue;
            f.box({u, -.25f, head - .02f}, {.94f, .06f, .05f}, blind);
            for (float z = head - .05f; z > head - drop; z -= .05f)
                f.sheet({u + .465f, -.268f, z - .046f}, {-.93f, 0, 0}, {0, .018f, .046f}, blind);
        }
        f.box({0, glassline, sill + .03f}, {4, .12f, .06f}, dark_frame, .004f);
        f.box({0, glassline, head - .03f}, {4, .12f, .06f}, dark_frame, .004f);
        f.box({0, -.06f, head + .01f}, {4, .2f, .03f}, black);
        f.bar({-2, -.02f, sill + .005f}, {2, -.02f, sill + .005f}, .25f, .035f, frame, .006f);
        if (!ground) {
            for (int i = 0; i < 3; i++) f.bar({-2, .16f + .16f * i, head + .06f}, {2, .16f + .16f * i, head + .06f}, .12f, .022f, frame, .004f);
            for (float u : {-1.5f, .5f}) f.box({u, .24f, head + .035f}, {.03f, .52f, .055f}, frame, .004f);
        }
        return repeat(std::move(p));
    }

    void envelope() {
        std::vector<size_t> ward, ground_bay;
        for (int i = 0; i < 6; i++) ward.push_back(bay(i, false));
        for (int i = 0; i < 2; i++) ground_bay.push_back(bay(i, true));
        auto f = group("Precast spandrels and piers", walls);
        uint64_t key = 0;
        auto facade = [&](Mat4 xf, float centre, int first, int last, bool front, float ends) {
            auto e = f.local(xf);
            for (int b = first; b < last; b++) {
                auto c = e.offset(centre + (b + .5f) * module, 0, 0);
                for (int k = 1; k < levels; k++) {
                    Rng r(seed.child("occupancy", ++key));
                    float z = base + lobby + (k - 1) * storey;
                    out.instances[ward[r.range_int(0, 5)]].add(c.xf * at(0, 0, z), vary(r, .06f));
                    band(c, module, z - 1.05f, 2, key);
                }
                band(c, module, roof - 1.05f, parapet - roof + 1.05f, ++key);
                if (front && b >= last - 2) {
                    out.instances[ground_bay[b % 2]].add(c.xf * at(0, 0, base));
                    panel(c, module, base + .42f, accent, -.2f);
                } else if (!front)
                    panel(c, module, base + lobby - 1.05f, accent, Rng(seed.child("plinth", ++key)).range(-.2f, .2f));
            }
            // Solid end walls close the ribbon beyond the last window bay.
            if (ends > 0)
                for (float s : {-1.f, 1.f})
                    for (int k = 0; k <= levels; k++) {
                        float z0 = k ? base + lobby - 1.05f + (k - 1) * storey : -.5f;
                        float z1 = k == levels ? parapet : base + lobby - 1.05f + k * storey;
                        panel(e.offset(s * (2 * module - ends / 2), 0, z0), ends, z1 - z0, k ? precast : accent,
                              Rng(seed.child("endwall", ++key)).range(-.25f, .25f));
                    }
        };
        facade(at(0, y, 0), -x, 0, 7, true, 0);
        facade(at(0, -y, 0) * Mat4::rotation_z(kPi), -x, 0, 8, false, 0);
        facade(at(-x, 0, 0) * Mat4::rotation_z(kHalfPi), -y, 1, 3, false, module);
        facade(at(x, 0, 0) * Mat4::rotation_z(-kHalfPi), -y, 1, 3, false, module);
        // Below-grade stem wall, dark core and floor plates seen past the rooms.
        f.box({0, 0, -.45f}, {2 * x - .1f, 2 * y - .1f, 1.2f}, flat);
        f.as(rooms).box({0, 0, roof / 2 + .3f}, {2 * x - 7.4f, 2 * y - 7.4f, roof - .7f}, black);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f})
                if (s < 0 || t < 0)
                    f.box({s * (x - .1f), t * (y - .1f), parapet / 2 - .25f}, {.2f, .2f, parapet + .5f}, precast, .02f);

        // Service elevation, screened at grade.
        auto rear = f.as(doors).local(at(0, -y, base) * Mat4::rotation_z(kPi));
        for (float u : {-11.f, 9.f}) {
            rear.box({u, .02f, 1.08f}, {1.06f, .07f, 2.16f}, dark_frame, .01f);
            rear.box({u, .05f, 1.06f}, {.95f, .05f, 2.05f}, louver, .008f);
            rear.rod({u + .38f, .06f, 1}, {u + .38f, .13f, 1}, .02f, zinc);
            rear.box({u, .45f, 2.45f}, {1.6f, .9f, .08f}, frame, .01f);
        }
        rear.box({-4, .03f, 1.55f}, {3.7f, .08f, 3.1f}, dark_frame, .01f);
        for (int i = 0; i < 24; i++) rear.box({-4, .08f, .1f + i * .125f}, {3.5f, .025f, .112f}, louver, .008f, i % 2 * .1f);
        for (int i = 0; i < 18; i++)
            rear.local(at(3, .04f, .75f + i * .11f) * Mat4::rotation_x(-.55f)).box({}, {3.2f, .11f, .012f}, louver);
        rear.box({3, 0, 1.7f}, {3.3f, .03f, 2.2f}, black);
        for (float u : {-15.4f, 0.f, 15.4f}) {
            auto l = f.local(at(0, -y, 0) * Mat4::rotation_z(kPi));
            l.box({u, .08f, roof / 2}, {.12f, .1f, roof - .3f}, louver, .012f);
            l.box({u, .1f, roof - .05f}, {.32f, .2f, .3f}, louver, .015f);
            for (float z = 1.5f; z < roof; z += 2.6f) l.box({u, .08f, z}, {.2f, .12f, .05f}, frame);
        }
    }

    // The stair and lift shaft closes the wing on its street corner.
    void shaft() {
        auto f = group("Stair tower", walls, at(14.15f, y + .7f, 0));
        float top = parapet + 1.25f, slot = 1.5f, side = 1.4f;
        for (int k = 0; k <= levels; k++) {
            float z0 = k ? base + lobby + (k - 1) * storey : -.4f, z1 = k == levels ? top : base + lobby + k * storey;
            Rng r(seed.child("shaft", k));
            for (float s : {-1.f, 1.f}) panel(f.offset(s * (slot + side) / 2, 0, z0), side, z1 - z0, accent, r.range(-.2f, .1f));
            for (float s : {-1.f, 1.f}) {
                auto flank = f.local(at(s * (slot / 2 + side), -.35f, z0) * Mat4::rotation_z(-s * kHalfPi));
                panel(flank, .7f, z1 - z0, accent, r.range(-.2f, .1f));
            }
        }
        panel(f.offset(0, 0, top - 1.1f), slot, 1.1f, accent, 0);
        panel(f.local(at(slot / 2 + side, -2.7f, roof) * Mat4::rotation_z(-kHalfPi)), 5.4f, top - roof, accent, .1f);
        panel(f.local(at(-slot / 2 - side, -2.7f, roof) * Mat4::rotation_z(kHalfPi)), 5.4f, top - roof, accent, .1f);
        panel(f.local(at(0, -5.4f, roof) * Mat4::rotation_z(kPi)), slot + 2 * side, top - roof, accent, .1f);
        f.as(cover).box({0, -2.7f, top - .1f}, {slot + 2 * side - .3f, 5.1f, .1f}, ply);
        f.as(cover).box({0, 0, top + .03f}, {slot + 2 * side + .1f, .42f, .07f}, frame, .01f);
        f.as(cover).box({0, -5.4f, top + .03f}, {slot + 2 * side + .1f, .42f, .07f}, frame, .01f);
        for (float s : {-1.f, 1.f})
            f.as(cover).box({s * (slot / 2 + side), -2.7f, top + .032f}, {.4f, 5.3f, .07f}, frame, .01f);
        auto g = f.as(trim);
        float h = top - 1.1f;
        g.as(rooms).box({0, -1.9f, h / 2}, {slot, .05f, h}, wall, 0, -.3f);
        for (float s : {-1.f, 1.f}) g.as(rooms).box({s * slot / 2, -1, h / 2}, {.05f, 1.8f, h}, wall);
        for (float z = base + .1f; z < h; z += storey / 2) {
            g.as(rooms).box({0, -1.15f, z}, {slot, 1.4f, .18f}, flat);
            g.as(rooms).bar({-.7f, -.75f, z + 1}, {.7f, -.75f, z + 1}, .04f, .05f, frame);
        }
        for (float z = base; z < h - .2f; z += 1.3f) {
            float e = std::min(h, z + 1.3f);
            g.as(panes).sheet({slot / 2, -.12f, z}, {-slot / 2, 0, 0}, {0, 0, e - z}, glass);
            g.as(panes).sheet({0, -.12f, z}, {-slot / 2, 0, 0}, {0, 0, e - z}, glass);
            g.box({0, -.09f, z}, {slot, .13f, .06f}, dark_frame, .005f);
        }
        for (float u : {-slot / 2 + .03f, 0.f, slot / 2 - .03f}) g.box({u, -.09f, h / 2}, {.055f, .15f, h}, dark_frame, .005f);
    }

    void entrance() {
        // Glazed vestibule set back under the canopy, open to the ambulance lane.
        auto f = group("Emergency entrance", doors, at(-5, y, base));
        float w = 20, h = lobby - 1.05f;
        f.as(rooms).box({0, -4, h / 2}, {w, .08f, h}, wall, 0, -.1f);
        f.as(rooms).box({0, -2, h + .03f}, {w, 4, .06f}, tile);
        f.as(rooms).box({0, -2, .012f}, {w, 4, .024f}, lino);
        for (int i = 0; i < 5; i++) f.as(lamps).box({-8 + 4.f * i, -1.6f, h - .01f}, {1.2f, .6f, .04f}, linen);
        for (float u : {-4.f, 4.6f}) f.as(rooms).box({u, -2.2f, h / 2}, {.14f, 3.5f, h}, wall, 0, -.2f);
        f.as(rooms).box({1.6f, -2.9f, .55f}, {3.2f, .75f, 1.1f}, wood, .02f);
        for (float s : {-1.f, 1.f}) {
            float u = s * 7.4f;
            panel(f.as(walls).offset(u, 0, 0), 5.2f, h, accent, .1f * s);
        }
        float open = 4.8f;
        for (int i = 0; i < 8; i++) {
            float u = open - .6f - i * 1.2f;
            bool slide = i >= 3 && i < 5;
            f.as(panes).sheet({u + .6f, slide ? -.05f : -.13f, .08f}, {-1.2f, 0, 0}, {0, 0, 2.27f}, glass);
            f.as(panes).sheet({u + .6f, -.13f, 2.5f}, {-1.2f, 0, 0}, {0, 0, h - 2.5f}, glass);
            f.as(trim).box({u + .6f, -.1f, h / 2}, {.06f, .15f, h}, frame, .005f);
            f.box({u, slide ? -.05f : -.13f, 1.02f}, {1.1f, .03f, .1f}, slide ? red : frame, .004f);
            f.box({u, -.1f, .06f}, {1.2f, .1f, .13f}, frame, .005f);
        }
        f.as(trim).box({-open, -.1f, h / 2}, {.06f, .15f, h}, frame, .005f);
        f.box({0, -.05f, 2.42f}, {2 * open, .2f, .17f}, frame, .01f);
        f.box({0, .55f, .012f}, {2.6f, 1, .024f}, rubber, .005f);
    }

    void porte() {
        auto f = group("Ambulance canopy", canopy, at(-5, y, 0));
        float w = 14.5f, d = 8.4f, z = 4.15f, h = .78f;
        f.box({0, d / 2, z + .34f}, {w - .3f, d - .25f, .5f}, flat, .01f);
        // Aluminium fascia in 1.45 m cassettes with open joints.
        auto fascia = [&](const Frame &e, float run) {
            int n = std::max(1, int(std::round(run / 1.45f)));
            for (int i = 0; i < n; i++) {
                Rng r(seed.child("cassette", i + 32 * int(run)));
                e.box({(i + .5f - n * .5f) * run / n, -.04f, z + h / 2}, {run / n - .014f, .08f, h}, white, .008f, r.range(-.1f, .1f));
            }
            e.box({0, .012f, z + .06f}, {run, .03f, .11f}, red, .004f);
            e.box({0, -.12f, z + h + .02f}, {run, .34f, .05f}, frame, .008f);
        };
        fascia(f.offset(0, d, 0), w);
        fascia(f.local(at(w / 2, d / 2, 0) * Mat4::rotation_z(-kHalfPi)), d);
        fascia(f.local(at(-w / 2, d / 2, 0) * Mat4::rotation_z(kHalfPi)), d);
        int n = 8;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 4; j++) {
                Vec3 p{(i + .5f - n * .5f) * w / n, (j + .5f) * d / 4, z + .06f};
                f.box(p, {w / n - .02f, d / 4 - .02f, .05f}, white, .006f, -.12f);
                if ((i + j) % 2) f.as(lamps).rod(p - Z * .035f, p, .11f, linen, 20);
            }
        for (float s : {-1.f, 1.f}) {
            float u = s * (w / 2 - 1.1f), v = d - .85f;
            f.rod({u, v, -.3f}, {u, v, z + .1f}, .24f, white, 32);
            f.rod({u, v, .1f}, {u, v, 1.25f}, .33f, accent, 32);
            f.rod({u, v, 1.25f}, {u, v, 1.31f}, .35f, frame, 32);
            for (float t : {-.75f, .75f}) {
                f.rod({u + t, v, -.2f}, {u + t, v, 1.05f}, .085f, yellow, 18);
                f.rod({u + t, v, .72f}, {u + t, v, .82f}, .087f, red, 18);
            }
        }
        lettering(f.as(signs).offset(0, d + .035f, z + .45f), "EMERGENCY", .5f, .085f, .07f, red);

        // Roof of the canopy, drained inward behind the cassettes.
        ground("Canopy roof", cover, ply, {-5 - w / 2 + .2f, y + .02f, -5 + w / 2 - .2f, y + d - .2f}, .3f,
               [&](Vec3 &p, SurfaceAttrs &a) {
                   float pond = fbm(phase + p * .5f, 3);
                   p.z = z + .62f + .01f * pond;
                   a.wear = wear * saturate(.3f + pond);
                   return lerp4({.5f, .5f, .475f, .57f}, {.24f, .22f, .18f, .28f}, wear * saturate(.2f + 1.3f * pond));
               });
        auto g = f.as(plant).offset(0, 0, z + .62f);
        for (float u : {-4.f, 4.2f}) {
            g.rod({u, 3.4f, 0}, {u, 3.4f, .1f}, .16f, frame, 20);
            g.rod({u, 3.4f, .1f}, {u, 3.4f, .14f}, .1f, black, 12);
        }
    }

    void roofing() {
        ground("Roof membrane", cover, ply, {-x + .2f, -y + .2f, x - .2f, y - .2f}, .22f, [&](Vec3 &p, SurfaceAttrs &a) {
            float cloud = fbm(phase + p * .45f, 4);
            float edge = std::exp(-3 * (std::min(x - std::abs(p.x), y - std::abs(p.y)) - .2f));
            float drain = 9;
            for (float u : {-15.4f, 0.f, 15.4f}) drain = std::min(drain, std::hypot(p.x - u, p.y + y - 1));
            float ring = std::exp(-9 * std::abs(drain - 1.3f - cloud));
            float soot = std::exp(-.3f * std::hypot(p.x - 7, p.y - 4.5f));
            float dirt = saturate(wear * (.18f + .7f * cloud + .55f * edge + .6f * ring + .35f * soot));
            p.z = roof + .012f * cloud;
            a.wear = .5f * dirt;
            a.moisture = env.moisture * smoothstep(1.5f, .4f, drain);
            return lerp4({.54f, .54f, .515f, .62f}, {.18f, .16f, .125f, .23f}, dirt);
        });
        auto f = group("Coping and roof trim", cover);
        f.box({0, 0, roof - .2f}, {2 * x - .5f, 2 * y - .5f, .36f}, flat);
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * (y - .28f), roof + .42f}, {2 * x - .4f, .05f, .86f}, ply);
            f.box({s * (x - .28f), 0, roof + .42f}, {.05f, 2 * y - .4f, .86f}, ply);
            for (int i = 0; i < 11; i++)
                f.box({(i - 5) * 2.92f, s * (y - .13f), parapet + .025f}, {2.91f, .42f, .06f}, frame, .01f, (i % 3 - 1) * .12f);
            for (int i = 0; i < 6; i++)
                f.box({s * (x - .13f), (i - 2.5f) * 2.6f, parapet + .028f}, {.42f, 2.59f, .06f}, frame, .01f, (i % 3 - 1) * .12f);
        }
        for (float u : {-15.4f, 0.f, 15.4f}) {
            f.rod({u, -y + 1, roof}, {u, -y + 1, roof + .02f}, .24f, zinc, 24);
            f.rod({u, -y + 1, roof}, {u, -y + 1, roof + .13f}, .13f, rubber, 16);
        }
        Rng r(seed.child("walkpads"));
        for (float v = -7; v < 5.2f; v += .78f) f.box({12.05f, v, roof + .025f}, {.75f, .74f, .03f}, louver, .006f, r.range(-.3f, .3f));
        for (float u = 1.5f; u < 11.6f; u += .78f) f.box({u, 6.65f, roof + .025f}, {.75f, .74f, .03f}, louver, .006f, r.range(-.3f, .3f));
        snow(cover, {-x + .35f, -y + .35f, x - .35f, y - .35f}, roof + .02f);
    }

    // Ribbed metal screen wall between two levels.
    void siding(const Frame &f, float w, float h, float vent) {
        int ribs = int(w / .3f);
        f.add(grid(ribs * 6, 3, louver, plant, [&](float u, float v, SurfaceAttrs &a) {
            float t = u * ribs - std::floor(u * ribs);
            float rib = smoothstep(.05f, .13f, t) - smoothstep(.37f, .45f, t);
            a.color_jitter = .3f * fbm(phase + Vec3{u * w, v, w}, 2);
            return Vec3{(.5f - u) * w, .035f * rib, v * h};
        }));
        if (vent <= 0) return;
        auto l = f.offset(0, .06f, h * .56f);
        float lh = h * .56f;
        l.box({0, 0, 0}, {vent, .05f, lh}, black);
        for (float z = -lh / 2 + .06f; z < lh / 2; z += .115f)
            l.local(at(0, .05f, z) * Mat4::rotation_x(-.6f)).box({}, {vent, .13f, .012f}, frame);
        for (float s : {-1.f, 1.f}) {
            l.box({s * vent / 2, .05f, 0}, {.07f, .14f, lh + .1f}, frame, .006f);
            l.box({0, .05f, s * lh / 2}, {vent, .14f, .07f}, frame, .006f);
        }
        for (float u = -vent / 2 + 1.3f; u < vent / 2 - .4f; u += 1.3f) l.box({u, .09f, 0}, {.05f, .08f, lh}, frame);
    }

    size_t exhaust() {
        Prototype p;
        p.name = "Mushroom exhaust fan";
        Frame f{p.meshes.emplace_back(), plant};
        f.box({0, 0, .14f}, {.86f, .86f, .3f}, ply, .02f);
        f.add(geom_ops::make_cylinder(.36f, .36f, .34f, 28, 1, frame, plant), at(0, 0, .28f));
        f.add(geom_ops::make_cylinder(.56f, .56f, .12f, 32, 1, frame, plant), at(0, 0, .5f));
        f.add(geom_ops::make_cylinder(.56f, .2f, .24f, 32, 1, frame, plant), at(0, 0, .62f));
        f.rod({0, 0, .84f}, {0, 0, .92f}, .2f, frame, 20);
        return repeat(std::move(p));
    }

    // Induced-draft cell: louvred intake below, stack and fan above.
    size_t tower() {
        Prototype p;
        p.name = "Cooling tower cell";
        Frame f{p.meshes.emplace_back(), plant};
        for (float s : {-1.f, 1.f}) f.box({s * 1.05f, 0, .2f}, {.2f, 3, .4f}, zinc, .01f);
        f.box({0, 0, 1.75f}, {2.46f, 2.66f, 2.6f}, white, .03f);
        for (float s : {-1.f, 1.f}) {
            auto e = f.local(at(0, s * 1.34f, 1.35f) * Mat4::rotation_z(s > 0 ? 0 : kPi));
            e.box({0, 0, 0}, {2.2f, .04f, 1.6f}, black);
            for (int i = 0; i < 13; i++) e.local(at(0, .04f, -.74f + i * .123f) * Mat4::rotation_x(-.7f)).box({}, {2.2f, .13f, .012f}, zinc);
            for (float u : {-1.1f, 0.f, 1.1f}) e.box({u, .05f, 0}, {.06f, .1f, 1.7f}, zinc, .006f);
        }
        f.add(geom_ops::make_hollow_cylinder(.98f, 1.03f, .5f, 48, 1, white, plant), at(0, 0, 3.05f));
        f.rod({0, 0, 3.06f}, {0, 0, 3.08f}, .98f, black, 40);
        for (int i = 0; i < 6; i++) f.local(at(0, 0, 3.3f) * Mat4::rotation_z(i * kTwoPi / 6)).local(at(.52f, 0, 0) * Mat4::rotation_x(.4f)).box({}, {.84f, .22f, .02f}, frame, .008f);
        f.rod({0, 0, 3.2f}, {0, 0, 3.42f}, .13f, zinc, 16);
        for (float rr : {.3f, .6f, .9f}) {
            std::vector<Vec3> hoop;
            for (int i = 0; i <= 32; i++) hoop.push_back({rr * std::cos(kTwoPi * i / 32), rr * std::sin(kTwoPi * i / 32), 3.55f});
            for (int i = 0; i < 32; i++) f.rod(hoop[i], hoop[i + 1], .009f, zinc, 5);
        }
        for (int i = 0; i < 8; i++) {
            float a = kPi * i / 8;
            f.rod({-1.02f * std::cos(a), -1.02f * std::sin(a), 3.56f}, {1.02f * std::cos(a), 1.02f * std::sin(a), 3.56f}, .009f, zinc, 5);
        }
        return repeat(std::move(p));
    }

    void handrail(const Frame &f, Vec3 a, Vec3 b, M id) {
        float run = length(b - a);
        int n = std::max(1, int(std::ceil(run / 1.6f)));
        for (float z : {.55f, 1.07f}) f.rod(a + Z * z, b + Z * z, .024f, id, 10);
        for (int i = 0; i <= n; i++) {
            Vec3 p = lerp(a, b, float(i) / n);
            f.rod(p - Z * .05f, p + Z * 1.07f, .024f, id, 10);
        }
    }

    void machinery() {
        auto f = group("Penthouse", plant, at(6.35f, -1.9f, roof));
        float w = 10.3f, d = 8.2f, h = 3.75f;
        siding(f.offset(0, d / 2, .25f), w, h - .25f, 5.2f);
        siding(f.local(at(0, -d / 2, .25f) * Mat4::rotation_z(kPi)), w, h - .25f, 7);
        siding(f.local(at(-w / 2, 0, .25f) * Mat4::rotation_z(kHalfPi)), d, h - .25f, 0);
        siding(f.local(at(w / 2, 0, .25f) * Mat4::rotation_z(-kHalfPi)), d, h - .25f, 4.2f);
        f.box({0, 0, .12f}, {w + .08f, d + .08f, .3f}, flat, .01f);
        f.box({0, 0, h / 2}, {w - .1f, d - .1f, h - .1f}, black);
        for (float s : {-1.f, 1.f}) {
            f.box({0, s * d / 2, h + .06f}, {w + .2f, .22f, .2f}, frame, .01f);
            f.box({s * w / 2, 0, h + .062f}, {.22f, d + .2f, .2f}, frame, .01f);
        }
        Vec3 o{6.35f, -1.9f, roof};
        ground("Penthouse roof", cover, ply, {o.x - w / 2 + .1f, o.y - d / 2 + .1f, o.x + w / 2 - .1f, o.y + d / 2 - .1f}, .25f,
               [&](Vec3 &p, SurfaceAttrs &a) {
                   float dirt = saturate(wear * (.3f + .9f * fbm(phase + p * .6f, 4)));
                   p.z = roof + h + .02f;
                   a.wear = .4f * dirt;
                   return lerp4({.49f, .49f, .465f, .57f}, {.17f, .15f, .12f, .22f}, dirt);
               });
        // Lift overrun, boiler flues and packaged air handler on the upper roof.
        auto g = f.offset(0, 0, h);
        g.box({-3.6f, 2.1f, .8f}, {2.5f, 2.7f, 1.6f}, accent, .02f);
        g.box({-3.6f, 2.1f, 1.62f}, {2.65f, 2.85f, .09f}, frame, .01f);
        for (int i = 0; i < 3; i++) {
            float u = 1.2f + .75f * i;
            g.add(geom_ops::make_hollow_cylinder(.17f, .2f, 1.9f, 28, 1, zinc, plant), at(u, -2.9f, 0));
            g.rod({u, -2.9f, 0}, {u, -2.9f, .12f}, .32f, ply, 24);
            g.rod({u, -2.9f, 1.55f}, {u, -2.9f, 1.6f}, .215f, frame, 28);
        }
        g.box({1.7f, .9f, .16f}, {4.6f, 2.1f, .24f}, zinc, .01f);
        g.box({1.7f, .9f, 1}, {4.5f, 2, 1.5f}, white, .03f);
        for (int i = 0; i < 5; i++) g.box({-.25f + i * .95f, 1.92f, 1}, {.86f, .04f, 1.3f}, white, .012f, -.1f + .05f * i);
        g.box({4.1f, .9f, .85f}, {.7f, 1.4f, .9f}, zinc, .02f);
        g.box({4.35f, .9f, .1f}, {.7f, 1.4f, .9f}, zinc, .02f);
        g.rod({-1.1f, -1.9f, 0}, {-1.1f, -1.9f, 2.6f}, .035f, zinc, 12);
        // Windsock hangs from a swivel hoop and lifts with the wind.
        g.add(grid(24, 10, orange, plant, [&](float u, float v, SurfaceAttrs &a) {
            float t = kTwoPi * u, r = lerpf(.27f, .13f, v), droop = 1.1f * v * v * (.6f - .5f * env.wind_damage);
            a.color_jitter = int(v * 5) % 2 ? .9f : -.4f;
            return Vec3{-1.1f + 1.7f * v, -1.9f + r * std::cos(t), 2.45f - droop + r * std::sin(t)};
        }));
        // Personnel door opens onto the deck bridge.
        auto door = f.local(at(-w / 2, .9f, 1.62f) * Mat4::rotation_z(kHalfPi));
        door.box({0, .04f, 1.02f}, {1.5f, .1f, 2.1f}, dark_frame, .01f);
        for (float s : {-1.f, 1.f}) door.box({s * .35f, .09f, 1.02f}, {.68f, .04f, 2}, red, .008f);

        size_t cell = tower(), fan = exhaust();
        for (float v : {-5.5f, -2.f}) out.instances[cell].add(at(14.1f, v, roof));
        for (int i = 0; i < 4; i++) out.instances[fan].add(at(2.6f + 2.5f * i, 4.75f, roof));
        // Condenser water mains on sleepers.
        for (float t : {0.f, .42f}) {
            f.tube({{5.1f, -3 + t, .75f}, {6, -3 + t, .75f}, {6.1f, -3 + t, .75f}, {6.35f, -3 + t, .9f}, {6.45f, -3 + t, 1.1f}, {6.6f, -3 + t, 1.2f}}, .13f, zinc, 16);
            f.rod({4.2f, 4.3f + t, .35f}, {-4.6f, 4.3f + t, .35f}, .075f, zinc, 12);
        }
        for (float u = -4.2f; u < 4.4f; u += 2.1f) f.box({u, 4.5f, .14f}, {.14f, .85f, .22f}, rubber, .01f);
    }

    void helipad() {
        if (!pad_deck) return;
        constexpr float half = 6.7f, cx = -8.35f;
        float z = roof + 1.78f;
        auto f = group("Helideck framing", helideck, at(cx, 0, z));
        f.box({0, 0, -.11f}, {2 * half, 2 * half, .16f}, zinc, .01f);
        for (int i = 0; i < 4; i++) {
            float t = -5.4f + 3.6f * i;
            f.box({t, 0, -.37f}, {.2f, 2 * half - .1f, .36f}, louver, .01f);
            f.box({0, t, -.33f}, {2 * half - .1f, .16f, .28f}, louver, .01f);
            for (int j = 0; j < 4; j++) {
                float v = -5.4f + 3.6f * j;
                f.box({t, v, -1.15f}, {.2f, .2f, 1.3f}, louver, .01f);
                f.box({t, v, -1.72f}, {.5f, .5f, .16f}, flat, .02f);
            }
        }
        for (int s = 0; s < 4; s++) {
            auto e = f.local(Mat4::rotation_z(s * kHalfPi));
            e.box({0, half, -.09f}, {2 * half + .1f, .1f, .26f}, frame, .01f);
            e.box({0, half - .05f, .05f}, {2 * half, .08f, .05f}, yellow, .01f);
        }
        // Coating worn through the touchdown area, stained by rotor wash and rain.
        ground("Helideck coating", helideck, deck_coat, {cx - half + .08f, -half + .08f, cx + half - .08f, half - .08f}, .16f,
               [&](Vec3 &p, SurfaceAttrs &a) {
                   Vec3 q = p - Vec3{cx, 0, 0};
                   float scuff = saturate(1.1f - length(q) * .28f) * saturate(.45f + fbm(phase + p * 1.9f, 4));
                   float seam = 1 - smoothstep(0, .09f, std::abs(std::remainder(q.x, 2.23f)));
                   float wash = fbm(phase + p * .7f, 4);
                   p.z = z + .004f;
                   a.color_jitter = clampf(.7f * wash - .5f * seam, -1, 1);
                   return lerp4({.125f, .142f, .134f, .165f}, {.23f, .22f, .195f, .25f}, saturate(wear * (.75f * scuff + .3f * wash)));
               });
        auto d = f.as(marks).offset(0, 0, .008f);
        auto mark = [&](Rect r, M id, float lift) {
            int nx = std::max(1, int((r.x1 - r.x0) / .15f)), ny = std::max(1, int((r.y1 - r.y0) / .15f));
            d.add(grid(nx, ny, id, marks, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 p{lerpf(r.x0, r.x1, u), lerpf(r.y0, r.y1, v), lift};
                float scuff = fbm(phase + p * 2.3f, 4) + .5f * std::exp(-.3f * dot(p, p));
                a.wear = saturate(wear * (.12f + .9f * scuff));
                a.color_jitter = -.6f * a.wear;
                return p;
            }));
        };
        float e = half - .5f, l = .32f;
        mark({-e, -e, e, -e + l}, stripe, 0);
        mark({-e, e - l, e, e}, stripe, 0);
        mark({-e, -e + l, -e + l, e - l}, stripe, 0);
        mark({e - l, -e + l, e, e - l}, stripe, 0);
        // White hospital cross with the red H cut over its centre square.
        float arm = 1.55f, reach = 4.55f;
        mark({-reach, -arm, reach, arm}, stripe, 0);
        mark({-arm, arm, arm, reach}, stripe, 0);
        mark({-arm, -reach, arm, -arm}, stripe, 0);
        float hh = 1.4f, hw = .95f, bar = .42f;
        mark({-hw, -hh, -hw + bar, hh}, red_paint, .004f);
        mark({hw - bar, -hh, hw, hh}, red_paint, .004f);
        mark({-hw + bar, -bar / 2, hw - bar, bar / 2}, red_paint, .004f);
        Mat4 plan = Mat4::from_basis(-X, Z, Y, {});
        lettering(d.local(at(4.35f, -4.9f, .001f) * plan), "12", 1.05f, .19f, .004f, stripe);
        mark({3.45f, -5.75f, 5.25f, -5.65f}, stripe, 0);
        mark({3.45f, -4.15f, 5.25f, -4.05f}, stripe, 0);
        mark({3.45f, -5.65f, 3.55f, -4.15f}, stripe, 0);
        mark({5.15f, -5.65f, 5.25f, -4.15f}, stripe, 0);

        // Netting on outriggers, tipped up at the lip.
        Prototype p;
        p.name = "Safety net panel";
        Frame a{p.meshes.emplace_back(), net};
        constexpr float w = 1.675f, run = 1.45f, rise = .16f;
        for (float u : {-w / 2, w / 2}) a.bar({u, -.05f, -.12f}, {u, run, rise - .12f}, .06f, .08f, zinc);
        a.rod({-w / 2, run, rise - .1f}, {w / 2, run, rise - .1f}, .024f, zinc, 10);
        a.rod({-w / 2, .05f, -.1f}, {w / 2, .05f, -.1f}, .018f, zinc, 8);
        auto &c = p.curves.emplace_back();
        c.material = rubber;
        c.part = net;
        c.type = CurveSet::CurveType::RoundBSpline;
        auto sag = [&](float u, float v) {
            return Vec3{(u - .5f) * w, v * run, lerpf(-.1f, rise - .1f, v) - .35f * u * (1 - u) * v * (1 - v)};
        };
        for (int i = 0; i <= 14; i++) {
            std::vector<Vec3> s, t;
            for (int j = 0; j <= 10; j++) {
                s.push_back(sag(i / 14.f, j / 10.f));
                t.push_back(sag(j / 10.f, i / 14.f));
            }
            c.add_strand(s, std::vector<float>(s.size(), .0045f));
            c.add_strand(t, std::vector<float>(t.size(), .0045f));
        }
        size_t nets = repeat(std::move(p));
        for (int s = 0; s < 4; s++) {
            Mat4 side = f.xf * Mat4::rotation_z(s * kHalfPi);
            for (int i = 0; i < 8; i++) {
                // The bridge interrupts the net on the penthouse side.
                if (s == 3 && (i == 4)) continue;
                out.instances[nets].add(side * at((i - 3.5f) * w, half + .05f, 0));
            }
            auto e2 = f.as(lamps).local(Mat4::rotation_z(s * kHalfPi));
            for (int i = 0; i < 5; i++) {
                float t = -half + .3f + i * (2 * half - .6f) / 5;
                e2.rod({t, half - .22f, 0}, {t, half - .22f, .06f}, .12f, yellow, 20);
                e2.add(geom_ops::make_cylinder(.085f, .05f, .1f, 20, 1, green, lamps), at(t, half - .22f, .06f));
            }
            e2.box({half * .5f, half + .25f, .05f}, {.4f, .16f, .22f}, dark_frame, .03f);
            e2.box({half * .5f, half + .16f, .06f}, {.34f, .03f, .15f}, linen, .01f);
        }
        // Bridge to the penthouse lift lobby.
        auto b = f.offset(half, -1, 0);
        float span = 6.35f - 5.15f - (cx + half);
        b.box({span / 2, 0, -.08f}, {span, 1.95f, .12f}, zinc, .01f);
        for (float v : {-.98f, .98f}) handrail(b, {.05f, v, 0}, {span, v, 0}, yellow);
        // Stair to the roof with a foam monitor at its head.
        auto s = f.offset(half - 1.6f, -half - .5f, 0);
        for (int i = 0; i < 9; i++) s.box({1.8f + .27f * i, 0, -.1f - .195f * i}, {.27f, .9f, .04f}, zinc, .005f);
        s.box({.75f, 0, -.06f}, {1.7f, .95f, .05f}, zinc, .005f);
        for (float v : {-.46f, .46f}) s.bar({1.6f, v, -.12f}, {4.1f, v, -1.72f}, .04f, .2f, yellow);
        handrail(s, {-.05f, -.46f, 0}, {1.6f, -.46f, 0}, yellow);
        for (float v : {-.46f, .46f})
            for (float h : {.55f, 1.07f}) s.rod({1.6f, v, h}, {4.05f, v, h - 1.72f}, .022f, yellow, 10);
        snow(helideck, {cx - half + .2f, -half + .2f, cx + half - .2f, half - .2f}, z - .02f);
    }

    // Type III modular ambulance, nose toward +X.
    void ambulance(Mat4 place) {
        auto f = group("Ambulance", rig, place);
        auto tone = coated("ambulance_white", {.64f, .64f, .62f}, .66f, .24f);
        f.box({-1.1f, 0, 1.62f}, {4, 2.28f, 2.05f}, tone, .07f);
        f.box({-1.1f, 0, 2.66f}, {3.86f, 2.14f, .05f}, tone, .02f);
        f.box({0, 0, .52f}, {6, 1.5f, .24f}, black);
        // Cab skin follows the bonnet, raked screen and roof in one section.
        const std::vector<Vec2> top{{.88f, 2.28f}, {1.3f, 2.3f}, {1.62f, 2.2f}, {2.28f, 1.5f}, {2.42f, 1.42f}, {3.08f, 1.24f}, {3.2f, 1.1f}, {3.24f, .58f}};
        auto width = [](float z) { return 1.02f - .16f * smoothstep(1.25f, 2.3f, z); };
        for (size_t i = 0; i + 1 < top.size(); i++) {
            Vec2 a = top[i], b = top[i + 1];
            bool screen = i == 2;
            f.add(grid(6, 8, tone, rig, [&](float u, float v, SurfaceAttrs &) {
                Vec2 q = a + (b - a) * u;
                float t = 2 * v - 1;
                return Vec3{q.x - .1f * t * t * (q.x > 2.2f), t * width(q.y), q.y - .035f * t * t};
            }));
            if (!screen) continue;
            f.add(grid(6, 8, dark_glass, rig, [&](float u, float v, SurfaceAttrs &) {
                Vec2 q = a + (b - a) * (.07f + .86f * u) + Vec2{.012f, .012f};
                float t = (2 * v - 1) * .93f;
                return Vec3{q.x - .1f * t * t * (q.x > 2.2f), t * width(q.y), q.y - .035f * t * t};
            }));
        }
        for (float s : {-1.f, 1.f}) {
            for (size_t i = 0; i + 2 < top.size(); i++) {
                Vec2 a = top[i], b = top[i + 1];
                f.add(grid(2, 6, tone, rig, [&](float u, float v, SurfaceAttrs &) {
                    if (s < 0) u = 1 - u;
                    Vec2 q = a + (b - a) * (1 - u);
                    float z = lerpf(.5f, q.y - .035f, v);
                    return Vec3{q.x - .1f * (q.x > 2.2f), s * width(z), z};
                }));
            }
            f.add(grid(3, 3, dark_glass, rig, [&](float u, float v, SurfaceAttrs &) {
                if (s < 0) u = 1 - u;
                float z = lerpf(1.42f, 2.08f, v);
                float front = 2.22f - .82f * v;
                return Vec3{lerpf(front, 1.02f, u), s * (width(z) + .008f), z};
            }));
            f.box({1.62f, s * 1.035f, 1.22f}, {.2f, .03f, .035f}, dark_frame, .008f);
            f.box({2.2f, s * 1.2f, 1.62f}, {.12f, .22f, .34f}, dark_frame, .03f);
            // Livery, compartment doors and warning lights on the module.
            f.box({-1.1f, s * 1.142f, 1.32f}, {3.99f, .012f, .26f}, red, 0);
            f.box({1.9f, s * 1.026f, 1.08f}, {1.5f, .012f, .2f}, red, 0);
            for (float u : {-2.75f, -1.9f, -.95f, .1f}) {
                f.box({u, s * 1.146f, 1.55f}, {.012f, .006f, 1.7f}, black);
                f.box({u + .1f, s * 1.155f, 1.6f}, {.05f, .025f, .13f}, zinc, .006f);
            }
            f.box({-.42f, s * 1.146f, 2.1f}, {.62f, .012f, .42f}, dark_glass);
            for (float u : {-2.75f, -1.1f, .55f}) f.box({u, s * 1.15f, 2.47f}, {.32f, .04f, .13f}, u == -1.1f ? linen : red, .012f);
            lettering(f.local(at(-1.75f, s * 1.15f, 1.98f) * Mat4::rotation_z(s > 0 ? 0 : kPi)), "EMS", .34f, .06f, .012f, blue);
            for (float u : {2.25f, -1.7f}) {
                f.rod({u, s * .74f, .4f}, {u, s * 1.03f, .4f}, .4f, rubber, 36);
                f.rod({u, s * 1.0f, .4f}, {u, s * 1.045f, .4f}, .235f, zinc, 28);
                f.rod({u, s * 1.04f, .4f}, {u, s * 1.055f, .4f}, .08f, dark_frame, 16);
                f.rod({u, s * .8f, .47f}, {u, s * 1.03f, .47f}, .49f, black, 36);
            }
            f.box({3.19f, s * .72f, .98f}, {.1f, .34f, .2f}, linen, .03f);
            f.box({-3.12f, s * .98f, 1.2f}, {.03f, .14f, .4f}, red, .01f);
            f.box({-3.105f, s * .5f, 1.55f}, {.02f, .92f, 1.75f}, tone, .008f, -.12f);
            f.box({-3.12f, s * .5f, 2.05f}, {.012f, .6f, .46f}, dark_glass);
        }
        f.box({3.24f, 0, .92f}, {.05f, .98f, .28f}, dark_frame, .012f);
        f.box({3.28f, 0, .56f}, {.18f, 2, .24f}, dark_frame, .04f);
        f.box({-3.2f, 0, .56f}, {.24f, 2.1f, .14f}, zinc, .02f);
        f.box({1.18f, 0, 2.38f}, {.3f, 1.45f, .14f}, red, .04f);
        f.box({1.18f, 0, 2.385f}, {.31f, .4f, .145f}, blue, .04f);
        f.box({.84f, 0, 2.5f}, {.05f, 1.9f, .15f}, red, .012f);
        f.box({-1.6f, .2f, 2.74f}, {.7f, .8f, .14f}, tone, .04f);
    }
    M dark_glass = coated("privacy_glass", {.012f, .015f, .017f}, .02f, .06f);

    void site() {
        constexpr float west = -17.5f, east = 17.5f, curb = y + 2.7f, far = 19;
        pad({west - 1, -y - 3, east + 1, far + 1}, 0, 5);
        Rect lane{west, curb, east, far};
        ground("Emergency drive", drive, asphalt, lane, .2f, [&](Vec3 &p, SurfaceAttrs &a) {
            float wheel = 0;
            for (float v : {12.1f, 13.9f, 16.6f, 18.1f}) wheel += std::exp(-9 * (p.y - v) * (p.y - v));
            float oil = std::exp(-1.1f * (std::pow(p.x + 4.5f, 2.f) * .3f + std::pow(p.y - 13, 2.f))) * saturate(.4f + 1.5f * fbm(phase + p * 1.7f, 3));
            float gutter = std::exp(-4 * (p.y - curb));
            float patch = fbm(phase + p * .35f, 4);
            p.z = .012f - .05f * smoothstep(.25f, 0, lane.inset(p) + .12f * fbm(p * 2.1f, 3));
            a.color_jitter = clampf(.8f * patch + .25f * wheel, -1, 1);
            a.moisture = saturate(env.moisture * (gutter + .8f * smoothstep(.1f, .4f, patch)));
            return Vec4{.068f, .067f, .064f, .086f} * (1 + .45f * patch - .55f * oil * wear - .3f * gutter);
        });
        // Concrete lane slab under the canopy resists fuel spills.
        auto f = group("Walks, curbs and lane slab", walk);
        Rng r(seed.child("slabs"));
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 2; j++)
                f.box({-10.8f + 2.9f * i, curb + 1.45f + 2.62f * j, -.05f}, {2.888f, 2.608f, .17f}, flat, .006f, r.range(-.45f, .1f));
        int n = 23;
        float step = (east - west) / n;
        for (int i = 0; i < n; i++) {
            float u = west + (i + .5f) * step;
            float drop = std::abs(u + 5) < 2 ? .1f : 0;
            f.box({u, curb - .09f, .02f - drop}, {step - .008f, .18f, .28f}, std::abs(u + 5) < 8 && !drop ? red_paint : flat, .02f, r.range(-.2f, .2f));
            for (int j = 0; j < 2; j++)
                if (u < 4 || j) f.box({u, y + .6f + 1.27f * j, .04f}, {step - .012f, 1.255f, .22f}, flat, .006f, r.range(-.35f, .2f));
        }
        f.box({0, -y - .55f, .02f}, {2 * x + .4f, 1.05f, .18f}, flat, .01f, -.2f);
        f.box({4, -y - 2, .01f}, {4.6f, 2.2f, .18f}, flat, .01f, -.1f);

        auto d = f.as(paintwork);
        auto line = [&](Vec3 a, Vec3 b, float w, M id) {
            Vec3 dir = normalize(b - a), side = cross(Z, dir) * w;
            int k = std::max(1, int(length(b - a) / .2f));
            d.add(grid(k, 1, id, paintwork, [&](float u, float v, SurfaceAttrs &s) {
                Vec3 p = lerp(a, b, u) + side * (v - .5f);
                s.wear = saturate(wear * (.25f + .8f * fbm(phase + p * 2.7f, 3)));
                s.color_jitter = -.7f * s.wear;
                return p;
            }));
        };
        constexpr float lift = .022f;
        Mat4 plan = at(9.9f, 14.55f, lift) * Mat4::from_basis(-X, Z, Y, {});
        lettering(d.local(plan), "AMBULANCE", 1.15f, .15f, .003f, stripe);
        lettering(d.local(at(0, -1.7f, 0) * plan), "ONLY", 1.15f, .15f, .003f, stripe);
        for (float v : {11.f, 15.8f}) line({2.6f, v, lift}, {17, v, lift}, .1f, stripe);
        line({-17, 15.8f, lift}, {-12.6f, 15.8f, lift}, .1f, stripe);
        // Keep-clear chevrons approaching the canopy.
        for (int i = 0; i < 5; i++) line({-16.6f + .85f * i, 11.1f, lift}, {-15.4f + .85f * i, 15.6f, lift}, .14f, stripe);
        for (int i = 0; i < 7; i++) line({-15.5f + 5.f * i, 17.3f, lift}, {-13 + 5.f * i, 17.3f, lift}, .1f, stripe);
        for (float u : {-9.f, 7.f}) {
            line({u + 1.5f, 18.2f, lift}, {u - .3f, 18.2f, lift}, .13f, stripe);
            d.add(grid(1, 1, stripe, paintwork, [&](float s, float t, SurfaceAttrs &) {
                return Vec3{u - 1.1f + .85f * s, 18.2f + (t - .5f) * .75f * s, lift};
            }));
        }

        // Illuminated wayfinding sign.
        auto s = group("Wayfinding sign", signs, at(12.2f, y + .95f, 0));
        s.box({0, 0, .1f}, {2.5f, .5f, .35f}, flat, .02f);
        s.box({0, 0, 1.1f}, {2.3f, .26f, 1.7f}, red, .02f);
        s.box({0, 0, 1.97f}, {2.36f, .32f, .06f}, frame, .008f);
        lettering(s.offset(0, .135f, 1.5f), "EMERGENCY", .27f, .05f, .012f, white);
        lettering(s.offset(.25f, .135f, .95f), "ENTRANCE", .22f, .036f, .012f, white);

        std::vector<Vec4> plants;
        for (int i = 0; i < 11; i++) plants.push_back({4.7f + .72f * i, y + .5f, .02f, .95f});
        for (int i = 0; i < 15; i++) plants.push_back({-x - .75f, -7.4f + .95f * i, 0, 1.1f});
        shrubs(*this, green_part, plants);
        ground("Planting bed", green_part, mat_id(B::PineDuffLitter), {4.1f, y - .05f, east - .1f, y + 1.24f}, .12f, [&](Vec3 &p, SurfaceAttrs &a) {
            float lump = fbm(p * 5, 3);
            p.z = .07f + .035f * lump;
            a.color_jitter = lump;
            return Vec4{.07f, .042f, .024f, .15f};
        });
        Rect yard{west - 1.3f, -y - 3, east + 1.3f, curb + .4f};
        auto hard = [&](Vec3 p) { return std::abs(p.x) < x + .1f && p.y > -y - 1.1f; };
        ground("Lawn", lawn, mat_id(B::SierraSoil), yard, .22f, [&](Vec3 &p, SurfaceAttrs &a) {
            float rim = yard.inset(p) + .7f * fbm(phase + p * .9f, 4);
            p.z = -.05f + .07f * smoothstep(0, .5f, rim);
            a.color_jitter = fbm(phase + p * 2, 3);
            return sod(p);
        });
        turf(lawn, yard, 16, .06f, [&](Vec3 p) {
            return hard(p) || (p.y > y && p.y < curb + .1f) ? 0.f : saturate(yard.inset(p) * 1.5f);
        });
        snow(lawn, {west, -y - 2.8f, east, -y - 1.1f}, .02f);
    }

    void build() {
        envelope();
        shaft();
        entrance();
        porte();
        roofing();
        machinery();
        helipad();
        if (params.get_float("ambulance", 1) > .5f) ambulance(at(-3.4f, 13.1f, .03f) * Mat4::rotation_z(kPi));
        site();
        finish(parapet * .46f, 62, 60, 3.9e6f * levels / 4);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Hospital(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("regional_hospital_wing", "building.civic",
                    "Four-storey precast hospital wing with ribbon glazing, ambulance canopy and rooftop helipad",
                    generate_asset)
