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

struct Opening {
    float x0, z0, x1, z1;
};

struct Motel : Studio {
    static constexpr float unit = 3.5f, back = -4.5f, face = 2.9f, edge = 4.5f, slab = .12f, upper = 2.88f, eave = 5.62f;
    int units = int(clampf(params.get_float("units", 8), 4, 12));
    float x = .5f * unit * units;
    Vec3 stucco{params.get_float("facade_r", .56f), params.get_float("facade_g", .475f), params.get_float("facade_b", .34f)};
    Vec3 tone{params.get_float("door_r", .035f), params.get_float("door_g", .17f), params.get_float("door_b", .175f)};

    M wall = paint("painted_stucco", B::LimeMortar, stucco, .61f, .84f, D::StuccoTrowel, .07f, 46);
    M base_coat = paint("painted_wainscot", B::LimeMortar, tone * .9f, .3f, .7f, D::StuccoTrowel, .07f, 46);
    M door_paint = coated("motel_door_enamel", tone, .34f, .4f);
    M ivory = coated("ivory_steel", {.55f, .53f, .46f}, .6f, .42f);
    M rail = coated("wrought_railing_enamel", {.55f, .54f, .5f}, .58f, .4f);
    M alloy = coated("mill_finish_window", {.36f, .365f, .36f}, .42f, .32f);
    M beige = coated("ptac_beige", {.41f, .375f, .3f}, .48f, .5f);
    M bronze = coated("dark_bronze", {.045f, .038f, .032f}, .08f, .42f);
    M red = coated("sign_red", {.42f, .025f, .018f}, .5f, .35f);
    M teal = coated("sign_teal", {.018f, .14f, .16f}, .3f, .35f);
    M amber = coated("sign_amber", {.68f, .36f, .03f}, .66f, .35f);
    M flat = paint("trowelled_concrete", B::CastConcrete, {.28f, .262f, .225f}, .32f, .85f, D::LimeMortar, .08f, 34);
    M trimwood = paint("painted_fascia", B::DarkPaintedWood, {.52f, .5f, .43f}, .6f, .6f, D::WoodGrain, .03f, 34);
    M soffit = paint("soffit_board", B::DarkPaintedWood, {.5f, .47f, .4f}, .56f, .75f, D::None);
    M room = paint("guest_room_wall", B::LimeMortar, {.45f, .37f, .27f}, .5f, .85f, D::None);
    M carpet = paint("guest_room_carpet", B::LimeMortar, {.13f, .06f, .045f}, .3f, .95f, D::None);
    M drape = paint("lined_drape", B::LimeMortar, {.5f, .42f, .3f}, .6f, .92f, D::None);
    M sheer = paint("print_drape", B::LimeMortar, {.21f, .24f, .2f}, .5f, .92f, D::None);
    M linen = paint("folded_towel", B::LimeMortar, {.66f, .66f, .64f}, .7f, .95f, D::None);
    M stripe = paint("edge_paint", B::LimeMortar, {.57f, .555f, .51f}, .59f, .78f, D::None);
    M access_blue = paint("access_blue_paint", B::LimeMortar, {.03f, .095f, .3f}, .32f, .75f, D::LimeMortar, .04f, 40);
    M rubber = paint("sealant_rubber", B::DarkInterior, {.03f, .029f, .028f}, .038f, .85f, D::LimeMortar, .03f, 50);
    M shingles() {
        M id = paint("three_tab_shingle", B::AsphaltWeathered, {.115f, .092f, .073f}, .16f, .93f, D::ShingleRoof, .3f, 1);
        auto m = out.custom_materials.get(id);
        m.density_kg_m3 = 1100;
        m.combustibility = .35f;
        return out.custom_materials.set_material(m);
    }
    M shingle = shingles();
    M zinc = mat_id(B::GalvanizedSteel), black = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);
    M asphalt = mat_id(B::AsphaltWeathered), rust = mat_id(B::RustedSteel);

    PartId walls = label("Stucco walls", "building.wall");
    PartId trim = label("Window frames", "building.window_frame");
    PartId panes = label("Window glass", "building.glass");
    PartId doors = label("Room doors", "building.door");
    PartId rooms = label("Guest rooms", "building.interior");
    PartId hvac = label("Through-wall air conditioners", "building.hvac");
    PartId gallery = label("Second floor gallery", "building.balcony");
    PartId rails = label("Railings and posts", "building.railing");
    PartId stairs = label("End stairs", "building.stair");
    PartId cover = label("Shingle roof", "building.roof");
    PartId drains = label("Gutters and leaders", "building.drainage");
    PartId signs = label("Road sign and numbers", "building.sign");
    PartId loose = label("Gallery furniture", "object.furniture");
    PartId walk = label("Walks and curbs", "ground.sidewalk");
    PartId lot = label("Parking strip", "ground.asphalt");
    PartId marks = label("Stall markings", "ground.marking");
    PartId hedge = label("Foundation shrubs", "vegetation.shrub");
    PartId lawn = label("Lawn", "vegetation.grass");

    Motel(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "roadside_motel_block", "building.commercial") {}

    // Stucco face with real reveals. Washes run down from the head of the wall.
    void pierced(const Frame &f, float w, float h, M id, const std::vector<Opening> &holes, float tint = 0) {
        std::vector<float> us{-w / 2, w / 2}, zs{0, h};
        for (auto &o : holes) {
            us.insert(us.end(), {o.x0, o.x1});
            zs.insert(zs.end(), {o.z0, o.z1});
        }
        std::sort(us.begin(), us.end());
        std::sort(zs.begin(), zs.end());
        for (size_t i = 0; i + 1 < us.size(); i++)
            for (size_t j = 0; j + 1 < zs.size(); j++) {
                float a = us[i], b = us[i + 1], c = zs[j], d = zs[j + 1];
                if (b - a < .002f || d - c < .002f) continue;
                Vec3 mid{(a + b) / 2, 0, (c + d) / 2};
                bool open = std::any_of(holes.begin(), holes.end(), [&](const Opening &o) { return mid.x > o.x0 && mid.x < o.x1 && mid.z > o.z0 && mid.z < o.z1; });
                if (open) continue;
                f.box(mid - Y * .101f, {b - a, .2f, d - c}, id, 0, tint);
                int nx = std::max(1, int((b - a) * 5)), nz = std::max(1, int((d - c) * 6));
                f.add(grid(nx, nz, id, walls, [&](float u, float v, SurfaceAttrs &s) {
                    Vec3 p{lerpf(b, a, u), 0, lerpf(c, d, v)};
                    Vec3 q = phase + f.xf.transform_point(p);
                    float wash = std::exp(-1.6f * (h - p.z)) + .8f * std::exp(-5 * p.z);
                    wash *= saturate(.45f + fbm(q * Vec3{5, 5, .5f}, 3));
                    s.wear = wear * .7f * wash;
                    s.color_jitter = clampf(tint + .3f * fbm(q * .8f, 3) - .5f * wear * wash, -1, 1);
                    return p;
                }));
            }
    }

    // A complete guest-room front. Door at +X, window and PTAC beside it.
    size_t front(int kind) {
        Rng r(seed.child("room", kind));
        Prototype p;
        p.name = "Guest room front";
        Frame f{p.meshes.emplace_back(), walls};
        constexpr float h = 2.62f, du = 1.1f, wu = -.5f;
        pierced(f, unit, h, wall, {{du - .5f, 0, du + .5f, 2.1f}, {wu - .85f, .92f, wu + .85f, 2.12f}, {wu - .54f, .2f, wu + .54f, .64f}});
        auto in = f.as(rooms);
        in.box({0, -3.4f, h / 2}, {unit, .05f, h}, room);
        in.box({0, -1.8f, .01f}, {unit, 3.2f, .02f}, carpet);
        in.box({0, -1.8f, h - .02f}, {unit, 3.2f, .03f}, soffit);
        for (float s : {-1.f, 1.f}) in.box({s * (unit / 2 - .01f), -1.8f, h / 2}, {.02f, 3.2f, h}, room);
        in.box({-.4f, -2.3f, .42f}, {1.5f, 2, .4f}, linen, .06f);
        in.box({-.4f, -3.3f, .85f}, {1.7f, .08f, .8f}, trimwood, .02f);
        // Lined drapes hang in soft folds, seldom drawn alike in two rooms.
        float open = kind == 0 ? .1f : r.range(.15f, 1.2f), lead = r.range(.25f, .75f);
        for (int s : {0, 1}) {
            float reach = std::max(.12f, (1.7f - open) * (s ? lead : 1 - lead));
            float start = s ? wu + .87f : wu - .87f;
            in.add(grid(44, 2, kind % 3 == 1 ? sheer : drape, rooms, [&](float u, float v, SurfaceAttrs &a) {
                float q = s ? u : 1 - u;
                a.color_jitter = .4f * std::sin(q * 60);
                return Vec3{start + (s ? -1 : 1) * q * reach, -.27f + .028f * std::sin(q * reach * 48), .82f + 1.36f * v};
            }));
        }
        auto w = f.as(trim);
        w.as(panes).sheet({wu + .82f, -.12f, .96f}, {-.84f, 0, 0}, {0, 0, 1.12f}, glass);
        w.as(panes).sheet({wu + .02f, -.095f, .96f}, {-.84f, 0, 0}, {0, 0, 1.12f}, glass);
        for (float z : {.94f, 2.1f}) w.box({wu, -.1f, z}, {1.7f, .1f, .045f}, alloy, .004f);
        for (float u : {-.83f, 0.f, .83f}) w.box({wu + u, -.1f, 1.52f}, {.045f, .09f, 1.16f}, alloy, .004f);
        w.bar({wu - .92f, .02f, .9f}, {wu + .92f, .02f, .9f}, .1f, .05f, wall, .008f, -.2f);
        w.box({wu, .012f, 2.17f}, {1.86f, .03f, .09f}, trimwood, .006f);
        for (float s : {-1.f, 1.f}) w.box({wu + s * .9f, .012f, 1.53f}, {.09f, .03f, 1.2f}, trimwood, .006f);

        auto d = f.as(doors);
        d.box({du, -.12f, 1.05f}, {.92f, .05f, 2.06f}, door_paint, .006f, r.range(-.35f, .3f));
        for (float s : {-1.f, 1.f}) {
            d.box({du + s * .48f, -.08f, 1.05f}, {.05f, .18f, 2.1f}, ivory, .006f);
            for (float z : {.52f, 1.52f}) {
                // Stamped panels cast a shallow shadow line.
                d.box({du + s * .2f, -.092f, z}, {.3f, .012f, z < 1 ? .68f : .86f}, door_paint, .01f, -.2f);
                d.box({du + s * .2f, -.088f, z}, {.24f, .014f, z < 1 ? .61f : .79f}, door_paint, .012f, .1f);
            }
        }
        d.box({du, -.08f, 2.08f}, {1, .18f, .05f}, ivory, .006f);
        d.box({du, -.02f, .015f}, {.98f, .22f, .03f}, zinc, .004f);
        d.box({du + .36f, -.085f, 1.03f}, {.065f, .02f, .24f}, bronze, .006f);
        d.rod({du + .36f, -.08f, 1}, {du + .36f, -.02f, 1}, .012f, zinc);
        d.bar({du + .37f, -.02f, 1}, {du + .25f, -.02f, 1}, .02f, .018f, zinc, .004f);
        d.rod({du, -.1f, 1.55f}, {du, -.088f, 1.55f}, .012f, zinc);
        d.box({du, .42f, .012f}, {.76f, .46f, .018f}, rubber, .006f, r.range(-.3f, .5f));

        auto a = f.as(hvac);
        a.box({wu, -.02f, .42f}, {1.1f, .24f, .46f}, bronze, .008f);
        a.box({wu, .05f, .42f}, {1.06f, .2f, .42f}, beige, .018f, r.range(-.2f, .2f));
        a.box({wu, .148f, .42f}, {.99f, .012f, .35f}, black);
        for (int i = 0; i < 12; i++) a.local(at(wu, .158f, .262f + i * .029f) * Mat4::rotation_x(-.5f)).box({}, {.98f, .024f, .006f}, beige);
        for (float u : {-.33f, 0.f, .33f}) a.box({wu + u, .165f, .42f}, {.018f, .014f, .36f}, beige);

        auto l = f.as(signs);
        l.rod({du - .72f, 0, 1.88f}, {du - .72f, .07f, 1.88f}, .055f, bronze, 18);
        l.add(geom_ops::make_cylinder(.05f, .042f, .15f, 18, 1, linen, signs), at(du - .72f, .1f, 1.74f));
        l.add(geom_ops::make_cylinder(.075f, .05f, .05f, 18, 1, bronze, signs), at(du - .72f, .1f, 1.89f));
        l.box({du - .72f, .01f, 1.53f}, {.25f, .018f, .16f}, bronze, .004f);
        return repeat(std::move(p));
    }

    void rooms_and_walls() {
        std::vector<size_t> kinds;
        for (int i = 0; i < 6; i++) kinds.push_back(front(i));
        auto f = group("Structure", walls);
        for (int level = 0; level < 2; level++) {
            float z = level ? upper : slab;
            for (int i = 0; i < units; i++) {
                Rng r(seed.child("key", i + 32 * level));
                float u = -x + unit * (i + .5f);
                bool office = !level && i == units - 1;
                if (office) continue;
                out.instances[kinds[r.range_int(0, 5)]].add(at(u, face, z), vary(r, .035f));
                std::string number = std::to_string((level + 1) * 100 + units - i);
                lettering(f.as(signs).offset(u + .38f, face + .022f, z + 1.53f), number, .1f, .015f, .006f, linen);
            }
        }
        // Office front at the arrival end: wide glazing and a glass door.
        auto o = f.offset(x - unit / 2, face, slab);
        pierced(o, unit, 2.62f, base_coat, {{.55f, 0, 1.5f, 2.15f}, {-1.55f, .5f, .4f, 2.15f}});
        auto in = o.as(rooms);
        in.box({0, -3.2f, 1.3f}, {unit, .05f, 2.6f}, room);
        in.box({0, -1.7f, .01f}, {unit, 3, .02f}, carpet);
        in.box({-.5f, -1.9f, .55f}, {2.1f, .6f, 1.1f}, trimwood, .02f);
        in.box({-1.2f, -3.1f, 1.7f}, {.9f, .06f, .7f}, linen);
        o.as(panes).sheet({.4f, -.1f, .5f}, {-1.95f, 0, 0}, {0, 0, 1.65f}, glass);
        o.as(panes).sheet({1.45f, -.09f, .1f}, {-.85f, 0, 0}, {0, 0, 2}, glass);
        for (float u : {-1.53f, -.57f, .38f}) o.as(trim).box({u, -.1f, 1.33f}, {.05f, .11f, 1.66f}, alloy, .004f);
        for (float z : {.52f, 2.13f}) o.as(trim).box({-.58f, -.1f, z}, {1.96f, .11f, .05f}, alloy, .004f);
        for (float u : {.59f, 1.46f}) o.as(doors).box({u, -.09f, 1.07f}, {.07f, .07f, 2.14f}, alloy, .004f);
        for (float z : {.08f, 1.f, 2.1f}) o.as(doors).box({1.02f, -.09f, z}, {.85f, .07f, z == 1 ? .05f : .12f}, alloy, .004f);
        auto blade = o.as(signs).offset(-.5f, .06f, 2.38f);
        blade.box({}, {1.7f, .08f, .36f}, teal, .012f);
        lettering(blade.offset(0, .045f, 0), "OFFICE", .22f, .035f, .012f, linen);
        out.instances[ice_machine()].add(at(x - unit - .45f, face + .42f, slab));

        // Rear and gable walls.
        std::vector<Opening> baths;
        auto rear = f.local(at(0, back, 0) * Mat4::rotation_z(kPi));
        for (int level = 0; level < 2; level++)
            for (int i = 0; i < units; i++) {
                float u = -x + unit * (i + .5f) + (i % 2 ? .9f : -.9f), z = (level ? upper : slab) + 1.35f;
                baths.push_back({u - .32f, z, u + .32f, z + .72f});
            }
        // Each storey is pierced separately so openings stay aligned to panels.
        std::vector<Opening> low(baths.begin(), baths.begin() + units), high(baths.begin() + units, baths.end());
        for (auto &h : high) h.z0 -= upper, h.z1 -= upper;
        pierced(rear, 2 * x, upper, wall, low);
        pierced(rear.offset(0, 0, upper), 2 * x, eave - upper + .1f, wall, high);
        for (auto &b : baths) {
            float u = (b.x0 + b.x1) / 2, z = (b.z0 + b.z1) / 2;
            rear.as(panes).sheet({b.x1, -.1f, b.z0}, {b.x0 - b.x1, 0, 0}, {0, 0, b.z1 - b.z0}, glass);
            rear.as(rooms).box({u, -.35f, z}, {.9f, .03f, 1}, drape, 0, -.3f);
            rear.as(trim).box({u, -.09f, z}, {.64f, .06f, .04f}, alloy);
            for (float s : {-1.f, 1.f}) {
                rear.as(trim).box({u + s * .31f, -.08f, z}, {.035f, .08f, .72f}, alloy, .004f);
                rear.as(trim).box({u, -.08f, z + s * .35f}, {.64f, .08f, .035f}, alloy, .004f);
            }
            rear.as(trim).box({u, .02f, b.z0 - .03f}, {.78f, .09f, .05f}, wall, .008f, -.3f);
        }
        rear.box({0, .012f, upper - .1f}, {2 * x, .03f, .2f}, trimwood, .006f);
        for (float s : {-1.f, 1.f}) {
            auto e = f.local(at(s * x, (back + face) / 2, 0) * Mat4::rotation_z(-s * kHalfPi));
            float w = face - back;
            for (int level = 0; level < 2; level++) pierced(e.offset(0, 0, level * upper), w, level ? eave - upper : upper, wall, {});
            // Gable triangle closes against the roof deck.
            e.add(grid(24, 3, wall, walls, [&](float u, float v, SurfaceAttrs &a) {
                float t = (.5f - u) * w;
                float yy = (back + face) / 2 + s * -t;
                a.wear = wear * .3f * v;
                return Vec3{t, .001f, eave + v * (deck(yy) - eave - .04f)};
            }));
            e.box({0, .03f, eave + .42f}, {.62f, .06f, .42f}, trimwood, .008f);
            for (int i = 0; i < 6; i++) e.local(at(0, .065f, eave + .27f + i * .06f) * Mat4::rotation_x(-.6f)).box({}, {.54f, .06f, .01f}, trimwood);
        }
        f.box({0, (back + face) / 2, -.3f}, {2 * x - .04f, face - back - .04f, .85f}, flat);
        f.as(rooms).box({0, (back + face) / 2 - 1.6f, eave / 2}, {2 * x - .5f, 3.4f, eave - .3f}, black);
        // Meter bank and conduit on the service side.
        auto m = rear.as(hvac).offset(x - 2.2f, .1f, 1.35f);
        m.box({}, {1.5f, .16f, .7f}, zinc, .01f);
        for (int i = 0; i < 4; i++) {
            m.rod({-.54f + .36f * i, .08f, .1f}, {-.54f + .36f * i, .17f, .1f}, .085f, alloy, 20);
            m.rod({-.54f + .36f * i, .17f, .1f}, {-.54f + .36f * i, .2f, .1f}, .07f, glass, 20);
        }
        m.rod({.5f, 0, .3f}, {.5f, 0, 4}, .035f, zinc, 12);
        m.rod({-.5f, 0, -1.4f}, {-.5f, 0, -.3f}, .035f, zinc, 12);
    }

    size_t ice_machine() {
        Prototype p;
        p.name = "Ice and drinks machines";
        Frame f{p.meshes.emplace_back(), loose};
        f.box({.5f, 0, .95f}, {.9f, .78f, 1.8f}, red, .03f);
        f.box({.6f, .4f, 1.12f}, {.62f, .02f, 1.3f}, linen, .01f);
        f.box({.17f, .4f, 1.15f}, {.14f, .025f, .5f}, black, .005f);
        f.box({.5f, .395f, .3f}, {.7f, .02f, .22f}, black, .005f);
        lettering(f.offset(.6f, .415f, 1.52f), "COLD", .16f, .03f, .006f, red);
        f.box({-.5f, 0, .82f}, {.86f, .74f, 1.55f}, zinc, .02f);
        f.box({-.5f, .38f, 1.2f}, {.8f, .02f, .55f}, linen, .01f);
        lettering(f.offset(-.5f, .395f, 1.2f), "ICE", .28f, .055f, .006f, teal);
        f.box({-.5f, .375f, .62f}, {.5f, .03f, .3f}, black, .01f);
        for (float u : {-.8f, -.2f, .2f, .8f}) f.box({u, 0, .03f}, {.08f, .6f, .08f}, black);
        return repeat(std::move(p));
    }

    float deck(float yy) const { return eave + .02f + (edge + .45f - std::abs(yy)) * .27f; }

    size_t railing(float w) {
        Prototype p;
        p.name = "Picket railing bay";
        Frame f{p.meshes.emplace_back(), rails};
        f.box({0, 0, 1.05f}, {w, .055f, .035f}, rail, .008f);
        f.box({0, 0, .1f}, {w, .03f, .03f}, rail, .005f);
        f.box({0, 0, .9f}, {w, .025f, .025f}, rail, .005f);
        int n = int(w / .115f);
        for (int i = 0; i < n; i++) {
            float u = (i + .5f) * w / n - w / 2;
            f.box({u, 0, .5f}, {.014f, .014f, .8f}, rail);
        }
        return repeat(std::move(p));
    }

    void balcony() {
        constexpr float wing = 1.3f;
        auto f = group("Gallery and posts", gallery);
        Rng r(seed.child("gallery"));
        for (int i = 0; i < units; i++)
            f.box({-x + unit * (i + .5f), (face + edge) / 2, upper - .1f}, {unit - .012f, edge - face, .2f}, flat, .012f, r.range(-.2f, .2f));
        for (float s : {-1.f, 1.f}) f.box({s * (x + wing / 2), (face + edge) / 2, upper - .1f}, {wing, edge - face, .2f}, flat, .012f, .1f * s);
        f.box({0, edge - .06f, upper - .27f}, {2 * x + 2 * wing, .1f, .16f}, rail, .008f);
        f.box({0, edge + .012f, upper - .1f}, {2 * x + 2 * wing, .02f, .12f}, base_coat, .004f);
        size_t bay = railing(unit - .1f), end = railing(wing - .1f), side = railing(edge - face - .1f);
        auto p = f.as(rails);
        for (int i = 0; i <= units; i++) {
            float u = -x + unit * i;
            p.box({u, edge - .06f, (slab + upper) / 2 - .1f}, {.1f, .1f, upper - slab - .2f}, rail, .008f);
            p.box({u, edge - .06f, (upper + eave) / 2 - .02f}, {.09f, .09f, eave - upper}, rail, .008f);
            p.box({u, edge - .06f, slab + .012f}, {.2f, .2f, .024f}, rail, .004f);
            if (wear > .35f && r.chance(.6f)) p.box({u, edge - .06f, slab + .05f}, {.103f, .103f, .06f}, rust, .008f);
            if (i < units) out.instances[bay].add(at(u + unit / 2, edge - .06f, upper));
        }
        for (float s : {-1.f, 1.f}) {
            out.instances[end].add(at(s * (x + wing / 2), edge - .06f, upper));
            out.instances[side].add(at(s * (x + wing - .05f), (face + edge) / 2 - .03f, upper) * Mat4::rotation_z(kHalfPi));
            for (float v : {face + .05f, edge - .06f}) {
                p.box({s * (x + wing - .05f), v, upper + .5f}, {.055f, .055f, 1.1f}, rail, .006f);
                p.box({s * (x + wing - .05f), v, upper / 2 - .1f}, {.1f, .1f, upper}, rail, .008f);
            }
            stair(s);
        }
        // Soffit light pans under the slab.
        for (int i = 0; i < units; i += 2) p.as(signs).rod({-x + unit * (i + 1.f), 3.7f, upper - .25f}, {-x + unit * (i + 1.f), 3.7f, upper - .2f}, .14f, linen, 24);
        furniture();
    }

    // Open-riser stairs drop along each gable from the gallery landing.
    void stair(float s) {
        constexpr int n = 16;
        constexpr float run = .28f;
        auto f = group("End stair", stairs, at(s * (x + .68f), face, 0));
        float rise = (upper - slab) / n, w = 1.08f;
        for (int i = 1; i < n; i++) {
            float z = upper - i * rise, v = -(i - .5f) * run;
            f.box({0, v, z - .03f}, {w, .3f, .06f}, flat, .01f, (i % 3 - 1) * .12f);
            f.box({0, v + .14f, z + .001f}, {w, .03f, .006f}, amber);
        }
        Vec3 a{0, 0, upper - .16f}, b{0, -(n - .2f) * run, slab + .02f};
        for (float u : {-w / 2 - .02f, w / 2 + .02f}) {
            Vec3 o = X * u;
            f.bar(a + o, b + o, .05f, .26f, rail, .006f);
            for (float h : {.95f, .52f}) f.rod(a + o + Z * h, b + o + Z * h, .022f, rail, 12);
            for (int i = 0; i <= 5; i++) {
                Vec3 p = lerp(a, b, .01f + .97f * i / 5.f) + o;
                f.rod(p, p + Z * .97f, .02f, rail, 10);
            }
        }
        f.as(walk).box({0, -n * run - .1f, slab / 2 - .1f}, {1.5f, 1.5f, slab + .2f}, flat, .01f);
    }

    void furniture() {
        // Shell-back lawn chair on a bent tube base.
        size_t first = out.instances.size();
        for (int k = 0; k < 2; k++) {
            Prototype p;
            p.name = "Shell-back metal chair";
            Frame f{p.meshes.emplace_back(), loose};
            M paint_id = k ? door_paint : ivory;
            for (int t : {0, 1})
                f.add(grid(12, 10, paint_id, loose, [&](float u, float v, SurfaceAttrs &) {
                    float a = 2 * u - 1;
                    if (t) u = 1 - u, a = -a;
                    if (t) return Vec3{.25f * a * (1.05f - .35f * v * v), -.21f - .16f * v + .05f * a * a, .42f + .46f * v * (1 - .22f * a * a)};
                    return Vec3{.25f * a, -.22f + .44f * v, .4f - .035f * (1 - a * a) + .03f * v};
                }));
            for (float s : {-1.f, 1.f})
                f.tube({{s * .27f, -.3f, .02f}, {s * .27f, .2f, .02f}, {s * .28f, .27f, .1f}, {s * .28f, .2f, .56f}, {s * .28f, .08f, .62f}, {s * .28f, -.24f, .6f}}, .013f, zinc, 8, 4);
            f.rod({-.27f, -.3f, .02f}, {.27f, -.3f, .02f}, .013f, zinc, 8);
            repeat(std::move(p));
        }
        for (int level = 0; level < 2; level++)
            for (int i = 0; i < units; i++) {
                Rng r(seed.child("chair", i + 40 * level));
                if (!r.chance(.55f) || (!level && i >= units - 2)) continue;
                float yaw = r.range(-.3f, .3f), shift = r.range(-.12f, .12f);
                out.instances[first + r.range_int(0, 1)].add(at(-x + unit * (i + .5f) - 1.45f + shift, face + .42f, level ? upper : slab) * Mat4::rotation_z(yaw), vary(r, .1f));
            }
        // Housekeeping cart left outside an open room.
        auto c = group("Housekeeping cart", loose, at(-x + unit * 2.55f, face + .75f, upper));
        for (float z : {.18f, .55f, .95f}) c.box({0, 0, z}, {1.05f, .46f, .03f}, zinc, .006f);
        for (float u : {-.5f, .5f})
            for (float v : {-.2f, .2f}) {
                c.rod({u, v, .08f}, {u, v, 1.02f}, .014f, zinc, 8);
                c.rod({u, v - .012f, .04f}, {u, v + .012f, .04f}, .04f, black, 14);
            }
        for (int i = 0; i < 5; i++) c.box({-.3f + .28f * (i % 3), 0, .62f + .1f * (i / 3)}, {.25f, .38f, .1f}, linen, .025f);
        c.box({.05f, 0, 1.01f}, {.5f, .3f, .1f}, linen, .03f);
        c.box({.64f, 0, .6f}, {.24f, .44f, .72f}, drape, .06f);
    }

    void roofing() {
        auto f = group("Shingle roof", cover);
        float w = x + .55f, run = edge + .45f, ridge = deck(0);
        float slope = std::atan(.27f), len = run / std::cos(slope);
        for (float s : {-1.f, 1.f}) {
            auto r = f.local(Mat4::rotation_z(s > 0 ? 0 : kPi));
            r.add(grid(int(w * 6), 30, shingle, cover, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 p{lerpf(w, -w, u), lerpf(run + .03f, 0, v), 0};
                float sag = .012f * fbm(phase + p * .5f + Vec3(s), 3);
                p.z = deck(p.y) + .05f + sag;
                float stain = saturate(fbm(phase + p * Vec3{1.6f, .25f, 1} + Vec3(s * 5), 4) + .1f);
                a.wear = wear * .55f * stain;
                a.color_jitter = clampf(1.1f * fbm(phase + p * Vec3{.9f, 2.5f, 1} * 1.4f, 3), -1, 1);
                return p;
            }));
            // Plywood underside, fascia, drip edge and gutter.
            r.local(at(0, run / 2, (deck(0) + deck(run)) / 2) * Mat4::rotation_x(-slope)).box({}, {2 * w - .04f, len - .02f, .05f}, soffit);
            r.box({0, run - .02f, deck(run) - .06f}, {2 * w, .04f, .2f}, trimwood, .006f);
            r.box({0, run + .015f, deck(run) + .045f}, {2 * w + .02f, .05f, .012f}, zinc);
            auto g = r.as(drains);
            g.box({0, run + .07f, deck(run) - .06f}, {2 * w, .1f, .015f}, trimwood);
            g.box({0, run + .12f, deck(run) - .01f}, {2 * w, .012f, .11f}, trimwood, .003f);
            for (float u : {-w, w}) g.box({u, run + .07f, deck(run) - .01f}, {.012f, .1f, .11f}, trimwood);
            g.box({0, run + .07f, deck(run) - .035f}, {2 * w - .04f, .085f, .01f}, black);
            for (float t : {-1.f, 1.f}) {
                r.bar({t * w, run, deck(run) - .05f}, {t * w, 0, ridge - .05f}, .04f, .22f, trimwood, .006f);
                float u = t * (x - .1f), wallY = s > 0 ? edge - .06f : -back + .06f;
                g.tube({{u, run + .07f, deck(run) - .06f}, {u, run + .07f, deck(run) - .2f}, {u, wallY + .06f, deck(run) - .55f}, {u, wallY + .06f, deck(run) - .8f}}, .038f, trimwood, 8, 3);
                g.box({u, wallY + .06f, (deck(run) - .8f) / 2 + .1f}, {.075f, .06f, deck(run) - .75f}, trimwood, .01f);
                g.bar({u, wallY + .06f, .16f}, {u, wallY + .32f, .12f}, .07f, .06f, trimwood, .008f);
            }
        }
        // Boarded gallery ceiling, closed at each gable.
        f.box({0, (face + run) / 2 - .05f, 5.53f}, {2 * w - .1f, run - face + .1f, .03f}, soffit);
        for (float s : {-1.f, 1.f})
            f.add(grid(6, 1, trimwood, cover, [&](float u, float v, SurfaceAttrs &) {
                float yy = lerpf(face - .05f, run - .04f, s > 0 ? u : 1 - u);
                return Vec3{s * (w - .06f), yy, lerpf(5.52f, deck(yy) - .02f, v)};
            }));
        // Hip-and-ridge caps overlap away from the weather.
        Rng q(seed.child("caps"));
        for (int i = 0; i < int(2 * w / .16f); i++)
            for (float s : {-1.f, 1.f})
                f.local(at(-w + .08f + .16f * i, s * .07f, ridge + .062f + .004f * (i % 2)) * Mat4::rotation_x(-s * slope)).box({}, {.19f, .16f, .012f}, shingle, .003f, q.range(-.6f, .4f));
        for (int i = 0; i < units; i++) {
            float u = -x + unit * (i + .5f) + (i % 2 ? 1.1f : -1.1f), v = -2.7f, z = deck(v);
            f.box({u, v, z + .06f}, {.34f, .34f, .025f}, zinc, .003f);
            f.rod({u, v, z}, {u, v, z + .36f}, .045f, zinc, 16);
            f.rod({u, v, z + .05f}, {u, v, z + .11f}, .07f, rubber, 16);
            if (i % 2) continue;
            // Slant-back box vents exhaust the bathrooms.
            auto b = f.local(at(u + 1.2f, 1.6f, deck(1.6f) + .05f) * Mat4::rotation_x(-slope));
            b.box({0, 0, .015f}, {.46f, .46f, .012f}, bronze, .002f);
            b.box({0, .02f, .09f}, {.3f, .32f, .13f}, bronze, .02f);
        }
        if (env.wind_damage > .25f)
            for (int i = 0; i < int(60 * env.wind_damage); i++) {
                float u = q.range(-w + .3f, w - .3f), v = q.range(.4f, run - .3f);
                f.local(at(u, v, deck(v) + .055f) * Mat4::rotation_x(-slope)).box({}, {q.range(.2f, .6f), .14f, .004f}, rubber);
            }
    }

    void sign() {
        auto f = group("Pylon sign", signs, at(-x - 2.9f, 9.3f, 0) * Mat4::rotation_z(-.34f));
        f.box({0, 0, .1f}, {2.9f, 1.1f, .55f}, flat, .03f);
        for (float u : {-.95f, .95f}) {
            f.box({u, 0, 3.4f}, {.2f, .2f, 6.8f}, bronze, .015f);
            f.box({u, 0, .4f}, {.36f, .36f, .04f}, bronze, .005f);
        }
        f.box({0, 0, 5.9f}, {3.5f, .36f, 1.35f}, red, .05f);
        f.box({0, 0, 4.88f}, {2.6f, .3f, .55f}, teal, .03f);
        f.box({0, 0, 6.68f}, {3.6f, .42f, .08f}, amber, .02f);
        f.box({0, 0, 5.2f}, {3.6f, .42f, .06f}, amber, .02f);
        f.box({0, 0, 3.95f}, {2.1f, .16f, .85f}, linen, .02f);
        for (int s : {0, 1}) {
            auto e = f.local(Mat4::rotation_z(s * kPi));
            lettering(e.offset(0, .2f, 5.93f), "MOTEL", .86f, .13f, .06f, linen);
            lettering(e.offset(0, .165f, 4.88f), "VACANCY", .3f, .045f, .04f, linen);
            lettering(e.offset(0, .09f, 4.14f), "FREE TV", .24f, .035f, .012f, red);
            lettering(e.offset(0, .09f, 3.76f), "AC POOL", .2f, .03f, .012f, bronze);
            // Marquee bulbs chase around the cabinet.
            for (int i = 0; i < 13; i++)
                for (float z : {5.31f, 6.55f}) e.rod({-1.62f + .27f * i, .18f, z}, {-1.62f + .27f * i, .215f, z}, .028f, linen, 10);
        }
    }

    void site() {
        constexpr float curb = 5.75f, far = 12.4f;
        float west = -x - 1.7f, east = x + 1.7f;
        pad({west - 2.4f, back - 2, east + .6f, far + .5f}, 0, 4);
        auto f = group("Walks and curb", walk);
        Rng r(seed.child("walk"));
        for (int i = 0; i < units * 2; i++) {
            float w = (2 * x + 2.8f) / (units * 2), u = -x - 1.4f + (i + .5f) * w;
            f.box({u, 3.62f, slab / 2 - .11f}, {w - .012f, 1.5f, slab + .22f}, flat, .008f, r.range(-.35f, .2f));
            f.box({u, 4.99f, slab / 2 - .11f}, {w - .012f, 1.2f, slab + .22f}, flat, .008f, r.range(-.35f, .2f));
            f.box({u, curb - .08f, slab / 2 - .13f}, {w - .008f, .17f, slab + .27f}, flat, .02f, r.range(-.5f, -.05f));
        }
        f.box({0, back - .45f, .01f}, {2 * x + .6f, .85f, .14f}, flat, .01f, -.3f);
        Rect strip{west, curb, east, far};
        int stalls = std::max(3, int((east - west) / 2.72f));
        float pitch = (east - west) / stalls;
        ground("Parking strip", lot, asphalt, strip, .16f, [&](Vec3 &p, SurfaceAttrs &a) {
            float u = std::remainder(p.x - west - pitch / 2, pitch);
            float patch = fbm(phase + p * .5f, 4);
            float drip = std::exp(-3 * (u * u + .5f * std::pow(p.y - 7.3f, 2.f))) * saturate(.55f + 1.8f * fbm(phase + p * 2.6f, 3));
            float track = std::exp(-22 * std::pow(std::abs(u) - .75f, 2.f));
            float gutter = std::exp(-5 * (p.y - curb));
            float sealed = smoothstep(.02f, .06f, fbm(phase + Vec3{2, 9, 1} + p * .23f, 2) - .12f);
            p.z = .014f - .06f * smoothstep(.3f, 0, strip.inset(p) + .15f * fbm(p * 1.8f, 3));
            a.color_jitter = clampf(.7f * patch + .2f * track, -1, 1);
            a.moisture = saturate(env.moisture * (.9f * gutter + smoothstep(.12f, .4f, patch)) + .4f * drip * wear);
            return Vec4{.077f, .075f, .071f, .097f} * ((1 + .4f * patch) * (1 - .68f * drip * wear) * (1 - .32f * gutter) * (1 - .33f * sealed));
        });
        auto d = f.as(marks);
        auto line = [&](Vec3 a, Vec3 b, float w, M id, float z = .021f) {
            Vec3 dir = normalize(b - a), side = cross(Z, dir) * w;
            d.add(grid(std::max(1, int(length(b - a) / .15f)), 1, id, marks, [&](float u, float v, SurfaceAttrs &s) {
                Vec3 p = lerp(a, b, u) + side * (v - .5f);
                p.z = z;
                s.wear = saturate(wear * (.3f + 1.1f * fbm(phase + p * 2.4f, 3)));
                s.color_jitter = -.8f * s.wear;
                return p;
            }));
        };
        for (int i = 0; i <= stalls; i++) {
            float u = std::clamp(west + i * pitch, west + .1f, east - .1f);
            line({u, curb + .1f, 0}, {u, curb + 5.1f, 0}, .1f, stripe);
        }
        // Accessible stall and hatched aisle beside the office.
        float centre = east - 1.5f * pitch;
        for (int i = 0; i < 8; i++) line({east - pitch + .1f, curb + .3f + .62f * i, 0}, {east - .1f, curb + .85f + .62f * i, 0}, .09f, stripe);
        line({centre, curb + 2.1f, 0}, {centre, curb + 3.7f, 0}, 1.6f, access_blue);
        Vec3 o{centre, curb + 2.9f, 0};
        auto stroke = [&](std::vector<Vec2> pts) {
            for (size_t i = 0; i + 1 < pts.size(); i++) line(o + Vec3{pts[i].x, pts[i].y, 0}, o + Vec3{pts[i + 1].x, pts[i + 1].y, 0}, .08f, stripe, .024f);
        };
        std::vector<Vec2> wheel;
        for (int i = 0; i <= 14; i++) wheel.push_back({-.07f + .3f * std::cos(2.2f + .29f * i), -.2f + .3f * std::sin(2.2f + .29f * i)});
        stroke(wheel);
        stroke({{-.1f, .42f}, {-.06f, 0}, {.2f, 0}, {.36f, -.42f}, {.48f, -.38f}});
        stroke({{-.08f, .22f}, {.16f, .22f}});
        d.add(geom_ops::make_cylinder(.08f, .08f, .002f, 16, 1, stripe, marks), at(o.x - .11f, o.y + .56f, .022f));

        Prototype stop;
        stop.name = "Precast wheel stop";
        Frame s{stop.meshes.emplace_back(), walk};
        s.box({0, 0, .06f}, {1.8f, .16f, .13f}, flat, .035f);
        for (float u : {-.62f, .62f}) s.rod({u, 0, .12f}, {u, 0, .129f}, .022f, rust, 10);
        for (float u : {-.3f, .3f}) s.box({u, 0, .03f}, {.12f, .17f, .05f}, black);
        size_t id = repeat(std::move(stop));
        for (int i = 0; i < stalls - 1; i++) {
            Rng q(seed.child("stop", i));
            float skew = q.range(-.03f, .03f), nudge = q.range(-.05f, .05f);
            out.instances[id].add(at(west + (i + .5f) * pitch, curb + .58f + nudge, .012f) * Mat4::rotation_z(skew), vary(q, .16f));
        }

        std::vector<Vec4> plants;
        for (int i = 0; i < 6; i++) plants.push_back({-x - 3.9f + .4f * i, 8.6f + .1f * (i % 2), 0, .75f});
        for (float t : {-1.f, 1.f})
            for (int i = 0; i < 3; i++) plants.push_back({t * (x + 2.1f), -4 + 1.1f * i, 0, 1});
        shrubs(*this, hedge, plants);
        Rect yard{west - 2.6f, back - 2, east + 1.3f, far + .1f};
        ground("Lawn", lawn, mat_id(B::SierraSoil), yard, .2f, [&](Vec3 &p, SurfaceAttrs &a) {
            float rim = yard.inset(p) + .7f * fbm(phase + p * .9f, 4);
            bool paved = strip.inset(p) > .25f;
            p.z = paved ? -.2f : -.05f + .058f * smoothstep(0, .5f, rim);
            a.color_jitter = fbm(phase + p * 2, 3);
            return sod(p);
        });
        turf(lawn, yard, 20, .065f, [&](Vec3 p) {
            Rect house{-x - 1.5f, back - .95f, x + 1.5f, curb};
            return house.inset(p) > 0 || strip.inset(p) > .05f ? 0.f : saturate(yard.inset(p) * 1.5f);
        });
        snow(walk, {-x - 1.2f, edge + .2f, x + 1.2f, curb - .2f}, slab);
    }

    void build() {
        rooms_and_walls();
        balcony();
        roofing();
        if (params.get_float("sign", 1) > .5f) sign();
        site();
        finish(2.9f, 40, 48, 78000.f * units);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Motel(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("roadside_motel_block", "building.commercial",
                    "Two-storey exterior-corridor motel with steel gallery railings, end stairs and striped parking",
                    generate_asset)
