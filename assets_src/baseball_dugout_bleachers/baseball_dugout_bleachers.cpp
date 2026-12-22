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
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};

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

// Woven panel spanning local X and Z from the origin. Neighbouring wires turn in
// opposite phase and meet at the knuckles.
size_t chainlink(Studio &s, PartId part, M id, float w, float h) {
    constexpr float cell = .037f;
    Prototype p;
    p.name = "Chain-link fabric";
    auto &c = p.curves.emplace_back();
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = id;
    c.part = part;
    int wires = int(std::round(w / cell)), turns = int(std::round(h / cell));
    for (int i = 0; i <= wires; i++) {
        std::vector<Vec3> path;
        // The spline rounds each bend to 78% of its control amplitude.
        float amp = .5f * w / wires * (i % 2 ? 1.28f : -1.28f);
        for (int j = 0; j <= 3 * turns; j++) {
            float t = float(j) / 3, frac = t - std::floor(t);
            float zig = (int(t + .001f) % 2 ? -1.f : 1.f) * (1 - 2 * frac);
            path.push_back({w * float(i) / wires + amp * zig, .003f * zig, h * t / turns});
        }
        c.add_strand(path, std::vector<float>(path.size(), .0017f));
    }
    return s.repeat(std::move(p));
}

struct Ballpark : Studio {
    static constexpr float floor_z = -.5f, west = -6.95f, east = .45f, back = -2.75f, front = .55f;
    int tiers = int(clampf(params.get_float("tiers", 5), 3, 8));
    Vec3 team{params.get_float("team_r", .018f), params.get_float("team_g", .047f), params.get_float("team_b", .16f)};

    M block = paint("painted_block", B::LimeMortar, {.47f, .455f, .41f}, .53f, .83f, D::LimeMortar, .16f, 44);
    M joint = paint("block_mortar", B::LimeMortar, {.17f, .16f, .14f}, .22f, .9f, D::LimeMortar, .2f, 60);
    M flat = paint("dugout_concrete", B::CastConcrete, {.255f, .24f, .205f}, .3f, .86f, D::LimeMortar, .09f, 34);
    M navy = coated("team_enamel", team, .22f, .42f);
    M white = coated("white_enamel", {.62f, .62f, .59f}, .64f, .42f);
    M plank = coated("ribbed_aluminum_plank", {.47f, .475f, .47f}, .5f, .4f);
    M groove = coated("plank_groove", {.14f, .142f, .14f}, .17f, .55f);
    M galv = coated("hot_dip_galvanizing", {.31f, .325f, .33f}, .36f, .5f);
    M yellow = coated("fence_cap_yellow", {.65f, .43f, .025f}, .67f, .5f);
    M orange = coated("cooler_orange", {.6f, .13f, .015f}, .62f, .45f);
    M red = coated("helmet_red", {.36f, .02f, .018f}, .45f, .2f);
    M ash = paint("ash_bat", B::PonderosaSapwood, {.45f, .29f, .14f}, .56f, .38f, D::WoodGrain, .03f, 22);
    M rubber = paint("molded_rubber", B::DarkInterior, {.028f, .028f, .029f}, .036f, .8f, D::LimeMortar, .03f, 50);
    M leather = paint("ball_leather", B::LimeMortar, {.55f, .52f, .45f}, .62f, .75f, D::None);
    M chalk = paint("line_marking_chalk", B::LimeMortar, {.6f, .585f, .55f}, .62f, .95f, D::LimeMortar, .06f, 60);
    M sheet() {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = "weathered_corrugated_roof";
        m.reflectance = Spectrum12::from_rgb_and_nir({.25f, .25f, .24f}, .27f);
        m.metallic = .12f;
        m.roughness = .62f;
        m.weathering_tint = {.2f, .085f, .035f};
        return out.custom_materials.register_material(m);
    }
    M tin = sheet();
    M dirt = mat_id(B::GravelRoad), clay = mat_id(B::SierraSoil), rust = mat_id(B::RustedSteel);

    PartId walls = label("Concrete block walls", "structure.wall");
    PartId mortar = label("Mortar joints", "structure.mortar");
    PartId pit = label("Recessed floor and steps", "structure.foundation");
    PartId roof = label("Corrugated roof", "structure.roof");
    PartId frame = label("Structural steel", "structure.frame");
    PartId bench = label("Team bench", "structure.bench");
    PartId gear = label("Team equipment", "object.sports_equipment");
    PartId fence = label("Protective fence", "structure.fence");
    PartId seats = label("Bleacher planks", "structure.seating");
    PartId under = label("Bleacher understructure", "structure.frame");
    PartId guard = label("Guardrails", "structure.railing");
    PartId signs = label("Team lettering", "structure.sign");
    PartId apron = label("Crushed stone apron", "ground.gravel");
    PartId infield = label("Infield clay", "ground.soil");
    PartId turf_part = label("Outfield turf", "vegetation.grass");

    Ballpark(AssetGeometry &o, Seed s, const EnvState &e, const AssetParams &p)
        : Studio(o, s, e, p, "baseball_dugout_bleachers", "structure.recreation") {}

    size_t units = 0;
    void block_units() {
        units = out.instances.size();
        for (int k = 0; k < 4; k++) {
            Prototype p;
            p.name = "Concrete masonry unit";
            Vec3 half{.195f, .095f, .095f}, q = Rng(seed.child("mould", k)).unit_sphere() * 9;
            auto m = geom_ops::make_beveled_box(half, .005f, block, walls);
            for (size_t i = 0; i < m.positions.size(); i++) {
                m.positions[i] += m.normals[i] * (.0025f * gradient_noise(q + m.positions[i] * 21));
                m.attrs[i].color_jitter = .3f * gradient_noise(q + m.positions[i] * 6);
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
    }
    // Running bond on a .4 x .2 m module, the lower courses in team colour.
    void masonry(const Frame &f, float w, int courses, uint64_t key) {
        float h = courses * .2f;
        f.as(mortar).box({0, -.095f, h / 2}, {w - .008f, .176f, h - .004f}, joint);
        int n = int(std::round(w / .4f));
        float step = w / n;
        for (int j = 0; j < courses; j++)
            for (int i = 0; i <= n; i++) {
                Rng r(seed.child("cmu", key).child(j * 64 + i));
                float a = std::max(0.f, (i - .5f * (j % 2)) * step), b = std::min(w, (i + 1 - .5f * (j % 2)) * step);
                if (b - a < .05f) continue;
                auto s = vary(r, .13f);
                float z = (j + .5f) * .2f;
                float grime = wear * (.5f * std::exp(-2.6f * z) + .3f * std::exp(-4 * (h - z)));
                Vec3 tone = j < 6 ? Vec3{team.x / .47f, team.y / .455f, team.z / .41f} * 1.35f : Vec3(1);
                // Impact scars and peeling expose bare block in places.
                if (j < 6 && r.chance(.07f * wear)) tone = lerp(tone, Vec3{.55f, .54f, .53f}, .45f);
                s.tint_scale = s.tint_scale * tone * (1 - grime);
                s.nir_scale *= (j < 6 ? .45f : 1.f) * (1 - grime);
                float depth = r.range(-.0015f, .0015f);
                out.instances[units + r.range_int(0, 3)].add(
                    f.xf * at((a + b - w) / 2, -.095f + depth, z) * Mat4::scale({(b - a - .01f) / .39f, 1, 1}), s);
            }
    }

    void dugout() {
        block_units();
        constexpr float cx = (west + east) / 2, w = east - west;
        auto f = group("Dugout shell", walls);
        // Face outward on all three sides, footings bearing below the pit floor.
        masonry(f.local(at(cx, back, floor_z - .2f) * Mat4::rotation_z(kPi)), w, 14, 1);
        masonry(f.local(at(west, (back + .3f) / 2, floor_z - .2f) * Mat4::rotation_z(kHalfPi)), .3f - back, 14, 2);
        masonry(f.local(at(east, (back + .3f) / 2, floor_z - .2f) * Mat4::rotation_z(-kHalfPi)), .3f - back, 14, 3);
        f.box({cx, back + .095f, 2.13f}, {w, .21f, .06f}, flat, .01f);
        for (float u : {west + .095f, east - .095f}) f.box({u, (back + .3f) / 2, 2.13f}, {.21f, .3f - back, .06f}, flat, .01f);
        // Service side: vent blocks under the eave, a gutter and a hose bib.
        auto r = f.as(frame).local(at(cx, back, 0) * Mat4::rotation_z(kPi));
        for (int i = 0; i < 6; i++) {
            float u = (i - 2.5f) * 1.2f;
            r.box({u, -.004f, 1.8f}, {.39f, .03f, .19f}, rubber);
            for (int j = 0; j < 4; j++) r.local(at(u, .016f, 1.735f + j * .045f) * Mat4::rotation_x(-.6f)).box({}, {.38f, .045f, .006f}, galv);
        }
        r.box({0, .36f, 2.22f}, {w + .5f, .1f, .012f}, navy);
        r.box({0, .41f, 2.265f}, {w + .5f, .012f, .1f}, navy, .003f);
        for (float s : {-1.f, 1.f}) {
            float u = s * (w / 2 - .25f);
            r.tube({{u, .36f, 2.22f}, {u, .34f, 2.12f}, {u, .06f, 1.92f}, {u, .05f, 1.8f}}, .035f, navy, 10, 3);
            r.box({u, .045f, 1.f}, {.075f, .06f, 1.65f}, navy, .01f);
            r.bar({u, .05f, .16f}, {u, .32f, .07f}, .07f, .06f, navy, .008f);
            r.box({u, .55f, .02f}, {.35f, .6f, .06f}, flat, .015f);
        }
        r.rod({1.1f, .02f, 0}, {1.1f, .02f, .62f}, .013f, galv, 8);
        r.rod({1.1f, .02f, .62f}, {1.1f, .12f, .6f}, .016f, yellow, 10);
        auto g = f.as(pit);
        g.box({cx, (back + front) / 2, floor_z - .1f}, {w - .2f, front - back - .1f, .2f}, flat);
        ground("Pit floor", pit, flat, {west + .19f, back + .19f, east - .19f, front - .1f}, .1f, [&](Vec3 &p, SurfaceAttrs &a) {
            float grit = saturate(.45f + fbm(phase + p * 1.8f, 4)) * smoothstep(back, front, p.y);
            p.z = floor_z + .004f + .012f * grit;
            a.moisture = env.moisture * smoothstep(.1f, .4f, fbm(phase + p * .9f, 3));
            return lerp4({.25f, .235f, .2f, .29f}, {.17f, .085f, .045f, .24f}, saturate(grit * 1.1f));
        });
        // Front retaining curb carries the fence, stopping short of both stairs.
        constexpr float gap = 1.15f;
        g.box({cx, front - .1f, -.27f}, {w - 2 * gap, .2f, .78f}, flat, .018f);
        for (float s : {-1.f, 1.f}) {
            float u = s < 0 ? west + gap / 2 : east - gap / 2;
            for (int i = 0; i < 3; i++) g.box({u, front - .1f - .29f * i, floor_z / 2 - .17f * (i + 1) - .07f + .17f}, {gap - .02f, .3f, .5f}, flat, .012f, -.1f * i);
            for (int i = 0; i < 3; i++) g.box({u, front + .035f - .29f * i, .012f - .17f * i}, {gap - .04f, .035f, .008f}, yellow);
        }

        auto t = f.as(frame);
        auto top = [](float y) { return 2.62f + .075f * (y - .9f); };
        for (int i = 0; i < 5; i++) {
            float u = west + .12f + i * (w - .24f) / 4;
            t.box({u, front - .1f, (top(front) - .55f) / 2}, {.09f, .09f, top(front) + .35f}, navy, .008f);
            t.box({u, front - .1f, .135f}, {.2f, .2f, .014f}, galv, .002f);
            t.bar({u, back - .1f, top(back) - .09f}, {u, .95f, top(.95f) - .09f}, .06f, .11f, navy, .006f);
            t.box({u, back + .1f, 2.23f}, {.06f, .12f, .15f}, navy, .004f);
        }
        for (float v : {back + .1f, -1.f, front - .1f, .92f}) t.bar({west - .15f, v, top(v) - .025f}, {east + .15f, v, top(v) - .025f}, .05f, .05f, navy, .004f);
        // Lapped sheets shed toward the rear, away from the playing side.
        auto deck = group("Corrugated roof sheets", roof);
        deck.m.double_sided = true;
        float len = 4.15f;
        int sheets = 9;
        float sw = (w + .5f) / sheets;
        for (int i = 0; i < sheets; i++) {
            Rng r(seed.child("sheet", i));
            float lift = i % 2 ? .006f : 0, tint = r.range(-.35f, .3f);
            float torn = env.wind_damage > .5f && i == 6 ? .35f : 0;
            std::vector<Vec4> zinc;
            Mesh lap = grid(48, 26, tin, roof, [&](float u, float v, SurfaceAttrs &a) {
                float x = west - .25f + sw * (i + u * 1.06f - .03f), y = lerpf(back - .3f, back - .3f + len, v);
                float run = fbm(phase + Vec3{x * 7, y * .6f, float(i)}, 3);
                float oxide = saturate(wear * (.9f * std::exp(-6 * v) + 1.5f * smoothstep(.02f, .32f, run) + .5f * std::exp(-30 * std::min(u, 1 - u))));
                a.color_jitter = clampf(tint + .3f * run, -1, 1);
                zinc.push_back(lerp4({.235f, .238f, .232f, .26f}, {.13f, .055f, .024f, .19f}, .8f * oxide));
                return Vec3{x, y, top(y) + .018f + lift + .0125f * std::sin(kTwoPi * x / .076f) + torn * v * v * v * v};
            });
            lap.vertex_albedo = std::move(zinc);
            deck.add(lap);
            for (float v : {back + .1f, -1.f, front - .1f, .92f})
                for (int k = 0; k < 3; k++) {
                    float x = west - .25f + sw * (i + .2f + .3f * k);
                    f.as(roof).rod({x, v, top(v) + .02f}, {x, v, top(v) + .042f}, .011f, wear > .4f && r.chance(.5f) ? rust : galv, 8);
                }
        }
        t.box({cx, 1.06f, top(1.06f) - .1f}, {w + .5f, .035f, .34f}, navy, .006f);
        lettering(f.as(signs).offset(cx, 1.085f, top(1.06f) - .1f), "HOME", .24f, .045f, .014f, white);
        dugout_interior(f, cx, w);
    }

    void dugout_interior(const Frame &f, float cx, float w) {
        auto b = f.as(bench).offset(cx - .2f, back + .52f, floor_z);
        float run = w - 1.9f;
        for (float v : {-.1f, .1f}) b.box({0, v + .06f, .45f}, {run, .19f, .045f}, plank, .008f);
        b.box({0, -.16f, .8f}, {run, .04f, .2f}, plank, .008f);
        for (int i = 0; i < 5; i++) {
            float u = (i / 4.f - .5f) * (run - .5f);
            b.box({u, .06f, .22f}, {.06f, .36f, .42f}, navy, .006f);
            b.bar({u, -.12f, .4f}, {u, -.18f, .9f}, .05f, .03f, navy, .004f);
        }
        // Cubbies, bats, balls and a water cooler.
        auto g = f.as(gear);
        auto c = g.offset(west + .75f, back + .4f, floor_z);
        for (float z : {.05f, .5f, .95f, 1.4f}) c.box({0, 0, z}, {1.02f, .36f, .025f}, ash, .003f);
        for (float u : {-.5f, -.17f, .17f, .5f}) c.box({u, 0, .72f}, {.022f, .36f, 1.38f}, ash, .003f);
        auto helmet = [&](const Frame &h, M id) {
            h.add(grid(22, 9, id, gear, [&](float u, float v, SurfaceAttrs &) {
                float t = kTwoPi * u, e = v * kHalfPi;
                return Vec3{.105f * std::cos(t) * std::cos(e), .125f * std::sin(t) * std::cos(e), .13f * std::sin(e)};
            }));
            h.add(grid(10, 4, id, gear, [&](float u, float v, SurfaceAttrs &) {
                float t = kPi * (.18f + .64f * u), q = .121f + .07f * v * std::sin(t);
                return Vec3{q * .88f * std::cos(t), q * std::sin(t), .012f - .015f * v};
            }));
        };
        for (int i = 0; i < 5; i++) helmet(c.offset(-.33f + .33f * (i % 3), 0, i < 3 ? .97f : .52f), i % 2 ? red : navy);
        for (int i = 0; i < 8; i++) {
            Rng r(seed.child("bat", i));
            float u = cx - .9f + .13f * i, lean = r.range(-.03f, .03f);
            Vec3 a{u, front - .42f, floor_z + .01f}, e{u + lean, front - .235f, floor_z + .84f};
            Vec3 d = e - a;
            M id = i % 3 == 0 ? ash : i % 3 == 1 ? rubber : red;
            Basis o = Basis::from_normal(d);
            Mat4 m = Mat4::from_basis(o.tangent, o.bitangent, o.normal, a);
            g.add(geom_ops::make_cylinder(.032f, .033f, .3f, 16, 1, id, gear), m);
            g.add(geom_ops::make_cylinder(.033f, .0135f, .3f, 16, 1, id, gear), m * at(0, 0, .3f));
            g.add(geom_ops::make_cylinder(.0135f, .013f, .24f, 12, 1, rubber, gear), m * at(0, 0, .6f));
            g.add(geom_ops::make_cylinder(.024f, .024f, .015f, 14, 1, id, gear), m * at(0, 0, .84f));
        }
        g.bar({cx - 1.05f, front - .24f, floor_z + .72f}, {cx + .15f, front - .24f, floor_z + .72f}, .05f, .03f, navy);
        auto k = g.offset(east - .75f, back + .55f, floor_z);
        k.box({0, 0, .3f}, {.55f, .5f, .6f}, plank, .02f);
        k.add(geom_ops::make_cylinder(.2f, .215f, .46f, 32, 1, orange, gear), at(0, 0, .6f));
        k.rod({0, 0, 1.06f}, {0, 0, 1.12f}, .225f, white, 32);
        k.box({0, .22f, .68f}, {.05f, .06f, .05f}, white, .01f);
        auto s = g.offset(cx + 1.6f, back + 1.35f, floor_z);
        s.add(geom_ops::make_hollow_cylinder(.13f, .15f, .36f, 28, 1, white, gear), at(0, 0, 0));
        Rng r(seed.child("balls"));
        for (int i = 0; i < 16; i++) {
            Vec2 d = r.disk();
            bool stray = i > 12;
            Vec3 p = stray ? Vec3{.35f + .3f * d.x, .3f * d.y, .037f} : Vec3{.085f * d.x, .085f * d.y, .32f + .015f * i * .4f};
            s.add(geom_ops::make_displaced_rock(seed.child("ball"), Vec3(.0365f), sphere()), Mat4::translation(p));
        }
    }
    RockOptions sphere() const {
        RockOptions o;
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.fracture_strength = o.ridge_strength = o.micro_roughness = o.flatten_bottom = 0;
        o.material = leather;
        o.part = gear;
        return o;
    }

    void fencing() {
        auto f = group("Fence framework", fence);
        constexpr float gap = 1.15f, bay = 1.02f;
        size_t tall = chainlink(*this, fence, galv, bay, 1.98f), low = chainlink(*this, fence, galv, 1.23f, 1.08f);
        // Ball screen across the open side of the dugout.
        float x0 = west + gap, x1 = east - gap, w = x1 - x0;
        int n = int(std::round(w / bay));
        for (int i = 0; i < n; i++) out.instances[tall].add(at(x0 + i * w / n, front - .02f, .14f) * Mat4::scale({w / n / bay, 1, 1}));
        for (float z : {.17f, 1.14f, 2.12f}) f.rod({x0, front - .035f, z}, {x1, front - .035f, z}, .021f, galv, 12);
        for (int i = 0; i <= 2; i++) {
            float u = lerpf(x0, x1, i / 2.f);
            f.rod({u, front - .035f, .08f}, {u, front - .035f, 2.16f}, .03f, galv, 14);
        }
        // Spectator fence continues in front of the grandstand.
        float a = east + .25f, b = 7.05f, v = 1.62f, run = b - a;
        int bays = int(std::round(run / 1.23f));
        for (int i = 0; i < bays; i++) out.instances[low].add(at(a + i * run / bays, v, .04f) * Mat4::scale({run / bays / 1.23f, 1, 1}));
        for (int i = 0; i <= bays; i += 1) {
            float u = a + i * run / bays;
            f.rod({u, v - .03f, -.4f}, {u, v - .03f, 1.13f}, .03f, galv, 14);
            f.as(apron).rod({u, v - .03f, -.1f}, {u, v - .03f, .025f}, .13f, flat, 18);
        }
        f.rod({a, v - .03f, .08f}, {b, v - .03f, .08f}, .018f, galv, 10);
        f.rod({a, v - .02f, 1.14f}, {b, v - .02f, 1.14f}, .052f, yellow, 14);
    }

    void bleachers() {
        constexpr float cx = 4.1f, w = 5.5f, tread = .61f, rise = .2f, sit = .43f, y0 = .62f;
        // One extrusion serves seats, treads and risers.
        Prototype p;
        p.name = "Ribbed aluminium plank";
        Frame q{p.meshes.emplace_back(), seats};
        q.box({}, {w, .24f, .04f}, plank, .006f);
        for (int i = 0; i < 9; i++) q.box({0, -.1f + .025f * i, .0201f}, {w - .01f, .005f, .0012f}, groove);
        for (float s : {-1.f, 1.f}) q.box({s * (w / 2 + .004f), 0, 0}, {.012f, .245f, .046f}, rubber, .004f);
        size_t board = repeat(std::move(p));
        auto put = [&](Vec3 c, float pitch, uint64_t k) {
            Rng r(seed.child("plank", k));
            float sag = r.range(-.003f, .003f), skew = r.range(-.0016f, .0016f);
            out.instances[board].add(at(c.x, c.y, c.z + sag) * Mat4::rotation_z(skew) * Mat4::rotation_x(pitch), vary(r, .1f));
        };
        for (int i = 0; i < tiers; i++) {
            float y = y0 - tread * i, z = sit + rise * i;
            put({cx, y, z}, 0, i * 4);
            if (!i) continue;
            for (int j = 0; j < 2; j++) put({cx, y + .5f - .245f * j - .02f, z - sit + .02f}, 0, i * 4 + 1 + j);
            put({cx, y + .115f, z - sit + .16f}, kHalfPi, i * 4 + 3);
        }
        auto f = group("Bleacher frames", under);
        float deep = y0 - tread * (tiers - 1), high = sit + rise * (tiers - 1);
        for (int k = 0; k < 4; k++) {
            float u = cx + (k / 3.f - .5f) * (w - .7f);
            f.box({u, (y0 + deep) / 2, .03f}, {.06f, y0 - deep + .5f, .06f}, galv, .004f);
            f.box({u + .028f, (y0 + deep) / 2, .06f}, {.006f, y0 - deep + .5f, .05f}, galv);
            for (float v : {y0 - .1f, (y0 + deep) / 2, deep}) f.as(apron).box({u, v, -.05f}, {.34f, .3f, .12f}, flat, .012f, .1f * k - .2f);
            f.bar({u, y0 + .02f, .07f}, {u, deep - .1f, high - sit - .13f}, .045f, .06f, galv, .004f);
            for (int i = 0; i < tiers; i++) {
                float y = y0 - tread * i, z = sit + rise * i;
                f.box({u, y - .03f, (z - .02f) / 2 + .02f}, {.05f, .045f, z - .06f}, galv, .004f);
                f.box({u, y, z - .035f}, {.05f, .24f, .035f}, galv, .004f);
                if (i) f.box({u, y + .33f, z - sit - .018f}, {.05f, .58f, .035f}, galv, .004f);
                f.rod({u - .03f, y - .03f, z - .13f}, {u + .035f, y - .03f, z - .13f}, .012f, wear > .5f ? rust : galv, 6);
            }
            if (k == 3) continue;
            float v = u + (w - .7f) / 3;
            f.bar({u, deep - .055f, .12f}, {v, deep - .055f, high - .15f}, .008f, .045f, galv);
            f.bar({v, deep - .065f, .12f}, {u, deep - .065f, high - .15f}, .008f, .045f, galv);
            f.bar({u, y0 - 1.25f, .1f}, {v, y0 - 1.25f, sit + .25f}, .008f, .04f, galv);
        }
        // Guardrails follow the pitch, with mesh infill along the rear drop.
        auto g = f.as(guard);
        float rear = deep - .24f, top = high + 1.02f;
        constexpr float half = w / 2 + .06f;
        for (int k = 0; k <= 4; k++) {
            float u = cx - half + k * half / 2;
            g.rod({u, rear, .05f}, {u, rear, top}, .024f, galv, 12);
            g.box({u, rear + .1f, high - .1f}, {.04f, .26f, .04f}, galv, .003f);
        }
        for (float z : {high + .02f, high + .52f, top}) g.rod({cx - half, rear, z}, {cx + half, rear, z}, .021f, galv, 12);
        size_t infill = chainlink(*this, guard, galv, half / 2, 1);
        for (int k = 0; k < 4; k++) out.instances[infill].add(at(cx - half + k * half / 2, rear + .022f, high + .02f));
        for (float s : {-1.f, 1.f}) {
            float u = cx + s * half;
            for (int i = 1; i < tiers; i++) {
                float y = y0 + .1f - tread * i, z = sit + rise * i;
                g.rod({u, y, z - .45f}, {u, y, z + .78f}, .021f, galv, 12);
            }
            float ya = y0 + .1f - tread, za = sit + rise + .78f;
            for (float d : {0.f, .38f, .76f}) g.rod({u, ya, za - d}, {u, rear, top - d}, .021f, galv, 12);
            if (s > 0) continue;
            g.box({u - .02f, ya - .3f, za - .24f}, {.012f, .36f, .28f}, white, .002f);
        }
        // Forgotten game-day clutter.
        auto c = f.as(gear);
        c.box({cx - 1.3f, y0 - 2 * tread, sit + 2 * rise + .05f}, {.4f, .33f, .06f}, navy, .025f);
        c.rod({cx + 1.62f, y0 - tread, sit + rise + .02f}, {cx + 1.62f, y0 - tread, sit + rise + .2f}, .035f, red, 18);
        c.rod({cx + 1.62f, y0 - tread, sit + rise + .2f}, {cx + 1.62f, y0 - tread, sit + rise + .24f}, .018f, white, 12);
    }

    void site() {
        pad({-7.9f, -3.9f, 7.9f, 4}, 0, 2.6f);
        CutoutVolume hole;
        hole.kind = CutoutVolume::Kind::ChannelTrough;
        hole.center = {(west + east) / 2, (back + front) / 2, 0};
        hole.half_extents = {(east - west) / 2 - .12f, (front - back) / 2 - .16f, 1};
        hole.target_z = floor_z - .15f;
        hole.blend_width = .02f;
        out.cutouts.push_back(hole);
        Rect yard{-8, -4, 8, 4.1f};
        // Stone fines around the structures, clay beyond the fence, turf at the margins.
        auto clayness = [&](Vec3 p) { return smoothstep(-.35f, .35f, p.y - 2.05f + .35f * fbm(phase + p * 1.1f, 3)); };
        auto stone = [&](Vec3 p) {
            float rough = .55f * fbm(phase + p * .9f, 4);
            float d = std::min({p.x + 7.5f, 7.6f - p.x, p.y + 3.4f});
            return smoothstep(-.12f, .3f, d + rough);
        };
        auto surface = [&](Vec3 &p, SurfaceAttrs &a) {
            float lump = fbm(phase + p * 2.4f, 4), rim = yard.inset(p) + .8f * fbm(phase + p * .8f, 3);
            float c = clayness(p), s = stone(p);
            // Cleats and spectators hollow the entries.
            float path = std::exp(-1.7f * std::pow(p.y - 1.05f, 2.f)) * smoothstep(-8, -5, p.x);
            p.z = -.06f + .072f * smoothstep(0, .5f, rim) + .012f * lump * s - .008f * path;
            a.color_jitter = clampf(1.2f * lump, -1, 1);
            a.moisture = saturate(env.moisture * smoothstep(.1f, .45f, lump) * .8f);
            Vec4 fines = lerp4({.24f, .205f, .155f, .285f}, {.17f, .125f, .08f, .22f}, saturate(.5f + lump + .3f * path));
            Vec4 soil = lerp4({.235f, .105f, .052f, .31f}, {.16f, .066f, .034f, .24f}, saturate(.5f + 1.2f * lump));
            return lerp4(sod(p), lerp4(fines, soil, c), s);
        };
        for (Rect r : {Rect{-8, -4, west + .06f, 4.1f}, Rect{east - .06f, -4, 8, 4.1f}, Rect{west + .06f, -4, east - .06f, back + .06f}, Rect{west + .06f, front - .03f, east - .06f, 4.1f}})
            ground("Ballpark apron", apron, dirt, r, .07f, surface);
        // Loose stone and clods scattered from fines to clay.
        std::array<size_t, 3> chips{};
        for (int k = 0; k < 3; k++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = k == 2 ? infield : apron;
            o.material = k == 2 ? clay : mat_id(B::GravelRoad);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip", k), Vec3(1), o));
            chips[k] = repeat(std::move(p));
        }
        Rect hollow{west - .02f, back - .02f, east + .02f, front + .02f};
        for (int i = 0; i < 15000; i++) {
            Rng r(seed.child("scatter", i));
            float x = r.range(-7.7f, 7.7f), y = r.range(-3.7f, 3.8f), size = .0045f + .015f * std::pow(r.uniform(), 4.f), yaw = r.range(0, kTwoPi);
            Vec3 p{x, y, 0};
            if (hollow.inset(p) > 0 || !r.chance(stone(p))) continue;
            int kind = r.chance(clayness(p)) ? 2 : r.range_int(0, 1);
            out.instances[chips[kind]].add(at(x, y, .014f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * .6f}), vary(r, .35f));
        }
        // Dry-marker chalk thins and scatters where runners cross it.
        ground("Foul line", infield, chalk, {-7.3f, 2.95f, 7.3f, 3.15f}, .022f, [&](Vec3 &p, SurfaceAttrs &a) {
            Vec3 q = p;
            Vec4 under = surface(q, a);
            float drift = .02f * fbm(phase + p * 4, 3), off = std::abs(p.y - 3.05f + drift);
            float cover = smoothstep(.066f, .034f, off + .014f * gradient_noise(p * 38));
            cover *= saturate(1.05f - wear * 1.3f * smoothstep(-.05f, .4f, fbm(phase + p * 2.3f, 4)));
            p.z = q.z + .005f;
            return lerp4(under, {.6f, .585f, .55f, .62f}, cover);
        });
        turf(turf_part, yard, 26, .06f, [&](Vec3 p) {
            return hollow.inset(p) > -.1f ? 0.f : saturate(1.25f - 1.6f * stone(p)) * saturate(yard.inset(p) * 2);
        });
    }

    void build() {
        dugout();
        fencing();
        bleachers();
        site();
        finish(1.05f, 20, 28, 41500);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    Ballpark(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("baseball_dugout_bleachers", "structure.recreation",
                    "Recessed concrete-block dugout with ball screen beside a five-tier aluminium grandstand",
                    generate_asset)
