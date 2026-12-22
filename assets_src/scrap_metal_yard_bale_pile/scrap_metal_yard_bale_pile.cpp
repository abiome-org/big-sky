#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Tint = std::function<Vec4(Vec3, Vec3)>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Mat4 turn(float a) { return Mat4::rotation_z(a); }
Vec3 polar(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
Vec4 gain(Vec4 a, float g) { return a * std::max(0.f, g); }
Vec4 grey(Vec3 rgb, float nir) { return {rgb, nir}; }

// Rain gathers into runs a few centimetres wide. Stretch the noise along the fall.
float streaks(Vec3 p, float width, float fall) {
    return fbm(Vec3{p.x / width, p.y / width, p.z / fall}, 3);
}

// Box with independent divisions, for faces that carry baked staining.
Mesh plate_box(Vec3 size, std::array<int, 3> cuts, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 h = size * .5f;
    for (int i = 0; i < 3; i++)
        for (float s : {-1.f, 1.f}) {
            int j = (i + 1) % 3, k = (i + 2) % 3, nj = cuts[j], nk = cuts[k];
            uint32_t base = m.positions.size();
            for (int b = 0; b <= nk; b++)
                for (int a = 0; a <= nj; a++) {
                    Vec3 p, n;
                    p[i] = s * h[i];
                    p[j] = h[j] * (2.f * a / nj - 1);
                    p[k] = h[k] * (2.f * b / nk - 1);
                    n[i] = s;
                    m.positions.push_back(p);
                    m.normals.push_back(n);
                    m.uvs.push_back({p[j], p[k]});
                    if (a == nj || b == nk) continue;
                    uint32_t q = base + b * (nj + 1) + a, r = q + nj + 1;
                    if (s > 0)
                        m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
                    else
                        m.indices.insert(m.indices.end(), {q, r + 1, q + 1, q, r, r + 1});
                }
        }
    geom_ops::compute_tangents(m);
    return m;
}

// Revolve an (r, z) profile listed bottom to top along the outside. Normals break at hard corners.
Mesh lathe(const std::vector<Vec2>& rz, int sides, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto edge = [&](size_t i) {
        Vec2 d = rz[i + 1] - rz[i];
        return d * (1 / std::max(1e-6f, length(d)));
    };
    for (size_t i = 0; i + 1 < rz.size(); i++) {
        Vec2 e = edge(i), lo = e, hi = e;
        if (i && dot(edge(i - 1), e) > .8f) lo = lo + edge(i - 1);
        if (i + 2 < rz.size() && dot(edge(i + 1), e) > .8f) hi = hi + edge(i + 1);
        uint32_t base = m.positions.size();
        for (int k = 0; k <= sides; k++) {
            float u = float(k) / sides;
            Vec3 d = polar(k == sides ? 0 : u * kTwoPi);
            for (int t : {0, 1}) {
                Vec2 p = rz[i + t], w = t ? hi : lo;
                m.positions.push_back(d * p.x + Z * p.y);
                m.normals.push_back(normalize(d * w.y - Z * w.x));
                m.uvs.push_back({u, p.y});
            }
            uint32_t q = base + 2 * k;
            if (k < sides) m.indices.insert(m.indices.end(), {q, q + 2, q + 3, q, q + 3, q + 1});
        }
    }
    geom_ops::compute_tangents(m);
    return m;
}

Mesh stain(Mesh m, const Mat4& world, const Tint& tint) {
    m.vertex_albedo.reserve(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++)
        m.vertex_albedo.push_back(
            tint(world.transform_point(m.positions[i]), normalize(world.transform_vector(m.normals[i]))));
    return m;
}

struct Brush {
    Mesh* mesh;
    PartId part = 0;
    Mat4 frame{};
    Brush in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Brush as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(*mesh, m, frame * xf, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(c), tint);
    }
    void drum(float r0, float r1, float z0, float z1, MaterialId mat, int sides = 24) const {
        add(geom_ops::make_cylinder(r0, r1, z1 - z0, sides, 1, mat, part), at(0, 0, z0));
    }
    void pipe(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 8) const {
        auto f = Basis::from_normal(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a)).drum(r, r, 0, length(b - a), mat, sides);
    }
    // Local X follows the member. Local Z stays as close to vertical as the member allows.
    Brush along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .999f ? X : Z, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Rolled wide-flange section, depth measured along local Z.
    void wide(Vec3 a, Vec3 b, float depth, float width, float web, float flange, MaterialId mat) const {
        auto s = along(a, b);
        float len = length(b - a);
        s.box({}, {len, web, depth - 2 * flange}, mat);
        for (float k : {-1.f, 1.f}) s.box({0, 0, k * (depth - flange) * .5f}, {len, width, flange}, mat);
    }
    // Stencil strokes in the local XZ plane, facing -Y. A radius wraps them around a drum.
    void letter(std::string_view text, float height, MaterialId mat, float radius = 0, float weight = .16f) const {
        constexpr std::string_view glyphs[] = {
            "0:0040460600",    "1:152620 1030",  "2:064643030040", "3:06464000 1343", "4:060343 4640",
            "5:460603434000",  "6:460600404303", "7:064610",       "8:0040460600 0343", "9:430306464000",
            "A:00051646544540 0343", "B:000636454303 033342413000", "C:46060040", "D:00063645413000", "E:46060040 0333", "F:460600 0333",
            "H:0006 4640 0343", "I:2620", "K:0006 460340", "L:060040", "M:0006234640", "N:00064046", "O:0040460600",
            "P:0006464303", "R:0006464303 1340", "S:460603434000", "T:0646 2620", "U:06004046", "W:0600244046", "-:0343"};
        float cell = height / 6, w = weight * height * .5f, pitch = 5.6f * cell;
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.double_sided = true;
        auto put = [&](Vec2 p) {
            m.positions.push_back(radius > 0 ? Vec3{radius * std::sin(p.x / radius),
                                                    radius * (1 - std::cos(p.x / radius)), p.y}
                                             : Vec3{p.x, 0, p.y});
        };
        for (size_t c = 0; c < text.size(); c++)
            for (auto g : glyphs) {
                if (g[0] != text[c]) continue;
                float left = (float(c) - .5f * text.size()) * pitch + .8f * cell;
                for (size_t i = 2; i + 3 < g.size(); i += 2) {
                    if (g[i + 2] == ' ') {
                        i++;
                        continue;
                    }
                    Vec2 a{left + (g[i] - '0') * cell, (g[i + 1] - '0') * cell};
                    Vec2 b{left + (g[i + 2] - '0') * cell, (g[i + 3] - '0') * cell};
                    Vec2 u = (b - a) * (1 / length(b - a)), v{-u.y, u.x};
                    a = a - u * w;
                    b = b + u * w;
                    int n = std::max(1, int(length(b - a) / .07f));
                    for (int k = 0; k <= n; k++) {
                        Vec2 p = a + (b - a) * (float(k) / n);
                        put(p - v * w);
                        put(p + v * w);
                        uint32_t q = m.positions.size();
                        if (k) m.indices.insert(m.indices.end(), {q - 4, q - 2, q - 1, q - 4, q - 1, q - 3});
                    }
                }
            }
        add(m);
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.65f * env.weathering + .35f * env.age);
    // Deques keep the open brushes valid while further groups are added.
    std::deque<Mesh> work;
    std::deque<InstanceGroup> stock;

    Site(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : asset(a), seed(s), env(e), params(p) {}

    Brush group(const char* name, PartId part, const Mat4& frame = {}) {
        auto& m = work.emplace_back();
        m.name = name;
        return {&m, part, frame};
    }
    InstanceGroup& repeated(Prototype p) {
        auto& g = stock.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    InstanceState toned(float tone, float weathering = 0) const {
        InstanceState s;
        s.tint_scale = Vec3(tone);
        s.nir_scale = tone;
        s.weathering = weathering;
        return s;
    }
    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, float metal, D detail,
                      Vec3 dirt = {.07f, .056f, .041f}) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.weathering_tint = dirt;
        return asset.custom_materials.register_material(m);
    }
    // Height field over a rectangle. The callback returns elevation and sets color and wetness.
    using Relief = std::function<float(Vec2, Vec4&, float&)>;
    void surface(const char* name, PartId part, MaterialId mat, Vec2 lo, Vec2 hi, float step, const Relief& relief) {
        auto& m = work.emplace_back();
        m.name = name;
        m.default_part = part;
        m.default_material = mat;
        int nx = int(std::ceil((hi.x - lo.x) / step)), ny = int(std::ceil((hi.y - lo.y) / step));
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec2 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny)};
                Vec4 color;
                SurfaceAttrs a;
                float z = relief(p, color, a.moisture);
                m.positions.push_back({p.x, p.y, z});
                m.uvs.push_back(p);
                m.vertex_albedo.push_back(color);
                m.attrs.push_back(a);
                uint32_t q = j * (nx + 1) + i, r = q + nx + 1;
                if (i < nx && j < ny) m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
    }
    // Depth inside a rectangle, eroded so traffic and washed-in soil break the straight edge.
    static float verge(Vec2 p, Vec2 lo, Vec2 hi, float ragged) {
        float d = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
        return d + ragged * (fbm({p.x * .62f, p.y * .62f, 2.7f}, 4) - .35f);
    }
    // Washed-in soil thins out across the margin, over a surface that dives below grade.
    static Vec4 margin(Vec4 c, Vec2 p, float d) {
        Vec3 q{p.x, p.y, 0};
        float grit = fbm(q * 3.3f, 3);
        c = mix(c, gain({.15f, .124f, .093f, .185f}, 1 + .5f * grit), smoothstep(2.f, .8f, d + 1.1f * fbm(q * 1.2f, 3)));
        return mix(c, gain({.106f, .073f, .044f, .165f}, 1 + .3f * grit), smoothstep(1.1f, .4f, d + .5f * grit));
    }
    static float feather(float d) { return .012f * smoothstep(0, .8f, d) - .16f * smoothstep(.6f, -.5f, d); }
    std::array<InstanceGroup*, 5> stones{};
    std::array<InstanceGroup*, 4> weeds{};
    void aggregate(PartId part, std::array<B, 2> kinds = {B::SierraGranite, B::GravelRoad}) {
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.subdivisions = 1;
            o.part = part;
            o.material = mat_id(kinds[i % 2]);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = &repeated(std::move(p));
        }
    }
    void stone(Rng& r, Vec3 p, float size, float tone = 1) {
        int kind = r.range_int(0, 4);
        float yaw = r.uniform() * kTwoPi, sy = r.range(.55f, 1.f), sz = r.range(.4f, .75f);
        float shade = tone * r.range(.5f, 1.1f);
        stones[kind]->add(Mat4::translation(p + Z * (.2f * size)) * turn(yaw) *
                              Mat4::scale({size, sy * size, sz * size}),
                          toned(shade));
    }
    void sprouts(PartId part) {
        // Cured stems dominate outside the growing season.
        float live = saturate(.12f + .5f * env.moisture + .7f * (1 - 2.6f * std::abs(env.season - .4f)));
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Volunteer weed clump";
            p.curves.resize(2);
            for (int k : {0, 1}) {
                p.curves[k].part = part;
                p.curves[k].material = mat_id(k ? B::LiveGrass : B::DryGrass);
            }
            for (int j = 0; j < 64; j++) {
                Rng r(seed.child("weed", i).child("blade", j));
                Vec2 d = r.disk();
                Vec3 out{d.x, d.y, 0}, root = out * .06f - Z * .02f;
                float h = r.range(.12f, .4f), w = r.range(.0016f, .0036f), tone = r.range(-.8f, .7f);
                Vec3 tip = root + (out * .7f + Z * (1 - .5f * length(d))) * h;
                p.curves[r.chance(live)].add_strand({root, lerp(root, tip, .5f) + Z * (.14f * h), tip},
                                                    {w, .8f * w, .0002f}, tone);
            }
            weeds[i] = &repeated(std::move(p));
        }
    }
    void weed(Rng& r, Vec3 p, float size) {
        if (r.chance(env.burn_severity)) return;
        int kind = r.range_int(0, 3);
        float yaw = r.uniform() * kTwoPi, tall = size * r.range(.7f, 1.25f) * (1 - .5f * env.snow_load);
        weeds[kind]->add(Mat4::translation(p) * turn(yaw) * Mat4::scale({size, size, tall}),
                         toned(r.range(.7f, 1.1f)));
    }
    void grade(Vec2 lo, Vec2 hi, float z, float camera, float target) {
        CutoutVolume pad;
        pad.center = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, 0};
        pad.half_extents = {(hi.x - lo.x) / 2, (hi.y - lo.y) / 2, 1};
        pad.target_z = z;
        pad.blend_width = 4;
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = 1.9f * std::max(hi.x - lo.x, hi.y - lo.y);
        t.accent_material = t.ground_material;
        t.accent_radius = .5f * length(hi - lo);
        t.relief_amplitude = .4f;
        t.slope_deg = 1;
        t.grass_density = .9f;
        t.preferred_camera_dist = camera;
        t.preferred_target_z = target;
    }
    void deliver(double mass) {
        for (auto& m : work)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& g : stock)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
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
        asset.estimated_mass_kg = mass;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

constexpr float kBlock = .8f;

struct ScrapYard : Site {
    using Site::Site;
    float hx = clampf(params.get_float("length", 10) * .5f, 4, 9);
    float hy = clampf(params.get_float("width", 8) * .5f, 3.4f, 7);
    int courses = std::clamp(int(std::lround(params.get_float("wall_height", 3.2f) / kBlock)), 2, 5);
    int baleCount = std::clamp(int(params.get_float("bales", 46)), 0, 80);
    float divider = .75f;

    PartId blocks = asset.register_part("Precast push walls", "structure.retaining_wall");
    PartId bales = asset.register_part("Compressed scrap bales", "industrial.scrap");
    PartId steel = asset.register_part("Heavy melting scrap", "industrial.scrap");
    PartId sheets = asset.register_part("Sheared sheet scrap", "industrial.scrap");
    PartId drums = asset.register_part("Rusted drums", "industrial.drum");
    PartId bits = asset.register_part("Loose shred and turnings", "industrial.scrap");
    PartId slab = asset.register_part("Oil-stained slab", "ground.pavement");
    PartId signs = asset.register_part("Bay signs", "building.sign");
    PartId gravel = asset.register_part("Yard gravel", "ground.gravel");
    PartId grass = asset.register_part("Volunteer weeds", "vegetation.grass");

    MaterialId precast = finish("push_wall_concrete", B::CastConcrete, {.25f, .24f, .21f}, .27f, .84f, 0, D::LimeMortar);
    MaterialId crushed = finish("baled_sheet", B::GalvanizedSteel, {.2f, .19f, .18f}, .2f, .46f, .55f, D::LimeMortar,
                                {.15f, .065f, .028f});
    MaterialId oxide = finish("scrap_oxide", B::RustedSteel, {.17f, .068f, .028f}, .18f, .88f, 0, D::RustedMetal,
                              {.07f, .03f, .015f});
    MaterialId zinc = finish("scrap_zinc", B::GalvanizedSteel, {.3f, .31f, .315f}, .24f, .5f, .7f, D::LimeMortar,
                             {.17f, .08f, .035f});
    MaterialId chrome = finish("scrap_alloy", B::GalvanizedSteel, {.44f, .445f, .45f}, .4f, .32f, .88f, D::None,
                               {.18f, .12f, .08f});
    MaterialId rubber = finish("scrap_rubber", B::AsphaltWeathered, {.024f, .023f, .022f}, .03f, .85f, 0, D::LimeMortar);
    MaterialId copper = finish("scrap_copper", B::GalvanizedSteel, {.42f, .17f, .085f}, .5f, .42f, .8f, D::None,
                               {.09f, .06f, .035f});
    MaterialId white = finish("sign_white", B::StandingSeamSteel, {.5f, .49f, .45f}, .5f, .55f, 0, D::LimeMortar);
    MaterialId ink = finish("sign_ink", B::StandingSeamSteel, {.025f, .025f, .027f}, .03f, .5f, 0, D::None);
    MaterialId paving = finish("scrap_slab", B::WeatheredConcrete, {.17f, .158f, .138f}, .19f, .8f, 0, D::AsphaltPaving);

    static Vec4 oxideTone(Vec3 p, float bright = 1) {
        float broad = fbm(p * 1.7f, 3), fine = fbm(p * 11, 3);
        Vec4 c = mix(grey({.125f, .046f, .017f}, .14f), grey({.043f, .021f, .014f}, .07f), saturate(.45f + 2 * broad));
        c = mix(c, grey({.235f, .1f, .034f}, .23f), .85f * smoothstep(.14f, .4f, fine));
        return gain(c, .6f * bright * (1 + .55f * fine));
    }

    void walls() {
        Prototype p;
        p.name = "Interlocking wall block";
        Tint t = [&](Vec3 q, Vec3 n) {
            Vec4 c = gain(grey({.262f, .25f, .22f}, .28f), 1 + .35f * fbm(q * 2.1f, 4) + .22f * fbm(q * 13, 2));
            // Loader buckets gouge the faces and smear them with rust.
            float smear = fbm({q.x * 1.6f, q.y * 1.6f, q.z * 9}, 4);
            c = mix(c, grey({.17f, .085f, .042f}, .175f), saturate(wear * (.1f + 1.7f * smear)));
            c = mix(c, grey({.1f, .092f, .075f}, .125f), saturate(wear * (.12f + 1.4f * streaks(q, .1f, .7f)) * (n.z > .7f ? 1.4f : 1.f)));
            return mix(c, grey({.36f, .345f, .305f}, .38f), smoothstep(.34f, .4f, fbm(q * 7 + Vec3(4), 2)) * .7f);
        };
        Mesh m = plate_box({1.592f, .792f, .792f}, {32, 16, 16}, precast, blocks);
        for (auto& v : m.positions) {
            // Chamfered arrises with spalls bitten out of them.
            Vec3 d{.796f - std::abs(v.x), .396f - std::abs(v.y), .396f - std::abs(v.z)};
            float lo = std::min({d.x, d.y, d.z}), hi = std::max({d.x, d.y, d.z}), mid = d.x + d.y + d.z - lo - hi;
            float bite = smoothstep(.05f, 0, mid) * (.02f + .045f * smoothstep(.22f, .5f, fbm(v * 3.1f, 3)));
            v = v - normalize(v) * bite + Vec3(.0035f * fbm(v * 9, 2));
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(stain(m, {}, t));
        Mesh knobs;
        for (float x : {-.4f, .4f})
            geom_ops::append_mesh(knobs, lathe({{.17f, 0}, {.15f, .07f}, {.12f, .1f}, {.08f, .101f}, {.04f, .102f}, {.001f, .102f}}, 24, precast, blocks), at(x, 0, .394f));
        for (float x : {-.4f, .4f})
            geom_ops::append_mesh(knobs, geom_ops::make_cylinder(.035f, .035f, .012f, 14, 1, precast, blocks), at(x, -.402f, .02f) * Mat4::rotation_x(-kHalfPi));
        p.meshes.push_back(stain(knobs, {}, t));
        auto& stack = repeated(std::move(p));
        auto run = [&](Vec3 a, Vec3 dir, float len, Seed key, bool stepped) {
            float yaw = std::atan2(dir.y, dir.x);
            for (int j = 0; j < courses; j++) {
                float stop = stepped ? len - std::max(0, j - courses + 3) * 1.6f : len;
                for (float s = j % 2 ? -.8f : 0; s < stop - .3f; s += 2 * kBlock) {
                    Rng r(key.child(j).child(uint64_t(10 * s + 20)));
                    float from = std::max(s, 0.f), to = std::min(s + 2 * kBlock, stop), jog = r.normal(0, .013f), skew = r.normal(0, .009f);
                    float tone = r.range(.78f, 1.18f);
                    bool flip = r.chance(.5f);
                    if (to - from < .3f) continue;
                    Vec3 c = a + dir * ((from + to) / 2) + cross(Z, dir) * jog + Z * (kBlock * (j + .5f) - .1f);
                    stack.add(Mat4::translation(c) * turn(yaw + skew + (flip ? kPi : 0.f)) * Mat4::scale({(to - from) / (2 * kBlock), 1, 1}), toned(tone, .25f * r.uniform()));
                }
            }
        };
        run({-hx, -hy + .4f, 0}, X, 2 * hx, seed.child("rear"), false);
        float reach = 2 * hy - 1.6f;
        run({-hx + .4f, -hy + .8f, 0}, Y, reach, seed.child("west"), true);
        run({hx - .4f, -hy + .8f, 0}, Y, reach, seed.child("east"), true);
        run({divider, -hy + .8f, 0}, Y, reach - 1.6f, seed.child("middle"), true);
        auto s = group("Grade signs", signs);
        float top = kBlock * courses - .1f;
        const std::array<std::pair<float, const char*>, 2> labels{{{(-hx + divider) / 2 + .2f, "NO 2 BALES"}, {(hx + divider) / 2, "HMS 1"}}};
        for (auto& [x, text] : labels) {
            auto b = s.in(at(x, -hy + .42f, top + .37f) * turn(kPi));
            b.box({0, .02f, 0}, {text[0] == 'N' ? 2.1f : 1.25f, .02f, .5f}, white, .004f);
            b.in(at(0, .006f, -.12f)).letter(text, .26f, ink);
            for (float u : {-.45f, .45f}) b.box({u, .05f, -.18f}, {.05f, .04f, .86f}, zinc);
        }
    }

    // Shredded sheet folded flat under the ram: thin leaves stacked along Z, edges torn at the die.
    std::array<InstanceGroup*, 6> pressed{};
    void press() {
        constexpr std::array<Vec3, 11> paints{{{.34f, .335f, .315f}, {.17f, .175f, .18f}, {.12f, .124f, .128f}, {.13f, .05f, .02f}, {.075f, .034f, .019f}, {.13f, .02f, .017f}, {.028f, .056f, .1f}, {.024f, .024f, .026f}, {.19f, .195f, .2f}, {.08f, .078f, .072f}, {.145f, .145f, .14f}}};
        for (int k = 0; k < 6; k++) {
            Seed key = seed.child("bale", k);
            Rng r(key);
            Vec3 size{1.12f, .78f, .72f}, shift = r.unit_sphere() * 50;
            Mesh m = plate_box(size, {58, 40, 44}, crushed, bales);
            float rust = r.range(.3f, 1.15f);
            for (auto& p : m.positions) {
                Vec3 q = p + shift;
                float warp = fbm(q * 3.1f, 3);
                float leaf = p.z * 21 + 3.4f * warp + 1.2f * fbm(q * 8, 2);
                float cell = std::floor(leaf), t = leaf - cell;
                float id = value_noise({cell * 7.1f, std::floor(2.2f * p.x + 3 * warp) * 3.7f, std::floor(2.4f * p.y - 2 * warp) * 5.3f + k});
                Vec3 u{p.x / size.x, p.y / size.y, p.z / size.z};
                bool cap = std::abs(p.z) > size.z / 2 - .001f;
                float rim = smoothstep(.42f, .5f, std::max(std::abs(u.x), std::abs(u.y)));
                if (cap) p.z += .045f * ridged_fbm(q * 4.2f, 3) - .05f + .02f * warp - .03f * rim * id;
                else {
                    // Leaves protrude by different amounts, with a shadow gap between neighbours.
                    float gap = smoothstep(.2f, 0, std::min(t, 1 - t)), in = .058f * id + .035f * gap + .025f * ridged_fbm(q * 6, 2);
                    p.x *= 1 - in * smoothstep(.3f, .5f, std::abs(u.x)) * 1.6f;
                    p.y *= 1 - in * smoothstep(.3f, .5f, std::abs(u.y)) * 2;
                    p.z += .012f * fbm(q * 9, 2);
                }
                p += Vec3{.03f * fbm(q * 1.9f, 2), .03f * fbm(q * 1.9f + Vec3(7), 2), 0};
                float pick = value_noise({cell * 3.3f, std::floor(1.5f * p.x + 2 * warp) * 6.1f, std::floor(1.8f * p.y - 2 * warp) * 2.9f + 9 * k});
                if (cap) {
                    Vec2 w = worley_noise(q * 4.6f + Vec3(.8f * warp));
                    pick = value_noise(Vec3{std::floor(q.x * 5 + 2 * warp), std::floor(q.y * 5 - 2 * warp), float(k)} * 3.7f);
                    p.z -= .03f * smoothstep(.14f, 0, w.y - w.x);
                }
                Vec3 c = pick < rust * .6f + .2f * warp ? paints[3 + (pick * 97 - std::floor(pick * 97) > .5f)] : paints[size_t(clampf((pick * 53 - std::floor(pick * 53)) * 11, 0, 10.9f))];
                float grime = saturate(.3f + 1.4f * fbm(q * 5.3f, 3));
                float edge = cap ? 0.f : smoothstep(.16f, 0, std::min(t, 1 - t));
                Vec3 dirt = lerp({.13f, .062f, .032f}, {.055f, .04f, .03f}, saturate(.5f + warp));
                c = lerp(c, dirt, saturate(wear * (.25f + .75f * grime)));
                c = c * (1 - .55f * edge) * (1 + .3f * fbm(q * 17, 2));
                m.vertex_albedo.push_back({c, 1.1f * luminance(c) + .02f});
            }
            geom_ops::compute_normals(m);
            // Torn tabs and strip ends spring back out of the pressed faces.
            Mesh tabs;
            tabs.default_material = crushed;
            tabs.default_part = bales;
            tabs.double_sided = true;
            for (int i = 0; i < 64; i++) {
                float a = r.uniform() * kTwoPi, z = r.range(-.33f, .36f);
                Vec3 d = polar(a), n = std::abs(d.x) * size.y > std::abs(d.y) * size.x ? Vec3{std::copysign(1.f, d.x), 0, 0} : Vec3{0, std::copysign(1.f, d.y), 0};
                float s = n.x != 0 ? size.x / 2 / std::abs(d.x) : size.y / 2 / std::abs(d.y);
                Vec3 p = d * (s * .97f) + Z * z, side = normalize(cross(Z, n) + Z * r.range(-.6f, .6f));
                float w = r.range(.012f, .06f), len = r.range(.04f, .15f), curl = r.range(-1.6f, 1.6f), angle = r.range(-.7f, .7f);
                Vec3 c = paints[size_t(r.range_int(1, 10))] * r.range(.5f, 1.f);
                Vec3 at0 = p, dir = normalize(n * std::cos(angle) + cross(n, side) * std::sin(angle)), up = cross(dir, side);
                uint32_t b = tabs.positions.size();
                for (int j = 0; j <= 4; j++) {
                    float bend = curl * j / 4;
                    for (float e : {-1.f, 1.f}) {
                        tabs.positions.push_back(at0 + side * (e * w * (1 - .1f * j)));
                        tabs.vertex_albedo.push_back({c, 1.1f * luminance(c) + .02f});
                    }
                    at0 += (dir * std::cos(bend) + up * std::sin(bend)) * (len / 4);
                    uint32_t q = b + 2 * j;
                    if (j) tabs.indices.insert(tabs.indices.end(), {q - 2, q - 1, q + 1, q - 2, q + 1, q});
                }
            }
            geom_ops::compute_normals(tabs);
            Prototype p;
            p.name = "Scrap bale";
            p.meshes = {std::move(m), std::move(tabs)};
            pressed[k] = &repeated(std::move(p));
        }
    }
    void bale(Rng& r, Vec3 p, float yaw, float pitch = 0, float roll = 0) {
        InstanceState s = toned(r.range(.78f, 1.25f), .3f * r.uniform());
        // Loads arrive sorted, so whole bales lean toward oxide or bright sheet.
        if (r.chance(.35f)) s.tint_scale = s.tint_scale * Vec3{1.05f, .8f, .64f};
        else if (r.chance(.3f)) s.tint_scale = s.tint_scale * Vec3{1.22f, 1.28f, 1.34f};
        int kind = r.range_int(0, 5);
        float sx = r.range(.92f, .99f), sy = r.range(.95f, 1.04f);
        bool flip = r.chance(.5f);
        pressed[kind]->add(Mat4::translation(p) * turn(yaw + (flip ? kPi : 0.f)) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll) * Mat4::scale({sx, sy, 1}), s);
    }
    void stackBales() {
        press();
        float left = -hx + .84f, right = divider - .44f, back = -hy + .84f;
        int across = std::max(1, int((right - left) / 1.1f)), used = 0;
        float dx = (right - left) / across;
        for (int tier = 0; tier < 4; tier++) {
            int rows = 4 - tier + (tier == 0 ? 0 : (tier < 3));
            for (int j = 0; j < rows && tier < 4; j++)
                for (int i = 0; i < across - (tier == 3); i++) {
                    Rng r(seed.child("stack", tier).child(10 * j + i));
                    if (used >= baleCount) return;
                    // Front rows have been picked over by the grab.
                    if (tier && j == rows - 1 && r.chance(.42f)) continue;
                    float ox = r.normal(0, .025f), oy = r.normal(0, .03f), yaw = r.normal(0, .035f), oz = r.range(-.01f, .015f), tip = r.normal(0, .012f);
                    bale(r, {left + (i + .5f + .25f * (tier % 2 ? (i % 2 ? -.3f : .3f) : 0)) * dx + ox + (tier == 3 ? .4f : 0), back + .42f + j * .85f + oy, .37f + .715f * tier + oz}, yaw, tip);
                    used++;
                }
        }
        Rng r(seed.child("strays"));
        bale(r, {-2.95f, 1.35f, .36f}, .45f);
        bale(r, {-1.35f, 1.75f, .36f}, -.7f, .03f);
        bale(r, {-1.9f, .9f, .98f}, .2f, .12f, .3f);
        bale(r, {-.35f, 1.f, .52f}, 1.2f, .0f, .62f);
    }

    std::array<InstanceGroup*, 4> joists{};
    std::array<InstanceGroup*, 5> sheared{};
    std::array<InstanceGroup*, 3> barrels{};
    std::array<InstanceGroup*, 4> pipes{};
    std::array<InstanceGroup*, 6> shreds{};
    InstanceGroup* wheels = nullptr;
    InstanceGroup* gears = nullptr;
    InstanceGroup* springs = nullptr;

    void salvage() {
        constexpr std::array<std::array<float, 5>, 4> sections{{{2.6f, .24f, .12f, .16f, .3f}, {1.9f, .3f, .15f, -.3f, -.5f}, {3.1f, .2f, .1f, .5f, .2f}, {1.3f, .36f, .17f, .04f, .9f}}};
        for (int k = 0; k < 4; k++) {
            // Demolition joists, bent and twisted by the shear.
            auto [len, depth, width, sag, twist] = sections[k];
            Mesh all;
            for (int f = 0; f < 3; f++) {
                Mesh m = f ? plate_box({len, width, .014f}, {44, 5, 1}, oxide, steel) : plate_box({len, .011f, depth - .02f}, {44, 1, 8}, oxide, steel);
                float lift = f == 1 ? depth / 2 - .007f : f == 2 ? -depth / 2 + .007f : 0;
                for (auto& p : m.positions) {
                    p.z += lift;
                    float s = 2 * p.x / len, a = twist * s * std::abs(s);
                    float notch = smoothstep(.93f, 1.f, std::abs(s)) * .05f * fbm(p * 14 + Vec3(k), 2);
                    float y = p.y * std::cos(a) - p.z * std::sin(a), z = p.y * std::sin(a) + p.z * std::cos(a);
                    p = {p.x + notch, y + .22f * sag * s * s * s, z + sag * .3f * (s * s - .3f) + .012f * fbm(p * 5, 2)};
                }
                geom_ops::compute_normals(m);
                geom_ops::append_mesh(all, stain(m, {}, [k](Vec3 p, Vec3) {
                    Vec4 c = oxideTone(p + Vec3(6.f * k));
                    Vec4 old = k == 1 ? grey({.09f, .14f, .13f}, .2f) : grey({.17f, .13f, .1f}, .18f);
                    return mix(c, old, .8f * smoothstep(.2f, .3f, fbm(p * 2.6f + Vec3(2.f * k), 4)));
                }));
            }
            Prototype p;
            p.name = "Bent joist";
            p.meshes.push_back(std::move(all));
            joists[k] = &repeated(std::move(p));
        }
        for (int k = 0; k < 5; k++) {
            // Corrugated and flat offcuts, torn along a wandering shear line and creased.
            Rng r(seed.child("sheet", k));
            float w = r.range(.5f, .95f), len = r.range(.9f, 2.f), fold = r.range(-1.1f, 1.2f), curl = r.range(-.5f, .7f), hinge = r.range(-.15f, .2f);
            Mesh m = geom_ops::make_corrugated_sheet(w, len, k == 3 ? .002f : .011f, .076f, 0, int(w / .076f) * 7, int(len / .05f), k % 2 ? zinc : oxide, sheets);
            for (auto& p : m.positions) {
                float u = p.x / w, v = p.y / len;
                p.y += .16f * fbm({p.x * 5, 3.f * k, 1}, 3) * smoothstep(.25f, .5f, std::abs(v));
                p.x += .1f * fbm({p.y * 4, 5.f * k, 2}, 3) * smoothstep(.25f, .5f, std::abs(u));
                float bend = fold * smoothstep(-.03f, .05f, v - hinge - .2f * u), arm = (v - hinge) * len;
                if (arm > 0) p = {p.x, hinge * len + arm * std::cos(bend) - p.z * std::sin(bend), arm * std::sin(bend) + p.z * std::cos(bend)};
                p.z += curl * .35f * u * u + .07f * fbm(p * 2.6f + Vec3(3.f * k), 3);
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Sheared sheet";
            p.meshes.push_back(stain(m, {}, [k](Vec3 q, Vec3) {
                Vec4 rust = oxideTone(q * Vec3{1, .6f, 1} + Vec3(4.f * k), 1.05f), skin = k == 1 ? grey({.3f, .31f, .315f}, .24f) : k == 3 ? grey({.05f, .14f, .24f}, .24f) : grey({.25f, .25f, .24f}, .22f);
                return mix(skin, rust, smoothstep(-.12f, .12f, fbm(q * Vec3{2.6f, 1.1f, 2} + Vec3(8.f * k), 4) + (k % 2 ? -.02f : .3f)));
            }));
            sheared[k] = &repeated(std::move(p));
        }
        for (int k = 0; k < 3; k++) {
            // 200 L drums with rolling hoops. One is crushed, one has lost its lid.
            std::vector<Vec2> side{{.05f, .018f}, {.27f, .018f}, {.275f, 0}, {.292f, .004f}};
            for (int i = 0; i <= 40; i++) {
                float z = .02f + .84f * i / 40, hoop = 0;
                for (float h : {.3f, .58f}) hoop += .012f * std::exp(-std::pow((z - h) / .014f, 2.f));
                side.push_back({.286f + hoop, z});
            }
            side.insert(side.end(), {{.294f, .872f}, {.292f, .882f}, {.278f, .88f}});
            if (k == 1) side.insert(side.end(), {{.274f, .5f}, {.27f, .06f}, {.18f, .055f}, {.09f, .052f}, {.002f, .05f}});
            else side.insert(side.end(), {{.274f, .862f}, {.22f, .863f}, {.16f, .864f}, {.1f, .864f}, {.05f, .864f}, {.002f, .864f}});
            Mesh m = lathe(side, 56, oxide, drums);
            m.double_sided = true;
            for (auto& p : m.positions) {
                float a = std::atan2(p.y, p.x), dent = k == 2 ? .42f : .15f;
                float push = dent * smoothstep(.25f, .9f, std::cos(a - 1.1f * k)) * std::exp(-std::pow((p.z - .5f) / .22f, 2.f));
                float buckle = (k == 2 ? .035f : .012f) * fbm(p * 6 + Vec3(3.f * k), 3);
                p.x *= 1 - push + buckle;
                p.y *= 1 - push + buckle;
                if (k == 2) p.z *= .82f + .07f * std::sin(a * 2);
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Scrap drum";
            Vec4 paint = k == 0 ? grey({.03f, .1f, .19f}, .19f) : k == 1 ? grey({.14f, .06f, .035f}, .17f) : grey({.3f, .17f, .03f}, .33f);
            p.meshes.push_back(stain(m, {}, [paint, k](Vec3 q, Vec3 n) {
                Vec4 rust = oxideTone(q * 1.6f + Vec3(5.f * k));
                float eaten = fbm(q * 3.4f + Vec3(9.f * k), 4) + .32f * smoothstep(.2f, 0, q.z) + .3f * smoothstep(.72f, .88f, q.z) + .25f * std::abs(n.z);
                return mix(gain(paint, 1 + .5f * fbm(q * 5, 2)), rust, smoothstep(-.1f, .1f, eaten));
            }));
            barrels[k] = &repeated(std::move(p));
        }
        for (int k = 0; k < 4; k++) {
            // Pipe offcuts, reinforcing bar and an exhaust with its silencer.
            Prototype p;
            p.name = "Pipe and bar scrap";
            Mesh tube;
            Brush b{&tube, steel};
            Rng r(seed.child("pipe", k));
            std::vector<SweepKnot> path;
            float len = k == 2 ? 2.7f : 1.2f + .5f * k, rad = k == 2 ? .012f : .03f + .017f * k;
            for (int i = 0; i <= 9; i++) {
                float t = i / 9.f, y = r.normal(0, k == 2 ? .09f : .03f), z = r.normal(0, k == 2 ? .07f : .02f);
                path.push_back({{(t - .5f) * len, y, z}});
            }
            std::vector<Vec2> ring;
            for (int i = 0; i < 16; i++) {
                Vec3 d = polar(i * kTwoPi / 16, rad);
                ring.push_back({d.x, d.y});
            }
            SweepOptions o;
            o.material = k == 1 ? zinc : oxide;
            o.part = steel;
            o.steps_per_span = 5;
            o.cap_ends = k == 2;
            Mesh swept = geom_ops::sweep_profile(ring, path, o);
            swept.double_sided = true;
            b.add(swept);
            if (k == 3) {
                Mesh pot = lathe({{.03f, -.3f}, {.1f, -.29f}, {.115f, -.27f}, {.115f, .27f}, {.1f, .29f}, {.03f, .3f}}, 32, oxide, steel);
                b.add(pot, at(.2f, 0, 0) * Mat4::rotation_y(kHalfPi) * Mat4::scale({.72f, 1.2f, 1}));
            }
            p.meshes.push_back(stain(tube, {}, [k](Vec3 q, Vec3) {
                return k == 1 ? mix(grey({.29f, .3f, .3f}, .24f), oxideTone(q), smoothstep(-.05f, .15f, fbm(q * 5, 3))) : oxideTone(q + Vec3(2.f * k));
            }));
            pipes[k] = &repeated(std::move(p));
        }
        Prototype w;
        w.name = "Road wheel";
        Mesh hub = lathe({{.21f, -.09f}, {.2f, -.07f}, {.17f, -.05f}, {.17f, .05f}, {.2f, .08f}, {.215f, .095f}, {.19f, .085f}, {.15f, .03f}, {.06f, .05f}, {.001f, .05f}}, 40, chrome, steel);
        hub.double_sided = true;
        Mesh tire = lathe({{.21f, -.1f}, {.29f, -.105f}, {.315f, -.08f}, {.32f, 0}, {.315f, .08f}, {.29f, .105f}, {.21f, .1f}}, 40, rubber, steel);
        Brush holes{&tire, steel};
        for (int i = 0; i < 10; i++) holes.in(turn(i * kTwoPi / 10) * at(.115f, 0, .034f) * Mat4::rotation_y(.17f)).drum(.02f, .02f, 0, .008f, rubber, 12);
        w.meshes = {hub, tire};
        wheels = &repeated(std::move(w));
        Prototype g;
        g.name = "Gear and brake disc";
        Mesh cog;
        Brush gb{&cog, steel};
        gb.add(lathe({{.05f, 0}, {.17f, 0}, {.17f, .045f}, {.12f, .05f}, {.11f, .02f}, {.05f, .02f}, {.05f, 0}}, 36, oxide, steel));
        for (int i = 0; i < 26; i++) gb.in(turn(i * kTwoPi / 26)).box({.176f, 0, .022f}, {.026f, .021f, .044f}, oxide);
        g.meshes.push_back(stain(cog, {}, [](Vec3 q, Vec3) { return gain(oxideTone(q * 2), .8f); }));
        gears = &repeated(std::move(g));
        Prototype s;
        s.name = "Coil spring";
        std::vector<SweepKnot> coil;
        for (int i = 0; i <= 80; i++) coil.push_back({polar(i * .42f, .07f, .0042f * i)});
        std::vector<Vec2> wire;
        for (int i = 0; i < 8; i++) {
            Vec3 d = polar(i * kTwoPi / 8, .009f);
            wire.push_back({d.x, d.y});
        }
        SweepOptions o;
        o.material = oxide;
        o.part = steel;
        o.steps_per_span = 1;
        o.cap_ends = true;
        s.meshes.push_back(stain(geom_ops::sweep_profile(wire, coil, o), {}, [](Vec3 q, Vec3) { return oxideTone(q * 3, .8f); }));
        springs = &repeated(std::move(s));
        for (int k = 0; k < 6; k++) {
            // Fist-sized shred: torn, twisted flakes of panel.
            Rng r(seed.child("shred", k));
            float bend = r.range(-2.4f, 2.4f), twist = r.range(-1.6f, 1.6f), slim = r.range(.18f, .7f);
            Mesh m;
            m.default_material = k == 5 ? copper : k % 2 ? crushed : oxide;
            m.default_part = bits;
            m.double_sided = true;
            constexpr int rows = 9, cols = 4;
            for (int j = 0; j <= rows; j++)
                for (int i = 0; i <= cols; i++) {
                    float v = 2.f * j / rows - 1, u = (2.f * i / cols - 1) * slim * (1 - .3f * v * v), a = twist * v, e = bend * v;
                    Vec3 p{u * std::cos(a), std::abs(bend) > .1f ? std::sin(e) / bend : v, (1 - std::cos(e)) / (std::abs(bend) + .1f) + u * std::sin(a)};
                    m.positions.push_back(p + Vec3(.09f * fbm(p * 3 + Vec3(2.f * k), 2)));
                    uint32_t q = j * (cols + 1) + i, l = q + cols + 1;
                    if (i < cols && j < rows) m.indices.insert(m.indices.end(), {q, q + 1, l + 1, q, l + 1, l});
                }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Shred";
            p.meshes.push_back(std::move(m));
            shreds[k] = &repeated(std::move(p));
        }
    }

    // Tipped load leaning into the back corner of the right-hand bay.
    float mound(float x, float y) const {
        float cx = (hx + divider) / 2 + .1f, cy = -hy + 1.9f;
        float d = std::hypot((x - cx) / 1.85f, (y - cy) / (y > cy ? 2.5f : 1.9f));
        float n = fbm({x * 1.3f, y * 1.3f, 3}, 3);
        return std::max(0.f, 1.95f * (1 - std::pow(saturate(d), 1.35f)) + .5f * n * smoothstep(1.05f, .6f, d));
    }
    void tangle() {
        salvage();
        float x0 = divider + .45f, x1 = hx - .85f, y0 = -hy + .85f, y1 = 1.5f;
        surface("Compacted fines", bits, oxide, {x0, y0}, {x1, y1}, .055f, [&](Vec2 p, Vec4& c, float& wet) {
            Vec3 q{p.x, p.y, 0};
            c = oxideTone(q * 1.4f, .62f);
            float h = mound(p.x, p.y);
            wet = .2f * env.moisture;
            return h * .86f - .04f + .07f * fbm(q * 7, 3) * smoothstep(0, .3f, h);
        });
        auto lay = [&](Rng& r, float bury) {
            float u = lerpf(x0 + .1f, x1 - .1f, r.uniform()), v = lerpf(y0 + .1f, y1 + .1f, std::pow(r.uniform(), 1.2f));
            constexpr float e = .3f;
            Vec3 n = normalize(Vec3{mound(u - e, v) - mound(u + e, v), mound(u, v - e) - mound(u, v + e), 2 * e});
            auto f = Basis::from_normal(n);
            float spin = r.uniform() * kTwoPi, tilt = r.normal(0, .22f), roll = r.uniform() * kTwoPi;
            return Mat4::from_basis(f.tangent, f.bitangent, f.normal, {u, v, mound(u, v) * .9f + bury}) * turn(spin) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll);
        };
        auto inside = [&](const Mat4& m, float half) {
            for (float s : {-half, half}) {
                Vec3 p = m.transform_point({s, 0, 0});
                if (p.x < x0 || p.x > x1 || p.y < y0 || p.y > hy - .5f || p.z < -.08f) return false;
            }
            return true;
        };
        constexpr std::array<float, 4> reach{1.25f, .9f, 1.5f, .62f};
        for (int i = 0, n = 0; i < 700 && n < 40; i++) {
            Rng r(seed.child("joist", i));
            int k = r.range_int(0, 3);
            Mat4 m = lay(r, r.range(.02f, .3f));
            float tone = r.range(.72f, 1.3f);
            if (!inside(m, reach[k])) continue;
            joists[k]->add(m, toned(tone));
            n++;
        }
        for (int i = 0, n = 0; i < 400 && n < 30; i++) {
            Rng r(seed.child("panel", i));
            int k = r.range_int(0, 4);
            Mat4 m = lay(r, r.range(.05f, .28f)) * turn(kHalfPi);
            float tone = r.range(.75f, 1.2f);
            if (!inside(m, .5f)) continue;
            sheared[k]->add(m, toned(tone));
            n++;
        }
        for (int i = 0, n = 0; i < 500 && n < 58; i++) {
            Rng r(seed.child("rod", i));
            int k = r.range_int(0, 3);
            Mat4 m = lay(r, r.range(.05f, .3f));
            float tone = r.range(.7f, 1.3f);
            if (!inside(m, .8f)) continue;
            pipes[k]->add(m, toned(tone));
            n++;
        }
        for (int i = 0; i < 26; i++) {
            Rng r(seed.child("part", i));
            Mat4 m = lay(r, r.range(.08f, .22f));
            float tone = r.range(.6f, 1.2f);
            if (inside(m, .25f)) (i % 5 == 0 ? wheels : i % 2 ? gears : springs)->add(m, toned(tone));
        }
        for (int i = 0; i < 5; i++) {
            Rng r(seed.child("buried", i));
            Mat4 m = lay(r, .12f);
            float tone = r.range(.7f, 1.2f);
            if (inside(m, .3f)) barrels[i % 3]->add(m * at(0, 0, -.4f), toned(tone));
        }
        // Drums wait by the wall end, some on their sides.
        struct Spot {
            float x, y, yaw;
            int kind;
            bool down;
        };
        const std::array<Spot, 9> spots{{{3.55f, 2.05f, .2f, 0, false}, {2.95f, 2.3f, 1.9f, 1, false}, {3.5f, 2.72f, 4.f, 2, false}, {2.35f, 1.95f, 2.6f, 0, true}, {2.6f, 2.95f, .9f, 1, true}, {1.35f, 2.3f, -.5f, 2, true}, {-3.55f, 2.15f, 1.f, 1, false}, {-3.6f, 2.8f, 2.2f, 0, false}, {-2.85f, 2.75f, 5.f, 2, true}}};
        for (size_t i = 0; i < spots.size(); i++) {
            auto s = spots[i];
            Rng r(seed.child("drum", i));
            float tone = r.range(.8f, 1.2f), spin = r.uniform() * kTwoPi;
            Mat4 m = at(s.x, s.y, s.down ? .275f : .01f) * turn(s.yaw);
            if (s.down) m = m * Mat4::rotation_y(kHalfPi) * turn(spin) * at(0, 0, -.44f);
            barrels[s.kind]->add(m, toned(tone));
        }
        Rng r(seed.child("lean"));
        sheared[1]->add(at(divider + .75f, 1.45f, .42f) * turn(.4f) * Mat4::rotation_x(.5f), toned(1));
        sheared[0]->add(at(.15f, 2.65f, .06f) * turn(1.1f), toned(1.05f));
        sheared[4]->add(at(1.75f, 3.1f, .07f) * turn(2.2f), toned(.9f));
        wheels->add(at(-.9f, 2.75f, .1f), toned(.9f));
        wheels->add(at(-.83f, 2.71f, .31f) * turn(1), toned(1.1f));
        joists[3]->add(at(.95f, 3.0f, .18f) * turn(.35f), toned(1.1f));
        pipes[2]->add(at(.2f, 1.9f, .06f) * turn(-.4f), toned(1));
        pipes[3]->add(at(-1.9f, 3.f, .1f) * turn(.2f), toned(1));
    }

    void ground() {
        Vec2 lo{-hx - 1.f, -hy - .9f}, hi{hx + 1.f, hy + 1.5f};
        std::array<Vec4, 22> oil;
        for (size_t i = 0; i < oil.size(); i++) {
            Rng r(seed.child("oil", i));
            float u = r.range(-hx + .8f, hx - .8f), v = r.range(-1.2f, hy + .6f), s = r.range(.12f, .75f);
            oil[i] = {u, v, s, r.uniform()};
        }
        surface("Bay slab", slab, paving, lo, hi, .055f, [&](Vec2 p, Vec4& c, float& wet) {
            Vec3 q{p.x, p.y, 0};
            float broad = fbm(q * .6f, 4), fine = fbm(q * 5.5f, 3);
            c = gain(grey({.19f, .178f, .155f}, .21f), 1 + .32f * broad + .24f * fine);
            float jx = std::abs(p.x / 3.3f - std::round(p.x / 3.3f)) * 3.3f, jy = std::abs((p.y - .7f) / 3.3f - std::round((p.y - .7f) / 3.3f)) * 3.3f;
            float joint = smoothstep(.045f, .012f, std::min(jx, jy));
            // Rust liquor drains forward from both bays.
            float bay = smoothstep(4.6f, 1.2f, p.y + 1.6f * broad + .6f * fbm({p.x * 2.4f, p.y * .4f, 1}, 3));
            c = mix(c, gain(grey({.165f, .085f, .042f}, .175f), 1 + .5f * fine), saturate((.3f + .55f * wear) * bay));
            float slick = 0;
            for (auto& o : oil) {
                float d = length(p - Vec2{o.x, o.y}) / o.z + .9f * fine + .6f * broad;
                slick = std::max(slick, smoothstep(1.15f, .3f, d) * (.6f + .4f * o.w));
            }
            c = mix(c, grey({.028f, .025f, .022f}, .04f), .88f * wear * slick);
            // Bucket teeth drag bright arcs through the dirt.
            for (float s : {-.5f, -.17f, .17f, .5f}) {
                float g = std::abs(std::hypot(p.x + .6f, p.y - 9) - 6.9f - s) + .05f * fine;
                c = mix(c, grey({.3f, .285f, .255f}, .32f), .5f * wear * smoothstep(.03f, .008f, g) * smoothstep(0, .2f, broad + .1f));
            }
            c = gain(c, 1 - .5f * joint);
            float d = verge(p, lo, hi, .9f);
            c = margin(c, p, d + .35f);
            float pool = smoothstep(.02f, .24f, -broad - .1f * std::abs(fine)) * smoothstep(hy + 1, hy - 1, p.y);
            wet = saturate(.5f * slick + pool * (.2f + 1.3f * env.moisture));
            return feather(d + .2f) - .006f * joint - .012f * pool;
        });
        aggregate(gravel);
        sprouts(grass);
        // Shred thickens toward the piles and collects along wall toes.
        for (int i = 0; i < 9000; i++) {
            Rng r(seed.child("bit", i));
            float u = r.range(-hx + .8f, hx - .8f), v = r.range(-hy + .8f, hy + .7f), size = .012f + .075f * std::pow(r.uniform(), 2.6f);
            bool right = u > divider;
            float h = right ? mound(u, v) : 0;
            float dens = right ? smoothstep(3.6f, .6f, v) : smoothstep(3.4f, .9f, v) * (v > -.2f);
            if (std::abs(u - divider) < .42f && v < 1.7f) continue;
            if (!r.chance(.05f + .95f * dens * saturate(.6f + 1.4f * fbm({u * 2, v * 2, 1}, 3)))) continue;
            float yaw = r.uniform() * kTwoPi, pitch = r.normal(0, .5f), tone = r.range(.45f, 1.25f), roll = r.normal(0, .5f);
            int kind = r.range_int(0, 24);
            InstanceState s = toned(tone, .5f * r.uniform());
            shreds[kind == 24 ? 5 : kind % 5]->add(at(u, v, h * .88f + .25f * size + .01f) * turn(yaw) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll) * Mat4::scale(size), s);
        }
        for (int i = 0; i < 2600; i++) {
            Rng r(seed.child("chip", i));
            float u = r.range(lo.x, hi.x), v = r.range(lo.y, hi.y), size = .008f + .028f * std::pow(r.uniform(), 3.f);
            float d = verge({u, v}, lo, hi, .9f);
            bool walled = std::abs(u) < hx && v > -hy && v < hy - .8f;
            if (d < 0 || walled || !r.chance(d < .9f ? .95f : .25f)) continue;
            stone(r, {u, v, .008f}, size);
        }
        for (int i = 0; i < 420; i++) {
            Rng r(seed.child("weed_site", i));
            float t = r.uniform() * 2 - 1, off = r.range(.04f, .5f), size = r.range(.35f, 1.1f);
            Vec3 p = i % 4 == 0 ? Vec3{t * hx, -hy - off, 0} : i % 4 == 1 ? Vec3{-hx - off, t * hy, 0} : i % 4 == 2 ? Vec3{hx + off, t * hy, 0} : Vec3{t * (hx + .5f), hy + .8f + off, 0};
            if (r.chance(.5f + 1.3f * gradient_noise(p * .9f))) weed(r, p, size);
        }
        grade(lo - Vec2(.3f), hi + Vec2(.3f), -.04f, 6, 1.5f);
        asset.terrain_hint.patch_radius = 26;
    }

    void build() {
        walls();
        stackBales();
        tangle();
        ground();
        deliver(152000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "scrap_metal_yard_bale_pile";
    out.category = "structure.industrial";
    ScrapYard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("scrap_metal_yard_bale_pile", "structure.industrial",
                    "Metal recycling bay with precast push walls, pressed scrap bales, tangled steel and rusted drums",
                    generate)
