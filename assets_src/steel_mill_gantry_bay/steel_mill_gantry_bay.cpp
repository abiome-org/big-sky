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

Mesh stain(Mesh m, const Mat4& world, const Tint& tint) {
    m.vertex_albedo.reserve(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++)
        m.vertex_albedo.push_back(
            tint(world.transform_point(m.positions[i]), normalize(world.transform_vector(m.normals[i]))));
    return m;
}

// Enamel over steel. Rust starts in chips, then runs below them.
Vec4 chipped(Vec3 p, Vec4 coat, float wear, float bias = 0) {
    float broad = fbm(p * .9f + Vec3(5.2f), 3), run = streaks(p, .09f, 1.7f);
    float chip = fbm(p * 5.5f, 4) + .22f * broad + bias;
    Vec4 c = gain(coat, 1 + .2f * broad + .08f * run);
    c = mix(c, {.14f, .118f, .088f, .17f}, saturate(wear * (.14f + .4f * broad + .75f * run)));
    c = mix(c, {.24f, .105f, .042f, .22f}, saturate(wear * 1.3f * (run + .5f * broad - .12f)));
    float edge = .52f - .2f * wear;
    return mix(c, {.15f, .055f, .022f, .17f}, smoothstep(edge, edge + .05f, chip));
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
    void railing(const std::vector<Vec3>& pts, MaterialId mat, bool toe = true, float pitch = 1.4f) const {
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            Vec3 a = pts[i], b = pts[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / pitch)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 p = lerp(a, b, float(k) / n);
                pipe(p, p + Z * 1.07f, .021f, mat);
            }
            for (float z : {.55f, 1.07f}) pipe(a + Z * z, b + Z * z, z > 1 ? .024f : .019f, mat);
            if (toe) bar(a + Z * .06f, b + Z * .06f, .008f, .1f, mat);
        }
    }
    // Local -Y faces the climber. Hoops start above head height.
    void ladder(float lo, float hi, MaterialId mat, bool cage = true) const {
        for (float s : {-.24f, .24f}) {
            box({s, -.2f, (lo + hi + 1.05f) / 2}, {.016f, .065f, hi - lo + 1.05f}, mat);
            for (float z = lo + .5f; z < hi; z += 2.1f) box({s, -.09f, z}, {.04f, .2f, .05f}, mat);
        }
        int n = int((hi - lo) / .3f);
        for (int i = 1; i <= n; i++) {
            float z = lo + i * (hi - lo) / n;
            pipe({-.24f, -.2f, z}, {.24f, -.2f, z}, .0125f, mat, 6);
        }
        if (!cage) return;
        auto hoop = [](int i, float z) {
            float a = kPi * (i / 12.f - 1);
            return Vec3{.35f * std::cos(a), -.52f + .37f * std::sin(a), z};
        };
        int rings = std::max(1, int(std::round((hi - lo - 1.3f) / 1.1f)));
        for (int r = 0; r <= rings; r++) {
            float z = lerpf(lo + 2.3f, hi + 1.f, float(r) / rings);
            for (int i = 0; i < 12; i++) bar(hoop(i, z), hoop(i + 1, z), .008f, .05f, mat);
            for (int i : {0, 12}) bar(hoop(i, z), {i ? .24f : -.24f, -.2f, z}, .008f, .05f, mat);
        }
        for (int i : {1, 4, 6, 8, 11}) {
            Vec3 p = hoop(i, (lo + hi + 3.3f) / 2);
            box(p, {.03f, .012f, hi - lo - 1.3f}, mat);
        }
    }
    // Diagonal black bars clipped to a panel in the local XZ plane, facing -Y.
    void hazard(float w, float h, MaterialId ink, float band = .09f) const {
        Mesh m;
        m.default_material = ink;
        m.default_part = part;
        m.double_sided = true;
        for (float x = -w / 2 - h; x < w / 2; x += 2 * band) {
            std::vector<Vec2> poly{{x, -h / 2}, {x + band, -h / 2}, {x + band + h, h / 2}, {x + h, h / 2}};
            for (float side : {-1.f, 1.f}) {
                std::vector<Vec2> kept;
                for (size_t i = 0; i < poly.size(); i++) {
                    Vec2 a = poly[i], b = poly[(i + 1) % poly.size()];
                    float da = side * a.x - w / 2, db = side * b.x - w / 2;
                    if (da <= 0) kept.push_back(a);
                    if ((da < 0) != (db < 0)) kept.push_back(a + (b - a) * (da / (da - db)));
                }
                poly = std::move(kept);
            }
            uint32_t base = m.positions.size();
            for (Vec2 p : poly) m.positions.push_back({p.x, 0, p.y});
            for (uint32_t i = 2; i < poly.size(); i++) m.indices.insert(m.indices.end(), {base, base + i - 1, base + i});
        }
        add(m);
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
    // Subdivided box whose faces are tinted in asset space.
    void coat(const Brush& b, Vec3 c, Vec3 size, float step, MaterialId mat, const Tint& tint) {
        std::array<int, 3> cuts;
        for (int i = 0; i < 3; i++) cuts[i] = std::max(1, int(std::ceil(size[i] / step)));
        Mat4 local = b.frame * Mat4::translation(c);
        geom_ops::append_mesh(*b.mesh, stain(plate_box(size, cuts, mat, b.part), local, tint), local);
    }
    InstanceGroup* gratings = nullptr;
    // Bearing bars and cross rods with open cells, tiled as unit panels.
    void grating(Vec3 lo, Vec3 hi, PartId part, MaterialId mat, const Mat4& frame = {}) {
        if (!gratings) {
            Prototype p;
            p.name = "Bar grating panel";
            Brush b{&p.meshes.emplace_back(), part};
            for (int i = 0; i < 28; i++) b.box({0, (i + .5f) / 28 - .5f, -.016f}, {1, .006f, .032f}, mat);
            for (int i = 0; i < 9; i++) b.box({(i + .5f) / 9 - .5f, 0, -.005f}, {.008f, 1, .008f}, mat);
            gratings = &repeated(std::move(p));
        }
        Vec3 d = hi - lo;
        int nx = std::max(1, int(std::round(d.x))), ny = std::max(1, int(std::round(d.y)));
        Vec3 s{d.x / nx, d.y / ny, 1};
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++)
                gratings->add(frame * at(lo.x + (i + .5f) * s.x, lo.y + (j + .5f) * s.y, lo.z) *
                                  Mat4::scale({s.x * .994f, s.y * .994f, 1}),
                              toned(.9f + .2f * hash_float(uint32_t(i * 7 + j * 131))));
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

constexpr float kRail = 9.f, kGauge = 6.4f, kGirder = .92f;

struct CraneYard : Site {
    using Site::Site;
    float hx = clampf(params.get_float("length", 26) * .5f, 9, 26);
    float hy = 7;
    float bridge = clampf(params.get_float("bridge_position", .22f), -.8f, .8f) * (hx - 2.6f);
    float crab = clampf(params.get_float("trolley_position", .05f), -.7f, .5f) * kGauge;
    int bays = std::max(2, int(std::lround((2 * hx - 1.6f) / 6.1f)));
    float pitch = (2 * hx - 1.6f) / bays;
    float post(int i) const { return -hx + .8f + i * pitch; }

    PartId piers = asset.register_part("Concrete piers", "building.foundation");
    PartId columns = asset.register_part("Runway columns and bracing", "structure.column");
    PartId runway = asset.register_part("Runway girders and rail", "structure.beam");
    PartId girders = asset.register_part("Double girder bridge", "industrial.crane");
    PartId trolley = asset.register_part("Trolley hoist", "industrial.machinery");
    PartId hook = asset.register_part("Hook block and slings", "industrial.crane_hook");
    PartId cab = asset.register_part("Operator cab", "industrial.crane_cab");
    PartId glass = asset.register_part("Cab glazing", "building.glass");
    PartId rails = asset.register_part("Guardrails and ladders", "infrastructure.barrier");
    PartId cables = asset.register_part("Festoon and conductors", "infrastructure.cable");
    PartId stockpile = asset.register_part("Rolled steel stock", "industrial.stock");
    PartId timber = asset.register_part("Timber dunnage", "industrial.dunnage");
    PartId slab = asset.register_part("Yard slab", "ground.pavement");
    PartId gravel = asset.register_part("Yard gravel", "ground.gravel");
    PartId grass = asset.register_part("Volunteer weeds", "vegetation.grass");

    MaterialId enamel = finish("crane_enamel", B::StandingSeamSteel, {.6f, .3f, .018f}, .55f, .46f, 0, D::LimeMortar);
    MaterialId yellow = finish("crane_yellow", B::StandingSeamSteel, {.62f, .32f, .02f}, .56f, .46f, 0, D::None);
    MaterialId blue = finish("column_enamel", B::StandingSeamSteel, {.16f, .22f, .25f}, .3f, .52f, 0, D::LimeMortar);
    MaterialId steel = finish("mill_scale", B::StandingSeamSteel, {.12f, .115f, .11f}, .16f, .58f, .45f,
                              D::CorrugatedMetal, {.17f, .062f, .022f});
    MaterialId stock = finish("rolled_stock", B::RustedSteel, {.15f, .07f, .035f}, .19f, .74f, .22f, D::LimeMortar,
                              {.16f, .058f, .02f});
    MaterialId black = finish("crane_black", B::StandingSeamSteel, {.022f, .022f, .023f}, .03f, .52f, 0, D::None);
    MaterialId red = finish("hoist_red", B::StandingSeamSteel, {.34f, .028f, .018f}, .42f, .45f, 0, D::None);
    MaterialId motor = finish("motor_grey", B::StandingSeamSteel, {.13f, .15f, .155f}, .18f, .48f, 0, D::None);
    MaterialId polished = finish("running_rail", B::GalvanizedSteel, {.36f, .35f, .34f}, .38f, .3f, .9f, D::None);
    MaterialId zinc = finish("walkway_zinc", B::GalvanizedSteel, {.28f, .295f, .305f}, .23f, .52f, .75f,
                             D::CorrugatedMetal, {.16f, .1f, .06f});
    MaterialId rope = finish("wire_rope", B::StandingSeamSteel, {.085f, .08f, .074f}, .1f, .5f, .5f, D::None);
    MaterialId ivory = finish("cab_lining", B::StandingSeamSteel, {.42f, .42f, .37f}, .45f, .55f, 0, D::None);
    MaterialId lens = finish("lamp_lens", B::StandingSeamSteel, {.6f, .62f, .6f}, .5f, .2f, 0, D::None);
    MaterialId pier = finish("pier_concrete", B::CastConcrete, {.24f, .23f, .2f}, .26f, .82f, 0, D::LimeMortar);
    MaterialId paving = finish("yard_concrete", B::WeatheredConcrete, {.2f, .188f, .165f}, .22f, .8f, 0, D::AsphaltPaving);
    MaterialId stony = finish("yard_gravel", B::GravelRoad, {.17f, .15f, .125f}, .21f, .9f, 0, D::SoilGravel);
    MaterialId sleeper = finish("dunnage_oak", B::WeatheredTimber, {.13f, .095f, .062f}, .24f, .85f, 0, D::WoodGrain);
    MaterialId pane = mat_id(B::ArchitecturalGlass), dark = mat_id(B::DarkInterior);

    InstanceGroup* bolts = nullptr;
    const Vec4 safety = grey({.6f, .3f, .018f}, .55f), faded = grey({.165f, .225f, .255f}, .3f);

    Tint paint(Vec4 coat, float bias = 0) const {
        return [this, coat, bias](Vec3 p, Vec3 n) {
            Vec4 c = chipped(p, coat, wear, bias);
            // Dust and washed-down rust settle on ledges.
            if (n.z > .7f) c = mix(c, grey({.155f, .12f, .085f}, .19f), wear * (.28f + .5f * fbm(p * 1.7f, 3)));
            return c;
        };
    }

    void supports() {
        auto base = group("Pier caps", piers);
        auto plates = group("Base plates and caps", columns);
        auto shafts = group("Wide flange columns", columns);
        Tint coat = paint(faded, .02f), foot = [&](Vec3 p, Vec3) {
            return chipped(p, faded, wear, .02f + .34f * smoothstep(1.7f, .6f, p.z));
        };
        auto pour = [&](Vec3 p, Vec3 n) {
            Vec4 c = gain(grey({.25f, .238f, .208f}, .27f), 1 + .35f * fbm(p * 1.8f, 3));
            float rust = saturate(wear * (.35f + 1.7f * streaks(p, .1f, .9f)) * smoothstep(-.1f, .66f, p.z));
            c = mix(c, grey({.2f, .098f, .04f}, .2f), n.z > .7f ? .7f * rust : rust);
            return gain(c, 1 - .4f * smoothstep(.3f, .02f, p.z));
        };
        for (int s : {-1, 1})
            for (int i = 0; i <= bays; i++) {
                Mat4 home = at(post(i), s * kGauge, 0);
                coatBlock(base.in(home), {0, 0, -.16f}, {1.15f, 1.25f, 1.52f}, pour);
                auto p = plates.in(home);
                p.box({0, 0, .625f}, {.66f, .86f, .05f}, steel);
                p.box({0, 0, .598f}, {.72f, .92f, .02f}, pier);
                for (float u : {-.27f, .27f})
                    for (float v : {-.36f, .36f}) {
                        bolts->add(p.frame * at(u, v, .65f) * Mat4::scale(2.1f));
                        p.pipe({u, v, .65f}, {u, v, .74f}, .017f, steel, 8);
                    }
                auto c = shafts.in(home);
                float top = kRail - kGirder - .16f, mid = (.65f + top) / 2, tall = top - .65f;
                for (float v : {-.25f, .25f}) this->coat(c, {0, v, mid}, {.36f, .032f, tall}, .085f, blue, foot);
                this->coat(c, {0, 0, mid}, {.02f, .47f, tall}, .085f, blue, foot);
                // Gussets at the foot, continuity plates under the bearing.
                for (float u : {-.1f, .1f}) this->coat(c, {u, 0, .8f}, {.016f, .7f, .3f}, .1f, blue, foot);
                for (float z : {1.f, top - .55f, top - .02f}) this->coat(c, {0, 0, z}, {.34f, .47f, .022f}, .12f, blue, coat);
                this->coat(c, {0, 0, top + .03f}, {.5f, .7f, .06f}, .1f, blue, coat);
                for (float u : {-.18f, .18f})
                    for (float v : {-.29f, .29f}) bolts->add(p.frame * at(u, v, top + .06f) * Mat4::scale(1.5f));
                p.box({0, s * .27f, 1.75f}, {.3f, .008f, .42f}, yellow);
                p.in(at(0, s * .276f, 1.75f) * turn(s > 0 ? kPi : 0)).hazard(.3f, .42f, black, .07f);
            }
        auto brace = group("Longitudinal bracing", columns);
        for (int s : {-1, 1})
            for (int b : {0, bays - 1}) {
                float a = post(b), c = post(b + 1), y = s * kGauge;
                for (int k = 0; k < 2; k++) {
                    Vec3 lo{k ? a : c, y, 1.2f}, hi{k ? c : a, y, kRail - kGirder - .7f};
                    for (float off : {-.045f, .045f}) {
                        auto m = brace.along(lo + Y * off, hi + Y * off);
                        float len = length(hi - lo) - .5f;
                        this->coat(m, {}, {len, .012f, .11f}, .14f, blue, coat);
                        this->coat(m, {0, off > 0 ? .04f : -.04f, .05f}, {len, .08f, .012f}, .14f, blue, coat);
                    }
                    for (Vec3 e : {lerp(lo, hi, .035f), lerp(lo, hi, .965f)})
                        this->coat(brace, e, {.55f, .02f, .5f}, .1f, blue, coat);
                }
                this->coat(brace, {(a + c) / 2, y, (kRail - kGirder + .5f) / 2}, {.5f, .03f, .46f}, .1f, blue, coat);
            }
    }
    void coatBlock(const Brush& b, Vec3 c, Vec3 size, const Tint& tint) {
        Mat4 local = b.frame * Mat4::translation(c);
        coat(b, c, {size.x, size.y, size.z - .06f}, .09f, pier, tint);
        Mesh lip = geom_ops::make_beveled_box({size.x / 2 - .001f, size.y / 2 - .001f, size.z / 2}, .035f, pier, b.part);
        geom_ops::append_mesh(*b.mesh, stain(lip, local, tint), local);
    }

    void track() {
        auto a = group("Runway plate girders", runway);
        auto r = group("Crane rail and clips", runway);
        auto g = group("Runway guardrail", rails);
        Tint coat = paint(faded, .04f);
        float bottom = kRail - kGirder - .1f, mid = bottom + kGirder / 2;
        for (int s : {-1, 1}) {
            float y = s * kGauge;
            this->coat(a, {0, y, mid}, {2 * hx, .02f, kGirder - .06f}, .14f, blue, coat);
            this->coat(a, {0, y, bottom + .018f}, {2 * hx, .38f, .036f}, .14f, blue, coat);
            this->coat(a, {0, y, bottom + kGirder - .018f}, {2 * hx, .44f, .036f}, .14f, blue, coat);
            for (float x = -hx + .4f; x < hx; x += 1.016f)
                for (float k : {-.1f, .1f}) a.add(tinted(geom_ops::make_box({.007f, .085f, kGirder / 2 - .04f}, blue, runway), a.frame * at(x, y + k, mid), coat), at(x, y + k, mid));
            float top = bottom + kGirder;
            r.box({0, y, top + .012f}, {2 * hx, .15f, .024f}, steel);
            r.box({0, y, top + .055f}, {2 * hx, .022f, .075f}, steel);
            r.box({0, y, top + .1f}, {2 * hx, .075f, .035f}, polished, .008f);
            for (float x = -hx + .2f; x < hx; x += .75f)
                for (float k : {-.095f, .095f}) {
                    r.box({x, y + k, top + .034f}, {.09f, .07f, .025f}, steel, .004f);
                    bolts->add(at(x, y + k * 1.12f, top + .045f));
                }
            // Wheel stops with rubber buffers.
            for (float e : {-1.f, 1.f}) {
                Vec3 c{e * (hx - .2f), y, top + .45f};
                r.box(c, {.05f, .4f, .72f}, yellow);
                r.box(c + X * (e * .13f) - Z * .1f, {.24f, .03f, .5f}, yellow);
                r.pipe(c - X * (e * .02f) + Z * .12f, c - X * (e * .19f) + Z * .12f, .085f, black, 18);
                r.in(Mat4::translation(c + X * (e * .027f)) * turn(e * kHalfPi)).hazard(.4f, .72f, black);
            }
            // Maintenance walkway outside each girder.
            float in = s * (kGauge + .24f), out = s * (hy + .18f);
            grating({-hx + .1f, std::min(in, out), top - .03f}, {hx - .1f, std::max(in, out), top - .03f}, runway, zinc);
            r.box({0, out, top - .1f}, {2 * hx - .2f, .05f, .14f}, zinc);
            for (int i = 0; i <= 2 * bays; i++) {
                float x = -hx + .8f + i * pitch / 2;
                r.box({x, (in + out) / 2, top - .1f}, {.06f, .72f, .09f}, zinc);
                r.bar({x, s * (kGauge + .04f), top - .6f}, {x, out, top - .14f}, .05f, .05f, zinc);
            }
            g.railing({{-hx + .1f, out, top - .03f}, {hx - .1f, out, top - .03f}}, yellow, true, 1.55f);
            for (float e : {-1.f, 1.f}) g.railing({{e * (hx - .1f), in, top - .03f}, {e * (hx - .1f), out, top - .03f}}, yellow);
        }
        // Insulated conductor bars feed the bridge along the far runway.
        auto c = group("Conductor bars", cables);
        for (int k = 0; k < 4; k++) c.box({0, -kGauge + .16f, mid - .22f + .13f * k}, {2 * hx - .8f, .03f, .045f}, k ? black : red);
        for (float x = -hx + .8f; x < hx; x += 1.6f) c.box({x, -kGauge + .08f, mid - .02f}, {.04f, .16f, .6f}, motor);
        auto l = group("Runway ladder", rails, at(-hx + .1f, kGauge + .52f, 0) * turn(-kHalfPi) * at(0, -.18f, 0));
        l.ladder(.02f, kRail - .1f, yellow);
        auto f = group("Floodlights", cables);
        for (int s : {-1, 1})
            for (int i = 0; i <= bays; i += 2) {
                Vec3 p{post(i) + .24f, s * (kGauge - .1f), 7.3f};
                f.pipe(p - X * .06f, p + X * .22f, .02f, zinc);
                auto lamp = f.in(Mat4::translation(p + X * .3f) * Mat4::rotation_x(s * -.7f));
                lamp.box({}, {.34f, .3f, .09f}, motor, .015f);
                lamp.box({0, 0, -.047f}, {.29f, .25f, .006f}, lens);
                for (int k = -3; k <= 3; k++) lamp.box({k * .045f, 0, .06f}, {.008f, .26f, .05f}, motor);
            }
    }
    Mesh tinted(Mesh m, const Mat4& world, const Tint& t) const { return stain(std::move(m), world, t); }

    void overhead() {
        Mat4 home = at(bridge, 0, 0);
        auto a = group("Box girders and end trucks", girders, home);
        auto b = group("Bridge running gear", girders, home);
        auto g = group("Bridge guardrail", rails, home);
        Tint coat = paint(safety);
        float rail = kRail + .12f, low = rail + .38f, deep = 1.02f, wide = .44f, top = low + deep, gauge = 1.12f;
        for (float s : {-1.f, 1.f}) {
            // Webs are cut back at the bearings, so the soffit rises toward each end truck.
            this->coat(a, {s * gauge, 0, low + deep / 2}, {wide, 10.6f, deep}, .075f, enamel, coat);
            for (float e : {-1.f, 1.f}) {
                Mesh nose = plate_box({wide, 1.26f, deep}, {6, 17, 14}, enamel, girders);
                for (auto& p : nose.positions) {
                    float t = saturate(e * p.y / 1.26f + .5f);
                    if (p.z < deep / 2 - .001f) p.z = lerpf(p.z, deep / 2 - (deep / 2 - p.z) * .56f, t);
                }
                geom_ops::compute_normals(nose);
                Mat4 xf = a.frame * at(s * gauge, e * 5.93f, low + deep / 2);
                geom_ops::append_mesh(*a.mesh, stain(nose, xf, coat), xf);
            }
            for (float z : {low + .01f, top - .01f}) this->coat(a, {s * gauge, 0, z}, {wide + .1f, z > low + .1f ? 13.f : 10.6f, .024f}, .09f, enamel, coat);
            for (float y = -5.1f; y < 5.2f; y += 1.7f)
                for (float k : {-1.f, 1.f}) b.box({s * gauge + k * (wide / 2 + .004f), y, low + deep / 2}, {.007f, .012f, deep - .05f}, yellow);
            b.box({s * gauge, 0, top + .035f}, {.055f, 12.6f, .07f}, steel);
            b.box({s * gauge, 0, top + .074f}, {.06f, 12.6f, .012f}, polished);
            // End trucks ride on flanged wheels.
            float y = s * kGauge;
            this->coat(a, {0, y, rail + .42f}, {4.1f, .4f, .44f}, .075f, enamel, coat);
            for (float e : {-1.f, 1.f}) {
                float x = e * 1.62f;
                b.pipe({x, y - .07f, rail + .27f}, {x, y + .07f, rail + .27f}, .27f, polished, 40);
                for (float k : {-1.f, 1.f}) {
                    b.pipe({x, y + k * .07f, rail + .27f}, {x, y + k * .1f, rail + .27f}, .315f, steel, 40);
                    b.pipe({x, y + k * .19f, rail + .27f}, {x, y + k * .28f, rail + .27f}, .13f, motor, 22);
                }
                b.box({e * 2.07f, y, rail + .42f}, {.05f, .44f, .5f}, yellow);
                b.in(at(e * 2.097f, y, rail + .42f) * turn(e * kHalfPi)).hazard(.44f, .5f, black);
                b.pipe({e * 2.09f, y, rail + .42f}, {e * 2.27f, y, rail + .42f}, .085f, black, 18);
            }
            // Bridge travel motors at both ends of the cross shaft.
            b.pipe({-1.62f, y - s * .28f, rail + .27f}, {-1.62f, y - s * .5f, rail + .27f}, .16f, motor, 24);
            b.pipe({-1.62f, y - s * .5f, rail + .27f}, {-1.62f, y - s * .95f, rail + .27f}, .13f, motor, 24);
            for (int k = 0; k < 14; k++) {
                Vec3 d = polar(k * kTwoPi / 14);
                b.box({-1.62f + d.x * .135f, y - s * .72f, rail + .27f + d.y * .135f}, {.02f, .36f, .02f}, motor);
            }
        }
        auto sign = group("Rated load lettering", girders, home);
        for (float s : {-1.f, 1.f})
            sign.in(at(s * (gauge + wide / 2 + .009f), 1.6f, low + .24f) * turn(s * kHalfPi)).letter("SWL 25 TON", .52f, black);

        // Service platform and festoon on the drive side.
        float edge = -(gauge + wide / 2), out = edge - .85f, floor = top - .04f;
        grating({bridge + out, -6.1f, floor}, {bridge + edge, 6.1f, floor}, girders, zinc);
        b.box({out, 0, floor - .08f}, {.05f, 12.2f, .14f}, yellow);
        for (float y = -6.f; y < 6.1f; y += 1.5f) {
            b.box({(out + edge) / 2, y, floor - .07f}, {.85f, .06f, .08f}, yellow);
            b.bar({edge, y, floor - .75f}, {out, y, floor - .1f}, .05f, .05f, yellow);
        }
        g.railing({{edge, -6.1f, floor}, {out, -6.1f, floor}, {out, 6.1f, floor}, {edge, 6.1f, floor}}, yellow);
        b.box({-1.75f, 3.6f, floor + .62f}, {.42f, 1.5f, 1.2f}, motor, .015f);
        b.box({-1.75f, -3.9f, floor + .5f}, {.42f, 1.f, .95f}, motor, .015f);
        for (float y : {3.23f, 3.97f}) b.box({-1.535f, y, floor + .62f}, {.012f, .68f, 1.1f}, motor, .004f);
        auto loops = group("Festoon track", cables, home);
        float line = out - .12f, height = floor + .72f;
        loops.box({line, 0, height}, {.05f, 12.f, .06f}, zinc);
        for (float y = -6.f; y < 6.1f; y += 1.5f) loops.box({line + .06f, y, height}, {.14f, .05f, .05f}, zinc);
        CurveSet sag;
        sag.name = "Festoon cable";
        sag.type = CurveSet::CurveType::RoundBSpline;
        sag.material = black;
        sag.part = cables;
        constexpr int drops = 11;
        for (int i = 0; i < drops; i++) {
            float y0 = lerpf(-5.9f, crab, float(i) / drops), y1 = lerpf(-5.9f, crab, float(i + 1) / drops);
            for (float k : {-.018f, .018f}) {
                std::vector<Vec3> pts;
                for (int j = 0; j <= 10; j++) {
                    float t = j / 10.f, u = 2 * t - 1;
                    pts.push_back({bridge + line + k, lerpf(y0, y1, t), height - .06f - .85f * std::sqrt(std::max(0.f, 1 - u * u * u * u))});
                }
                sag.add_strand(pts, std::vector<float>(pts.size(), .014f));
            }
            loops.box({line, y1, height - .06f}, {.05f, .09f, .06f}, black);
        }
        asset.curves.push_back(std::move(sag));
        hoist(home * at(0, crab, top + .08f));
        cabin(home * at(gauge + .15f, 4.35f, low - .06f));
    }

    void hoist(const Mat4& home) {
        auto a = group("Trolley frame", trolley, home);
        for (float s : {-1.f, 1.f}) {
            a.box({s * 1.12f, 0, .3f}, {.22f, 2.5f, .26f}, yellow, .01f);
            a.box({0, s * .85f, .3f}, {2.24f, .18f, .24f}, yellow, .01f);
            for (float v : {-.9f, .9f}) {
                a.pipe({s * 1.12f - .06f, v, .16f}, {s * 1.12f + .06f, v, .16f}, .16f, polished, 30);
                a.pipe({s * 1.12f - .13f, v, .16f}, {s * 1.12f + .13f, v, .16f}, .07f, motor, 16);
            }
            a.box({s * .92f, 0, .62f}, {.05f, .8f, .5f}, yellow);
        }
        // Grooved hoist drum between the gearbox and pillow block.
        a.pipe({-.9f, 0, .68f}, {.9f, 0, .68f}, .27f, steel, 36);
        for (int i = 0; i < 42; i++) {
            float x = -.72f + i * .035f;
            if (std::abs(x) > .12f) a.pipe({x - .011f, 0, .68f}, {x + .011f, 0, .68f}, .289f, rope, 28);
        }
        for (float s : {-.86f, .86f}) a.pipe({s - .015f, 0, .68f}, {s + .015f, 0, .68f}, .37f, yellow, 36);
        a.box({.98f, -.35f, .72f}, {.26f, 1.25f, .66f}, motor, .04f);
        a.box({.98f, -.35f, 1.06f}, {.3f, 1.3f, .03f}, motor);
        a.pipe({.85f, -.72f, .74f}, {.12f, -.72f, .74f}, .22f, motor, 30);
        a.pipe({.12f, -.72f, .74f}, {.02f, -.72f, .74f}, .24f, black, 30);
        for (int k = 0; k < 18; k++) {
            Vec3 d = polar(k * kTwoPi / 18);
            a.box({.48f, -.72f + .23f * d.x, .74f + .23f * d.y}, {.6f, .018f, .018f}, motor);
        }
        a.box({-.35f, -.72f, .72f}, {.3f, .34f, .46f}, red, .02f);
        // Sheet hood on hoops, open to the drum along both sides.
        for (float x : {-.7f, .7f})
            for (float v : {-.55f, .5f}) a.box({x, v, .85f}, {.04f, .04f, 1.f}, yellow);
        Mesh hood = geom_ops::make_corrugated_sheet(1.9f, 1.55f, .012f, .19f, .003f, 80, 3, enamel, trolley);
        a.in(at(0, 0, 1.38f) * Mat4::rotation_x(.08f)).add(hood);
        a.box({0, .62f, .5f}, {1.7f, .5f, .02f}, zinc);
        a.pipe({-.8f, 1.1f, .42f}, {-.8f, 1.1f, .75f}, .05f, red, 16);

        auto block = group("Hook block", hook, home);
        float drop = -4.1f;
        for (float x : {-.52f, -.2f, .2f, .52f})
            for (float s : {-1.f, 1.f}) block.pipe({x, s * .25f, .6f}, {x * .42f, s * .24f, drop + .14f}, .011f, rope, 6);
        for (float x : {-.29f, .29f}) {
            block.box({x, 0, drop}, {.035f, .56f, .86f}, yellow, .012f);
            block.in(at(x * 1.07f, 0, drop) * turn(x > 0 ? kHalfPi : -kHalfPi)).hazard(.56f, .86f, black);
        }
        for (float x : {-.2f, -.07f, .07f, .2f}) block.pipe({x - .035f, 0, drop + .1f}, {x + .035f, 0, drop + .1f}, .255f, steel, 32);
        block.pipe({-.36f, 0, drop + .1f}, {.36f, 0, drop + .1f}, .05f, motor, 16);
        block.box({0, 0, drop - .34f}, {.62f, .26f, .16f}, motor, .02f);
        block.pipe({0, 0, drop - .42f}, {0, 0, drop - .62f}, .07f, black, 20);
        // Forged shank hook, thickest at the saddle.
        std::vector<Vec2> oval;
        for (int i = 0; i < 18; i++) {
            Vec3 d = polar(kTwoPi * i / 18);
            oval.push_back({.062f * d.x, .078f * d.y});
        }
        std::vector<SweepKnot> bend{{{0, 0, drop - .56f}, {.8f, .7f}}, {{0, .02f, drop - .7f}, {.85f, .8f}}};
        for (int i = 0; i <= 10; i++) {
            float t = i / 10.f, ang = 1.25f - t * 4.35f;
            float body = .75f + .45f * std::sin(kPi * std::min(1.f, .25f + t * .8f));
            bend.push_back({{0, .17f * std::cos(ang), drop - .98f + .17f * std::sin(ang)}, Vec2(body * (1 - .55f * t * t * t))});
        }
        SweepOptions o;
        o.up = X;
        o.steps_per_span = 3;
        o.cap_ends = true;
        o.material = black;
        o.part = hook;
        block.add(geom_ops::sweep_profile(oval, bend, o));

        // A two-leg chain sling carries one girder clear of the stacks.
        Vec3 saddle{0, 0, drop - 1.12f};
        float load = drop - 3.05f;
        block.pipe(saddle + Z * .08f, saddle - Z * .16f, .025f, steel, 12);
        for (float s : {-1.f, 1.f}) {
            Vec3 a0 = saddle - Z * .14f, a1{s * 1.9f, 0, load + .24f};
            int links = int(length(a1 - a0) / .085f);
            auto leg = block.along(a0, a1);
            for (int i = 0; i < links; i++) {
                float x = (i + .5f) / links * length(a1 - a0) - length(a1 - a0) / 2;
                auto l = leg.in(at(x, 0, 0) * Mat4::rotation_x(i % 2 ? kHalfPi : 0));
                for (float k : {-.019f, .019f}) l.pipe({-.05f, k, 0}, {.05f, k, 0}, .0085f, red, 6);
                for (float k : {-.05f, .05f}) l.pipe({k, -.022f, 0}, {k, .022f, 0}, .0085f, red, 6);
            }
            for (float v : {-.165f, .165f}) block.box({s * 1.9f, v, load}, {.09f, .02f, .5f}, steel);
            for (float v : {-.24f, .24f}) block.box({s * 1.9f, 0, load + v}, {.09f, .34f, .022f}, steel);
        }
        beams[0]->add(home * at(0, 0, load - .21f) * Mat4::scale({.62f, 1, 1}), toned(1.05f));
    }

    void cabin(const Mat4& home) {
        auto a = group("Cab frame", cab, home);
        auto g = group("Cab glazing", glass, home);
        float w = 1.7f, d = 2.1f, h = 2.05f;
        a.box({0, 0, -.04f}, {w + .2f, d + .2f, .07f}, yellow, .012f);
        a.box({0, 0, -h}, {w, d, .07f}, yellow, .01f);
        for (float u : {-1.f, 1.f})
            for (float v : {-1.f, 1.f}) a.box({u * (w / 2 - .035f), v * (d / 2 - .035f), -h / 2}, {.07f, .07f, h}, yellow, .008f);
        // Solid back wall with a door. Glass slopes in below the front sill.
        a.box({0, d / 2 - .03f, -h / 2}, {w, .04f, h}, ivory);
        a.box({.2f, d / 2 + .002f, -h / 2 - .05f}, {.7f, .03f, 1.85f}, yellow, .006f);
        a.box({.2f, d / 2 + .02f, -.72f}, {.5f, .012f, .6f}, dark);
        a.box({-.05f, d / 2 + .035f, -1.12f}, {.03f, .05f, .16f}, zinc);
        for (float u : {-1.f, 1.f}) {
            a.box({u * (w / 2 - .02f), 0, -h + .35f}, {.035f, d - .1f, .62f}, yellow);
            for (float z : {-h + .68f, -.12f}) a.box({u * (w / 2 - .03f), 0, z}, {.06f, d, .06f}, yellow);
            a.box({u * (w / 2 - .03f), .15f, -h * .42f}, {.05f, .045f, 1.25f}, yellow);
            g.box({u * (w / 2 - .028f), 0, -.75f}, {.008f, d - .14f, 1.2f}, pane);
        }
        for (float z : {-h + .4f, -.12f}) a.box({0, -d / 2 + .03f, z}, {w, .06f, .06f}, yellow);
        a.box({0, -d / 2 + .03f, -h / 2}, {.045f, .05f, h}, yellow);
        g.box({0, -d / 2 + .028f, -h / 2 + .12f}, {w - .14f, .008f, h - .4f}, pane);
        // Seat and joystick consoles.
        a.box({0, .1f, -h + .45f}, {.5f, .5f, .14f}, black, .04f);
        a.box({0, .37f, -h + .85f}, {.48f, .12f, .75f}, black, .04f);
        a.box({0, .1f, -h + .2f}, {.2f, .2f, .4f}, motor);
        for (float u : {-.42f, .42f}) {
            a.box({u, -.05f, -h + .55f}, {.18f, .6f, .18f}, motor, .02f);
            a.pipe({u, -.15f, -h + .64f}, {u, -.18f, -h + .82f}, .014f, black);
        }
        for (float u : {-.6f, .6f}) a.box({u, 0, .1f}, {.12f, 1.6f, .24f}, yellow);
        // Cab lamps and a hung platform at the door.
        for (float u : {-.6f, .6f}) {
            auto l = a.in(at(u, -d / 2 - .1f, -h + .02f) * Mat4::rotation_x(.5f));
            l.pipe({0, 0, 0}, {0, -.09f, 0}, .1f, black, 20);
            l.pipe({0, -.09f, 0}, {0, -.095f, 0}, .085f, lens, 20);
        }
        Vec3 o = home.transform_point({0, 0, 0});
        grating({o.x - .8f, o.y + d / 2 + .02f, o.z - h}, {o.x + .8f, o.y + d / 2 + .68f, o.z - h}, cab, zinc);
        auto r = group("Cab platform rail", rails, home);
        float e = d / 2 + .68f;
        r.railing({{-.8f, d / 2, -h}, {-.8f, e, -h}, {.8f, e, -h}, {.8f, d / 2, -h}}, yellow);
        for (float u : {-.8f, .8f}) r.box({u, e, -h / 2 + .1f}, {.05f, .05f, h}, yellow);
    }

    std::array<InstanceGroup*, 4> beams{};
    std::array<InstanceGroup*, 3> plates{};
    InstanceGroup* skids = nullptr;
    InstanceGroup* bars = nullptr;
    InstanceGroup* tubes = nullptr;

    // Hot-rolled skin: blue-grey scale survives in sheltered patches between bloom.
    Tint rolled(int kind, float half) const {
        return [this, kind, half](Vec3 p, Vec3 n) {
            Vec3 q = p + Vec3{11.f * kind, 3, 0};
            float patch = fbm(q * Vec3{.8f, 2.2f, 2.2f}, 4), fine = fbm(q * 9, 3);
            float bloom = saturate(.25f + .75f * wear + 1.5f * patch + .5f * fine - (kind % 2 ? .1f : .42f));
            Vec4 scale = grey({.092f, .092f, .096f}, .12f), rust = grey({.2f, .088f, .036f}, .21f);
            Vec4 c = mix(scale, gain(rust, 1 + .55f * fine), bloom);
            if (n.z > .5f) c = mix(c, grey({.23f, .115f, .055f}, .24f), .35f * wear);
            // Saw-cut ends and heat numbers sprayed in the mill's color.
            Vec4 tag = kind == 0 ? safety : kind == 1 ? grey({.04f, .19f, .33f}, .3f) : kind == 2 ? grey({.55f, .54f, .5f}, .54f) : rust;
            if (std::abs(n.x) > .9f) return mix(tag, c, .25f + .4f * saturate(fine + .4f));
            float spray = smoothstep(.34f, .2f, std::abs(half - std::abs(p.x)) + .16f * fine);
            return mix(c, tag, p.x > 0 ? .8f * spray : 0);
        };
    }

    void catalogue() {
        // Four section sizes, 9.6 m stock lengths, base at z = 0.
        constexpr std::array<std::array<float, 4>, 4> sizes{
            {{.42f, .3f, .014f, .022f}, {.5f, .2f, .011f, .017f}, {.31f, .31f, .012f, .019f}, {.36f, .18f, .01f, .015f}}};
        for (int k = 0; k < 4; k++) {
            auto [depth, width, web, flange] = sizes[k];
            Prototype p;
            p.name = "Rolled beam";
            Brush b{&p.meshes.emplace_back(), stockpile};
            Tint t = rolled(k, 4.8f);
            auto piece = [&](Vec3 c, Vec3 s, std::array<int, 3> cuts) {
                Mat4 xf = Mat4::translation(c);
                geom_ops::append_mesh(*b.mesh, stain(plate_box(s, cuts, stock, stockpile), xf, t), xf);
            };
            piece({0, 0, depth / 2}, {9.6f, web, depth - 2 * flange}, {90, 1, 5});
            for (float z : {flange / 2, depth - flange / 2}) piece({0, 0, z}, {9.6f, width, flange}, {90, 4, 1});
            beams[k] = &repeated(std::move(p));
        }
        for (int k = 0; k < 3; k++) {
            Prototype p;
            p.name = "Heavy plate";
            Mesh m = plate_box({5.8f, 2.3f, .04f}, {72, 30, 1}, stock, stockpile);
            Vec3 key{23.f * k, 5, 1};
            p.meshes.push_back(stain(std::move(m), {}, [&](Vec3 q, Vec3 n) {
                float tide = fbm((q + key) * .9f, 4), fine = fbm((q + key) * 7, 3);
                Vec4 c = mix(grey({.1f, .1f, .104f}, .13f), gain(grey({.215f, .1f, .044f}, .22f), 1 + .5f * fine),
                             saturate(.2f + .7f * wear + 1.5f * tide - .16f * k));
                float ring = std::exp(-std::pow((tide - .08f) / .035f, 2.f));
                if (n.z > .7f) c = mix(c, grey({.31f, .18f, .09f}, .3f), .45f * ring);
                bool stencil = n.z > .7f && std::abs(q.y - .8f) < .05f && std::abs(q.x - 1.9f) < .55f && fine > -.12f;
                return stencil ? grey({.5f, .49f, .45f}, .5f) : c;
            }));
            plates[k] = &repeated(std::move(p));
        }
        Prototype d;
        d.name = "Timber bearer";
        d.meshes.push_back(geom_ops::make_beveled_box({.06f, .5f, .055f}, .008f, sleeper, timber));
        skids = &repeated(std::move(d));
        Prototype r;
        r.name = "Round bar";
        r.meshes.push_back(stain(geom_ops::make_cylinder(.028f, .028f, 7.2f, 10, 24, stock, stockpile),
                                 Mat4::rotation_y(kHalfPi), rolled(3, 3.6f)));
        bars = &repeated(std::move(r));
        Prototype t;
        t.name = "Structural tube";
        t.meshes.push_back(stain(geom_ops::make_hollow_cylinder(.095f, .109f, 8.f, 28, 30, stock, stockpile),
                                 at(-4, 0, 0) * Mat4::rotation_y(kHalfPi), rolled(1, 4.f)));
        tubes = &repeated(std::move(t));
    }

    struct Pile {
        Vec2 center, half;
    };
    std::vector<Pile> piles;

    void bearers(Vec2 c, float halfX, float halfY, float z, Rng& r, int n = 4) {
        for (int i = 0; i < n; i++) {
            float x = c.x + halfX * (1.5f * i / (n - 1) - .75f) + r.range(-.07f, .07f), yaw = r.range(-.04f, .04f);
            skids->add(at(x, c.y, z + .055f) * turn(yaw) * Mat4::scale({1, halfY * 2.1f, 1}), toned(r.range(.7f, 1.25f)));
        }
    }
    void beamStack(Vec2 c, int kind, int across, int layers, Seed key) {
        constexpr std::array<float, 4> depth{.42f, .5f, .31f, .36f}, width{.3f, .2f, .31f, .18f};
        Rng r(key);
        float step = width[kind] + .035f, halfY = across * step / 2;
        piles.push_back({c, {4.9f, halfY + .1f}});
        for (int l = 0; l < layers; l++) {
            float z = .012f + l * (depth[kind] + .11f);
            bearers(c, 4.8f, halfY, z, r);
            int n = across - (l + 1 == layers ? 1 + r.range_int(0, 1) : 0);
            for (int i = 0; i < n; i++) {
                float y = c.y - halfY + (i + .5f) * step, dx = r.range(-.18f, .18f), yaw = r.range(-.003f, .003f);
                float flip = r.chance(.5f) ? kPi : 0;
                beams[kind]->add(at(c.x + dx, y, z + .11f) * turn(yaw + flip), toned(r.range(.78f, 1.22f)));
            }
        }
    }
    void yardStock() {
        beamStack({-7.1f, 4.35f}, 0, 6, 3, seed.child("stack", 0));
        beamStack({-7.4f, 1.6f}, 1, 7, 2, seed.child("stack", 1));
        beamStack({-6.6f, -4.3f}, 2, 7, 3, seed.child("stack", 2));
        beamStack({7.2f, -4.6f}, 3, 8, 3, seed.child("stack", 3));
        Rng r(seed.child("plates"));
        for (int g = 0; g < 2; g++) {
            Vec2 c{g ? 9.f : 5.9f, g ? .1f : 3.9f};
            Mat4 lay = g ? turn(kHalfPi) : Mat4{};
            piles.push_back({c, g ? Vec2{1.25f, 3.f} : Vec2{3.f, 1.25f}});
            for (int i = 0; i < 4; i++) {
                float s = -2.1f + 1.4f * i;
                skids->add(at(c.x, c.y, .06f) * lay * at(s, 0, 0) * Mat4::scale({1.4f, 2.3f, 1}), toned(r.range(.7f, 1.2f)));
            }
            int count = g ? 7 : 12;
            for (int i = 0; i < count; i++) {
                float dx = r.normal(0, .06f), dy = r.normal(0, .045f), yaw = r.normal(0, .009f);
                plates[r.range_int(0, 2)]->add(at(c.x + dx, c.y + dy, .137f + .042f * i) * lay * turn(yaw + (r.chance(.5f) ? kPi : 0.f)), toned(r.range(.75f, 1.2f)));
            }
        }
        // Tubes nest in chocks. Bars are bundled with banding wire.
        Vec2 c{-6.8f, -1.35f};
        piles.push_back({c, {4.1f, .75f}});
        bearers(c, 3.8f, .72f, .012f, r);
        for (int l = 0; l < 5; l++)
            for (int i = 0; i < 6 - l; i++) {
                float dx = r.range(-.12f, .12f), spin = r.range(0, kTwoPi);
                tubes->add(at(c.x + dx, c.y + (i - (5 - l) * .5f) * .222f, .231f + l * .19f) * Mat4::rotation_x(spin) * at(-4, 0, 0) * Mat4::rotation_y(kHalfPi), toned(r.range(.75f, 1.2f)));
            }
        auto ch = group("Chocks and wire", timber);
        for (float x : {-2.7f, 0.f, 2.7f})
            for (float s : {-1.f, 1.f}) ch.box({c.x + x, c.y + s * .76f, .19f}, {.12f, .16f, .16f}, sleeper, .01f);
        Vec2 b{6.2f, 1.5f};
        piles.push_back({b, {3.7f, .45f}});
        bearers(b, 3.4f, .42f, .012f, r, 3);
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < 34; i++) {
                float rad = .165f * std::sqrt((i + .5f) / 34), ang = i * 2.39996f;
                float dx = r.normal(0, .05f);
                Vec3 q = polar(ang, rad);
                bars->add(at(b.x - 3.6f + dx, b.y + (k ? .24f : -.22f) + q.x, .305f + q.y) * Mat4::rotation_y(kHalfPi), toned(r.range(.7f, 1.25f)));
            }
        for (int k = 0; k < 2; k++)
            for (float x : {-2.2f, 0.f, 2.2f})
                for (int i = 0; i < 16; i++) {
                    Vec3 p = polar(i * kTwoPi / 16, .2f), q = polar((i + 1) * kTwoPi / 16, .2f);
                    float y = b.y + (k ? .24f : -.22f);
                    ch.pipe({b.x + x, y + p.x, .305f + p.y}, {b.x + x, y + q.x, .305f + q.y}, .005f, steel, 6);
                }
        // Loose sleepers wait beside the plate stack.
        for (int i = 0; i < 11; i++) {
            int l = i / 4;
            float dx = r.range(-.05f, .05f), yaw = r.range(-.06f, .06f);
            skids->add(at(2.2f + (i % 4) * .19f + .08f * l + dx, 4.4f, .055f + l * .115f) * turn(yaw) * Mat4::scale({1.3f, 1.6f, 1}), toned(r.range(.7f, 1.3f)));
        }
        piles.push_back({{2.5f, 4.4f}, {.5f, .9f}});
    }

    void ground() {
        Vec2 lo{-hx - 1.6f, -hy - 1.6f}, hi{hx + 1.6f, hy + 1.9f};
        std::array<Vec4, 14> oil;
        for (size_t i = 0; i < oil.size(); i++) {
            Rng r(seed.child("oil", i));
            float u = r.range(-hx, hx), v = r.range(-2.4f, 3), s = r.range(.15f, .6f);
            oil[i] = {u, v, s, r.uniform()};
        }
        surface("Stockyard slab", slab, paving, lo, hi, .1f, [&](Vec2 p, Vec4& c, float& wet) {
            Vec3 q{p.x, p.y, 0};
            float broad = fbm(q * .33f, 4), fine = fbm(q * 4.1f, 3);
            Vec2 cell{std::floor(p.x / 4.6f), std::floor((p.y + 2.3f) / 4.6f)};
            float tone = value_noise({cell.x * 3.1f, cell.y * 5.7f, 4}) - .5f;
            c = gain(grey({.215f, .203f, .178f}, .235f), 1 + .3f * broad + .2f * fine + .3f * tone);
            float jx = std::abs(p.x / 4.6f - std::round(p.x / 4.6f)) * 4.6f;
            float jy = std::abs((p.y + 2.3f) / 4.6f - std::round((p.y + 2.3f) / 4.6f)) * 4.6f;
            float joint = smoothstep(.07f, .02f, std::min(jx, jy));
            // Iron-rich drip lines spread out from under every stack.
            float rust = 0;
            for (auto& s : piles) {
                float d = std::max(std::abs(p.x - s.center.x) - s.half.x, std::abs(p.y - s.center.y) - s.half.y);
                rust = std::max(rust, smoothstep(.95f, -.05f, d + .85f * broad + .35f * fine));
            }
            c = mix(c, grey({.19f, .096f, .045f}, .2f), saturate((.35f + .5f * wear) * rust * (1 + fine)));
            // Truck lane through the middle of the bay.
            for (float t : {-.55f, 1.35f}) {
                float w = std::abs(p.y - t - .16f * std::sin(p.x * .42f)) + .12f * fine;
                c = gain(c, 1 - .42f * wear * smoothstep(.3f, .08f, w));
            }
            for (auto& o : oil) {
                float d = length(p - Vec2{o.x, o.y}) / o.z + .8f * fine;
                c = mix(c, grey({.036f, .032f, .027f}, .05f), .8f * wear * smoothstep(1.1f, .3f, d));
            }
            c = gain(c, 1 - .45f * joint);
            float d = verge(p, lo, hi, 1.4f), soil = smoothstep(1.7f, .4f, d);
            c = margin(c, p, d);
            wet = .35f * env.moisture * smoothstep(.1f, .4f, -broad);
            return feather(d) - .006f * joint * (1 - soil) + .01f * soil * fine;
        });
        aggregate(gravel);
        sprouts(grass);
        for (int i = 0; i < 6500; i++) {
            Rng r(seed.child("chip", i));
            float u = r.range(lo.x, hi.x), v = r.range(lo.y, hi.y), size = .008f + .035f * std::pow(r.uniform(), 3.f);
            float d = verge({u, v}, lo, hi, 1.4f);
            if (d < 0 || !r.chance(d < 1.2f ? .95f : .08f)) continue;
            stone(r, {u, v, .01f}, size, .85f);
        }
        for (int i = 0; i < 420; i++) {
            Rng r(seed.child("weed_site", i));
            float t = r.uniform() * 2 - 1, size = r.range(.35f, 1.05f), k = r.chance(.5f) ? 1.f : -1.f, off = r.range(0, .9f);
            Vec3 p = i % 3 ? Vec3{t * hx, k * (hy + .55f + off), 0} : Vec3{k * (hx + .5f + off), t * hy, 0};
            // A few seedlings take hold round the piers, clear of traffic.
            if (i % 7 == 0) p = {post(r.range_int(0, bays)) + (t > 0 ? .64f : -.64f), k * (kGauge + .5f * off), 0};
            if (r.chance(.45f + 1.2f * gradient_noise(p * .7f))) weed(r, p, size);
        }
        grade(lo - Vec2(.4f), hi + Vec2(.4f), -.05f, 10, 5.2f);
    }

    void build() {
        Prototype p;
        p.name = "Hex bolt";
        Brush b{&p.meshes.emplace_back(), columns};
        b.drum(.019f, .019f, 0, .005f, steel, 10);
        b.drum(.015f, .014f, .005f, .02f, steel, 6);
        bolts = &repeated(std::move(p));
        catalogue();
        supports();
        track();
        overhead();
        yardStock();
        ground();
        deliver(318000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "steel_mill_gantry_bay";
    out.category = "structure.industrial";
    CraneYard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("steel_mill_gantry_bay", "structure.industrial",
                    "Outdoor steel stockyard with a double girder overhead crane, H-column runway and rolled stock",
                    generate)
