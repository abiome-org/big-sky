#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float crease = .82f; // Cosine of the largest angle shaded as a continuous curve.

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Mat4 yaw(float a) { return Mat4::rotation_z(a); }

template <class F> Mesh patch(int nx, int ny, MaterialId mat, PartId part, F point) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = float(i) / nx, v = float(j) / ny;
            m.positions.push_back(point(u, v));
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// Revolve an (r, z) section about +Z, listed so that the solid lies on its left.
// Faceted sections keep flat sides, with the listed radius measured to the corners.
Mesh lathe(const std::vector<Vec2>& rz, int sides, MaterialId mat, PartId part, bool faceted = false) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    float apothem = faceted ? std::cos(kPi / sides) : 1;
    auto unit = [](Vec2 v) { return v / std::max(length(v), 1e-9f); };
    auto facing = [&](size_t i) {
        Vec2 d = rz[i + 1] - rz[i];
        return unit({d.y, -d.x * apothem});
    };
    int cols = faceted ? 2 * sides : sides + 1;
    float arc = 0;
    for (size_t i = 0; i + 1 < rz.size(); ++i) {
        Vec2 n = facing(i), lo = n, hi = n;
        if (i > 0 && dot(facing(i - 1), n) > crease) lo = unit(facing(i - 1) + n);
        if (i + 2 < rz.size() && dot(facing(i + 1), n) > crease) hi = unit(facing(i + 1) + n);
        uint32_t base = m.positions.size();
        float next = arc + length(rz[i + 1] - rz[i]);
        for (int c = 0; c < cols; ++c) {
            int step = faceted ? (c + 1) / 2 : c;
            float a = kTwoPi * (step % sides) / sides;
            float na = faceted ? kTwoPi * (c / 2 + .5f) / sides : a;
            Vec3 dir{std::cos(a), std::sin(a), 0}, out{std::cos(na), std::sin(na), 0};
            for (int k : {0, 1}) {
                Vec2 p = rz[i + k], q = k ? hi : lo;
                m.positions.push_back(dir * p.x + Z * p.y);
                m.normals.push_back(out * q.x + Z * q.y);
                m.uvs.push_back({kTwoPi * step / sides, k ? next : arc});
            }
            if (c + 1 == cols || (faceted && c % 2)) continue;
            uint32_t v = base + 2 * c;
            if (rz[i].x > 0) m.indices.insert(m.indices.end(), {v, v + 2, v + 3});
            if (rz[i + 1].x > 0) m.indices.insert(m.indices.end(), {v, v + 3, v + 1});
        }
        arc = next;
    }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// Raise a star-shaped, counterclockwise XY section along +Z, with eased end arrises.
Mesh extrude(const std::vector<Vec2>& p, float depth, float ease, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    size_t n = p.size();
    auto unit = [](Vec2 v) { return v / std::max(length(v), 1e-9f); };
    auto edge = [&](size_t i) {
        Vec2 d = p[(i + 1) % n] - p[i % n];
        return unit({d.y, -d.x});
    };
    std::vector<Vec2> q(n);
    Vec2 middle;
    for (size_t i = 0; i < n; ++i) {
        Vec2 a = edge(i + n - 1), b = edge(i);
        q[i] = p[i] - (a + b) * (ease / std::max(.3f, 1 + dot(a, b)));
        middle += p[i] / float(n);
    }
    auto band = [&](const std::vector<Vec2>& lower, float z0, const std::vector<Vec2>& upper, float z1, float tilt) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t base = m.positions.size();
            size_t j = (i + 1) % n;
            Vec2 e = edge(i), a = edge(i + n - 1), b = edge(i + 1);
            Vec2 n0 = dot(a, e) > crease ? unit(a + e) : e, n1 = dot(b, e) > crease ? unit(b + e) : e;
            for (auto [v, z, d] : {std::tuple{lower[i], z0, n0}, {lower[j], z0, n1}, {upper[j], z1, n1}, {upper[i], z1, n0}}) {
                m.positions.push_back({v.x, v.y, z});
                m.normals.push_back(normalize(Vec3{d.x, d.y, tilt}));
                m.uvs.push_back({v.x + v.y, z});
            }
            m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
    };
    if (ease > 0) band(q, 0, p, ease, -1);
    band(p, ease, p, depth - ease, 0);
    if (ease > 0) band(p, depth - ease, q, depth, 1);
    for (int top : {0, 1}) {
        uint32_t base = m.positions.size();
        auto push = [&](Vec2 v) {
            m.positions.push_back({v.x, v.y, top ? depth : 0});
            m.normals.push_back(top ? Z : -Z);
            m.uvs.push_back(v);
        };
        push(middle);
        for (auto v : q) push(v);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t a = base + 1 + i, b = base + 1 + (i + 1) % n;
            if (!top) std::swap(a, b);
            m.indices.insert(m.indices.end(), {base, a, b});
        }
    }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// Bent bar of rectangular section, `wide` across the up vector and `deep` along it.
Mesh bar(const std::vector<Vec3>& path, float wide, float deep, Vec3 up, MaterialId mat, PartId part, int steps = 3) {
    std::vector<SweepKnot> knots;
    for (Vec3 p : path) knots.push_back({p, Vec2{1}});
    float w = wide / 2, d = deep / 2, e = .28f * std::min(w, d);
    const Vec2 section[] = {{-w + e, -d}, {w - e, -d}, {w, -d + e}, {w, d - e},
                            {w - e, d},   {-w + e, d}, {-w, d - e}, {-w, -d + e}};
    SweepOptions o;
    o.up = up;
    o.steps_per_span = steps;
    o.cap_ends = true;
    o.material = mat;
    o.part = part;
    return geom_ops::sweep_profile(section, knots, o);
}

struct Rect {
    float left, right, bottom, top;
};

std::vector<Rect> cut(const std::vector<Rect>& pieces, Rect hole) {
    std::vector<Rect> out;
    for (auto r : pieces) {
        float x0 = std::max(hole.left, r.left), x1 = std::min(hole.right, r.right);
        float z0 = std::max(hole.bottom, r.bottom), z1 = std::min(hole.top, r.top);
        if (x1 <= x0 || z1 <= z0) {
            out.push_back(r);
            continue;
        }
        if (x0 > r.left) out.push_back({r.left, x0, r.bottom, r.top});
        if (x1 < r.right) out.push_back({x1, r.right, r.bottom, r.top});
        if (z0 > r.bottom) out.push_back({x0, x1, r.bottom, z0});
        if (z1 < r.top) out.push_back({x0, x1, z1, r.top});
    }
    return out;
}

// Wall frames run along the wall, out into the yard and up. Boxes take full stock sizes.
struct Assembly {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Assembly local(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }

    void put(const Mesh& piece, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, piece, frame * xf, tint);
    }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        put(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float radius, MaterialId mat, int sides = 10) const {
        Basis f = Basis::from_normal(b - a);
        put(geom_ops::make_cylinder(radius, radius, length(b - a), sides, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void beam(Vec3 a, Vec3 b, float width, float depth, MaterialId mat, float bevel = .004f, float tint = 0,
              Vec3 up = Z) const {
        Vec3 axis = normalize(b - a), side = normalize(cross(up, axis));
        local(Mat4::from_basis(axis, side, cross(axis, side), (a + b) * .5f))
            .box({}, {length(b - a), width, depth}, mat, bevel, tint);
    }
    // ThinGlass already models both air boundaries, so each light is a single sheet.
    void pane(Vec3 p, float w, float h, float lean, MaterialId glass) const {
        Mesh sheet;
        sheet.default_material = glass;
        sheet.default_part = part;
        sheet.positions = {{-w / 2, 0, -h / 2}, {-w / 2, 0, h / 2}, {w / 2, 0, h / 2}, {w / 2, 0, -h / 2}};
        sheet.indices = {0, 1, 2, 0, 2, 3};
        put(sheet, Mat4::translation(p) * Mat4::rotation_x(lean));
    }
};

struct Workshop {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    Vec3 drift = Rng(seed.child("drift")).unit_sphere() * 29;
    struct Finish {
        float height, drip, wear;
    };
    std::vector<Finish> finishes{};

    MaterialId finish(B from, const char* name, Vec3 rgb, float nir, float rough, Vec3 stain) {
        PhysicalMaterial m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = stain;
        return asset.custom_materials.register_material(m);
    }

    // Mesh storage is reserved up front so that assemblies may be held across calls.
    Assembly group(const char* name, PartId part, const Mat4& xf = {}) {
        Mesh& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }

    // Prototype i always feeds instance group i.
    uint32_t stock(const char* name, Mesh mesh, Finish f = {1, .3f, .2f}) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(mesh));
        return stock(std::move(p), f);
    }
    uint32_t stock(Prototype p, Finish f = {1, 0, 0}) {
        uint32_t id = asset.add_prototype(std::move(p));
        asset.instances.emplace_back().prototype_index = id;
        finishes.push_back(f);
        return id;
    }
    void place(uint32_t id, const Mat4& xf, Vec3 tint = Vec3(1), float moisture = 0, MaterialId mat = 0) {
        InstanceState s;
        s.tint_scale = tint;
        s.moisture = moisture;
        s.material_override = mat;
        asset.instances[id].add(xf, s);
    }

    uint32_t clast(Seed key, MaterialId mat, PartId part, int subdivisions) {
        RockOptions o;
        o.subdivisions = subdivisions;
        o.material = mat;
        o.part = part;
        o.fracture_strength = .42f;
        Mesh m = geom_ops::make_displaced_rock(key, Vec3(1), o);
        if (subdivisions > 2) {
            // Two joint sets and a bedding plane break the larger blocks into slabs and wedges.
            Rng r(key.child("joints"));
            float a = r.range(-.4f, .4f), b = r.range(-.35f, .35f), c = r.range(-.4f, .4f);
            Vec3 n1 = normalize(Vec3{1, a, b}), n2 = normalize(Vec3{c, .2f, 1});
            for (auto& p : m.positions) {
                float over = std::max({1.f, std::abs(dot(p, n1)) / .7f, std::abs(dot(p, n2)) / .55f, std::abs(p.y) / .74f});
                p *= 1.2f / over + .03f * fbm(p * 4 + drift, 3);
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
        }
        return stock("Broken rock", std::move(m), {.5f, .1f, .1f});
    }

    // Blades bow outward from a shared crown. `straw` is the cured fraction.
    uint32_t tuft(Seed key, PartId part, int blades, float crown, float height, float straw) {
        Prototype p;
        p.name = "Grass";
        p.curves.resize(2);
        for (int k : {0, 1}) {
            p.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            p.curves[k].part = part;
        }
        Rng r(key);
        for (int i = 0; i < blades; ++i) {
            float angle = r.uniform() * kTwoPi, d = std::sqrt(r.uniform());
            Vec3 dir{std::cos(angle), std::sin(angle), 0}, root = dir * (d * crown) - Z * .012f;
            float h = height * r.range(.5f, 1.1f) * (1 - .25f * d), w = r.range(.0012f, .0031f);
            Vec3 bow = (dir * (.2f + .6f * d) + X * .12f) * h;
            int set = r.chance(straw);
            p.curves[set].add_strand({root, root + Z * (.5f * h) + bow * .16f, root + Z * (.82f * h) + bow * .55f,
                                      root + Z * ((1 - .45f * d * d) * h) + bow},
                                     {w, .9f * w, .6f * w, .0001f}, r.range(-1, .7f));
        }
        return stock(std::move(p));
    }

    // Straw share of the sward: cured by drought and by the cold half of the year.
    float cured() const {
        float summer = 1 - smoothstep(.12f, .5f, std::abs(env.season - .42f));
        return saturate(.75f - .55f * summer - .35f * (env.moisture - .25f));
    }

    void complete() {
        geom_ops::populate_surface_attrs(asset);
        // Repeated pieces are baked at their own origin. Give them the height and
        // runoff of their place in the structure instead.
        for (size_t i = 0; i < finishes.size(); ++i)
            for (auto& m : asset.prototypes[i].meshes)
                for (auto& a : m.attrs) {
                    a.height_above_ground = finishes[i].height;
                    a.drip_factor = finishes[i].drip;
                    a.wear = finishes[i].wear;
                    a.sky_exposure = std::max(a.sky_exposure, .5f);
                }
        std::erase_if(asset.instances, [](auto& g) { return g.transforms.empty(); });
        auto trim = [](auto&... v) { (v.shrink_to_fit(), ...); };
        for (auto& m : asset.meshes)
            trim(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts);
        for (auto& g : asset.instances) trim(g.transforms, g.states);
    }
};

struct Station : Workshop {
    float top;                 // Lightning rod tip above grade.
    float cx = 2.7f;           // Tower axis. The keeper's cottage extends towards -X.
    float foot = .62f, masonry = top - 6.3f, deck = masonry + .62f;
    static constexpr float unit = .225f, course = .075f;
    static constexpr float left = -8.05f, right = -1.75f, half = 2.475f, bed = .45f, wall = 36 * course;
    static constexpr float pitch = .92f, eaves = .34f, plate = bed + wall;

    PartId base = asset.register_part("Granite plinth and steps", "building.foundation");
    PartId shaft = asset.register_part("Whitewashed shaft", "building.wall");
    PartId iron = asset.register_part("Cast-iron gallery", "structure.railing");
    PartId lantern = asset.register_part("Lantern room", "structure.lantern");
    PartId optic = asset.register_part("Fresnel lens", "structure.optics");
    PartId cupola = asset.register_part("Cupola and lightning rod", "building.roof");
    PartId brick = asset.register_part("Keeper's cottage brickwork", "building.wall");
    PartId joint = asset.register_part("Lime pointing", "building.mortar");
    PartId joinery = asset.register_part("Painted joinery", "building.window_frame");
    PartId lights = asset.register_part("Window glass", "building.glass");
    PartId rooms = asset.register_part("Interior", "building.interior");
    PartId slates = asset.register_part("Slate roof", "building.roof");
    PartId stack = asset.register_part("Chimney", "building.chimney");
    PartId ledges = asset.register_part("Jointed bedrock", "terrain.rock");
    PartId path = asset.register_part("Flagstone path", "ground.path");
    PartId turf = asset.register_part("Headland grass", "vegetation.grass");

    MaterialId lime = finish(B::LimeMortar, "tower_limewash", {.63f, .61f, .55f}, .66f, .84f, {.33f, .27f, .19f});
    MaterialId red = finish(B::LimeMortar, "daymark_red", {.15f, .017f, .013f}, .33f, .74f, {.13f, .055f, .042f});
    MaterialId black = finish(B::DarkPaintedWood, "gallery_enamel", {.021f, .022f, .023f}, .034f, .42f, {.13f, .046f, .017f});
    MaterialId roofing = finish(B::DarkPaintedWood, "cupola_red", {.165f, .018f, .013f}, .35f, .42f, {.17f, .06f, .03f});
    MaterialId brass = finish(B::GalvanizedSteel, "lens_brass", {.52f, .31f, .085f}, .55f, .28f, {.13f, .10f, .05f});
    MaterialId copper = finish(B::GalvanizedSteel, "bonding_cable", {.15f, .22f, .17f}, .24f, .62f, {.11f, .17f, .13f});
    MaterialId white = finish(B::DarkPaintedWood, "linseed_white", {.64f, .62f, .55f}, .66f, .55f, {.24f, .19f, .12f});
    MaterialId clay = finish(B::WeatheredRedBrick, "keeper_brick", {.205f, .066f, .040f}, .25f, .83f, {.06f, .045f, .035f});
    MaterialId burnt = finish(B::WeatheredRedBrick, "clinker_header", {.105f, .043f, .031f}, .16f, .72f, {.06f, .045f, .03f});
    MaterialId pale = finish(B::WeatheredRedBrick, "salmon_brick", {.28f, .118f, .07f}, .32f, .9f, {.12f, .09f, .06f});
    MaterialId mortar = finish(B::LimeMortar, "cottage_mortar", {.25f, .22f, .175f}, .30f, .9f, {.09f, .075f, .055f});
    MaterialId slate = finish(B::SierraGranite, "welsh_slate", {.072f, .077f, .086f}, .105f, .62f, {.10f, .098f, .07f});
    MaterialId linen = finish(B::DarkInterior, "holland_blind", {.36f, .32f, .23f}, .5f, .95f, {.2f, .17f, .12f});
    MaterialId rock = finish(B::SierraGranite, "headland_granite", {.215f, .19f, .165f}, .25f, .78f, {.09f, .085f, .06f});
    MaterialId dressed = [&] {
        auto m = asset.custom_materials.get(granite);
        m.name = "dressed_granite";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.reflectance = Spectrum12::from_rgb_and_nir({.24f, .225f, .2f}, .27f);
        return asset.custom_materials.register_material(m);
    }();
    MaterialId prism = [&] {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "crown_glass_prism";
        m.reflectance = Spectrum12::from_rgb_and_nir({.13f, .17f, .15f}, .12f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.56f, .68f, .61f}, .5f);
        m.roughness = .03f;
        m.ior = 1.72f;
        return asset.custom_materials.register_material(m);
    }();
    static constexpr MaterialId glass = mat_id(B::ArchitecturalGlass), dark = mat_id(B::DarkInterior);
    static constexpr MaterialId granite = mat_id(B::SierraGranite);

    float radius(float z) const {
        float t = saturate((z - foot) / (masonry - foot));
        return 2.02f + 1.13f * std::pow(1 - t, 1.3f);
    }

    // Pillowed facing stone centred on +X. Its arrises return to the bedding plane.
    Mesh facing(float r0, float r1, float h, float half_angle, MaterialId mat, PartId part, float relief) const {
        float a = half_angle - .006f / r0, ease = .017f;
        const float us[] = {-a, -a + ease / r0, -.4f * a, .4f * a, a - ease / r0, a};
        const float vs[] = {.005f, .005f + ease, h - ease - .005f, h - .005f};
        return patch(5, 3, mat, part, [&](float u, float v) {
            int i = int(std::lround(5 * u)), j = int(std::lround(3 * v));
            bool rim = i == 0 || i == 5 || j == 0 || j == 3;
            float r = lerpf(r0, r1, vs[j] / h) - (rim ? relief : 0);
            return Vec3{r * std::cos(us[i]), r * std::sin(us[i]), vs[j]};
        });
    }

    // Rust weeps from each console foot, and red chalk washes off the daymark. The runs
    // stay on their own plumb lines from course to course.
    Mesh weeping(float r0, float r1, float z, float h, float lo, float hi, float source, Vec3 stain, float strength) const {
        float w = hi - lo;
        int nx = std::max(3, int(w * r0 / .032f));
        Mesh m = patch(nx, 9, lime, shaft, [&](float u, float v) {
            bool rim = u == 0 || u == 1 || v == 0 || v == 1;
            auto ease = [](float x, int n, float size) {
                float gap = .005f / size, arris = .022f / size;
                return x == 0 ? gap : x == 1 ? 1 - gap : lerpf(arris, 1 - arris, (x * n - 1) / (n - 2));
            };
            float t = lo + w * ease(u, nx, w * r0), q = lerpf(r0, r1, v) - (rim ? .015f : 0);
            return Vec3{q * std::cos(t), q * std::sin(t), z + h * ease(v, 9, h)};
        });
        for (Vec3 p : m.positions) {
            float t = std::atan2(p.y, p.x), below = std::max(0.f, source - p.z), along = t * r0;
            float foot = std::abs(std::remainder(t - kPi / 16, kTwoPi / 16)) * r0;
            float thread = smoothstep(.05f, .42f, gradient_noise({std::cos(t) * r0 * 7, std::sin(t) * r0 * 7, .31f * p.z}));
            float reach = .75f + 1.1f * value_noise({along * 3, 4, 9});
            float run = (1.2f * std::exp(-foot * foot / .007f) + .55f * thread) * std::exp(-below / reach);
            float t0 = saturate(strength * run);
            Vec3 c = lerp({.63f, .61f, .55f}, stain, t0);
            m.vertex_albedo.push_back({c, lerpf(.66f, .3f, t0)});
        }
        return m;
    }

    struct Opening {
        float angle, width, low, high;
    };

    void tower() {
        auto a = group("Tower shell", shaft, at(cx, 0, 0));
        auto wash = group("Stained facing", shaft, at(cx, 0, 0));
        int rows = int(std::round((masonry - foot) / .355f));
        float h = (masonry - foot) / rows;
        auto level = [&](int j) { return foot + h * j; };
        std::vector<Opening> holes{{kHalfPi, 1.12f, level(0), level(6)}};
        for (int j : {13, 25, 37})
            if (j + 4 < rows) holes.push_back({kHalfPi, .72f, level(j), level(j + 4)});
        for (int j : {8, 20, 32})
            if (j + 4 < rows) holes.push_back({-.62f * kPi, .72f, level(j), level(j + 4)});
        int low = int(.44f * rows), high = int(.70f * rows);
        for (int j = 0; j < rows; ++j) {
            Rng r(seed.child("course", j));
            float z = level(j), r0 = radius(z), r1 = radius(z + h);
            bool band = j >= low && j < high;
            bool runoff = j >= rows - 8 || (j >= low - 3 && j < low);
            MaterialId paint = band ? red : lime;
            int count = int(std::round(kTwoPi * r0 / .58f));
            float half_angle = kPi / count, spin = r.uniform() * kTwoPi;
            uint32_t id = stock("Facing stone", facing(r0, r1, h, half_angle, paint, shaft, .015f),
                                {1.2f, .42f, .32f * wear});
            auto cleared = [&](float lo, float hi, auto&& emit) {
                // Clip an angular interval against the openings in this course.
                std::vector<Rect> spans{{lo, hi, 0, 1}};
                for (auto w : holes)
                    if (z + h > w.low + .02f && z < w.high - .02f) {
                        float d = std::asin(.5f * w.width / r0);
                        for (float wrap : {-kTwoPi, 0.f, kTwoPi, 2 * kTwoPi})
                            spans = cut(spans, {w.angle + wrap - d, w.angle + wrap + d, 0, 1});
                    }
                for (auto s : spans) emit(s.left, s.right);
            };
            for (int i = 0; i < count; ++i) {
                float mid = spin + 2 * half_angle * i;
                float tone = r.range(.93f, 1.05f), proud = r.range(-.004f, .006f), warm = r.range(.97f, 1.02f);
                Vec3 tint{tone * warm, tone, tone / warm};
                cleared(mid - half_angle, mid + half_angle, [&](float lo, float hi) {
                    if (hi - lo < .05f) return;
                    if (runoff) {
                        bool rust = j >= high;
                        wash.put(weeping(r0, r1, z, h, lo, hi, rust ? masonry - .4f : level(low), rust ? Vec3{.21f, .098f, .042f} : Vec3{.36f, .15f, .12f},
                                         (rust ? 1.5f : 1.1f) * wear), {}, 1.6f * (tone - 1));
                        return;
                    }
                    if (hi - lo > 1.99f * half_angle) {
                        place(id, at(cx, 0, z) * yaw(mid) * at(proud, 0, 0), tint);
                        return;
                    }
                    a.put(facing(r0, r1, h, .5f * (hi - lo), paint, shaft, .015f),
                          at(0, 0, z) * yaw(.5f * (lo + hi)), tone - 1);
                });
            }
            cleared(spin, spin + kTwoPi, [&](float lo, float hi) {
                int n = std::max(1, int((hi - lo) / .14f));
                a.put(patch(n, 1, paint, shaft, [&](float u, float v) {
                    float t = lerpf(lo, hi, u), q = lerpf(r0, r1, v) - .013f;
                    return Vec3{q * std::cos(t), q * std::sin(t), z + h * v};
                }));
            });
        }
        for (size_t i = 0; i < holes.size(); ++i) {
            auto w = holes[i];
            float r = radius(w.low), slope = (radius(w.high) - r) / (w.high - w.low);
            Mat4 frame;
            frame.m[6] = slope; // Shear outward position with height to follow the batter.
            auto b = a.local(yaw(w.angle - kHalfPi) * at(0, r * std::cos(std::asin(.5f * w.width / r)), w.low) * frame);
            if (i) loophole(b, w.width, w.high - w.low);
            else door(b, w.width, w.high - w.low);
        }
        a.as(rooms).put(lathe({{radius(foot) - .62f, foot}, {1.4f, masonry}}, 24, dark, rooms));

        // Battered plinth of quarry-faced granite.
        auto p = group("Tower plinth", base, at(cx, 0, 0));
        p.put(lathe({{3.62f, -.8f}, {3.44f, foot - .13f}}, 72, mat_id(B::LimeMortar), base));
        p.put(lathe({{3.42f, foot - .14f}, {3.53f, foot - .13f}, {3.55f, foot - .10f}, {3.55f, foot - .03f},
                     {3.52f, foot}, {2.9f, foot + .03f}}, 96, granite, base));
        for (int j = 0; j < 4; ++j) {
            float z = -.80f + j * .3225f;
            uint32_t id = stock("Plinth block", facing(3.65f - .042f * j, 3.61f - .042f * j, .3225f, kPi / 26, granite, base, .035f),
                                {.12f + .3f * j, .5f, .5f * wear});
            for (int i = 0; i < 26; ++i) {
                Rng r(seed.child("plinth", j * 40 + i));
                float tone = r.range(.72f, 1.12f);
                place(id, at(cx, 0, z) * yaw((i + .5f * (j % 2)) * kPi / 13) * at(r.range(-.012f, .02f), 0, 0), Vec3(tone));
            }
        }
        for (int i = 0; i < 3; ++i) {
            float rise = foot * (3 - i) / 3, run = 3.15f + .34f * (i + 1);
            p.box({0, .5f * (3.0f + run), .5f * rise - .3f}, {1.9f + .34f * i, run - 3.0f, rise + .6f}, granite, .014f, .12f * i - .1f);
        }
    }

    void surround(Assembly a, float w, float h, float depth) {
        auto s = a.as(base);
        for (float side : {-1.f, 1.f})
            s.box({side * (w / 2 + .035f), -.12f, h / 2}, {.19f, depth, h}, dressed, .012f, .05f * side);
        s.box({0, -.115f, h + .02f}, {w + .42f, depth + .02f, .26f}, dressed, .014f, -.08f);
        s.box({0, -.09f, -.02f}, {w + .36f, depth + .09f, .15f}, dressed, .014f, .1f);
    }

    void loophole(Assembly a, float w, float h) {
        surround(a, w, h, .46f);
        auto f = a.as(joinery).local(at(0, -.17f, h / 2 - .01f));
        float ow = w - .12f, oh = h - .12f;
        for (float s : {-1.f, 1.f}) {
            f.box({s * (ow / 2 - .03f), 0, 0}, {.065f, .07f, oh}, white, .004f);
            f.box({0, 0, s * (oh / 2 - .03f)}, {ow, .07f, .065f}, white, .004f);
        }
        f.box({0, 0, 0}, {.03f, .045f, oh - .08f}, white, .003f);
        for (int k = 1; k < 4; ++k) f.box({0, 0, oh * (k / 4.f - .5f)}, {ow - .08f, .045f, k == 2 ? .045f : .026f}, white, .003f);
        for (int k = 0; k < 8; ++k)
            f.as(lights).pane({(k % 2 - .5f) * (ow / 2 - .03f), -.01f, (k / 2 - 1.5f) * oh / 4}, ow / 2 - .03f, oh / 4,
                              .007f * std::sin(7.f * k + h), glass);
        a.as(rooms).box({0, -.38f, h / 2}, {w + .2f, .02f, h + .2f}, dark);
    }

    void door(Assembly a, float w, float h) {
        surround(a, w, h, .52f);
        auto d = a.as(joinery).local(at(0, -.2f, .055f));
        float leaf = h - .2f;
        for (int i = 0; i < 6; ++i)
            d.box({(i - 2.5f) * .158f, 0, leaf / 2}, {.155f, .06f, leaf}, red, .006f, .16f * std::sin(9.f * i));
        for (float z : {.32f, leaf - .34f}) {
            d.box({-.09f, .036f, z}, {.76f, .012f, .058f}, black, .003f);
            for (int i = 0; i < 5; ++i) d.rod({-.4f + .155f * i, .04f, z}, {-.4f + .155f * i, .052f, z}, .013f, black, 8);
        }
        d.rod({.34f, .03f, 1.02f}, {.34f, .09f, 1.02f}, .012f, brass);
        d.put(geom_ops::make_beveled_box({.028f, .012f, .1f}, .008f, brass, joinery), at(.34f, .09f, 1.02f));
        d.box({.34f, .032f, 1.02f}, {.075f, .01f, .24f}, brass, .003f);
        a.as(rooms).box({0, -.3f, h / 2}, {w + .15f, .02f, h + .1f}, dark);
    }

    // Four rails on turned stanchions, carried by bracketed deck plates.
    void gallery() {
        auto a = group("Gallery", iron, at(cx, 0, 0));
        float r = radius(masonry);
        a.as(shaft).put(lathe({{r - .02f, masonry - .02f}, {r + .06f, masonry}, {r + .06f, masonry + .12f},
                               {r + .13f, masonry + .16f}, {r + .19f, masonry + .29f}, {r + .33f, masonry + .43f},
                               {r + .38f, masonry + .45f}, {r + .38f, masonry + .56f}, {r - .1f, masonry + .56f}},
                              96, lime, shaft));
        a.put(lathe({{r + .2f, deck - .06f}, {2.99f, deck - .06f}, {3.03f, deck - .035f}, {3.03f, deck + .02f},
                     {3.f, deck + .045f}, {1.4f, deck + .05f}}, 96, black, iron));
        Mesh bracket;
        bracket.default_material = black;
        bracket.default_part = iron;
        auto add = [&](const Mesh& m) { geom_ops::append_mesh(bracket, m); };
        add(bar({{.03f, 0, -1.02f}, {.10f, 0, -.72f}, {.30f, 0, -.40f}, {.60f, 0, -.19f}, {.92f, 0, -.1f}}, .055f, .06f, -X, black, iron));
        add(bar({{.03f, 0, -1.05f}, {.03f, 0, -.1f}}, .075f, .05f, X, black, iron, 1));
        add(bar({{0, 0, -.085f}, {.93f, 0, -.085f}}, .075f, .05f, Z, black, iron, 1));
        std::vector<Vec3> ring;
        for (int i = 0; i <= 12; ++i) ring.push_back({.205f + .115f * std::cos(i * kTwoPi / 12.001f), 0, -.245f + .115f * std::sin(i * kTwoPi / 12.001f)});
        add(bar(ring, .035f, .026f, Y, black, iron, 2));
        geom_ops::append_mesh(bracket, geom_ops::make_cylinder(.045f, .014f, .12f, 12, 1, black, iron),
                              at(.93f, 0, -.22f));
        uint32_t console = stock("Gallery console", bracket, {2, .4f, .5f * wear});
        Mesh post = lathe({{.0f, 0}, {.055f, 0}, {.055f, .05f}, {.03f, .08f}, {.022f, .14f}, {.022f, .52f}, {.034f, .55f},
                           {.034f, .59f}, {.02f, .63f}, {.02f, 1.02f}, {.036f, 1.05f}, {.026f, 1.08f}, {.046f, 1.115f},
                           {.053f, 1.15f}, {.043f, 1.19f}, {0, 1.215f}}, 12, black, iron);
        uint32_t stanchion = stock("Stanchion", post, {2, .3f, .45f * wear});
        uint32_t spindle = stock("Baluster", geom_ops::make_cylinder(.0085f, .0085f, .95f, 6, 1, black, iron, false),
                                 {2, .3f, .5f * wear});
        constexpr int bays = 16;
        for (int i = 0; i < bays; ++i) {
            Mat4 turn = at(cx, 0, deck + .045f) * yaw((i + .5f) * kTwoPi / bays);
            place(console, turn * at(r + .03f, 0, -.02f));
            Rng q(seed.child("stanchion", i));
            place(stanchion, turn * at(2.92f, 0, 0) * Mat4::rotation_y(q.range(-.012f, .012f)));
            for (int k = 1; k < 9; ++k) {
                if (q.chance(.07f * env.wind_damage)) continue;
                place(spindle, turn * yaw(k * kTwoPi / bays / 9) * at(2.92f, 0, .06f) * Mat4::rotation_y(q.range(-.008f, .008f)));
            }
        }
        for (auto [z, t] : {std::pair{.09f, .013f}, {.56f, .013f}, {1.035f, .021f}}) hoop(a, 2.92f, deck + .045f + z, t, black);
        // Copper bonding cable from the finial to the bedrock, stapled down the shaft.
        std::vector<Vec3> run{{2.99f, 0, deck + .05f}, {3.05f, 0, deck - .1f}, {2.55f, 0, deck - .4f}, {r + .42f, 0, masonry + .3f},
                              {r + .05f, 0, masonry - .3f}};
        for (float z = masonry - 2; z > .7f; z -= 1.9f) run.push_back({radius(z) + .035f, 0, z});
        run.push_back({3.6f, 0, .5f});
        run.push_back({3.75f, 0, -.2f});
        a.local(yaw(.36f)).put(bar(run, .02f, .02f, Y, copper, iron, 2));
    }

    void hoop(Assembly a, float r, float z, float thick, MaterialId mat, int sides = 96) const {
        std::vector<Vec2> ring;
        for (int i = 0; i <= 8; ++i) {
            float t = (i - 2) * kTwoPi / 8;
            ring.push_back({r + thick * std::cos(t), z + thick * std::sin(t)});
        }
        a.put(lathe(ring, sides, mat, a.part));
    }

    void light() {
        float z0 = deck + .05f, sill = z0 + .95f, head = sill + 2.05f, r = 1.56f;
        constexpr int sides = 12;
        auto a = group("Lantern", lantern, at(cx, 0, 0));
        a.put(lathe({{r + .05f, z0}, {r + .05f, z0 + .09f}, {r, z0 + .12f}, {r, sill - .1f}, {r + .09f, sill - .06f},
                     {r + .09f, sill}, {r - .14f, sill + .015f}}, sides, black, lantern, true));
        a.as(rooms).put(lathe({{r - .1f, z0 + .1f}, {0, z0 + .1f}}, 24, dark, rooms));
        for (int i = 0; i < sides; ++i) {
            float t0 = i * kTwoPi / sides, t1 = (i + 1) * kTwoPi / sides;
            Vec3 d0{std::cos(t0), std::sin(t0), 0}, d1{std::cos(t1), std::sin(t1), 0};
            float q = r - .035f;
            a.beam(d0 * q + Z * sill, d0 * q + Z * head, .045f, .07f, black, .004f, 0, cross(Z, d0));
            for (int k = 0; k <= 3; ++k) {
                float z = lerpf(sill + .02f, head - .02f, k / 3.f);
                a.beam(d0 * q + Z * z, d1 * q + Z * z, .055f, k % 3 ? .026f : .06f, black, .003f);
            }
            float apothem = q * std::cos(kPi / sides), side = 2 * q * std::sin(kPi / sides);
            auto bay = a.as(lights).local(yaw((i + .5f) * kTwoPi / sides - kHalfPi) * at(0, apothem, 0));
            for (int k = 0; k < 3; ++k) {
                Rng g(seed.child("storm_pane", i * 3 + k));
                bay.pane({0, 0, lerpf(sill, head, (k + .5f) / 3)}, side, (head - sill) / 3, g.range(-.006f, .006f), glass);
            }
            auto panel = a.local(yaw((i + .5f) * kTwoPi / sides - kHalfPi) * at(0, r * std::cos(kPi / sides), 0));
            panel.box({0, .008f, z0 + .47f}, {.52f, .024f, .56f}, black, .009f);
            for (float x : {-.36f, .36f})
                for (int k = 0; k < 5; ++k) panel.rod({x, 0, z0 + .2f + .14f * k}, {x, .014f, z0 + .2f + .14f * k}, .013f, black, 7);
        }
        hoop(a, r + .16f, sill + .5f, .013f, black, 48);

        // Fixed first-order optic: a dioptric belt between two stacks of catadioptric rings.
        float mid = .5f * (sill + head) - .03f;
        auto lens = a.as(optic).local(at(0, 0, mid));
        auto girth = [](float z) { return .74f - .52f * z * z; };
        std::vector<Vec2> belt;
        for (int i = 0; i <= 10; ++i) {
            float z = lerpf(-.2f, .2f, i / 10.f);
            belt.push_back({girth(z) + .07f * (1 - 25 * z * z), z});
        }
        lens.put(lathe(belt, 64, prism, optic));
        for (int s : {-1, 1})
            for (int k = 0; k < 7; ++k) {
                float z = .22f + .085f * k, r0 = girth(z), r1 = girth(z + .075f);
                std::vector<Vec2> ring{{r0 - .055f, s * z}, {r0 + .012f, s * (z + .012f)}, {r1 - .06f, s * (z + .075f)}};
                if (s < 0) std::reverse(ring.begin(), ring.end());
                lens.put(lathe(ring, 64, prism, optic));
            }
        for (int i = 0; i < 8; ++i) {
            std::vector<Vec3> rib;
            for (int k = -4; k <= 4; ++k) {
                float z = .2f * k;
                rib.push_back({girth(z) + .035f, 0, z});
            }
            lens.local(yaw((i + .3f) * kTwoPi / 8)).put(bar(rib, .02f, .02f, X, brass, optic, 2));
        }
        for (float z : {-.81f, -.21f, .21f, .81f}) hoop(lens, girth(z) + .025f, z, .017f, brass, 48);
        lens.put(lathe({{.42f, -.97f}, {.44f, -.93f}, {.44f, -.84f}, {0, -.82f}}, 32, brass, optic));
        lens.put(lathe({{.24f, z0 + .1f - mid}, {.2f, z0 + .3f - mid}, {.15f, z0 + .4f - mid}, {.15f, -1.1f}, {.36f, -.96f}}, 24, black, optic));
        lens.put(lathe({{.06f, -.8f}, {.06f, -.16f}, {.09f, -.12f}, {.09f, .1f}, {.03f, .16f}, {0, .17f}}, 16, linen, optic));

        // Bell-cast cupola with standing hips, gutter, ventilator ball and rod.
        auto c = a.as(cupola);
        float z = head;
        std::vector<Vec2> section{{r - .1f, z - .03f}, {r + .2f, z - .03f}, {r + .24f, z + .01f}, {r + .24f, z + .1f}, {r + .19f, z + .13f}};
        std::vector<Vec3> hip;
        for (int i = 0; i <= 9; ++i) {
            float t = i / 9.f, q = lerpf(r + .17f, .22f, t) - .16f * std::sin(kPi * t);
            section.push_back({q, z + .14f + 1.27f * std::pow(t, .93f)});
            hip.push_back({q + .008f, 0, section.back().y + .012f});
        }
        c.put(lathe(section, sides, roofing, cupola, true));
        for (int i = 0; i < sides; ++i) c.local(yaw(i * kTwoPi / sides)).put(bar(hip, .032f, .035f, Z, roofing, cupola, 2));
        float cap = z + 1.4f;
        c.put(lathe({{.24f, cap - .02f}, {.26f, cap + .02f}, {.17f, cap + .07f}, {.13f, cap + .12f}, {.2f, cap + .17f},
                     {.255f, cap + .27f}, {.265f, cap + .35f}, {.235f, cap + .46f}, {.15f, cap + .55f}, {.06f, cap + .6f},
                     {.04f, cap + .66f}, {.022f, cap + .7f}, {.016f, top - .12f}, {.03f, top - .1f}, {0, top}}, 28, black, cupola));
    }

    // Common bond with full closers at alternating quoins. Every brick is one instance.
    void brickwork(Assembly a, Seed key, float span, float height, int parity, const std::vector<Rect>& holes, float rake) {
        auto ceiling = [&](float x) { return rake > 0 ? height + rake * (span / 2 - std::abs(x)) : height; };
        std::vector<Rect> backing{{-span / 2 + .02f, span / 2 - .02f, 0, height}};
        for (auto h : holes) backing = cut(backing, h);
        for (auto r : backing)
            a.as(joint).box({(r.left + r.right) / 2, -.122f, (r.bottom + r.top) / 2}, {r.right - r.left, .22f, r.top - r.bottom}, mortar);
        if (rake > 0) {
            float s = span / 2 - .02f;
            a.as(joint).put(extrude({{-s, 0}, {s, 0}, {0, rake * s}}, .22f, 0, mortar, joint),
                            at(0, -.012f, height) * Mat4::rotation_x(kHalfPi));
        }
        int rows = int(std::ceil(ceiling(0) / course));
        for (int j = 0; j < rows; ++j) {
            bool header = j % 6 == 5;
            float step = header ? unit / 2 : unit, z = j * course;
            float limit = span / 2 - ((j + parity) % 2 ? .1125f : 0);
            if (z > height) limit = std::min(limit, span / 2 - (z + course - height) / std::max(rake, .1f));
            float start = -span / 2 - (header ? step / 2 : (j % 2) * step / 2);
            for (int i = 0; start + i * step < limit; ++i) {
                std::vector<Rect> pieces{{std::max(-limit, start + i * step), std::min(limit, start + (i + 1) * step), z, z + course}};
                for (auto h : holes) pieces = cut(pieces, h);
                for (auto p : pieces) {
                    float w = p.right - p.left - .01f;
                    if (w < .035f || p.top - p.bottom < .05f) continue;
                    Rng r(key.child("brick", j).child(i));
                    float tone = r.range(.74f, 1.2f), out = r.range(-.0025f, .003f), tip = r.range(-.007f, .007f);
                    uint32_t kind = r.chance(header ? .3f : .1f) ? 1 : r.chance(.12f) ? 2 : 0;
                    float damp = .35f * std::exp(-2.6f * z) * (.5f + env.moisture);
                    place(bricks + kind, a.frame * at((p.left + p.right) / 2, -.05f + out, z + course / 2) * Mat4::rotation_y(tip) *
                                             Mat4::scale({w / .215f, 1, 1}), Vec3(tone), damp);
                }
            }
        }
    }
    uint32_t bricks = 0;

    void sash(Assembly a, Seed key, float w, float h) {
        auto s = a.as(base);
        s.box({0, .0f, -.05f}, {w + .2f, .29f, .1f}, dressed, .009f);
        s.box({0, -.045f, h + .1f}, {w + .3f, .13f, .2f}, dressed, .009f, -.1f);
        auto f = a.as(joinery);
        for (float k : {-1.f, 1.f}) f.box({k * (w / 2 - .035f), -.1f, h / 2}, {.075f, .14f, h}, white, .004f);
        f.box({0, -.1f, h - .035f}, {w, .14f, .075f}, white, .004f);
        f.box({0, -.09f, .03f}, {w, .16f, .06f}, white, .004f);
        float ow = w - .13f, oh = (h - .12f) / 2;
        for (int up : {0, 1}) {
            auto q = f.local(at(0, up ? -.085f : -.125f, .06f + oh * (up + .5f)));
            for (float k : {-1.f, 1.f}) {
                q.box({k * (ow / 2 - .022f), 0, 0}, {.045f, .04f, oh + .02f}, white, .003f);
                q.box({0, 0, k * (oh / 2 - .012f)}, {ow, .04f, .045f}, white, .003f);
            }
            for (int i : {-1, 1}) q.box({i * ow / 6, 0, 0}, {.02f, .03f, oh}, white, .003f);
            q.box({0, 0, 0}, {ow, .03f, .02f}, white, .003f);
            for (int i = 0; i < 6; ++i) {
                Rng r(key.child("light", up * 6 + i));
                q.as(lights).pane({(i % 3 - 1) * ow / 3, -.004f, (i / 3 - .5f) * oh / 2}, ow / 3, oh / 2, r.range(-.01f, .01f), glass);
            }
        }
        Rng r(key.child("blind"));
        float drop = h * r.range(.18f, .55f);
        auto in = a.as(rooms);
        in.box({0, -.2f, h - drop / 2}, {ow, .006f, drop}, linen);
        in.rod({-ow / 2, -.2f, h - drop}, {ow / 2, -.2f, h - drop}, .012f, white, 8);
        in.box({0, -.75f, h / 2}, {w + .7f, .02f, h + .6f}, dark);
        for (float k : {-1.f, 1.f}) in.box({k * (w / 2 + .33f), -.5f, h / 2}, {.02f, .5f, h + .6f}, dark);
        in.box({0, -.5f, -.2f}, {w + .7f, .5f, .02f}, dark);
        in.box({0, -.5f, h + .25f}, {w + .7f, .5f, .02f}, dark);
    }

    void louvre(Assembly a, float w, float h) {
        a.as(base).box({0, 0, -.05f}, {w + .2f, .29f, .1f}, dressed, .009f);
        a.as(base).box({0, -.045f, h + .1f}, {w + .3f, .13f, .2f}, dressed, .009f, -.1f);
        auto f = a.as(joinery);
        f.box({0, -.006f, h / 2}, {w, .01f, h}, dark);
        for (float k : {-1.f, 1.f}) f.box({k * (w / 2 - .035f), .01f, h / 2}, {.07f, .06f, h}, white, .004f);
        for (float z : {.035f, h - .035f}) f.box({0, .01f, z}, {w, .06f, .07f}, white, .004f);
        for (int i = 0; i < 9; ++i)
            f.local(at(0, .012f, .11f + i * (h - .2f) / 8.5f) * Mat4::rotation_x(-.7f)).box({}, {w - .13f, .07f, .01f}, white, .002f);
    }

    void cottage() {
        bricks = asset.prototypes.size();
        for (auto m : {clay, burnt, pale})
            stock("Hand-moulded brick", geom_ops::make_beveled_box({.1075f, .05f, .0325f}, .0045f, m, brick), {1.4f, .3f, .28f * wear});
        float mid = (left + right) / 2, len = right - left;
        auto a = group("Cottage carcass", brick);
        auto p = a.as(base);
        p.box({mid, 0, (bed - .8f) / 2}, {len + .1f, 2 * half + .1f, bed + .8f}, rock, .02f);
        p.box({mid, 0, bed - .04f}, {len + .16f, 2 * half + .16f, .09f}, granite, .012f);
        auto light = [&](float c, float w) { return Rect{c - w / 2, c + w / 2, 11 * course, 30 * course}; };
        std::vector<Rect> front{light(-1.96f, 4 * unit), light(1.96f, 4 * unit), {-.5f * 5 * unit, .5f * 5 * unit, 0, 30 * course}};
        std::vector<Rect> back{light(-1.8f, 4 * unit), light(1.35f, 4 * unit)}, end{light(-1.12f, 4 * unit), light(1.12f, 4 * unit)};
        struct Side {
            const char* name;
            Mat4 frame;
            float span;
            const std::vector<Rect>* holes;
            bool gable;
        };
        std::vector<Rect> attic = end;
        attic.push_back({-.34f, .34f, wall + 5 * course, wall + 17 * course});
        const std::vector<Rect> passage{{-1.1f, 1.1f, 0, 29 * course}};
        const Side sides[] = {{"front", at(mid, half, bed), len, &front, false},
                              {"rear", at(mid, -half, bed) * yaw(kPi), len, &back, false},
                              {"west", at(left, 0, bed) * yaw(kHalfPi), 2 * half, &attic, true},
                              {"tower_end", at(right, 0, bed) * yaw(-kHalfPi), 2 * half, &passage, true}};
        for (auto& s : sides) {
            auto w = a.local(s.frame);
            Seed key = seed.child(s.name);
            brickwork(w, key, s.span, wall, s.gable, *s.holes, s.gable ? pitch : 0);
            for (size_t i = 0; i < s.holes->size(); ++i) {
                auto h = (*s.holes)[i];
                if (s.holes == &passage) continue;
                auto f = w.local(at((h.left + h.right) / 2, 0, h.bottom));
                if (h.bottom > wall) louvre(f, h.right - h.left, h.top - h.bottom);
                else if (h.bottom > 0) sash(f, key.child("window", i), h.right - h.left, h.top - h.bottom);
                else entrance(f, h.right - h.left, h.top);
            }
        }
        for (float y : {-.55f, .55f})
            a.as(rooms).box({mid, y, bed + wall / 2}, {len - 1.6f, .1f, wall}, dark);
        // Low passage between the kitchen and the stair foot.
        float reach = cx - 2.6f, link = 1.12f, height = 2.2f;
        for (int s : {-1, 1})
            brickwork(a.local(at((right + reach) / 2, s * link, bed) * yaw(s < 0 ? kPi : 0)), seed.child("passage", s + 1),
                      reach - right, 29 * course, 0, {}, 0);
        p.box({(right + reach) / 2, 0, (bed - .8f) / 2}, {reach - right, 2 * link + .1f, bed + .8f}, rock, .02f);
        roof(a, left - .2f, right + .2f, half, plate, false);
        roof(a, right - .1f, reach, link, bed + height - .03f, true);
        chimney(a.as(stack));
    }

    void entrance(Assembly a, float w, float h) {
        auto s = a.as(base);
        s.box({0, -.045f, h + .1f}, {w + .3f, .13f, .2f}, granite, .009f, -.1f);
        for (int i = 0; i < 2; ++i) s.box({0, .24f + .3f * i, -.12f - .19f * i - .2f}, {w + .3f + .2f * i, .62f, .4f}, granite, .014f, .1f * i);
        auto f = a.as(joinery);
        for (float k : {-1.f, 1.f}) f.box({k * (w / 2 - .05f), -.1f, h / 2}, {.1f, .14f, h}, white, .004f);
        for (float z : {h - .05f, h - .42f}) f.box({0, -.1f, z}, {w - .2f, .14f, .09f}, white, .004f);
        for (int i = 0; i < 4; ++i) f.as(lights).pane({(i - 1.5f) * (w - .2f) / 4, -.11f, h - .235f}, (w - .2f) / 4, .3f, .004f * i, glass);
        for (int i = 1; i < 4; ++i) f.box({(i - 2) * (w - .2f) / 4, -.1f, h - .235f}, {.022f, .035f, .3f}, white, .002f);
        float leaf = h - .47f, dw = w - .2f;
        f.box({0, -.135f, leaf / 2}, {dw, .035f, leaf}, red, 0);
        for (float k : {-1.f, 0.f, 1.f}) f.box({k * (dw / 2 - .055f), -.112f, leaf / 2}, {.11f, .03f, leaf}, red, .005f);
        for (float z : {.11f, .85f, leaf - .07f}) f.box({0, -.111f, z}, {dw, .03f, z < .2f ? .22f : .13f}, red, .005f);
        f.rod({-dw / 2 + .06f, -.1f, .95f}, {-dw / 2 + .06f, -.04f, .95f}, .013f, brass);
        f.put(geom_ops::make_displaced_rock(Seed(7), Vec3(.03f), {.subdivisions = 2, .fracture_strength = 0, .ridge_strength = 0, .micro_roughness = 0, .flatten_bottom = 0, .material = brass, .part = joinery}),
              at(-dw / 2 + .06f, -.035f, .95f));
        a.as(rooms).box({0, -.6f, h / 2}, {w + .4f, .02f, h + .3f}, dark);
    }

    void roof(Assembly a, float x0, float x1, float span, float spring, bool lean) {
        float run = span + eaves, slope = std::atan(pitch), length_up = run / std::cos(slope);
        float eave = spring - eaves * pitch + .12f, len = x1 - x0;
        if (!shingle) {
            shingle = asset.prototypes.size();
            for (int i = 0; i < 4; ++i) {
                Rng r(seed.child("slate_blank", i));
                Mesh m = geom_ops::make_beveled_box({.127f, .21f, .0045f}, .002f, slate, slates);
                float skew = r.range(-.02f, .02f), chip = r.range(0, .02f);
                for (auto& p : m.positions) {
                    p.y += skew * p.x / .127f;
                    if (p.y < -.15f && p.x > .1f) p.y += chip;
                }
                stock("Roofing slate", m, {2, .3f, .22f * wear});
            }
        }
        auto w = a.as(joinery);
        for (int s : {-1, 1}) {
            Mat4 plane = at((x0 + x1) / 2, s * run, eave) * yaw(s > 0 ? 0 : kPi) * Mat4::rotation_x(-slope);
            // Local -Y runs uphill from the eave.
            auto d = a.as(slates).local(plane);
            d.box({0, -length_up / 2, -.03f}, {len - .03f, length_up, .04f}, mat_id(B::WeatheredTimber));
            int rows = int(length_up / .17f), cols = int(len / .259f);
            for (int j = 0; j < rows; ++j)
                for (int i = 0; i <= cols; ++i) {
                    Rng r(seed.child(lean ? "link_slate" : "slate", (s + 1) * 50000 + j * 200 + i));
                    if (r.chance(.012f * wear + .3f * env.wind_damage * env.wind_damage)) continue;
                    float u = -len / 2 + (i + (j % 2 ? .5f : 0)) * .259f, width = 1;
                    if (u < -len / 2 + .12f) { width = .5f; u = -len / 2 + .064f; }
                    if (u > len / 2 - .12f) { width = .5f; u = len / 2 - .064f; }
                    float tone = r.range(.66f, 1.35f), warm = r.range(.93f, 1.09f), slip = r.range(-.006f, .006f);
                    float tilt = r.range(-.014f, .014f), lift = r.range(0, .004f);
                    if (r.chance(.05f * wear)) tone *= 1.35f;
                    int kind = r.range_int(0, 3);
                    place(shingle + kind, plane * at(u, -j * .17f - .15f + slip, .013f + lift) * Mat4::rotation_x(.034f) *
                                              Mat4::rotation_z(tilt + kPi) * Mat4::scale({width, 1, 1}), Vec3{tone * warm, tone, tone / warm});
                }
            for (float x : {-len / 2, len / 2}) {
                if (lean && x > 0) continue;
                w.local(plane).box({x, -length_up / 2, -.1f}, {.045f, length_up + .02f, .21f}, white, .005f);
            }
            w.local(plane).box({0, .012f, -.06f}, {len, .035f, .13f}, white, .005f);
            auto g = w.local(at((x0 + x1) / 2, s * (run + .06f), eave - .06f));
            g.put(bar({{-len / 2, 0, 0}, {len / 2, 0, 0}}, .11f, .085f, Z, black, joinery, 1));
        }
        float ridge = eave + run * pitch;
        int caps = int(len / .3f);
        for (int i = 0; i < caps; ++i) {
            float x = lerpf(x0, x1, (i + .5f) / caps);
            for (int s : {-1, 1})
                a.as(slates).local(at(x, s * .06f, ridge + .012f - .03f) * Mat4::rotation_x(-s * slope))
                    .box({0, 0, .03f}, {len / caps - .006f, .17f, .02f}, clay, .005f, .3f * std::sin(5.f * i));
            a.as(slates).rod({x - len / caps / 2 + .004f, 0, ridge + .035f}, {x + len / caps / 2 - .004f, 0, ridge + .035f}, .026f, clay);
        }
        if (lean) return;
        // Half-round gutters drain through round downpipes at the seaward corners.
        for (int s : {-1, 1}) {
            float x = s > 0 ? left + .22f : right - .22f, y = s * (run + .06f), wy = s * (half + .07f);
            w.put(bar({{x, y, eave - .1f}, {x, y, eave - .2f}, {x, wy, eave - .52f}, {x, wy, eave - .75f}, {x, wy, .6f}, {x, wy + s * .02f, .3f}, {x, wy + s * .16f, .16f}},
                      .072f, .072f, X, black, joinery, 3));
            for (float z : {.9f, 2.1f}) w.box({x, wy, z}, {.13f, .1f, .035f}, black, .004f);
        }
    }
    uint32_t shingle = 0;

    void chimney(Assembly a) {
        float x = left + .62f, bottom = plate + .9f, cap = plate + half * pitch + 1.05f;
        a.box({x, 0, (bottom + cap) / 2}, {.66f, .88f, cap - bottom}, mortar);
        int rows = int((cap - bottom) / course);
        for (int j = 0; j < rows; ++j) {
            float z = cap - (j + .5f) * course, out = j < 3 ? .022f * (3 - j) : 0;
            float hx = .345f + out, hy = .455f + out;
            for (int s : {-1, 1}) {
                for (int i = 0; i < 4; ++i) {
                    Rng r(seed.child("stack", j * 16 + i + (s + 1) * 4));
                    bool side = i > 1;
                    float along = side ? hy - (j % 2 ? .1f : 0) : hx - (j % 2 ? 0 : .1f);
                    float u = ((i % 2) - .5f) * along;
                    Mat4 f = side ? at(x + s * (hx - .05f), u, z) * yaw(kHalfPi) : at(x + u, s * (hy - .05f), z);
                    place(bricks + (r.chance(.25f) ? 1 : 0), a.frame * f * Mat4::scale({(along - .01f) / .215f, 1, 1}), Vec3(r.range(.6f, 1.05f)));
                }
            }
        }
        a.box({x, 0, cap + .04f}, {.84f, 1.05f, .09f}, granite, .02f);
        for (float y : {-.21f, .21f}) {
            Rng r(seed.child("pot", y > 0));
            a.put(lathe({{.13f, cap + .08f}, {.15f, cap + .12f}, {.12f, cap + .16f}, {.105f, cap + .42f}, {.135f, cap + .45f},
                         {.135f, cap + .5f}, {.1f, cap + .5f}, {.09f, cap + .2f}}, 20, pale, stack), at(x, y, 0) * yaw(r.uniform()));
            a.put(lathe({{.1f, cap + .3f}, {0, cap + .3f}}, 12, dark, stack), at(x, y, 0));
        }
    }

    // Voronoi joint blocks with independent dips, broken away along open fissures.
    float bedrock(float x, float y) const {
        Vec3 p{x, y, 0};
        Vec2 q{(.88f * x + .47f * y) * .62f, (.88f * y - .47f * x) * 1.12f};
        q += Vec2{gradient_noise(p * .9f + drift), gradient_noise(p * .9f - drift)} * .22f;
        float f1 = 9, f2 = 9, level = 0;
        int cx0 = int(std::floor(q.x)), cy0 = int(std::floor(q.y));
        for (int j = cy0 - 1; j <= cy0 + 1; ++j)
            for (int i = cx0 - 1; i <= cx0 + 1; ++i) {
                Rng r(seed.child("joint_block", uint64_t((i + 200) * 1000 + j + 200)));
                Vec2 site{i + r.range(.12f, .88f), 0};
                site.y = j + r.range(.12f, .88f);
                Vec2 d = q - site;
                float dist = length(d), rise = r.range(-.34f, .34f), dip = r.range(-.06f, .3f), roll = r.range(-.16f, .16f);
                if (dist < f1) {
                    f2 = f1;
                    f1 = dist;
                    level = rise + dip * d.x + roll * d.y;
                } else f2 = std::min(f2, dist);
            }
        float ex = (x + .2f) / 13.2f, ey = (y + .9f) / 9.4f;
        float body = .50f * (1 - ex * ex - ey * ey) + .55f * fbm(p * .21f + drift, 3);
        float gap = 1 - smoothstep(.0f, .1f, f2 - f1);
        float h = body + .72f * level - .22f * gap + .07f * fbm(p * 2.3f + drift, 3) + .018f * gradient_noise(p * 13);
        // Dressed level for the buildings, the door yard and the path between them.
        auto clear = [](float d, float blend) { return smoothstep(0, blend, d); };
        float tower = length(Vec2{x - cx, y}) - 3.55f;
        float house = std::max(std::max(left - x, x - cx), std::abs(y) - half) - .1f;
        float yard = std::max(std::max(left + 2 - x, x - cx - 1.3f), std::max(-y, y - 7.8f));
        h = lerpf(-.12f, h, clear(house, .8f) * clear(tower, .5f));
        return lerpf(-.25f, h, clear(yard, 1.4f));
    }

    void ground() {
        auto a = group("Fractured headland", ledges);
        a.put(patch(330, 240, rock, ledges, [&](float u, float v) {
            float x = lerpf(-14.5f, 14.5f, u), y = lerpf(-11.5f, 10.5f, v), z = bedrock(x, y);
            float rim = std::min({x + 14.5f, 14.5f - x, y + 11.5f, 10.5f - y});
            return Vec3{x, y, lerpf(-.6f, z, smoothstep(0, 1.2f, rim))};
        }));
        for (size_t i = 0; i < a.mesh.positions.size(); ++i) {
            auto p = a.mesh.positions[i];
            a.mesh.attrs[i].color_jitter = clampf(1.1f * fbm(p * .8f + drift, 3), -1, 1);
            a.mesh.attrs[i].wear = saturate(.35f * wear + .8f * gradient_noise(p * 1.7f - drift));
        }
        std::array<uint32_t, 5> boulders;
        for (int i = 0; i < 5; ++i) boulders[i] = clast(seed.child("boulder", i), rock, ledges, 3);
        std::array<uint32_t, 4> chips;
        for (int i = 0; i < 4; ++i) chips[i] = clast(seed.child("chip", i), mat_id(i % 2 ? B::GravelRoad : B::SierraGranite), ledges, 1);
        auto height = [&](float x, float y) { return std::max(0.f, bedrock(x, y)); };
        auto occupied = [&](float x, float y, float margin) {
            bool house = x > left - margin && x < cx && std::abs(y) < half + margin;
            return house || length(Vec2{x - cx, y}) < 3.62f + margin;
        };
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("block", i));
            float angle = r.uniform() * kTwoPi, d = r.range(.62f, 1.12f);
            float x = -.2f + 13 * d * std::cos(angle), y = -.7f + 9.4f * d * std::sin(angle);
            float size = .16f + .85f * std::pow(r.uniform(), 3.f);
            if (occupied(x, y, .5f + size) || (y > 0 && y < 9.5f && x > left + 1.4f && x < cx + 2.2f)) continue;
            float flat = r.range(.45f, .8f), narrow = r.range(.6f, 1.f), spin = r.uniform() * kTwoPi, lean = r.range(-.25f, .25f);
            int kind = r.range_int(0, 4);
            place(boulders[kind], at(x, y, height(x, y) + size * flat * .28f) * yaw(spin) * Mat4::rotation_x(lean) *
                                      Mat4::scale({size, size * narrow, size * flat}), Vec3(r.range(.62f, 1.08f)));
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("shingle", i));
            float x = r.range(-13, 13), y = r.range(-10, 10);
            if (occupied(x, y, .02f)) continue;
            bool walk = y > half && std::abs(gradient_noise({x * .8f, y * .8f, 3})) < .28f && y < 8 && x > left + 1 && x < cx + 1.6f;
            if (!walk && r.chance(.72f)) continue;
            float size = .009f + .05f * std::pow(r.uniform(), 4.f), spin = r.uniform() * kTwoPi, tone = r.range(.45f, 1.1f);
            int kind = r.range_int(0, 3);
            place(chips[kind], at(x, y, height(x, y) + size * .1f) * yaw(spin) * Mat4::scale({size, size * .8f, size * .55f}), Vec3(tone));
        }
        // Worn slabs lead from the lane past the cottage step to the tower door.
        auto w = group("Flagged path", path);
        auto flags = [&](Vec2 from, Vec2 to, int count, uint64_t tag) {
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("flag", tag * 40 + i));
                Vec2 c = from + (to - from) * ((i + .5f) / count);
                std::vector<Vec2> outline;
                int corners = r.range_int(5, 7);
                float phase = r.uniform() * kTwoPi, size = .5f * length(to - from) / count * 1.05f;
                for (int k = 0; k < corners; ++k) {
                    float t = phase + (k + r.range(-.2f, .2f)) * kTwoPi / corners, q = size * r.range(.82f, 1.05f);
                    outline.push_back({1.35f * q * std::cos(t), q * std::sin(t)});
                }
                float angle = std::atan2(to.y - from.y, to.x - from.x) + kHalfPi, dx = r.range(-.07f, .07f), tip = r.range(-.012f, .012f);
                w.put(extrude(outline, .22f, .014f, granite, path), at(c.x + dx, c.y, -.18f) * yaw(angle) * Mat4::rotation_x(tip), r.range(-.5f, .4f));
            }
        };
        float home = (left + right) / 2;
        flags({cx, 4.3f}, {cx - .3f, 8.6f}, 7, 0);
        flags({home, 3.7f}, {home + .5f, 5.4f}, 3, 1);
        flags({home + .9f, 5.7f}, {cx - .7f, 6.1f}, 10, 2);

        std::array<uint32_t, 6> grass;
        float dry = cured();
        for (int i = 0; i < 6; ++i)
            grass[i] = tuft(seed.child("fescue", i), turf, 90, .09f, i < 4 ? .24f : .4f, saturate(dry + (i % 3 - 1) * .22f));
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("sward", i));
            float x = r.range(-14.5f, 14.5f), y = r.range(-11.4f, 11.4f);
            if (occupied(x, y, .06f)) continue;
            float z = bedrock(x, y), clump = fbm(Vec3{x, y, 0} * .8f + drift, 3);
            float reach = std::hypot(x / 14.3f, y / 11.2f) + .34f * fbm(Vec3{x, y, 0} * .33f - drift, 3);
            if (!r.chance(1 - smoothstep(.62f, .98f, reach))) continue;
            bool trodden = y > 3 && (std::abs(x - cx + .15f) < .62f || (std::abs(y - 5.9f) < .5f && x > home && x < cx) || std::abs(x - home) < .6f) && y < 8.7f;
            if (trodden && r.chance(.93f)) continue;
            if (z > .06f && r.chance(.9f - .8f * clump)) continue;
            if (!r.chance(saturate(.62f + 1.3f * clump) * (1 - .9f * env.burn_severity))) continue;
            float size = r.range(.5f, 1.15f) * (1 + .5f * clump), spin = r.uniform() * kTwoPi;
            Vec3 tint = Vec3{.95f, 1, .8f} * r.range(.6f, 1.05f);
            int kind = r.range_int(0, 5);
            place(grass[kind], at(x, y, std::max(0.f, z) - .01f) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), tint);
        }
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.half_extents = {14.6f, 11.4f, 1};
        pad.blend_width = 7;
        asset.cutouts.push_back(pad);
        auto& h = asset.terrain_hint;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 13;
        h.patch_radius = 46;
        h.slope_deg = 1.2f;
        h.relief_amplitude = .5f;
        h.grass_density = 2.2f;
        h.preferred_target_z = 15.5f;
        h.preferred_camera_dist = 10;
    }

    void build() {
        tower();
        gallery();
        light();
        cottage();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        ground();
        asset.estimated_mass_kg = 5.1e5 * masonry / 17.7;
        complete();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stone_lighthouse_tower";
    out.category = "structure.landmark";
    out.meshes.reserve(32);
    Station station{{out, seed, env}, clampf(params.get_float("height", 24), 19, 32)};
    station.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stone_lighthouse_tower", "structure.landmark",
                    "Whitewashed coastal lighthouse with a red daymark, cast-iron gallery, Fresnel optic and brick keeper's cottage",
                    generate)
