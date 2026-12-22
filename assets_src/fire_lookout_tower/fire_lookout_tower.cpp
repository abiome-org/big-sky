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
    // Grain relief is generated along world Z, so on shingles, stringers and other raking stock it reads as ripples.
    MaterialId planed(MaterialId steep) {
        PhysicalMaterial m = asset.custom_materials.get(steep);
        m.name += "_planed";
        m.bump_strength = .02f;
        return asset.custom_materials.register_material(m);
    }

    // Same stock laid on its side: grain and checks run along the wall instead of up it.
    MaterialId level(MaterialId upright, const char* name) {
        PhysicalMaterial m = asset.custom_materials.get(upright);
        m.name = name;
        m.micro_detail = MicroDetailType::ClapboardSiding;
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

struct Lookout : Workshop {
    float top;                    // Roof peak above grade.
    float deck = top - 4.15f;     // Catwalk boards.
    static constexpr int flights = 6;
    static constexpr float half = 2.25f, walk = 3.45f, plate = 2.28f, eave = 2.62f;
    float rise = deck / flights;

    PartId piers = asset.register_part("Concrete piers", "building.foundation");
    PartId legs = asset.register_part("Treated timber frame", "structure.frame");
    PartId bracing = asset.register_part("Angle bracing and gussets", "structure.bracing");
    PartId stairs = asset.register_part("Stairs and landings", "building.stairs");
    PartId rails = asset.register_part("Guard rails", "structure.railing");
    PartId catwalk = asset.register_part("Catwalk", "building.deck");
    PartId siding = asset.register_part("Cab siding", "building.wall");
    PartId joinery = asset.register_part("Window joinery", "building.window_frame");
    PartId lights = asset.register_part("Window glass", "building.glass");
    PartId shutters = asset.register_part("Propped shutters", "building.shutter");
    PartId roofing = asset.register_part("Cedar shingles", "building.roof");
    PartId rooms = asset.register_part("Cab interior", "building.interior");
    PartId finder = asset.register_part("Osborne firefinder", "equipment.instrument");
    PartId radio = asset.register_part("Radio mast and lightning rod", "equipment.antenna");
    PartId rocks = asset.register_part("Summit granite", "terrain.rock");
    PartId grass = asset.register_part("Bunchgrass", "vegetation.grass");
    PartId brush = asset.register_part("Manzanita", "vegetation.shrub");

    MaterialId creosote = finish(B::WeatheredTimber, "treated_fir", {.088f, .062f, .041f}, .20f, .82f, {.17f, .15f, .12f});
    MaterialId tread = finish(B::WeatheredTimber, "trodden_fir", {.215f, .168f, .118f}, .32f, .84f, {.16f, .14f, .11f});
    MaterialId zinc = finish(B::GalvanizedSteel, "galvanized_angle", {.30f, .31f, .315f}, .25f, .5f, {.17f, .07f, .03f});
    MaterialId cream = finish(B::DarkPaintedWood, "lead_white", {.57f, .55f, .47f}, .62f, .6f, {.21f, .17f, .12f});
    MaterialId green = finish(B::DarkPaintedWood, "forest_service_green", {.022f, .050f, .030f}, .15f, .66f, {.12f, .115f, .085f});
    MaterialId shake = planed(finish(B::WeatheredTimber, "silvered_cedar", {.178f, .152f, .124f}, .30f, .86f, {.085f, .082f, .062f}));
    MaterialId fir = finish(B::WeatheredTimber, "varnished_fir", {.33f, .18f, .078f}, .45f, .45f, {.18f, .11f, .06f});
    MaterialId brass = finish(B::GalvanizedSteel, "azimuth_brass", {.52f, .32f, .09f}, .55f, .3f, {.13f, .1f, .05f});
    MaterialId iron = finish(B::DarkPaintedWood, "stove_black", {.018f, .018f, .019f}, .03f, .5f, {.12f, .05f, .02f});
    MaterialId chart = finish(B::DarkInterior, "district_map", {.52f, .49f, .37f}, .6f, .9f, {.3f, .26f, .18f});
    MaterialId bedding = finish(B::DarkInterior, "wool_blanket", {.16f, .055f, .04f}, .42f, .97f, {.1f, .08f, .06f});
    MaterialId leaf = finish(B::LiveGrass, "manzanita_leaf", {.062f, .094f, .044f}, .46f, .44f, {.14f, .1f, .05f});
    MaterialId girder = level(creosote, "treated_girder"), rail = level(tread, "weathered_rail"), lap = level(cream, "lapped_white");
    MaterialId stringer = planed(creosote), handrail = planed(tread);
    static constexpr MaterialId glass = mat_id(B::ArchitecturalGlass), concrete = mat_id(B::WeatheredConcrete);
    uint32_t bolt = 0, shingle = 0;

    float spread(float z) const { return lerpf(3.35f, 2.12f, z / deck); }

    // Hex nut on a round washer, axis along +Z.
    void hardware() {
        Mesh m = geom_ops::make_cylinder(.036f, .036f, .007f, 14, 1, zinc, bracing);
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.021f, .021f, .024f, 6, 1, zinc, bracing), at(0, 0, .007f));
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.010f, .008f, .042f, 8, 1, zinc, bracing), at(0, 0, .007f));
        bolt = stock("Bolt and washer", m, {3, .5f, .55f * wear});
    }
    void fasten(Vec3 p, Vec3 out) {
        Basis b = Basis::from_normal(out);
        place(bolt, Mat4::from_basis(b.tangent, b.bitangent, b.normal, p), Vec3(.9f));
    }

    void angle(Assembly a, Vec3 p, Vec3 q, Vec3 out) const {
        Vec3 side = normalize(cross(out, q - p));
        a.beam(p, q, .085f, .009f, zinc, .002f, 0, out);
        a.beam(p + side * .038f + out * .04f, q + side * .038f + out * .04f, .009f, .085f, zinc, .002f, 0, out);
    }

    void frame() {
        auto a = group("Battered frame", legs);
        auto steel = group("Angle bracing", bracing);
        auto base = group("Pier footings", piers);
        for (int sx : {-1, 1})
            for (int sy : {-1, 1}) {
                Rng r(seed.child("leg", (sx + 1) * 2 + sy + 1));
                float h = spread(.36f);
                Mat4 foot = at(sx * h, sy * h, 0);
                base.put(lathe({{.70f, -1.f}, {.70f, .05f}, {.68f, .08f}, {.47f, .31f}, {.45f, .33f}, {0, .335f}}, 4, concrete, piers, true),
                         foot * yaw(kPi / 4), r.range(-.3f, .3f));
                steel.local(foot).box({0, 0, .345f}, {.46f, .46f, .022f}, zinc, .003f);
                for (int k = 0; k < 4; ++k) {
                    Mat4 t = foot * yaw(k * kHalfPi);
                    steel.local(t).box({0, .165f, .47f}, {.2f, .012f, .25f}, zinc, .002f);
                    fasten(t.transform_point({.19f, .19f, .356f}), Z);
                    for (float x : {-.05f, .05f}) fasten(t.transform_point({x, .172f, .52f}), t.transform_vector(Y));
                }
                Vec3 lo{sx * h, sy * h, .356f}, hi{sx * spread(deck - .1f), sy * spread(deck - .1f), deck - .1f};
                // Two lengths, scarfed and strapped at mid height.
                Vec3 joint = lerp(lo, hi, .52f);
                a.beam(lo, joint, .30f, .30f, creosote, .014f, r.range(-.4f, .2f), Y);
                a.beam(joint, hi, .295f, .295f, creosote, .014f, r.range(-.2f, .5f), Y);
                for (int k = 0; k < 4; ++k) {
                    Vec3 out = yaw(k * kHalfPi).transform_vector(X), axis = normalize(hi - lo);
                    steel.beam(joint - axis * .32f + out * .156f, joint + axis * .32f + out * .156f, .17f, .012f, zinc, .002f, 0, out);
                    for (float u : {-.22f, -.08f, .08f, .22f}) fasten(joint + axis * u + out * .162f, out);
                }
            }
        for (int side = 0; side < 4; ++side) {
            Mat4 face = yaw(side * kHalfPi);
            auto f = a.local(face);
            auto s = steel.local(face);
            // Girts pass outside the legs below each landing.
            for (int k = 1; k <= flights; ++k) {
                float z = girt(k) + (side % 2 ? .24f : 0), h = spread(z);
                Rng r(seed.child("girt", side * 8 + k));
                f.box({0, h + .2f, z}, {2 * h + .62f, .095f, .235f}, girder, .006f, r.range(-.5f, .4f));
                for (float sx : {-1.f, 1.f})
                    for (float dz : {-.055f, .055f})
                        fasten(face.transform_point({sx * h + .06f * dz / .055f, h + .248f, z + dz}), face.transform_vector(Y));
            }
            for (int panel = 0; panel < 3; ++panel) {
                float z0 = panel ? girt(2 * panel) + .3f : .72f, z1 = girt(2 * panel + 2) - .2f;
                float h0 = spread(z0), h1 = spread(z1);
                Vec3 out = Y;
                angle(s, {-h0, h0 + .158f, z0}, {h1, h1 + .158f, z1}, out);
                angle(s, {h0, h0 + .172f, z0}, {-h1, h1 + .172f, z1}, out);
                float t = h0 / (h0 + h1);
                Vec3 c{0, lerpf(h0, h1, t) + .19f, lerpf(z0, z1, t)};
                s.box(c, {.24f, .01f, .24f}, zinc, .002f);
                fasten(face.transform_point(c + Y * .006f), face.transform_vector(Y));
                for (float sx : {-1.f, 1.f})
                    for (auto [h, z] : {std::pair{h0, z0}, {h1, z1}}) {
                        s.box({sx * (h - .04f), h + .154f, z}, {.34f, .008f, .32f}, zinc, .002f);
                        for (float dx : {-.09f, .04f})
                            fasten(face.transform_point({sx * (h + dx), h + .182f, z + dx * .7f}), face.transform_vector(Y));
                    }
            }
        }
    }
    float girt(int tier) const { return tier * rise - (tier == flights ? .62f : .42f); }

    void guard(Assembly a, Vec3 p, Vec3 q, float height, bool ends = true) const {
        Vec3 side = normalize(cross(Z, q - p));
        if (ends)
            for (Vec3 v : {p, q}) a.box(v + Z * (height / 2 - .1f), {.088f, .088f, height + .2f}, creosote, .006f);
        MaterialId board = std::abs(p.z - q.z) > .05f ? handrail : rail;
        a.beam(p + Z * height, q + Z * height, .135f, .042f, board, .006f);
        for (float t : {.36f, .68f}) a.beam(p + Z * (height * t) + side * .06f, q + Z * (height * t) + side * .06f, .036f, .09f, board, .004f);
    }

    void flight(Assembly a, Assembly r, Vec3 lo, Vec3 hi, float width, uint64_t tag) const {
        Vec3 along = normalize(Vec3{hi.x - lo.x, hi.y - lo.y, 0}), side = cross(Z, along);
        int risers = int(std::round((hi.z - lo.z) / .193f));
        for (float s : {-1.f, 1.f}) {
            Vec3 o = side * (s * (width / 2 - .03f)) - Z * .10f;
            a.beam(lo + o - along * .06f, hi + o - along * .02f, .055f, .275f, stringer, .005f, .2f * s);
            Vec3 e = side * (s * (width / 2 + .045f));
            guard(r, lo + e + along * .1f, hi + e - along * .1f, .92f, false);
            for (float t : {.05f, .5f, .95f}) r.box(lerp(lo, hi, t) + e + Z * .34f, {.082f, .082f, 1.16f}, creosote, .005f);
        }
        for (int i = 1; i < risers; ++i) {
            Rng q(seed.child("tread", tag * 32 + i));
            Vec3 p = lerp(lo, hi, float(i) / risers);
            float tone = q.range(-.7f, .7f), tip = q.range(-.008f, .008f);
            a.local(Mat4::from_basis(along, side, Z, p + along * .1f) * Mat4::rotation_x(tip)).box({0, 0, -.02f}, {.275f, width - .02f, .042f}, tread, .006f, tone);
        }
    }

    void planks(Assembly a, Rect area, float z, const std::vector<Rect>& holes, uint64_t tag, bool along_x) const {
        float lo = along_x ? area.bottom : area.left, hi = along_x ? area.top : area.right;
        int n = int(std::round((hi - lo) / .145f));
        float w = (hi - lo) / n;
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("plank", tag * 100 + i));
            float v = lo + i * w;
            std::vector<Rect> run{along_x ? Rect{area.left, area.right, v, v + w} : Rect{v, v + w, area.bottom, area.top}};
            for (auto h : holes) run = cut(run, h);
            for (auto p : run) {
                float over = r.range(-.012f, .012f), tone = r.range(-.8f, .8f), lift = r.range(-.0015f, .0015f);
                Vec3 size{p.right - p.left, p.top - p.bottom, .04f};
                (along_x ? size.x : size.y) += over;
                (along_x ? size.y : size.x) -= .007f;
                if (std::min(size.x, size.y) < .03f) continue;
                a.box({(p.left + p.right) / 2, (p.bottom + p.top) / 2, z - .02f + lift}, size, tread, .004f, tone);
            }
        }
    }

    void climb() {
        auto a = group("Switchback stairs", stairs);
        auto r = group("Stair guards", rails);
        constexpr float run = 1.15f, depth = .92f, lane = .5f, width = .86f, outer = 3.02f;
        for (int k = 0; k < flights; ++k) {
            float dir = k % 2 ? -1 : 1, y = k + 1 == flights ? outer : -lane * dir;
            flight(a, r, {-run * dir, y, k * rise}, {run * dir, y, (k + 1) * rise}, k + 1 == flights ? .74f : width, k);
            if (k + 1 == flights) break;
            // The last landing cantilevers past the frame to reach the hatch flight.
            bool last = k + 2 == flights;
            float z = (k + 1) * rise, x0 = dir > 0 ? run : -run - depth, x1 = x0 + depth, front = last ? 3.42f : 1.02f;
            planks(a, {x0, x1, -1.02f, front}, z, {}, k + 1, false);
            for (float x : {x0 + .07f, x1 - .07f}) {
                float h = spread(z) + .2f;
                a.box({x, last ? (front - h) / 2 : 0, z - .155f}, {.09f, last ? front + h : 2 * h, .22f}, girder, .005f);
                if (last) a.beam({x, front - .12f, z - .26f}, {x, h - .1f, z - 1.35f}, .09f, .14f, creosote, .005f);
            }
            float far = dir > 0 ? x1 - .05f : x0 + .05f, near = dir > 0 ? x0 + .05f : x1 - .05f;
            guard(r, {far, -.98f, z}, {far, front - .05f, z}, 1.05f);
            guard(r, {near, -.98f, z}, {far, -.98f, z}, 1.05f);
            guard(r, {near, front - .05f, z}, {far, front - .05f, z}, 1.05f);
            if (last) guard(r, {near, 1.02f, z}, {near, outer - .5f, z}, 1.05f);
        }
        // Stone-dust pad and concrete starter step.
        a.as(piers).box({-run - .28f, -lane, -.06f}, {.62f, 1.15f, .2f}, concrete, .014f);
    }

    void platform() {
        auto a = group("Catwalk framing", catwalk);
        for (int s : {-1, 1}) {
            a.box({0, s * 2.12f, deck - .30f}, {2 * walk - .1f, .15f, .30f}, girder, .008f);
            a.box({s * (walk - .03f), 0, deck - .135f}, {.05f, 2 * walk, .19f}, girder, .004f);
            a.box({0, s * (walk - .03f), deck - .135f}, {2 * walk, .05f, .19f}, girder, .004f);
            // Knee braces carry the cantilevered joists back to the legs.
            for (int e : {-1, 1}) {
                float h = spread(deck - 1.5f);
                a.beam({s * h, e * h, deck - 1.45f}, {s * h, e * (walk - .2f), deck - .24f}, .1f, .16f, creosote, .005f);
                a.beam({s * h, e * h, deck - 1.45f}, {s * (walk - .2f), e * h, deck - .24f}, .1f, .16f, creosote, .005f);
            }
        }
        const Rect hatch{-1.32f, 1.02f, 2.6f, 3.4f};
        for (int i = 0; i < 13; ++i) {
            float x = -walk + .1f + i * (2 * walk - .2f) / 12;
            bool open = x > hatch.left - .05f && x < hatch.right + .05f;
            float end = open ? hatch.bottom : walk - .05f;
            a.box({x, (end - walk + .05f) / 2, deck - .14f}, {.055f, end + walk - .05f, .19f}, girder, .004f, .1f * (i % 3 - 1));
        }
        planks(a, {-walk - .02f, walk + .02f, -walk - .02f, walk + .02f}, deck, {{-half + .05f, half - .05f, -half + .05f, half - .05f}, hatch}, 20, true);
        auto r = group("Catwalk guards", rails);
        float e = walk - .05f;
        for (int side = 0; side < 4; ++side) {
            auto f = r.local(yaw(side * kHalfPi) * at(0, 0, deck));
            constexpr int bays = 5;
            for (int i = 0; i < bays; ++i) {
                float x0 = lerpf(-e, e, float(i) / bays), x1 = lerpf(-e, e, float(i + 1) / bays);
                f.box({x0, e, .40f}, {.09f, .09f, 1.32f}, creosote, .006f, .08f * i);
                guard(f, {x0, e, 0}, {x1, e, 0}, 1.07f, false);
                // Welded wire infill keeps gear from sliding off the walk.
                for (int k = 1; k < 8; ++k) f.rod({lerpf(x0, x1, k / 8.f), e + .035f, .02f}, {lerpf(x0, x1, k / 8.f), e + .035f, 1.04f}, .0032f, zinc, 4);
                for (int k = 1; k < 7; ++k) f.rod({x0, e + .038f, k * .15f}, {x1, e + .038f, k * .15f}, .0032f, zinc, 4);
            }
            f.box({0, e + .04f, .07f}, {2 * e, .03f, .14f}, rail, .003f);
        }
        guard(r, {hatch.left + .02f, hatch.bottom - .04f, deck}, {hatch.right, hatch.bottom - .04f, deck}, 1.0f);
        // Trapdoor thrown back against the outer guard.
        auto t = a.local(at(hatch.right + .9f, walk - .16f, deck + .43f) * Mat4::rotation_x(.13f));
        for (int i = 0; i < 5; ++i) t.box({(i - 2) * .172f, 0, 0}, {.168f, .032f, .82f}, tread, .004f, .2f * (i - 2));
        for (float z : {-.27f, .27f}) t.box({0, -.03f, z}, {.84f, .03f, .1f}, creosote, .004f);
    }

    void window(Assembly a, Seed key, float w, float h) {
        auto f = a.as(joinery);
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w / 2 - .024f), 0, h / 2}, {.048f, .045f, h}, cream, .003f);
            f.box({0, 0, h / 2 + s * (h / 2 - .026f)}, {w, .045f, .052f}, cream, .003f);
        }
        float dx = (w - .09f) / 3, dz = (h - .1f) / 3;
        for (int i : {-1, 1}) {
            f.box({i * dx / 2, 0, h / 2}, {.019f, .032f, h - .08f}, cream, .002f);
            f.box({0, 0, h / 2 + i * dz / 2}, {w - .08f, .032f, .019f}, cream, .002f);
        }
        for (int i = 0; i < 9; ++i) {
            Rng r(key.child("light", i));
            a.as(lights).pane({(i % 3 - 1) * dx, -.003f, h / 2 + (i / 3 - 1) * dz}, dx, dz, r.range(-.009f, .009f), glass);
        }
    }

    void cab() {
        auto a = group("Windowed cab", siding, at(0, 0, deck));
        constexpr float sill = .93f, head = 2.06f, post = .13f;
        auto in = a.as(rooms);
        in.box({0, 0, -.03f}, {2 * half - .1f, 2 * half - .1f, .05f}, fir, .002f);
        for (int i = 0; i < 24; ++i) in.box({0, -half + .15f + i * .183f, plate + .02f}, {2 * half - .1f, .18f, .02f}, cream, .002f, .1f * std::sin(3.f * i));
        for (int side = 0; side < 4; ++side) {
            Mat4 turn = yaw(side * kHalfPi);
            auto w = a.local(turn * at(0, half, 0));
            bool entry = side == 1; // The windward -X side holds the door.
            const float bays[] = {-half + post, -1.06f, 0, 1.06f, half - post};
            Rect doorway{.02f, 1.04f, -.01f, head};
            w.box({-half + post / 2, -post / 2, plate / 2}, {post, post, plate}, green, .005f);
            for (int j = 0; j < 7; ++j) {
                std::vector<Rect> run{{-half + .02f, half - .02f, j * .132f, (j + 1) * .132f}};
                if (entry) run = cut(run, doorway);
                for (auto p : run) {
                    Rng r(seed.child("lap", side * 16 + j));
                    w.local(at((p.left + p.right) / 2, .012f, p.bottom + .066f) * Mat4::rotation_x(.075f))
                        .box({}, {p.right - p.left, .018f, .15f}, lap, .003f, r.range(-.35f, .3f));
                }
            }
            std::vector<Rect> back{{-half + .1f, half - .1f, 0, sill}};
            if (entry) back = cut(back, doorway);
            for (auto p : back) {
                w.box({(p.left + p.right) / 2, -.045f, sill / 2}, {p.right - p.left, .07f, sill}, fir);
                w.as(joinery).box({(p.left + p.right) / 2, .02f, sill}, {p.right - p.left, .17f, .045f}, green, .005f);
            }
            w.box({0, -.03f, (head + plate) / 2 + .02f}, {2 * half, .11f, plate - head + .04f}, lap, .004f);
            w.as(joinery).box({0, .035f, head + .035f}, {2 * half + .06f, .03f, .09f}, green, .004f);
            for (int i = 0; i < 4; ++i) {
                if (i) w.as(joinery).box({bays[i], -.03f, (sill + head) / 2}, {.085f, .1f, head - sill}, green, .004f);
                if (entry && i == 2) {
                    door(w.local(at((bays[2] + bays[3]) / 2, -.03f, 0)));
                    continue;
                }
                float x0 = bays[i] + (i ? .0425f : 0), x1 = bays[i + 1] - (i < 3 ? .0425f : 0);
                if (env.wind_damage > .6f && i == side) continue;
                window(w.local(at((x0 + x1) / 2, -.03f, sill + .022f)), seed.child("sash", side * 4 + i), x1 - x0, head - sill - .022f);
            }
            for (int s : {-1, 1}) awning(w.as(shutters), side, s, head);
        }
        furnish(in);
    }

    void door(Assembly a) {
        auto d = a.as(joinery);
        constexpr float w = .96f, h = 2.04f;
        for (float s : {-1.f, 1.f}) d.box({s * (w / 2 - .055f), 0, h / 2}, {.11f, .045f, h}, green, .004f);
        for (auto [z, t] : {std::pair{.1f, .2f}, {.92f, .13f}, {h - .06f, .12f}}) d.box({0, 0, z}, {w - .2f, .044f, t}, green, .004f);
        d.box({0, -.008f, .5f}, {w - .2f, .02f, .72f}, green, 0, .3f);
        window(a.local(at(0, 0, .985f)), seed.child("door_light"), w - .22f, .94f);
        d.rod({-w / 2 + .06f, .02f, 1.0f}, {-w / 2 + .06f, .085f, 1.0f}, .012f, brass);
        d.box({-w / 2 + .1f, .085f, 1.0f}, {.12f, .014f, .022f}, brass, .004f);
    }

    // Top-hung storm shutters stand out over the walk on two-by-two props.
    void awning(Assembly a, int side, int s, float head) {
        Rng r(seed.child("shutter", side * 2 + (s > 0)));
        bool stowed = side == 2 && s < 0;
        if (env.wind_damage > .35f && r.chance(env.wind_damage * .6f)) return;
        constexpr float w = 2.12f, len = 1.16f;
        float lift = stowed ? -kHalfPi + .02f : r.range(-.05f, .05f) - .09f;
        auto leaf = a.local(at(s * 1.09f, .085f, head + .10f) * Mat4::rotation_x(lift));
        for (int i = 0; i < 12; ++i)
            leaf.box({(i - 5.5f) * w / 12, len / 2, 0}, {w / 12 - .004f, len, .021f}, green, .003f, r.range(-.55f, .55f));
        for (float y : {.14f, len - .14f}) leaf.box({0, y, .022f}, {w - .1f, .1f, .022f}, green, .003f);
        for (float x : {-.8f, .8f}) {
            leaf.box({x, .16f, .036f}, {.045f, .34f, .007f}, iron, .001f);
            leaf.rod({x - .035f, 0, .02f}, {x + .035f, 0, .02f}, .013f, iron, 8);
        }
        if (stowed) return;
        for (float x : {-.92f, .92f}) {
            Vec3 tip = leaf.frame.transform_point({x, len - .06f, -.02f});
            Vec3 foot = a.frame.transform_point({s * 1.09f + x * 1.02f, walk - half - .06f, 1.10f});
            Assembly{a.mesh, a.part}.beam(foot, tip, .036f, .036f, tread, .003f, 0, a.frame.transform_vector(X));
        }
    }

    void furnish(Assembly a) {
        // Osborne pattern: cast base on a cabinet, map disc, graduated ring and two sights.
        auto f = a.as(finder).local(at(0, 0, .24f));
        a.as(finder).box({0, 0, .56f}, {.56f, .56f, 1.12f}, fir, .006f);
        a.as(finder).box({0, .283f, .56f}, {.44f, .012f, .9f}, fir, .004f, .5f);
        f.box({0, 0, .9f}, {.66f, .66f, .04f}, fir, .006f, -.4f);
        f.put(lathe({{.24f, .92f}, {.24f, .94f}, {.05f, .97f}, {.05f, 1.02f}, {.29f, 1.035f}, {.315f, 1.04f}, {.315f, 1.066f}, {.27f, 1.068f}}, 40, iron, finder));
        f.put(lathe({{.315f, 1.05f}, {.335f, 1.05f}, {.335f, 1.078f}, {.29f, 1.082f}}, 48, brass, finder));
        f.put(lathe({{.29f, 1.072f}, {0, 1.073f}}, 40, chart, finder));
        auto ring = f.local(at(0, 0, 1.08f) * yaw(.6f));
        for (float s : {-1.f, 1.f}) ring.box({s * .31f, 0, s < 0 ? .09f : .13f}, {.012f, s < 0 ? .05f : .11f, s < 0 ? .18f : .26f}, brass, .002f);
        ring.rod({-.31f, 0, .012f}, {.31f, 0, .012f}, .005f, brass, 6);
        // Desk, cot, stove and the glass-footed lightning stool.
        a.box({1.2f, half - .42f, .74f}, {1.6f, .58f, .035f}, fir, .005f, -.3f);
        for (float x : {.46f, 1.94f}) for (float y : {half - .66f, half - .18f}) a.box({x, y, .36f}, {.05f, .05f, .73f}, fir, .004f);
        a.box({1.35f, half - .4f, .762f}, {.62f, .42f, .006f}, chart, 0);
        a.box({1.42f, -half + .5f, .36f}, {1.45f, .72f, .07f}, fir, .006f);
        a.box({1.42f, -half + .5f, .46f}, {1.42f, .7f, .15f}, bedding, .045f);
        a.box({1.92f, -half + .5f, .56f}, {.36f, .5f, .11f}, chart, .045f);
        a.box({-1.62f, -half + .62f, .42f}, {.52f, .46f, .56f}, iron, .02f);
        for (float x : {-.18f, .18f}) for (float y : {-.16f, .16f}) a.rod({-1.62f + x, -half + .62f + y, 0}, {-1.62f + x, -half + .62f + y, .16f}, .018f, iron, 8);
        a.rod({-1.62f, -half + .66f, .7f}, {-1.62f, -half + .66f, plate + 1.62f}, .068f, zinc, 16);
        a.as(roofing).put(lathe({{.14f, 0}, {.05f, .11f}, {0, .12f}}, 16, zinc, roofing), at(-1.62f, -half + .66f, plate + 1.66f));
        a.as(roofing).put(lathe({{.2f, 0}, {.075f, .2f}}, 16, zinc, roofing), at(-1.62f, -half + .66f, plate + .64f));
        a.box({-.72f, .62f, .24f}, {.36f, .32f, .035f}, fir, .006f);
        for (float x : {-.13f, .13f})
            for (float y : {-.11f, .11f}) {
                a.rod({-.72f + x, .62f + y, .06f}, {-.72f + x, .62f + y, .23f}, .016f, fir, 8);
                a.rod({-.72f + x, .62f + y, 0}, {-.72f + x, .62f + y, .06f}, .026f, glass, 10);
            }
    }

    void roof() {
        auto a = group("Hipped roof", roofing, at(0, 0, deck + plate + .05f));
        float height = top - deck - plate - .05f, pitch = height / eave, slope = std::atan(pitch), len = eave / std::cos(slope);
        shingle = asset.prototypes.size();
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("bolt", i));
            Mesh m = geom_ops::make_beveled_box({.07f, .2f, .006f}, .002f, shake, roofing);
            float skew = r.range(-.05f, .05f), cup = r.range(.0f, .006f);
            for (auto& p : m.positions) {
                // Tapered from the butt, with a slightly ragged edge.
                p.z *= p.y < 0 ? 1.f : .4f;
                p.y += p.y < 0 ? skew * p.x : 0;
                p.z += cup * (p.x / .07f) * (p.x / .07f);
            }
            geom_ops::compute_normals(m);
            stock("Cedar shingle", m, {3, .35f, .3f * wear});
        }
        for (int side = 0; side < 4; ++side) {
            Mat4 plane = yaw(side * kHalfPi) * at(0, eave, 0) * Mat4::rotation_x(-slope) * yaw(kPi);
            auto f = a.local(plane); // +Y climbs from the eave, +Z leaves the roof.
            f.put(extrude({{-eave, 0}, {eave, 0}, {0, len}}, .03f, 0, creosote, roofing), at(0, 0, -.035f));
            f.as(joinery).box({0, .012f, -.075f}, {2 * eave, .028f, .15f}, green, .004f);
            for (int i = -5; i <= 5; ++i) f.as(legs).box({i * .46f, .3f - .02f * std::abs(i), -.085f}, {.045f, .62f, .1f}, creosote, .003f);
            int rows = int(len / .135f);
            for (int j = 0; j < rows; ++j) {
                Rng r(seed.child("course", side * 64 + j));
                float v = j * .135f, limit = eave * (1 - (v + .06f) / len), u = -limit - r.uniform() * .05f;
                while (u < limit) {
                    float w = r.range(.085f, .19f), tone = r.range(.68f, 1.24f), warm = r.range(.95f, 1.08f), slip = r.range(-.013f, .013f);
                    float lift = r.range(0, .004f), twist = r.range(-.013f, .013f);
                    int kind = r.range_int(0, 3);
                    bool lost = r.chance(.006f + .3f * env.wind_damage * env.wind_damage);
                    float x0 = std::max(u, -limit), x1 = std::min(u + w, limit);
                    u += w + .005f;
                    // Cut the head to the hip so that nothing projects over the next face.
                    float reach = std::min(.4f, len * (1 - std::max(std::abs(x0), std::abs(x1)) / eave) - v + .05f);
                    if (lost || x1 - x0 < .03f || reach < .06f) continue;
                    place(shingle + kind, a.frame * plane * at((x0 + x1) / 2, v - .015f + reach / 2 + slip, .014f + lift - .18f * (.2f - reach / 2) * .2f) * Mat4::rotation_x(-.036f) *
                                              Mat4::rotation_z(twist) * Mat4::scale({(x1 - x0) / .14f, reach / .4f, 1}), Vec3{tone * warm, tone, tone / warm});
                }
            }
            // Paired boards weather the hips.
            Vec3 lo = plane.transform_point({-eave, 0, .032f}), hi = plane.transform_point({0, len, .032f});
            Vec3 n = plane.transform_vector(Z), axis = normalize(hi - lo), in = normalize(cross(n, axis));
            for (float s : {0.f, 1.f}) {
                Vec3 m = s ? yaw(-kHalfPi).transform_vector(n) : n; // The next face round the corner.
                Vec3 o = s ? normalize(cross(axis, m)) : in;
                if (dot(o, Z) > 0) o = -o;
                for (int k = 0; k < 3; ++k)
                    a.beam(lerp(lo, hi, k / 3.f) + o * .058f + m * .010f, lerp(lo, hi, (k + 1.02f) / 3.f) + o * .058f + m * .006f, .125f, .018f, shake, .003f,
                           .5f * std::sin(k * 7.f + side), m);
            }
        }
        auto r = a.as(radio);
        r.put(lathe({{.1f, height - .03f}, {.06f, height + .06f}, {.02f, height + .1f}, {.012f, height + .62f}, {0, height + .72f}}, 12, zinc, radio));
        // Bare copper down-conductor, stapled to the back leg.
        std::vector<Vec3> run{{0, 0, height + .07f}, {-.5f * eave, -.5f * eave, .5f * height + .06f}, {-eave - .02f, -eave - .02f, .02f},
                              {-half - .08f, -half - .08f, -.3f}, {-half - .1f, -half - .1f, -plate}};
        float z0 = deck + plate + .05f;
        for (int k = 0; k < 7; ++k) {
            float z = deck - 1.f - k * (deck - 1.2f) / 6.f, h = spread(z) + .17f;
            run.push_back({-h, -h, z - z0});
        }
        r.put(bar(run, .013f, .013f, X, brass, radio, 2));
    }

    void mast() {
        auto a = group("Repeater mast", radio, at(-walk + .02f, -walk + .02f, deck));
        a.rod({0, 0, -.2f}, {0, 0, 4.1f}, .028f, zinc, 14);
        a.rod({0, 0, 4.1f}, {0, 0, 5.55f}, .008f, zinc, 8);
        for (int i = 0; i < 4; ++i) {
            float t = i * kHalfPi + .4f;
            a.rod({0, 0, 4.1f}, {.42f * std::cos(t), .42f * std::sin(t), 3.86f}, .005f, zinc, 6);
        }
        for (float z : {.2f, .95f}) a.box({.03f, .03f, z}, {.12f, .12f, .05f}, zinc, .004f);
        a.beam({0, 0, 3.0f}, {2.0f, 2.0f, plate + .55f}, .02f, .02f, zinc, .003f);
        // Folded dipole looking down the drainage, and a solar trickle charger.
        a.rod({0, 0, 3.55f}, {-.62f, .1f, 3.55f}, .012f, zinc, 8);
        for (int i = 0; i < 5; ++i) a.rod({-.1f - .125f * i, .016f + .02f * i, 3.33f + .012f * i}, {-.1f - .125f * i, .016f + .02f * i, 3.77f - .012f * i}, .006f, zinc, 6);
        auto p = a.local(at(.1f, -.14f, 1.7f) * Mat4::rotation_x(.85f));
        p.box({0, 0, 0}, {.72f, .03f, .52f}, zinc, .003f);
        p.box({0, -.0165f, 0}, {.68f, .002f, .48f}, iron, 0);
        for (int i = 1; i < 6; ++i) p.box({-.34f + i * .1133f, -.0177f, 0}, {.003f, .001f, .48f}, zinc, 0);
    }

    // A dome of forking twigs with paired leaves crowded towards the light.
    uint32_t shrub(Seed key, PartId part, MaterialId leaf, float leaf_size, int stems, float spread) {
        Prototype p;
        p.name = "Low shrub";
        Mesh leaves;
        leaves.default_material = leaf;
        leaves.default_part = part;
        leaves.double_sided = true;
        CurveSet wood;
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = mat_id(B::PonderosaBarkOuter);
        wood.part = part;
        for (int i = 0; i < stems; ++i) {
            Rng r(key.child("stem", i));
            Vec2 d = r.disk();
            float rim = length(d), height = r.range(.72f, 1.f) * std::sqrt(std::max(.08f, 1 - .8f * rim * rim));
            Vec3 tip{d.x * spread, d.y * spread, height}, mid = tip * Vec3{.45f, .45f, .52f}, root{d.x * .1f, d.y * .1f, -.03f};
            wood.add_strand({root, mid, tip}, {.013f, .008f, .002f}, r.range(-.6f, .3f));
            for (int k = 0; k < 22; ++k) {
                Vec3 out = r.unit_sphere();
                float t = std::sqrt(r.uniform());
                Vec3 at_ = lerp(mid, tip, t) + out * (.11f * r.uniform()), dir = normalize(out + Z * .7f + Vec3{d.x, d.y, 0} * .6f);
                Vec3 side = normalize(cross(dir, r.unit_sphere())), lift = cross(side, dir);
                float s = leaf_size * r.range(.6f, 1.15f), tone = r.range(-.9f, .9f);
                uint32_t v = leaves.positions.size();
                leaves.positions.insert(leaves.positions.end(), {at_, at_ + dir * (.5f * s) + side * (.27f * s) + lift * (.06f * s), at_ + dir * s,
                                                                 at_ + dir * (.5f * s) - side * (.27f * s) + lift * (.06f * s)});
                leaves.uvs.insert(leaves.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, 1}, {0, .5f}});
                leaves.indices.insert(leaves.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
                SurfaceAttrs a;
                a.color_jitter = tone;
                leaves.attrs.insert(leaves.attrs.end(), 4, a);
            }
        }
        geom_ops::compute_tangents(leaves);
        if (env.burn_severity < .55f) p.meshes.push_back(std::move(leaves));
        p.curves.push_back(std::move(wood));
        return stock(std::move(p));
    }
    void ground() {
        std::array<uint32_t, 6> stones;
        for (int i = 0; i < 6; ++i) stones[i] = clast(seed.child("ledge", i), mat_id(i % 3 == 2 ? B::SierraGraniteMossy : B::SierraGranite), rocks, 4);
        std::array<uint32_t, 5> grit;
        for (int i = 0; i < 5; ++i) grit[i] = clast(seed.child("grit", i), mat_id(i % 2 ? B::GravelRoad : B::SierraGranite), rocks, 1);
        auto blocked = [&](float x, float y, float margin) {
            float h = spread(0);
            bool pier = std::abs(std::abs(x) - h) < .5f + margin && std::abs(std::abs(y) - h) < .5f + margin;
            bool stair = x > -2.6f - margin && x < 1.6f + margin && y > -1.1f - margin && y < .2f + margin;
            return pier || stair;
        };
        auto trail = [&](float x, float y) {
            float line = -1.45f - .5f * std::max(0.f, y + .5f) * .42f + .3f * std::sin(y * .55f);
            return y > -.6f ? std::abs(x - line) : 9.f;
        };
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("outcrop", i));
            float t = r.uniform() * kTwoPi, d = i < 16 ? r.range(4.3f, 7.8f) : r.range(.6f, 9.6f);
            float x = d * std::cos(t), y = d * std::sin(t), size = i < 16 ? r.range(.7f, 1.9f) : .08f + .42f * std::pow(r.uniform(), 2.5f);
            float flat = r.range(.3f, .62f), narrow = r.range(.6f, 1.f), spin = r.uniform() * kTwoPi, lean = r.range(-.16f, .16f), tone = r.range(.7f, 1.1f);
            if (blocked(x, y, size) || trail(x, y) < .55f + size || (i < 16 && d - size < 3.6f)) continue;
            int kind = r.range_int(0, 5);
            place(stones[kind], at(x, y, size * flat * .22f) * yaw(spin) * Mat4::rotation_x(lean) * Mat4::scale({size, size * narrow, size * flat}), Vec3(tone));
        }
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("chip", i));
            Vec2 q = r.disk() * 9.5f;
            float d = length(q), walkway = trail(q.x, q.y);
            float density = walkway < .55f ? .9f : saturate(1.05f - d / 7 + .9f * gradient_noise({q.x * .7f, q.y * .7f, 2}));
            if (!r.chance(density)) continue;
            float size = .006f + .034f * std::pow(r.uniform(), 4.f), spin = r.uniform() * kTwoPi, tone = r.range(.45f, 1.1f);
            int kind = r.range_int(0, 4);
            place(grit[kind], at(q.x, q.y, size * .1f) * yaw(spin) * Mat4::scale({size, size * .8f, size * .6f}), Vec3(tone));
        }
        std::array<uint32_t, 6> tufts;
        float dry = saturate(cured() + .3f);
        for (int i = 0; i < 6; ++i) tufts[i] = tuft(seed.child("fescue", i), grass, 80, .07f, .3f, saturate(dry + (i % 3 - 1) * .2f));
        std::array<uint32_t, 3> bushes;
        for (int i = 0; i < 3; ++i) bushes[i] = shrub(seed.child("manzanita", i), brush, leaf, .06f, 60, 1.05f);
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("tussock", i));
            Vec2 q = r.disk() * 10.5f;
            float d = length(q), clump = fbm(Vec3{q.x, q.y, 0} * .55f + drift, 3);
            if (blocked(q.x, q.y, .1f) || trail(q.x, q.y) < .5f) continue;
            if (!r.chance(saturate(.12f + .05f * d + 1.5f * clump) * (1 - smoothstep(7.5f, 10.5f, d)) * (1 - .9f * env.burn_severity))) continue;
            float size = r.range(.55f, 1.25f), spin = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            int kind = r.range_int(0, 5);
            place(tufts[kind], at(q.x, q.y, 0) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), Vec3{tone, tone, tone * .85f});
        }
        for (int i = 0; i < 34; ++i) {
            Rng r(seed.child("thicket", i));
            float t = r.uniform() * kTwoPi, d = r.range(5.2f, 9.6f), size = r.range(.35f, .95f), spin = r.uniform() * kTwoPi, tone = r.range(.7f, 1.1f);
            float x = d * std::cos(t), y = d * std::sin(t);
            if (blocked(x, y, size) || trail(x, y) < .6f + size) continue;
            place(bushes[i % 3], at(x, y, -.03f) * yaw(spin) * Mat4::scale({size, size, size * .8f}), Vec3(tone));
        }
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.half_extents = {8.6f, 8.6f, 1};
        pad.blend_width = 5;
        asset.cutouts.push_back(pad);
        auto& h = asset.terrain_hint;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = 9;
        h.patch_radius = 40;
        h.slope_deg = 2;
        h.relief_amplitude = .5f;
        h.grass_density = 1.2f;
        h.preferred_target_z = 10.5f;
        h.preferred_camera_dist = 10;
    }

    void build() {
        hardware();
        frame();
        climb();
        platform();
        cab();
        roof();
        mast();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        ground();
        asset.estimated_mass_kg = 9400 + 620 * deck;
        complete();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "fire_lookout_tower";
    out.category = "structure.landmark";
    out.meshes.reserve(32);
    Lookout lookout{{out, seed, env}, clampf(params.get_float("height", 16), 13, 19)};
    lookout.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("fire_lookout_tower", "structure.landmark",
                    "Timber and steel-braced fire lookout with switchback stairs, catwalk, shuttered window cab and Osborne firefinder",
                    generate)
