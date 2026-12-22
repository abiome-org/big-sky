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

struct Mausoleum : Workshop {
    float age;
    static constexpr float hx = 2.25f, hy = 2.75f;     // Half extents of the walls.
    static constexpr float riser = .17f, tread = .32f, floor = 3 * riser;
    static constexpr float dado = floor + .42f, course = .43f, wall_top = dado + 6 * course;
    static constexpr float door_half = .74f, door_top = dado + 4 * course;
    static constexpr float shelf = wall_top + .70f, pitch = .80f / 2.55f;
    static constexpr float back = -1.2f;               // The tomb stands behind the middle of its plot.
    static constexpr float plot_x = 5.9f, plot_y = 6.05f, gate = 1.02f, curb = .15f;
    Mat4 home = at(0, back, 0);

    PartId plinth = asset.register_part("Stepped plinth", "building.foundation");
    PartId walls = asset.register_part("Granite ashlar", "building.wall");
    PartId orders = asset.register_part("Fluted pilasters", "building.column");
    PartId trim = asset.register_part("Entablature and pediment", "building.trim");
    PartId roofing = asset.register_part("Granite roof slabs", "building.roof");
    PartId doors = asset.register_part("Bronze doors", "building.door");
    PartId vault = asset.register_part("Vault interior", "building.interior");
    PartId urns = asset.register_part("Urns and planting", "garden.planter");
    PartId stones = asset.register_part("Headstones", "monument.headstone");
    PartId fencing = asset.register_part("Wrought-iron fence", "structure.fence");
    PartId kerb = asset.register_part("Granite kerb and piers", "structure.curb");
    PartId walk = asset.register_part("Gravel walk", "ground.path");
    PartId lawn = asset.register_part("Trimmed grass", "vegetation.grass");
    PartId litter = asset.register_part("Leaf litter", "vegetation.litter");

    MaterialId granite = finish(B::SierraGranite, "tooled_grey_granite", {.285f, .275f, .25f}, .33f, .72f, {.115f, .108f, .088f});
    MaterialId dressed = finish(B::LimeMortar, "rubbed_grey_granite", {.285f, .274f, .246f}, .33f, .7f, {.12f, .112f, .092f});
    MaterialId weathered = finish(B::SierraGraniteMossy, "lichened_granite", {.215f, .21f, .185f}, .29f, .86f, {.10f, .10f, .072f});
    MaterialId rose = finish(B::SierraGranite, "rose_granite", {.26f, .165f, .135f}, .30f, .6f, {.10f, .08f, .062f});
    MaterialId charcoal = finish(B::SierraGranite, "polished_dark_granite", {.045f, .047f, .05f}, .07f, .17f, {.07f, .068f, .055f});
    MaterialId marble = finish(B::LimeMortar, "sugared_marble", {.47f, .46f, .42f}, .54f, .82f, {.085f, .086f, .066f});
    MaterialId bronze = finish(B::DarkPaintedWood, "statuary_bronze", {.080f, .052f, .029f}, .12f, .42f, {.085f, .17f, .135f});
    MaterialId bright = finish(B::GalvanizedSteel, "handled_bronze", {.33f, .20f, .085f}, .44f, .34f, {.09f, .13f, .10f});
    MaterialId iron = finish(B::DarkPaintedWood, "ironwork_black", {.017f, .018f, .018f}, .03f, .5f, {.125f, .046f, .018f});
    MaterialId gravel = finish(B::GravelRoad, "pea_gravel/ground", {.23f, .20f, .155f}, .30f, .95f, {.12f, .105f, .08f});
    MaterialId pebble = finish(B::SierraGranite, "gravel_chip/ground", {.33f, .285f, .22f}, .40f, .9f, {.15f, .13f, .1f});
    MaterialId turf = finish(B::MossLichen, "churchyard_turf/ground", {.100f, .114f, .058f}, .40f, .95f, {.08f, .07f, .035f});
    MaterialId yew = finish(B::LiveGrass, "yew_leaf", {.022f, .046f, .018f}, .40f, .5f, {.09f, .06f, .03f});
    MaterialId petal = finish(B::LiveGrass, "white_petal", {.60f, .58f, .53f}, .62f, .65f, {.25f, .2f, .12f});
    MaterialId blush = finish(B::LiveGrass, "rose_petal", {.42f, .06f, .09f}, .56f, .6f, {.2f, .1f, .05f});
    MaterialId dead = finish(B::DryGrass, "oak_litter", {.235f, .105f, .035f}, .42f, .8f, {.12f, .07f, .03f});
    static constexpr MaterialId glass = mat_id(B::ArchitecturalGlass), dark = mat_id(B::DarkInterior);

    // Faces run 0 front, 1 left, 2 rear, 3 right, seen with the door towards you at +Y.
    Mat4 face(int side, float z = 0) const { return home * yaw(side * kHalfPi) * at(0, side % 2 ? hx : hy, z); }
    static float half(int side) { return side % 2 ? hy : hx; }
    // Outline (across, up) extruded backwards from the plane y = front.
    static Mat4 upright(float front) { return Mat4::from_basis(X, Z, -Y, {0, front, 0}); }

    // Mitred moulding round the building. Profile points are (projection from the wall, height).
    Mesh moulding(std::vector<Vec2> profile, MaterialId mat, PartId part) const {
        for (auto& p : profile) p.x = (1 + p.x) / .70710678f;
        Mesh m = lathe(profile, 4, mat, part, true);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            for (Vec3* v : {&m.positions[i], &m.normals[i]}) *v = yaw(kPi / 4).transform_vector(*v);
            Vec3& p = m.positions[i];
            p.x += std::copysign(hx - 1, p.x);
            p.y += std::copysign(hy - 1, p.y);
        }
        geom_ops::compute_tangents(m);
        return m;
    }

    void steps() {
        auto a = group("Stepped plinth", plinth, home);
        a.box({0, 0, -.2f}, {2 * hx + .3f, 2 * hy + .3f, 1.3f}, granite, .01f);
        for (int tier = 0; tier < 3; ++tier) {
            float reach = .30f + tread * (2 - tier), top = riser * (tier + 1), base = tier ? top - riser - .02f : -.55f;
            for (int side = 0; side < 4; ++side) {
                auto f = a.as(plinth).local(yaw(side * kHalfPi) * at(0, side % 2 ? hx : hy, 0));
                // Front and rear stones run through at the corners.
                float run = half(side) + (side % 2 ? reach - .62f : reach);
                int n = int(std::round(2 * run / 1.25f));
                for (int i = 0; i < n; ++i) {
                    Rng r(seed.child("step", tier * 64 + side * 16 + i));
                    float w = 2 * run / n, tone = r.range(-.6f, .6f), settle = r.range(-.004f, .003f) * (1 + age);
                    f.box({-run + (i + .5f) * w, reach - .31f, (top + base) / 2 + settle}, {w - .005f, .62f, top - base}, tier == 2 ? dressed : granite, .012f, tone);
                }
            }
        }
    }

    // Running bond. `gap` is an opening centred on the wall between two heights.
    void ashlar(int side, float gap, float gap_lo, float gap_hi) {
        auto f = group("Ashlar walls", walls, face(side));
        float run = half(side) - (side % 2 ? .30f : 0);
        for (int j = -1; j < 6; ++j) {
            bool base = j < 0;
            float lo = base ? floor : dado + j * course, hi = base ? dado : lo + course, out = base ? .05f : 0;
            int n = int(std::round(2 * run / .92f));
            float w = 2 * run / n;
            for (int i = 0; i <= n; ++i) {
                Rng r(seed.child("ashlar", side * 256 + (j + 1) * 16 + i));
                float x0 = -run + (i - (j & 1 ? .5f : 0)) * w, x1 = std::min(run, x0 + w), tone = r.range(-.7f, .7f), proud = r.range(-.002f, .002f);
                x0 = std::max(-run, x0);
                auto lay = [&](float p, float q) {
                    if (q - p > .03f) f.box({(p + q) / 2, out + proud - .15f, (lo + hi) / 2}, {q - p - .005f, .30f, hi - lo - .005f}, granite, base ? .012f : .009f, tone);
                };
                if (hi > gap_lo + .01f && lo < gap_hi - .01f) {
                    lay(x0, std::min(x1, -gap));
                    lay(std::max(x0, gap), x1);
                } else {
                    lay(x0, x1);
                }
            }
        }
        // Pointing shows behind the joints.
        for (float s : {-1.f, 1.f}) f.box({s * (gap + run) / 2, -.16f, (floor + wall_top) / 2}, {run - gap - .02f, .28f, wall_top - floor}, mat_id(B::LimeMortar), 0);
        if (gap_hi < wall_top) f.box({0, -.16f, (gap_hi + wall_top) / 2 + .01f}, {2 * gap + .1f, .28f, wall_top - gap_hi - .02f}, mat_id(B::LimeMortar), 0);
        if (gap_lo > floor && gap > 0) f.box({0, -.16f, (gap_lo + floor) / 2}, {2 * gap + .1f, .28f, gap_lo - floor - .02f}, mat_id(B::LimeMortar), 0);
    }

    void pilasters() {
        Mesh m;
        m.default_material = dressed;
        m.default_part = orders;
        auto box = [&](float lo, float hi, float w, float d, float e) {
            geom_ops::append_mesh(m, geom_ops::make_beveled_box({w / 2, (d + .04f) / 2, (hi - lo) / 2}, e, dressed, orders), at(0, d / 2 - .02f, (lo + hi) / 2));
        };
        float h = wall_top - dado;
        box(-.42f, .0f, .50f, .15f, .012f);
        box(0, .07f, .47f, .135f, .006f);
        box(.07f, .12f, .445f, .125f, .02f);
        box(.12f, .15f, .41f, .105f, .008f);
        box(.15f, h - .25f, .372f, .065f, .003f);
        constexpr int flutes = 5, facets = 9;
        float z0 = .15f, z1 = h - .25f;
        geom_ops::append_mesh(m, patch(flutes * facets + 2, 18, dressed, orders, [&](float u, float v) {
            float t = clampf((u * (flutes * facets + 2) - 1) / (flutes * facets), 0, 1), s = t * flutes - std::floor(std::min(t, .9999f) * flutes);
            float groove = s > .13f && s < .87f ? std::sqrt(std::max(0.f, 1 - std::pow((s - .5f) / .37f, 2.f))) : 0;
            float z = lerpf(z0, z1, v), end = smoothstep(z0 + .06f, z0 + .13f, z) * smoothstep(z1 - .06f, z1 - .12f, z);
            float y = u == 0 || u == 1 ? .05f : .098f - .021f * groove * end;
            return Vec3{lerpf(.188f, -.188f, t), y, z};
        }));
        box(h - .25f, h - .225f, .40f, .115f, .006f);
        box(h - .225f, h - .14f, .372f, .098f, .003f);
        box(h - .14f, h - .115f, .40f, .115f, .008f);
        box(h - .115f, h - .07f, .435f, .135f, .018f);
        box(h - .07f, h, .475f, .155f, .006f);
        uint32_t id = stock("Fluted pilaster", m, {1.6f, .4f, .35f * wear});
        for (int side = 0; side < 4; ++side)
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("pilaster", side * 2 + (s > 0)));
                place(id, face(side, dado) * at(s * (half(side) - .245f), 0, 0), Vec3(r.range(.93f, 1.05f)));
                if (side == 0) place(id, face(side, dado) * at(s * 1.165f, 0, 0), Vec3(r.range(.93f, 1.05f)));
            }
    }

    // Both slopes of the gable between two planes of y, as one stone each.
    void slopes(Assembly a, float reach, float lift, float thick, float y0, float y1, MaterialId mat, float ease, float tone = 0) {
        auto z = [&](float x) { return shelf + lift + pitch * (2.55f - x); };
        a.put(extrude({{0, z(0)}, {reach, z(reach)}, {reach, z(reach) + thick}, {0, z(0) + thick}}, y1 - y0, ease, mat, a.part), upright(y1), tone);
        a.put(extrude({{-reach, z(reach)}, {0, z(0)}, {0, z(0) + thick}, {-reach, z(reach) + thick}}, y1 - y0, ease, mat, a.part), upright(y1), -tone);
    }

    void crown() {
        auto a = group("Entablature", trim, home);
        float z = wall_top;
        a.put(moulding({{-.3f, z}, {.155f, z}, {.155f, z + .10f}, {.17f, z + .103f}, {.17f, z + .205f}, {.19f, z + .215f}, {.205f, z + .235f}, {.205f, z + .25f}, {.15f, z + .255f},
                        {.15f, z + .47f}, {.165f, z + .48f}, {.175f, z + .50f}, {.175f, z + .565f}, {.20f, z + .575f}, {.225f, z + .60f}, {.33f, z + .605f}, {.33f, z + .60f},
                        {.345f, z + .60f}, {.345f, z + .665f}, {.36f, z + .675f}, {.36f, z + .70f}, {-.3f, z + .70f}, {-.3f, z}}, dressed, trim));
        uint32_t dentil = stock("Dentil", geom_ops::make_beveled_box({.032f, .025f, .031f}, .003f, dressed, trim), {3.6f, .1f, .2f * wear});
        for (int side = 0; side < 4; ++side) {
            int n = int(2 * (half(side) + .17f) / .112f);
            for (int i = 0; i < n; ++i) place(dentil, face(side, z + .533f) * at((i + .5f - .5f * n) * .112f, .195f, 0));
        }
        for (int end : {0, 1}) {
            Assembly g = a.local(yaw(end * kPi));
            float in = 2.2f, top = shelf + pitch * 2.55f;
            g.put(extrude({{-in, shelf - .02f}, {in, shelf - .02f}, {in, shelf + pitch * (2.55f - in)}, {0, top}, {-in, shelf + pitch * (2.55f - in)}}, .32f, 0, granite, trim), upright(hy + .10f));
            slopes(g, 2.32f, -.115f, .06f, hy, hy + .15f, dressed, .008f);
            slopes(g, 2.45f, -.06f, .07f, hy, hy + .22f, dressed, .006f);
            slopes(g, 2.61f, .0f, .10f, hy + .10f, hy + .345f, dressed, .006f);
            slopes(g, 2.63f, .095f, .055f, hy + .10f, hy + .375f, dressed, .015f);
        }
        auto r = group("Roof slabs", roofing, home);
        constexpr int slabs = 5;
        float reach = hy + .33f, step = 2 * reach / slabs;
        for (int i = 0; i < slabs; ++i) {
            Rng q(seed.child("slab", i));
            float y = -reach + i * step;
            slopes(r, 2.64f, .005f, .145f, y + .003f, y + step - .003f, weathered, .010f, q.range(-.5f, .5f));
            if (i) slopes(r, 2.60f, .148f, .035f, y - .055f, y + .055f, dressed, .012f, q.range(-.3f, .3f));
        }
        float ridge = shelf + pitch * 2.55f + .15f;
        r.box({0, 0, ridge - .01f}, {.36f, 2 * reach, .09f}, dressed, .018f);
        r.rod({0, -reach + .02f, ridge + .05f}, {0, reach - .02f, ridge + .05f}, .062f, dressed, 20);

        // Carved palmette: seven flattened lobes on a scrolled seat.
        Mesh leaf;
        leaf.default_material = dressed;
        leaf.default_part = trim;
        Mesh lobe = lathe({{.012f, 0}, {.02f, .05f}, {.034f, .13f}, {.046f, .20f}, {.045f, .245f}, {.03f, .28f}, {0, .297f}}, 14, dressed, trim);
        for (int i = -3; i <= 3; ++i) {
            float size = 1.18f - .13f * std::abs(i);
            geom_ops::append_mesh(leaf, lobe, at(.012f * i, 0, .10f) * Mat4::rotation_y(.40f * i) * Mat4::scale({size, .62f * size, size}));
        }
        for (float s : {-1.f, 1.f})
            geom_ops::append_mesh(leaf, lathe({{0, -.03f}, {.05f, -.03f}, {.062f, -.02f}, {.062f, .02f}, {.05f, .03f}, {.03f, .022f}, {.02f, .036f}, {0, .036f}}, 18, dressed, trim), at(s * .085f, 0, .10f) * Mat4::rotation_x(-kHalfPi));
        geom_ops::append_mesh(leaf, geom_ops::make_beveled_box({.17f, .10f, .03f}, .01f, dressed, trim), at(0, 0, .03f));
        uint32_t palmette = stock("Palmette", leaf, {5, .2f, .4f * wear});
        for (int end : {0, 1}) {
            Mat4 g = home * yaw(end * kPi);
            r.local(yaw(end * kPi)).box({0, hy + .2f, ridge + .06f}, {.44f, .3f, .2f}, dressed, .012f);
            place(palmette, g * at(0, hy + .2f, ridge + .15f) * Mat4::scale(1.5f));
            for (float s : {-1.f, 1.f}) {
                r.local(yaw(end * kPi)).box({s * 2.42f, hy + .2f, shelf + .235f}, {.34f, .3f, .22f}, dressed, .012f);
                place(palmette, g * at(s * 2.42f, hy + .2f, shelf + .34f) * Mat4::scale(1.0f));
            }
        }
        // Laurel wreath in the tympanum.
        Mesh spray;
        spray.default_material = dressed;
        spray.default_part = trim;
        geom_ops::append_mesh(spray, lathe({{0, -.052f}, {.012f, -.036f}, {.019f, -.008f}, {.015f, .024f}, {0, .054f}}, 8, dressed, trim), Mat4::rotation_y(kHalfPi));
        uint32_t laurel = stock("Laurel leaf", spray, {4.6f, .3f, .3f * wear});
        for (int end : {0, 1})
            for (int i = 0; i < 44; ++i)
                for (int k : {-1, 1}) {
                    float t = (i + .5f) / 44 * 2.75f, s = k;
                    float ang = -kHalfPi + s * (t + .12f), fan = (i % 3 - 1) * .45f, d = .205f + .022f * (i % 3 - 1);
                    place(laurel, home * yaw(end * kPi) * at(d * std::cos(ang), hy + .108f, shelf + .33f + d * std::sin(ang)) * Mat4::rotation_y(-(ang + s * (kHalfPi + fan))));
                }
    }

    void portal() {
        Mat4 front = face(0);
        auto w = group("Portal", walls, front);
        float mid = (floor + door_top) / 2, tall = door_top - floor;
        for (float s : {-1.f, 1.f}) w.box({s * (door_half + .12f), -.42f, mid}, {.24f, .36f, tall}, dressed, .006f);
        w.box({0, -.42f, door_top + .11f}, {2 * door_half + .5f, .36f, .22f}, dressed, .006f);
        auto t = w.as(trim);
        for (float s : {-1.f, 1.f}) {
            t.box({s * (door_half + .068f), .012f, mid + .07f}, {.135f, .07f, tall + .14f}, dressed, .008f);
            t.box({s * (door_half + .108f), .025f, mid + .07f}, {.045f, .07f, tall + .14f}, dressed, .012f);
        }
        t.box({0, .013f, door_top + .068f}, {2 * door_half + .24f, .07f, .135f}, dressed, .008f);
        t.box({0, .026f, door_top + .115f}, {2 * door_half + .262f, .07f, .045f}, dressed, .012f);
        t.box({0, .05f, door_top + .19f}, {2 * door_half + .22f, .13f, .08f}, dressed, .012f);
        t.box({0, .075f, door_top + .255f}, {2 * door_half + .28f, .19f, .05f}, dressed, .014f);
        // Blank dedication tablet between the capitals.
        t.box({0, .012f, door_top + .50f}, {1.30f, .05f, .32f}, dressed, .012f, .2f);
        t.box({0, .030f, door_top + .50f}, {1.18f, .03f, .21f}, dressed, .008f, .35f);
        w.box({0, -.22f, floor + .012f}, {2 * door_half, .52f, .06f}, dressed, .008f);

        auto v = group("Vault", vault, home);
        v.box({0, -.05f, (floor + wall_top) / 2}, {2 * hx - .62f, 2 * hy - 1.4f, wall_top - floor - .02f}, dark, 0);

        auto d = group("Bronze doors", doors, front * at(0, -.40f, floor + .045f));
        float height = tall - .05f, width = door_half - .045f;
        for (float s : {-1.f, 1.f}) d.box({s * (door_half - .02f), .03f, height / 2}, {.045f, .10f, height}, bronze, .006f);
        d.box({0, .03f, height - .02f}, {2 * door_half, .10f, .045f}, bronze, .006f);
        std::vector<Vec3> hoop;
        for (int i = 0; i <= 24; ++i) hoop.push_back({std::cos(i * kTwoPi / 24.001f), 0, std::sin(i * kTwoPi / 24.001f)});
        auto ring = [&](Assembly& f, Vec3 c, float radius, float gauge, MaterialId mat) {
            std::vector<Vec3> path;
            for (Vec3 p : hoop) path.push_back(c + p * radius);
            f.put(bar(path, gauge, gauge, Y, mat, doors, 1));
        };
        Mesh stud = lathe({{.017f, -.004f}, {.016f, .004f}, {.010f, .011f}, {0, .014f}}, 12, bronze, doors);
        uint32_t rivet = stock("Bronze stud", stud, {1.4f, .2f, .3f});
        for (float s : {-1.f, 1.f}) {
            auto f = d.local(at(s * (width / 2 + .003f), 0, 0));
            float w0 = width - .006f, hi = height - .05f, split = .86f;
            for (float e : {-1.f, 1.f}) f.box({e * (w0 / 2 - .045f), 0, hi / 2}, {.09f, .055f, hi}, bronze, .005f);
            for (auto [z, h] : {std::pair{.09f, .18f}, {split, .13f}, {hi - .055f, .11f}}) f.box({0, 0, z}, {w0, .055f, h}, bronze, .005f);
            // Lower panel: sunk ground, raised field and a rosette.
            float lo = .18f, top = split - .065f, inner = w0 - .18f;
            f.box({0, -.012f, (lo + top) / 2}, {inner + .02f, .02f, top - lo + .02f}, bronze, 0, -.3f);
            f.box({0, .002f, (lo + top) / 2}, {inner - .07f, .024f, top - lo - .07f}, bronze, .009f, .2f);
            f.box({0, .013f, (lo + top) / 2}, {inner - .15f, .016f, top - lo - .15f}, bronze, .006f, .35f);
            f.put(lathe({{.085f, 0}, {.085f, .010f}, {.07f, .018f}, {.058f, .010f}, {.04f, .012f}, {.025f, .026f}, {0, .03f}}, 24, bronze, doors), at(0, .02f, (lo + top) / 2) * Mat4::rotation_x(-kHalfPi));
            // Upper light: obscured glass behind a grille of bars and linked rings.
            float g0 = split + .065f, g1 = hi - .11f, gm = (g0 + g1) / 2;
            f.pane({0, -.022f, gm}, inner + .02f, g1 - g0 + .02f, 0, glass);
            f.box({0, -.06f, gm}, {inner + .02f, .01f, g1 - g0 + .02f}, dark, 0);
            for (int i = -2; i <= 2; ++i) {
                float x = i * inner / 5;
                f.box({x, 0, gm}, {.015f, .015f, g1 - g0}, bronze, .003f);
                f.put(lathe({{.008f, 0}, {.018f, .02f}, {.014f, .045f}, {.004f, .085f}, {0, .09f}}, 10, bronze, doors), at(x, 0, gm + .12f));
            }
            for (float z : {g0 + .11f, g1 - .11f}) f.box({0, 0, z}, {inner, .017f, .017f}, bronze, .003f);
            for (int i = 0; i < 5; ++i)
                for (float z : {g0 + .055f, g1 - .055f}) ring(f, {(i - 2) * inner / 5, .002f, z}, .043f, .010f, bronze);
            ring(f, {0, .012f, gm}, .115f, .017f, bronze);
            ring(f, {0, .012f, gm}, .082f, .010f, bronze);
            for (int i = 0; i < 9; ++i)
                for (float e : {-1.f, 1.f})
                    place(rivet, front * at(s * (width / 2 + .003f) + e * (w0 / 2 - .045f), -.374f, floor + .045f + .09f + i * (hi - .15f) / 8) * Mat4::rotation_x(-kHalfPi));
            // Ring pull on the meeting stile.
            float px = -s * (w0 / 2 - .045f);
            f.put(lathe({{.034f, 0}, {.034f, .008f}, {.022f, .016f}, {.014f, .034f}, {0, .04f}}, 20, bright, doors), at(px, .027f, split + .16f) * Mat4::rotation_x(-kHalfPi));
            ring(f, {px, .056f, split + .11f}, .052f, .012f, bright);
            for (float z : {.25f, 1.05f, 1.8f}) f.rod({s * (w0 / 2 + .012f), .03f, z - .07f}, {s * (w0 / 2 + .012f), .03f, z + .07f}, .014f, bronze);
        }
        d.box({0, .030f, hi_door(height) / 2}, {.036f, .03f, hi_door(height)}, bronze, .008f);

        // Rear light and side vents.
        auto rear = group("Rear light", doors, face(2, dado + 3 * course));
        rear.pane({0, -.20f, 0}, .74f, .88f, 0, glass);
        rear.box({0, -.26f, 0}, {.74f, .02f, .88f}, dark, 0);
        for (int i = -3; i <= 3; ++i) rear.box({i * .1f, -.12f, 0}, {.016f, .016f, .86f}, bronze, .003f);
        for (int i = -2; i <= 2; ++i) rear.box({0, -.11f, i * .16f}, {.70f, .012f, .018f}, bronze, .003f);
        for (float s : {-1.f, 1.f}) rear.as(trim).box({s * .40f, .01f, 0}, {.11f, .06f, 1.06f}, dressed, .01f);
        rear.as(trim).box({0, .01f, .485f}, {.91f, .06f, .11f}, dressed, .01f);
        rear.as(trim).box({0, .03f, -.475f}, {1.0f, .12f, .09f}, dressed, .012f);
        for (int side : {1, 3})
            for (float s : {-1.f, 1.f}) {
                auto v2 = group("Side vents", doors, face(side, dado + 5.5f * course) * at(s * 1.05f, 0, 0));
                v2.box({0, .004f, 0}, {.40f, .022f, .24f}, bronze, .005f);
                v2.box({0, .012f, 0}, {.33f, .012f, .17f}, dark, 0);
                for (int i = -3; i <= 3; ++i) v2.box({i * .046f, .02f, 0}, {.013f, .014f, .18f}, bronze, .003f);
            }
    }
    static constexpr float hi_door(float height) { return height - .05f; }

    static std::vector<Vec2> urn_profile() {
        return {{.15f, 0}, {.15f, .04f}, {.125f, .055f}, {.07f, .09f}, {.055f, .13f}, {.075f, .16f}, {.075f, .18f}, {.06f, .20f}, {.12f, .235f}, {.19f, .30f},
                {.225f, .39f}, {.225f, .47f}, {.20f, .53f}, {.185f, .56f}, {.21f, .60f}, {.265f, .635f}, {.28f, .655f}, {.27f, .675f}, {.23f, .67f}, {.2f, .62f}, {0, .615f}};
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
    // Round of mown turf, thinning at the rim so that overlapping rounds show no seam.
    uint32_t sod(Seed key, PartId part, float radius, int blades, float height, float straw) {
        Prototype p;
        p.name = "Mown turf";
        p.curves.resize(2);
        for (int k : {0, 1}) {
            p.curves[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            p.curves[k].part = part;
        }
        Rng r(key);
        for (int i = 0; i < blades; ++i) {
            float spin = r.uniform() * kTwoPi, d = radius * std::sqrt(r.uniform()) * (.8f + .2f * r.uniform());
            float x = d * std::cos(spin), y = d * std::sin(spin), h = height * r.range(.55f, 1.1f), t = r.uniform() * kTwoPi;
            float lean = h * r.range(.15f, .8f), w = r.range(.0014f, .003f);
            Vec3 root{x, y, -.008f}, bow{lean * std::cos(t), lean * std::sin(t), 0};
            p.curves[r.chance(straw)].add_strand({root, root + bow * .35f + Z * (.62f * h), root + bow + Z * h}, {w, .85f * w, .0003f}, r.range(-1, .8f));
        }
        return stock(std::move(p));
    }

    // Curled leaf for autumn litter.
    uint32_t dead_leaf(Seed key, PartId part, MaterialId mat) {
        Rng r(key);
        float curl = r.range(.1f, .35f);
        Mesh m = patch(4, 4, mat, part, [&](float u, float v) {
            float w = std::sin(kPi * std::pow(v, .8f)) * .34f, x = (2 * u - 1) * w;
            return Vec3{x, v - .5f, curl * (x * x * 3 + (v - .5f) * (v - .5f)) + .02f};
        });
        m.double_sided = true;
        return stock("Fallen leaf", m, {.5f, 0, .3f});
    }
    struct Grave {
        float x, y;
        int style;
        MaterialId mat;
    };
    std::vector<Grave> graves() const {
        std::vector<Grave> g;
        const int west[] = {0, 3, 1, 6, 4, 2, 5, 1, 0, 6, 2}, east[] = {2, 1, 6, 0, 3, 5, 1, 4, 6, 0, 2};
        const Vec2 spot[] = {{1.85f, 4.55f}, {3.05f, 4.5f}, {4.7f, 4.4f}, {4.05f, 2.35f}, {5.15f, 2.15f}, {4.2f, .25f}, {5.15f, -.05f}, {4.25f, -1.95f}, {5.1f, -2.2f}, {4.15f, -4.35f}, {5.15f, -4.2f}};
        for (int s : {-1, 1})
            for (int i = 0; i < 11; ++i) {
                Rng r(seed.child("grave", i * 2 + (s > 0)));
                float dx = r.range(-.09f, .09f), dy = r.range(-.12f, .12f), pick = r.uniform();
                int style = s < 0 ? west[i] : east[i];
                MaterialId mat = style == 0 || style == 6 ? (pick < .6f ? marble : weathered) : style == 1 ? weathered : style == 3 ? (pick < .5f ? granite : rose) : style == 2 ? (pick < .45f ? charcoal : rose) : style == 5 ? charcoal : granite;
                g.push_back({s * spot[i].x + dx, spot[i].y + dy, style, mat});
            }
        return g;
    }

    void headstones() {
        int index = 0;
        for (const Grave& g : graves()) {
            Rng r(seed.child("stone", index++));
            float old = g.mat == marble || g.mat == weathered ? 1.f : .3f, lean = r.normal() * .035f * old * (.6f + age), roll = r.normal() * .028f * old * (.6f + age);
            float turn = r.range(-.05f, .05f), size = r.range(.9f, 1.1f), tone = r.range(-.4f, .4f), sink = r.range(0, .06f) * old;
            auto a = group("Headstones", stones, at(g.x, g.y, -sink) * yaw(turn) * Mat4::rotation_x(lean) * Mat4::rotation_y(roll) * Mat4::scale(size));
            MaterialId base = g.mat == charcoal || g.mat == rose ? granite : g.mat;
            auto tablet = [&](const std::vector<Vec2>& outline, float thick, float ease, float z, MaterialId mat, float front) { a.put(extrude(outline, thick, ease, mat, stones), at(0, 0, z) * upright(front), tone); };
            auto arch = [](float half, float spring, float rise, int n) {
                std::vector<Vec2> o{{-half, 0}, {half, 0}};
                for (int i = 0; i <= n; ++i) {
                    float t = kPi * i / n;
                    o.push_back({half * std::cos(t), spring + rise * std::sin(t)});
                }
                return o;
            };
            auto rosette = [&](float x, float y, float z, float s) {
                a.put(lathe({{.10f, -.004f}, {.10f, .008f}, {.088f, .014f}, {.075f, .006f}, {.06f, .008f}, {.045f, .016f}, {.03f, .008f}, {.018f, .02f}, {0, .024f}}, 28, g.mat, stones), at(x, y, z) * Mat4::rotation_x(-kHalfPi) * Mat4::scale(s), tone + .3f);
            };
            switch (g.style) {
            case 0: { // Round-headed marble tablet with a raised margin.
                auto o = arch(.27f, .72f, .20f, 16);
                for (auto& p : o) if (p.y == 0) p.y = -.35f;
                tablet(o, .085f, .012f, 0, g.mat, .042f);
                tablet(arch(.215f, .53f, .165f, 16), .02f, .006f, .20f, g.mat, .052f);
                rosette(0, .052f, .73f, .85f);
                break;
            }
            case 1: { // Shouldered colonial profile.
                std::vector<Vec2> o{{-.33f, -.35f}, {.33f, -.35f}, {.33f, .66f}};
                for (int i = 0; i <= 5; ++i) o.push_back({.262f + .068f * std::cos(kPi * i / 5), .66f + .062f * std::sin(kPi * i / 5)});
                for (int i = 0; i <= 14; ++i) o.push_back({.188f * std::cos(kPi * i / 14), .70f + .19f * std::sin(kPi * i / 14)});
                for (int i = 0; i <= 5; ++i) o.push_back({-.262f + .068f * std::cos(kPi * i / 5), .66f + .062f * std::sin(kPi * i / 5)});
                a.put(extrude(o, .10f, .010f, g.mat, stones), upright(.05f), tone);
                rosette(0, .05f, .72f, 1.3f);
                for (float s : {-1.f, 1.f}) {
                    a.box({s * .285f, .052f, .36f}, {.045f, .022f, .56f}, g.mat, .008f, tone);
                    rosette(s * .262f, .05f, .672f, .45f);
                }
                a.box({0, .050f, .09f}, {.52f, .018f, .03f}, g.mat, .006f, tone);
                break;
            }
            case 2: { // Polished serpentine die on a rock-faced base.
                a.box({0, 0, .02f}, {1.06f, .36f, .40f}, base, .025f, tone);
                std::vector<Vec2> o{{-.42f, 0}, {.42f, 0}};
                for (int i = 0; i <= 20; ++i) {
                    float x = .42f - .84f * i / 20;
                    o.push_back({x, .60f + .055f * std::cos(x / .42f * kPi) + .02f});
                }
                a.put(extrude(o, .20f, .012f, g.mat, stones), at(0, 0, .22f) * upright(.10f), tone);
                a.put(extrude({{-.33f, .10f}, {.33f, .10f}, {.33f, .46f}, {-.33f, .46f}}, .012f, .004f, base, stones), at(0, 0, .22f) * upright(.104f), .5f);
                break;
            }
            case 3: { // Obelisk on a stepped die.
                a.box({0, 0, .02f}, {.84f, .84f, .44f}, base, .02f, tone);
                a.box({0, 0, .33f}, {.66f, .66f, .18f}, g.mat, .02f, tone);
                a.box({0, 0, .68f}, {.50f, .50f, .54f}, g.mat, .012f, tone);
                a.box({0, 0, .97f}, {.60f, .60f, .06f}, g.mat, .02f, tone);
                a.box({0, 0, 1.02f}, {.52f, .52f, .06f}, g.mat, .016f, tone);
                a.put(lathe({{.27f, 1.04f}, {.19f, 2.42f}, {0, 2.63f}}, 4, g.mat, stones, true), yaw(kPi / 4), tone);
                for (int k = 0; k < 4; ++k) a.local(yaw(k * kHalfPi)).box({0, .25f, .68f}, {.36f, .02f, .40f}, g.mat, .007f, tone + .3f);
                break;
            }
            case 4: { // Latin cross on Calvary steps.
                for (int k = 0; k < 3; ++k) a.box({0, 0, .02f + .16f * k}, {.86f - .2f * k, .62f - .15f * k, k ? .16f : .30f}, base, .016f, tone);
                a.box({0, 0, 1.02f}, {.155f, .13f, 1.30f}, g.mat, .016f, tone);
                a.box({0, 0, 1.30f}, {.66f, .128f, .155f}, g.mat, .016f, tone);
                rosette(0, .064f, 1.30f, .8f);
                break;
            }
            case 5: { // Slant marker.
                a.box({0, 0, 0}, {.90f, .56f, .22f}, base, .02f, tone);
                Mat4 across = Mat4::from_basis(Y, Z, X, {-.36f, 0, .10f});
                a.put(extrude({{-.20f, 0}, {.20f, 0}, {.20f, .10f}, {-.06f, .46f}, {-.20f, .46f}}, .72f, .01f, g.mat, stones), across, tone);
                break;
            }
            default: { // Pointed Gothic tablet set in a socket stone.
                a.box({0, 0, -.02f}, {.78f, .30f, .28f}, base, .02f, tone);
                auto gothic = [](float h, float spring) {
                    std::vector<Vec2> o{{-h, 0}, {h, 0}};
                    for (int i = 0; i <= 10; ++i) { float t = i * kPi / 30; o.push_back({-h + 2 * h * std::cos(t), spring + 2 * h * std::sin(t)}); }
                    for (int i = 9; i >= 0; --i) { float t = i * kPi / 30; o.push_back({h - 2 * h * std::cos(t), spring + 2 * h * std::sin(t)}); }
                    return o;
                };
                tablet(gothic(.27f, .62f), .11f, .012f, .11f, g.mat, .055f);
                tablet(gothic(.205f, .50f), .02f, .007f, .19f, g.mat, .066f);
                rosette(0, .066f, .82f, .75f);
            }
            }
        }
    }

    Mesh railing(float length, bool leaf) {
        Mesh m;
        m.default_material = iron;
        m.default_part = fencing;
        auto box = [&](Vec3 c, Vec3 s, float e) { geom_ops::append_mesh(m, geom_ops::make_beveled_box(s * .5f, e, iron, fencing), Mat4::translation(c)); };
        float top = 1.12f;
        for (float z : {.10f, top - .17f, top}) box({0, 0, z}, {length, .034f, .014f}, .002f);
        Mesh spear = lathe({{.007f, 0}, {.013f, .012f}, {.008f, .026f}, {.012f, .045f}, {.021f, .075f}, {.013f, .12f}, {.002f, .175f}, {0, .177f}}, 8, iron, fencing);
        std::vector<Vec3> loop;
        for (int i = 0; i <= 12; ++i) loop.push_back({.052f * std::cos(i * kTwoPi / 12.001f), 0, .052f * std::sin(i * kTwoPi / 12.001f)});
        Mesh ring = bar(loop, .010f, .010f, Y, iron, fencing, 1);
        int n = int(std::round(length / .128f));
        float gap = length / n;
        for (int i = 0; i < n; ++i) {
            float x = (i + .5f - .5f * n) * gap;
            // Alternate dog bars stop below the frieze.
            box({x, 0, top / 2 + .02f}, {.014f, .014f, top - .02f}, .002f);
            geom_ops::append_mesh(m, spear, at(x, 0, top + .02f));
            if (i + 1 < n) {
                geom_ops::append_mesh(m, ring, at(x + gap / 2, 0, top - .085f));
                box({x + gap / 2, 0, .22f}, {.011f, .011f, .26f}, .002f);
                geom_ops::append_mesh(m, spear, at(x + gap / 2, 0, .34f) * Mat4::scale({.8f, .8f, .55f}));
            }
        }
        if (leaf) {
            for (float s : {-1.f, 1.f}) box({s * (length / 2 - .01f), 0, top / 2 + .03f}, {.028f, .028f, top + .02f}, .004f);
            Vec3 a{-length / 2, 0, .12f}, b{length / 2, 0, top - .19f};
            geom_ops::append_mesh(m, bar({a, (a + b) * .5f + Vec3{0, .004f, 0}, b}, .02f, .010f, Y, iron, fencing, 1));
        }
        return m;
    }

    void enclosure() {
        auto k = group("Kerb", kerb);
        auto line = [&](Vec3 a, Vec3 b, int key) {
            float len = length(b - a);
            int n = int(std::round(len / 1.45f));
            Vec3 d = (b - a) / float(n);
            Mat4 along = Mat4::from_basis(normalize(d), cross(Z, normalize(d)), Z, {});
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("kerb", key * 32 + i));
                float tone = r.range(-.5f, .5f), heave = r.range(-.008f, .006f) * (.5f + age);
                k.put(geom_ops::make_beveled_box({length(d) / 2 - .003f, .11f, .27f}, .016f, granite, kerb), Mat4::translation(a + d * (i + .5f) + Z * (curb - .27f + heave)) * along, tone);
            }
        };
        float px = plot_x, py = plot_y;
        line({-px, -py, 0}, {px, -py, 0}, 0);
        line({px, -py + .11f, 0}, {px, py - .11f, 0}, 1);
        line({-px, py - .11f, 0}, {-px, -py + .11f, 0}, 2);
        line({-px, py, 0}, {-gate - .24f, py, 0}, 3);
        line({gate + .24f, py, 0}, {px, py, 0}, 4);

        float front = (px - gate - .30f) / 2;
        uint32_t wide = stock("Fence bay", railing(1.96f - .03f, false), {.7f, .3f, .28f * wear}), narrow = stock("Front fence bay", railing(front - .03f, false), {.7f, .3f, .28f * wear});
        uint32_t leaf = stock("Gate leaf", railing(gate - .05f, true), {.7f, .3f, .28f * wear});
        Mesh post = lathe({{.034f, -.05f}, {.034f, .08f}, {.026f, .10f}, {.026f, 1.10f}, {.034f, 1.11f}, {.036f, 1.13f}, {.026f, 1.15f}, {.018f, 1.18f}, {.030f, 1.205f}, {.040f, 1.24f}, {.032f, 1.275f}, {.012f, 1.295f}, {.007f, 1.35f}, {0, 1.375f}}, 16, iron, fencing);
        uint32_t upright_ = stock("Fence post", post, {.7f, .3f, .28f * wear});
        for (int i = 0; i <= 6; ++i) {
            float t = i / 6.f;
            for (float s : {-1.f, 1.f}) {
                place(upright_, at(s * px, lerpf(-py, py, t), curb));
                if (i < 6) place(wide, at(s * px, lerpf(-py, py, (i + .5f) / 6), curb) * yaw(kHalfPi) * Mat4::scale({2 * py / 6 / 1.96f, 1, 1}));
            }
            if (i > 0 && i < 6) place(upright_, at(lerpf(-px, px, t), -py, curb));
            if (i < 6) place(wide, at(lerpf(-px, px, (i + .5f) / 6), -py, curb) * Mat4::scale({2 * px / 6 / 1.96f, 1, 1}));
        }
        for (float s : {-1.f, 1.f}) {
            for (int i : {0, 1}) place(narrow, at(s * (gate + .30f + (i + .5f) * front), py, curb));
            place(upright_, at(s * (gate + .30f + front), py, curb));
            auto p = k.local(at(s * (gate + .12f), py, 0));
            p.box({0, 0, -.12f}, {.50f, .50f, .80f}, granite, .018f, .2f);
            p.box({0, 0, .81f}, {.38f, .38f, 1.10f}, granite, .012f, -.1f);
            for (int q = 0; q < 4; ++q) p.local(yaw(q * kHalfPi)).box({0, .19f, .84f}, {.25f, .016f, .82f}, dressed, .007f, .2f);
            p.box({0, 0, 1.39f}, {.46f, .46f, .07f}, dressed, .022f);
            p.put(lathe({{.32f, 1.42f}, {.32f, 1.46f}, {.10f, 1.56f}, {.07f, 1.56f}}, 4, dressed, kerb, true), yaw(kPi / 4));
            p.put(lathe({{.075f, 1.54f}, {.06f, 1.57f}, {.09f, 1.60f}, {.135f, 1.655f}, {.15f, 1.72f}, {.135f, 1.785f}, {.085f, 1.84f}, {0, 1.862f}}, 28, dressed, kerb));
            Rng r(seed.child("gate", s > 0));
            float swing = r.range(1.75f, 2.05f);
            // Leaves stand open against the lawn outside.
            place(leaf, at(s * (gate - .08f), py + .05f, .05f) * yaw(s > 0 ? swing : -swing) * at(-s * (gate - .05f) / 2, 0, 0));
        }
    }

    static bool gravelled(float x, float y, float margin) {
        bool lane = std::abs(x) < .92f + margin && y > 2 && y < 8.6f + margin;
        bool apron = std::abs(x) < hx + .30f + 2 * tread + .42f + margin && std::abs(y - back) < hy + .30f + 2 * tread + .42f + margin;
        return lane || apron;
    }

    void ground() {
        auto a = group("Gravel walk", walk);
        a.put(patch(150, 230, gravel, walk, [&](float u, float v) {
            float x = lerpf(-3.8f, 3.8f, u), y = lerpf(back - 4.3f, 8.8f, v);
            bool open = gravelled(x, y, .03f);
            Vec3 p{x, y, 0};
            float worn = .02f * std::exp(-x * x / .12f) * (y > 2);
            return Vec3{x, y, open ? .022f - worn + .010f * fbm(p * 2.3f + drift, 3) + .005f * gradient_noise(p * 23) : -.10f};
        }));
        std::array<uint32_t, 3> chips;
        for (int i = 0; i < 3; ++i) chips[i] = clast(seed.child("chip", i), pebble, walk, 1);
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("pebble", i));
            float x = r.range(-3.7f, 3.7f), y = r.range(back - 4.2f, 8.65f), size = r.range(.007f, .017f), spin = r.uniform() * kTwoPi, tone = r.range(.45f, 1.35f), warm = r.range(.9f, 1.12f);
            if (!gravelled(x, y, .01f) || (std::abs(x) < 3.1f && std::abs(y - back) < 3.6f)) continue;
            place(chips[i % 3], at(x, y, .024f - .02f * std::exp(-x * x / .12f) * (y > 2)) * yaw(spin) * Mat4::scale({size, size * .8f, size * .6f}), Vec3{tone * warm, tone, tone / warm});
        }
        uint32_t sett = stock("Granite edging", geom_ops::make_beveled_box({.135f, .045f, .11f}, .012f, granite, walk), {.05f, .1f, .2f});
        for (int i = 0; i < 24; ++i)
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("sett", i * 2 + (s > 0)));
                float y = 3.02f + i * .28f, sag = r.range(-.09f, -.065f), skew = kHalfPi + r.range(-.04f, .04f), tone = r.range(.75f, 1.1f);
                if (std::abs(y - plot_y) > .3f) place(sett, at(s * .96f, y, sag) * yaw(skew), Vec3(tone));
            }

        auto g = group("Turf bed", lawn);
        g.put(patch(130, 130, turf, lawn, [&](float u, float v) {
            float x = lerpf(-15, 15, u), y = lerpf(-15, 15, v), d = length(Vec2{x, y});
            return Vec3{x, y, gravelled(x, y, .05f) ? -.08f : .012f + .012f * fbm(Vec3{x, y, 0} * 1.2f + drift, 3) - .2f * smoothstep(10, 15, d + fbm(Vec3{x, y, 0} * .4f, 2))};
        }));
        for (size_t i = 0; i < g.mesh.positions.size(); ++i) g.mesh.attrs[i].color_jitter = clampf(1.2f * fbm(g.mesh.positions[i] * .7f + drift, 3), -1, 1);

        float dry = saturate(cured() - .2f);
        // Four densities let the lawn thin out instead of ending at an edge.
        std::array<uint32_t, 12> sods;
        const int blades[] = {2600, 1100, 420, 130};
        for (int i = 0; i < 12; ++i) sods[i] = sod(seed.child("sod", i), lawn, .42f + .06f * (i / 3), blades[i / 3], .050f, saturate(dry + .05f * (i % 3)));
        std::array<uint32_t, 3> edges;
        for (int i = 0; i < 3; ++i) edges[i] = tuft(seed.child("edge", i), lawn, 34, .055f, .12f, saturate(dry + .06f));
        for (int j = -48; j <= 48; ++j)
            for (int i = -48; i <= 48; ++i) {
                Rng r(seed.child("lawn", (j + 60) * 200 + i + 60));
                float x = (i + r.range(-.4f, .4f)) * .33f, y = (j + r.range(-.4f, .4f)) * .33f, d = length(Vec2{x, y}), tone = r.range(.86f, 1.02f);
                float patchy = fbm(Vec3{x, y, 0} * .35f + drift, 3), spin = r.uniform() * kTwoPi, keep = r.uniform();
                int kind = r.range_int(0, 2);
                if (gravelled(x, y, .40f) || keep < smoothstep(11, 16, d + 3 * patchy)) continue;
                // The mown sward pales into the rougher grass outside the fence.
                float rough = smoothstep(7.5f, 15, d + 2 * patchy);
                tone *= 1 + .16f * patchy + .3f * rough;
                int sparse = std::min(3, int(4.6f * smoothstep(7, 14, d + 2.5f * patchy + 1.5f * keep)));
                place(sods[3 * sparse + kind], at(x, y, .008f) * yaw(spin) * Mat4::scale({1, 1, (1 + .6f * rough) * (1 - .7f * env.snow_load)}), Vec3{tone * (1 + .2f * patchy + .2f * rough), tone, tone * .92f});
            }
        auto fringe = [&](float x, float y, Rng& r) {
            float size = r.range(.4f, .9f), spin = r.uniform() * kTwoPi, tone = r.range(.75f, 1.1f);
            int kind = r.range_int(0, 2);
            if (!gravelled(x, y, .012f)) place(edges[kind], at(x, y, .004f) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), Vec3(tone));
        };
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("verge", i));
            float x = r.range(-4.4f, 4.4f), y = r.range(back - 4.8f, 9.1f);
            if (gravelled(x, y, .46f)) fringe(x, y, r);
        }
        // The mower leaves a ragged margin against the kerb and the stones.
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("kerb-grass", i));
            float t = r.range(-1, 1), off = r.range(.12f, .19f) * (r.chance(.5f) ? 1 : -1), sign = r.chance(.5f) ? 1 : -1;
            if (r.chance(.5f)) fringe(sign * (plot_x + off), t * plot_y, r);
            else fringe(t * plot_x, sign * (plot_y + off), r);
        }
        int index = 0;
        std::array<uint32_t, 2> bouquet{shrub(seed.child("posy", 0), urns, petal, .16f, 16, .8f), shrub(seed.child("posy", 1), urns, blush, .16f, 14, .8f)};
        uint32_t foliage = shrub(seed.child("posy-leaf", 0), urns, yew, .2f, 22, .85f);
        bool flowering = env.snow_load < .3f && env.burn_severity < .3f;
        for (const Grave& s : graves()) {
            Rng r(seed.child("margin", index));
            for (int i = 0; i < 46; ++i) {
                float t = r.uniform() * kTwoPi, c = std::cos(t), n = std::sin(t), k = r.range(1, 1.2f) / std::max(std::abs(c) / .46f, std::abs(n) / (s.style == 3 ? .44f : .24f));
                fringe(s.x + c * k, s.y + n * k, r);
            }
            float size = r.range(.13f, .19f), dx = r.range(-.2f, .2f);
            bool tended = r.chance(.36f);
            if (tended && flowering) {
                Mat4 xf = at(s.x + dx, s.y + .42f, .01f) * Mat4::scale(size);
                place(foliage, xf);
                place(bouquet[index % 2], xf * at(0, 0, .16f));
            }
            ++index;
        }

        // Urns on pedestals flank the steps, with clipped yews behind them.
        std::array<uint32_t, 2> globe{shrub(seed.child("yew", 0), urns, yew, .075f, 330, .62f), shrub(seed.child("yew", 1), urns, yew, .075f, 330, .62f)};
        uint32_t trailing = shrub(seed.child("fern", 0), urns, yew, .13f, 60, .9f);
        float front = back + hy + .30f + 2 * tread;
        auto u = group("Urns", urns);
        for (float s : {-1.f, 1.f}) {
            auto p = u.local(at(s * 1.62f, front - .26f, 0));
            p.box({0, 0, .02f}, {.62f, .62f, .78f}, granite, .014f, .15f * s);
            p.box({0, 0, .43f}, {.70f, .70f, .08f}, dressed, .02f);
            p.box({0, 0, .50f}, {.42f, .42f, .08f}, dressed, .016f);
            p.put(lathe(urn_profile(), 36, dressed, urns), at(0, 0, .53f) * Mat4::scale(1.1f));
            Mat4 rim = at(s * 1.62f, front - .26f, 1.19f);
            place(trailing, rim * Mat4::scale({.36f, .36f, .34f}));
            if (flowering) place(bouquet[0], rim * at(0, 0, .06f) * Mat4::scale({.32f, .32f, .33f}));
            place(globe[s > 0], at(s * 2.72f, front + .72f, 0) * yaw(s) * Mat4::scale({.80f, .80f, .92f}));
        }

        float falling = smoothstep(.58f, .74f, env.season) * (1 - smoothstep(.86f, 1, env.season));
        std::array<uint32_t, 3> leaves;
        for (int i = 0; i < 3; ++i) leaves[i] = dead_leaf(seed.child("leaf", i), litter, dead);
        for (int i = 0; i < int(130 + 4000 * falling); ++i) {
            Rng r(seed.child("fall", i));
            Vec2 q = r.disk() * 10.f;
            float size = r.range(.045f, .09f), spin = r.uniform() * kTwoPi, tip = r.range(-.4f, .4f), red = r.range(.6f, 1.3f), tone = r.range(.6f, 1.3f);
            float inx = hx + .3f + 2 * tread - std::abs(q.x), iny = hy + .3f + 2 * tread - std::abs(q.y - back), in = std::min(inx, iny);
            // Some lie on the steps. None lie inside the walls.
            if (in > .9f) continue;
            float z = in > 0 ? riser * std::min(3.f, std::ceil(in / tread)) + .004f : gravelled(q.x, q.y, 0) ? .032f : .05f;
            place(leaves[i % 3], at(q.x, q.y, z) * yaw(spin) * Mat4::rotation_x(in > 0 ? 0 : tip) * Mat4::scale(size), Vec3{tone, tone * red * .8f, tone});
        }
        CutoutVolume pad;
        pad.half_extents = {12, 12, 1};
        pad.blend_width = 7;
        asset.cutouts.push_back(pad);
        auto& h = asset.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 12;
        h.patch_radius = 42;
        h.slope_deg = .5f;
        h.relief_amplitude = .25f;
        h.grass_density = 3;
        h.preferred_target_z = 2.2f;
        h.preferred_camera_dist = 10;
    }

    void build() {
        steps();
        ashlar(0, door_half, floor, door_top);
        ashlar(1, 0, wall_top, wall_top);
        ashlar(2, .35f, dado + 2 * course, dado + 4 * course);
        ashlar(3, 0, wall_top, wall_top);
        pilasters();
        crown();
        portal();
        headstones();
        enclosure();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        ground();
        asset.estimated_mass_kg = 1.6e5;
        complete();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cemetery_mausoleum_plot";
    out.category = "structure.landmark";
    out.meshes.reserve(32);
    Mausoleum mausoleum{{out, seed, env}, clampf(params.get_float("age", saturate(env.age)), 0, 1)};
    mausoleum.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cemetery_mausoleum_plot", "structure.landmark",
                    "Neoclassical granite family mausoleum with bronze doors in an iron-fenced plot of weathered headstones and trimmed turf",
                    generate)
