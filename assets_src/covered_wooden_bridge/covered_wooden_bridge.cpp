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

struct Crossing : Workshop {
    float half;                  // Half the housed span.
    static constexpr int panels = 10;
    static constexpr float truss = 2.35f, wall = 2.74f, chord = -.66f, plate = 4.66f, floor = .17f;
    static constexpr float pitch = .85f, eave = 3.38f, crown = plate + .13f + pitch * wall;
    static constexpr float bed_level = -3.05f, stage = -2.74f;
    float toe = half - 1.25f;    // Stream face of each abutment.

    PartId timber = asset.register_part("Howe trusses", "bridge.truss");
    PartId rods = asset.register_part("Tension rods and castings", "bridge.hardware");
    PartId decking = asset.register_part("Floor beams and plank deck", "bridge.deck");
    PartId siding = asset.register_part("Board siding", "building.wall");
    PartId portal = asset.register_part("Portal framing", "bridge.portal");
    PartId roofing = asset.register_part("Shingle roof", "building.roof");
    PartId masonry = asset.register_part("Dry-laid abutments", "bridge.abutment");
    PartId road = asset.register_part("Gravel approaches", "road.gravel");
    PartId barrier = asset.register_part("Approach rails", "road.guardrail");
    PartId stream = asset.register_part("Creek", "water.stream");
    PartId alluvium = asset.register_part("Gravel bars", "terrain.sediment");
    PartId cobbles = asset.register_part("Boulders and riprap", "terrain.rock");
    PartId grass = asset.register_part("Bank grasses", "vegetation.grass");
    PartId brush = asset.register_part("Alder scrub", "vegetation.shrub");

    MaterialId hewn = finish(B::WeatheredTimber, "sheltered_spruce", {.205f, .138f, .082f}, .36f, .8f, {.10f, .08f, .058f});
    MaterialId gray = finish(B::WeatheredTimber, "silvered_pine", {.20f, .172f, .138f}, .31f, .87f, {.095f, .085f, .068f});
    MaterialId planking = finish(B::WeatheredTimber, "worn_deck", {.225f, .182f, .13f}, .33f, .84f, {.12f, .10f, .075f});
    MaterialId white = finish(B::DarkPaintedWood, "portal_white", {.58f, .56f, .49f}, .62f, .62f, {.22f, .18f, .13f});
    MaterialId shake = finish(B::WeatheredTimber, "mossy_shingle", {.118f, .106f, .092f}, .24f, .9f, {.066f, .076f, .042f});
    MaterialId iron = finish(B::RustedSteel, "forged_rod", {.085f, .046f, .029f}, .12f, .68f, {.16f, .06f, .025f});
    MaterialId ridge = finish(B::GalvanizedSteel, "ridge_flashing", {.24f, .25f, .25f}, .24f, .52f, {.17f, .075f, .035f});
    MaterialId fieldstone = finish(B::SierraGranite, "quarried_schist", {.185f, .175f, .16f}, .235f, .8f, {.075f, .08f, .05f});
    MaterialId leaf = finish(B::LiveGrass, "alder_leaf", {.048f, .092f, .030f}, .48f, .5f, {.12f, .08f, .03f});
    MaterialId beamed = level(hewn, "sheltered_beam"), rail = level(gray, "silvered_rail");
    // The renderer keeps standing water films off materials named as ground cover.
    MaterialId turf = finish(B::MossLichen, "creek_turf/ground", {.112f, .124f, .068f}, .42f, .95f, {.10f, .08f, .04f});
    MaterialId silt = finish(B::SierraSoil, "bank_silt/ground", {.088f, .066f, .044f}, .15f, .93f, {.07f, .06f, .035f});
    MaterialId gravel = finish(B::GravelRoad, "river_gravel/ground", {.142f, .128f, .109f}, .18f, .9f, {.09f, .08f, .055f});
    std::array<uint32_t, 5> blocks{};
    uint32_t shingle = 0, nut = 0;

    // Painted face of a board, with its film worn to bare pine at the splash line, along
    // the grain and where nails have wept. `top` and `bottom` may be cut on a slope.
    struct Cut {
        float x0, x1, b0, b1, t0, t1;
    };
    Mesh paint(Cut c, float tone, Seed key) const {
        Rng r(key);
        Vec3 offset = r.unit_sphere() * 37;
        float exposure = r.range(-.12f, .22f);
        constexpr float edge = .0045f;
        int rows = std::max(3, int((.5f * (c.t0 + c.t1 - c.b0 - c.b1)) / .3f));
        Mesh m = patch(9, rows, gray, siding, [&](float u, float v) {
            float s = 1 - u;
            return Vec3{lerpf(c.x0 + edge, c.x1 - edge, s), .0012f, lerpf(lerpf(c.b0, c.b1, s) + edge, lerpf(c.t0, c.t1, s) - edge, v)};
        });
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            float grain = gradient_noise(offset + p * Vec3{52, 1, .9f}) + .6f * gradient_noise(offset + p * Vec3{17, 1, 2.6f});
            float base = std::exp(-2.2f * std::max(0.f, p.z - chord));
            float bare = smoothstep(.34f, .86f, (.22f + exposure + .95f * grain) * (.45f + wear) + .8f * base * (.4f + wear));
            float fade = r.range(.93f, 1.06f) * (1 + .18f * tone);
            Vec3 red = Vec3{.112f, .0165f, .0125f} * fade, wood{.172f, .146f, .118f};
            m.vertex_albedo.push_back({lerp(red, wood, bare), lerpf(.31f, .32f, bare)});
            m.attrs[i].color_jitter = .3f * tone;
        }
        return m;
    }

    void board(Assembly body, Assembly film, Cut c, Seed key, bool painted = true) const {
        if (c.x1 - c.x0 < .03f || std::max(c.t0 - c.b0, c.t1 - c.b1) < .05f) return;
        Rng r(key.child("stock"));
        float tone = r.range(-1, 1), proud = r.range(0, .006f), bow = r.range(-.002f, .002f);
        Mat4 stand = at(0, proud, 0) * Mat4::rotation_x(bow);
        body.put(extrude({{c.x0, c.b0}, {c.x1, c.b1}, {c.x1, c.t1}, {c.x0, c.t0}}, .026f, .003f, gray, siding), stand * Mat4::rotation_x(kHalfPi), .8f * tone);
        if (painted) film.put(paint(c, tone, key), stand);
    }

    void trusses() {
        auto a = group("Howe trusses", timber);
        auto h = group("Rods and angle blocks", rods);
        Mesh m = geom_ops::make_cylinder(.075f, .075f, .012f, 4, 1, iron, rods);
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.036f, .036f, .036f, 6, 1, iron, rods), at(0, 0, .012f));
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.019f, .017f, .085f, 10, 1, iron, rods), at(0, 0, .012f));
        nut = stock("Rod nut and plate", m, {3, .3f, .7f * wear});
        float bay = 2 * half / panels, low = chord + .36f, high = plate - .30f;
        for (int s : {-1, 1}) {
            // Built-up chords: three sticks keyed together with staggered butts.
            for (int k = -1; k <= 1; ++k)
                for (float z : {chord + .18f, plate - .15f}) {
                    float x = -half;
                    int piece = 0;
                    while (x < half - .01f) {
                        Rng r(seed.child("chord", (s + 1) * 100 + (k + 1) * 20 + (z > 0) * 10 + piece));
                        float end = std::min(half, x + (piece ? 6.6f : 3.3f + 1.4f * (k + 1)));
                        a.box({(x + end) / 2, s * truss + k * .125f, z}, {end - x - .006f, .115f, z < 0 ? .36f : .30f}, beamed, .006f, r.range(-.6f, .6f));
                        x = end;
                        ++piece;
                    }
                }
            for (int i = 0; i <= panels; ++i) {
                float x = -half + i * bay;
                if (i == 0 || i == panels) {
                    x += i ? -.16f : .16f;
                    a.box({x, s * truss, (low + high) / 2}, {.28f, .30f, high - low}, hewn, .008f);
                    continue;
                }
                for (int k : {-1, 1}) {
                    float y = s * truss + k * .0625f;
                    h.rod({x, y, chord - .05f}, {x, y, plate + .05f}, .017f, iron, 10);
                    place(nut, at(x, y, plate) * yaw(kPi / 4), Vec3(1));
                    place(nut, at(x, y, chord) * Mat4::rotation_x(kPi) * yaw(kPi / 4), Vec3(1));
                }
                for (auto [z, up] : {std::pair{low, 1.f}, {high, -1.f}})
                    h.put(extrude({{-.2f, 0}, {.2f, 0}, {.06f, .13f}, {-.06f, .13f}}, .32f, .004f, iron, rods),
                          at(x, s * truss + .16f, z) * Mat4::scale({1, 1, up}) * Mat4::rotation_x(kHalfPi));
            }
            for (int i = 0; i < panels; ++i) {
                float x0 = -half + i * bay + .11f, x1 = x0 + bay - .22f;
                bool rising = i < panels / 2; // Main braces lean towards midspan.
                Rng r(seed.child("brace", i + 20 * (s + 1)));
                Vec3 lo{rising ? x0 : x1, s * truss, low + .06f}, hi{rising ? x1 : x0, s * truss, high - .06f};
                for (int k : {-1, 1}) a.beam(lo + Y * (k * .108f), hi + Y * (k * .108f), .095f, .22f, hewn, .006f, r.range(-.7f, .7f));
                a.beam({lo.x, s * truss, hi.z}, {hi.x, s * truss, lo.z}, .095f, .19f, hewn, .006f, r.range(-.7f, .7f));
            }
            // Nailing girts between truss and siding.
            for (float z : {chord + .05f, 1.75f, plate - .05f})
                a.box({0, s * (wall - .085f), z}, {2 * half - .1f, .11f, .14f}, beamed, .004f);
        }
        for (int i = 0; i <= panels; ++i) {
            float x = clampf(-half + i * bay, -half + .12f, half - .12f);
            a.box({x, 0, plate + .08f}, {.2f, 2 * wall - .62f, .2f}, beamed, .008f, .1f * (i % 4 - 2));
            for (int s : {-1, 1}) a.beam({x, s * 2.16f, 3.62f}, {x, s * 1.28f, plate + .03f}, .13f, .15f, hewn, .006f);
            if (i == panels) continue;
            // Lateral X bracing keeps the housing from racking in the wind.
            float next = -half + (i + 1) * bay;
            a.beam({x, -2.1f, plate + .2f}, {next, 2.1f, plate + .2f}, .1f, .1f, hewn, .004f);
            a.beam({x, 2.1f, plate + .14f}, {next, -2.1f, plate + .14f}, .1f, .1f, hewn, .004f);
        }
    }

    void deck() {
        auto a = group("Floor system", decking);
        int beams = int(std::round(2 * half / 1.1f));
        for (int i = 0; i <= beams; ++i)
            a.box({lerpf(-half + .1f, half - .1f, float(i) / beams), 0, chord + .48f}, {.18f, 5.25f, .24f}, beamed, .006f, .14f * (i % 5 - 2));
        for (int i = -3; i <= 3; ++i) a.box({0, i * .66f, -.0f}, {2 * half, .11f, .19f}, hewn, .004f, .1f * i);
        int planks = int(2 * half / .232f);
        for (int i = 0; i < planks; ++i) {
            Rng r(seed.child("plank", i));
            float x = lerpf(-half, half, (i + .5f) / planks), tone = r.range(-.8f, .8f), over = r.range(-.02f, .02f), lift = r.range(-.003f, .003f);
            a.box({x, over, .13f + lift}, {2 * half / planks - .009f, 4.16f, .07f}, planking, .006f, tone);
        }
        // Running boards take the wheels and are replaced piecemeal.
        for (int s : {-1, 1})
            for (int k = 0; k < 4; ++k) {
                float x = -half - .1f;
                for (int n = 0; x < half + .05f; ++n) {
                    Rng r(seed.child("runner", (s + 1) * 200 + k * 20 + n));
                    float end = std::min(half + .1f, x + r.range(2.6f, 4.4f)), tone = r.range(-.9f, .7f);
                    a.box({(x + end) / 2, s * .86f + (k - 1.5f) * .205f, .187f + .002f * (n % 2)}, {end - x - .012f, .198f, .046f}, planking, .006f, tone);
                    x = end;
                }
            }
        for (int s : {-1, 1}) a.box({0, s * 2.0f, .25f}, {2 * half - .3f, .16f, .18f}, beamed, .01f);
    }

    static float arch(float y) { return 3.42f + .62f * std::sqrt(std::max(0.f, 1 - y * y / (2.08f * 2.08f))); }
    static float rake(float y) { return crown - pitch * std::abs(y) - .05f; }

    void housing() {
        auto body = group("Siding boards", siding);
        auto film = group("Barn-red paint", siding);
        const float sill = 2.30f, head = 3.42f;
        std::vector<Rect> windows;
        for (int i = -1; i <= 1; ++i) windows.push_back({i * .6f * half - 1.2f, i * .6f * half + 1.2f, sill, head});
        for (int s : {-1, 1}) {
            Mat4 side = at(0, s * wall, 0) * yaw(s > 0 ? 0 : kPi);
            auto b = body.local(side), f = film.local(side);
            float x = -half;
            for (int i = 0; x < half - .02f; ++i) {
                Seed key = seed.child("side_board", i + 1000 * (s + 1));
                Rng r(key);
                float w = r.range(.19f, .30f), end = x + w > half - .12f ? half : x + w, foot = chord - .1f + r.range(-.02f, .02f);
                bool lost = r.chance(.25f * env.wind_damage);
                std::vector<Rect> run{{x + .002f, end - .002f, foot, plate + .02f}};
                for (auto hole : windows) run = cut(run, hole);
                if (!lost)
                    for (size_t k = 0; k < run.size(); ++k)
                        board(b, f, {run[k].left, run[k].right, run[k].bottom, run[k].bottom, run[k].top, run[k].top}, key.child(k));
                x = end;
            }
            auto trim = b.as(portal);
            for (auto w : windows) {
                float c = (w.left + w.right) / 2;
                trim.local(at(c, .04f, w.bottom - .005f) * Mat4::rotation_x(-.12f)).box({}, {2.62f, .15f, .038f}, gray, .005f);
                trim.box({c, .02f, w.top + .055f}, {2.56f, .04f, .12f}, gray, .004f);
                for (float e : {-1.f, 1.f}) trim.box({c + e * 1.225f, .018f, (w.bottom + w.top) / 2}, {.09f, .034f, w.top - w.bottom}, gray, .004f);
            }
            for (float e : {-1.f, 1.f}) trim.box({e * (half - .055f), .022f, (chord + plate) / 2}, {.15f, .036f, plate - chord + .2f}, white, .004f);
            trim.box({0, .03f, plate - .08f}, {2 * half, .035f, .17f}, white, .004f);
        }
        for (int s : {-1, 1}) {
            Mat4 end = at(s * (half + .03f), 0, 0) * yaw(-s * kHalfPi);
            auto b = body.local(end), f = film.local(end);
            float x = -wall;
            for (int i = 0; x < wall - .02f; ++i) {
                Seed key = seed.child("gable_board", i + 1000 * (s + 1));
                Rng r(key);
                float next = std::min(wall, x + r.range(.18f, .27f));
                for (float corner : {-2.08f, 0.f, 2.08f})
                    if (x < corner - .03f && next > corner - .05f) next = corner;
                float mid = (x + next) / 2;
                bool open = std::abs(mid) < 2.08f;
                board(b, f, {x + .002f, next - .002f, open ? arch(x) : chord - .08f, open ? arch(next) : chord - .08f, rake(x), rake(next)}, key);
                x = next;
            }
            // Casing follows the sprung head; sheltered returns hide the end panels.
            auto p = b.as(portal);
            std::vector<Vec3> line{{-2.10f, .025f, -.25f}, {-2.10f, .025f, 1.6f}, {-2.10f, .025f, 3.2f}};
            for (int k = 0; k <= 12; ++k) {
                float y = -2.02f * std::cos(k * kPi / 12);
                line.push_back({y, .025f, arch(y) + .06f});
            }
            line.insert(line.end(), {{2.10f, .025f, 3.2f}, {2.10f, .025f, 1.6f}, {2.10f, .025f, -.25f}});
            for (size_t k = 1; k < line.size(); ++k) {
                Vec3 q = line[k - 1], v = line[k];
                p.beam(q, v + normalize(v - q) * .02f, .17f, .038f, white, .004f, 0, Y);
            }
            for (float y : {-1.f, 1.f}) {
                p.box({y * (wall - .02f), .022f, (chord + plate) / 2}, {.17f, .036f, plate - chord + .1f}, white, .004f);
                for (int k = 0; k < 6; ++k)
                    p.box({y * 2.03f, -.12f - k * .2f, 2.0f}, {.024f, .195f, 3.75f}, gray, .003f, .25f * (k % 3 - 1));
            }
            p.box({0, .035f, arch(0) + .36f}, {.52f, .03f, .36f}, white, .005f); // Blank date tablet.
            // Louvred light under the ridge.
            p.box({0, .012f, crown - 1.05f}, {.66f, .012f, .56f}, mat_id(B::DarkInterior));
            for (float e : {-1.f, 1.f}) {
                p.box({e * .34f, .035f, crown - 1.05f}, {.07f, .05f, .66f}, white, .004f);
                p.box({0, .035f, crown - 1.05f + e * .3f}, {.75f, .05f, .07f}, white, .004f);
            }
            for (int k = 0; k < 6; ++k) p.local(at(0, .035f, crown - 1.27f + k * .09f) * Mat4::rotation_x(-.7f)).box({}, {.62f, .07f, .011f}, white, .002f);
        }
    }

    void roof() {
        auto a = group("Roof frame and flashing", roofing);
        float slope = std::atan(pitch), len = eave / std::cos(slope), reach = half + .72f, low = crown - pitch * eave;
        shingle = asset.prototypes.size();
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("bolt", i));
            Mesh m = geom_ops::make_beveled_box({.075f, .2f, .0065f}, .002f, shake, roofing);
            float skew = r.range(-.07f, .07f), cup = r.range(-.002f, .008f);
            for (auto& p : m.positions) {
                p.z *= p.y < 0 ? 1.f : .4f;
                p.y += p.y < 0 ? skew * p.x : 0;
                p.z += cup * (p.x / .075f) * (p.x / .075f);
            }
            geom_ops::compute_normals(m);
            stock("Sawn shingle", m, {3, .35f, .32f * wear});
        }
        for (int s : {-1, 1}) {
            // +Y climbs the slope from the eave and +Z leaves the roof.
            Mat4 plane = at(0, s * eave, low) * yaw(s > 0 ? 0 : kPi) * Mat4::rotation_x(-slope) * yaw(kPi);
            auto f = a.local(plane);
            for (int k = 0; k < 15; ++k) f.box({0, (k + .5f) * len / 15, -.012f}, {2 * reach, len / 15 - .025f, .022f}, hewn, 0, .12f * (k % 5 - 2));
            int rafters = int(std::round(2 * half / 1.1f));
            for (int i = 0; i <= rafters; ++i) f.as(timber).box({lerpf(-half + .08f, half - .08f, float(i) / rafters), len / 2, -.105f}, {.09f, len - .05f, .16f}, hewn, .004f, .1f * (i % 4 - 2));
            for (float e : {-1.f, 1.f}) f.as(portal).box({e * (reach - .02f), len / 2, -.075f}, {.036f, len + .02f, .20f}, white, .004f);
            f.as(portal).box({0, -.004f, -.06f}, {2 * reach, .03f, .11f}, gray, .003f);
            int rows = int(len / .142f);
            for (int j = 0; j <= rows; ++j) {
                Rng r(seed.child("course", (s + 1) * 64 + j));
                float v = j * .142f, u = -reach - r.uniform() * .05f;
                while (u < reach) {
                    float w = r.range(.09f, .21f), tone = r.range(.62f, 1.28f), warm = r.range(.95f, 1.08f), slip = r.range(-.014f, .014f);
                    float lift = r.range(0, .005f), twist = r.range(-.013f, .013f);
                    int kind = r.range_int(0, 4);
                    float x0 = std::max(u, -reach), x1 = std::min(u + w, reach), sag = .035f * std::sin(kPi * (x0 + reach) / (2 * reach));
                    // Slipped shingles gather where the roof has already opened.
                    float weak = smoothstep(.26f, .6f, fbm(Vec3{x0 * .7f, v * 1.4f, 3.f * s} + drift, 3));
                    bool lost = r.chance(.03f * wear * weak + .35f * env.wind_damage * (.3f + weak));
                    bool fresh = r.chance(.012f);
                    u += w + .005f;
                    if (lost || x1 - x0 < .03f) continue;
                    float moss = smoothstep(-.05f, .45f, fbm(Vec3{x0 * .55f, v, 7.f * s} + drift, 3)) * (s < 0 ? 1.f : .5f) * smoothstep(3.6f, .3f, v) * wear;
                    Vec3 tint = lerp(Vec3{tone * warm, tone, tone / warm}, Vec3{.66f, .92f, .48f} * tone, moss);
                    if (fresh) tint = {1.7f, 1.45f, 1.15f};
                    place(shingle + kind, a.frame * plane * at((x0 + x1) / 2, v + .18f + slip, .014f + lift - sag) * Mat4::rotation_x(-.036f) *
                                              Mat4::rotation_z(twist) * Mat4::scale({(x1 - x0) / .15f, 1, 1}), tint);
                }
            }
            for (int k = 0; k < 9; ++k) {
                float x0 = lerpf(-reach - .03f, reach + .03f, k / 9.f), x1 = lerpf(-reach - .03f, reach + .03f, (k + 1.02f) / 9);
                f.box({(x0 + x1) / 2, len - .07f, .042f - .035f * std::sin(kPi * (x0 + x1 + 2 * reach) / (4 * reach))}, {x1 - x0, .19f, .004f}, ridge, 0, .3f * std::sin(5.f * k));
            }
        }
        a.box({0, 0, crown - .11f}, {2 * half + .8f, .05f, .24f}, hewn, .004f);
    }

    // Split-face block: eased arrises, then broken along the bed.
    void quarry() {
        for (size_t i = 0; i < blocks.size(); ++i) {
            Vec3 h{.4f, .22f, .185f}, shift = Rng(seed.child("quarry", i)).unit_sphere() * 21;
            Mesh m = geom_ops::make_box(h, fieldstone, masonry, 9);
            for (auto& p : m.positions) {
                Vec3 q = vmax(vmin(p, h - Vec3(.035f)), Vec3(.035f) - h), d = p - q;
                p = q + (length_sq(d) > 1e-10f ? normalize(d) * .035f : d);
                Vec3 n = normalize(p / h / h);
                p += n * (.034f * fbm(p * 4.5f + shift, 3) + .012f * ridged_fbm(p * 9 + shift, 2) - .008f);
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            blocks[i] = stock("Split-face block", m, {.6f, .5f, .3f * wear});
        }
    }

    // Lay random-length blocks along +X of the frame, outer face at y = 0.
    void lay(const Mat4& frame, float length, float z0, float z1, Seed key) {
        int rows = std::max(1, int(std::round((z1 - z0) / .36f)));
        float h = (z1 - z0) / rows;
        for (int j = 0; j < rows; ++j) {
            Rng r(key.child("bed", j));
            float x = -r.uniform() * .4f;
            while (x < length) {
                float w = r.range(.42f, 1.12f), x0 = std::max(0.f, x), x1 = std::min(length, x + w), z = z0 + (j + .5f) * h;
                float tone = r.range(.62f, 1.16f), warm = r.range(.93f, 1.1f), out = r.range(-.03f, .035f), tip = r.range(-.012f, .012f);
                int kind = r.range_int(0, 4);
                bool flip = r.chance(.5f);
                x += w;
                if (length - x < .3f && x < length) x1 = length, x = length;
                if (x1 - x0 < .12f) continue;
                float damp = saturate(1.1f - (z - stage) * 1.6f) * .5f;
                place(blocks[kind], frame * at((x0 + x1) / 2, -.2f + out, z) * Mat4::rotation_y(tip) * yaw(flip ? kPi : 0) *
                                        Mat4::scale({(x1 - x0) / .815f, 1, h / .378f}), Vec3{tone * warm, tone, tone / warm}, damp);
            }
        }
    }

    void abutments() {
        quarry();
        auto a = group("Abutment hearting", masonry);
        constexpr float base = bed_level - .5f, side = 3.32f;
        const MaterialId core = mat_id(B::DampSoil);
        for (int s : {-1, 1}) {
            Seed key = seed.child("abutment", s > 0);
            float back = half + 1.7f;
            a.box({s * (toe + back) / 2, 0, (base + chord) / 2}, {back - toe - .3f, 2 * side - .4f, chord - base - .05f}, core);
            Mat4 end = at(s * toe, 0, 0) * yaw(s * kHalfPi);
            lay(end * at(-side, 0, 0), 2 * side, base, chord, key.child("breast"));
            // Bridge seat slabs and the backwall that holds the road.
            for (int k = 0; k < 7; ++k) a.box({s * (toe + .42f), (k - 3) * .95f, chord - .045f}, {.95f, .935f, .11f}, fieldstone, .016f, .3f * std::sin(k * 4.f + s));
            lay(at(s * (half + .16f), 0, 0) * yaw(s * kHalfPi) * at(-side, 0, 0), 2 * side, chord, floor - .02f, key.child("backwall"));
            a.box({s * (half + .95f), 0, (chord + floor) / 2 - .2f}, {1.2f, 2 * side - .5f, floor - chord}, core);
            for (int t : {-1, 1}) {
                // Return walls carry the shoulder, then wings step down with the bank.
                Mat4 flank = at(0, t * side, 0) * yaw(t > 0 ? 0 : kPi);
                float x0 = s * t > 0 ? toe + .02f : -(back + .3f);
                lay(flank * at(x0, 0, 0), back + .28f - toe, base, chord, key.child("return", t > 0));
                float px = s * t > 0 ? half + .18f : -(back + 1.2f);
                lay(flank * at(px, 0, 0), back + 1.02f - half, chord, .52f, key.child("parapet", t > 0));
                Vec3 corner{s * (toe + .12f), t * (side - .1f), 0}, dir = normalize(Vec3{s * .62f, t * 1.f, 0});
                for (int k = 0; k < 4; ++k) {
                    float top = -.62f - .46f * k;
                    Vec3 p = corner + dir * (k * .78f), q = p + dir * .8f;
                    // The outer face looks back at the water.
                    bool forward = s * t < 0;
                    Vec3 origin = forward ? p : q, along = forward ? dir : -dir;
                    lay(Mat4::from_basis(along, cross(Z, along), Z, origin), .8f, base + .3f, top, key.child("wing", k + 8 * (t > 0)));
                }
            }
        }
    }

    // Centreline of the creek. It runs straight beneath the span and then wanders.
    float thalweg(float y) const {
        float d = std::max(0.f, std::abs(y) - 7);
        return (y > 0 ? 1.f : -1.f) * 4.6f * std::sin(d / 11.5f) * smoothstep(0, 12, d);
    }
    float alluvial(float x, float y) const {
        float d = x - thalweg(y);
        Vec3 p{x, y, 0};
        float bar = fbm(p * Vec3{.42f, .21f, 1} + drift, 4), bend = .34f * std::sin(y * .33f + drift.x) * d / 3;
        return bed_level + .04f + .5f * smoothstep(1.9f, 5.4f, std::abs(d)) + .62f * std::max(-.25f, bar) + .3f * bend + .05f * gradient_noise(p * 2.7f);
    }

    // Upstream and downstream the run closes in under the scrub.
    static float headwater(float y) { return smoothstep(34, 50, std::abs(y)); }

    // Water's-edge gravel grades into turfed banks. The section widens below the span,
    // where the abutments retain the fill.
    float bank(float x, float y) const {
        float d = std::abs(x - thalweg(y)), out = std::abs(y);
        float open = smoothstep(3.2f, 4.7f, out), narrow = smoothstep(5, 11, out);
        float inner = lerpf(lerpf(toe - .4f, toe - 3.0f, open), 3.4f, narrow), run = lerpf(lerpf(.9f, 3.2f, open), 4.3f, narrow);
        inner = lerpf(inner, .2f, headwater(y));
        run = lerpf(run, 2.2f, headwater(y));
        Vec3 p{x, y, 0};
        float slump = .5f * fbm(p * .5f - drift, 3) * open;
        float rise = lerpf(bed_level, .03f, smoothstep(inner, inner + run, d + slump));
        return std::max(alluvial(x, y), rise + .05f * fbm(p * 1.7f + drift, 3));
    }

    void creek() {
        auto cutting = [&](Vec3 c, Vec3 along, float dx, float dy, float blend) {
            CutoutVolume v;
            v.kind = CutoutVolume::Kind::ChannelTrough;
            v.center = c;
            v.axis_y = along;
            v.axis_x = cross(along, Z);
            v.half_extents = {dx, dy, 1};
            v.target_z = bed_level;
            v.blend_width = blend;
            asset.cutouts.push_back(v);
        };
        for (int s : {-1, 1}) {
            CutoutVolume v;
            v.center = {s * (half + 19.6f), 0, 0};
            v.half_extents = {19, 2.7f, 1};
            v.target_z = floor - .06f;
            v.blend_width = 3.2f;
            asset.cutouts.push_back(v);
        }
        cutting({}, Y, toe - .15f, side_reach, .85f);
        cutting({}, Y, toe - 3.1f, 5.2f, 3.4f);
        for (int s : {-1, 1})
            for (int k = 0; k < 9; ++k) {
                float y0 = s * (2 + 6.f * k), y1 = s * (8.6f + 6.f * k);
                Vec3 a{thalweg(y0), y0, 0}, b{thalweg(y1), y1, 0};
                float tail = headwater((y0 + y1) / 2);
                cutting((a + b) * .5f, normalize(b - a) * float(s), lerpf(4.5f, 1.2f, tail), .5f * length(b - a), lerpf(4.4f, 2.8f, tail));
            }
        constexpr float reach = 55;
        auto stretch = [](float v) {
            float t = 2 * v - 1;
            return reach * t * (.4f + .6f * t * t);
        };
        auto w = group("Shallow run", stream);
        w.put(patch(70, 420, mat_id(B::ShallowWater), stream, [&](float u, float v) {
            float y = stretch(v), x = thalweg(y) + (2 * u - 1) * lerpf(6.3f, 1.4f, headwater(y));
            Vec3 p{x, y, 0};
            float riffle = smoothstep(.1f, .5f, gradient_noise(p * .23f - drift));
            float chop = gradient_noise(p * Vec3{5, 2.4f, 1}) + .5f * gradient_noise(p * 11);
            return Vec3{x, y, stage + (.004f + .013f * riffle) * chop};
        }));
        auto g = group("Gravel bars and banks", alluvium);
        g.put(patch(170, 370, gravel, alluvium, [&](float u, float v) {
            float y = stretch(v), s = 2 * u - 1, x = thalweg(y) + s * (.72f + .28f * s * s) * 10.6f;
            // Bury the seam with the surrounding meadow.
            return Vec3{x, y, bank(x, y) - .16f * smoothstep(.9f, 1, std::abs(s))};
        }));
        auto& m = g.mesh;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            m.attrs[i].moisture = .7f * smoothstep(stage + .2f, stage - .02f, p.z);
            m.attrs[i].color_jitter = clampf(1.3f * fbm(p * .9f + drift, 3) - .3f, -1, 1);
        }
        for (size_t f = 0; f < m.triangle_count(); ++f) {
            Vec3 p = (m.positions[m.indices[3 * f]] + m.positions[m.indices[3 * f + 1]] + m.positions[m.indices[3 * f + 2]]) / 3;
            float height = p.z - stage + .55f * fbm(p * 1.1f - drift, 3) + .12f * gradient_noise(p * 6);
            m.face_materials[f] = height < .62f ? gravel : height < 1.25f ? silt : turf;
        }
    }
    static constexpr float side_reach = 3.1f;

    void roadway() {
        auto a = group("Rutted approach", road);
        for (int s : {-1, 1})
            a.put(patch(150, 50, gravel, road, [&](float u, float v) {
                float x = s * (half + .02f + 26 * (s > 0 ? u : 1 - u) * (.35f + .65f * (s > 0 ? u : 1 - u))), y = lerpf(-2.9f, 2.9f, v);
                float bend = .1f * std::sin(x * .5f), rut = std::abs(std::abs(y - bend) - .86f);
                float edge = std::abs(y) + .5f * fbm(Vec3{x * .8f, y, 1} + drift, 3);
                float far = smoothstep(half + 19, half + 26, std::abs(x));
                float z = floor + .05f + .05f * (1 - y * y / 7) - .055f * (1 - smoothstep(.1f, .36f, rut)) + .024f * fbm(Vec3{x * 1.5f, y * 3, 0} + drift, 3);
                return Vec3{x, y, z - .2f * smoothstep(1.75f, 2.7f, edge) - .25f * far};
            }));
        for (size_t i = 0; i < a.mesh.positions.size(); ++i) {
            Vec3 p = a.mesh.positions[i];
            float rut = std::abs(std::abs(p.y - .1f * std::sin(p.x * .5f)) - .86f);
            a.mesh.attrs[i].color_jitter = clampf(.9f * fbm(p * 1.3f + drift, 3) - .4f * (1 - smoothstep(.1f, .4f, rut)), -1, 1);
        }
        auto r = group("Approach rails", barrier);
        for (int s : {-1, 1})
            for (int t : {-1, 1}) {
                float x0 = half + 2.0f, y = t * 2.92f;
                for (int k = 0; k < 4; ++k) {
                    Rng q(seed.child("rail_post", (s + 1) * 8 + (t + 1) * 4 + k));
                    float lean = q.range(-.03f, .03f), tone = q.range(-.5f, .5f);
                    r.local(at(s * (x0 + k * 1.9f), y + t * .09f * k, .2f) * Mat4::rotation_x(lean)).box({}, {.16f, .16f, 1.75f}, gray, .012f, tone);
                }
                Vec3 p{s * (x0 - .3f), y, 0}, q{s * (x0 + 6.0f), y + t * .28f, 0};
                for (float z : {.52f, .92f}) r.beam(p + Vec3{0, -t * .105f, z}, q + Vec3{0, -t * .105f, z - .02f}, .05f, .19f, rail, .006f, .4f - z * .5f);
            }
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
        auto& h = asset.terrain_hint;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 12;
        h.patch_radius = 58;
        h.slope_deg = .2f;
        h.relief_amplitude = .1f;
        h.grass_density = 2.4f;
        h.preferred_target_z = 2.4f;
        h.preferred_camera_dist = 10;
        auto terrain = [&](float x, float y) { return geom_ops::sample_terrain_height(x, y, h, asset.cutouts, seed); };
        auto surface = [&](float x, float y) {
            float z = terrain(x, y);
            return std::abs(x - thalweg(y)) < 9.6f ? std::max(z, bank(x, y)) : z;
        };
        std::array<uint32_t, 6> rubble;
        for (int i = 0; i < 6; ++i) rubble[i] = clast(seed.child("riprap", i), i % 3 == 2 ? mat_id(B::SierraGraniteMossy) : fieldstone, cobbles, 3);
        std::array<uint32_t, 5> pebbles;
        for (int i = 0; i < 5; ++i) pebbles[i] = clast(seed.child("pebble", i), mat_id(i % 2 ? B::GravelRoad : B::SierraGranite), cobbles, 1);
        auto walled = [&](float x, float y) { return std::abs(x) > toe - .05f && std::abs(y) < 3.35f; };
        auto rock = [&](Rng& r, float x, float y, float size, uint32_t id) {
            float z = surface(x, y), flat = r.range(.5f, .85f), narrow = r.range(.62f, 1.f), spin = r.uniform() * kTwoPi, lean = r.range(-.2f, .2f), tone = r.range(.55f, 1.12f);
            place(id, at(x, y, z + size * flat * .2f) * yaw(spin) * Mat4::rotation_x(lean) * Mat4::scale({size, size * narrow, size * flat}),
                  Vec3(tone), .5f * smoothstep(stage + .3f, stage, z));
        };
        // Riprap armours the abutment toes and the scoured banks beside the wings.
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("armor", i));
            float s = r.chance(.5f) ? 1.f : -1.f, t = r.chance(.5f) ? 1.f : -1.f;
            float x = s * (toe - r.range(.15f, 2.4f)), y = t * r.range(0, 6.6f), size = .13f + .42f * std::pow(r.uniform(), 2.2f);
            if (std::abs(y) > 3.2f) x = s * r.range(toe - 3.4f, toe + .5f);
            if (std::abs(y) < 3.2f && r.chance(.55f)) continue;
            int kind = r.range_int(0, 5);
            rock(r, x, y, size, rubble[kind]);
        }
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("boulder", i));
            float y = r.range(-26, 26), x = thalweg(y) + r.normal(0, 2.6f), size = .1f + .6f * std::pow(r.uniform(), 4.f);
            if (walled(x, y) || std::abs(x - thalweg(y)) > 6) continue;
            int kind = r.range_int(0, 5);
            rock(r, x, y, size, rubble[kind]);
        }
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("cobble", i));
            float y = r.range(-20, 20), x = thalweg(y) + r.range(-6.5f, 6.5f), size = .018f + .1f * std::pow(r.uniform(), 4.f);
            if (walled(x, y) || !r.chance(.62f + gradient_noise({x * .8f, y * .8f, 5}))) continue;
            int kind = r.range_int(0, 4);
            rock(r, x, y, size, pebbles[kind]);
        }
        for (int i = 0; i < 3600; ++i) {
            Rng r(seed.child("roadstone", i));
            float d = r.range(.3f, 14), x = (r.chance(.5f) ? 1.f : -1.f) * (half + d), y = r.range(-2.5f, 2.5f);
            if (std::abs(std::abs(y) - .86f) < .25f && r.chance(.75f)) continue;
            float size = .007f + .024f * std::pow(r.uniform(), 3.f), tone = r.range(.5f, 1.15f), spin = r.uniform() * kTwoPi;
            int kind = r.range_int(0, 4);
            place(pebbles[kind], at(x, y, floor + .07f - .02f * y * y * .5f) * yaw(spin) * Mat4::scale({size, size * .8f, size * .6f}), Vec3(tone));
        }
        std::array<uint32_t, 6> tufts;
        float dry = cured();
        for (int i = 0; i < 6; ++i) tufts[i] = tuft(seed.child("sedge", i), grass, 90, .09f, i < 3 ? .3f : .5f, saturate(dry + (i % 3 - 1) * .2f));
        for (int i = 0; i < 17000; ++i) {
            Rng r(seed.child("sward", i));
            float x = r.range(-17, 17), y = r.range(-15, 15);
            float clump = fbm(Vec3{x, y, 0} * .6f + drift, 3);
            if (walled(x, y) || (std::abs(x) > half && std::abs(y) < 2.2f + .5f * clump)) continue;
            float z = surface(x, y), bare = z < stage + .75f ? .97f : z < stage + 1.3f ? .55f : 0;
            float rim = 1 - smoothstep(11, 16.5f, std::max(std::abs(x), std::abs(y)) + 3 * clump);
            if (r.chance(bare) || !r.chance(saturate(.6f + 1.2f * clump) * rim * (1 - .9f * env.burn_severity))) continue;
            float size = r.range(.5f, 1.2f), spin = r.uniform() * kTwoPi, tone = r.range(.6f, 1.05f);
            int kind = r.range_int(0, 5);
            place(tufts[kind], at(x, y, z - .015f) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), Vec3{tone * .94f, tone, tone * .8f});
        }
        std::array<uint32_t, 3> scrub;
        bool leafless = env.season < .12f || env.season > .88f;
        for (int i = 0; i < 3; ++i) scrub[i] = shrub(seed.child("alder", i), brush, leaf, leafless ? .004f : .085f, 90, .8f);
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("thicket", i));
            float y = (r.chance(.5f) ? 1.f : -1.f) * r.range(6, 27), side = r.chance(.5f) ? 1.f : -1.f, x = thalweg(y) + side * r.range(5.6f, 8.6f);
            float size = r.range(.5f, 1.35f), spin = r.uniform() * kTwoPi, tone = r.range(.7f, 1.1f);
            if (i >= 90) {
                y = std::copysign(r.range(33, 56), y);
                x = thalweg(y) + side * r.range(0, 5.5f) * (1.1f - headwater(y));
                size = r.range(1.1f, 2.1f);
                if (surface(x, y) < stage + .3f && std::abs(y) < 46) continue;
            }
            place(scrub[i % 3], at(x, y, surface(x, y) - .05f) * yaw(spin) * Mat4::scale({size, size, size * 1.15f}), Vec3(tone));
        }
    }

    void build() {
        trusses();
        deck();
        housing();
        roof();
        abutments();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        creek();
        roadway();
        ground();
        asset.estimated_mass_kg = 3900 * 2 * half + 4.6e5;
        complete();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "covered_wooden_bridge";
    out.category = "structure.bridge";
    out.meshes.reserve(32);
    Crossing crossing{{out, seed, env}, .5f * clampf(params.get_float("length", 22), 18, 28)};
    crossing.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("covered_wooden_bridge", "structure.bridge",
                    "New England Howe-truss covered bridge with weathered red siding, shingle roof and dry-laid stone abutments over a creek",
                    generate)
