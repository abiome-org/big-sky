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

struct Pavilion : Workshop {
    float width;                  // Across the flats of the plinth.
    static constexpr float k = .92387953f, tangent = .41421356f; // cos and tan of an eighth of a half turn
    float outer = .5f * width / k, ring = outer - .48f;
    static constexpr float stage = .95f, shaft = 3.12f, beam = stage + shaft, spring = beam + .99f, rise = 2.25f;
    static constexpr float neck = .78f;
    float eave = (outer + .40f) * k;

    PartId plinth = asset.register_part("Cast-stone plinth", "building.foundation");
    PartId steps = asset.register_part("Entrance steps", "building.stairs");
    PartId floor = asset.register_part("Scored concrete floor", "building.floor");
    PartId columns = asset.register_part("Fluted columns", "building.column");
    PartId cornice = asset.register_part("Entablature", "building.trim");
    PartId ironwork = asset.register_part("Wrought-iron balustrade", "structure.railing");
    PartId roofing = asset.register_part("Standing-seam roof", "building.roof");
    PartId cupola = asset.register_part("Cupola and finial", "building.cupola");
    PartId ceiling = asset.register_part("Beadboard ceiling", "building.ceiling");
    PartId lamp = asset.register_part("Pendant lantern", "building.lighting");
    PartId walks = asset.register_part("Concrete walks", "ground.path");
    PartId bed = asset.register_part("Mulched border", "ground.soil");
    PartId shrubs = asset.register_part("Boxwood and bedding", "vegetation.shrub");
    PartId lawn = asset.register_part("Park lawn", "vegetation.grass");
    PartId seats = asset.register_part("Park benches", "furniture.bench");
    PartId litter = asset.register_part("Leaf litter", "vegetation.litter");

    MaterialId precast = finish(B::WeatheredConcrete, "cast_stone", {.262f, .243f, .204f}, .30f, .84f, {.095f, .09f, .068f});
    MaterialId coping = finish(B::CastConcrete, "rubbed_coping", {.31f, .29f, .25f}, .33f, .76f, {.11f, .10f, .08f});
    MaterialId slab = finish(B::CastConcrete, "trowelled_floor", {.24f, .222f, .19f}, .27f, .7f, {.11f, .10f, .085f});
    MaterialId paving = finish(B::LimeMortar, "broomed_paving/ground", {.225f, .212f, .18f}, .28f, .9f, {.17f, .16f, .13f});
    MaterialId tinted = finish(B::CastConcrete, "oxide_floor", {.155f, .092f, .068f}, .21f, .7f, {.09f, .08f, .07f});
    MaterialId white = finish(B::LimeMortar, "column_enamel", {.60f, .585f, .53f}, .65f, .58f, {.25f, .215f, .155f});
    MaterialId patina = finish(B::StandingSeamSteel, "verdigris_copper", {.108f, .205f, .165f}, .21f, .62f, {.055f, .05f, .04f});
    MaterialId seam = finish(B::StandingSeamSteel, "verdigris_ribs", {.125f, .225f, .185f}, .23f, .6f, {.05f, .046f, .037f});
    MaterialId gilt = finish(B::GalvanizedSteel, "gilded_finial", {.60f, .37f, .09f}, .68f, .3f, {.16f, .11f, .05f});
    MaterialId iron = finish(B::DarkPaintedWood, "ironwork_black", {.017f, .018f, .018f}, .03f, .45f, {.12f, .046f, .018f});
    MaterialId sky = finish(B::DarkPaintedWood, "ceiling_blue", {.32f, .43f, .43f}, .55f, .62f, {.24f, .21f, .16f});
    MaterialId slat = finish(B::WeatheredTimber, "oiled_oak", {.20f, .115f, .055f}, .36f, .6f, {.12f, .095f, .065f});
    MaterialId box_leaf = finish(B::LiveGrass, "boxwood_leaf", {.040f, .078f, .022f}, .45f, .42f, {.1f, .08f, .03f});
    MaterialId petal = finish(B::LiveGrass, "geranium_petal", {.42f, .035f, .055f}, .56f, .6f, {.2f, .1f, .05f});
    MaterialId pale = finish(B::LiveGrass, "alyssum_petal", {.58f, .56f, .52f}, .62f, .65f, {.25f, .2f, .12f});
    MaterialId dead = finish(B::DryGrass, "maple_litter", {.27f, .098f, .026f}, .42f, .8f, {.12f, .07f, .03f});
    MaterialId turf = finish(B::MossLichen, "park_turf/ground", {.100f, .114f, .058f}, .40f, .95f, {.08f, .07f, .035f});
    static constexpr MaterialId glass = mat_id(B::ArchitecturalGlass);

    // Octagon sides face the compass points. Side 0 (+Y) takes the steps.
    static Mat4 face(int side, float apothem, float z = 0) { return yaw(side * kPi / 4) * at(0, apothem, z); }
    static constexpr float quarter = kPi / 8;

    void base() {
        auto a = group("Plinth", plinth);
        Mat4 turn = yaw(quarter);
        float r = outer;
        a.put(lathe({{r + .15f, -.75f}, {r + .15f, .10f}, {r + .12f, .15f}, {r + .03f, .17f}}, 8, precast, plinth, true), turn);
        a.put(lathe({{r - .06f, .1f}, {r - .06f, .82f}}, 8, mat_id(B::LimeMortar), plinth, true), turn);
        a.put(lathe({{r - .05f, .79f}, {r + .11f, .80f}, {r + .12f, .815f}, {r + .12f, .905f}, {r + .09f, stage}, {r - .28f, stage}}, 8, coping, plinth, true), turn);
        // Two courses between corner piers, with a cast vent in alternate sides.
        for (int side = 0; side < 8; ++side) {
            float apothem = r * k, length = 2 * apothem * tangent;
            auto f = a.local(face(side, apothem));
            for (int j = 0; j < 2; ++j) {
                Rng q(seed.child("ashlar", side * 2 + j));
                for (float s : {-1.f, 1.f}) f.box({s * (length / 2 - .16f), -.03f, .335f + .315f * j}, {.32f, .13f, .307f}, precast, .012f, q.range(-.4f, .4f));
                float inner = length - .64f;
                int n = j ? 3 : 4;
                for (int i = 0; i < n; ++i)
                    f.box({(i + .5f - .5f * n) * inner / n, -.055f + q.range(-.004f, .004f), .335f + .315f * j}, {inner / n - .008f, .12f, .307f}, precast, .01f, q.range(-.75f, .75f));
            }
            if (side % 2) {
                f.as(ironwork).box({0, .008f, .48f}, {.44f, .02f, .24f}, iron, .004f);
                for (int i = -4; i <= 4; ++i) f.as(ironwork).box({i * .043f, .022f, .48f}, {.013f, .016f, .19f}, iron, .003f);
            }
        }
        // Floor slabs struck in rings about a dark centre medallion.
        auto d = group("Floor", floor, at(0, 0, stage - .06f));
        const float bands[] = {.62f, 1.35f, 2.45f, (r - .27f) * k};
        std::vector<Vec2> centre;
        for (int i = 0; i < 8; ++i) centre.push_back({(bands[0] - .005f) / k * std::cos(quarter + i * kPi / 4), (bands[0] - .005f) / k * std::sin(quarter + i * kPi / 4)});
        d.put(extrude(centre, .064f, .005f, tinted, floor));
        for (int side = 0; side < 8; ++side)
            for (int i = 0; i < 3; ++i) {
                Rng q(seed.child("flag", side * 4 + i));
                float b0 = bands[i] + .005f, b1 = bands[i + 1] - .005f, w0 = b0 * tangent - .005f, w1 = b1 * tangent - .005f;
                bool border = i == 0;
                d.local(face(side, 0)).put(extrude({{-w0, b0}, {w0, b0}, {w1, b1}, {-w1, b1}}, .063f + q.range(-.001f, .0015f), .005f, border ? tinted : slab, floor), {}, q.range(-.4f, .4f));
            }
    }

    void stairs() {
        auto a = group("Entrance steps", steps, at(0, (outer - .02f) * k, 0));
        constexpr float half = 1.32f, tread = .35f;
        constexpr int risers = 5;
        for (int i = 1; i < risers; ++i) {
            float top = stage * (risers - i) / risers;
            Rng q(seed.child("step", i));
            a.box({0, tread * (i - .5f) + .06f, top / 2 - .3f}, {2 * half, tread + .15f, top + .6f}, coping, .014f, q.range(-.4f, .4f));
        }
        float run = tread * (risers - 1);
        for (float s : {-1.f, 1.f}) {
            // Raked cheek walls end in a square newel block.
            auto c = a.as(plinth).local(at(s * (half + .20f), 0, 0));
            std::vector<Vec2> side{{-.02f, -.7f}, {run + .28f, -.7f}, {run + .28f, .30f}, {.12f, stage - .02f}, {-.02f, stage - .02f}};
            Mat4 upright = Mat4::from_basis(Y, Z, X, {-.17f, 0, 0});
            c.put(extrude(side, .34f, .01f, precast, plinth), upright, .1f * s);
            c.beam({0, .08f, stage + .02f}, {0, run + .30f, .335f}, .42f, .075f, coping, .014f);
            c.box({0, run + .38f, .14f}, {.46f, .46f, 1.35f}, precast, .014f, -.15f);
            c.box({0, run + .38f, .855f}, {.55f, .55f, .10f}, coping, .02f);
            c.put(lathe({{.15f, .90f}, {.11f, .94f}, {.07f, .98f}, {.115f, 1.03f}, {.20f, 1.12f}, {.245f, 1.24f}, {.25f, 1.27f}, {.225f, 1.275f}, {.2f, 1.22f}, {0, 1.21f}}, 32, coping, plinth), at(0, run + .38f, 0));
            auto r = a.as(ironwork).local(at(s * (half - .08f), 0, 0));
            r.put(bar({{0, -.12f, stage + .9f}, {0, .1f, stage + .88f}, {0, run * .5f, stage * .5f + .93f}, {0, run + .05f, 1.04f}, {0, run + .22f, .98f}, {0, run + .27f, .9f}, {0, run + .22f, .85f}},
                      .045f, .022f, X, iron, ironwork, 4));
            for (float t : {.02f, .5f, .98f}) {
                float y = t * run + .06f, z = lerpf(stage, .10f, t);
                r.rod({0, y, z - .05f}, {0, y, z + .88f}, .012f, iron);
            }
        }
    }

    // Roman Doric with twenty flutes, dying into plain drums above the base and below the necking.
    void colonnade() {
        Mesh m;
        m.default_material = white;
        m.default_part = columns;
        auto add = [&](const Mesh& piece, const Mat4& xf = {}) { geom_ops::append_mesh(m, piece, xf); };
        add(geom_ops::make_beveled_box({.255f, .255f, .05f}, .007f, white, columns), at(0, 0, .05f));
        add(lathe({{.235f, .1f}, {.25f, .115f}, {.256f, .14f}, {.25f, .165f}, {.232f, .18f}, {.214f, .185f}, {.206f, .20f}, {.209f, .222f},
                   {.222f, .232f}, {.226f, .247f}, {.219f, .262f}, {.198f, .27f}, {.19f, .29f}}, 48, white, columns));
        constexpr int flutes = 20, facets = 7;
        float z0 = .29f, z1 = shaft - .30f;
        add(patch(flutes * facets, 20, white, columns, [&](float u, float v) {
            float angle = u == 1 ? 0 : u * kTwoPi, s = u * flutes - std::floor(u * flutes);
            float taper = lerpf(.186f, .156f, v) + .0045f * std::sin(kPi * v);
            float groove = s > .1f && s < .9f ? std::sqrt(std::max(0.f, 1 - std::pow((s - .5f) / .4f, 2.f))) : 0;
            float z = lerpf(z0, z1, v), end = smoothstep(z0 + .05f, z0 + .14f, z) * smoothstep(z1 - .05f, z1 - .14f, z);
            float r = taper - .0125f * groove * end;
            return Vec3{r * std::cos(angle), r * std::sin(angle), z};
        }));
        float t = shaft;
        add(lathe({{.156f, t - .30f}, {.17f, t - .295f}, {.175f, t - .28f}, {.17f, t - .265f}, {.157f, t - .26f}, {.157f, t - .185f}, {.17f, t - .18f},
                   {.17f, t - .165f}, {.18f, t - .16f}, {.205f, t - .135f}, {.222f, t - .105f}, {.228f, t - .09f}}, 48, white, columns));
        add(geom_ops::make_beveled_box({.235f, .235f, .034f}, .005f, white, columns), at(0, 0, t - .056f));
        add(geom_ops::make_beveled_box({.25f, .25f, .012f}, .004f, white, columns), at(0, 0, t - .012f));
        uint32_t id = stock("Fluted column", m, {1.5f, .45f, .38f * wear});
        for (int i = 0; i < 8; ++i) {
            Rng q(seed.child("column", i));
            place(id, yaw(quarter + i * kPi / 4) * at(ring, 0, stage), Vec3(q.range(.92f, 1.04f)));
        }
    }

    void entablature() {
        auto a = group("Entablature", cornice);
        float r = ring + .21f, in = ring - .21f, z = beam;
        Mat4 turn = yaw(quarter);
        a.put(lathe({{in, z}, {r, z}, {r, z + .12f}, {r + .015f, z + .125f}, {r + .015f, z + .25f}, {r + .035f, z + .265f}, {r + .055f, z + .29f}, {r + .055f, z + .31f},
                     {r, z + .315f}, {r, z + .56f}, {r + .03f, z + .575f}, {r + .045f, z + .60f}, {r + .045f, z + .69f}, {r + .10f, z + .715f}, {outer + .17f, z + .74f},
                     {outer + .17f, z + .73f}, {outer + .19f, z + .73f}, {outer + .19f, z + .82f}, {outer + .215f, z + .84f}, {outer + .24f, z + .88f}, {outer + .30f, z + .925f},
                     {outer + .335f, z + .95f}, {outer + .335f, z + .985f}, {in, z + 1.0f}, {in, z}}, 8, white, cornice, true), turn);
        Mesh tooth = geom_ops::make_beveled_box({.036f, .035f, .04f}, .003f, white, cornice);
        uint32_t dentil = stock("Dentil", tooth, {3, .05f, .15f * wear});
        // Scrolled modillion: a cyma profile extruded across its width.
        std::vector<Vec2> scroll{{0, 0}, {0, -.13f}, {.03f, -.15f}, {.065f, -.14f}, {.085f, -.11f}, {.11f, -.085f}, {.2f, -.075f}, {.245f, -.06f}, {.262f, -.03f}, {.262f, 0}};
        std::reverse(scroll.begin(), scroll.end());
        Mesh console = extrude(scroll, .085f, .005f, white, cornice);
        uint32_t modillion = stock("Modillion", console, {3, .05f, .15f * wear});
        uint32_t patera = stock("Patera", lathe({{.095f, 0}, {.095f, .012f}, {.083f, .02f}, {.072f, .012f}, {.05f, .012f}, {.035f, .03f}, {0, .036f}}, 24, white, cornice), {3, .2f, .5f * wear});
        for (int side = 0; side < 8; ++side) {
            float at_dentil = (r + .045f) * k, len = 2 * at_dentil * tangent;
            int n = int(len / .125f);
            for (int i = 0; i < n; ++i) place(dentil, face(side, at_dentil + .03f, z + .645f) * at((i + .5f - .5f * n) * len / n, 0, 0));
            int m = 8;
            for (int i = 0; i < m; ++i)
                place(modillion, face(side, (r + .05f) * k, z + .735f) * at((i + .5f - .5f * m) * len / m - .0425f, 0, 0) * Mat4::from_basis(Y, Z, X, {}));
            for (int i = -1; i <= 1; ++i) place(patera, face(side, r * k, z + .44f) * at(i * .78f, 0, 0) * Mat4::rotation_x(-kHalfPi));
        }
        // Boarded ceiling on radiating ribs.
        auto c = a.as(ceiling);
        for (int side = 0; side < 8; ++side) {
            auto f = c.local(face(side, 0));
            float reach = in * k + .03f;
            for (int i = 0; i < 24; ++i) {
                float y0 = reach * i / 24, y1 = reach * (i + 1) / 24 - .008f, zz = z + 1.05f - .33f * i / 24;
                f.put(extrude({{-y0 * tangent, y0}, {y0 * tangent, y0}, {y1 * tangent, y1}, {-y1 * tangent, y1}}, .02f, 0, sky, ceiling), at(0, 0, zz), .12f * std::sin(i * 5.f + side));
            }
            c.beam(yaw(quarter + side * kPi / 4).transform_vector(X) * .2f + Z * (z + 1.01f), yaw(quarter + side * kPi / 4).transform_vector(X) * (in + .02f) + Z * (z + .68f), .10f, .10f, white, .006f);
        }
        c.put(lathe({{0, z + .92f}, {.16f, z + .925f}, {.2f, z + .95f}, {.3f, z + .97f}, {.33f, z + 1.0f}, {.33f, z + 1.05f}}, 32, white, ceiling));
    }

    // Bell-cast curve: `t` runs from the eave to the cupola neck.
    float apothem(float t) const { return lerpf(eave, neck, t); }
    static float height(float t) { return spring + rise * (.30f * t + .70f * t * t); }

    void roof() {
        auto a = group("Standing-seam roof", roofing);
        float span = eave - neck;
        for (int side = 0; side < 8; ++side) {
            auto f = a.local(face(side, 0));
            float half = eave * tangent;
            int pans = 9;
            float w = 2 * half / pans;
            auto top = [&](float u) { return clampf((eave - std::abs(u) / tangent) / span, 0, 1); };
            for (int i = 0; i < pans; ++i) {
                Rng r(seed.child("pan", side * 16 + i));
                float tone = r.range(-.5f, .5f);
                Vec3 shift = r.unit_sphere() * 31;
                float u0 = -half + i * w, u1 = u0 + w;
                Mesh m = patch(8, 22, patina, roofing, [&](float p, float q) {
                    float u = lerpf(u0, u1, 1 - p), t = q * top(u);
                    float buckle = .0035f * gradient_noise(shift + Vec3{u * 4, t * 5, 0}) * std::sin(kPi * p);
                    return Vec3{u, apothem(t), height(t) + buckle};
                });
                for (size_t v = 0; v < m.positions.size(); ++v) {
                    Vec3 p = m.positions[v];
                    // Runoff darkens the pan towards the eave and beside each seam.
                    float streak = gradient_noise(shift + Vec3{p.x * 11, p.y * .8f, 0});
                    m.attrs[v].color_jitter = clampf(tone + .7f * streak - .25f * smoothstep(.5f, 1, p.y / eave), -1, 1);
                    m.attrs[v].wear = saturate(wear * (.25f + .7f * streak));
                }
                f.put(m);
                if (i == 0) continue;
                std::vector<Vec3> rib;
                float end = top(u0);
                for (int j = 0; j <= 10; ++j) rib.push_back({u0, apothem(end * j / 10.f), height(end * j / 10.f) + .014f});
                f.put(bar(rib, .013f, .04f, Z, seam, roofing, 2), {}, tone * .5f);
            }
            std::vector<Vec3> hip;
            for (int j = 0; j <= 12; ++j) hip.push_back({0, apothem(j / 12.f) / k, height(j / 12.f) + .012f});
            a.local(yaw(quarter + side * kPi / 4)).put(bar(hip, .075f, .05f, Z, seam, roofing, 2));
            f.box({0, eave - .012f, spring - .012f}, {2 * half + .01f, .03f, .06f}, seam, .003f);
        }
        a.put(lathe({{outer - .1f, spring - .06f}, {eave / k, spring - .015f}}, 8, patina, roofing, true), yaw(quarter));
    }

    void lantern() {
        auto a = group("Cupola", cupola);
        Mat4 turn = yaw(quarter);
        float z = height(1), r = neck / k;
        a.put(lathe({{r + .10f, z - .10f}, {r + .11f, z + .0f}, {r + .06f, z + .05f}, {r, z + .07f}, {r, z + .16f}, {r + .035f, z + .18f}, {r + .035f, z + .22f}, {r - .1f, z + .23f}}, 8, white, cupola, true), turn);
        float lo = z + .22f, hi = lo + .68f;
        a.put(lathe({{r - .13f, lo}, {r - .13f, hi}}, 8, mat_id(B::DarkInterior), cupola, true), turn);
        for (int side = 0; side < 8; ++side) {
            a.local(yaw(quarter + side * kPi / 4)).box({r - .045f, 0, (lo + hi) / 2}, {.085f, .10f, hi - lo}, white, .006f);
            auto f = a.local(face(side, neck - .06f));
            float w = 2 * neck * tangent - .13f;
            for (int i = 0; i < 9; ++i) f.local(at(0, 0, lo + .05f + i * .071f) * Mat4::rotation_x(-.75f)).box({}, {w, .075f, .011f}, white, .002f);
        }
        a.put(lathe({{r - .1f, hi - .02f}, {r + .02f, hi - .01f}, {r + .02f, hi + .06f}, {r + .06f, hi + .09f}, {r + .15f, hi + .11f}, {r + .15f, hi + .16f}, {r + .19f, hi + .20f}, {r + .19f, hi + .225f}, {r, hi + .23f}}, 8, white, cupola, true), turn);
        std::vector<Vec2> cap{{r + .16f, hi + .215f}, {r + .23f, hi + .225f}, {r + .23f, hi + .24f}};
        std::vector<Vec3> hip;
        for (int i = 0; i <= 12; ++i) {
            float t = i / 12.f, q = lerpf(r + .21f, .055f, t);
            cap.push_back({q, hi + .245f + .92f * (.28f * t + .72f * t * t)});
            hip.push_back({q + .003f, 0, cap.back().y + .008f});
        }
        a.put(lathe(cap, 8, patina, cupola, true), turn);
        for (int i = 0; i < 8; ++i) a.local(yaw(quarter + i * kPi / 4)).put(bar(hip, .03f, .028f, Z, seam, cupola, 2));
        float t = hi + 1.16f;
        a.put(lathe({{.085f, t - .03f}, {.095f, t}, {.06f, t + .03f}, {.035f, t + .06f}, {.035f, t + .10f}, {.09f, t + .14f}, {.135f, t + .21f}, {.145f, t + .27f},
                     {.125f, t + .34f}, {.07f, t + .39f}, {.03f, t + .42f}, {.045f, t + .45f}, {.03f, t + .48f}, {.014f, t + .62f}, {.004f, t + .92f}, {0, t + .93f}}, 28, gilt, cupola));

        auto l = group("Pendant lantern", lamp, at(0, 0, beam + .93f));
        l.rod({0, 0, -.75f}, {0, 0, 0}, .009f, iron);
        l.put(lathe({{.0f, -1.33f}, {.03f, -1.32f}, {.045f, -1.28f}, {.13f, -1.26f}, {.13f, -1.24f}, {0, -1.235f}}, 8, iron, lamp, true));
        l.put(lathe({{.2f, -.90f}, {.21f, -.88f}, {.08f, -.78f}, {.04f, -.74f}, {0, -.73f}}, 8, iron, lamp, true));
        l.put(lathe({{.122f, -1.24f}, {.19f, -.9f}}, 8, glass, lamp, true));
        for (int i = 0; i < 8; ++i) {
            float c = std::cos(i * kPi / 4), s = std::sin(i * kPi / 4);
            l.rod({.125f * c, .125f * s, -1.25f}, {.195f * c, .195f * s, -.89f}, .006f, iron, 6);
        }
        l.put(lathe({{.03f, -1.2f}, {.05f, -1.14f}, {.045f, -1.05f}, {.02f, -1.0f}, {0, -.99f}}, 16, white, lamp));
    }

    // One bay is modelled between columns and repeated on the seven closed sides.
    void balustrade() {
        float length = 2 * ring * k * tangent - .42f;
        Mesh m;
        m.default_material = iron;
        m.default_part = ironwork;
        auto add = [&](const Mesh& p, const Mat4& xf = {}) { geom_ops::append_mesh(m, p, xf); };
        auto box = [&](Vec3 c, Vec3 s, float e) { add(geom_ops::make_beveled_box(s * .5f, e, iron, ironwork), Mat4::translation(c)); };
        box({0, 0, .95f}, {length + .06f, .062f, .022f}, .007f);
        box({0, 0, .925f}, {length + .06f, .034f, .02f}, .003f);
        for (float z : {.76f, .12f}) box({0, 0, z}, {length + .04f, .024f, .024f}, .003f);
        for (float s : {-1.f, 1.f}) box({s * length / 2, 0, .47f}, {.034f, .034f, .95f}, .004f);
        int n = 2 * int(std::round(length / .23f));
        float pitch = length / n;
        for (int i = 1; i < n; ++i) add(geom_ops::make_cylinder(.0075f, .0075f, .64f, 8, 1, iron, ironwork, false), at(-length / 2 + i * pitch, 0, .12f));
        std::vector<Vec3> ringlet;
        for (int i = 0; i <= 12; ++i) ringlet.push_back({.066f * std::cos(i * kTwoPi / 12.001f), 0, .066f * std::sin(i * kTwoPi / 12.001f)});
        Mesh hoop = bar(ringlet, .012f, .012f, Y, iron, ironwork, 2);
        // S-scrolls: two opposed spirals joined by a straight stem.
        std::vector<Vec3> scroll;
        for (int i = 14; i >= 1; --i) {
            float t = i * .42f, r = .046f * std::exp(-.17f * t);
            scroll.push_back({.046f - r * std::cos(t), 0, .10f + r * std::sin(t)});
        }
        for (int i = 1; i <= 14; ++i) {
            float t = i * .42f, r = .046f * std::exp(-.17f * t);
            scroll.push_back({-.046f + r * std::cos(t), 0, -.10f - r * std::sin(t)});
        }
        Mesh ess = bar(scroll, .010f, .008f, Y, iron, ironwork, 2);
        for (int i = 0; i < n; ++i) {
            float x = -length / 2 + (i + .5f) * pitch;
            add(hoop, at(x, 0, .845f));
            if (i % 2) add(ess, at(x, 0, .44f) * Mat4::scale({i % 4 == 1 ? 1.f : -1.f, 1, 1}));
        }
        uint32_t bay = stock("Balustrade bay", m, {1.5f, .3f, .5f * wear});
        for (int side = 1; side < 8; ++side) place(bay, face(side, ring * k, stage));
    }

    void bench(Mat4 xf) {
        auto a = group("Park bench", seats, xf);
        for (float x : {-.78f, 0.f, .78f}) {
            a.put(bar({{x, -.28f, 0}, {x, -.23f, .22f}, {x, -.25f, .42f}, {x, -.36f, .86f}}, .05f, .022f, X, iron, seats));
            a.put(bar({{x, .24f, 0}, {x, .20f, .2f}, {x, .22f, .40f}, {x, 0, .405f}, {x, -.24f, .395f}}, .05f, .022f, X, iron, seats));
            if (x != 0) a.put(bar({{x, .22f, .40f}, {x, .25f, .56f}, {x, .2f, .645f}, {x, .0f, .64f}, {x, -.29f, .63f}}, .045f, .02f, X, iron, seats));
        }
        for (int i = 0; i < 6; ++i) a.box({0, .20f - i * .077f, .425f - .002f * i}, {1.8f, .062f, .03f}, slat, .006f, .3f * std::sin(i * 3.f));
        for (int i = 0; i < 5; ++i) a.local(at(0, -.255f - .024f * i, .50f + .078f * i) * Mat4::rotation_x(.24f)).box({}, {1.8f, .026f, .06f}, slat, .006f, .3f * std::sin(i * 2.f));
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
    bool paved(float x, float y, float margin) const {
        float d = length(Vec2{x, y});
        bool loop = d > outer + 1.62f - margin && d < outer + 3.02f + margin;
        bool lead = std::abs(x) < 1.55f + margin && y > 0 && y < 12.6f + margin;
        return loop || lead;
    }

    void ground() {
        auto a = group("Park walks", walks);
        float r0 = outer + 1.62f, r1 = outer + 3.02f;
        for (int i = 0; i < 24; ++i) {
            Rng r(seed.child("walk", i));
            float t0 = i * kTwoPi / 24 + .0012f, t1 = (i + 1) * kTwoPi / 24 - .0012f;
            std::vector<Vec2> flag;
            for (int j = 0; j <= 4; ++j) flag.push_back({r1 * std::cos(lerpf(t0, t1, j / 4.f)), r1 * std::sin(lerpf(t0, t1, j / 4.f))});
            for (int j = 4; j >= 0; --j) flag.push_back({r0 * std::cos(lerpf(t0, t1, j / 4.f)), r0 * std::sin(lerpf(t0, t1, j / 4.f))});
            if (std::abs((t0 + t1) / 2 - kHalfPi) < .2f) continue;
            a.put(extrude(flag, .14f, .008f, paving, walks), at(0, 0, -.105f + r.range(-.004f, .004f)), r.range(-.45f, .45f));
        }
        // Tapered stones close the ring against the straight walk.
        float sn = std::sin(kPi / 12), cs = std::cos(kPi / 12);
        for (float s : {-1.f, 1.f}) {
            std::vector<Vec2> taper{{1.535f, r0 * cs}, {r1 * sn - .004f, r1 * cs}, {1.535f, std::sqrt(r1 * r1 - 1.535f * 1.535f)}};
            if (s < 0) {
                std::reverse(taper.begin(), taper.end());
                for (auto& p : taper) p.x = -p.x;
            }
            a.put(extrude(taper, .14f, .008f, paving, walks), at(0, 0, -.105f), .2f * s);
        }
        float start = outer * k + 1.36f;
        int rows = int(std::round((12.6f - start) / 1.38f));
        for (int i = 0; i < rows; ++i)
            for (int j : {-1, 1}) {
                Rng r(seed.child("lead", i * 2 + (j > 0)));
                float h = (12.6f - start) / rows;
                a.box({j * .765f, start + (i + .5f) * h, -.035f + r.range(-.004f, .004f)}, {1.52f, h - .008f, .14f}, paving, .008f, r.range(-.45f, .45f));
            }
        auto b = group("Border", bed);
        b.put(patch(180, 14, mat_id(B::PineDuffLitter), bed, [&](float u, float v) {
            float t = -u * kTwoPi, r = lerpf(outer - .1f, r0 + .02f, v);
            Vec3 p{r * std::cos(t), r * std::sin(t), 0};
            p.z = .035f + .05f * std::sin(kPi * v) + .03f * fbm(p * 5 + drift, 3) - .10f * smoothstep(.88f, 1, v);
            // The bed stops at the foot of the steps.
            if (p.y > 0) p.z -= .3f * smoothstep(1.78f, 1.5f, std::abs(p.x));
            return p;
        }));
        auto g = group("Turf bed", lawn);
        g.put(patch(120, 120, turf, lawn, [&](float u, float v) {
            float x = lerpf(-16, 16, u), y = lerpf(-16, 16, v), d = length(Vec2{x, y});
            bool under = d < outer + 1.7f || paved(x, y, .06f);
            return Vec3{x, y, under ? -.08f : .012f + .01f * fbm(Vec3{x, y, 0} * 1.2f + drift, 3) - .2f * smoothstep(11, 16, d + fbm(Vec3{x, y, 0} * .4f, 2))};
        }));
        for (size_t i = 0; i < g.mesh.positions.size(); ++i) g.mesh.attrs[i].color_jitter = clampf(1.2f * fbm(g.mesh.positions[i] * .7f + drift, 3), -1, 1);

        float dry = saturate(cured() - .22f);
        // Four densities let the lawn thin out instead of ending at an edge.
        std::array<uint32_t, 12> sods;
        const int blades[] = {2600, 1100, 420, 130};
        for (int i = 0; i < 12; ++i) sods[i] = sod(seed.child("sod", i), lawn, .42f + .06f * (i / 3), blades[i / 3], .055f, saturate(dry + .05f * (i % 3)));
        std::array<uint32_t, 3> edges;
        for (int i = 0; i < 3; ++i) edges[i] = tuft(seed.child("edge", i), lawn, 34, .06f, .09f, dry);
        for (int j = -52; j <= 52; ++j)
            for (int i = -52; i <= 52; ++i) {
                Rng r(seed.child("lawn", (j + 60) * 200 + i + 60));
                float x = (i + r.range(-.4f, .4f)) * .33f, y = (j + r.range(-.4f, .4f)) * .33f, d = length(Vec2{x, y}), tone = r.range(.86f, 1.02f);
                float patchy = fbm(Vec3{x, y, 0} * .35f + drift, 3), spin = r.uniform() * kTwoPi, keep = r.uniform();
                int kind = r.range_int(0, 2);
                if (d < outer + 1.7f || paved(x, y, .40f) || keep < smoothstep(12, 17, d + 3 * patchy)) continue;
                // The mown sward pales into the rougher grass beyond the park.
                float rough = smoothstep(8, 16, d + 2 * patchy);
                tone *= 1 + .16f * patchy + .3f * rough;
                int sparse = std::min(3, int(4.6f * smoothstep(6.5f, 14, d + 2.5f * patchy + 1.5f * keep)));
                place(sods[3 * sparse + kind], at(x, y, .01f) * yaw(spin) * Mat4::scale({1, 1, (1 + .5f * rough) * (1 - .7f * env.snow_load)}), Vec3{tone * (1 + .2f * patchy + .2f * rough), tone, tone * .92f});
            }
        for (int i = 0; i < 7500; ++i) {
            Rng r(seed.child("verge", i));
            float x = r.range(-11.5f, 11.5f), y = r.range(-11.5f, 12.8f), size = r.range(.4f, .85f), spin = r.uniform() * kTwoPi, tone = r.range(.75f, 1.05f);
            if (!paved(x, y, .46f) || paved(x, y, .012f) || length(Vec2{x, y}) < outer + 1.55f) continue;
            place(edges[i % 3], at(x, y, 0) * yaw(spin) * Mat4::scale(size), Vec3(tone));
        }

        std::array<uint32_t, 3> hedge;
        for (int i = 0; i < 3; ++i) hedge[i] = shrub(seed.child("boxwood", i), shrubs, box_leaf, .085f, 210, .66f);
        bool flowering = env.season > .3f && env.season < .78f && env.snow_load < .2f;
        std::array<uint32_t, 2> greens{shrub(seed.child("bedding", 0), shrubs, box_leaf, .17f, 40, .8f), shrub(seed.child("bedding", 1), shrubs, box_leaf, .15f, 44, .9f)};
        std::array<uint32_t, 2> blooms{shrub(seed.child("bloom", 0), shrubs, petal, .15f, 12, .85f), shrub(seed.child("bloom", 1), shrubs, pale, .11f, 16, .9f)};
        for (int i = 0; i < 54; ++i) {
            Rng r(seed.child("hedge", i));
            float t = (i + r.range(-.2f, .2f)) * kTwoPi / 54, size = r.range(.52f, .64f), d = outer + r.range(.58f, .7f), spin = r.uniform() * kTwoPi, tone = r.range(.8f, 1.08f);
            if (std::abs(std::remainder(t - kHalfPi, kTwoPi)) < .5f) continue;
            // The planting breaks at every second corner to show the stonework.
            if (std::abs(std::remainder(t - quarter, kPi / 2)) < .13f) continue;
            place(hedge[i % 3], at(d * std::cos(t), d * std::sin(t), .04f) * yaw(spin) * Mat4::scale({size, size, size * 1.12f}), Vec3(tone));
        }
        for (int i = 0; i < 190; ++i) {
            Rng r(seed.child("annual", i));
            float t = (i + r.range(-.4f, .4f)) * kTwoPi / 190, d = outer + r.range(1.14f, 1.44f), size = r.range(.14f, .2f), spin = r.uniform() * kTwoPi, tone = r.range(.8f, 1.1f);
            if (std::abs(std::remainder(t - kHalfPi, kTwoPi)) < .37f) continue;
            Mat4 xf = at(d * std::cos(t), d * std::sin(t), .04f) * yaw(spin) * Mat4::scale(size);
            if (env.season > .15f && env.season < .9f) place(greens[i % 2], xf, Vec3(tone));
            if (flowering) place(blooms[(i / 5) % 2], xf * at(0, 0, .12f), Vec3(tone));
        }
        float falling = smoothstep(.58f, .74f, env.season) * (1 - smoothstep(.86f, 1, env.season));
        std::array<uint32_t, 3> leaves;
        for (int i = 0; i < 3; ++i) leaves[i] = dead_leaf(seed.child("leaf", i), litter, dead);
        for (int i = 0; i < int(30 + 4200 * falling); ++i) {
            Rng r(seed.child("fall", i));
            Vec2 q = r.disk() * 11.5f;
            if (length(q) < outer + .2f) continue;
            float size = r.range(.05f, .1f), spin = r.uniform() * kTwoPi, tip = r.range(-.4f, .4f), red = r.range(.6f, 1.5f), tone = r.range(.6f, 1.3f);
            float z = paved(q.x, q.y, 0) ? .037f : .055f;
            place(leaves[i % 3], at(q.x, q.y, z) * yaw(spin) * Mat4::rotation_x(tip) * Mat4::scale(size), Vec3{tone, tone * red * .8f, tone});
        }
        for (float s : {-1.f, 1.f}) {
            Mat4 bowl = at(s * 1.52f, (outer - .02f) * k + 1.78f, 1.17f);
            if (env.season > .15f && env.season < .9f) place(greens[0], bowl * Mat4::scale({.27f, .27f, .34f}));
            if (flowering) place(blooms[0], bowl * at(0, 0, .05f) * Mat4::scale({.25f, .25f, .34f}));
        }
        for (float s : {-1.f, 1.f}) bench(at(s * 2.45f, 11.0f, .02f) * yaw(s * kHalfPi));
        CutoutVolume pad;
        pad.half_extents = {12.5f, 13, 1};
        pad.blend_width = 7;
        asset.cutouts.push_back(pad);
        auto& h = asset.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 12;
        h.patch_radius = 42;
        h.slope_deg = .5f;
        h.relief_amplitude = .25f;
        h.grass_density = 3;
        h.preferred_target_z = 3.6f;
        h.preferred_camera_dist = 10;
    }

    void build() {
        base();
        stairs();
        colonnade();
        entablature();
        roof();
        lantern();
        balustrade();
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        ground();
        asset.estimated_mass_kg = 1.05e5 * width * width / 64;
        complete();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_bandstand_pavilion";
    out.category = "structure.civic";
    out.meshes.reserve(32);
    Pavilion pavilion{{out, seed, env}, clampf(params.get_float("width", 8), 6.8f, 10)};
    pavilion.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_bandstand_pavilion", "structure.civic",
                    "Octagonal park bandstand with fluted columns, iron balustrade and a bell-cast verdigris roof on a cast-stone plinth",
                    generate)
