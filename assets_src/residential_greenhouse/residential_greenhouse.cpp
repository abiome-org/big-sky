#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
float square(float x) { return x * x; }
// Half sine over [0, 1]. Clamped because sin(pi) rounds below zero, which breaks fractional powers.
float arch(float t) { return std::max(0.f, std::sin(kPi * t)); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Appends hard-surface parts to one mesh, with a finish and semantic ID per face.
struct Frame {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Frame local(const Mat4& m) const { return {mesh, part, xf * m}; }
    Frame shift(float x, float y, float z) const { return local(at(x, y, z)); }
    Frame as(PartId p) const { return {mesh, p, xf}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, xf, tint); }
    void box(Vec3 c, Vec3 size, M mat, float bevel = 0, float tint = 0) const {
        local(Mat4::translation(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M mat, int n = 12, float tip = -1) const {
        auto f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(b - a), n, 1, mat, part));
    }
    void tube(const std::vector<Vec3>& path, float r, M mat, int n = 12, int steps = 5) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
};

// Regular grid with its own normal chart, so neighbouring patches keep a hard arris.
template<class F>
void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

struct Finish {
    Vec3 heart, silver; // sheltered heartwood and photo-degraded surface, linear RGB
    float nirHeart, nirSilver;
    float grey;         // mean progress from heart to silver
    M mat;
};

// Sawn stock carries measured-style RGB + NIR per vertex. The shader's wood
// grain runs along world Z only, so lengthwise figure is baked for every member.
struct Timber {
    Mesh& mesh;
    // Local X follows the grain, Y the width and Z the thickness.
    template<class Shape, class Paint>
    void plank(const Mat4& xf, Vec3 size, PartId part, const Finish& f, Seed key, int nl, int nw, float bevel,
               Shape shape, Paint paint) const {
        Mesh m;
        m.default_material = f.mat;
        m.default_part = part;
        Rng r(key);
        Vec3 off = r.unit_sphere() * 40;
        float tone = r.normal(0, .15f), drift = r.normal(0, .13f), ring = r.range(26, 60);
        Vec2 knot[3];
        for (auto& k : knot) {
            float a = r.range(-.5f, .5f), b = r.range(-.44f, .44f);
            k = {a * size.x, b * size.y};
        }
        int knots = r.range_int(0, 3);
        Vec3 h = size * .5f, in{h.x, h.y - bevel, h.z - bevel};
        std::vector<Vec3> raw;
        auto grid = [&](int nu, int nv, auto point, bool flip) {
            patch(m, nu, nv, [&](float u, float v) {
                raw.push_back(point(u, v));
                return shape(raw.back());
            }, flip);
        };
        for (float s : {-1.f, 1.f}) {
            grid(nl, nw, [&](float u, float v) {
                return Vec3{lerpf(-h.x, h.x, u), lerpf(-in.y, in.y, v), s * h.z}; }, s < 0);
            grid(nl, 1, [&](float u, float v) {
                return Vec3{lerpf(-h.x, h.x, u), s * h.y, lerpf(-in.z, in.z, v)}; }, s > 0);
            for (float t : {-1.f, 1.f})
                grid(nl, 1, [&](float u, float v) {
                    return Vec3{lerpf(-h.x, h.x, u), s * lerpf(h.y, in.y, v), t * lerpf(in.z, h.z, v)};
                }, s * t > 0);
            grid(nw + 2, 1, [&](float u, float v) {
                float k = u * (nw + 2);
                float y = k < .5f ? -h.y : k > nw + 1.5f ? h.y : lerpf(-in.y, in.y, (k - 1) / nw);
                return Vec3{s * h.x, y, (2 * v - 1) * (std::abs(y) > in.y + 1e-5f ? in.z : h.z)}; }, s < 0);
        }
        geom_ops::compute_normals(m);
        m.vertex_albedo.reserve(raw.size());
        for (Vec3 p : raw) {
            Vec3 q = p + off;
            float wander = .02f * gradient_noise({q.x * 1.9f, q.y * 6, q.z * 6});
            float fine = fbm({q.x * 2.3f, (q.y + wander) * 71, q.z * 71}, 3);
            float figure = std::sin(ring * kTwoPi * (q.y + wander + .6f * q.z));
            float cloud = fbm({q.x * 1.7f, q.y * 9, q.z * 9}, 3);
            float edge = smoothstep(.09f, 0, h.x - std::abs(p.x));
            float grey = saturate(f.grey + drift + .55f * cloud + .2f * fine);
            float gain = 1 + tone + .5f * fine + .09f * figure + .22f * cloud - .2f * edge * (.6f + fine);
            Vec3 rgb = lerp(f.heart, f.silver, grey);
            for (int k = 0; k < knots; ++k) {
                float d = std::hypot((p.x - knot[k].x) * .55f, p.y - knot[k].y);
                float core = smoothstep(.017f, .006f, d), halo = smoothstep(.034f, .015f, d);
                gain *= 1 - .52f * core - .16f * halo;
            }
            Vec4 c{rgb * std::max(.25f, gain), lerpf(f.nirHeart, f.nirSilver, grey) * lerpf(1, gain, .6f)};
            paint(p, c);
            m.vertex_albedo.push_back(c);
        }
        geom_ops::append_mesh(mesh, m, xf);
    }
    void plank(const Mat4& xf, Vec3 size, PartId part, const Finish& f, Seed key, int nl = 8, int nw = 4,
               float bevel = .003f) const {
        plank(xf, size, part, f, key, nl, nw, bevel, [](Vec3 p) { return p; }, [](Vec3, Vec4&) {});
    }
};

void trim(Mesh& m) {
    // Shading derives its tangent from the normal. No UV parameterization is used.
    m.tangents.clear();
    m.uvs.clear();
    m.tangents.shrink_to_fit();
    m.uvs.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_parts.shrink_to_fit();
    m.face_materials.shrink_to_fit();
}

M tinted(MaterialLibrary& lib, M from, const char* name, Vec3 rgb, float nir, float rough, D detail) {
    auto m = lib.get(from);
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    m.weathering_tint = rgb * .42f + Vec3{.03f, .027f, .019f};
    return lib.register_material(m);
}

// Ribbon grasses. Blades arch away from the crown and taper to a point.
uint32_t tuft(AssetGeometry& out, Seed key, PartId part, int blades, float radius, Vec2 height, float splay,
              float dry, bool heads) {
    Prototype p;
    p.name = heads ? "Seeding bunchgrass" : "Turf";
    p.curves.resize(2);
    for (int j = 0; j < 2; ++j) {
        p.curves[j].part = part;
        p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
    }
    for (int i = 0; i < blades; ++i) {
        Rng r(key.child("blade", i));
        Vec2 d = r.disk();
        Vec3 root = Vec3{d.x, d.y, 0} * radius - Z * .012f;
        float h = r.range(height.x, height.y), bend = r.range(.2f, 1.f) * splay;
        Vec3 bow = (radial(i * 2.39996f) + X * .2f) * (h * bend);
        float w = r.range(.0012f, .0026f) * (heads ? 1.25f : 1.f), tint = r.range(-.85f, .8f);
        auto& set = p.curves[r.chance(dry)];
        Vec3 tip = root + Z * (h * (1 - .33f * bend)) + bow;
        set.add_strand({root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f, tip},
                       {w, w * .95f, w * .6f, .00015f}, tint);
        if (heads && i % 6 == 0) {
            Vec3 stem = root + Z * (h * 1.32f) + bow * .45f;
            p.curves[1].add_strand({root, root + Z * (h * .8f) + bow * .12f, stem}, {.0009f, .0008f, .0006f}, tint);
            for (int k = 0; k < 9; ++k) {
                Vec3 a = lerp(root + Z * (h * .8f) + bow * .12f, stem, .5f + .06f * k);
                p.curves[1].add_strand({a, a + radial(k * 2.4f) * .011f + Z * .021f}, {.0017f, .0004f}, tint);
            }
        }
    }
    return out.add_prototype(std::move(p));
}

// Folded leaf with a midrib crease: `n` points along the X axis, blade width from `half`.
template<class F>
void leaf(Mesh& m, const Mat4& xf, float len, F half, float droop, float fold, M mat, PartId part, float tint,
          int n = 4) {
    uint32_t base = m.positions.size();
    for (int i = 0; i <= n; ++i) {
        float t = float(i) / n, w = half(t) * len;
        float z = -droop * len * t * t;
        for (float s : {-1.f, 0.f, 1.f}) {
            m.positions.push_back(xf.transform_point({t * len, s * w, z + std::abs(s) * w * fold}));
            m.uvs.push_back({.5f + .5f * s, t});
            SurfaceAttrs a;
            a.color_jitter = tint;
            m.attrs.push_back(a);
        }
        if (i == n) continue;
        uint32_t a = base + 3 * i;
        m.indices.insert(m.indices.end(), {a, a + 4, a + 1, a, a + 3, a + 4, a + 1, a + 5, a + 2, a + 1, a + 4, a + 5});
        m.face_materials.insert(m.face_materials.end(), 4, mat);
        m.face_parts.insert(m.face_parts.end(), 4, part);
    }
}

M foliage(MaterialLibrary& lib, const char* name, Vec3 rgb, float nir) {
    auto m = lib.get(mat_id(B::LiveGrass));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .8f, .33f);
    m.roughness = .46f;
    m.bump_scale = 70;
    return lib.register_material(m);
}

float dormancy(const EnvState& env) {
    return std::max(smoothstep(.2f, .05f, env.season), smoothstep(.8f, .97f, env.season));
}

// Mown fescue that thins toward an irregular margin. `keep` masks paving and
// structures, `level` returns the finished grade.
template<class Keep, class Level>
void lawn(AssetGeometry& out, Seed key, PartId part, const EnvState& env, Vec2 centre, Vec2 half, float density,
          Keep keep, Level level) {
    float dry = saturate(.05f + .6f * dormancy(env) + .1f * (1 - env.moisture) * smoothstep(.3f, .55f, env.season));
    std::array<InstanceGroup, 3> beds;
    for (int i = 0; i < 3; ++i)
        beds[i].prototype_index = tuft(out, key.child("turf", i), part, 230, .25f, {.035f, .085f}, .9f, dry, false);
    Vec3 phase = Rng(key.child("phase")).unit_sphere() * 23;
    for (int i = 0; i < int(4 * half.x * half.y * density); ++i) {
        Rng r(key.child("sod", i));
        float x = r.range(-1, 1), y = r.range(-1, 1), spin = r.uniform() * kTwoPi, pick = r.uniform();
        float size = r.range(.8f, 1.25f), hue = r.range(-.14f, .14f);
        int kind = r.range_int(0, 2);
        float rim = std::cbrt(std::abs(x * x * x) + std::abs(y * y * y));
        Vec3 p{centre.x + x * half.x, centre.y + y * half.y, 0};
        float patchy = gradient_noise(phase + p * .8f) + .5f * gradient_noise(phase + p * .23f);
        float cover = smoothstep(1, .72f, rim + .16f * patchy);
        if (pick > cover * (1 + .4f * patchy) || !keep(p.x, p.y)) continue;
        p.z = level(p.x, p.y);
        // Alternate mower passes lay the blades over in opposite directions.
        float stripe = .06f * std::tanh(5 * std::sin(p.y * kPi / .53f));
        hue += .25f * patchy;
        InstanceState st;
        st.tint_scale = Vec3{1.04f + hue, 1.08f + .3f * hue, .93f} * (1.04f + .22f * patchy + stripe);
        // Shoots on a bank stand between plumb and square to the slope.
        Vec3 rise{level(p.x - .1f, p.y) - level(p.x + .1f, p.y), level(p.x, p.y - .1f) - level(p.x, p.y + .1f), .2f};
        Basis b = Basis::from_normal(normalize(rise));
        beds[kind].add(Mat4::from_basis(b.tangent, b.bitangent, b.normal, p) * Mat4::rotation_z(spin) *
                           Mat4::scale({1.1f, 1.1f, size * (.55f + .45f * cover) * (1 + .3f * patchy)}), st);
    }
    for (auto& b : beds)
        if (b.count()) out.instances.push_back(std::move(b));
}

// A level, uncluttered yard for single-asset inspection renders.
void yard(TerrainHint& h, float radius) {
    h.relief_amplitude = 0;
    h.slope_deg = 0;
    h.ground_material = h.accent_material = mat_id(B::MossLichen);
    h.accent_radius = 3;
    h.patch_radius = radius;
    h.scatter_grass = false;
}

// Surface of revolution from a (radius, height) section, one chart per segment.
Mesh lathe(const std::vector<Vec2>& section, int n, M mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    for (size_t i = 0; i + 1 < section.size(); ++i)
        patch(m, n, 1, [&](float u, float v) {
            Vec2 p = section[i] * (1 - v) + section[i + 1] * v;
            return radial(u == 1 ? 0 : u * kTwoPi) * p.x + Z * p.y;
        });
    geom_ops::compute_normals(m);
    return m;
}

struct Habit {
    const char* name;
    int stems, nodes;        // stems per plant, leaf nodes per stem
    float height, spread;    // metres
    float leafLength, slim;  // blade length and half-width ratio
    float droop, blooms;     // leaf droop, probability that a stem flowers
    M foliage, flower;
};

// Herbaceous plant with spiralled leaves on arching stems, optionally in flower or fruit.
uint32_t herb(AssetGeometry& out, Seed key, PartId part, const Habit& h, float fruit = 0) {
    Prototype p;
    p.name = h.name;
    auto& stems = p.curves.emplace_back();
    stems.type = CurveSet::CurveType::RoundBSpline;
    stems.material = h.foliage;
    stems.part = part;
    Mesh m, fruits;
    for (int i = 0; i < h.stems; ++i) {
        Rng r(key.child("stem", i));
        float a = i * 2.39996f + r.range(-.3f, .3f), reach = h.spread * std::sqrt((i + .4f) / h.stems), tall = h.height * r.range(.68f, 1.08f);
        Vec3 out_dir = radial(a), tip = out_dir * reach + Z * tall, mid = out_dir * (reach * .35f) + Z * (tall * .62f);
        auto at_t = [&](float t) { return mid * (2 * t * (1 - t)) + tip * (t * t) + out_dir * (.012f * (1 - t)); };
        float w = .0016f + .0035f * h.height;
        stems.add_strand({at_t(0), at_t(.33f), at_t(.66f), at_t(1)}, {w, w * .8f, w * .6f, w * .3f}, r.range(-.5f, .5f));
        for (int k = 0; k < h.nodes; ++k) {
            float t = lerpf(.16f, 1.f, (k + .7f) / h.nodes), len = h.leafLength * r.range(.7f, 1.12f) * (1.1f - .5f * t * t);
            float yaw = a + k * 2.39996f, rise = r.range(-.75f, -.05f) - .35f * t, tint = r.range(-.7f, .45f) + .35f * t;
            float slim = h.slim;
            leaf(m, Mat4::translation(at_t(t)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(rise), len,
                 [slim](float q) { return slim * std::pow(arch(std::pow(q, .78f)), .85f) + .004f; }, h.droop, .24f, h.foliage, part, tint);
        }
        bool blossom = r.chance(h.blooms);
        float lift = r.range(.02f, .07f);
        if (blossom) {
            Vec3 c = tip + Z * lift;
            stems.add_strand({tip, tip + Z * lift * .5f, c}, {w * .4f, w * .35f, w * .3f});
            for (int k = 0; k < 16; ++k) {
                Vec3 d = radial(k * 2.39996f) * (.016f * std::sqrt(float(k))) * .55f;
                leaf(m, Mat4::translation(c + d * .7f + Z * (.012f - 7 * length_sq(d))) * Mat4::rotation_z(k * 2.39996f) * Mat4::rotation_y(-.5f + .05f * k), .02f,
                     [](float q) { return .45f * arch(std::pow(q, .7f)); }, .3f, .15f, h.flower, part, r.range(-.5f, .5f), 2);
            }
        } else if (r.chance(fruit)) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 0;
            o.ridge_strength = .03f;
            o.micro_roughness = 0;
            o.flatten_bottom = 0;
            o.material = h.flower;
            o.part = part;
            for (int k = 0; k < 3; ++k) {
                Vec3 c = at_t(.35f + .2f * k) + radial(a + k * 2) * .035f - Z * .03f;
                geom_ops::append_mesh(fruits, geom_ops::make_displaced_rock(key.child("stem", i).child("fruit", k), Vec3(.026f), o), Mat4::translation(c));
            }
        }
    }
    geom_ops::compute_normals(m);
    p.meshes.push_back(std::move(m));
    if (!fruits.empty()) p.meshes.push_back(std::move(fruits));
    return out.add_prototype(std::move(p));
}

// Ridge runs along X with the door in the +X gable. Glazing bars land on a
// cast sill over a one-brick kneewall.
struct Greenhouse {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float hx = .5f * clampf(params.get_float("length", 4.5f), 2.4f, 12);
    float hy = .5f * clampf(params.get_float("width", 3.2f), 2, 5);
    float knee = clampf(params.get_float("kneewall", .6f), .3f, 1), sill = knee + .055f;
    float eave = 1.98f, ridge = eave + hy * .58f, vent = clampf(params.get_float("vent_open_deg", 27), 0, 55);
    int bays = std::max(3, int(std::lround(2 * hx / .5625f)));
    float bay = 2 * hx / bays, door = .43f;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId masonry = out.register_part("Brick kneewall", "building.foundation");
    PartId mortarbed = out.register_part("Mortar joints", "building.mortar");
    PartId coping = out.register_part("Cast sill", "building.sill");
    PartId frame = out.register_part("Aluminium glazing bars", "building.framing");
    PartId pane = out.register_part("Horticultural glass", "building.glass");
    PartId vents = out.register_part("Hinged roof vents", "building.vent");
    PartId entry = out.register_part("Glazed door", "building.door");
    PartId rain = out.register_part("Gutters and water butt", "building.drainage");
    PartId bench = out.register_part("Potting benches", "furniture.bench");
    PartId pots = out.register_part("Terracotta and trays", "furniture.planter");
    PartId plants = out.register_part("Crops and ornamentals", "vegetation.crop");
    PartId path = out.register_part("Floor and path", "ground.paving");
    PartId grass = out.register_part("Lawn and border", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M brick = mat_id(B::WeatheredRedBrick), mortar = mat_id(B::LimeMortar), glass = pale_glass();
    M cast = finish("cast_stone_sill", B::LimeMortar, {.33f, .305f, .255f}, .36f, .84f, D::LimeMortar, .2f, 70);
    M alu = alloy("oxidized_aluminium", {.47f, .475f, .47f}, .44f, .82f);
    M gasket = finish("glazing_gasket", B::CastConcrete, {.022f, .022f, .021f}, .03f, .7f, D::None, 0, 1);
    M clay = finish("terracotta", B::LimeMortar, {.33f, .128f, .062f}, .39f, .86f, D::LimeMortar, .2f, 85);
    M pale = finish("limed_terracotta", B::LimeMortar, {.36f, .2f, .125f}, .42f, .9f, D::LimeMortar, .25f, 60);
    M plastic = finish("seed_tray", B::CastConcrete, {.02f, .021f, .021f}, .05f, .5f, D::None, 0, 1);
    M butt = finish("water_butt_polyethylene", B::CastConcrete, {.028f, .05f, .036f}, .21f, .46f, D::LimeMortar, .04f, 40);
    M can = alloy("zinc_watering_can", {.36f, .37f, .37f}, .4f, .85f);
    M cloth = finish("woven_sack", B::LimeMortar, {.33f, .27f, .18f}, .43f, .93f, D::LimeMortar, .3f, 210);
    M slab = finish("riven_paver", B::LimeMortar, {.235f, .217f, .182f}, .27f, .87f, D::LimeMortar, .26f, 44);
    M sawn = finish("greenhouse_larch", B::WeatheredTimber, {.3f, .2f, .11f}, .48f, .78f, D::LimeMortar, .12f, 95);
    M leafy = foliage(lib, "basil_leaf", {.05f, .115f, .024f}, .5f);
    M deepgreen = foliage(lib, "tomato_leaf", {.031f, .073f, .018f}, .47f);
    M silvery = foliage(lib, "sage_leaf", {.12f, .15f, .094f}, .5f);
    M red = foliage(lib, "geranium_petal", {.46f, .024f, .021f}, .52f);
    M mauve = foliage(lib, "lavender_floret", {.17f, .1f, .32f}, .5f);
    M ripe = finish("ripe_tomato", B::CastConcrete, {.42f, .035f, .013f}, .48f, .22f, D::None, 0, 1);
    Mesh hard{};
    Mesh lights{};

    M finish(const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
        auto m = lib.get(tinted(lib, mat_id(from), name, rgb, nir, rough, detail));
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.roughness_variation = .06f;
        m.coat_roughness = std::max(m.coat_roughness, .6f * rough);
        return lib.set_material(m);
    }
    M alloy(const char* name, Vec3 rgb, float rough, float metallic) {
        auto m = lib.get(finish(name, B::GalvanizedSteel, rgb, .43f, rough, D::None, 0, 1));
        m.metallic = metallic;
        m.anisotropy = 0;
        return lib.set_material(m);
    }
    M pale_glass() {
        // Dust and a trace of algae cost horticultural glass some transmission.
        auto m = lib.get(mat_id(B::ArchitecturalGlass));
        float dirt = .16f * wear;
        m.name = "horticultural_glass";
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.89f, .92f, .895f} * (1 - dirt), .84f * (1 - dirt));
        m.roughness = .02f;
        return lib.register_material(m);
    }

    float roof(float y) const { return ridge - (ridge - eave) * std::abs(y) / hy; }

    void light(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Seed key) {
        // Each sheet sits a fraction of a degree out of plane in its putty.
        Rng r(key);
        Vec3 n = normalize(cross(b - a, d - a));
        float e[4];
        for (float& v : e) v = r.range(-.0022f, .0022f);
        uint32_t k = lights.positions.size();
        for (Vec3 p : {a + n * e[0], b + n * e[1], c + n * e[2], d + n * e[3]}) lights.positions.push_back(p);
        lights.indices.insert(lights.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
    }
    void bar(const Frame& f, Vec3 a, Vec3 b, float w, float h, Vec3 facing) const {
        Vec3 u = normalize(b - a), n = normalize(facing - u * dot(facing, u)), v = cross(n, u);
        auto g = f.local(Mat4::from_basis(u, v, n, (a + b) * .5f));
        g.box({}, {length(b - a), w, h}, alu, .0025f);
        // Dark seal either side of the exposed cap.
        g.box({0, 0, h * .18f}, {length(b - a) - .004f, w + .006f, h * .22f}, gasket);
    }

    void base() {
        BrickWallOptions o;
        o.height = knee + .16f;
        o.thickness = .215f;
        o.brick_part = masonry;
        o.mortar_part = mortarbed;
        o.brick_material = brick;
        o.mortar_material = mortar;
        o.mortar_recess = .006f;
        Frame f{hard, masonry};
        o.length = 2 * hx + .06f;
        for (float s : {-1.f, 1.f})
            f.local(at(0, s * (hy - .0775f), -.16f)).add(geom_ops::make_brick_wall(seed.child("long", s > 0), o));
        o.length = 2 * hy - .37f;
        f.local(at(-hx + .0775f, 0, -.16f) * Mat4::rotation_z(kHalfPi)).add(geom_ops::make_brick_wall(seed.child("gable", 0), o));
        o.openings.push_back({-door - .03f, door + .03f, -.1f, o.height + 1, false});
        f.local(at(hx - .0775f, 0, -.16f) * Mat4::rotation_z(kHalfPi)).add(geom_ops::make_brick_wall(seed.child("gable", 1), o));
        // Strip footing, sill lengths with weathered joints, and the threshold.
        f.box({0, 0, -.33f}, {2 * hx + .36f, 2 * hy + .36f, .34f}, mat_id(B::WeatheredConcrete), .02f);
        auto c = f.as(coping);
        int n = std::max(2, int(std::lround(2 * hx / .9f)));
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < n; ++i)
                c.box({(i + .5f - n * .5f) * (2 * hx + .1f) / n, s * (hy - .07f), knee + .0275f}, {(2 * hx + .1f) / n - .004f, .27f, .055f}, cast, .008f,
                      .5f * std::sin(i * 7 + s));
        c.box({-hx + .07f, 0, knee + .0275f}, {.27f, 2 * hy - .415f, .055f}, cast, .008f);
        float run = hy - .2075f - door - .03f;
        for (float s : {-1.f, 1.f}) c.box({hx - .07f, s * (door + .03f + run / 2), knee + .0275f}, {.27f, run, .055f}, cast, .008f, .2f * s);
        c.box({hx - .05f, 0, .012f}, {.36f, 2 * door + .06f, .11f}, cast, .012f);
    }

    void skeleton() {
        Frame f{hard, frame};
        for (int s : {-1, 1}) {
            float y = s * hy;
            Vec3 roofN = normalize(Vec3{0, s * (ridge - eave), hy});
            for (int i = 0; i <= bays; ++i) {
                float x = -hx + i * bay;
                bool end = i == 0 || i == bays;
                bar(f, {x, y, sill}, {x, y, eave}, end ? .05f : .026f, end ? .05f : .042f, Y * float(s));
                bar(f, {x, y, eave}, {x, 0, ridge}, end ? .05f : .026f, end ? .05f : .042f, roofN);
            }
            bar(f, {-hx, y, sill + .018f}, {hx, y, sill + .018f}, .05f, .036f, Y * float(s));
            bar(f, {-hx, y, eave}, {hx, y, eave}, .058f, .07f, Y * float(s));
            bar(f, {-hx, .5f * y, roof(.5f * y) - .035f}, {hx, .5f * y, roof(.5f * y) - .035f}, .024f, .03f, roofN);
            for (int i = 0; i < bays; ++i) {
                float a = -hx + i * bay + .013f, b = a + bay - .026f, mid = .5f * (sill + eave);
                float o = s * .012f;
                Seed k = seed.child("light", i).child(s > 0);
                auto face = [&](Vec3 p, Vec3 q, Vec3 r, Vec3 t, Seed key) { s > 0 ? light(q, p, t, r, key) : light(p, q, r, t, key); };
                face({a, y + o, sill + .03f}, {b, y + o, sill + .03f}, {b, y + o, mid + .008f}, {a, y + o, mid + .008f}, k.child("low"));
                face({a, y + 1.4f * o, mid - .006f}, {b, y + 1.4f * o, mid - .006f}, {b, y + 1.4f * o, eave - .03f}, {a, y + 1.4f * o, eave - .03f}, k.child("high"));
                float m = .47f * y;
                auto up = [&](float x, float yy, float lift) { return Vec3{x, yy, roof(yy)} + roofN * lift; };
                face(up(a, y * .985f, .012f), up(b, y * .985f, .012f), up(b, m * .97f, .012f), up(a, m * .97f, .012f), k.child("eaves"));
                if (!vented(i)) face(up(a, m, .017f), up(b, m, .017f), up(b, .03f * s, .017f), up(a, .03f * s, .017f), k.child("ridge"));
                // Lap clips and the dark capillary joint where panes overlap.
                f.box({(a + b) / 2, y + 1.7f * o, mid + .001f}, {bay - .03f, .002f, .007f}, gasket);
            }
            // Opening casements, hinged under the ridge capping.
            for (int i = 0; i + 1 < bays; ++i) {
                if (i % 4 != 1) continue;
                float cx = -hx + (i + 1) * bay, w = 2 * bay - .012f, len = .54f * length(Vec2{hy, ridge - eave});
                float open = deg_to_rad(s > 0 ? vent : vent * .12f);
                Vec3 down = normalize(Vec3{0, float(s) * hy, eave - ridge});
                Vec3 hinge = Vec3{cx, .025f * s, ridge + .012f};
                Mat4 swing = Mat4::rotation_x(s * open);
                Vec3 d = swing.transform_vector(down), nn = swing.transform_vector(roofN);
                auto v = f.as(vents);
                for (float e : {-1.f, 1.f}) bar(v, hinge + X * (e * w / 2), hinge + X * (e * w / 2) + d * len, .03f, .032f, nn);
                bar(v, hinge, hinge + d * len, .02f, .026f, nn);
                for (float t : {.015f, 1.f}) bar(v, hinge + X * (-w / 2) + d * (len * t), hinge + X * (w / 2) + d * (len * t), .036f, .034f, nn);
                for (float e : {-1.f, 0.f}) {
                    Vec3 p = hinge + X * (e * w / 2 + (e < 0 ? .012f : .01f)), q = p + X * (w / 2 - .022f);
                    face_out(p + d * .02f, q + d * .02f, q + d * len, p + d * len, nn, seed.child("casement", i).child(int(e) + 2));
                }
                // Perforated stay and its pin on the purlin.
                Vec3 tip = hinge + d * (len - .02f), foot = hinge + down * (len - .02f) - roofN * .05f;
                f.as(vents).rod(tip, foot - Z * .16f, .0065f, alu, 8);
                f.as(vents).box(foot, {.05f, .03f, .03f}, alu, .003f);
            }
        }
        // Ridge capping with cast finials, plus wind ties.
        f.box({0, 0, ridge + .024f}, {2 * hx + .05f, .085f, .024f}, alu, .008f);
        f.box({0, 0, ridge - .03f}, {2 * hx, .03f, .07f}, alu, .003f);
        for (float s : {-1.f, 1.f})
            f.shift(s * (hx + .004f), 0, ridge + .03f).add(lathe({{.024f, 0}, {.024f, .02f}, {.011f, .035f}, {.011f, .06f}, {.027f, .085f}, {.027f, .1f}, {.008f, .13f}, {.002f, .2f}}, 18, alu, frame));
        for (int i = 2; i < bays; i += 2) {
            float x = -hx + i * bay, y = .62f * hy;
            f.rod({x, -y, roof(y) - .03f}, {x, y, roof(y) - .03f}, .008f, alu, 8);
        }
        gable(-1);
        gable(1);
    }
    bool vented(int i) const { return i % 4 == 1 || (i % 4 == 2 && i + 1 <= bays); }
    void face_out(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n, Seed key) {
        if (dot(cross(b - a, d - a), n) > 0) light(a, b, c, d, key);
        else light(b, a, d, c, key);
    }

    void gable(int s) {
        Frame f{hard, frame};
        float x = s * hx, g = x + s * .012f;
        std::vector<float> stiles{-hy, -.5f * (hy + door) - .02f, -door - .03f, door + .03f, .5f * (hy + door) + .02f, hy};
        if (s < 0) stiles = {-hy, -.6f * hy, -.2f * hy, .2f * hy, .6f * hy, hy};
        float head = 1.96f;
        for (size_t i = 1; i + 1 < stiles.size(); ++i) {
            float y = stiles[i];
            bool jamb = s > 0 && (i == 2 || i == 3);
            bar(f, {x, y, jamb ? .06f : sill}, {x, y, roof(y)}, jamb ? .045f : .026f, .045f, X * float(s));
        }
        bar(f, {x, -hy, eave}, {x, hy, eave}, .04f, .05f, X * float(s));
        for (float q : {-1.f, 1.f}) {
            float in = s > 0 ? door + .05f : 0;
            bar(f, {x, q * hy, sill + .018f}, {x, q * in, sill + .018f}, .036f, .05f, X * float(s));
        }
        for (size_t i = 0; i + 1 < stiles.size(); ++i) {
            float a = stiles[i] + .015f, b = stiles[i + 1] - .015f;
            Seed k = seed.child("end", s > 0).child(i);
            Vec3 n = X * float(s);
            bool doorway = s > 0 && i == 2;
            if (!doorway) {
                float mid = .5f * (sill + eave);
                face_out({g, a, sill + .03f}, {g, b, sill + .03f}, {g, b, mid}, {g, a, mid}, n, k.child("low"));
                face_out({g + s * .004f, a, mid - .012f}, {g + s * .004f, b, mid - .012f}, {g + s * .004f, b, eave - .02f}, {g + s * .004f, a, eave - .02f}, n, k.child("high"));
            }
            bool peak = a < 0 && b > 0;
            face_out({g, a, eave + .02f}, {g, peak ? 0 : b, eave + .02f}, {g, peak ? 0 : b, roof(peak ? 0 : b) - .02f}, {g, a, std::max(eave + .021f, roof(a) - .02f)}, n, k.child("spandrel"));
            if (peak) face_out({g, 0, eave + .02f}, {g, b, eave + .02f}, {g, b, roof(b) - .02f}, {g, 0, ridge - .02f}, n, k.child("spandrel2"));
        }
        if (s < 0) return;
        // Door stands ajar on its -Y hinges.
        auto d = f.as(entry).local(at(x + .03f, -door + .005f, .075f) * Mat4::rotation_z(-deg_to_rad(68)));
        float w = 2 * door - .02f, h = head - .1f;
        for (float y : {.022f, w - .022f}) bar(d, {0, y, 0}, {0, y, h}, .044f, .034f, X);
        for (float z : {.03f, .56f, 1.22f, h - .022f}) bar(d, {0, 0, z}, {0, w, z}, .05f, .034f, X);
        d.box({0, w / 2, .295f}, {.012f, w - .08f, .5f}, alu, .002f);
        for (int i = 1; i < 6; ++i) d.box({.008f, w * i / 6, .295f}, {.008f, .012f, .48f}, alu, .002f);
        auto P = [&](float y, float z) { return d.xf.transform_point({0, y, z}); };
        Vec3 n = d.xf.transform_vector(X);
        face_out(P(.045f, .585f), P(w - .045f, .585f), P(w - .045f, 1.195f), P(.045f, 1.195f), n, seed.child("door", 0));
        face_out(P(.045f, 1.245f), P(w - .045f, 1.245f), P(w - .045f, h - .045f), P(.045f, h - .045f), n, seed.child("door", 1));
        for (float e : {-1.f, 1.f}) {
            d.rod({0, w - .05f, 1.01f}, {e * .055f, w - .05f, 1.01f}, .009f, alu, 10);
            d.rod({e * .055f, w - .04f, 1.01f}, {e * .055f, w - .16f, 1.01f}, .0095f, alu, 12);
        }
        for (float z : {.25f, 1.f, 1.65f}) d.rod({-.014f, -.004f, z}, {-.014f, -.004f, z + .09f}, .009f, alu, 12);
    }

    void drainage() {
        Frame f{hard, rain};
        for (float s : {-1.f, 1.f}) {
            // Half-round gutter: outer shell plus the visible inside.
            float y = s * (hy + .068f), z = eave - .012f;
            Mesh m;
            m.default_material = alu;
            m.default_part = rain;
            for (float r : {.043f, .0405f})
                patch(m, 24, 14, [&](float u, float v) {
                    float a = kPi + v * kPi;
                    return Vec3{lerpf(-hx - .05f, hx + .05f, u), y + r * std::cos(a), z + r * std::sin(a)}; }, r < .042f);
            geom_ops::compute_normals(m);
            f.add(m);
            for (float e : {-1.f, 1.f}) f.rod({e * (hx + .05f), y, z - .018f}, {e * (hx + .053f), y, z - .018f}, .04f, alu, 24);
        }
        // Downpipe into the water butt at the back corner of the lit side.
        float x = -hx - .02f, y = hy + .068f;
        f.tube({{x, y, eave - .05f}, {x, y, eave - .16f}, {x - .06f, y + .03f, eave - .3f}, {x - .24f, y + .06f, eave - .48f}, {x - .28f, y + .06f, eave - .62f}, {x - .28f, y + .06f, 1.0f}}, .024f, alu, 16, 5);
        auto b = f.shift(x - .28f, y + .06f, .0f);
        std::vector<Vec2> wall{{0, .19f}, {.232f, .19f}};
        for (int i = 0; i <= 12; ++i) {
            float t = i / 12.f, r = .235f + .05f * std::sin(kPi * std::min(1.f, t * 1.06f)) + (i % 4 == 2 ? .009f : 0.f);
            wall.push_back({r, .19f + .8f * t});
        }
        for (Vec2 p : {Vec2{.268f, .995f}, Vec2{.268f, 1.025f}, Vec2{.24f, 1.04f}, Vec2{0, 1.06f}}) wall.push_back(p);
        b.add(lathe(wall, 40, butt, rain));
        for (float a : {.4f, 2.5f, 4.6f}) b.box(radial(a) * .15f + Z * .085f, {.2f, .1f, .21f}, brick, .004f, std::sin(a * 5));
        b.box({0, .0f, .185f}, {.44f, .44f, .022f}, cast, .005f);
        b.rod({0, .25f, .3f}, {0, .31f, .3f}, .013f, can, 12);
        b.rod({0, .305f, .3f}, {0, .305f, .25f}, .011f, can, 12);
    }

    // Slatted staging with a lower shelf, on both long walls and across the back.
    void staging() {
        Mesh timber;
        timber.name = "Larch staging";
        Timber t{timber};
        Finish larch{{.29f, .175f, .085f}, {.235f, .208f, .168f}, .52f, .4f, .2f + .45f * wear, sawn};
        auto run = [&](Mat4 xf, float len, Seed key) {
            constexpr float depth = .6f, top = .815f;
            for (int i = 0; i < 6; ++i) t.plank(xf * at(0, (i - 2.5f) * .102f, top), {len, .09f, .021f}, bench, larch, key.child("slat", i), int(len * 12), 5, .003f);
            for (int i = 0; i < 4; ++i) t.plank(xf * at(0, (i - 1.5f) * .135f, .29f), {len - .1f, .09f, .018f}, bench, larch, key.child("shelf", i), int(len * 8), 3, .003f);
            int n = std::max(2, int(len / 1.1f) + 1);
            for (int i = 0; i < n; ++i) {
                float x = lerpf(-len / 2 + .06f, len / 2 - .06f, float(i) / (n - 1));
                for (float s : {-1.f, 1.f}) t.plank(xf * at(x, s * .25f, .4f) * Mat4::from_basis(Z, X, Y, {}), {.81f, .045f, .045f}, bench, larch, key.child("leg", 2 * i + (s > 0)), 10, 2, .003f);
                for (float z : {.268f, .782f}) t.plank(xf * at(x, 0, z) * Mat4::rotation_z(kHalfPi), {depth - .03f, .035f, .045f}, bench, larch, key.child("bearer", int(i * 10 + z * 3)), 8, 2, .003f);
            }
            t.plank(xf * at(0, .308f, top - .03f) * Mat4::rotation_x(kHalfPi), {len, .07f, .019f}, bench, larch, key.child("apron"), int(len * 10), 3, .003f);
        };
        float len = 2 * hx - .5f, y = hy - .52f;
        run(at(-.02f, y, .02f) * Mat4::rotation_z(kPi), len, seed.child("bench", 0));
        run(at(-.02f, -y, .02f), len, seed.child("bench", 1));
        run(at(-hx + .52f, 0, .02f) * Mat4::rotation_z(-kHalfPi), 2 * hy - 1.7f, seed.child("bench", 2));
        out.meshes.push_back(std::move(timber));
    }

    uint32_t pot(float r, float h, M mat, const char* name) {
        Prototype p;
        p.name = name;
        float rim = .17f * h;
        p.meshes.push_back(lathe({{0, 0}, {.68f * r, 0}, {.7f * r, .006f}, {.9f * r, h - rim}, {r, h - rim + .002f}, {1.02f * r, h - .006f}, {r, h}, {.9f * r, h}, {.87f * r, h - .02f}, {.84f * r, .82f * h}}, 30, mat, pots));
        geom_ops::append_mesh(p.meshes[0], lathe({{.86f * r, .84f * h}, {.4f * r, .87f * h}, {0, .88f * h}}, 24, mat_id(B::DampSoil), pots));
        return out.add_prototype(std::move(p));
    }

    void contents() {
        float vigor = 1 - .45f * smoothstep(.2f, .05f, env.season);
        std::array<float, 3> radius{.055f, .085f, .12f}, tall{.1f, .15f, .21f};
        std::vector<InstanceGroup> vessels(6), crops(7);
        for (int i = 0; i < 3; ++i) {
            vessels[i].prototype_index = pot(radius[i], tall[i], clay, "Terracotta pot");
            vessels[3 + i].prototype_index = pot(radius[i], tall[i], pale, "Limed terracotta pot");
        }
        const Habit habits[] = {
            {"Basil", 15, 8, .2f, .1f, .062f, .3f, .35f, 0, leafy, red},
            {"Zonal geranium", 13, 7, .25f, .14f, .068f, .46f, .3f, .62f, deepgreen, red},
            {"Cordon tomato", 9, 17, 1.0f, .16f, .135f, .22f, .55f, 0, deepgreen, ripe},
            {"Trailing petunia", 20, 9, .07f, .22f, .045f, .3f, .7f, .5f, leafy, mauve},
            {"Sage", 17, 9, .22f, .13f, .058f, .2f, .25f, .1f, silvery, mauve},
            {"Lettuce", 16, 3, .075f, .055f, .1f, .4f, .25f, 0, leafy, red},
            {"Lavender", 44, 6, .4f, .19f, .042f, .07f, .1f, .85f, silvery, mauve},
        };
        for (int i = 0; i < 7; ++i) crops[i].prototype_index = herb(out, seed.child("habit", i), plants, habits[i], i == 2 ? .38f : 0);
        auto plant = [&](int kind, Mat4 where, float size, Rng& r) {
            InstanceState st;
            float tone = r.range(.78f, 1.18f), hue = r.range(-.1f, .12f), spin = r.uniform() * kTwoPi;
            st.tint_scale = Vec3{1 + hue, 1, 1 - hue} * tone;
            crops[kind].add(where * Mat4::rotation_z(spin) * Mat4::scale(size * vigor), st);
        };
        auto potted = [&](Mat4 where, int size, int kind, float scale, Rng& r) {
            float tone = r.range(.72f, 1.14f), spin = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            vessels[size + (r.chance(.35f) ? 3 : 0)].add(where * Mat4::rotation_z(spin), st);
            if (kind >= 0) plant(kind, where * at(0, 0, .86f * tall[size]), scale, r);
        };
        Frame f{hard, pots};
        constexpr float top = .846f;
        for (int side = 0; side < 2; ++side) {
            float y = (side ? -1.f : 1.f) * (hy - .52f), x = -hx + .45f;
            for (int i = 0; x < hx - .42f; ++i) {
                Rng r(seed.child("stage", side).child(i));
                float pick = r.uniform();
                if (pick < .27f) {
                    // Half tray of seedlings in cells.
                    float cx = x + .19f;
                    auto tr = f.shift(cx, y, top);
                    tr.box({0, 0, .0275f}, {.36f, .5f, .055f}, plastic, .006f);
                    tr.box({0, 0, .0535f}, {.335f, .475f, .006f}, mat_id(B::DampSoil));
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 6; ++b)
                            if (r.chance(.9f)) {
                                float s = r.range(.55f, .95f);
                                plant(5, tr.xf * at((a - 1.5f) * .082f, (b - 2.5f) * .077f, .054f), s, r);
                            }
                    x += .43f;
                } else if (pick < .72f) {
                    for (int b = 0; b < 3; ++b) {
                        float jx = r.range(-.015f, .015f);
                        int kind = r.chance(.5f) ? 1 : r.chance(.5f) ? 0 : 4;
                        float s = r.range(.8f, 1.15f);
                        potted(at(x + .1f + jx, y + (b - 1) * .185f, top), 1, kind, s, r);
                    }
                    x += .205f;
                } else {
                    for (int b = 0; b < 2; ++b) {
                        int kind = r.chance(.45f) ? 2 : r.chance(.5f) ? 1 : 0;
                        float s = r.range(.85f, 1.2f) * (kind == 2 ? .82f : 1.3f);
                        potted(at(x + .135f, y + (b - .5f) * .27f, top), 2, kind, s, r);
                    }
                    x += .27f;
                }
            }
            // Empty pots nested in rows on the lower shelf.
            for (int i = 0; i < 9; ++i) {
                Rng r(seed.child("spare", side).child(i));
                float px = -hx + .55f + i * (2 * hx - 1.1f) / 8, py = y + r.range(-.1f, .1f);
                int size = r.range_int(0, 2);
                for (int k = 0; k < r.range_int(1, 3); ++k) vessels[size + (i % 2) * 3].add(at(px, py, .32f + .22f * tall[size] * k), {});
            }
        }
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("back", i));
            potted(at(-hx + .5f, (i - 1.5f) * .33f, top), 2, i % 2 ? 2 : 1, i % 2 ? .95f : 1.35f, r);
        }
        // Growing bags on the floor carry the taller cordon crop.
        for (float x : {-.95f, .05f, 1.0f}) {
            Rng r(seed.child("cane", int(x * 10 + 20)));
            for (float s : {-1.f, 1.f}) {
                Vec3 c{x * hx / 2.25f, s * .42f, .02f};
                if (std::abs(c.y) > hy - .85f) continue;
                f.rod(c + Z * .1f, c + Vec3{.02f, 0, 1.55f}, .0055f, sawn, 8);
                potted(Mat4::translation(c), 2, 2, r.range(1.0f, 1.22f), r);
            }
        }
        // Baskets swing below the ridge.
        for (float x : {-.52f * hx, .2f * hx}) {
            Rng r(seed.child("basket", int(x * 10 + 40)));
            auto b = f.shift(x, 0, ridge - .72f);
            b.add(lathe({{0, -.13f}, {.07f, -.12f}, {.12f, -.075f}, {.145f, 0}, {.137f, 0}, {.1f, -.012f}, {0, -.008f}}, 26, mat_id(B::PineDuffLitter), pots));
            for (int k = 0; k < 3; ++k) b.rod(radial(k * kTwoPi / 3) * .14f, Z * .5f, .0016f, can, 5);
            b.rod(Z * .49f, Z * .68f, .0022f, can, 6);
            for (int k = 0; k < 3; ++k) plant(k == 1 ? 1 : 3, b.xf * at(.04f * (k - 1), .03f * (k % 2), 0), 1.05f, r);
        }
        // Watering can and compost sacks by the threshold.
        auto w = f.shift(hx + .32f, .78f, .03f);
        w.add(lathe({{0, 0}, {.105f, 0}, {.108f, .012f}, {.098f, .2f}, {.1f, .21f}, {.092f, .21f}, {.09f, .1f}, {0, .1f}}, 32, can, pots));
        w.rod({.08f, .05f, .05f}, {.27f, .17f, .27f}, .016f, can, 14, .011f);
        w.rod({.262f, .165f, .262f}, {.3f, .19f, .284f}, .016f, can, 20, .036f);
        w.tube({{-.095f, -.02f, .07f}, {-.17f, -.05f, .13f}, {-.15f, -.05f, .23f}, {-.06f, -.02f, .29f}, {.05f, .02f, .27f}, {.085f, .03f, .2f}}, .008f, can, 10, 4);
        for (int i = 0; i < 2; ++i) {
            Mesh m;
            m.default_material = cloth;
            m.default_part = pots;
            for (float s : {-1.f, 1.f})
                patch(m, 24, 18, [&](float u, float v) {
                    float a = 2 * u - 1, b = 2 * v - 1;
                    float puff = std::pow(std::max(0.f, (1 - std::pow(std::abs(a), 4.f)) * (1 - std::pow(std::abs(b), 5.f))), .6f);
                    return Vec3{.33f * a, .2f * b, s * .065f * puff + .012f * fbm({u * 5, v * 4, s + i * 3}, 3) * puff}; }, s < 0);
            geom_ops::compute_normals(m);
            f.local(at(hx + .3f, -1.18f + .02f * i, .08f + .115f * i) * Mat4::rotation_z(kHalfPi + .12f * i)).add(m, .3f * i);
        }
        for (auto& g : vessels)
            if (g.count()) out.instances.push_back(std::move(g));
        borders(crops[6], crops[4]);
        for (auto& g : crops)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void borders(InstanceGroup& lavender, InstanceGroup& sage) {
        // Lavender hedge along the sunny wall, set in a mulched strip.
        Frame f{hard, path};
        f.box({.12f, hy + .36f, -.07f}, {2 * hx - .1f, .56f, .17f}, mat_id(B::DampSoil), .03f);
        for (int i = 0; i < int(2 * hx / .3f); ++i) {
            Rng r(seed.child("hedge", i));
            float x = -hx + .3f + i * .3f + r.range(-.05f, .05f), y = hy + .36f + r.range(-.06f, .06f), size = r.range(.78f, 1.15f), spin = r.uniform() * 6;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.15f));
            (r.chance(.2f) ? sage : lavender).add(at(x, y, .01f) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
    }

    void flooring() {
        Frame f{hard, path};
        f.box({0, 0, -.04f}, {2 * hx - .4f, 2 * hy - .4f, .1f}, mat_id(B::GravelRoad));
        auto flag = [&](Vec3 c, Vec2 size, Seed key) {
            Rng r(key);
            float yaw = r.range(-.03f, .03f), tint = r.range(-.7f, .7f), lift = r.range(-.006f, .006f);
            Mesh m;
            m.default_material = slab;
            m.default_part = path;
            Vec3 off = r.unit_sphere() * 9;
            patch(m, 20, 20, [&](float u, float v) {
                float e = std::min(std::min(u, 1 - u) * size.x, std::min(v, 1 - v) * size.y);
                float x = (u - .5f) * size.x, y = (v - .5f) * size.y;
                return Vec3{x, y, .006f * fbm(off + Vec3{x, y, 0} * 6, 3) - .016f * square(1 - smoothstep(0, .022f, e))}; });
            for (int k = 0; k < 4; ++k) {
                Mat4 q = Mat4::rotation_z(k * kHalfPi);
                Vec2 h = k % 2 ? Vec2{size.y, size.x} : size;
                patch(m, 1, 1, [&](float u, float v) { return q.transform_point({.5f * h.x, (u - .5f) * h.y, lerpf(-.09f, -.014f, v)}); });
            }
            geom_ops::compute_normals(m);
            f.local(Mat4::translation(c + Z * lift) * Mat4::rotation_z(yaw)).add(m, tint);
        };
        for (int i = 0; i < 8; ++i) flag({-hx + .95f + i * .47f, 0, .026f}, {.455f, .6f}, seed.child("aisle", i));
        for (int i = 0; i < 4; ++i) {
            float x = hx + .55f + i * .68f;
            flag({x, .06f * std::sin(i * 2.1f), .02f}, {.56f, .76f}, seed.child("step", i));
        }
    }

    void ground() {
        CutoutVolume pad;
        pad.half_extents = {hx + 1.6f, hy + 1.6f, 1};
        pad.blend_width = 2;
        out.cutouts.push_back(pad);
        auto& h = out.terrain_hint;
        yard(h, 26);
        h.preferred_target_z = .5f * ridge;
        h.preferred_camera_dist = 6;
        lawn(out, seed.child("lawn"), grass, env, {.6f, .7f}, {hx + 6.5f, hy + 7.5f}, 21,
             [&](float x, float y) {
                 if (std::abs(x) < hx + .08f && std::abs(y) < hy + .06f) return false;
                 if (std::abs(x - .1f) < hx + .06f && y > 0 && y < hy + .66f) return false;
                 for (int i = 0; i < 4; ++i)
                     if (std::abs(x - hx - .55f - i * .68f) < .27f && std::abs(y - .06f * std::sin(i * 2.1f)) < .37f) return false;
                 if (x > hx && x < hx + .6f && std::abs(y) < .5f) return false;
                 return std::hypot(x + hx + .3f, y - hy - .13f) > .22f;
             },
             [](float, float) { return 0.f; });
        InstanceGroup rank;
        rank.prototype_index = tuft(out, seed.child("rank"), grass, 66, .05f, {.08f, .23f}, .9f, saturate(.14f + .6f * dormancy(env)), true);
        for (int i = 0; i < int(34 * (hx + hy)); ++i) {
            Rng r(seed.child("foot", i));
            float t = r.range(-1, 1), off = r.range(.05f, .13f), spin = r.uniform() * kTwoPi, size = r.range(.35f, 1.f);
            int side = r.range_int(0, 2);
            Vec2 p = side == 0 ? Vec2{t * hx, -hy - off} : side == 1 ? Vec2{-hx - off, t * hy} : Vec2{hx + off, std::copysign(lerpf(.62f, hy, std::abs(t)), t)};
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            rank.add(at(p.x, p.y, 0) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(rank));
    }

    void build() {
        base();
        skeleton();
        drainage();
        flooring();
        lights.name = "Glazing";
        lights.default_material = glass;
        lights.default_part = pane;
        geom_ops::compute_normals(lights);
        geom_ops::ensure_attrs(lights);
        staging();
        contents();
        hard.name = "Masonry, frame and fittings";
        out.meshes.push_back(std::move(hard));
        out.meshes.push_back(std::move(lights));
        out.bounds = geom_ops::compute_asset_bounds(out);
        ground();
        // Panes are transparent to skylight, so bake exposure without them.
        Mesh panes = std::move(out.meshes.back());
        out.meshes.pop_back();
        geom_ops::populate_surface_attrs(out);
        out.meshes.push_back(std::move(panes));
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.1f + .18f * a.drip_factor);
                a.moisture = .5f * env.moisture * smoothstep(.4f, 0, a.height_above_ground);
            }
            trim(m);
        }
        double wall = 4. * (hx + hy) * (knee + .16) * .215 * 1800, footing = 4. * (hx + hy) * .4 * .34 * 2300;
        double glazed = (4. * (hx + hy) * (eave - sill) + 4. * hx * std::hypot(hy, ridge - eave)) * .004 * 2500;
        out.estimated_mass_kg = wall + footing + glazed + 620;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "residential_greenhouse";
    out.category = "structure.agricultural";
    out.meshes.reserve(5);
    Greenhouse{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("residential_greenhouse", "structure.agricultural",
                    "Aluminium-framed glass gable greenhouse on a brick kneewall with open vents and stocked potting benches",
                    generate_asset)
