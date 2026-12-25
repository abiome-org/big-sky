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

// Stairs descend toward +Y. The pergola covers the rear two thirds of the
// platform and leaves the grill corner open to the sky.
struct Deck {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float hx = .5f * clampf(params.get_float("length", 6), 4, 12);
    float hy = .5f * clampf(params.get_float("width", 4.5f), 3, 9);
    float top = clampf(params.get_float("height", .6f), .4f, 1.5f), joist = top - .025f;
    float stairX = 1.35f * hx / 3, stairW = 1.5f, gable = top + clampf(params.get_float("pergola_height", 2.42f), 2.1f, 3.2f);
    int risers = std::max(2, int(std::lround(top / .15f)));
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId decking = out.register_part("Cedar decking", "deck.surface");
    PartId framing = out.register_part("Joists and beams", "deck.framing");
    PartId pier = out.register_part("Concrete piers", "deck.footing");
    PartId railing = out.register_part("Guard rail and balusters", "deck.railing");
    PartId stair = out.register_part("Stairs", "deck.stair");
    PartId pergola = out.register_part("Pergola timbers", "deck.pergola");
    PartId fixing = out.register_part("Screws, brackets and bolts", "deck.hardware");
    PartId dining = out.register_part("Dining table and chairs", "furniture.dining");
    PartId textile = out.register_part("Seat pads", "furniture.textile");
    PartId grill = out.register_part("Gas grill", "furniture.grill");
    PartId lampPart = out.register_part("String lights", "fixture.light");
    PartId planter = out.register_part("Planters", "furniture.planter");
    PartId plants = out.register_part("Container plants", "vegetation.ornamental");
    PartId paving = out.register_part("Pavers and gravel", "ground.paving");
    PartId grass = out.register_part("Lawn", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M sawn = finish("weathered_cedar_flat", B::WeatheredTimber, {.22f, .16f, .1f}, .44f, .8f, D::LimeMortar, .12f, 95);
    M upright = finish("weathered_cedar_post", B::WeatheredTimber, {.22f, .16f, .1f}, .44f, .8f, D::WoodGrain, .15f, 34);
    M concrete = mat_id(B::WeatheredConcrete), black = metal("black_powdercoat", {.024f, .024f, .025f}, .42f, .1f);
    M inox = metal("brushed_stainless", {.5f, .495f, .48f}, .3f, .93f), zinc = metal("dulled_galvanizing", {.24f, .245f, .245f}, .55f, .7f);
    M enamel = metal("grill_enamel", {.018f, .018f, .019f}, .24f, .05f);
    M rubber = finish("moulded_rubber", B::CastConcrete, {.021f, .02f, .02f}, .03f, .8f, D::None, 0, 1);
    M cloth = finish("olefin_seat_pad", B::LimeMortar, {.27f, .3f, .27f}, .5f, .95f, D::LimeMortar, .16f, 420);
    M clay = finish("terracotta", B::LimeMortar, {.33f, .128f, .062f}, .39f, .86f, D::LimeMortar, .2f, 85);
    M slate = finish("charcoal_planter", B::LimeMortar, {.05f, .052f, .054f}, .08f, .7f, D::LimeMortar, .12f, 60);
    M paver = finish("riven_paver", B::LimeMortar, {.235f, .217f, .182f}, .27f, .87f, D::LimeMortar, .26f, 44);
    M frosted = finish("frosted_bulb", B::CastConcrete, {.6f, .57f, .48f}, .6f, .25f, D::None, 0, 1);
    M china = finish("glazed_stoneware", B::CastConcrete, {.5f, .5f, .47f}, .52f, .2f, D::None, 0, 1);
    M leafy = foliage(lib, "hydrangea_leaf", {.038f, .09f, .021f}, .49f), silvery = foliage(lib, "sage_leaf", {.12f, .15f, .094f}, .5f);
    M bloom = foliage(lib, "geranium_petal", {.46f, .024f, .021f}, .52f), mauve = foliage(lib, "lavender_floret", {.17f, .1f, .32f}, .5f);
    Finish cedar{{.3f, .158f, .072f}, {.238f, .209f, .168f}, .54f, .39f, .1f + .72f * wear, sawn};
    Finish post{cedar.heart, cedar.silver, cedar.nirHeart, cedar.nirSilver, cedar.grey, upright};
    Finish treated{{.19f, .158f, .084f}, {.175f, .163f, .128f}, .45f, .35f, .2f + .5f * wear, sawn};
    Mesh timber{};
    Mesh hard{};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    M finish(const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
        auto m = lib.get(tinted(lib, mat_id(from), name, rgb, nir, rough, detail));
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.roughness_variation = .06f;
        m.coat_roughness = std::max(m.coat_roughness, .6f * rough);
        return lib.set_material(m);
    }
    M metal(const char* name, Vec3 rgb, float rough, float metallic) {
        auto m = lib.get(finish(name, B::GalvanizedSteel, rgb, luminance(rgb) * 1.05f, rough, D::None, 0, 1));
        m.metallic = metallic;
        m.anisotropy = 0;
        return lib.set_material(m);
    }

    // Straight member between two points. `up` faces the wider or upper side.
    void beam(Vec3 a, Vec3 b, float w, float h, PartId part, const Finish& f, Seed key, Vec3 up = Z, int nw = 3, float tail = 0) const {
        Vec3 u = normalize(b - a), v = normalize(cross(up, u)), n = cross(u, v);
        float len = length(b - a);
        int nl = std::clamp(int(len * 11), 6, 80);
        bool deep = h > w;
        // Wood figure belongs on the broad faces, so the section turns with it.
        Mat4 xf = deep ? Mat4::from_basis(u, n, -v, (a + b) * .5f) : Mat4::from_basis(u, v, n, (a + b) * .5f);
        Vec3 size = deep ? Vec3{len, h, w} : Vec3{len, w, h};
        Timber{const_cast<Mesh&>(timber)}.plank(xf, size, part, f, key, nl, nw, .004f, [&](Vec3 p) {
            if (tail <= 0) return p;
            // Ogee tail cut on the underside of each projecting end.
            float e = saturate(1 - (len / 2 - std::abs(p.x)) / tail);
            float cut = e <= 0 ? 0 : .58f * h * (e * e * (1.6f - .6f * e) + .07f * std::sin(kTwoPi * e));
            float t = saturate(.5f - p.y / h);
            p.y += cut * t;
            return p;
        }, [](Vec3, Vec4&) {});
    }

    bool on_stair(float x) const { return std::abs(x - stairX) < stairW / 2; }

    void platform() {
        Timber t{timber};
        int rows = std::max(8, int(std::lround(2 * hy / .1452f)));
        float pitch = 2 * hy / rows, step = 2 * hx / std::lround(2 * hx / .4f);
        int joists = int(std::lround(2 * hx / step));
        Prototype screw;
        screw.name = "Deck screw head";
        screw.meshes.push_back(geom_ops::make_cylinder(.0046f, .0046f, .0016f, 8, 1, zinc, fixing));
        InstanceGroup heads;
        heads.prototype_index = out.add_prototype(std::move(screw));
        for (int j = 0; j < rows; ++j) {
            float y = -hy + (j + .5f) * pitch;
            Rng r(seed.child("row", j));
            int splice = (j * 5 + 3) % std::max(1, joists - 5) + 3; // butt joints land on a joist
            float cuts[3] = {-hx - .022f, -hx + splice * step, hx + .022f};
            for (int k = 0; k < 2; ++k) {
                float a = cuts[k] + (k ? .002f : 0), b = cuts[k + 1] - (k ? 0 : .002f), len = b - a, mid = (a + b) / 2;
                float cup = r.normal(0, .0011f) * (.4f + wear), dz = r.normal(0, .0008f);
                Finish f = cedar;
                f.grey = saturate(f.grey + r.normal(0, .1f));
                f.heart = f.heart * (1 + r.normal(0, .1f));
                f.silver = f.silver * (1 + r.normal(0, .08f));
                t.plank(at(mid, y, top - .0125f + dz), {len, pitch - .0056f, .025f}, decking, f, seed.child("board", j).child(k), std::clamp(int(len * 13), 6, 80), 8, .0028f,
                        [&](Vec3 p) { float c = p.y / pitch; p.z += cup * (4 * c * c - .4f); return p; },
                        [&](Vec3 p, Vec4& c) {
                            float x = mid + p.x, w = y + p.y;
                            // Dirt holds in the shelter of furniture and rail posts; the stair landing is scuffed pale.
                            float traffic = std::exp(-3 * square((x - stairX) / .8f)) * smoothstep(-.6f, 1.6f, w);
                            float stain = smoothstep(.12f, .4f, fbm(phase + Vec3{x, w, 0} * 1.1f, 3)) * wear;
                            float q = (x + hx) / step;
                            float iron = smoothstep(.034f, .006f, std::abs(q - std::round(q)) * step) * smoothstep(.016f, .004f, std::abs(std::abs(p.y) - .042f)) * wear;
                            Vec3 rgb = c.xyz() * (1 + .13f * traffic - .24f * stain);
                            rgb = lerp(rgb, {.07f, .056f, .044f}, .42f * iron);
                            c = {rgb, c.w * (1 - .18f * stain)};
                        });
            }
            for (int i = 0; i <= joists; ++i)
                for (float s : {-1.f, 1.f}) {
                    float dx = r.range(-.005f, .005f), dy = r.range(-.004f, .004f), tone = r.range(.4f, 1.f);
                    InstanceState st;
                    st.tint_scale = lerp(Vec3{.6f, .42f, .3f}, Vec3(1), tone);
                    heads.add(at(std::clamp(-hx + i * step, -hx + .02f, hx - .02f) + dx, y + s * .042f + dy, top - .0009f), st);
                }
        }
        out.instances.push_back(std::move(heads));
        for (int i = 0; i <= joists; ++i) {
            float x = std::clamp(-hx + i * step, -hx + .02f, hx - .02f);
            beam({x, -hy + .02f, joist - .092f}, {x, hy - .02f, joist - .092f}, .038f, .184f, framing, treated, seed.child("joist", i));
        }
        for (float s : {-1.f, 1.f}) {
            beam({-hx - .004f, s * (hy + .0f), joist - .118f}, {hx + .004f, s * (hy + .0f), joist - .118f}, .038f, .236f, framing, cedar, seed.child("fascia", s > 0), Z, 5);
            beam({s * hx, -hy, joist - .118f}, {s * hx, hy, joist - .118f}, .038f, .236f, framing, cedar, seed.child("rim", s > 0), Z, 5);
        }
        // Doubled beams bear on brackets cast into tapered piers.
        Frame f{hard, pier};
        float under = joist - .184f, base = std::max(.05f, under - .235f);
        int n = std::max(3, int(std::lround(2 * hx / 1.75f)) + 1);
        for (int row = 0; row < 2; ++row) {
            float y = (row ? 1.f : -1.f) * (hy - .55f);
            for (int ply = 0; ply < 2; ++ply)
                beam({-hx + .05f, y + (ply - .5f) * .039f, under - .1175f}, {hx - .05f, y + (ply - .5f) * .039f, under - .1175f}, .038f, .235f, framing, treated, seed.child("girder", 2 * row + ply), Z, 4);
            for (int i = 0; i < n; ++i) {
                float x = lerpf(-hx + .3f, hx - .3f, float(i) / (n - 1));
                auto p = f.shift(x, y, 0);
                p.add(lathe({{.15f, -.65f}, {.15f, .02f}, {.142f, .032f}, {0, .036f}}, 30, concrete, pier));
                auto cast = geom_ops::make_beveled_box({.13f, .13f, .5f * (base + .02f)}, .014f, concrete, pier);
                for (auto& v : cast.positions) {
                    float k = lerpf(1.08f, .8f, saturate(v.z / (base + .02f) + .5f));
                    v.x *= k;
                    v.y *= k;
                }
                geom_ops::compute_normals(cast);
                p.shift(0, 0, .5f * base + .01f).add(cast);
                p.as(fixing).box({0, 0, base + .004f}, {.11f, .095f, .008f}, zinc);
                for (float s : {-1.f, 1.f}) {
                    p.as(fixing).box({0, s * .043f, base + .065f}, {.09f, .005f, .12f}, zinc);
                    for (float q : {-.022f, .022f}) p.as(fixing).rod({q, s * .045f, base + .08f}, {q, s * .053f, base + .08f}, .0085f, zinc, 6);
                }
            }
        }
    }

    void rail_run(Vec3 a, Vec3 b, Seed key, bool first, bool last) {
        // Posts bolt outside the rim, balusters stop between two rails.
        float len = length(b - a);
        Vec3 u = normalize(b - a);
        int spans = std::max(1, int(std::lround(len / 1.65f)));
        float h = .93f;
        for (int i = 0; i <= spans; ++i) {
            if ((i == 0 && !first) || (i == spans && !last)) continue;
            Vec3 p = a + u * (len * i / spans);
            Rng r(key.child("post", i));
            float lx = r.normal(0, .004f) * wear, ly = r.normal(0, .004f) * wear;
            beam(p - Z * .2f, p + Vec3{lx, ly, h + .1f}, .089f, .089f, railing, post, key.child("post_wood", i), X, 4);
            Frame f{hard, fixing};
            f.shift(p.x + lx, p.y + ly, p.z + h + .1f).add(lathe({{.066f, 0}, {.066f, .012f}, {.03f, .034f}, {0, .042f}}, 4, black, fixing));
        }
        float inset = .046f;
        for (int i = 0; i < spans; ++i) {
            Vec3 p = a + u * (len * i / spans + inset), q = a + u * (len * (i + 1) / spans - inset);
            Seed k = key.child("bay", i);
            float dip = Rng(k).range(.0f, .006f) * wear;
            beam(p + Z * (h - .02f - dip), q + Z * (h - .02f), .14f, .036f, railing, cedar, k.child("cap"), Z, 6);
            beam(p + Z * (h - .083f), q + Z * (h - .083f), .038f, .086f, railing, cedar, k.child("upper"));
            beam(p + Z * .11f, q + Z * .11f, .038f, .086f, railing, cedar, k.child("lower"));
            float clear = length(q - p);
            int n = std::max(1, int(clear / .128f));
            for (int j = 0; j < n; ++j) {
                Rng r(k.child("baluster", j));
                Vec3 c = p + (q - p) * ((j + .5f) / n) + u * r.normal(0, .0025f);
                float twist = r.normal(0, .035f) * wear;
                Vec3 facing = normalize(cross(Z, u) + u * twist);
                beam(c + Z * .15f, c + Z * (h - .12f), .036f, .0355f, railing, post, k.child("baluster_wood", j), facing, 2);
            }
        }
    }

    void guards() {
        float x = hx - .06f, y = hy - .06f, g0 = stairX - stairW / 2 - .05f, g1 = stairX + stairW / 2 + .05f;
        rail_run({-x, y, top}, {g0, y, top}, seed.child("front", 0), true, true);
        rail_run({g1, y, top}, {x, y, top}, seed.child("front", 1), true, true);
        rail_run({x, y, top}, {x, -y, top}, seed.child("east"), false, true);
        rail_run({x, -y, top}, {-x, -y, top}, seed.child("rear"), false, true);
        rail_run({-x, -y, top}, {-x, y, top}, seed.child("west"), false, false);
    }

    void stairs() {
        float rise = top / risers, run = .285f, y0 = hy + .02f;
        Timber t{timber};
        for (int i = 1; i < risers; ++i) {
            float z = top - i * rise, y = y0 + (i - .5f) * run;
            for (int k = 0; k < 2; ++k)
                t.plank(at(stairX, y + (k - .5f) * .143f + .012f, z - .0165f), {stairW + .02f, .138f, .033f}, stair, cedar, seed.child("tread", 2 * i + k), 20, 7, .005f,
                        [](Vec3 p) { return p; }, [&](Vec3 p, Vec4& c) { c = c * (1 + .16f * wear * std::exp(-8 * p.x * p.x)); });
            t.plank(at(stairX, y0 + (i - 1) * run + .004f, z + rise * .5f - .012f) * Mat4::rotation_x(kHalfPi), {stairW - .07f, rise - .03f, .018f}, stair, cedar, seed.child("riser", i), 14, 4, .002f);
        }
        // Closed stringers, cut plumb at the rim and level on the pad.
        float reach = (risers - 1) * run + .06f;
        for (float s : {-1.f, 1.f}) {
            float x = stairX + s * (stairW / 2 + .03f);
            Vec3 a{x, y0, top - .14f}, b{x, y0 + reach, top - .14f - reach * rise / run};
            b.z = std::max(b.z, .02f);
            beam(a, b, .04f, .27f, stair, cedar, seed.child("stringer", s > 0), Z, 6);
            // Stair guard: newel at the foot, raked rails, plumb balusters.
            Vec3 foot{x, y0 + reach - .04f, .02f}, head{x, hy - .06f, top};
            beam(foot, foot + Z * 1.02f, .089f, .089f, railing, post, seed.child("newel", s > 0), X, 4);
            Frame{hard, fixing}.shift(foot.x, foot.y, foot.z + 1.02f).add(lathe({{.066f, 0}, {.066f, .012f}, {.03f, .034f}, {0, .042f}}, 4, black, fixing));
            Vec3 ha = head + Vec3{0, .046f, .9f}, hb = foot + Vec3{0, -.046f, .93f};
            beam(ha, hb, .09f, .036f, railing, cedar, seed.child("grab", s > 0), Z, 4);
            Vec3 la = head + Vec3{0, .046f, .13f}, lb = foot + Vec3{0, -.046f, .19f};
            beam(la, lb, .036f, .07f, railing, cedar, seed.child("shoe", s > 0));
            int n = std::max(2, int((lb.y - la.y) / .125f));
            for (int j = 0; j < n; ++j) {
                float u = (j + .5f) / n;
                beam(lerp(la, lb, u), lerp(ha, hb, u) - Z * .012f, .036f, .0355f, railing, post, seed.child("raked", 2 * j + (s > 0)), X, 2);
            }
        }
        Frame f{hard, paving};
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("paver", i));
            int row = i / 3;
            float y = y0 + reach + .27f + (row ? .62f * (row - 1) + .72f : 0), x = stairX + (i % 3 - 1) * .61f, w = .59f;
            if (row) {
                if (i % 3 != 1) continue;
                y += .16f * row;
                x += .1f * std::sin(row * 3.f);
            }
            float yaw = r.range(-.02f, .02f), lift = r.range(-.004f, .005f), tint = r.range(-.6f, .6f);
            Mesh m;
            m.default_material = paver;
            m.default_part = paving;
            Vec3 off = r.unit_sphere() * 9;
            patch(m, 22, 22, [&](float u, float v) {
                float e = std::min(std::min(u, 1 - u), std::min(v, 1 - v)) * w, px = (u - .5f) * w, py = (v - .5f) * w;
                return Vec3{px, py, .006f * fbm(off + Vec3{px, py, 0} * 6, 3) - .015f * square(1 - smoothstep(0, .022f, e))}; });
            for (int k = 0; k < 4; ++k) {
                Mat4 q = Mat4::rotation_z(k * kHalfPi);
                patch(m, 1, 1, [&](float u, float v) { return q.transform_point({.5f * w, (u - .5f) * w, lerpf(-.09f, -.014f, v)}); });
            }
            geom_ops::compute_normals(m);
            f.local(at(x, y, .024f + lift) * Mat4::rotation_z(yaw)).add(m, tint);
            pads.push_back({x, y});
        }
    }
    std::vector<Vec2> pads{};

    void overhead() {
        float px = hx - .42f, y0 = -hy + .32f, y1 = hy - 1.38f, bz = gable - .184f - .1175f;
        Frame f{hard, fixing};
        int k = 0;
        for (float x : {-px, px})
            for (float y : {y0, y1}) {
                Seed key = seed.child("column", k++);
                beam({x, y, top + .022f}, {x, y, bz + .1f}, .14f, .1399f, pergola, post, key, X, 6);
                auto b = f.shift(x, y, top);
                b.box({0, 0, .006f}, {.2f, .2f, .012f}, black, .003f);
                for (float s : {-1.f, 1.f}) {
                    b.box({s * .0735f, 0, .075f}, {.006f, .125f, .14f}, black, .001f);
                    for (float q : {-.034f, .034f}) {
                        b.rod({s * .076f, q, .09f}, {s * .086f, q, .09f}, .011f, zinc, 6);
                        b.rod({s * .083f, q * 2.3f, .011f}, {s * .083f, q * 2.3f, .021f}, .011f, zinc, 6);
                    }
                    // Carriage bolts through the paired beams.
                    b.rod({s * .034f, .108f, bz - top + .035f * s}, {s * .034f, .117f, bz - top + .035f * s}, .0135f, zinc, 14, .008f);
                    b.rod({s * .034f, -.108f, bz - top + .035f * s}, {s * .034f, -.117f, bz - top + .035f * s}, .0135f, zinc, 14, .008f);
                }
                // Knee braces run along the beam.
                float in = x < 0 ? 1.f : -1.f;
                beam({x + in * .06f, y, bz - .72f}, {x + in * .67f, y, bz - .11f}, .088f, .0885f, pergola, cedar, key.child("brace"), Y, 4);
            }
        for (float y : {y0, y1})
            for (float s : {-1.f, 1.f})
                beam({-hx - .12f, y + s * .0895f, bz}, {hx + .12f, y + s * .0895f, bz}, .038f, .235f, pergola, cedar, seed.child("bressumer", int(y > 0) * 2 + (s > 0)), Z, 8, .42f);
        int n = int(std::lround((2 * hx - .3f) / .57f)) + 1;
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("bow", i));
            float x = lerpf(-hx + .1f, hx - .1f, float(i) / (n - 1)) + r.normal(0, .003f);
            beam({x, y0 - .5f, gable - .125f}, {x + r.normal(0, .004f), y1 + .5f, gable - .125f}, .038f, .184f, pergola, cedar, seed.child("rafter", i), Z, 7, .36f);
        }
        int m = int(std::lround((y1 - y0 + .8f) / .235f)) + 1;
        for (int j = 0; j < m; ++j) {
            Rng r(seed.child("lath", j));
            float y = lerpf(y0 - .4f, y1 + .4f, float(j) / (m - 1)), dz = r.normal(0, .0016f), dy = r.normal(0, .003f);
            Finish worn = cedar;
            worn.grey = saturate(cedar.grey + .14f);
            beam({-hx - .06f, y + dy, gable - .014f + dz}, {hx + .06f, y - dy, gable - .014f}, .038f, .0379f, pergola, worn, seed.child("batten", j), Z, 2);
        }
        if (env.snow_load > 0) {
            M snow = finish("settled_snow", B::CastConcrete, {.83f, .865f, .91f}, .74f, .85f, D::SnowSparkle, .13f, 245);
            for (int j = 0; j < m; ++j) {
                float y = lerpf(y0 - .4f, y1 + .4f, float(j) / (m - 1)), h = .09f * env.snow_load;
                f.as(pergola).box({0, y, gable + .005f + h / 2}, {2 * hx + .1f, .045f, h}, snow, .014f);
            }
        }
        lights(px, y0, y1, bz);
    }

    void lights(float px, float y0, float y1, float z) {
        Prototype bulb;
        bulb.name = "Festoon bulb";
        bulb.meshes.push_back(lathe({{.0f, -.088f}, {.013f, -.085f}, {.023f, -.071f}, {.026f, -.055f}, {.021f, -.036f}, {.012f, -.022f}}, 16, frosted, lampPart));
        geom_ops::append_mesh(bulb.meshes[0], lathe({{.0135f, -.026f}, {.0135f, .012f}, {0, .014f}}, 12, rubber, lampPart));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(bulb));
        CurveSet wire;
        wire.name = "Festoon cable";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = rubber;
        wire.part = lampPart;
        Vec3 pegs[] = {{-px, y1 + .1f, z - .1f}, {0, y0 + .1f, z - .1f}, {px, y1 + .1f, z - .1f}, {px, y0 + .1f, z - .1f}, {-px, y0 + .1f, z - .1f}};
        for (int i = 0; i < 4; ++i) {
            std::vector<Vec3> pts;
            float sag = .06f * length(pegs[i + 1] - pegs[i]);
            int n = 26;
            for (int k = 0; k <= n; ++k) {
                float t = float(k) / n;
                pts.push_back(lerp(pegs[i], pegs[i + 1], t) - Z * (4 * sag * t * (1 - t)));
                if (k % 3 == 2) {
                    Rng r(seed.child("bulb", i).child(k));
                    g.add(Mat4::translation(pts.back() - Z * .014f) * Mat4::rotation_x(r.range(-.12f, .12f)), {});
                }
            }
            wire.add_strand(pts, std::vector<float>(pts.size(), .0036f));
        }
        out.curves.push_back(std::move(wire));
        out.instances.push_back(std::move(g));
    }

    void seating() {
        // One chair is built once. Welded frame, slatted back and tied seat pad.
        Mesh c;
        Frame f{c, dining};
        for (float s : {-1.f, 1.f}) {
            float x = s * .235f;
            f.tube({{x, .23f, .006f}, {x, .215f, .3f}, {x, .205f, .43f}, {x, .16f, .445f}, {x, -.17f, .425f}, {x, -.215f, .45f}, {x, -.25f, .62f}, {x * .97f, -.3f, .89f}}, .0115f, black, 12, 4);
            f.rod({x, -.19f, .43f}, {x, -.27f, .006f}, .0115f, black, 12);
            f.tube({{x, .2f, .43f}, {x * 1.06f, .19f, .55f}, {x * 1.07f, .12f, .645f}, {x * 1.06f, -.1f, .66f}, {x, -.255f, .65f}}, .0105f, black, 12, 4);
            for (float y : {.231f, -.271f}) f.rod({x, y, 0}, {x, y, .016f}, .0145f, rubber, 12);
        }
        f.rod({-.232f, -.3f, .885f}, {.232f, -.3f, .885f}, .0115f, black, 12);
        for (int i = 0; i < 6; ++i) {
            float t = i / 5.f, y = lerpf(-.256f, -.293f, t), z = lerpf(.55f, .845f, t);
            f.local(at(0, y, z) * Mat4::rotation_x(.13f)).box({}, {.455f, .007f, .034f}, black, .002f);
        }
        for (int i = 0; i < 8; ++i) f.box({0, -.155f + i * .047f, .438f + .0045f * i * .5f}, {.455f, .035f, .006f}, black, .002f);
        Mesh pad;
        pad.default_material = cloth;
        pad.default_part = textile;
        for (float s : {-1.f, 1.f})
            patch(pad, 20, 20, [&](float u, float v) {
                float a = 2 * u - 1, b = 2 * v - 1;
                float body = std::pow(std::max(0.f, (1 - std::pow(std::abs(a), 7.f)) * (1 - std::pow(std::abs(b), 7.f))), .5f);
                float dimple = 0;
                for (float p : {-.45f, .45f})
                    for (float q : {-.45f, .45f}) dimple += std::exp(-70 * (square(a - p) + square(b - q)));
                return Vec3{.215f * a, .205f * b + .01f, .478f + s * .026f * body * (1 - .62f * dimple)};
            }, s < 0);
        geom_ops::compute_normals(pad);
        geom_ops::append_mesh(c, pad);
        c.name = "Dining chair";
        trim(c);
        Prototype p;
        p.name = "Dining chair";
        p.meshes.push_back(std::move(c));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        Vec3 t{-.72f * hx / 3, .5f * (-hy + .32f + hy - 1.38f), top};
        struct Seat { float x, y, yaw; };
        for (Seat s : {Seat{-.4f, .74f, kPi + .06f}, {.42f, .82f, kPi - .22f}, {-.43f, -.76f, -.05f}, {.38f, -.73f, .09f}, {1.12f, .04f, kHalfPi + .3f}})
            g.add(at(t.x + s.x, t.y + s.y, t.z) * Mat4::rotation_z(s.yaw), {});
        out.instances.push_back(std::move(g));

        // Slatted teak top on a steel trestle.
        Finish teak{{.29f, .155f, .073f}, {.25f, .215f, .172f}, .55f, .41f, .1f + .5f * wear, sawn};
        for (int i = 0; i < 9; ++i) beam(t + Vec3{-.8f, (i - 4) * .1f, .735f}, t + Vec3{.8f, (i - 4) * .1f, .735f}, .094f, .024f, dining, teak, seed.child("tabletop", i), Z, 6);
        Frame h{hard, dining, Mat4::translation(t)};
        for (float s : {-1.f, 1.f}) {
            h.box({s * .62f, 0, .705f}, {.045f, .8f, .032f}, black, .003f);
            h.box({s * .62f, 0, .016f}, {.05f, .7f, .03f}, black, .003f);
            for (float q : {-1.f, 1.f}) h.rod({s * .62f, q * .3f, .02f}, {s * .62f, q * .26f, .7f}, .02f, black, 16);
        }
        h.box({0, 0, .66f}, {1.24f, .035f, .035f}, black, .003f);
        // Two settings, a carafe and a bowl.
        for (Vec2 q : {Vec2{-.4f, .27f}, Vec2{.4f, .28f}, Vec2{-.42f, -.27f}, Vec2{.4f, -.27f}}) {
            auto d = h.shift(q.x, q.y, .748f);
            d.add(lathe({{.07f, 0}, {.09f, .003f}, {.132f, .016f}, {.13f, .019f}, {.088f, .007f}, {0, .006f}}, 40, china, dining));
            auto cup = h.shift(q.x + .17f, q.y * .72f, .748f);
            cup.add(lathe({{.029f, 0}, {.036f, .11f}}, 24, mat_id(B::ArchitecturalGlass), dining));
            cup.add(lathe({{.029f, .004f}, {0, .005f}}, 20, china, dining));
        }
        h.shift(.02f, 0, .748f).add(lathe({{.055f, 0}, {.1f, .03f}, {.135f, .085f}, {.129f, .086f}, {.09f, .034f}, {0, .014f}}, 44, slate, dining));
        RockOptions o;
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.ridge_strength = .04f;
        o.micro_roughness = 0;
        o.flatten_bottom = 0;
        o.part = dining;
        o.material = finish("lemon_peel", B::CastConcrete, {.6f, .36f, .025f}, .58f, .42f, D::LimeMortar, .1f, 300);
        for (int i = 0; i < 6; ++i)
            h.local(Mat4::translation(Vec3{.02f, 0, .81f + .034f * (i == 5)} + radial(i * 1.257f) * (i == 5 ? 0.f : .062f)) * Mat4::rotation_z(i * 1.7f)).add(geom_ops::make_displaced_rock(seed.child("lemon", i), {.041f, .031f, .031f}, o));
    }

    void barbecue() {
        // Faces the open deck from the -X rail. Local +Y is the cook's side.
        Frame f{hard, grill, at(-hx + .56f, hy - .98f, top) * Mat4::rotation_z(-kHalfPi - .05f)};
        f.box({0, 0, .47f}, {.74f, .5f, .62f}, enamel, .008f);
        for (float s : {-1.f, 1.f}) {
            f.box({s * .184f, .256f, .43f}, {.358f, .018f, .5f}, inox, .006f);
            f.rod({s * .045f, .292f, .33f}, {s * .045f, .292f, .57f}, .0085f, inox, 14);
            for (float z : {.34f, .56f}) f.rod({s * .045f, .262f, z}, {s * .045f, .292f, z}, .006f, inox, 10);
            f.box({s * .565f, 0, .865f}, {.38f, .48f, .028f}, inox, .008f);
            f.box({s * .74f, .0f, .845f}, {.02f, .46f, .05f}, enamel, .005f);
            f.rod({s * .39f, -.2f, .82f}, {s * .72f, -.2f, .7f}, .009f, enamel, 10);
            for (float y : {-.19f, .19f}) {
                f.rod({s * .335f, y, .155f}, {s * .335f, y, .1f}, .014f, zinc, 12);
                f.rod({s * .335f - .014f, y, .048f}, {s * .335f + .014f, y, .048f}, .047f, rubber, 26);
                f.rod({s * .335f - .016f, y, .048f}, {s * .335f + .016f, y, .048f}, .02f, zinc, 16);
            }
        }
        f.box({0, 0, .155f}, {.76f, .52f, .024f}, enamel, .005f);
        // Raked control panel and burner knobs.
        auto panel = f.local(at(0, .272f, .79f) * Mat4::rotation_x(-.2f));
        panel.box({0, 0, 0}, {.76f, .05f, .115f}, inox, .008f);
        for (int i = 0; i < 4; ++i) {
            auto k = panel.shift((i - 1.5f) * .165f, .024f, 0);
            k.rod({}, {0, .012f, 0}, .034f, inox, 30, .031f);
            k.rod({0, .01f, 0}, {0, .037f, 0}, .023f, enamel, 24, .02f);
            k.box({0, .038f, .008f}, {.004f, .004f, .02f}, china);
        }
        f.box({0, -.01f, .855f}, {.75f, .52f, .06f}, enamel, .008f);
        // Hood: a rolled sheet between cast end caps.
        std::vector<Vec2> arc;
        for (int i = 0; i <= 18; ++i) {
            float a = kPi * i / 18, sy = std::cos(a), sz = arch(i / 18.f);
            arc.push_back({.262f * std::copysign(std::pow(std::abs(sy), .72f), sy), .885f + .285f * std::pow(sz, .62f)});
        }
        Mesh lid;
        lid.default_material = inox;
        lid.default_part = grill;
        patch(lid, 18, 8, [&](float u, float v) {
            Vec2 p = arc[std::lround(u * 18)];
            return Vec3{lerpf(-.345f, .345f, v), p.x, p.y}; }, false);
        geom_ops::compute_normals(lid);
        // Winding follows the arc, outward normals point away from the firebox.
        if (dot(lid.normals[9], Z) < 0) {
            for (size_t i = 0; i < lid.indices.size(); i += 3) std::swap(lid.indices[i + 1], lid.indices[i + 2]);
            geom_ops::compute_normals(lid);
        }
        f.add(lid);
        for (float s : {-1.f, 1.f}) {
            Mesh cap;
            cap.default_material = enamel;
            cap.default_part = grill;
            for (float x : {.343f, .368f})
                patch(cap, 18, 1, [&](float u, float v) {
                    Vec2 p = arc[std::lround(u * 18)] * 1.012f;
                    return Vec3{s * x, p.x * v, lerpf(.885f, p.y - .009f, v)}; }, (s < 0) != (x < .35f));
            patch(cap, 18, 1, [&](float u, float v) {
                Vec2 p = arc[std::lround(u * 18)] * 1.012f;
                return Vec3{s * lerpf(.343f, .368f, v), p.x, p.y - .009f}; }, s < 0);
            geom_ops::compute_normals(cap);
            f.add(cap);
            f.rod({s * .27f, .24f, 1.0f}, {s * .27f, .305f, 1.0f}, .008f, inox, 12);
        }
        f.rod({-.31f, .305f, 1.0f}, {.31f, .305f, 1.0f}, .0125f, inox, 20);
        auto dial = f.local(at(0, .212f, 1.1f) * Mat4::rotation_x(-.95f));
        dial.rod({}, {0, .022f, 0}, .036f, inox, 34);
        dial.rod({0, .02f, 0}, {0, .0235f, 0}, .031f, china, 34);
        dial.box({.004f, .0245f, .008f}, {.003f, .0015f, .026f}, enamel);
        // Tongs and a folded cloth on the side shelf.
        f.as(textile).box({-.58f, .05f, .888f}, {.17f, .24f, .018f}, cloth, .006f);
        for (float s : {-1.f, 1.f}) f.rod({.5f, -.16f + s * .012f, .886f}, {.61f, .19f + s * .026f, .886f}, .0055f, inox, 10);
    }

    void containers() {
        const Habit hydrangea{"Hydrangea", 21, 9, .5f, .27f, .115f, .36f, .4f, .75f, leafy, mauve};
        const Habit geranium{"Geranium", 17, 7, .28f, .17f, .066f, .46f, .3f, .7f, leafy, bloom};
        const Habit sage{"Sage", 20, 9, .24f, .15f, .056f, .2f, .3f, .1f, silvery, mauve};
        std::array<InstanceGroup, 3> g;
        g[0].prototype_index = herb(out, seed.child("hydrangea"), plants, hydrangea);
        g[1].prototype_index = herb(out, seed.child("geranium"), plants, geranium);
        g[2].prototype_index = herb(out, seed.child("sage"), plants, sage);
        Frame f{hard, planter};
        float vigor = 1 - .4f * dormancy(env);
        auto pot = [&](Vec3 p, float r, float h, M mat, int kind, float size, float spin) {
            auto q = f.local(Mat4::translation(p));
            q.add(lathe({{0, 0}, {.7f * r, 0}, {.74f * r, .008f}, {.93f * r, .78f * h}, {1.04f * r, .8f * h}, {1.07f * r, .985f * h}, {1.05f * r, h}, {.95f * r, h}, {.91f * r, .86f * h}}, 44, mat, planter));
            q.add(lathe({{.92f * r, .87f * h}, {.45f * r, .9f * h}, {0, .91f * h}}, 30, mat_id(B::DampSoil), planter));
            g[kind].add(q.xf * at(0, 0, .88f * h) * Mat4::rotation_z(spin) * Mat4::scale(size * vigor), {});
        };
        float g0 = stairX - stairW / 2;
        pot({g0 - .36f, hy - .42f, top}, .19f, .33f, slate, 0, 1.05f, .4f);
        pot({hx - .38f, hy - .42f, top}, .2f, .35f, clay, 0, 1.0f, 2.3f);
        pot({hx - .82f, hy - .34f, top}, .12f, .21f, clay, 1, .95f, 1.1f);
        pot({hx - .36f, -hy + .85f, top}, .15f, .25f, clay, 1, 1.15f, 4.2f);
        pot({hx - .34f, -hy + 1.25f, top}, .11f, .19f, slate, 2, .9f, 3.2f);
        pot({stairX + stairW / 2 + .34f, hy + .5f, 0}, .2f, .34f, clay, 1, 1.35f, .8f);
        for (auto& p : g) out.instances.push_back(std::move(p));
    }

    void ground() {
        CutoutVolume pad;
        pad.center = {0, .5f, 0};
        pad.half_extents = {hx + 1.2f, hy + 1.7f, 1};
        pad.blend_width = 2;
        out.cutouts.push_back(pad);
        auto& h = out.terrain_hint;
        yard(h, 28);
        h.preferred_target_z = .5f * gable;
        h.preferred_camera_dist = 7;
        // Gravel drip bed over landscape fabric keeps grass off the framing.
        Mesh bed;
        bed.default_material = mat_id(B::GravelRoad);
        bed.default_part = paving;
        patch(bed, 70, 56, [&](float u, float v) {
            float x = lerpf(-hx - .32f, hx + .32f, u), y = lerpf(-hy - .32f, hy + .32f, v);
            float e = std::min(hx + .32f - std::abs(x), hy + .32f - std::abs(y));
            return Vec3{x, y, .012f * smoothstep(0, .12f, e) - .012f * smoothstep(.05f, 0, e) + .006f * gradient_noise(phase + Vec3{x, y, 0} * 7)}; });
        geom_ops::compute_normals(bed);
        geom_ops::append_mesh(hard, bed);
        std::array<InstanceGroup, 4> chips;
        for (int i = 0; i < 4; ++i) {
            Prototype p;
            p.name = "Drip-bed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.part = paving;
            o.flatten_bottom = 0;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), {1, .8f, .6f}, o));
            chips[i].prototype_index = out.add_prototype(std::move(p));
        }
        float w = 2 * hx + .4f, l = 2 * hy + .4f, ring = 2 * (w + l);
        for (int i = 0; i < int(ring * 135); ++i) {
            Rng r(seed.child("chip", i));
            float s = r.uniform() * ring, off = r.range(-.32f, .13f), a = r.uniform() * kTwoPi, b = r.uniform() * kTwoPi;
            float size = r.range(.012f, .033f), grey = r.range(.5f, 1.15f), warm = r.range(-.08f, .12f), sink = r.range(0, .5f);
            Vec2 p = s < w ? Vec2{s - w / 2, l / 2 + off} : s < 2 * w ? Vec2{s - 1.5f * w, -l / 2 - off}
                     : s < 2 * w + l ? Vec2{w / 2 + off, s - 2 * w - l / 2} : Vec2{-w / 2 - off, s - 2 * w - 1.5f * l};
            InstanceState st;
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * grey;
            chips[r.range_int(0, 3)].add(at(p.x, p.y, .008f + sink * size) * Mat4::rotation_z(a) * Mat4::rotation_x(b) * Mat4::scale(size), st);
        }
        for (auto& g : chips) out.instances.push_back(std::move(g));
        lawn(out, seed.child("lawn"), grass, env, {0, 1.2f}, {hx + 7, hy + 8}, 21,
             [&](float x, float y) {
                 if (std::abs(x) < hx + .3f && std::abs(y) < hy + .3f) return false;
                 if (std::abs(x - stairX) < .9f && y > 0 && y < hy + 1.25f) return false;
                 if (std::hypot(x - stairX - stairW / 2 - .34f, y - hy - .5f) < .24f) return false;
                 return std::none_of(pads.begin(), pads.end(), [&](Vec2 p) { return std::max(std::abs(x - p.x), std::abs(y - p.y)) < .29f; });
             },
             [](float, float) { return 0.f; });
        InstanceGroup rank;
        rank.prototype_index = tuft(out, seed.child("rank"), grass, 66, .05f, {.08f, .25f}, .9f, saturate(.14f + .6f * dormancy(env)), true);
        for (int i = 0; i < int(ring * 8); ++i) {
            Rng r(seed.child("verge", i));
            float s = r.uniform() * ring, off = r.range(.08f, .22f), spin = r.uniform() * kTwoPi, size = r.range(.35f, .95f);
            Vec2 p = s < w ? Vec2{s - w / 2, l / 2 + off} : s < 2 * w ? Vec2{s - 1.5f * w, -l / 2 - off}
                     : s < 2 * w + l ? Vec2{w / 2 + off, s - 2 * w - l / 2} : Vec2{-w / 2 - off, s - 2 * w - 1.5f * l};
            if (std::abs(p.x - stairX) < 1 && p.y > 0) continue;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            rank.add(at(p.x, p.y, 0) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(rank));
    }

    void build() {
        platform();
        guards();
        stairs();
        overhead();
        seating();
        barbecue();
        containers();
        // Frame the platform itself. The turf margin continues into any lawn.
        out.bounds = geom_ops::compute_mesh_bounds(timber);
        out.bounds.min.z = -.65f;
        ground();
        timber.name = "Cedar joinery";
        hard.name = "Hardware, furniture and masonry";
        out.meshes.push_back(std::move(timber));
        out.meshes.push_back(std::move(hard));
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.08f + .16f * a.drip_factor);
                a.drip_factor *= .5f;
                a.moisture = .4f * env.moisture * smoothstep(.35f, 0, a.height_above_ground);
            }
        }
        double boards = 4. * hx * hy * .025, frame = 4. * hx * hy * .038 * .184 / .4 + 8. * hx * .038 * .235;
        double canopy = 11 * 3.3 * .038 * .184 + 15 * 2. * hx * .038 * .038 + 8. * hx * .038 * .235 + 4 * 2.4 * .14 * .14;
        out.estimated_mass_kg = (boards + canopy) * 390 + frame * 540 + 8 * .062 * 2350 + 330;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "backyard_wooden_deck_pergola";
    out.category = "structure.residential";
    out.meshes.reserve(4);
    Deck{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("backyard_wooden_deck_pergola", "structure.residential",
                    "Raised cedar deck on concrete piers with balustrade, stairs, open-rafter pergola, dining set and grill",
                    generate_asset)
