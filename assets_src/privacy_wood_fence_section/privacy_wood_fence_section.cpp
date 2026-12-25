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

// Good-neighbour face (+Y) carries the pickets, posts and rails stand on -Y.
struct Fence {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float length = clampf(params.get_float("length", 12), 2.4f, 40);
    float height = clampf(params.get_float("height", 1.85f), 1, 2.6f);
    int bays = std::max(1, int(std::lround(length / 2.4f)));
    float bay = length / bays, half = length / 2;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId picket = out.register_part("Dog-ear cedar pickets", "fence.picket");
    PartId rail = out.register_part("Backer rails", "fence.rail");
    PartId post = out.register_part("Pressure-treated posts", "fence.post");
    PartId footing = out.register_part("Post footings", "fence.footing");
    PartId fixing = out.register_part("Ring-shank nails and brackets", "fence.hardware");
    PartId grass = out.register_part("Lawn and fence-line weeds", "vegetation.grass");
    PartId vine = out.register_part("Virginia creeper", "vegetation.vine");
    PartId litter = out.register_part("Leaf litter", "vegetation.litter");
    MaterialLibrary& lib = out.custom_materials;
    M wood = stock("weathered_cedar", {.21f, .165f, .118f}, .42f, D::WoodGrain, .17f);
    M sawn = stock("weathered_cedar_flat", {.21f, .165f, .118f}, .42f, D::LimeMortar, .12f);
    M concrete = mat_id(B::WeatheredConcrete);
    M zinc = tinted(lib, mat_id(B::GalvanizedSteel), "dulled_galvanizing", {.22f, .225f, .225f}, .19f, .56f, D::None);
    M live = foliage(lib, "creeper_leaf", {.041f, .083f, .021f}, .47f);
    M flush = foliage(lib, "creeper_flush", {.16f, .052f, .021f}, .43f);
    M straw = mat_id(B::PonderosaNeedleDry);
    Finish cedar{{.243f, .133f, .064f}, {.218f, .196f, .166f}, .53f, .37f, .32f + .62f * wear, wood};
    Finish pine{{.205f, .163f, .087f}, {.186f, .176f, .143f}, .47f, .35f, .3f + .6f * wear, wood};
    Finish board{pine.heart, pine.silver, pine.nirHeart, pine.nirSilver, pine.grey, sawn};
    Mesh& timber = out.meshes.emplace_back();
    Mesh hard{};
    Vec3 phase = Rng(seed.child("line")).unit_sphere() * 19;

    M stock(const char* name, Vec3 rgb, float nir, D detail, float bump) {
        M id = tinted(lib, mat_id(B::WeatheredTimber), name, rgb, nir, .84f, detail);
        auto m = lib.get(id);
        m.bump_strength = bump;
        m.bump_scale = detail == D::WoodGrain ? 34 : 95;
        m.weathering_tint = {.098f, .088f, .071f};
        return lib.set_material(m);
    }
    // Frost heave and rotted footings move the line a few centimetres in plan,
    // elevation and plumb. Everything nailed to a bay follows the same field.
    float sway(float x) const { return .034f * wear * fbm(phase + X * (x * .31f), 3) * 2; }
    float heave(float x) const { return .036f * wear * fbm(phase + Vec3{3, x * .29f, 7}, 3) * 2; }
    float lean(float x) const {
        return deg_to_rad(2.6f) * wear * fbm(phase + Vec3{x * .24f, 5, 1}, 2) * 1.6f + deg_to_rad(9) * env.wind_damage *
               smoothstep(-.1f, .5f, gradient_noise(phase + X * (x * .21f)));
    }
    Mat4 stand(float x) const { return at(x, sway(x), 0) * Mat4::rotation_x(lean(x)) * at(0, 0, heave(x)); }
    float sag(float x) const {
        float u = (x + half) / bay;
        u -= std::floor(u);
        return -.017f * wear * 4 * u * (1 - u);
    }
    std::array<float, 3> levels() const { return {.27f, .5f * height + .03f, height - .25f}; }

    void posts() {
        Timber t{timber};
        Frame f{hard, footing};
        for (int i = 0; i <= bays; ++i) {
            Rng r(seed.child("post", i));
            float x = clampf(-half + i * bay, -half + .05f, half - .05f), top = height + r.range(-.05f, .06f);
            float twist = r.range(-.06f, .06f), check = r.range(-.02f, .02f);
            Mat4 base = stand(x) * at(0, -.0925f, 0) * Mat4::rotation_z(twist);
            t.plank(base * Mat4::from_basis(Z, X, Y, {0, 0, .5f * (top - .58f)}), {top + .58f, .089f, .089f}, post, pine,
                    seed.child("post_wood", i), 64, 9, .005f, [](Vec3 p) { return p; },
                    [&](Vec3 p, Vec4& c) {
                        // A long drying check runs up one face of the boxed-heart post.
                        float d = std::abs(p.y - check - .006f * std::sin(p.x * 5));
                        float split = smoothstep(.007f, .002f, d) * smoothstep(-.3f, .2f, p.x);
                        float z = p.x + .5f * (top - .58f);
                        float soil = smoothstep(.24f, .0f, z);
                        c = c * (1 - .55f * split - .42f * soil * (.45f + .55f * env.moisture));
                    });
            // Weathered pyramid cap with a drip edge, beaten slightly out of square.
            auto cap = f.as(post).local(base * at(0, 0, top));
            cap.box({0, 0, .008f}, {.106f, .106f, .017f}, concreteCap(), .003f);
            cap.local(at(0, 0, .0165f) * Mat4::rotation_z(kPi / 4)).add(
                geom_ops::make_cylinder(.071f, .004f, .031f, 4, 1, concreteCap(), post));
            RockOptions o;
            o.subdivisions = 3;
            o.material = concrete;
            o.part = footing;
            o.flatten_bottom = 0;
            float px = r.range(.135f, .17f), py = r.range(.13f, .165f);
            auto pour = geom_ops::make_displaced_rock(seed.child("pour", i), {px, py, .24f}, o);
            for (auto& p : pour.positions) p.z = std::min(p.z, .012f + .035f * smoothstep(.15f, .05f, std::hypot(p.x, p.y)));
            geom_ops::compute_normals(pour);
            f.local(at(x, sway(x) - .0925f, r.range(-.016f, .002f))).add(pour);
        }
    }
    M concreteCap() const { return zinc; }

    void rails() {
        Timber t{timber};
        Frame f{hard, fixing};
        int k = 0;
        for (float z : levels())
            for (int i = 0; i < bays; ++i, ++k) {
                float x0 = -half + i * bay, mid = x0 + bay / 2;
                Rng r(seed.child("rail", k));
                float cup = r.range(-.004f, .004f);
                // Rails run on edge between the posts, toe-nailed into hangers.
                t.plank(at(mid, 0, z), {bay - .098f, .038f, .089f}, rail, board, seed.child("rail_wood", k), 40, 3, .004f,
                        [&](Vec3 p) {
                            float x = mid + p.x;
                            Vec3 q = stand(x).transform_point({0, -.0275f + p.y + cup * std::sin(p.x * 4), z + p.z + sag(x)});
                            return Vec3{p.x, q.y, q.z - z};
                        },
                        [](Vec3, Vec4&) {});
                for (float s : {-1.f, 1.f}) {
                    float x = mid + s * (bay / 2 - .052f);
                    auto h = f.local(stand(x) * at(0, -.03f, z + sag(x)));
                    h.box({0, 0, -.046f}, {.044f, .043f, .003f}, zinc);
                    for (float e : {-1.f, 1.f}) h.box({0, e * .0205f, -.02f}, {.044f, .0025f, .054f}, zinc);
                    h.box({s * .0055f, -.03f, -.012f}, {.0025f, .062f, .072f}, zinc);
                }
            }
        if (env.snow_load > 0) {
            M snow = tinted(lib, mat_id(B::CastConcrete), "settled_snow", {.83f, .865f, .91f}, .74f, .85f, D::SnowSparkle);
            for (float z : levels())
                for (int i = 0; i < bays * 6; ++i) {
                    float x = -half + (i + .5f) * bay / 6;
                    Rng r(seed.child("drift", i));
                    float h = .055f * env.snow_load * r.range(.6f, 1.2f);
                    f.as(rail).local(stand(x)).box({0, -.03f, z + .044f + sag(x) + h / 2}, {bay / 6 + .01f, .043f, h}, snow,
                                                   .012f);
                }
        }
    }

    void pickets() {
        Timber t{timber};
        Prototype nail;
        nail.name = "Hot-dipped nail head";
        nail.meshes.push_back(geom_ops::make_cylinder(.0041f, .0034f, .0022f, 8, 1, zinc, fixing));
        InstanceGroup heads;
        heads.prototype_index = out.add_prototype(std::move(nail));
        constexpr float w = .1397f, thick = .0165f;
        int n = std::max(4, int(length / .1432f));
        float pitch = length / n;
        int replaced = Rng(seed.child("repair")).range_int(n / 5, 4 * n / 5);
        int snapped = Rng(seed.child("snap")).range_int(n / 6, 5 * n / 6);
        for (int i = 0; i < n; ++i) {
            Seed key = seed.child("picket", i);
            Rng r(key);
            float x = -half + (i + .5f) * pitch;
            float width = w - r.range(0, .005f) * wear, tall = height - .055f + r.normal(0, .005f);
            float tilt = r.normal(0, .0042f) * (.4f + wear), cup = r.normal(0, .0026f) * (.4f + wear);
            float twist = r.normal(0, .014f) * wear, bow = r.normal(0, .007f) * wear, drop = r.normal(0, .005f) * wear;
            float ear = .031f + r.range(-.003f, .003f), curl = r.uniform();
            curl *= r.uniform() * .02f * wear;
            float rust = r.range(.35f, 1.f) * wear;
            bool gone = r.uniform() < .5f * env.wind_damage;
            if (gone) continue;
            Finish f = cedar;
            f.grey = clampf(f.grey + r.normal(0, .13f), .05f, 1);
            float red = r.normal(0, .1f), lift = 1 + r.normal(0, .12f);
            f.heart = f.heart * Vec3{1 + .3f * red, 1, 1 - red} * lift;
            f.silver = f.silver * Vec3{1 + .35f * red, 1, 1 - .45f * red} * lift;
            if (i == replaced) f.grey = .06f; // board swapped after the others had silvered
            float broken = i == snapped && wear > .4f ? r.range(.07f, .15f) : 0;
            Mat4 frame = Mat4::from_basis(Z, X, Y, {0, 0, 0});
            float mid = .05f + tall / 2;
            auto place = [&](Vec3 p) {
                // p.x runs up the board from its middle.
                float up = p.x / tall + .5f;
                float top = tall / 2 - std::max(0.f, std::abs(p.y) - (width / 2 - ear));
                if (broken > 0) top -= std::max(0.f, broken * (.62f + p.y / width) + .014f * std::sin(p.y * 260));
                // Trim the crown rows together so the dog-ear cut stays crisp.
                float limit = tall / 2 - .036f - broken;
                float run = p.x <= limit ? p.x : lerpf(limit, top, (p.x - limit) / (tall / 2 - limit));
                float skew = tilt * run, c = p.y / width;
                float out_y = p.z + cup * (4 * c * c - .33f) + twist * p.y * (up - .5f) * 2 + bow * std::sin(kPi * up) +
                              curl * smoothstep(.86f, 1.05f, up) + thick / 2 + .0025f;
                return Vec3{run, p.y + skew, out_y};
            };
            Mat4 xf = stand(x) * at(0, 0, mid + sag(x) + drop) * frame;
            auto z = levels();
            t.plank(xf, {tall, width, thick}, picket, f, key.child("wood"), 50, 11, .0022f, place, [&](Vec3 p, Vec4& c) {
                float h = p.x + mid;
                // Tannin bleeds below each nail and splash-back darkens the feet.
                float streak = 0;
                for (float q : z)
                    for (float s : {-1.f, 1.f}) {
                        float d = std::abs(p.y - s * .041f + .003f * std::sin(h * 21));
                        float below = q - h;
                        streak += smoothstep(.017f, .003f, d) * smoothstep(-.008f, .012f, below) * smoothstep(.34f, .02f, below);
                    }
                streak = saturate(streak * rust) * (p.z > 0 ? 1.f : .35f);
                float algae = smoothstep(.42f, .03f, h + .16f * gradient_noise(phase + Vec3{x + p.y, h, 0} * 4.f));
                algae *= (.25f + .75f * env.moisture) * (.4f + wear);
                float rain = smoothstep(.22f, 0, tall / 2 - p.x) * wear;
                Vec3 rgb = c.xyz();
                rgb = lerp(rgb, {.055f, .045f, .038f}, .62f * streak);
                rgb = lerp(rgb, {.066f, .07f, .036f}, saturate(.8f * algae));
                rgb *= 1 - .24f * rain;
                c = {rgb, lerpf(c.w, .24f, saturate(.5f * streak + .45f * algae))};
            });
            for (float q : z)
                for (float s : {-1.f, 1.f}) {
                    float dy = r.range(-.008f, .008f), dz = r.range(-.019f, .019f);
                    if (r.chance(.04f * wear)) continue;
                    Vec3 p = place({q - mid + dz, s * .041f + dy, thick / 2});
                    InstanceState st;
                    st.tint_scale = lerp(Vec3{1, 1, 1}, Vec3{.62f, .36f, .22f}, rust * r.uniform());
                    heads.add(xf * Mat4::translation(p) * at(0, 0, -.0011f), st);
                }
        }
        out.instances.push_back(std::move(heads));
    }

    void creeper() {
        Prototype spray;
        spray.name = "Creeper leaves";
        auto& leaves = spray.meshes.emplace_back();
        for (int j = 0; j < 3; ++j) {
            Rng r(seed.child("palmate", j));
            float size = r.range(.052f, .075f), roll = r.range(-.7f, .7f);
            Mat4 hub = at(.055f * j - .05f, .06f * (j % 2) - .02f, .012f + .012f * j) * Mat4::rotation_z(roll - kHalfPi) *
                       Mat4::rotation_y(r.range(.1f, .5f));
            for (int k = 0; k < 5; ++k) {
                float a = (k - 2) * .62f, len = size * (1 - .17f * std::abs(k - 2));
                leaf(leaves, hub * Mat4::rotation_z(a), len,
                     [](float t) { return .235f * std::pow(arch(std::pow(t, .8f)), .8f); }, .22f, .25f, live, vine,
                     r.range(-.7f, .7f));
            }
        }
        geom_ops::compute_normals(leaves);
        InstanceGroup canopy;
        canopy.prototype_index = out.add_prototype(std::move(spray));
        CurveSet stems;
        stems.name = "Creeper runners";
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = mat_id(B::PonderosaBarkOuter);
        stems.part = vine;
        float autumn = smoothstep(.62f, .76f, env.season) * (1 - smoothstep(.88f, .97f, env.season));
        float bare = std::max(smoothstep(.84f, .95f, env.season), smoothstep(.17f, .07f, env.season));
        for (int i = 0; i < 13; ++i) {
            Rng r(seed.child("runner", i));
            float x = half - r.range(.12f, 1.25f), z = .02f, heading = r.range(1.1f, 2.1f);
            int steps = r.range_int(11, 26);
            std::vector<Vec3> path;
            std::vector<float> radius;
            for (int k = 0; k < steps; ++k) {
                Vec3 p = stand(x).transform_point({0, .026f, std::min(z, height + .02f)});
                path.push_back(p);
                radius.push_back(lerpf(.0055f, .0012f, float(k) / steps));
                for (int q = 0; k > 1 && q < 5; ++q) {
                    float jx = r.range(-.1f, .1f), jz = r.range(-.1f, .1f), spin = r.range(-.8f, .8f);
                    float size = r.range(.6f, 1.12f) * (1 - .35f * float(k) / steps), pitch = r.range(-.35f, .3f);
                    float dy = r.range(.0f, .055f), hue = r.uniform(), shade = r.range(.7f, 1.25f), stay = r.uniform();
                    if (stay < bare || p.z + jz > height + .05f || p.z + jz < .02f) continue;
                    InstanceState st;
                    st.tint_scale = Vec3(shade);
                    if (hue < autumn) st.material_override = flush;
                    canopy.add(at(p.x + jx, p.y + dy, p.z + jz) * Mat4::rotation_y(spin) * Mat4::rotation_x(pitch - kHalfPi) *
                                   Mat4::rotation_z(kPi) * Mat4::scale(size), st);
                }
                heading = clampf(heading + r.normal(0, .3f), .25f, 2.85f);
                x = clampf(x + .078f * std::cos(heading), -half + .1f, half - .05f);
                z += .078f * std::sin(heading);
            }
            stems.add_strand(path, radius, r.range(-.4f, .4f));
        }
        out.curves.push_back(std::move(stems));
        if (canopy.count()) out.instances.push_back(std::move(canopy));
    }

    // Broadleaf rosette: dandelion and plantain survive under the string trimmer.
    uint32_t rosette(Seed key) {
        Prototype p;
        p.name = "Dandelion rosette";
        auto& m = p.meshes.emplace_back();
        for (int i = 0; i < 13; ++i) {
            Rng r(key.child(i));
            float len = r.range(.08f, .16f), rise = r.range(-.85f, -.18f);
            leaf(m, Mat4::rotation_z(i * 2.39996f) * Mat4::rotation_y(rise), len,
                 [](float t) { return .12f * std::sin(kPi * std::pow(t, 1.35f)) * (1 + .33f * std::sin(t * 31)) + .012f; }, .55f, .3f,
                 live, grass, r.range(-.6f, .8f), 9);
        }
        geom_ops::compute_normals(m);
        return out.add_prototype(std::move(p));
    }

    void ground() {
        auto& h = out.terrain_hint;
        yard(h, 32);
        h.preferred_target_z = .55f * height;
        h.preferred_camera_dist = 10;
        CutoutVolume strip;
        strip.half_extents = {half + 1.1f, 5.3f, 1};
        strip.blend_width = 2.5f;
        out.cutouts.push_back(strip);

        float dry = saturate(.18f + .6f * dormancy(env));
        std::array<InstanceGroup, 4> beds;
        for (int i = 0; i < 2; ++i) {
            beds[i].prototype_index = tuft(out, seed.child("rank", i), grass, 74, .055f, {.13f, .36f}, .85f, dry, true);
            beds[2 + i].prototype_index = rosette(seed.child("weed", i));
        }
        lawn(out, seed.child("lawn"), grass, env, {0, 1}, {half + 7, 12.5f}, 19,
             [](float, float y) { return std::abs(y + .02f) > .045f; }, [](float, float) { return 0.f; });
        // The mower cannot reach the last hand's breadth beside the boards.
        for (int i = 0; i < int(length * 23); ++i) {
            Rng r(seed.child("margin", i));
            float x = r.range(-half - .15f, half + .15f), side = r.chance(.6f) ? 1.f : -1.f;
            float near = r.uniform();
            near *= r.uniform();
            float y = side * (.05f + .16f * near) - (side < 0 ? .1f : 0.f);
            float lush = gradient_noise(phase + X * (x * .95f) + Y * side);
            float spin = r.uniform() * kTwoPi, size = r.range(.45f, 1.05f) * (1 + .8f * lush), pick = r.uniform();
            float tone = r.range(.7f, 1.12f);
            int kind = r.chance(.13f) ? 2 + r.range_int(0, 1) : r.range_int(0, 1);
            if (pick > .55f + 1.1f * lush) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            beds[kind].add(at(x, y, 0) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        for (int i = 0; i < int(length * 9); ++i) {
            Rng r(seed.child("lawn_weed", i));
            float x = r.range(-half - 1, half + 1), y = r.range(-5.f, 5.f), spin = r.uniform() * kTwoPi;
            float size = r.range(.5f, 1.f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.2f));
            if (std::abs(y) > .2f) beds[2 + i % 2].add(at(x, y, .004f) * Mat4::rotation_z(spin) * Mat4::scale(size), st);
        }
        Prototype fallen;
        fallen.name = "Dry leaf";
        leaf(fallen.meshes.emplace_back(), at(-.03f, 0, .006f), .062f, [](float t) { return .33f * std::sin(kPi * std::pow(t, .75f)) + .01f; },
             -.3f, .35f, straw, litter, 0, 5);
        geom_ops::compute_normals(fallen.meshes[0]);
        InstanceGroup drift;
        drift.prototype_index = out.add_prototype(std::move(fallen));
        int count = int(length * (9 + 46 * smoothstep(.6f, .78f, env.season)));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("leaf", i));
            float x = r.range(-half, half), d = r.uniform(), side = r.chance(.6f) ? 1.f : -1.f, spin = r.uniform() * kTwoPi;
            float roll = r.normal(0, .35f), size = r.range(.6f, 1.25f), z = r.range(.004f, .045f);
            InstanceState st;
            float yellow = r.range(.62f, 1.05f), tone = r.range(.4f, .95f);
            st.tint_scale = Vec3{1, yellow, .8f} * tone;
            drift.add(at(x, side * (.06f + 1.5f * d * d), z) * Mat4::rotation_z(spin) * Mat4::rotation_x(roll) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(drift));
        for (auto& b : beds)
            if (b.count()) out.instances.push_back(std::move(b));
    }

    void build() {
        timber.name = "Weathered boards";
        posts();
        rails();
        pickets();
        hard.name = "Footings and hardware";
        out.meshes.push_back(std::move(hard));
        // Frame the structure itself. The turf margin continues into any lawn.
        out.bounds = geom_ops::compute_asset_bounds(out);
        creeper();
        ground();
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        double solid = 0;
        solid += length * height * .0165 * 390 + 3 * length * .038 * .089 * 520 + (bays + 1) * (height + .58) * .0079 * 560;
        out.estimated_mass_kg = solid + (bays + 1) * 78.0;
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.12f + .3f * a.drip_factor);
                a.moisture = .5f * env.moisture * smoothstep(.45f, 0, a.height_above_ground);
            }
        }
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "privacy_wood_fence_section";
    out.category = "structure.barrier";
    out.meshes.reserve(4);
    Fence{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("privacy_wood_fence_section", "structure.barrier",
                    "Weathered cedar dog-ear privacy fence on treated posts with a grown-in fence line", generate_asset)
