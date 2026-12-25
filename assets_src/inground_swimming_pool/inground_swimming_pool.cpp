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

// Shotcrete shell with the shallow end at -X. The patio is on -Y, so the
// open lawn side (+Y) looks across the water toward the loungers.
struct Pool {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float hx = .5f * clampf(params.get_float("length", 10), 6, 25);
    float hy = .5f * clampf(params.get_float("width", 5), 3, 12.5f);
    float deep = clampf(params.get_float("depth", 1.9f), 1.3f, 3.2f), shallow = 1.08f;
    float level = -.105f - .06f * (1 - env.moisture), slab = .035f, bead = .052f;
    float east = hx + 1.55f, west = hx + 1.55f, north = hy + 2.35f, south = hy + 3.35f;
    static constexpr float radius = .06f; // corner radius stays under the coping overhang
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId shell = out.register_part("Plaster basin and steps", "pool.basin");
    PartId tile = out.register_part("Glass waterline tile", "pool.tile");
    PartId water = out.register_part("Pool water", "water.pool");
    PartId coping = out.register_part("Travertine coping", "pool.coping");
    PartId deck = out.register_part("Broom-finished deck", "ground.paving");
    PartId steel = out.register_part("Ladder and fittings", "pool.hardware");
    PartId chaise = out.register_part("Sun loungers", "furniture.lounger");
    PartId cloth = out.register_part("Cushions and towels", "furniture.textile");
    PartId planter = out.register_part("Planters", "furniture.planter");
    PartId grass = out.register_part("Lawn and ornamental grass", "vegetation.grass");
    PartId litter = out.register_part("Fallen leaves", "vegetation.litter");
    MaterialLibrary& lib = out.custom_materials;
    M plaster = lib_finish("aqua_quartz_plaster", B::LimeMortar, {.40f, .63f, .645f}, .52f, .7f, D::LimeMortar, .1f, 60);
    M grout = lib_finish("pool_grout", B::LimeMortar, {.46f, .47f, .45f}, .48f, .85f, D::LimeMortar, .1f, 120);
    M glaze = lib_finish("glass_mosaic", B::CastConcrete, {.045f, .15f, .235f}, .2f, .12f, D::None, 0, 1);
    M stone = lib_finish("tumbled_travertine", B::LimeMortar, {.43f, .365f, .275f}, .46f, .72f, D::LimeMortar, .16f, 38);
    M broom = lib_finish("broomed_concrete", B::LimeMortar, {.30f, .278f, .238f}, .34f, .84f, D::LimeMortar, .2f, 104);
    M sealant = lib_finish("joint_sealant", B::LimeMortar, {.085f, .078f, .066f}, .12f, .8f, D::None, 0, 1);
    M chrome = metal("polished_stainless", {.56f, .55f, .53f}, .13f);
    M bronze = metal("bronze_powdercoat", {.05f, .042f, .034f}, .42f);
    M enamel = metal("blue_anodized", {.035f, .13f, .3f}, .32f);
    M canvas = lib_finish("acrylic_canvas", B::LimeMortar, {.62f, .585f, .51f}, .68f, .93f, D::LimeMortar, .1f, 400);
    M towel = lib_finish("cotton_towel", B::LimeMortar, {.05f, .16f, .27f}, .55f, .97f, D::LimeMortar, .3f, 330);
    M white = lib_finish("white_polymer", B::CastConcrete, {.63f, .64f, .62f}, .6f, .4f, D::None, 0, 1);
    M glazed = lib_finish("charcoal_stoneware", B::CastConcrete, {.045f, .047f, .05f}, .07f, .5f, D::LimeMortar, .08f, 50);
    M teak = lib_finish("oiled_teak", B::WeatheredTimber, {.27f, .15f, .073f}, .5f, .62f, D::LimeMortar, .08f, 120);
    M clear = pure();
    Mesh hard{};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    M lib_finish(const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
        auto m = lib.get(tinted(lib, mat_id(from), name, rgb, nir, rough, detail));
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.roughness_variation = .05f;
        return lib.set_material(m);
    }
    M metal(const char* name, Vec3 rgb, float rough) {
        auto m = lib.get(tinted(lib, mat_id(B::GalvanizedSteel), name, rgb, luminance(rgb) * 1.08f, rough, D::None));
        m.roughness_variation = .03f;
        m.metallic = rgb.x > .3f ? .97f : .1f;
        m.anisotropy = 0;
        return lib.set_material(m);
    }
    // Filtered water: Pope and Fry absorption over one metre, faint scatter.
    M pure() {
        auto m = lib.get(mat_id(B::ShallowWater));
        m.name = "filtered_pool_water";
        m.reflectance = Spectrum12::from_rgb_and_nir({.004f, .013f, .018f}, .0006f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.74f, .935f, .968f}, .013f);
        m.roughness = .016f;
        m.bump_strength = .045f;
        m.bump_scale = 11;
        return lib.register_material(m);
    }

    float floor(float x) const {
        // Standing depth, then a hopper slope to the main drain.
        return -lerpf(shallow, deep, smoothstep(-.18f * hx, .62f * hx, x)) - .02f * smoothstep(-hx, -.2f * hx, x);
    }

    // Rounded-rectangle perimeter, counterclockwise. `inset` moves toward the water.
    Vec3 rim(float s, float inset, Vec3* outward = nullptr) const {
        float r = radius;
        float a = 2 * (hx - r), b = 2 * (hy - r), arc = kHalfPi * r, total = 2 * (a + b) + 4 * arc;
        float t = (s - std::floor(s)) * total;
        Vec2 corner[4] = {{hx - r, hy - r}, {-hx + r, hy - r}, {-hx + r, -hy + r}, {hx - r, -hy + r}};
        float run[4] = {b, a, b, a};
        for (int k = 0; k < 4; ++k) {
            // Side k ends at corner k, whose arc turns from angle k*90 deg.
            Vec3 n = radial(k * kHalfPi), along = cross(Z, n);
            if (t < run[k]) {
                if (outward) *outward = n;
                Vec3 end{corner[k].x, corner[k].y, 0};
                return end + n * (r - inset) - along * (run[k] - t);
            }
            t -= run[k];
            if (t < arc) {
                Vec3 d = radial(k * kHalfPi + t / r);
                if (outward) *outward = d;
                return Vec3{corner[k].x, corner[k].y, 0} + d * (r - inset);
            }
            t -= arc;
        }
        if (outward) *outward = X;
        return {hx - inset, -hy + r, 0};
    }
    float perimeter() const { return 4 * (hx + hy) - 8 * radius + kTwoPi * radius; }

    void shade(Mesh& m, float mottling) {
        // Quartz aggregate and years of chemistry mottle the finish. Scale
        // collects at the waterline and fine dust settles in the deep end.
        geom_ops::compute_normals(m);
        Vec3 base = lib.get(plaster).reflectance.to_linear_srgb();
        for (Vec3 p : m.positions) {
            float cloud = fbm(phase + p * .9f, 4), speck = gradient_noise(p * 47), trowel = fbm(phase + p * Vec3{2.3f, 6, 3}, 3);
            float silt = wear * smoothstep(-1.3f, -1.95f, p.z) * smoothstep(-.1f, .35f, cloud + .3f * trowel);
            Vec3 rgb = base * (1 + mottling * (.26f * cloud + .1f * speck + .16f * trowel));
            rgb = lerp(rgb, {.3f, .37f, .32f}, .32f * silt);
            m.vertex_albedo.push_back({rgb, .5f});
        }
    }

    void basin() {
        Mesh m;
        m.name = "Plaster basin";
        m.default_material = plaster;
        m.default_part = shell;
        constexpr float cove = .22f;
        int around = 420;
        patch(m, around, 16, [&](float u, float v) {
            Vec3 p = rim(u, 0);
            p.z = lerpf(-.03f, floor(p.x) + cove, v);
            return p;
        });
        patch(m, around, 8, [&](float u, float v) {
            float a = v * kHalfPi;
            Vec3 p = rim(u, cove * (1 - std::cos(a)));
            p.z = floor(p.x) + cove * (1 - std::sin(a)) + .001f;
            return p;
        });
        patch(m, 150, 75, [&](float u, float v) {
            float x = lerpf(-hx + .05f, hx - .05f, u), y = lerpf(-hy + .05f, hy - .05f, v);
            return Vec3{x, y, floor(x)};
        });
        // Quarter-round entry steps fill the shallow corner beside the patio.
        Vec3 corner{-hx, -hy, 0};
        int treads = 4;
        for (int i = 0; i < treads; ++i) {
            float r = .62f + .36f * i, z = -.31f - (shallow - .31f) * i / treads, next = -.31f - (shallow - .31f) * (i + 1) / treads;
            float inner = i ? r - .37f : 0;
            constexpr float nose = .028f;
            auto arc = [&](float u, float rad, float h) {
                Vec3 p = corner + radial(u * kHalfPi) * rad;
                p.z = h;
                return p;
            };
            patch(m, 48, 5, [&](float u, float v) { return arc(u, lerpf(inner, r - nose, v), z); }, true);
            patch(m, 48, 4, [&](float u, float v) {
                float a = v * kHalfPi;
                return arc(u, r - nose + nose * std::sin(a), z - nose + nose * std::cos(a)); }, true);
            patch(m, 48, 3, [&](float u, float v) { return arc(u, r, lerpf(z - nose, next - .03f, v)); }, true);
        }
        shade(m, 1);
        m.vertex_albedo.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void mosaic() {
        Prototype p;
        p.name = "Glass tessera";
        p.meshes.push_back(geom_ops::make_beveled_box({.0225f, .0225f, .004f}, .0012f, glaze, tile));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        constexpr float pitch = .0475f;
        auto lay = [&](Vec3 p, Vec3 n, Vec3 up, Seed key) {
            Rng r(key);
            float pick = r.uniform(), lum = r.range(.6f, 1.35f), lip = r.range(-.0007f, .0007f);
            Vec3 hue = pick < .36f ? Vec3{.55f, .62f, .85f} : pick < .7f ? Vec3{1, 1, 1} : pick < .93f ? Vec3{1.7f, 1.75f, 1.45f} : Vec3{4.6f, 2.7f, 1.95f};
            InstanceState st;
            st.tint_scale = hue * lum;
            g.add(Mat4::from_basis(cross(up, n), up, n, p + n * (.004f + lip)), st);
        };
        int n = int(perimeter() / pitch);
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < n; ++i) {
                Vec3 d, p = rim((i + .5f) / n, 0, &d);
                p.z = .006f - (j + .5f) * pitch;
                lay(p, -d, Z, seed.child("tessera", j).child(i));
            }
        // A safety line marks every step nosing.
        for (int k = 0; k < 4; ++k) {
            float r = .62f + .36f * k - .055f, z = -.31f - (shallow - .31f) * k / 4;
            int count = int(kHalfPi * r / pitch);
            for (int i = 0; i < count; ++i) {
                Vec3 d = radial(kHalfPi * (i + .5f) / count);
                lay(Vec3{-hx, -hy, z} + d * r, Z, d, seed.child("nosing", k).child(i));
            }
        }
        out.instances.push_back(std::move(g));
        // The grout bed stands just behind the glass.
        Mesh bed;
        bed.default_material = grout;
        bed.default_part = tile;
        patch(bed, 420, 1, [&](float u, float v) {
            Vec3 p = rim(u, .0035f);
            p.z = lerpf(.01f, .006f - 4 * pitch, v);
            return p;
        });
        geom_ops::append_mesh(hard, bed);
    }

    void surface() {
        Mesh m;
        m.name = "Water surface";
        m.default_material = clear;
        m.default_part = water;
        float breeze = .55f + 1.1f * env.wind_damage;
        Vec2 jet{hx * .55f, hy};
        patch(m, 340, 170, [&](float u, float v) {
            float x = lerpf(-hx - .004f, hx + .004f, u), y = lerpf(-hy - .004f, hy + .004f, v);
            Vec3 q = phase + Vec3{x, y, 0};
            float warp = 1.3f * gradient_noise(q * .7f);
            float swell = .0024f * std::sin(5.1f * x + 2.2f * y + warp) + .0017f * std::sin(-3.7f * x + 6.3f * y + 2 * warp);
            float chop = .0045f * gradient_noise(q * Vec3{4.6f, 6.2f, 1}) + .0021f * gradient_noise(q * Vec3{11, 14, 1});
            // Return fittings push fans of short waves out from the wall.
            float d = std::hypot(x - jet.x, y - jet.y);
            float fan = .0032f * std::exp(-.8f * d) * std::sin(21 * d + 2 * warp);
            return Vec3{x, y, level + breeze * (swell + chop) + fan};
        });
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void paving() {
        Frame f{hard, coping};
        // Travertine units butt to mitred corners and oversail the tile by an inch.
        auto edge = [&](Vec3 a, Vec3 b, Vec3 outward, Seed key) {
            float run = length(b - a);
            int n = int(std::lround(run / .61f));
            Vec3 u = normalize(b - a);
            for (int i = 0; i < n; ++i) {
                Rng r(key.child(i));
                float tint = r.range(-.75f, .75f), dz = r.range(-.0015f, .0015f), w = run / n;
                Mat4 xf = Mat4::from_basis(u, outward, cross(u, outward), a + u * (w * (i + .5f)));
                bool flip = cross(u, outward).z < 0;
                f.local(xf).box({0, .135f, (flip ? -1.f : 1.f) * (bead - .026f + dz)}, {w - .006f, .318f, .052f}, stone, .011f, tint);
            }
        };
        Seed k = seed.child("coping");
        edge({-hx, hy, 0}, {hx, hy, 0}, Y, k.child(0));
        edge({-hx, -hy, 0}, {hx, -hy, 0}, -Y, k.child(1));
        edge({-hx, -hy, 0}, {-hx, hy, 0}, -X, k.child(2));
        edge({hx, -hy, 0}, {hx, hy, 0}, X, k.child(3));
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f})
                f.box({sx * (hx + .147f), sy * (hy + .147f), bead - .026f}, {.288f, .288f, .052f}, stone, .011f, .3f * sx * sy);
        // Sealed movement joint between the shell and the deck.
        auto d = f.as(deck);
        float ex = hx + .305f, ey = hy + .305f;
        for (float s : {-1.f, 1.f}) {
            d.box({0, s * ey, -.03f}, {2 * ex + .05f, .05f, .115f}, sealant);
            d.box({s * ex, 0, -.03f}, {.05f, 2 * ey, .115f}, sealant);
        }
        // Slabs poured in bays, each with its own finish, wear and slight settlement.
        Mesh pour;
        pour.name = "Deck slabs";
        pour.default_material = broom;
        pour.default_part = deck;
        Vec3 base = lib.get(broom).reflectance.to_linear_srgb();
        auto bays = [&](Vec2 lo, Vec2 hi, Seed key) {
            int nx = std::max(1, int(std::lround((hi.x - lo.x) / 1.52f))), ny = std::max(1, int(std::lround((hi.y - lo.y) / 1.52f)));
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    Rng r(key.child(j).child(i));
                    float w = (hi.x - lo.x) / nx, h = (hi.y - lo.y) / ny, tone = 1 + r.range(-.075f, .075f);
                    float dz = r.range(-.0025f, .0025f), warm = r.range(-.03f, .03f);
                    Vec2 c{lo.x + (i + .5f) * w, lo.y + (j + .5f) * h};
                    Mesh s;
                    s.default_material = broom;
                    s.default_part = deck;
                    auto top = [&](float u, float v) {
                        // Tooled joints roll down over the last centimetre.
                        auto line = [](float t, float len) {
                            float k = t * 22;
                            return k < .5f ? 0.f : k > 21.5f ? 1.f : lerpf(.012f / len, 1 - .012f / len, (k - 1) / 20);
                        };
                        float a = line(u, w), b = line(v, h);
                        float e = std::min(std::min(a, 1 - a) * w, std::min(b, 1 - b) * h);
                        return Vec3{c.x + (a - .5f) * (w - .005f), c.y + (b - .5f) * (h - .005f), slab + dz - .011f * (e < .004f)};
                    };
                    patch(s, 22, 22, top);
                    for (int side = 0; side < 4; ++side)
                        patch(s, 22, 1, [&](float u, float v) {
                            Vec3 p = side == 0 ? top(u, 0) : side == 1 ? top(1, u) : side == 2 ? top(1 - u, 1) : top(0, 1 - u);
                            p.z = lerpf(p.z, -.13f, v);
                            return p; }, true);
                    for (Vec3 p : s.positions) {
                        float cloud = fbm(phase + p * .8f, 4), sweep = gradient_noise(p * Vec3{2.2f, 190, 1});
                        float out_edge = std::max(std::abs(p.x) - hx, std::abs(p.y) - hy);
                        float splash = smoothstep(.95f, .3f, out_edge + .55f * fbm(phase + p * 1.9f, 3)) * smoothstep(-.1f, .24f, fbm(phase + p * .7f + Vec3(3), 2));
                        float drip = smoothstep(.75f, .1f, length(Vec2{p.x - ladder().x, p.y - ladder().y + .45f}) + .3f * cloud);
                        float mildew = wear * smoothstep(.08f, .45f, cloud) * smoothstep(1.2f, 2.6f, out_edge);
                        Vec3 rgb = base * tone * (1 + .24f * cloud + .07f * sweep) * Vec3{1 + warm, 1, 1 - warm};
                        rgb = lerp(rgb, rgb * Vec3{.66f, .67f, .62f}, .5f * mildew);
                        rgb *= 1 - .4f * saturate(.55f * splash + drip) * (.6f + .4f * env.moisture);
                        s.vertex_albedo.push_back({rgb, 1.1f * luminance(rgb)});
                    }
                    geom_ops::append_mesh(pour, s);
                }
        };
        float jx = hx + .33f, jy = hy + .33f;
        Seed q = seed.child("bay");
        bays({-west, jy}, {east, north}, q.child(0));
        bays({-west, -south}, {east, -jy}, q.child(1));
        bays({-west, -jy}, {-jx, jy}, q.child(2));
        bays({jx, -jy}, {east, jy}, q.child(3));
        out.meshes.push_back(std::move(pour));
    }

    Vec2 ladder() const { return {hx - 1.35f, -hy}; }

    void fittings() {
        Frame f{hard, steel};
        Vec2 at_wall = ladder();
        auto l = f.local(at(at_wall.x, at_wall.y, 0));
        for (float s : {-1.f, 1.f}) {
            float x = s * .25f;
            // Grab rails loop over the coping and return down the wall.
            l.tube({{x, -.52f, -.05f}, {x, -.52f, .42f}, {x, -.47f, .68f}, {x, -.3f, .79f}, {x, -.08f, .74f}, {x, .055f, .56f},
                    {x, .095f, .25f}, {x, .1f, -.2f}, {x, .1f, -.85f}, {x, .1f, -1.24f}}, .0215f, chrome, 18, 6);
            l.rod({x, -.52f, slab - .002f}, {x, -.52f, slab + .022f}, .052f, chrome, 28, .034f);
            l.rod({x, .1f, -1.2f}, {x, .012f, -1.2f}, .024f, white, 18);
            l.rod({x, .02f, -1.2f}, {x, .0f, -1.2f}, .038f, white, 18);
        }
        for (int i = 0; i < 4; ++i) {
            float z = -.27f - .27f * i;
            l.box({0, .115f, z}, {.5f, .085f, .024f}, chrome, .006f);
            for (int j = -4; j <= 4; ++j) l.box({j * .049f, .115f, z + .0135f}, {.012f, .07f, .004f}, white, .001f);
        }
        // Main drains, returns, underwater light and a skimmer throat with its deck lid.
        for (float y : {-.45f, .45f}) {
            float x = hx * .72f, z = floor(x);
            f.rod({x, y, z - .01f}, {x, y, z + .022f}, .125f, white, 36, .1f);
            for (int j = -3; j <= 3; ++j) f.box({x + j * .026f, y, z + .0225f}, {.009f, .15f, .004f}, mat_id(B::DarkInterior));
        }
        for (float x : {-.55f * hx, .55f * hx}) {
            f.rod({x, hy + .004f, -.52f}, {x, hy - .018f, -.52f}, .041f, white, 28, .033f);
            f.rod({x, hy - .016f, -.52f}, {x, hy - .0195f, -.52f}, .014f, mat_id(B::DarkInterior), 18);
        }
        f.rod({hx + .004f, 0, -.72f}, {hx - .034f, 0, -.72f}, .148f, chrome, 44, .132f);
        f.rod({hx - .03f, 0, -.72f}, {hx - .041f, 0, -.72f}, .112f, white, 40, .09f);
        float sx = -.18f * hx;
        f.box({sx, -hy + .003f, -.1f}, {.33f, .012f, .165f}, white, .003f);
        f.box({sx, -hy + .008f, -.105f}, {.27f, .008f, .115f}, mat_id(B::DarkInterior));
        f.rod({sx, -hy - .58f, slab - .01f}, {sx, -hy - .58f, slab + .006f}, .127f, white, 44, .124f);
        for (float s : {-1.f, 1.f}) f.rod({sx + s * .07f, -hy - .58f, slab + .005f}, {sx + s * .07f, -hy - .58f, slab + .0072f}, .011f, sealant, 14);
        // Leaf skimmer left lying along the lawn side.
        Vec3 butt{-.28f * hx, hy + 1.02f, slab + .017f}, neck{-.28f * hx - 2.3f, hy + 1.3f, slab + .017f};
        Vec3 along = normalize(neck - butt), across = cross(Z, along);
        f.rod(butt, lerp(butt, neck, .52f), .0165f, enamel, 18);
        f.rod(lerp(butt, neck, .5f), neck, .0135f, chrome, 18);
        f.rod(butt - along * .16f, butt + along * .01f, .0195f, sealant, 18);
        std::vector<Vec3> hoop;
        for (int i = 0; i <= 14; ++i) {
            float a = kTwoPi * i / 14;
            hoop.push_back(neck + along * (.2f - .2f * std::cos(a)) + across * (.21f * std::sin(a)) - Z * .002f);
        }
        f.tube(hoop, .0085f, enamel, 10, 4);
        for (int i = -9; i <= 9; ++i) {
            float t = i * .021f, w = .19f * std::sqrt(std::max(0.f, 1 - square(t / .205f)));
            f.rod(neck + along * (.2f - w) + across * t - Z * .009f, neck + along * (.2f + w) + across * t - Z * .009f, .0011f, white, 4);
            t = i * .02f;
            w = .2f * std::sqrt(std::max(0.f, 1 - square(t / .195f)));
            f.rod(neck + along * (.2f + t) - across * w - Z * .009f, neck + along * (.2f + t) + across * w - Z * .009f, .0011f, white, 4);
        }
        // Slot drain along the back of the patio.
        float gy = -south + .34f;
        f.box({0, gy, slab - .003f}, {2 * hx, .062f, .012f}, bronze, .001f);
        for (int i = 0; i < int(2 * hx / .04f); ++i) f.box({-hx + (i + .5f) * .04f, gy, slab + .0032f}, {.013f, .045f, .002f}, mat_id(B::DarkInterior));
    }

    // Quilted pad: the skin is pulled in along the tufting seams and piped edges.
    void pad(Frame f, Vec3 size, int rolls, M mat, float tint) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = cloth;
        Vec3 h = size * .5f;
        for (float s : {-1.f, 1.f})
            patch(m, 16 * rolls, 20, [&](float u, float v) {
                float x = 2 * u - 1, y = 2 * v - 1;
                float seam = std::pow(std::abs(std::sin(kPi * u * rolls)), .45f);
                float round = std::pow(std::max(0.f, 1 - std::pow(std::abs(x), 14.f)), .5f) * std::pow(std::max(0.f, 1 - std::pow(std::abs(y), 9.f)), .5f);
                float pucker = .004f * gradient_noise({u * 40, v * 13, s * 3}) * round;
                return Vec3{h.x * x, h.y * y, s * h.z * round * (.72f + .28f * seam) + pucker};
            }, s < 0);
        geom_ops::compute_normals(m);
        f.add(m, tint);
    }

    void lounger(Frame f, Timber t, Seed key, bool draped) {
        Finish wood{{.285f, .158f, .076f}, {.25f, .218f, .176f}, .55f, .42f, .15f + .55f * wear, teak};
        constexpr float len = 1.98f, wide = .68f, seat = .31f, pivot = -.26f;
        auto bar = [&](Vec3 a, Vec3 b, float w, float h, Seed k) {
            Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .95f ? X : Z, u));
            t.plank(f.xf * Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f), {length(b - a), w, h}, chaise, wood, k, 10, 3, .004f);
        };
        // Local +Y points to the foot, toward the pool.
        for (float s : {-1.f, 1.f}) {
            float x = s * (wide / 2 - .018f);
            bar({x, -len / 2, seat - .04f}, {x, len / 2, seat - .04f}, .036f, .078f, key.child("rail", s > 0));
            for (float y : {-len / 2 + .22f, len / 2 - .13f}) bar({x * .93f, y, 0}, {x * .93f, y, seat - .02f}, .052f, .052f, key.child("leg", int(8 * y + 40 + s)));
        }
        bar({-wide / 2 + .04f, len / 2 - .02f, seat - .04f}, {wide / 2 - .04f, len / 2 - .02f, seat - .04f}, .036f, .078f, key.child("foot"));
        bar({-wide / 2 + .04f, -len / 2 + .02f, seat - .04f}, {wide / 2 - .04f, -len / 2 + .02f, seat - .04f}, .036f, .078f, key.child("head"));
        for (int i = 0; i < 17; ++i) {
            float y = pivot + .05f + i * .0715f;
            if (y > len / 2 - .05f) break;
            bar({-wide / 2 + .03f, y, seat + .004f}, {wide / 2 - .03f, y, seat + .004f}, .056f, .018f, key.child("slat", i));
        }
        float tilt = draped ? deg_to_rad(28) : deg_to_rad(41);
        auto raise = f.local(at(0, pivot, seat) * Mat4::rotation_x(-tilt));
        for (int i = 0; i < 10; ++i) {
            Mat4 xf = raise.xf * at(0, -.05f - i * .0715f, .004f);
            t.plank(xf, {wide - .1f, .056f, .018f}, chaise, wood, key.child("back", i), 8, 3, .003f);
        }
        for (float s : {-1.f, 1.f}) t.plank(raise.xf * at(s * .22f, -.38f, -.024f) * Mat4::rotation_z(kHalfPi), {.74f, .034f, .034f}, chaise, wood, key.child("stile", s > 0), 8, 2, .003f);
        Vec3 prop = raise.xf.transform_point({0, -.5f, -.04f});
        prop = f.xf.inverse_affine().transform_point(prop);
        for (float s : {-1.f, 1.f}) bar({s * .2f, prop.y, prop.z}, {s * .2f, prop.y - .12f, seat - .06f}, .026f, .026f, key.child("prop", s > 0));
        for (float s : {-1.f, 1.f}) {
            f.rod({s * (wide / 2 - .055f), -len / 2 + .22f, .062f}, {s * (wide / 2 + .008f), -len / 2 + .22f, .062f}, .061f, bronze, 24);
        }
        pad(f.local(at(0, pivot + .615f, seat + .05f) * Mat4::rotation_z(kHalfPi)), {1.215f, .635f, .078f}, 5, canvas, -.08f);
        pad(raise.local(at(0, -.365f, .052f) * Mat4::rotation_z(kHalfPi)), {.74f, .635f, .076f}, 3, canvas, .06f);
        if (draped) {
            // Towel thrown over the foot, hanging on one side.
            Mesh m;
            m.default_material = towel;
            m.default_part = cloth;
            Vec3 off = phase * .3f;
            for (float s : {-1.f, 1.f})
                patch(m, 60, 40, [&](float u, float v) {
                    float x = lerpf(-.36f, .62f, u), y = lerpf(.24f, .87f, v) + .05f * x, drop = std::max(0.f, x - .345f);
                    float crease = .012f * fbm(off + Vec3{x * 3, y * 6, 0}, 3) + .006f * std::sin(y * 31 + 4 * x) * smoothstep(.2f, .5f, x);
                    return Vec3{std::min(x, .345f + .03f * std::sin(std::min(1.f, drop * 9)) + .25f * std::abs(crease)), y,
                                seat + .1f + std::abs(crease) - drop + .0025f * s};
                }, s < 0);
            geom_ops::compute_normals(m);
            for (size_t i = 0; i < m.indices.size(); i += 3) {
                float y = (m.positions[m.indices[i]].y + m.positions[m.indices[i + 1]].y + m.positions[m.indices[i + 2]].y) / 3;
                m.face_materials.push_back(std::fmod(y * 11 + 20, 1.f) < .42f ? canvas : towel);
            }
            f.add(m);
        } else {
            // Rolled towel left on the head cushion.
            raise.as(cloth).rod({-.23f, -.62f, .125f}, {.23f, -.62f, .125f}, .058f, towel, 26);
            for (float s : {-1.f, 1.f})
                for (int k = 1; k < 4; ++k) raise.as(cloth).rod({s * .2295f, -.62f, .125f}, {s * (.231f + .001f * k), -.62f, .125f}, .058f - .014f * k, k % 2 ? canvas : towel, 22);
        }
    }

    void patio() {
        Mesh timber;
        timber.name = "Teak furniture";
        Timber t{timber};
        Frame f{hard, chaise};
        float y = -hy - 1.92f;
        lounger(f.local(at(-1.35f, y, slab) * Mat4::rotation_z(.1f)), t, seed.child("lounger", 0), false);
        lounger(f.local(at(.72f, y + .06f, slab) * Mat4::rotation_z(-.07f)), t, seed.child("lounger", 1), true);
        // Side table with two tumblers and a paperback.
        Finish wood{{.285f, .158f, .076f}, {.25f, .218f, .176f}, .55f, .42f, .15f + .55f * wear, teak};
        auto s = f.shift(-.32f, y - .38f, slab);
        for (int i = -3; i <= 3; ++i) t.plank(s.xf * at(0, i * .066f, .43f), {.46f, .06f, .02f}, chaise, wood, seed.child("table", i + 3), 8, 3, .003f);
        for (float a : {-1.f, 1.f}) {
            for (float b : {-1.f, 1.f}) t.plank(s.xf * at(a * .19f, b * .18f, .21f) * Mat4::from_basis(Z, X, Y, {}), {.42f, .04f, .04f}, chaise, wood, seed.child("tleg", int(a + 2 * b + 3)), 6, 2, .003f);
            t.plank(s.xf * at(a * .19f, 0, .395f) * Mat4::rotation_z(kHalfPi), {.4f, .03f, .05f}, chaise, wood, seed.child("apron", a > 0), 6, 2, .003f);
        }
        for (float a : {-1.f, 1.f}) {
            auto g = s.shift(.06f * a + .06f, .09f * a, .441f);
            g.add(geom_ops::make_cylinder(.031f, .037f, .122f, 28, 1, mat_id(B::ArchitecturalGlass), chaise, false));
            g.rod({0, 0, 0}, {0, 0, .006f}, .031f, white, 24);
        }
        s.as(cloth).local(at(-.12f, -.02f, .452f) * Mat4::rotation_z(.4f)).box({}, {.125f, .19f, .021f}, canvas, .002f);
        s.as(cloth).local(at(-.12f, -.02f, .4635f) * Mat4::rotation_z(.4f)).box({}, {.127f, .192f, .0022f}, towel, .0005f);
        out.meshes.push_back(std::move(timber));

        // Stoneware planters with fountain grass anchor the patio corners.
        InstanceGroup plume;
        plume.prototype_index = tuft(out, seed.child("fountain"), grass, 330, .15f, {.42f, .8f}, 1.05f, saturate(.16f + .7f * dormancy(env)), true);
        for (float a : {-1.f, 1.f}) {
            float px = a * (hx + .72f), py = -south + .72f;
            auto p = f.as(planter).shift(px, py, slab);
            constexpr float w0 = .19f, w1 = .255f, h = .5f;
            Mesh m;
            m.default_material = glazed;
            m.default_part = planter;
            for (int k = 0; k < 4; ++k) {
                Mat4 q = Mat4::rotation_z(k * kHalfPi);
                patch(m, 10, 8, [&](float u, float v) {
                    float w = lerpf(w0, w1, v) + .008f * std::sin(kPi * v);
                    return q.transform_point({w, (2 * u - 1) * w, v * h}); });
                patch(m, 10, 1, [&](float u, float v) { float w = w1 - .032f * v; return q.transform_point({w, (2 * u - 1) * w, h}); });
                patch(m, 10, 2, [&](float u, float v) { float w = w1 - .032f - .01f * v; return q.transform_point({w, (2 * u - 1) * w, h - .1f * v}); });
            }
            p.add(m);
            p.box({0, 0, h - .06f}, {2 * w1 - .08f, 2 * w1 - .08f, .03f}, mat_id(B::DampSoil), .004f);
            plume.add(p.xf * at(0, 0, h - .05f) * Mat4::rotation_z(a), {});
            plume.add(p.xf * at(.05f, -.04f, h - .05f) * Mat4::rotation_z(a + 2) * Mat4::scale(.8f), {});
        }
        out.instances.push_back(std::move(plume));
    }

    void leaves() {
        Prototype p;
        p.name = "Dry leaf";
        leaf(p.meshes.emplace_back(), at(-.032f, 0, .004f), .064f, [](float t) { return .32f * std::sin(kPi * std::pow(t, .8f)) + .01f; }, -.12f, .22f,
             mat_id(B::PonderosaNeedleDry), litter, 0, 6);
        geom_ops::compute_normals(p.meshes[0]);
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        int count = 16 + int(120 * smoothstep(.6f, .78f, env.season));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("leaf", i));
            float x = r.range(-east + .2f, east - .2f), y = r.range(-south + .2f, north - .2f), spin = r.uniform() * kTwoPi;
            float size = r.range(.6f, 1.15f), tone = r.range(.4f, .95f), warm = r.range(.6f, 1.05f);
            bool afloat = std::abs(x) < hx && std::abs(y) < hy;
            if (afloat) x = lerpf(x, hx * .96f, .55f); // the surface drift gathers them by the skimmer side
            float z = afloat ? level + .003f : (std::abs(x) < hx + .3f && std::abs(y) < hy + .3f ? bead : slab) + .002f;
            InstanceState st;
            st.tint_scale = Vec3{1, warm, .8f} * tone;
            g.add(at(x, y, z) * Mat4::rotation_z(spin) * Mat4::scale({size, size, afloat ? .35f * size : size}), st);
        }
        out.instances.push_back(std::move(g));
    }

    void ground() {
        CutoutVolume pad;
        pad.center = {0, .5f * (north - south), 0};
        pad.half_extents = {east + .8f, .5f * (north + south) + .8f, 1};
        pad.blend_width = 2.4f;
        out.cutouts.push_back(pad);
        CutoutVolume dig;
        dig.kind = CutoutVolume::Kind::ChannelTrough;
        dig.half_extents = {hx + .12f, hy + .12f, 2};
        dig.target_z = -deep - .35f;
        dig.blend_width = .17f;
        dig.surface_material = mat_id(B::DampSoil);
        out.cutouts.push_back(dig);
        auto& h = out.terrain_hint;
        yard(h, 32);
        h.preferred_target_z = .5f;
        h.preferred_camera_dist = 10;
        lawn(out, seed.child("lawn"), grass, env, {0, 2.5f}, {east + 7, 16}, 18,
             [&](float x, float y) { return !(std::abs(x) < east + .06f && y > -south - .06f && y < north + .06f); },
             [](float, float) { return 0.f; });
        // Untrimmed blades lap over the slab edge.
        InstanceGroup fringe;
        fringe.prototype_index = tuft(out, seed.child("fringe"), grass, 60, .05f, {.05f, .13f}, 1.1f, .14f, false);
        float w = 2 * east, l = north + south, ring = 2 * (w + l);
        for (int i = 0; i < int(ring * 13); ++i) {
            Rng r(seed.child("edge", i));
            float s = r.uniform() * ring, off = r.range(.02f, .1f), spin = r.uniform() * kTwoPi, size = r.range(.5f, 1.1f);
            Vec2 p = s < w ? Vec2{s - east, north + off} : s < 2 * w ? Vec2{s - w - east, -south - off}
                     : s < 2 * w + l ? Vec2{east + off, s - 2 * w - south} : Vec2{-east - off, s - 2 * w - l - south};
            fringe.add(at(p.x, p.y, 0) * Mat4::rotation_z(spin) * Mat4::scale(size), {});
        }
        out.instances.push_back(std::move(fringe));
    }

    void build() {
        basin();
        mosaic();
        surface();
        paving();
        fittings();
        patio();
        hard.name = "Coping and fittings";
        out.meshes.push_back(std::move(hard));
        out.bounds = geom_ops::compute_asset_bounds(out);
        leaves();
        ground();
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * .16f;
                a.drip_factor *= .25f;
            }
        }
        double area = 4. * hx * hy, walls = 4. * (hx + hy) * .5 * (shallow + deep);
        double paved = 2. * east * (north + south) - area;
        out.estimated_mass_kg = area * .5 * (shallow + deep) * 998 + (area + walls) * .2 * 2350 + paved * .11 * 2300 + 160;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "inground_swimming_pool";
    out.category = "structure.recreation";
    out.meshes.reserve(8);
    Pool{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("inground_swimming_pool", "structure.recreation",
                    "Plastered inground pool with mosaic waterline, corner steps, ladder, coping deck and teak loungers",
                    generate_asset)
