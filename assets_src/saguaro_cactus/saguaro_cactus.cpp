#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

void vertex(Mesh& m, Vec3 p, Vec2 uv, float tint) {
    m.positions.push_back(p);
    m.uvs.push_back(uv);
    SurfaceAttrs a;
    a.color_jitter = tint;
    m.attrs.push_back(a);
}

struct Ring {
    Vec3 p;
    float r;
};

struct Frame {
    Vec3 p, x, y;
    float r, s;
    Vec3 dir(float a) const { return x * std::cos(a) + y * std::sin(a); }
};

struct Skin {
    float r;
    Vec4 color;
    float ao = 1;
};

// Sweep a wrapped ring along a Catmull-Rom axis with a parallel-transported
// frame. The callback shapes and dyes each vertex, so relief follows the grain.
template <class F>
std::vector<Frame> sheathe(Mesh& m, std::span<const Ring> path, int sides, int steps, F surface) {
    std::vector<Frame> frames;
    int spans = int(path.size()) - 1;
    uint32_t base = m.positions.size();
    for (int j = 0; j <= spans * steps; ++j) {
        int k = std::min(j / steps, spans - 1);
        float u = float(j - k * steps) / steps;
        auto at = [&](int i) { return path[std::clamp(i, 0, spans)]; };
        Vec3 a = at(k - 1).p, b = at(k).p, c = at(k + 1).p, d = at(k + 2).p;
        Vec3 p = (b * 2 + (c - a) * u + (a * 2 - b * 5 + c * 4 - d) * (u * u) +
                  (b * 3 - a - c * 3 + d) * (u * u * u)) *
                 .5f;
        Vec3 axis =
            normalize((c - a) + (a * 2 - b * 5 + c * 4 - d) * (2 * u) + (b * 3 - a - c * 3 + d) * (3 * u * u));
        Frame f{p, Basis::from_normal(axis).tangent, {}, lerpf(at(k).r, at(k + 1).r, u), 0};
        if (!frames.empty()) {
            const Frame& last = frames.back();
            f.s = last.s + length(p - last.p);
            f.x = normalize(last.x - axis * dot(last.x, axis));
        }
        f.y = cross(axis, f.x);
        for (int i = 0; i < sides; ++i) {
            float angle = kTwoPi * i / sides;
            Vec3 n = f.dir(angle);
            Skin q = surface(angle, f, n);
            m.positions.push_back(p + n * q.r);
            m.vertex_albedo.push_back(q.color);
            SurfaceAttrs attr;
            attr.ao = q.ao;
            m.attrs.push_back(attr);
        }
        frames.push_back(f);
    }
    uint32_t n = sides;
    for (uint32_t j = 0; j + 1 < frames.size(); ++j)
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t a = base + j * n + i, b = base + j * n + (i + 1) % n;
            m.indices.insert(m.indices.end(), {a, b, b + n, a, b + n, a + n});
        }
    uint32_t tip = m.positions.size(), rim = tip - n;
    m.positions.push_back(frames.back().p);
    m.vertex_albedo.push_back(m.vertex_albedo.back());
    m.attrs.emplace_back();
    for (uint32_t i = 0; i < n; ++i)
        m.indices.insert(m.indices.end(), {rim + i, rim + (i + 1) % n, tip});
    return frames;
}

struct Plot {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float mound_radius = 1, mound_height = .06f;

    Plot(AssetGeometry& out, Seed seed, const EnvState& env) : out(out), seed(seed), env(env) {}

    MaterialId dye(B base, const char* name, Vec3 color, float nir, float rough, float scale) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
        m.roughness = rough;
        m.bump_scale = scale;
        // Arid lag stays free of the moss film grown on damp granite.
        if (base == B::SierraGranite)
            m.micro_detail = MicroDetailType::SoilGravel;
        m.weathering_tint = color * .55f;
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Wind-trapped silt and litter raise a low hummock that feathers into grade.
    float swell(Vec3 p) const {
        Vec3 flat{p.x, p.y, 0};
        float d = length(flat);
        Vec3 offset = Rng(seed.child("hummock")).unit_sphere() * 23;
        float edge = mound_radius * (1 + .34f * gradient_noise(normalize(flat + Vec3{1e-5f, 0, 0}) * 1.7f + offset));
        float t = d / edge;
        if (t >= 1)
            return 0;
        float fade = 1 - t * t;
        float rise = (std::exp(-2.7f * t * t) - std::exp(-2.7f)) / (1 - std::exp(-2.7f));
        return mound_height * rise + fade * (.017f * fbm(flat * 5.3f + offset, 4) + .004f * gradient_noise(flat * 47));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground")) +
              swell(p);
        return p;
    }

    Vec3 grade() const {
        return normalize(cross(ground({9, 0, 0}) - ground({-9, 0, 0}), ground({0, 9, 0}) - ground({0, -9, 0})));
    }

    void hummock(MaterialId mat, PartId part) {
        constexpr int rings = 72, sides = 220;
        Mesh m;
        m.name = "Hummock";
        m.default_material = mat;
        m.default_part = part;
        vertex(m, ground({}), {}, 0);
        for (int j = 1; j <= rings; ++j)
            for (int i = 0; i < sides; ++i) {
                float t = float(j) / rings;
                Vec3 p = ground(radial(kTwoPi * i / sides) * (t * 1.32f * mound_radius));
                p.z -= .018f * smoothstep(.02f, 0, swell(p));
                vertex(m, p, {p.x, p.y}, .8f * fbm(p * 3.1f, 3));
                uint32_t v = 1 + (j - 1) * sides + i, w = 1 + (j - 1) * sides + (i + 1) % sides;
                if (j == 1)
                    m.indices.insert(m.indices.end(), {0, v, w});
                else
                    m.indices.insert(m.indices.end(), {v - sides, v, w, v - sides, w, w - sides});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    Mesh stone(Seed key, Vec3 radii, int level, Vec3 color, MaterialId mat, PartId part) const {
        RockOptions o;
        o.subdivisions = level;
        o.fracture_planes = 14;
        o.fracture_strength = .46f;
        o.ridge_strength = .13f;
        o.micro_roughness = .035f;
        o.material = mat;
        o.part = part;
        Mesh m = geom_ops::make_displaced_rock(key, radii, o);
        for (Vec3 p : m.positions) {
            float band = fbm(p * (3.f / max_component(radii)), 4);
            float speck = gradient_noise(p * (31.f / max_component(radii)));
            Vec3 c = color * (1 + .46f * band + .19f * speck);
            m.vertex_albedo.emplace_back(c, 1.21f * c.x);
        }
        return m;
    }

    // Size follows a power law, as in a wind-deflated lag.
    void gravel(int count, float radius, float coarse, std::span<const Vec3> colors, MaterialId mat, PartId part) {
        Vec3 normal = grade();
        for (size_t k = 0; k < colors.size() * 2; ++k) {
            Seed key = seed.child("lag", k);
            Prototype p;
            p.name = "Gravel lag";
            p.meshes.push_back(stone(key, {1, .77f, .56f}, k < colors.size() ? 2 : 1, colors[k % colors.size()], mat, part));
            auto id = prototype(std::move(p));
            for (int j = 0; j < count / int(colors.size() * 2); ++j) {
                Rng r(key.child("chip", j));
                float a = r.uniform() * kTwoPi;
                float t = std::sqrt(r.uniform());
                float fine = r.uniform();
                float size = .0035f + coarse * std::pow(fine, 6.f);
                Vec3 q = ground(radial(a) * (radius * t));
                if (r.uniform() < smoothstep(.22f, 1, t))
                    continue;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.62f, 1.17f));
                Vec3 tilt = r.unit_sphere() * .24f;
                float roll = r.uniform() * kTwoPi;
                out.instances[id].add(orient(q + normal * (size * .12f), normal + tilt, roll, size), st);
            }
        }
    }

    void boulder(Seed key, Vec3 at, float size, Vec3 color, MaterialId mat, PartId part) {
        Rng r(key);
        float y = r.range(.58f, .88f);
        float z = r.range(.42f, .68f);
        Mesh m = stone(key, Vec3{1, y, z} * size, 4, color, mat, part);
        Vec3 tilt = r.unit_sphere() * .28f;
        float roll = r.uniform() * kTwoPi;
        Mesh placed;
        geom_ops::append_mesh(placed, m, orient(ground(at) - up * (.16f * size), up + tilt, roll, 1));
        placed.vertex_albedo = std::move(m.vertex_albedo);
        placed.face_materials.clear();
        placed.face_parts.clear();
        placed.default_material = mat;
        placed.default_part = part;
        out.meshes.push_back(std::move(placed));
    }

    void bunchgrass(int count, float inner, float outer, float tall, MaterialId mat, PartId part) {
        auto straw = strands("Dry bunchgrass", mat, part);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("tussock", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            Vec3 base = radial(a) * r.range(inner, outer);
            float size = tall * r.range(.42f, 1.f) * (1 - .8f * env.burn_severity);
            int blades = r.range_int(24, 85);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("culm", j));
                Vec3 d = radial(b.uniform() * kTwoPi);
                float t = b.uniform();
                float rise = size * b.range(.45f, 1.12f);
                float lean = size * t * b.range(.35f, .95f);
                Vec3 p = ground(base + d * (t * size * .19f)) - up * .01f;
                Vec3 drift = d * lean + Vec3{.12f, .05f, 0} * size;
                straw.add_strand({p, p + up * (rise * .46f) + drift * .16f, p + up * (rise * .81f) + drift * .55f,
                                  p + up * (rise * (1 - .4f * t)) + drift},
                                 {.0011f, .0010f, .0007f, .0001f}, b.range(-.9f, .5f));
            }
        }
        out.curves.push_back(std::move(straw));
    }

    void finish(float ao_radius) {
        AttrBakeOptions bake;
        bake.ao_radius = ao_radius;
        bake.compute_curvature = false;
        geom_ops::populate_surface_attrs(out, bake);
        // Prototype heights are local, so they must not pick up ground damp.
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs)
                    a.height_above_ground = 1;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

struct Saguaro : Plot {
    static constexpr int variants = 6; // Three grey, three amber areoles
    PartId trunk = out.register_part("Ribbed main stem", "cactus.stem");
    PartId limb = out.register_part("Upturned arms", "cactus.arm");
    PartId cork = out.register_part("Woody basal callus", "cactus.bark");
    PartId spine = out.register_part("Spine clusters", "cactus.spine");
    PartId flower = out.register_part("Crown flowers", "cactus.flower");
    PartId fruit = out.register_part("Split red fruit", "cactus.fruit");
    PartId bursage = out.register_part("Triangle-leaf bursage", "vegetation.shrub");
    PartId soil = out.register_part("Alluvial soil", "ground.soil");
    PartId litter = out.register_part("Shed spines and ribs", "ground.litter");
    PartId lag = out.register_part("Bajada gravel", "ground.rock");
    PartId grass = out.register_part("Dry annual grass", "ground.grass");
    MaterialId skin, callus, amber, grey, felt, petal, pollen, rind, pulp, sage, cane, rock;
    float height, girth, turgor;
    int arm_count; // Negative draws from the seed

    struct Axis {
        std::vector<Ring> path;
        int ribs;
        float phase, reach;
        bool arm;
        Seed key;
    };

    Saguaro(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : Plot(out, seed, env) {
        Rng r(seed.child("habit"));
        float tall = r.range(8.f, 9.1f) * (.63f + .53f * env.age);
        height = clampf(params.get_float("height", tall), 1.5f, 14);
        float stout = r.range(.235f, .262f) * std::pow(height / 8.3f, .42f);
        girth = clampf(params.get_float("radius", stout), .08f, .5f);
        turgor = saturate(params.get_float("turgor", .3f + .85f * env.moisture));
        auto tissue = [&](const char* name, Vec3 color, float nir, float rough, float coat) {
            auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.micro_detail = MicroDetailType::SoilGravel;
            m.bump_strength = .025f;
            m.bump_scale = 60;
            m.roughness = rough;
            m.coat_weight = coat;
            m.coat_roughness = .36f;
            m.ior = 1.43f;
            m.weathering_tint = color * .72f;
            m.moisture_darkening = .12f;
            m.density_kg_m3 = 930;
            m.specific_heat_j_kgk = 3700;
            m.combustibility = .08f;
            return out.custom_materials.register_material(m);
        };
        skin = tissue("Waxy saguaro cuticle", {.083f, .112f, .053f}, .47f, .56f, .16f);
        rind = tissue("Saguaro fruit rind", {.125f, .072f, .04f}, .43f, .58f, .1f);
        pulp = tissue("Saguaro fruit pulp", {.19f, .008f, .014f}, .45f, .4f, .3f);
        felt = tissue("Areole felt", {.15f, .125f, .095f}, .3f, .96f, 0);
        callus = dye(B::PonderosaBarkOuter, "Corky saguaro callus", {.165f, .126f, .091f}, .265f, .93f, 60);
        amber = dye(B::DryGrass, "Young saguaro spine", {.36f, .235f, .12f}, .5f, .5f, 200);
        grey = dye(B::DryGrass, "Weathered saguaro spine", {.265f, .243f, .215f}, .38f, .7f, 200);
        petal = dye(B::LiveGrass, "Saguaro petal", {.72f, .71f, .62f}, .8f, .5f, 60);
        pollen = dye(B::DryGrass, "Saguaro stamen", {.62f, .47f, .14f}, .7f, .7f, 60);
        sage = dye(B::LiveGrass, "Bursage leaf", {.15f, .163f, .105f}, .42f, .8f, 200);
        cane = dye(B::WeatheredTimber, "Bursage cane", {.225f, .19f, .152f}, .32f, .85f, 200);
        rock = dye(B::SierraGranite, "Bajada rock", {.16f, .115f, .083f}, .2f, .88f, 40);
        arm_count = int(params.get_float("arms", -1));
        mound_radius = 1.35f;
        mound_height = .07f;
        auto& h = out.terrain_hint;
        h.slope_deg = 2;
        h.relief_amplitude = 0;
        h.grass_density = .16f;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 3.4f;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 2.3f * height;
    }

    // Pleats fold and unfold like an accordion as the tissue stores water.
    float pleat(float a, const Axis& x, float s) const {
        float turn = x.ribs * (a - rib_phase(x, s)) / kTwoPi;
        float t = 2 * std::abs(turn - std::round(turn)); // 0 on a crest, 1 in a furrow
        float depth = lerpf(.31f, .17f, turgor) * (x.arm ? 1.08f : 1);
        return 1 - depth * std::pow(t, 1.45f);
    }

    static float rib_phase(const Axis& x, float s) {
        return x.phase + .16f * std::sin(.55f * s + 5 * x.phase) + .05f * std::sin(1.9f * s);
    }

    void areole(Seed key, bool young) {
        Prototype p;
        p.name = young ? "Amber areole" : "Grey areole";
        auto needles = strands("Saguaro spines", young ? amber : grey, spine);
        Rng r(key);
        int centrals = r.range_int(3, 5);
        float turn = r.uniform() * kTwoPi;
        // Local +X points toward the crown and local +Z out from the rib.
        for (int i = 0; i < centrals; ++i) {
            Vec3 d = radial(turn + golden * i) * r.range(.35f, 1.05f) + up * r.range(.65f, 1.1f);
            d.x -= .45f;
            float len = r.range(.026f, .061f) * (young ? 1.08f : .82f);
            d = normalize(d) * len;
            Vec3 bow = Vec3{-1, 0, 0} * (len * r.range(0, .1f));
            needles.add_strand({d * .04f, d * .55f + bow * .4f, d + bow}, {.00115f, .0009f, .00012f}, r.range(-.8f, .5f));
        }
        int radials = r.range_int(13, 18);
        for (int i = 0; i < radials; ++i) {
            float a = kTwoPi * i / radials + r.range(-.15f, .15f);
            Vec3 d = normalize(radial(a) + up * r.range(.12f, .62f)) * r.range(.011f, .026f);
            needles.add_strand({d * .06f, d}, {.0007f, .0001f}, r.range(-.9f, .8f));
        }
        for (int i = 0; i < 16; ++i) {
            Vec3 d = normalize(r.unit_sphere() + up) * r.range(.003f, .0062f);
            needles.add_strand({d * .2f, d}, {.0011f, .0005f}, -.9f);
        }
        p.curves.push_back(std::move(needles));
        Mesh pad = geom_ops::make_displaced_rock(key.child("felt"), {.0062f, .0047f, .003f},
                                                 {.subdivisions = 1, .fracture_planes = 0, .material = felt, .part = spine});
        p.meshes.push_back(std::move(pad));
        prototype(std::move(p));
    }

    static void ovoid(Mesh& m, Vec3 p, Vec3 axis, float len, float width, float tint) {
        constexpr uint32_t sides = 16, rings = 10;
        Basis f = Basis::from_normal(axis);
        uint32_t base = m.positions.size();
        for (uint32_t j = 0; j <= rings; ++j)
            for (uint32_t i = 0; i < sides; ++i) {
                float a = kPi * j / rings;
                float t = .5f - .5f * std::cos(a);
                Vec3 n = radial(kTwoPi * i / sides) * (.5f * width * std::sin(a) * (.84f + .3f * t)) + up * (len * t);
                vertex(m, p + f.to_world(n), {}, tint + .3f * std::sin(3.f * float(i)));
            }
        for (uint32_t j = 0; j < rings; ++j)
            for (uint32_t i = 0; i < sides; ++i) {
                uint32_t a = base + j * sides + i, b = base + j * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a, b, b + sides, a, b + sides, a + sides});
            }
    }

    static void tepals(Mesh& m, Vec3 p, Vec3 axis, int count, float len, float width, float open, float tint) {
        Basis f = Basis::from_normal(axis);
        for (int i = 0; i < count; ++i) {
            float a = golden * i;
            Vec3 d = f.to_world(radial(a)), side = cross(f.normal, d);
            float lift = i % 2 ? .75f : 1;
            uint32_t base = m.positions.size();
            constexpr float rows[][2] = {{0, .45f}, {.35f, .85f}, {.7f, 1}, {1, .5f}};
            for (const auto& [t, w] : rows)
                for (float x : {-.5f, 0.f, .5f})
                    vertex(m, p + d * (len * t * (.35f + open * t)) + f.normal * (len * t * (1.1f - open * t) * lift + .2f * width * x * x) +
                                  side * (width * w * x),
                           {.5f + x, t}, tint);
            for (uint32_t j = 0; j < 3; ++j)
                for (uint32_t k = 0; k < 2; ++k) {
                    uint32_t v = base + 3 * j + k;
                    m.indices.insert(m.indices.end(), {v, v + 1, v + 4, v, v + 4, v + 3});
                }
        }
    }

    // Returns the first of two crown ornaments: open flower, then split fruit.
    uint32_t ornaments() {
        Prototype bloom;
        bloom.name = "Saguaro flower";
        Mesh tube, corolla;
        tube.default_material = skin;
        tube.default_part = corolla.default_part = flower;
        corolla.default_material = petal;
        corolla.double_sided = true;
        ovoid(tube, {}, up, .068f, .03f, .2f);
        tepals(corolla, up * .055f, up, 22, .036f, .02f, .8f, 0);
        geom_ops::compute_normals(tube);
        geom_ops::compute_normals(corolla);
        auto stamens = strands("Stamens", pollen, flower);
        for (int i = 0; i < 120; ++i) {
            Rng r(seed.child("stamen", i));
            Vec3 d = normalize(radial(golden * i) * r.range(.05f, .7f) + up);
            float len = r.range(.012f, .022f);
            stamens.add_strand({up * .056f, up * .056f + d * len}, {.0004f, .0011f}, r.range(-.5f, .5f));
        }
        bloom.meshes.push_back(std::move(tube));
        bloom.meshes.push_back(std::move(corolla));
        bloom.curves.push_back(std::move(stamens));
        uint32_t first = prototype(std::move(bloom));
        Prototype ripe;
        ripe.name = "Saguaro fruit";
        Mesh shell, flesh;
        shell.default_material = rind;
        flesh.default_material = pulp;
        shell.default_part = flesh.default_part = fruit;
        shell.double_sided = flesh.double_sided = true;
        ovoid(shell, {}, up, .063f, .036f, .1f);
        // Ripe husks burst into three or four recurved scarlet lobes.
        tepals(flesh, up * .05f, up, 4, .032f, .034f, 1.1f, 0);
        geom_ops::compute_normals(shell);
        geom_ops::compute_normals(flesh);
        ripe.meshes.push_back(std::move(shell));
        ripe.meshes.push_back(std::move(flesh));
        prototype(std::move(ripe));
        return first;
    }

    std::vector<Axis> skeleton() {
        std::vector<Axis> axes;
        Rng r(seed.child("trunk"));
        Axis t{{}, r.range_int(18, 22), r.uniform() * kTwoPi, height, false, seed.child("trunk axis")};
        float lean = r.uniform() * kTwoPi;
        float bow = r.range(.012f, .034f) * height;
        float sway = r.uniform() * kTwoPi;
        auto center = [&](float z) {
            float u = z / height;
            return radial(lean) * (bow * u * u) + radial(sway) * (.018f * std::sin(4.2f * u + sway) * u) + up * z;
        };
        dome(t, [&](float s) { return center(s - .35f); }, height + .35f, [&](float s) {
            float u = saturate((s - .35f) / height);
            // Narrow foot, broadest a third of the way up, gently tapering crown.
            float shape = lerpf(.8f, 1.06f, smoothstep(0, .34f, u)) - .22f * smoothstep(.42f, 1, u);
            float flare = .1f * std::exp(-std::max(0.f, s - .35f) * 7);
            return girth * (shape + flare) * (1 + .024f * std::sin(7.3f * s + lean) + .013f * std::sin(17 * s));
        });
        axes.push_back(std::move(t));
        float ripe = smoothstep(3.4f, 5.2f, height);
        int fallback = ripe > .5f ? r.range_int(3, 5) : 0;
        int arms = std::clamp(arm_count >= 0 ? arm_count : fallback, 0, 9);
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < arms; ++i) {
            Seed key = seed.child("arm", i);
            Rng b(key);
            float a = turn + kTwoPi * .39f * i + b.range(-.3f, .3f);
            float z = height * b.range(.27f, .56f);
            bool bud = i == arms - 1 && arms > 3;
            float top = bud ? z + b.range(.25f, .45f) : height * b.range(.59f, .9f);
            float thick = girth * b.range(.62f, .78f) * (bud ? .72f : 1);
            float out2 = girth + thick + b.range(.13f, .36f) + (bud ? -.06f : 0);
            float dip = b.range(.02f, .16f) * (1 + env.age);
            float yaw = b.range(-.28f, .28f);
            float splay = b.range(-.02f, .11f);
            float wobble = b.uniform() * kTwoPi;
            bool torn = b.uniform() < .55f * env.wind_damage;
            if (torn)
                top = std::min(top, z + .18f);
            Vec3 root = center(z), d = radial(a), side = cross(up, d);
            // Horizontal shoulder, tight elbow, then a phototropic riser.
            std::vector<Vec3> guide{root + d * (.3f * girth), root + d * (girth * 1.05f) - up * (.3f * dip),
                                    root + d * (out2 - .55f * thick) - up * dip + side * (.4f * yaw * out2),
                                    root + d * (out2 + .12f) + up * (.8f * thick - .55f * dip) + side * (yaw * out2)};
            float rise = top - (z + .8f * thick);
            int count = std::max(1, int(rise / .55f));
            for (int j = 1; j <= count; ++j) {
                float u = float(j) / count;
                Vec3 q = root + d * (out2 + .12f + splay * rise * u) + side * (yaw * out2) + up * (.8f * thick - .55f * dip + rise * u);
                q += (d * std::sin(3.1f * u + wobble) + side * std::sin(2.3f * u + 2 * wobble)) * (.045f * std::sqrt(rise * u));
                guide.push_back(q);
            }
            std::vector<float> arc{0};
            for (size_t j = 1; j < guide.size(); ++j)
                arc.push_back(arc.back() + length(guide[j] - guide[j - 1]));
            auto along = [&](float s) {
                int n = int(guide.size()) - 1, k = 0;
                while (k < n - 1 && arc[k + 1] < s)
                    ++k;
                float u = (s - arc[k]) / (arc[k + 1] - arc[k]);
                auto at = [&](int j) { return guide[std::clamp(j, 0, n)]; };
                Vec3 p0 = at(k - 1), p1 = at(k), p2 = at(k + 1), p3 = at(k + 2);
                return (p1 * 2 + (p2 - p0) * u + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * (u * u) + (p1 * 3 - p0 - p2 * 3 + p3) * (u * u * u)) * .5f;
            };
            Axis x{{}, b.range_int(12, 15), b.uniform() * kTwoPi, arc.back(), true, key};
            dome(x, along, arc.back(), [&](float s) {
                // The joint stays pinched where the arm left its parent areole.
                float neck = lerpf(.58f, 1, smoothstep(.7f * girth, 1.6f * girth + .22f, s));
                return thick * neck * (1 + .03f * std::sin(6.1f * s + wobble)) * (1 - .1f * s / arc.back());
            });
            axes.push_back(std::move(x));
        }
        return axes;
    }

    // Close the growing tip with an ellipsoidal shoulder and a sunken apex.
    template <class C, class R> static void dome(Axis& axis, C center, float len, R radius) {
        float cap = radius(len) * 1.25f;
        int straight = std::max(2, int((len - cap) / .125f));
        for (int j = 0; j < straight; ++j) {
            float s = (len - cap) * j / straight;
            axis.path.push_back({center(s), radius(s)});
        }
        for (int j = 0; j <= 8; ++j) {
            float a = kHalfPi * j / 8;
            float s = len - cap + cap * std::sin(a) * (j == 8 ? .985f : 1);
            axis.path.push_back({center(s), std::max(.012f, radius(s) * std::cos(a))});
        }
    }

    struct Hole {
        float s, a, size;
    };

    void flesh(const Axis& axis, uint32_t crown) {
        Rng r(axis.key.child("skin"));
        Mesh m;
        m.name = axis.arm ? "Saguaro arm" : "Saguaro trunk";
        m.default_material = skin;
        m.default_part = axis.arm ? limb : trunk;
        Vec3 offset = r.unit_sphere() * 27;
        std::vector<Hole> holes;
        if (!axis.arm && height > 4.5f)
            for (int i = 0; i < 3; ++i) {
                float s = .35f + height * r.range(.58f, .86f);
                float a = r.uniform() * kTwoPi;
                holes.push_back({s, a, r.range(.033f, .043f)});
            }
        float buried = axis.arm ? 0 : .35f;
        float char_line = env.burn_severity * 2.6f;
        std::vector<float> corky;
        int sides = axis.ribs * 8;
        auto frames = sheathe(m, axis.path, sides, 5, [&](float a, const Frame& f, Vec3 n) {
            float z = f.s - buried;
            float fold = pleat(a, axis, f.s);
            float turn = axis.ribs * (a - rib_phase(axis, f.s)) / kTwoPi;
            float t = 2 * std::abs(turn - std::round(turn));
            Vec3 q = offset + n * 1.4f + up * (f.s * 1.3f);
            float patch = fbm(q * 1.7f, 4);
            float fleck = gradient_noise(q * 17);
            // Old epidermis turns to cork from the ground up, crests first.
            float line = axis.arm ? -1 : (.5f + .95f * env.age + .45f * env.weathering) * (1 + .75f * patch) + .22f * (1 - t);
            float wood = axis.arm ? 0 : smoothstep(line + .28f, line - .24f, z);
            float tubercle = std::sin(kTwoPi * f.s / .031f + std::round(turn) * 2.4f);
            Skin s;
            s.r = f.r * lerpf(fold, 1 - .45f * (1 - fold), wood) * (1 + .034f * wood * patch + .02f * wood * fleck);
            s.r += .0021f * tubercle * (1 - t) * (1 - t) * (1 - wood) * smoothstep(.03f, .12f, f.r);
            Vec3 green = lerp({.06f, .085f, .039f}, {.086f, .111f, .057f}, smoothstep(-.4f, .4f, patch));
            green = lerp(green, {.14f, .15f, .089f}, .42f * smoothstep(.5f, 0, t));
            green = lerp(green, green * .7f, smoothstep(.55f, 1, t));
            // Sun and frost scald brown the skin in patches on old ribs.
            float scald = smoothstep(.2f, .47f, patch + .16f * fleck - .2f * t) * (.24f + .5f * env.weathering) *
                          smoothstep(axis.reach, .3f * axis.reach, f.s);
            green = lerp(green, {.172f, .137f, .084f}, scald);
            Vec3 bark = lerp({.192f, .155f, .118f}, {.097f, .071f, .05f}, smoothstep(-.3f, .35f, patch + .5f * fleck + .35f * t));
            Vec3 c = lerp(green, bark, wood);
            float nir = lerpf(lerpf(.475f, .33f, scald), 1.45f * bark.x, wood);
            s.ao = 1 - .42f * t * t * (1 - .5f * wood);
            for (const auto& h : holes) {
                float da = std::remainder(a - h.a, kTwoPi) * f.r, ds = (f.s - h.s) * .92f;
                float d = std::sqrt(da * da + ds * ds) / h.size;
                if (d > 2.2f)
                    continue;
                // Woodpecker boots heal behind a hard, corky lip.
                float lip = std::exp(-6.5f * (d - 1.22f) * (d - 1.22f));
                float mouth = smoothstep(1.12f, .82f, d);
                s.r = lerpf(s.r, f.r * .95f, smoothstep(1.9f, 1.1f, d)) + .008f * lip - .13f * mouth;
                c = lerp(c, {.13f, .1f, .073f}, smoothstep(1.75f, 1.25f, d));
                c = lerp(c, {.012f, .009f, .007f}, mouth);
                nir = lerpf(nir, .16f, smoothstep(1.75f, 1.25f, d));
                s.ao *= 1 - .8f * mouth;
            }
            float burnt = char_line > 0 ? smoothstep(char_line, .3f * char_line, z * (1 + .5f * patch)) : 0;
            c = lerp(c, {.028f, .021f, .016f}, burnt);
            s.color = {c, lerpf(nir, .06f, burnt)};
            corky.push_back(wood);
            return s;
        });
        // Label the woody foot separately for semantic masks.
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            uint32_t v = m.indices[i];
            bool wood = v < corky.size() && corky[v] > .5f;
            m.face_materials.push_back(wood ? callus : skin);
            m.face_parts.push_back(wood ? cork : m.default_part);
        }
        geom_ops::compute_normals(m);
        spines(axis, frames, m, corky, sides, holes);
        ornament(axis, frames.back(), crown);
        out.meshes.push_back(std::move(m));
    }

    void spines(const Axis& axis, const std::vector<Frame>& frames, const Mesh& m, const std::vector<float>& corky,
                int sides, const std::vector<Hole>& holes) {
        float buried = axis.arm ? .7f * girth : .35f;
        float end = frames.back().s;
        for (int rib = 0; rib < axis.ribs; ++rib) {
            Seed key = axis.key.child("rib", rib);
            Rng r(key);
            size_t j = 0;
            float s = buried + r.uniform() * .03f;
            while (s < end - .004f) {
                while (j + 2 < frames.size() && frames[j + 1].s < s)
                    ++j;
                const Frame &a = frames[j], &b = frames[j + 1];
                float u = saturate((s - a.s) / std::max(1e-5f, b.s - a.s));
                float angle = rib_phase(axis, s) + kTwoPi * rib / axis.ribs;
                Vec3 n = normalize(lerp(a.dir(angle), b.dir(angle), u));
                float turn = angle / kTwoPi;
                int side = int((turn - std::floor(turn)) * sides) % sides;
                Vec3 center = lerp(a.p, b.p, u);
                float reach = lerpf(length(m.positions[j * sides + side] - a.p), length(m.positions[(j + 1) * sides + side] - b.p), u);
                Vec3 tangent = normalize(b.p - a.p);
                float shoulder = saturate((a.r - b.r) / std::max(1e-5f, b.s - a.s));
                Vec3 face = normalize(n + tangent * shoulder * 1.3f);
                float wood = corky[j * sides + side];
                float fresh = smoothstep(1.7f, .15f, end - s);
                float pick = r.uniform();
                float size = r.range(.84f, 1.2f) * lerpf(.94f, 1.12f, fresh);
                float tilt = r.range(-.35f, .35f);
                float shade = r.range(.76f, 1.14f);
                int kind = r.range_int(0, 2);
                float gap = r.range(.021f, .03f) * lerpf(1, .62f, smoothstep(.2f, 0, end - s));
                s += gap;
                bool lost = pick < .97f * wood + .16f * (1 - fresh) * env.age;
                for (const auto& h : holes)
                    lost |= std::hypot(std::remainder(angle - h.a, kTwoPi) * a.r, s - h.s) < 1.7f * h.size;
                if (lost)
                    continue;
                Vec3 x = normalize(tangent - face * dot(tangent, face));
                Vec3 y = cross(face, x);
                Vec3 xr = x * std::cos(tilt) + y * std::sin(tilt);
                InstanceState st;
                st.instance_id = uint32_t(key.value + j);
                st.tint_scale = Vec3(shade);
                bool young = fresh > .25f + .5f * std::abs(pick - .5f);
                out.instances[kind + (young ? 3 : 0)].add(
                    Mat4::from_basis(xr * size, cross(face, xr) * size, face * size, center + n * (reach - .0008f)), st);
            }
        }
    }

    // Buds cluster near the growing tips and favour the warm southeast face.
    void ornament(const Axis& axis, const Frame& tip, uint32_t crown) {
        float bloom = smoothstep(.27f, .36f, env.season) * smoothstep(.52f, .44f, env.season);
        float ripe = smoothstep(.43f, .5f, env.season) * smoothstep(.72f, .6f, env.season);
        if (height < 2.6f || axis.reach < .8f)
            return;
        float size = axis.path[axis.path.size() / 2].r;
        Vec3 dir = normalize(cross(tip.x, tip.y));
        for (int i = 0; i < 26; ++i) {
            Rng r(axis.key.child("crown", i));
            float a = golden * i;
            float tilt = r.range(.24f, 1.02f);
            Vec3 side = tip.dir(a);
            Vec3 d = normalize(dir * std::cos(tilt) + side * std::sin(tilt));
            Vec3 at = tip.p - dir * (1.2f * size * .87f) + side * (.77f * size * std::sin(tilt)) + dir * (1.2f * size * .84f * std::cos(tilt));
            float pick = r.uniform();
            float scale = r.range(.78f, 1.12f);
            float roll = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.1f));
            if (pick < .5f * bloom)
                out.instances[crown].add(orient(at, d, roll, scale), st);
            else if (pick > 1 - .2f * ripe)
                out.instances[crown + 1].add(orient(at, d, roll, scale), st);
        }
    }

    void understory() {
        Prototype p;
        p.name = "Bursage";
        auto stems = strands("Bursage canes", cane, bursage, Type::RoundBSpline);
        auto leaves = strands("Bursage leaves", sage, bursage);
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("bursage cane", i));
            Vec3 side = radial(golden * i);
            float t = std::sqrt((i + .5f) / 90);
            Vec3 tip = side * (.27f * t) + up * (.29f * std::sqrt(1.12f - t * t) * r.range(.8f, 1.1f));
            Vec3 knee = side * (.12f * t) + up * (.45f * tip.z) + r.unit_sphere() * .02f;
            stems.add_strand({side * (.03f * t) - up * .04f, knee, lerp(knee, tip, .6f), tip}, {.0034f, .0025f, .0017f, .0008f}, r.range(-.5f, .5f));
            for (int j = 0; j < 34; ++j) {
                Rng b(seed.child("bursage leaf", uint64_t(i * 64 + j)));
                float u = std::pow(b.uniform(), .55f);
                Vec3 q = lerp(knee, tip, u) + b.unit_sphere() * .02f;
                Vec3 d = normalize(b.unit_sphere() + side * .5f + up * .8f) * b.range(.008f, .019f);
                leaves.add_strand({q, q + d * .4f, q + d}, {.0012f, .0036f, .0003f}, b.range(-.9f, .7f));
            }
        }
        p.curves.push_back(std::move(stems));
        p.curves.push_back(std::move(leaves));
        auto id = prototype(std::move(p));
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("bursage", i));
            float a = r.range(-.35f, .35f) + 1.13f + kTwoPi * i / 5;
            Vec3 at = ground(radial(a) * r.range(.75f, 1.75f));
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.72f, 1.35f) * (1 - .8f * env.burn_severity);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.1f));
            out.instances[id].add(orient(at, up, roll, size), st);
        }
    }

    void floor() {
        hummock(mat_id(B::GravelRoad), soil);
        constexpr Vec3 colors[] = {{.17f, .118f, .083f}, {.235f, .193f, .15f}, {.105f, .077f, .06f}, {.275f, .237f, .192f}};
        gravel(15000, 2.7f, .055f, colors, rock, lag);
        boulder(seed.child("boulder", 0), {-.95f, .82f, 0}, .27f, {.178f, .127f, .09f}, rock, lag);
        boulder(seed.child("boulder", 1), {-.62f, 1.05f, 0}, .13f, {.2f, .15f, .11f}, rock, lag);
        boulder(seed.child("boulder", 2), {.92f, -.7f, 0}, .23f, {.15f, .107f, .078f}, rock, lag);
        boulder(seed.child("boulder", 3), {1.32f, .52f, 0}, .17f, {.21f, .165f, .124f}, rock, lag);
        bunchgrass(26, .35f, 2.1f, .19f, mat_id(B::DryGrass), grass);
        auto shed = strands("Shed spines", grey, litter);
        for (int i = 0; i < 700; ++i) {
            Rng r(seed.child("shed", i));
            float a = r.uniform() * kTwoPi;
            Vec3 p = ground(radial(a) * (girth + .9f * r.uniform() * r.uniform())) + up * .002f;
            Vec3 d = radial(r.uniform() * kTwoPi) * r.range(.02f, .055f);
            shed.add_strand({p, ground(p + d) + up * r.range(.002f, .007f)}, {.0011f, .0002f}, r.range(-.8f, .6f));
        }
        // A fallen arm weathers to a bundle of straight lignified ribs.
        auto ribs = strands("Skeleton ribs", cane, litter, Type::RoundBSpline);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("lath", i));
            Vec3 d = radial(.62f + r.range(-.13f, .13f));
            Vec3 side = cross(up, d) * (.026f * (i - 4) + r.range(-.012f, .012f));
            float len = r.range(.45f, 1.05f);
            Vec3 foot = Vec3{-1.35f, -.95f, 0} + side + d * r.range(-.1f, .12f);
            std::vector<Vec3> line;
            for (int j = 0; j < 5; ++j)
                line.push_back(ground(foot + d * (len * j / 4)) + up * (.009f + .011f * float(i % 3)));
            ribs.add_strand(line, {.007f, .0105f, .0098f, .0092f, .0054f}, r.range(-.5f, .5f));
        }
        out.curves.push_back(std::move(shed));
        out.curves.push_back(std::move(ribs));
    }

    void build() {
        for (int i = 0; i < variants; ++i)
            areole(seed.child("areole", i), i >= 3);
        uint32_t crown = ornaments();
        double volume = 0;
        for (const auto& axis : skeleton()) {
            for (size_t i = 1; i < axis.path.size(); ++i)
                volume += .8 * kPi * axis.path[i].r * axis.path[i].r * length(axis.path[i].p - axis.path[i - 1].p);
            flesh(axis, crown);
        }
        out.estimated_mass_kg = volume * (820 + 170 * turgor);
        understory();
        floor();
        finish(.3f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "saguaro_cactus";
    out.category = "vegetation.shrub";
    Saguaro(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("saguaro_cactus", "vegetation.shrub",
                    "Saguaro (Carnegiea gigantea) with pleated arms, areole spines and a corky foot", generate)
