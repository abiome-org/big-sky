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

struct Node {
    Vec3 p;
    int parent = -1;
    float r = 0;
    int tier = 0; // Segments to the farthest living tip
    bool dead = false;
};

// Space colonization: every attractor pulls its nearest shoot until reached.
void colonize(std::vector<Node>& tree, std::vector<Vec3> goals, Seed key, float step, float reach, float kill,
              float gnarl, float lift) {
    std::vector<int> nearest(goals.size(), -1);
    std::vector<float> dist(goals.size(), 1e9f);
    std::vector<std::vector<int>> kids(tree.size());
    size_t seen = 0;
    for (int round = 0; round < 160 && !goals.empty(); ++round) {
        for (size_t g = 0; g < goals.size(); ++g)
            for (size_t i = seen; i < tree.size(); ++i) {
                float d = length(tree[i].p - goals[g]);
                if (d < dist[g]) {
                    dist[g] = d;
                    nearest[g] = int(i);
                }
            }
        seen = tree.size();
        std::vector<Vec3> pull(seen);
        size_t kept = 0;
        for (size_t g = 0; g < goals.size(); ++g) {
            if (dist[g] < kill)
                continue;
            if (dist[g] < reach)
                pull[nearest[g]] += normalize(goals[g] - tree[nearest[g]].p);
            goals[kept] = goals[g];
            dist[kept] = dist[g];
            nearest[kept++] = nearest[g];
        }
        goals.resize(kept);
        dist.resize(kept);
        nearest.resize(kept);
        for (size_t i = 0; i < seen; ++i) {
            if (length_sq(pull[i]) < 1e-6f)
                continue;
            Rng r(key.child("bud", uint64_t(round)).child(i));
            Vec3 wander = r.unit_sphere() * gnarl;
            Vec3 p = tree[i].p + normalize(normalize(pull[i]) + wander + up * lift) * step;
            // Balanced attractors can revisit the same bud indefinitely.
            bool crowded = false;
            for (int j : kids[i])
                crowded |= length(tree[j].p - p) < .42f * step;
            if (crowded)
                continue;
            kids[i].push_back(int(tree.size()));
            kids.emplace_back();
            tree.push_back({p, int(i)});
        }
        if (tree.size() == seen)
            break;
    }
}

// Pipe model: cross-section carries the conducting tissue of every distal twig.
void thicken(std::vector<Node>& tree, float tip, float power) {
    std::vector<float> flow(tree.size());
    for (int i = int(tree.size()) - 1; i >= 0; --i) {
        flow[i] = std::max(flow[i], std::pow(tip, power));
        tree[i].r = std::pow(flow[i], 1 / power);
        if (int q = tree[i].parent; q >= 0) {
            flow[q] += flow[i];
            tree[q].tier = std::max(tree[q].tier, tree[i].tier + 1);
        }
    }
}

// Visit each continuous axis once, following the thickest daughter at forks.
template <class F> void axes(const std::vector<Node>& tree, F visit) {
    std::vector<int> next(tree.size(), -1);
    for (int i = 0; i < int(tree.size()); ++i)
        if (int q = tree[i].parent; q >= 0 && (next[q] < 0 || tree[i].r > tree[next[q]].r))
            next[q] = i;
    for (int i = 0; i < int(tree.size()); ++i) {
        int q = tree[i].parent;
        if (q >= 0 && next[q] == i)
            continue;
        std::vector<Ring> path;
        if (q >= 0)
            path.push_back({tree[q].p, std::min(tree[q].r, tree[i].r * 1.2f)});
        for (int j = i; j >= 0; j = next[j])
            path.push_back({tree[j].p, tree[j].r});
        if (path.size() > 1)
            visit(i, path);
    }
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

struct Manzanita : Plot {
    static constexpr int variants = 12, fruiting = 3;
    PartId stem = out.register_part("Mahogany stems", "shrub.stem");
    PartId snag = out.register_part("Bleached deadwood", "shrub.deadwood");
    PartId peel_part = out.register_part("Curling bark", "shrub.bark");
    PartId twig = out.register_part("Green twigs", "shrub.twig");
    PartId foliage = out.register_part("Upright leathery leaves", "shrub.foliage");
    PartId fruit = out.register_part("Little apples", "shrub.fruit");
    PartId flower = out.register_part("Urn flowers", "shrub.flower");
    PartId soil = out.register_part("Decomposed granite", "ground.soil");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId lag = out.register_part("Granite fragments", "ground.rock");
    PartId grass = out.register_part("Dry needlegrass", "ground.grass");
    MaterialId bark, dead, scroll, green, leather, pome, bloom, brown, granite;
    float height, spread, vigor;
    std::vector<Node> tree;
    CurveSet curls;

    Manzanita(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : Plot(out, seed, env) {
        Rng r(seed.child("habit"));
        float tall = r.range(1.58f, 1.86f) * (.7f + .44f * env.age);
        height = clampf(params.get_float("height", tall), .6f, 3);
        float wide = r.range(1.3f, 1.48f);
        spread = clampf(params.get_float("spread", height * wide), .7f, 5);
        vigor = clampf(params.get_float("density", .88f + .3f * env.moisture), .2f, 1.6f);
        auto satin = [&](const char* name, Vec3 color, float nir, float rough, float coat) {
            auto m = out.custom_materials.get(mat_id(B::PonderosaSapwood));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            m.bump_strength = .035f;
            m.bump_scale = 70;
            m.coat_weight = coat;
            m.coat_roughness = .34f;
            m.weathering_tint = color * .6f;
            m.density_kg_m3 = 790;
            return out.custom_materials.register_material(m);
        };
        bark = satin("Mahogany manzanita bark", {.158f, .041f, .021f}, .369f, .47f, .09f);
        scroll = satin("Exfoliating bark scroll", {.205f, .071f, .034f}, .38f, .6f, .03f);
        dead = dye(B::WeatheredTimber, "Bleached manzanita heartwood", {.255f, .232f, .203f}, .36f, .87f, 120);
        green = satin("Hairy new twig", {.155f, .135f, .055f}, .4f, .66f, .04f);
        pome = satin("Manzanita berry", {.142f, .036f, .018f}, .35f, .47f, .2f);
        bloom = satin("Pink urn flower", {.61f, .35f, .37f}, .66f, .55f, .1f);
        brown = dye(B::PonderosaNeedleDry, "Fallen manzanita leaf", {.118f, .057f, .029f}, .4f, .8f, 190);
        granite = dye(B::SierraGranite, "Weathered granite", {.21f, .188f, .16f}, .26f, .92f, 70);
        // Species index spectra for Arctostaphylos patula.
        auto leaf = out.custom_materials.get(mat_id(B::LiveGrass));
        leaf.name = "Greenleaf manzanita leaf";
        leaf.reflectance = {
            {.05063, .05836, .06936, .13711, .18213, .1252, .09606, .06635, .38352, .51722, .52209, .50897}};
        leaf.transmittance = {
            {.00003, .00014, .00209, .05786, .08461, .03781, .01829, .00176, .22502, .34785, .34334, .33972}};
        leaf.roughness = .4f;
        leaf.coat_weight = .34f;
        leaf.coat_roughness = .3f;
        leaf.combustibility = .84f;
        leather = out.custom_materials.register_material(leaf);
        curls = strands("Exfoliating bark curls", scroll, peel_part);
        mound_radius = .5f * spread;
        mound_height = .1f;
        auto& h = out.terrain_hint;
        h.slope_deg = 3;
        h.relief_amplitude = 0;
        h.grass_density = .4f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 2.6f;
        h.preferred_target_z = .47f * height;
        h.preferred_camera_dist = 2.6f * height;
    }

    // A thick elliptic blade, gently folded along a pale midrib.
    static void blade(Mesh& m, Vec3 p, Vec3 axis, Vec3 face, float len, float width, float curl, float tint) {
        Vec3 side = normalize(cross(axis, face));
        Vec3 n = cross(side, axis);
        uint32_t base = m.positions.size();
        auto put = [&](float x, float t, float w) {
            float lift = width * (.34f * w * std::abs(x) + .1f * w) + curl * len * t * t;
            vertex(m, p + axis * (len * t) + side * (.5f * width * w * x) + n * lift,
                   {.5f + .5f * x, .25f + .5f * t}, tint + (x == 0 ? .25f : 0));
        };
        put(0, 0, 0);
        constexpr float rows[][2] = {{.1f, .52f}, {.3f, .91f}, {.52f, 1}, {.75f, .82f}, {.92f, .43f}};
        for (const auto& [t, w] : rows)
            for (float x : {-1.f, 0.f, 1.f})
                put(x, t, w);
        put(0, 1.02f, 0);
        m.indices.insert(m.indices.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
        for (uint32_t j = 0; j < 4; ++j)
            for (uint32_t i = 0; i < 2; ++i) {
                uint32_t a = base + 1 + 3 * j + i;
                m.indices.insert(m.indices.end(), {a, a + 1, a + 4, a, a + 4, a + 3});
            }
        uint32_t a = base + 13;
        m.indices.insert(m.indices.end(), {a, a + 1, a + 3, a + 1, a + 2, a + 3});
    }

    // Slightly flattened sphere with the calyx scar turned toward the axis.
    static void pearl(Mesh& m, Vec3 p, Vec3 axis, float radius, float stretch, float tint) {
        constexpr uint32_t sides = 10, rings = 7;
        Basis f = Basis::from_normal(axis);
        uint32_t base = m.positions.size();
        for (uint32_t j = 0; j <= rings; ++j)
            for (uint32_t i = 0; i < sides; ++i) {
                float a = kPi * j / rings;
                Vec3 n = radial(kTwoPi * i / sides) * std::sin(a) + up * (stretch * std::cos(a));
                float dimple = j == 0 ? .8f : 1;
                vertex(m, p + f.to_world(n) * (radius * dimple), {}, tint - (j == 0 ? .7f : 0));
            }
        for (uint32_t j = 0; j < rings; ++j)
            for (uint32_t i = 0; i < sides; ++i) {
                uint32_t a = base + j * sides + i, b = base + j * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a, b + sides, b, a, a + sides, b + sides});
            }
    }

    void shoot(Seed key, int variant) {
        Prototype p;
        p.name = "Manzanita shoot " + std::to_string(variant);
        auto wood = strands("Twigs and petioles", green, twig, Type::RoundBSpline);
        Mesh m, berries;
        m.default_material = leather;
        m.default_part = foliage;
        m.double_sided = true;
        Rng r(key);
        float len = r.range(.052f, .092f);
        float bend = r.uniform() * kTwoPi;
        Vec3 curve = radial(bend) * r.range(.004f, .018f);
        auto axis = [&](float t) { return up * (len * t) + curve * (t * t); };
        wood.add_strand({axis(-.15f), axis(.25f), axis(.65f), axis(1)}, {.0024f, .0021f, .0017f, .0012f});
        int count = r.range_int(11, 16);
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("leaf", i));
            float t = (i + .6f) / count;
            Vec3 side = radial(golden * i + b.range(-.3f, .3f));
            float open = b.range(.55f, 1.15f) * (1.35f - .95f * t);
            // Petioles twist the blades edge-on to the midday sun.
            float turn = b.range(-1.25f, 1.25f);
            Vec3 d = normalize(up + side * open);
            Vec3 face = side * std::cos(turn) + cross(up, side) * std::sin(turn);
            Vec3 foot = axis(t);
            Vec3 joint = foot + normalize(side + up * .8f) * b.range(.006f, .011f);
            wood.add_strand({foot, lerp(foot, joint, .6f), joint}, {.0009f, .0008f, .0007f});
            float size = b.range(.029f, .043f) * (t > .85f ? .72f : 1);
            float width = size * b.range(.66f, .8f);
            float curl = b.range(-.06f, .1f);
            blade(m, joint, d, -face, size, width, curl, b.range(-.65f, .5f) + .3f * t);
        }
        if (variant < fruiting) {
            berries.default_material = pome;
            berries.default_part = fruit;
            for (int i = 0; i < 9; ++i) {
                Rng b(key.child("berry", i));
                Vec3 side = radial(golden * i);
                Vec3 d = normalize(side + up * b.range(-.5f, .9f));
                Vec3 at = axis(.98f) + d * b.range(.009f, .021f);
                float size = b.range(.0034f, .0048f);
                pearl(berries, at, d, size, .82f, b.range(-.8f, .8f));
                wood.add_strand({axis(.96f), lerp(axis(.96f), at, .5f), at}, {.0007f, .0006f, .0006f});
            }
            geom_ops::compute_normals(berries);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        if (!berries.empty())
            p.meshes.push_back(std::move(berries));
        p.curves.push_back(std::move(wood));
        prototype(std::move(p));
    }

    // Drooping panicles of urn-shaped corollas open in early spring.
    void blossom() {
        Prototype p;
        p.name = "Manzanita blossom";
        auto wood = strands("Pedicels", scroll, flower, Type::RoundBSpline);
        Mesh urns;
        urns.default_material = bloom;
        urns.default_part = flower;
        for (int i = 0; i < 16; ++i) {
            Rng b(seed.child("urn", i));
            Vec3 d = normalize(radial(golden * i) + up * b.range(-.9f, .3f));
            Vec3 at = d * b.range(.012f, .027f);
            pearl(urns, at, normalize(d - up), .0033f, 1.4f, b.range(-.6f, .6f));
            wood.add_strand({{}, at * .5f + up * .003f, at}, {.0008f, .0006f, .0005f});
        }
        geom_ops::compute_normals(urns);
        p.meshes.push_back(std::move(urns));
        p.curves.push_back(std::move(wood));
        prototype(std::move(p));
    }

    void scaffold() {
        Rng r(seed.child("scaffold"));
        int stems = 6 + int(3 * r.uniform());
        float turn = r.uniform() * kTwoPi;
        tree.push_back({{0, 0, -.2f}});
        tree.push_back({{0, .01f, -.02f}, 0});
        for (int i = 0; i < stems; ++i) {
            Rng s(seed.child("stem", i));
            float a = turn + kTwoPi * i / stems + s.range(-.3f, .3f);
            Vec3 d = normalize(radial(a) * s.range(.7f, 1.7f) + up * .62f);
            Vec3 p = tree[1].p;
            int parent = 1;
            int steps = s.range_int(9, 14);
            float sway = s.uniform() * kTwoPi;
            float bend = s.range(.2f, .5f);
            float wind = s.range(.55f, 1.05f);
            for (int j = 0; j < steps; ++j) {
                Vec3 wander = s.unit_sphere() * .26f;
                Vec3 side = cross(up, radial(a));
                d = normalize(d + wander + side * (bend * std::sin(wind * j + sway)) + up * .13f);
                p += d * (.043f * height);
                p.z = std::max(p.z, .05f);
                tree.push_back({p, parent});
                parent = int(tree.size()) - 1;
            }
        }
        // Foliage gathers in rounded domes, leaving the muscular interior open.
        std::vector<Vec3> goals;
        int domes = 21;
        int wanted = int(2300 * std::sqrt(vigor) * height * spread / 3.9f);
        for (int i = 0; i < wanted; ++i) {
            Rng g(seed.child("goal", i));
            int k = i % domes;
            Rng c(seed.child("dome", k));
            float t = (k + .5f) / domes;
            float reach = std::sqrt(t) * .39f * spread * c.range(.86f, 1.12f);
            float tall = height * (.9f - .43f * t * t) * c.range(.86f, 1.06f);
            float size = c.range(.17f, .25f) * std::sqrt(height * spread);
            Vec3 d = g.unit_sphere();
            d.z = d.z < -.2f ? -d.z : d.z;
            float shell = std::pow(g.uniform(), .3f);
            Vec3 center = radial(turn + golden * k) * reach + up * (tall - .72f * size);
            Vec3 p = center + d * Vec3{1, 1, .72f} * (size * shell);
            p.z = std::max(p.z, .16f * height);
            goals.push_back(p);
        }
        colonize(tree, std::move(goals), seed.child("growth"), .036f, .7f, .043f, .36f, .05f);
        thicken(tree, .0019f, 2.12f);
        Rng fate(seed.child("fate"));
        float loss = .05f + .1f * env.age + .05f * env.weathering + .5f * env.burn_severity;
        for (size_t i = 2; i < tree.size(); ++i) {
            auto& n = tree[i];
            float reach = length_sq(Vec3{n.p.x, n.p.y, 0});
            n.p.z -= .2f * env.snow_load * reach / height * smoothstep(.05f, .4f, n.p.z);
            float shade = smoothstep(.7f, .3f, n.p.z / height);
            bool starved = fate.uniform() < loss * (.08f + .35f * shade) && n.tier > 4 && n.tier < 15;
            bool snapped = fate.uniform() < .05f * env.wind_damage && n.tier > 5;
            n.dead = tree[n.parent].dead || starved || snapped;
        }
    }

    void wood() {
        Mesh live, bare;
        live.name = "Manzanita stems";
        live.default_material = bark;
        live.default_part = stem;
        bare.name = "Bleached branches";
        bare.default_material = dead;
        bare.default_part = snag;
        axes(tree, [&](int id, const std::vector<Ring>& path) {
            Seed key = seed.child("axis", id);
            Rng r(key);
            Vec3 offset = r.unit_sphere() * 21;
            float phase = r.uniform() * kTwoPi;
            float gross = path[1].r;
            bool gone = tree[id].dead;
            float strip_width = r.range(.18f, .62f) * (.5f + env.age);
            bool stripped = r.uniform() < .7f && gross > .012f;
            float char_line = env.burn_severity * height * 1.2f;
            int sides = gross > .02f ? 56 : gross > .007f ? 20 : 7;
            int steps = gross > .02f ? 6 : gross > .007f ? 4 : 2;
            auto frames = sheathe(gone ? bare : live, path, sides, steps, [&](float a, const Frame& f, Vec3 n) {
                float old = smoothstep(.006f, .026f, f.r);
                float turn = a + 2.2f * f.s + phase;
                // Unequal cambial growth raises sinewy cords along the stem.
                float cords = std::sin(2 * turn + 1.2f * std::sin(2.6f * f.s)) + .55f * std::sin(3 * turn - 3 * f.s) +
                              .25f * std::sin(7 * turn + 2 * f.s);
                Vec3 q = offset + radial(turn) * 1.6f + up * (f.s * 6);
                float mottle = fbm(q, 3);
                float grain = gradient_noise(q * Vec3{5, 5, .7f});
                float exposed = gone ? 1 : stripped ? smoothstep(-.05f, .06f, std::cos(turn - 1.1f) - 1.18f + strip_width) : 0;
                Skin s;
                s.r = f.r * (1 + old * (.145f * cords + .06f * mottle - .13f * exposed) + .03f * exposed * grain);
                Vec3 c = lerp({.134f, .031f, .017f}, {.232f, .072f, .034f}, smoothstep(-.35f, .4f, mottle));
                c = lerp(c, {.24f, .125f, .066f}, .55f * smoothstep(.27f, .5f, mottle));
                c = lerp({.17f, .098f, .046f}, c, smoothstep(.0022f, .0045f, f.r));
                Vec3 grey = Vec3{.262f, .238f, .208f} * (1 + .62f * grain);
                c = lerp(c, grey, exposed);
                c = lerp(c, {.021f, .016f, .013f}, char_line > 0 ? smoothstep(char_line, .4f * char_line, f.p.z) : 0);
                s.color = {c, exposed > .5f ? 1.35f * c.x : .23f + .8f * c.x};
                s.ao = 1 - .22f * old * saturate(-cords);
                return s;
            });
            if (gone || gross < .007f)
                return;
            int count = int(gross * float(frames.size()) * 5.5f);
            for (int i = 0; i < count; ++i) {
                Rng b(key.child("curl", i));
                int j = b.range_int(1, int(frames.size()) - 2);
                const Frame& f = frames[j];
                float a = b.uniform() * kTwoPi;
                float size = b.range(.005f, .014f);
                float w = b.range(.0008f, .0024f);
                Vec3 n = f.dir(a), t = f.dir(a + kHalfPi);
                Vec3 p = f.p + n * (f.r * 1.05f);
                curls.add_strand({p, p + t * size * .6f + n * size * .3f, p + t * size * .7f + n * size * .85f,
                                  p + t * size * .25f + n * size * .95f},
                                 {w, w, w * .8f, w * .3f}, b.range(-.7f, .9f));
            }
        });
        for (Mesh* m : {&live, &bare})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                out.meshes.push_back(std::move(*m));
            }
        out.curves.push_back(std::move(curls));
    }

    void leaf_out() {
        float bare = saturate(1.25f * env.burn_severity);
        float fertile = smoothstep(.36f, .5f, env.season) * smoothstep(.95f, .75f, env.season);
        float flowering = smoothstep(.1f, .2f, env.season) * smoothstep(.4f, .3f, env.season);
        for (size_t i = 2; i < tree.size(); ++i) {
            const Node& n = tree[i];
            if (n.dead || n.tier > 2 || n.p.z < .1f * height)
                continue;
            Seed key = seed.child("leafing", i);
            Rng r(key);
            Vec3 along = normalize(n.p - tree[n.parent].p);
            Vec3 outward = normalize(n.p - Vec3{0, 0, .3f * height});
            int buds = n.tier == 0 ? 2 : 1;
            for (int k = 0; k < buds; ++k) {
                float keep = r.uniform();
                float scorch = r.uniform();
                Vec3 wander = r.unit_sphere() * (k || n.tier ? .75f : .25f);
                Vec3 d = normalize(along * .5f + outward * .35f + up * .75f + wander);
                float size = r.range(.8f, 1.14f);
                float roll = r.uniform() * kTwoPi;
                float light = r.range(.8f, 1.16f);
                float warm = r.range(.93f, 1.14f);
                bool berry = r.uniform() < .24f * fertile;
                int kind = berry ? r.range_int(0, fruiting - 1) : r.range_int(fruiting, variants - 1);
                if (keep > (n.tier ? .62f : .97f) * vigor || scorch < bare * (1.4f - .8f * n.p.z / height))
                    continue;
                InstanceState st;
                st.instance_id = uint32_t(key.value) + k;
                st.tint_scale = Vec3{warm, 1, .96f} * light;
                st.nir_scale = r.range(.93f, 1.05f);
                st.scorch = .3f * bare;
                out.instances[kind].add(orient(n.p - along * .004f, d, roll, size), st);
                if (k == 0 && r.uniform() < .42f * flowering)
                    out.instances[variants].add(orient(n.p + d * (.07f * size), up, roll, 1), {});
            }
        }
    }

    void floor() {
        hummock(mat_id(B::SierraSoil), soil);
        constexpr Vec3 colors[] = {{.24f, .215f, .18f}, {.178f, .152f, .12f}, {.27f, .25f, .223f}};
        gravel(6500, .84f * spread, .032f, colors, granite, lag);
        boulder(seed.child("boulder", 0), Vec3{-.47f, .24f, 0} * spread, .24f, {.218f, .197f, .168f}, granite, lag);
        boulder(seed.child("boulder", 1), Vec3{-.36f, .42f, 0} * spread, .11f, {.196f, .173f, .144f}, granite, lag);
        boulder(seed.child("boulder", 2), Vec3{.5f, -.33f, 0} * spread, .19f, {.232f, .207f, .175f}, granite, lag);
        bunchgrass(15, .45f * spread, .66f * spread, .2f, mat_id(B::DryGrass), grass);
        Prototype cast;
        cast.name = "Manzanita litter";
        Mesh leaves;
        leaves.default_material = brown;
        leaves.default_part = litter;
        leaves.double_sided = true;
        auto sticks = strands("Fallen twigs", dead, litter);
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 xy = r.disk() * .15f;
            Vec3 d = radial(r.uniform() * kTwoPi);
            Vec3 p{xy.x, xy.y, r.range(.002f, .007f)};
            Vec3 tilt = r.unit_sphere() * .32f;
            float size = r.range(.024f, .038f);
            float curl = r.range(-.05f, .3f);
            blade(leaves, p, normalize(d + up * r.range(-.06f, .16f)), up + tilt, size, size * .7f, curl,
                  r.range(-.95f, .9f));
            if (i % 4)
                continue;
            float len = r.range(.03f, .11f);
            sticks.add_strand({p, p + d * (.5f * len) + up * .003f, p + d * len}, {.0014f, .0013f, .0007f},
                              r.range(-.9f, .3f));
        }
        geom_ops::compute_normals(leaves);
        cast.meshes.push_back(std::move(leaves));
        cast.curves.push_back(std::move(sticks));
        auto id = prototype(std::move(cast));
        for (int i = 0; i < 235; ++i) {
            Rng r(seed.child("litter", i));
            float a = r.uniform() * kTwoPi;
            Vec3 p = ground(radial(a) * (.62f * spread * std::pow(r.uniform(), .85f)));
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.8f, 1.2f);
            InstanceState st;
            float bleach = r.uniform();
            st.tint_scale = lerp({.58f, .55f, .55f}, {.74f, .86f, 1}, bleach) * r.range(.6f, 1.05f);
            out.instances[id].add(orient(p, grade(), roll, size), st);
        }
    }

    void build() {
        for (int i = 0; i < variants; ++i)
            shoot(seed.child("shoot", i), i);
        blossom();
        scaffold();
        wood();
        leaf_out();
        floor();
        double volume = 0;
        for (const auto& n : tree)
            if (n.parent >= 0)
                volume += kPi * n.r * n.r * length(n.p - tree[n.parent].p);
        size_t shoots = 0;
        for (int i = 0; i < variants; ++i)
            shoots += out.instances[i].count();
        out.estimated_mass_kg = volume * 790 + double(shoots) * .0052;
        finish(.2f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "greenleaf_manzanita";
    out.category = "vegetation.shrub";
    Manzanita(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("greenleaf_manzanita", "vegetation.shrub",
                    "Greenleaf manzanita (Arctostaphylos patula) with sinewy mahogany stems and deadwood", generate)
