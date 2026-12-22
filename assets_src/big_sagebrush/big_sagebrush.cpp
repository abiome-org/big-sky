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

struct Sagebrush : Plot {
    static constexpr int variants = 10, plumes = 5;
    PartId stem = out.register_part("Shredding stems", "shrub.stem");
    PartId bast = out.register_part("Fibrous bark ribbons", "shrub.bark");
    PartId twig = out.register_part("Silver twigs", "shrub.twig");
    PartId foliage = out.register_part("Three-toothed leaves", "shrub.foliage");
    PartId panicle = out.register_part("Seed panicles", "shrub.inflorescence");
    PartId soil = out.register_part("Silt hummock", "ground.soil");
    PartId litter = out.register_part("Leaf and bark litter", "ground.litter");
    PartId lag = out.register_part("Volcanic gravel", "ground.rock");
    PartId grass = out.register_part("Cheatgrass and squirreltail", "ground.grass");
    MaterialId bark, fibre, silver, felt, spent, chaff, basalt;
    float height, spread, vigor;
    std::vector<Node> tree;
    CurveSet peel;

    Sagebrush(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : Plot(out, seed, env) {
        Rng r(seed.child("habit"));
        float tall = r.range(1.28f, 1.5f) * (.72f + .43f * env.age);
        height = clampf(params.get_float("height", tall), .5f, 3);
        float wide = r.range(1.18f, 1.34f);
        spread = clampf(params.get_float("spread", height * wide), .5f, 4);
        vigor = clampf(params.get_float("density", .86f + .3f * env.moisture), .2f, 1.6f);
        bark = dye(B::WeatheredTimber, "Sagebrush bark", {.168f, .139f, .112f}, .217f, .93f, 170);
        fibre = dye(B::WeatheredTimber, "Shredded sagebrush bast", {.205f, .168f, .132f}, .25f, .94f, 310);
        silver = dye(B::WeatheredTimber, "Tomentose twig", {.238f, .23f, .18f}, .36f, .91f, 420);
        spent = dye(B::PonderosaNeedleDry, "Shed sagebrush leaves", {.108f, .087f, .06f}, .31f, .9f, 260);
        chaff = dye(B::DryGrass, "Dry sagebrush panicle", {.27f, .212f, .128f}, .42f, .86f, 260);
        basalt = dye(B::SierraGranite, "Weathered basalt", {.105f, .093f, .082f}, .13f, .92f, 90);
        // Species index reflectance. Dense hairs damp the visible transmission.
        auto leaf = out.custom_materials.get(mat_id(B::LiveGrass));
        leaf.name = "Felted sagebrush leaf";
        leaf.reflectance = {
            {.06021, .07333, .09277, .19195, .23043, .17208, .14221, .10501, .38534, .49397, .50188, .50022}};
        leaf.transmittance = {
            {.0021, .0042, .0142, .0712, .0897, .0563, .0381, .0124, .30636, .38732, .38056, .37339}};
        leaf.roughness = .69f;
        leaf.coat_weight = .07f;
        leaf.coat_roughness = .5f;
        leaf.density_kg_m3 = 640;
        leaf.combustibility = .91f;
        felt = out.custom_materials.register_material(leaf);
        peel = strands("Shredding bast", fibre, bast);
        mound_radius = .62f * spread;
        mound_height = .075f + .05f * env.age;
        auto& h = out.terrain_hint;
        h.slope_deg = 2;
        h.relief_amplitude = 0;
        h.grass_density = .55f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 2.4f;
        h.preferred_target_z = .46f * height;
        h.preferred_camera_dist = 2.6f * height;
    }

    struct Face {
        uint32_t a, b, c;
    };

    // The blade widens steadily to three blunt teeth, cupped along the midrib.
    static void wedge(Mesh& m, Vec3 p, Vec3 axis, Vec3 face, float len, float width, float tint) {
        Vec3 side = normalize(cross(axis, face));
        Vec3 n = cross(side, axis);
        uint32_t base = m.positions.size();
        auto put = [&](float x, float t) {
            float cup = .55f * width * x * x + len * (.2f * t * t - .06f * t);
            vertex(m, p + axis * (len * t) + side * (.5f * width * x) + n * cup, {.5f + .5f * x, t}, tint);
        };
        constexpr float rows[][2] = {{0, .16f}, {.42f, .37f}, {.79f, .92f}};
        for (const auto& [t, w] : rows)
            for (float x : {-w, 0.f, w})
                put(x, t);
        put(-.36f, .84f);
        put(.36f, .84f);
        put(-.76f, .98f);
        put(0, 1.05f);
        put(.76f, .98f);
        for (uint32_t j = 0; j < 2; ++j)
            for (uint32_t i = 0; i < 2; ++i) {
                uint32_t a = base + 3 * j + i;
                m.indices.insert(m.indices.end(), {a, a + 1, a + 4, a, a + 4, a + 3});
            }
        for (auto [a, b, c] : {Face{6, 9, 11}, {6, 7, 9}, {9, 7, 12}, {7, 10, 12}, {7, 8, 10}, {10, 8, 13}})
            m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }

    // Persistent leaves sit in dense axillary fascicles on this year's shoot.
    void shoot(Seed key, int variant) {
        Prototype p;
        p.name = "Leafy sagebrush shoot " + std::to_string(variant);
        auto wood = strands("Current twigs", silver, twig, Type::RoundBSpline);
        Mesh m;
        m.default_material = felt;
        m.default_part = foliage;
        m.double_sided = true;
        Rng r(key);
        float len = r.range(.042f, .07f);
        float bend = r.uniform() * kTwoPi;
        Vec3 curve = radial(bend) * r.range(.004f, .017f);
        auto axis = [&](float t) { return up * (len * t) + curve * (t * t); };
        wood.add_strand({axis(-.12f), axis(.2f), axis(.6f), axis(1)}, {.0019f, .0016f, .0012f, .0007f});
        int count = int(r.range(58, 78) * vigor);
        float phase = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("leaf", i));
            float t = std::pow((i + .5f) / count, .82f);
            Vec3 side = radial(phase + golden * (i / 2) + b.range(-.55f, .55f));
            float open = b.range(.6f, 1.9f) * (1.3f - .78f * t);
            Vec3 lean = b.unit_sphere() * .23f;
            Vec3 d = normalize(up + side * open + lean);
            float size = b.range(.0135f, .0245f) * (1 - .28f * t);
            float width = size * b.range(.24f, .35f);
            Vec3 twist = b.unit_sphere() * .5f;
            float tint = b.range(-.75f, .7f) + .25f * t;
            wedge(m, axis(t) + side * .001f, d, up - side * .2f + twist, size, width, tint);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        prototype(std::move(p));
    }

    // Narrow flowering stalks dry in place and hold seed heads through winter.
    void plume(Seed key) {
        Prototype p;
        p.name = "Sagebrush seed panicle";
        auto wood = strands("Panicle axis", chaff, panicle, Type::RoundBSpline);
        auto heads = strands("Seed heads", chaff, panicle);
        Rng r(key);
        float len = r.range(.17f, .31f);
        float lean = r.uniform() * kTwoPi;
        Vec3 curve = radial(lean) * r.range(.01f, .035f);
        auto axis = [&](float t) { return up * (len * t) + curve * (t * t); };
        wood.add_strand({axis(-.1f), axis(.25f), axis(.6f), axis(1)}, {.0015f, .0013f, .0009f, .0004f});
        for (int i = 0; i < 26; ++i) {
            Rng b(key.child("branch", i));
            float t = .22f + .77f * i / 25;
            Vec3 side = radial(golden * i + b.range(-.4f, .4f));
            Vec3 q = axis(t);
            float reach = b.range(.02f, .052f) * (1.15f - .8f * t);
            Vec3 tip = q + (up * 1.35f + side) * (.6f * reach);
            wood.add_strand({q, lerp(q, tip, .5f) + side * .002f, tip}, {.0006f, .0005f, .0003f});
            for (int j = 0; j < 9; ++j) {
                float u = b.range(.18f, 1.04f);
                Vec3 at = lerp(q, tip, u);
                Vec3 d = normalize(up * .8f + side * .3f + b.unit_sphere()) * b.range(.0024f, .0043f);
                float w = b.range(.0007f, .0013f);
                heads.add_strand({at, at + d * .55f, at + d}, {w * .45f, w, w * .3f}, b.range(-.9f, .7f));
            }
        }
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(heads));
        prototype(std::move(p));
    }

    void scaffold() {
        Rng r(seed.child("scaffold"));
        int stems = 6 + int(3 * r.uniform());
        float turn = r.uniform() * kTwoPi;
        tree.push_back({{0, 0, -.16f}});
        tree.push_back({{.01f, 0, -.03f}, 0});
        for (int i = 0; i < stems; ++i) {
            Rng s(seed.child("stem", i));
            float a = turn + kTwoPi * i / stems + s.range(-.35f, .35f);
            Vec3 d = normalize(radial(a) * s.range(.5f, 1.4f) + up * .7f);
            Vec3 p = tree[1].p;
            int parent = 1;
            int steps = s.range_int(8, 12);
            for (int j = 0; j < steps; ++j) {
                Vec3 wander = s.unit_sphere() * .52f;
                d = normalize(d + wander + up * .16f);
                p += d * (.043f * height);
                p.z = std::max(p.z, .035f);
                tree.push_back({p, parent});
                parent = int(tree.size()) - 1;
            }
        }
        // The crown breaks into lobes, each fed by a different basal stem.
        std::vector<Vec3> goals;
        Vec3 offset = r.unit_sphere() * 13;
        int wanted = int(4300 * std::sqrt(vigor) * height * spread / 2.4f);
        for (int i = 0; int(goals.size()) < wanted; ++i) {
            Rng g(seed.child("goal", i));
            Vec3 d = g.unit_sphere();
            d.z = d.z < 0 ? -.42f * d.z : d.z;
            float shell = std::pow(g.uniform(), .36f);
            float lobe = .89f + .42f * gradient_noise(d * 2.1f + offset) + .34f * gradient_noise(d * 4.7f + offset);
            Vec3 p = d * (shell * lobe);
            if (shell < .5f)
                continue;
            goals.push_back({p.x * .5f * spread, p.y * .5f * spread, height * (.33f + .62f * p.z)});
        }
        colonize(tree, std::move(goals), seed.child("growth"), .027f, .5f, .031f, .55f, .07f);
        thicken(tree, .0015f, 2.12f);
        Rng breeze(seed.child("breakage"));
        for (auto& n : tree) {
            float out2 = n.p.x * n.p.x + n.p.y * n.p.y;
            n.p.z -= .24f * env.snow_load * out2 / height * smoothstep(0, .3f, n.p.z);
        }
        float loss = .1f * env.age + .35f * env.burn_severity;
        float torn = .3f * env.wind_damage;
        for (size_t i = 2; i < tree.size(); ++i) {
            auto& n = tree[i];
            float shade = smoothstep(.62f, .2f, n.p.z / height);
            float chance = (n.tier >= 3 && n.tier < 9) ? .16f * (loss + shade * (.2f + .3f * env.weathering)) : 0;
            bool snapped = n.tier > 5 && breeze.uniform() < .04f * torn;
            bool starved = breeze.uniform() < chance;
            n.dead = tree[n.parent].dead || starved || snapped;
        }
    }

    void wood() {
        Mesh m;
        m.name = "Sagebrush wood";
        m.default_material = bark;
        m.default_part = stem;
        axes(tree, [&](int id, const std::vector<Ring>& path) {
            Seed key = seed.child("axis", id);
            Rng r(key);
            Vec3 offset = r.unit_sphere() * 21;
            float phase = r.uniform() * kTwoPi;
            float gross = path[1].r;
            bool dead = tree[id].dead;
            int sides = gross > .016f ? 48 : gross > .006f ? 18 : 6;
            int steps = gross > .016f ? 5 : gross > .006f ? 3 : 2;
            float char_line = env.burn_severity * height * 1.3f;
            auto frames = sheathe(m, path, sides, steps, [&](float a, const Frame& f, Vec3 n) {
                float old = smoothstep(.0035f, .015f, f.r);
                float turn = a + 5.5f * f.s;
                Vec3 q = offset + radial(turn) * 2.1f + up * (f.s * 5);
                float strip = gradient_noise(q * Vec3{3.3f, 3.3f, 1});
                float lobes = std::sin(3 * turn + phase + 1.7f * gradient_noise(q * .6f));
                float split = smoothstep(.05f, .42f, -strip);
                Skin s;
                s.r = f.r * (1 + old * (.17f * lobes + .24f * strip - .19f * split));
                // Older stems fade from tomentose twig to dark, weathered bast.
                Vec3 c = lerp({.235f, .222f, .172f}, {.176f, .142f, .112f}, old);
                c = lerp(c, {.262f, .243f, .22f}, old * smoothstep(.1f, .5f, strip));
                c = lerp(c, {.043f, .032f, .025f}, .85f * old * split);
                if (dead)
                    c = lerp(c, {.232f, .218f, .2f}, .72f);
                c = lerp(c, {.02f, .017f, .015f}, smoothstep(char_line, .5f * char_line, f.p.z) * (char_line > 0));
                s.color = {c, 1.32f * c.x};
                s.ao = 1 - .6f * old * split;
                return s;
            });
            // Bark parts into long ribbons that stay attached at both ends.
            if (gross < .0055f)
                return;
            int count = int(gross * float(frames.size()) * 34);
            for (int i = 0; i < count; ++i) {
                Rng b(key.child("ribbon", i));
                int first = b.range_int(0, int(frames.size()) - 4);
                int span = std::min(int(frames.size()) - 1 - first, b.range_int(3, 13));
                float a = b.uniform() * kTwoPi;
                float lift = gross * b.range(.04f, .42f);
                float w = b.range(.0006f, .0026f);
                bool loose = b.chance(.27f + .2f * env.weathering);
                Vec3 fly = b.unit_sphere() * (loose ? .013f : .002f);
                std::vector<Vec3> line;
                std::vector<float> widths;
                for (int j = 0; j <= span; ++j) {
                    const Frame& f = frames[first + j];
                    float t = float(j) / span;
                    float arch = loose ? t * t : 4 * t * (1 - t);
                    line.push_back(f.p + f.dir(a - 5.5f * f.s) * (f.r * 1.02f + arch * lift) + fly * arch);
                    widths.push_back(w * (.35f + .65f * std::sin(kPi * std::min(t + .1f, 1.f))));
                }
                peel.add_strand(line, widths, b.range(-.95f, .8f));
            }
        });
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(peel));
    }

    void leaf_out() {
        float bare = saturate(1.25f * env.burn_severity);
        // Ephemeral spring leaves drop by late summer; the crown thins in winter.
        float flush = .84f + .22f * std::cos(kTwoPi * (env.season - .36f));
        float plume_rate = .2f + .16f * smoothstep(.5f, .8f, env.season) + .1f * smoothstep(.15f, 0, env.season);
        for (size_t i = 2; i < tree.size(); ++i) {
            const Node& n = tree[i];
            if (n.dead || n.tier > 3 || n.p.z < .2f * height)
                continue;
            Seed key = seed.child("leafing", i);
            Rng r(key);
            Vec3 along = normalize(n.p - tree[n.parent].p);
            Vec3 outward = normalize(n.p - Vec3{0, 0, .25f * height});
            int buds = n.tier == 0 ? 2 : 1;
            for (int k = 0; k < buds; ++k) {
                float keep = r.uniform();
                float scorch = r.uniform();
                Vec3 wander = r.unit_sphere() * (k || n.tier ? .8f : .3f);
                Vec3 d = normalize(along * .7f + outward * .35f + up * .55f + wander);
                float size = r.range(.74f, 1.12f) * (.86f + .16f * flush);
                float roll = r.uniform() * kTwoPi;
                float light = r.range(.8f, 1.13f);
                float warm = r.range(.95f, 1.09f);
                int kind = r.range_int(0, variants - 1);
                if (keep > flush * (n.tier ? .82f : 1.1f) || scorch < bare * (1.35f - .7f * n.p.z / height))
                    continue;
                InstanceState st;
                st.instance_id = uint32_t(key.value) + k;
                // Trichomes scatter blue as well as green, greying the leaf.
                st.tint_scale = Vec3{1.16f * warm, .97f, 2.15f} * light;
                st.nir_scale = r.range(.92f, 1.05f);
                st.scorch = .3f * bare;
                out.instances[kind].add(orient(n.p - along * .004f, d, roll, size), st);
            }
            float crest = smoothstep(.55f, .85f, n.p.z / height);
            if (n.tier == 0 && r.uniform() < plume_rate * crest * 2.6f * (1 - bare)) {
                Vec3 wander = r.unit_sphere() * .17f;
                Vec3 d = normalize(up + outward * .24f + wander);
                float size = r.range(.62f, 1.05f);
                float roll = r.uniform() * kTwoPi;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.68f, 1.05f));
                out.instances[variants + r.range_int(0, plumes - 1)].add(orient(n.p, d, roll, size), st);
            }
        }
    }

    void floor() {
        hummock(mat_id(B::SierraSoil), soil);
        constexpr Vec3 colors[] = {{.118f, .101f, .085f}, {.17f, .14f, .112f}, {.092f, .079f, .07f}};
        gravel(6000, .9f * spread, .034f, colors, basalt, lag);
        boulder(seed.child("boulder", 0), Vec3{-.53f, .19f, 0} * spread, .13f, {.108f, .096f, .085f}, basalt, lag);
        boulder(seed.child("boulder", 1), Vec3{.47f, .31f, 0} * spread, .085f, {.139f, .118f, .1f}, basalt, lag);
        boulder(seed.child("boulder", 2), Vec3{.31f, -.55f, 0} * spread, .16f, {.12f, .104f, .09f}, basalt, lag);
        bunchgrass(17, .46f * spread, .78f * spread, .17f, mat_id(B::DryGrass), grass);
        Prototype cast;
        cast.name = "Sagebrush litter";
        auto leaves = strands("Fallen leaves", spent, litter);
        auto sticks = strands("Fallen bark and twigs", fibre, litter);
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 xy = r.disk() * .13f;
            Vec3 d = radial(r.uniform() * kTwoPi);
            Vec3 p{xy.x, xy.y, r.range(.0015f, .006f)};
            bool stick = i % 13 == 0;
            float len = stick ? r.range(.02f, .07f) : r.range(.005f, .013f);
            Vec3 q = p + d * len + up * r.range(-.003f, .005f);
            Vec3 mid = lerp(p, q, .55f) + cross(up, d) * r.range(-.006f, .006f);
            float w = stick ? .0013f : .0021f;
            (stick ? sticks : leaves).add_strand({p, mid, q}, {w * .5f, w, w * .7f}, r.range(-.9f, .9f));
        }
        cast.curves.push_back(std::move(leaves));
        cast.curves.push_back(std::move(sticks));
        auto id = prototype(std::move(cast));
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("litter", i));
            float a = r.uniform() * kTwoPi;
            Vec3 p = ground(radial(a) * (.55f * spread * std::sqrt(r.uniform())));
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.7f, 1.3f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.42f, .82f));
            out.instances[id].add(orient(p, grade(), roll, size), st);
        }
    }

    void build() {
        for (int i = 0; i < variants; ++i)
            shoot(seed.child("shoot", i), i);
        for (int i = 0; i < plumes; ++i)
            plume(seed.child("plume", i));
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
        out.estimated_mass_kg = volume * 680 + double(shoots) * .0009;
        finish(.16f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "big_sagebrush";
    out.category = "vegetation.shrub";
    Sagebrush(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("big_sagebrush", "vegetation.shrub",
                    "Big sagebrush (Artemisia tridentata) with shredding bark and dry seed panicles", generate)
