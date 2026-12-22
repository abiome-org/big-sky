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

struct Creosote : Plot {
    static constexpr int variants = 12;
    PartId stem = out.register_part("Resin-banded stems", "shrub.stem");
    PartId twig = out.register_part("Jointed twigs", "shrub.twig");
    PartId foliage = out.register_part("Resinous leaflets", "shrub.foliage");
    PartId flower = out.register_part("Yellow flowers", "shrub.flower");
    PartId fruit = out.register_part("White seed fuzz", "shrub.fruit");
    PartId soil = out.register_part("Coppice mound", "ground.soil");
    PartId litter = out.register_part("Resin litter", "ground.litter");
    PartId lag = out.register_part("Desert pavement", "ground.rock");
    PartId grass = out.register_part("Dry big galleta", "ground.grass");
    MaterialId bark, joint, resin, petal, fuzz, spent, varnish;
    float height, spread, vigor;
    std::vector<Node> tree;
    struct Bud {
        Vec3 p, d;
        float vigor;
    };
    std::vector<Bud> buds;

    Creosote(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : Plot(out, seed, env) {
        Rng r(seed.child("habit"));
        float tall = r.range(1.85f, 2.15f) * (.72f + .42f * env.age);
        height = clampf(params.get_float("height", tall), .5f, 4);
        float wide = r.range(1.16f, 1.34f);
        spread = clampf(params.get_float("spread", height * wide), .6f, 5);
        vigor = clampf(params.get_float("density", .8f + .55f * env.moisture), .2f, 1.7f);
        bark = dye(B::PonderosaBarkOuter, "Creosote bark", {.092f, .076f, .061f}, .21f, .78f, 130);
        joint = dye(B::WeatheredTimber, "Creosote twig", {.115f, .072f, .041f}, .25f, .62f, 220);
        spent = dye(B::PonderosaNeedleDry, "Shed creosote leaflets", {.135f, .088f, .04f}, .36f, .7f, 260);
        varnish = dye(B::SierraGranite, "Varnished desert pavement", {.11f, .082f, .062f}, .15f, .74f, 80);
        // Species index spectra for Larrea tridentata.
        auto leaf = out.custom_materials.get(mat_id(B::LiveGrass));
        leaf.name = "Resinous creosote leaflet";
        leaf.reflectance = {
            {.05061, .05829, .06853, .12828, .17173, .11832, .09183, .06571, .37293, .51462, .51953, .50708}};
        leaf.transmittance = {
            {.00001, .00006, .00128, .04859, .07316, .03058, .01382, .00104, .2117, .34415, .33976, .33705}};
        leaf.roughness = .34f;
        leaf.coat_weight = .5f;
        leaf.coat_roughness = .24f;
        leaf.combustibility = .73f;
        resin = out.custom_materials.register_material(leaf);
        leaf.name = "Creosote petal";
        leaf.reflectance = Spectrum12::from_rgb_and_nir({.62f, .45f, .025f}, .68f);
        leaf.transmittance = Spectrum12::from_rgb_and_nir({.2f, .13f, .004f}, .25f);
        leaf.roughness = .55f;
        leaf.coat_weight = .05f;
        petal = out.custom_materials.register_material(leaf);
        leaf.name = "Creosote carpel hair";
        leaf.reflectance = Spectrum12::from_rgb_and_nir({.6f, .57f, .49f}, .7f);
        leaf.transmittance = Spectrum12::from_rgb_and_nir({.24f, .22f, .18f}, .25f);
        leaf.roughness = .85f;
        fuzz = out.custom_materials.register_material(leaf);
        mound_radius = .44f * spread;
        mound_height = .13f + .09f * env.age;
        auto& h = out.terrain_hint;
        h.slope_deg = 1.5f;
        h.relief_amplitude = 0;
        h.grass_density = .06f;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 2.6f;
        h.preferred_target_z = .47f * height;
        h.preferred_camera_dist = 2.6f * height;
    }

    struct Face {
        uint32_t a, b, c;
    };

    // Two sickle leaflets fused at the base, like a small open moth.
    static void leaflet(Mesh& m, Vec3 p, Vec3 axis, Vec3 inward, Vec3 face, float len, float width, float tint) {
        uint32_t base = m.positions.size();
        auto put = [&](float x, float t) {
            Vec3 hook = inward * (len * (.3f * t * t - .13f * t));
            vertex(m, p + axis * (len * t) + hook + inward * (.5f * width * x) + face * (.45f * width * x * x),
                   {.5f + .5f * x, .3f + .5f * t}, tint);
        };
        put(0, 0);
        for (auto [t, w] : {std::pair{.28f, .86f}, std::pair{.64f, .8f}})
            for (float x : {-w, 0.f, w})
                put(x, t);
        put(.1f, 1);
        for (auto [a, b, c] : {Face{0, 2, 1}, {0, 3, 2}, {1, 2, 5}, {1, 5, 4}, {2, 3, 6}, {2, 6, 5}, {4, 5, 7}, {5, 6, 7}})
            m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }

    static void blossom(Mesh& m, Vec3 p, Vec3 axis, float size, float phase) {
        Basis f = Basis::from_normal(axis);
        for (int i = 0; i < 5; ++i) {
            Vec3 d = f.to_world(radial(phase + kTwoPi * i / 5));
            Vec3 side = cross(axis, d);
            // Each clawed petal twists nearly edge-on, like a propeller.
            Vec3 broad = normalize(side + axis * .65f);
            uint32_t base = m.positions.size();
            for (auto [t, w] : {std::pair{0.f, .12f}, std::pair{.5f, .46f}, std::pair{.86f, .4f}, std::pair{1.f, .14f}})
                for (float x : {-.5f, .5f})
                    vertex(m, p + d * (size * t) + axis * (.35f * size * t * (1 - .5f * t)) + broad * (size * w * x),
                           {.5f + x, t}, 0);
            for (uint32_t j = 0; j < 6; j += 2)
                m.indices.insert(m.indices.end(), {base + j, base + j + 1, base + j + 3, base + j, base + j + 3, base + j + 2});
        }
    }

    void sprig(Seed key, int variant) {
        Prototype p;
        p.name = "Creosote sprig " + std::to_string(variant);
        auto wood = strands("Jointed twig", joint, twig, Type::RoundBSpline);
        auto hair = strands("Carpel hairs", fuzz, fruit);
        Mesh leaves, petals;
        leaves.default_material = resin;
        leaves.default_part = foliage;
        leaves.double_sided = true;
        petals.default_material = petal;
        petals.default_part = flower;
        petals.double_sided = true;
        Rng r(key);
        float len = r.range(.085f, .135f);
        int forks = r.range_int(2, 4);
        bool fertile = variant < 5;
        for (int k = 0; k <= forks; ++k) {
            Rng f(key.child("fork", k));
            float turn = golden * k + f.range(-.5f, .5f);
            float start = k ? f.range(.12f, .6f) : 0;
            float reach = len * (k ? f.range(.35f, .62f) : 1);
            Vec3 d = k ? normalize(up + radial(turn) * f.range(.5f, 1.05f)) : up;
            Vec3 bow = radial(turn + 1.2f) * f.range(.004f, .015f);
            Vec3 foot = up * (len * start);
            int nodes = std::max(3, int(reach / f.range(.0095f, .0125f)));
            float zig = f.uniform() * kTwoPi;
            auto axis = [&](float t) {
                float kink = .0011f * std::sin(kPi * t * nodes);
                return foot + d * (reach * t) + bow * (t * t) + radial(zig) * kink;
            };
            std::vector<Vec3> line;
            std::vector<float> radii;
            for (int j = 0; j <= nodes; ++j) {
                float t = float(j) / nodes;
                line.push_back(axis(t));
                radii.push_back(lerpf(k ? .0011f : .0016f, .0006f, t));
            }
            wood.add_strand(line, radii, f.range(-.5f, .5f));
            for (int j = 1; j <= nodes; ++j) {
                Rng b(key.child("node", uint64_t(k * 64 + j)));
                float t = float(j) / nodes;
                Basis frame = Basis::from_normal(d);
                // Drought sheds the older pairs from the base of the twig.
                float keep = b.uniform();
                if (keep > (.35f + .75f * t) * vigor)
                    continue;
                for (int s = 0; s < 2; ++s) {
                    Vec3 side = frame.to_world(radial(zig + j * kHalfPi + s * kPi));
                    Vec3 out2 = normalize(d * b.range(.55f, 1.1f) + side);
                    Vec3 across = normalize(cross(out2, d));
                    Vec3 face = cross(across, out2);
                    float size = b.range(.0072f, .0118f) * (1.1f - .25f * t);
                    float tint = b.range(-.6f, .55f) + .35f * t;
                    for (float hand : {-1.f, 1.f}) {
                        Vec3 a = normalize(out2 + across * (hand * .62f));
                        Vec3 in = normalize(out2 * .62f - across * hand);
                        leaflet(leaves, axis(t), a, in, face, size, size * .4f, tint);
                    }
                }
                if (!fertile || b.uniform() > .13f)
                    continue;
                Vec3 side = frame.to_world(radial(zig + j * kHalfPi + 1.2f));
                Vec3 at = axis(t) + normalize(side + d) * .009f;
                wood.add_strand({axis(t), lerp(axis(t), at, .5f), at}, {.0005f, .0005f, .0005f});
                if (variant < 2) {
                    blossom(petals, at, normalize(side + d * .8f), b.range(.0085f, .0112f), b.uniform() * kTwoPi);
                    continue;
                }
                for (int h = 0; h < 34; ++h) {
                    Vec3 n = b.unit_sphere();
                    float reach2 = b.range(.0032f, .0055f);
                    hair.add_strand({at, at + n * (reach2 * .6f), at + n * reach2}, {.0005f, .00035f, .00009f}, 0);
                }
            }
        }
        for (Mesh* m : {&leaves, &petals})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                p.meshes.push_back(std::move(*m));
            }
        p.curves.push_back(std::move(wood));
        if (!hair.empty())
            p.curves.push_back(std::move(hair));
        prototype(std::move(p));
    }

    // Stems fork at narrow angles and straighten toward the light.
    void cane(Seed key, int parent, Vec3 d, float len, int order) {
        Rng r(key);
        int steps = order == 0 ? 7 : order == 1 ? 6 : 4;
        Vec3 p = tree[parent].p;
        float turn = r.uniform() * kTwoPi;
        std::vector<int> path;
        for (int j = 0; j < steps; ++j) {
            Vec3 wander = r.unit_sphere() * (order < 2 ? .115f : .19f);
            float sag = order ? .02f : .055f;
            Vec3 outward = normalize(Vec3{d.x, d.y, 1e-4f});
            d = normalize(d + wander + outward * sag - up * (.04f * env.snow_load));
            p += d * (len / steps);
            tree.push_back({p, parent});
            parent = int(tree.size()) - 1;
            path.push_back(parent);
            if (order >= 2)
                buds.push_back({p, d, .55f + .15f * order});
        }
        bool broken = r.uniform() < .3f * env.wind_damage;
        if (order == 3 || broken)
            return;
        int count = order == 0 ? 3 : order == 1 ? 4 : 3;
        for (int i = 0; i < count; ++i) {
            Rng f(key.child("fork", i));
            int at = i == 0 ? steps - 1 : f.range_int(steps / 2 - 1, steps - 1);
            Vec3 side = Basis::from_normal(d).to_world(radial(turn + golden * i));
            Vec3 lift = up * (.1f * order);
            float open = f.range(.22f, .52f) * (i ? 1 : .45f);
            float reach = len * f.range(.52f, .82f);
            cane(key.child("cane", i), path[at], normalize(d + side * open + lift), reach, order + 1);
        }
    }

    void scaffold() {
        Rng r(seed.child("scaffold"));
        float turn = r.uniform() * kTwoPi;
        int stems = int(r.range(30, 40) * (.72f + .4f * env.age));
        float half = std::atan(.5f * spread / height * 1.12f);
        for (int i = 0; i < stems; ++i) {
            Rng s(seed.child("stem", i));
            float a = turn + golden * i + s.range(-.3f, .3f);
            float t = std::sqrt((i + .5f) / stems);
            // Clonal ramets stand apart around the ageing root crown.
            Vec3 foot = radial(a) * ((.035f + .15f * t * env.age) * std::sqrt(height));
            foot = ground(foot) - up * .09f;
            float tilt = half * (.12f + 1.02f * t) + s.range(-.09f, .09f);
            Vec3 d = normalize(radial(a) * std::sin(tilt) + up * std::cos(tilt));
            tree.push_back({foot});
            int root = int(tree.size()) - 1;
            float reach = height * s.range(.325f, .42f) * (1.06f - .13f * t);
            cane(seed.child("cane", i), root, d, reach, 0);
        }
        thicken(tree, .00175f, 2.5f);
        Rng fate(seed.child("fate"));
        float loss = .012f + .02f * env.age + .3f * env.burn_severity;
        for (auto& n : tree) {
            if (n.parent < 0)
                continue;
            bool starved = n.tier > 5 && n.tier < 19 && fate.uniform() < loss * .5f;
            n.dead = tree[n.parent].dead || starved;
        }
    }

    void wood() {
        Mesh m;
        m.name = "Creosote stems";
        m.default_material = bark;
        m.default_part = stem;
        axes(tree, [&](int id, const std::vector<Ring>& path) {
            Rng r(seed.child("axis", id));
            Vec3 offset = r.unit_sphere() * 21;
            float phase = r.uniform();
            float gap = r.range(.026f, .043f);
            float gross = path[1].r;
            bool gone = tree[id].dead;
            float char_line = env.burn_severity * height * 1.1f;
            int sides = gross > .008f ? 14 : gross > .0035f ? 8 : 5;
            int steps = gross > .008f ? 10 : gross > .0035f ? 7 : 3;
            sheathe(m, path, sides, steps, [&](float a, const Frame& f, Vec3 n) {
                float young = smoothstep(.0065f, .0025f, f.r);
                float grain = fbm(offset + n * 2.3f + up * (f.s * 23), 3);
                // Lac resin collects in swollen black bands at old leaf joints.
                float beat = f.s / (gap * (1 + 1.4f * (1 - young))) + phase;
                float band = 1 - smoothstep(.07f, .2f, std::abs(beat - std::round(beat)) + .12f * grain);
                Skin s;
                s.r = f.r * (1 + .17f * band + .13f * grain);
                Vec3 c = lerp({.122f, .104f, .086f}, {.112f, .064f, .036f}, young) * (1 + .75f * grain);
                c = lerp(c, {.021f, .016f, .012f}, .88f * band);
                if (gone)
                    c = lerp(c, {.2f, .18f, .155f}, .7f);
                c = lerp(c, {.015f, .012f, .01f}, char_line > 0 ? smoothstep(char_line, .4f * char_line, f.p.z) : 0);
                s.color = {c, .06f + 1.35f * c.x};
                return s;
            });
        });
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    void leaf_out() {
        float bare = saturate(1.3f * env.burn_severity);
        // Bloom follows winter rain; fuzz lingers on the bush into autumn.
        float bloom = .06f + .5f * smoothstep(.12f, .27f, env.season) * smoothstep(.46f, .33f, env.season);
        float seedset = .1f + .32f * smoothstep(.28f, .42f, env.season) * smoothstep(.85f, .6f, env.season);
        float top = .1f;
        for (const auto& bud : buds)
            top = std::max(top, bud.p.z);
        size_t at = 0;
        for (size_t i = 0; i < tree.size(); ++i) {
            const Node& n = tree[i];
            if (at >= buds.size() || length_sq(buds[at].p - n.p) > 1e-12f)
                continue;
            const Bud& bud = buds[at++];
            Seed key = seed.child("leafing", i);
            Rng r(key);
            int count = n.tier == 0 ? 2 : 1;
            for (int k = 0; k < count; ++k) {
                float keep = r.uniform();
                float scorch = r.uniform();
                Vec3 wander = r.unit_sphere() * (k || n.tier ? .72f : .2f);
                Vec3 d = normalize(bud.d + wander + up * .25f);
                float size = r.range(.78f, 1.2f);
                float roll = r.uniform() * kTwoPi;
                float light = r.range(.8f, 1.16f);
                float warm = r.range(.84f, 1.07f);
                float show = r.uniform();
                int kind = show < bloom ? r.range_int(0, 1) : show < bloom + seedset ? r.range_int(2, 4) : r.range_int(5, variants - 1);
                float crown = smoothstep(.28f, .62f, n.p.z / top);
                if (n.dead || keep > bud.vigor * crown || scorch < bare * (1.35f - .7f * n.p.z / height))
                    continue;
                InstanceState st;
                st.instance_id = uint32_t(key.value) + k;
                st.tint_scale = Vec3{warm, 1, .85f} * light;
                st.nir_scale = r.range(.92f, 1.05f);
                st.scorch = .3f * bare;
                out.instances[kind].add(orient(n.p - bud.d * .003f, d, roll, size), st);
            }
        }
    }

    void floor() {
        hummock(mat_id(B::GravelRoad), soil);
        constexpr Vec3 colors[] = {{.098f, .069f, .05f}, {.205f, .168f, .13f}, {.063f, .047f, .037f}, {.255f, .223f, .182f}};
        gravel(12000, .9f * spread, .03f, colors, varnish, lag);
        boulder(seed.child("boulder", 0), Vec3{-.47f, .3f, 0} * spread, .12f, {.112f, .08f, .058f}, varnish, lag);
        boulder(seed.child("boulder", 1), Vec3{.51f, .2f, 0} * spread, .09f, {.17f, .134f, .1f}, varnish, lag);
        boulder(seed.child("boulder", 2), Vec3{.22f, -.56f, 0} * spread, .15f, {.092f, .066f, .049f}, varnish, lag);
        bunchgrass(7, .4f * spread, .62f * spread, .2f, mat_id(B::DryGrass), grass);
        Prototype cast;
        cast.name = "Creosote litter";
        auto flakes = strands("Shed leaflets", spent, litter);
        auto sticks = strands("Fallen stems", bark, litter, Type::RoundBSpline);
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 xy = r.disk() * .14f;
            Vec3 d = radial(r.uniform() * kTwoPi);
            Vec3 p{xy.x, xy.y, r.range(.001f, .004f)};
            if (i % 9 == 0) {
                float len = r.range(.04f, .12f);
                Vec3 side = cross(up, d) * r.range(-.012f, .012f);
                sticks.add_strand({p, p + d * (.5f * len) + side + up * .003f, p + d * len}, {.0017f, .0015f, .0008f});
                continue;
            }
            float len = r.range(.005f, .009f);
            flakes.add_strand({p, p + d * (.5f * len) + up * .001f, p + d * len}, {.0006f, .0018f, .0003f}, r.range(-.9f, .9f));
        }
        cast.curves.push_back(std::move(flakes));
        cast.curves.push_back(std::move(sticks));
        auto id = prototype(std::move(cast));
        for (int i = 0; i < 170; ++i) {
            Rng r(seed.child("litter", i));
            float a = r.uniform() * kTwoPi;
            Vec3 p = ground(radial(a) * (.4f * spread * std::sqrt(r.uniform())));
            float roll = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.1f));
            out.instances[id].add(orient(p, grade(), roll, 1), st);
        }
    }

    void build() {
        for (int i = 0; i < variants; ++i)
            sprig(seed.child("sprig", i), i);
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
        out.estimated_mass_kg = volume * 835 + double(shoots) * .0011;
        finish(.2f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "creosote_bush";
    out.category = "vegetation.shrub";
    Creosote(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("creosote_bush", "vegetation.shrub",
                    "Creosote bush (Larrea tridentata) fountaining from a Mojave coppice mound", generate)
