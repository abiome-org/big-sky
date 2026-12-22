#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;
using Node = TubeGraph::Node;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
Vec3 heading(Rng &r) {
    return radial(r.uniform() * kTwoPi);
}

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char *name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mesh surface(const char *name, MaterialId mat, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    return m;
}

// B-spline ends stop a sixth of a span short of their last control point.
// Overshoot both ends so fine wood stays seated in its parent.
void twig(CurveSet &c, std::vector<Vec3> line, const std::vector<float> &radii, float tint = 0) {
    size_t n = line.size() - 1;
    Vec3 head = (line[0] - line[1]) * .22f, tail = (line[n] - line[n - 1]) * .22f;
    line[0] += head;
    line[n] += tail;
    c.add_strand(line, radii, tint);
}

// Split the graph into continuous growth axes. Laterals begin with the
// parent node so that their first ring is buried in the older wood.
std::vector<std::vector<int>> growth_axes(const TubeGraph &tree) {
    int n = tree.nodes.size();
    std::vector<int> next(n, -1);
    for (int i = 0; i < n; ++i) {
        int p = tree.nodes[i].parent;
        if (p >= 0 && (next[p] < 0 || tree.nodes[i].radius > tree.nodes[next[p]].radius)) next[p] = i;
    }
    std::vector<std::vector<int>> axes;
    for (int i = 0; i < n; ++i) {
        int p = tree.nodes[i].parent;
        if (p >= 0 && next[p] == i) continue;
        auto &axis = axes.emplace_back();
        if (p >= 0) axis.push_back(p);
        for (int j = i; j >= 0; j = next[j])
            axis.push_back(j);
    }
    return axes;
}

struct Skin {
    float lift = 0; // metres outward
    Vec4 pigment;   // linear RGB, 850 nm
    float ao = 1, jitter = 0;
};

struct Site {
    Vec3 p, dir; // undisplaced surface point and outward normal
    float angle, s, radius;
    bool lateral;
};

struct SweepSpec {
    int sides;           // power of two at the widest ring
    float pitch, finest; // ring spacing in radii, and its floor in metres
    float widest;        // radius carrying the full side count
};

// Continuous displaced tube. The side count halves as the axis tapers and
// adjacent rings are zipped together, so bark relief never opens a crack.
template <class F>
void sweep(Mesh &m, const std::vector<Node> &path, bool lateral, const SweepSpec &spec, F &&skin) {
    struct Ring {
        uint32_t start = 0;
        int sides = 0;
    } last;
    Vec3 tangent{1, 0, 0}, previous;
    float s = 0;
    auto direction = [&](size_t i) {
        Vec3 a = path[i ? i - 1 : 0].pos, b = path[std::min(i + 1, path.size() - 1)].pos;
        return normalize(b - a);
    };
    for (size_t k = 0; k + 1 < path.size(); ++k) {
        const Node &a = path[k], &b = path[k + 1];
        float r0 = lateral && k == 0 ? std::min(a.radius, b.radius * 1.32f) : a.radius;
        float span = length(b.pos - a.pos);
        Vec3 da = direction(k) * span, db = direction(k + 1) * span;
        int samples = std::max(1, int(std::ceil(span / std::max(spec.finest, spec.pitch * b.radius))));
        for (int j = last.sides ? 1 : 0; j <= samples; ++j) {
            float t = float(j) / samples, t2 = t * t, t3 = t2 * t;
            Vec3 c = a.pos * (2 * t3 - 3 * t2 + 1) + da * (t3 - 2 * t2 + t) + b.pos * (3 * t2 - 2 * t3) +
                     db * (t3 - t2);
            Vec3 n = normalize((a.pos - b.pos) * (6 * t2 - 6 * t) + da * (3 * t2 - 4 * t + 1) +
                               db * (3 * t2 - 2 * t));
            tangent = tangent - n * dot(n, tangent);
            tangent = length(tangent) > .05f ? normalize(tangent) : Basis::from_normal(n).tangent;
            Vec3 bitangent = cross(n, tangent);
            if (last.sides) s += length(c - previous);
            previous = c;
            float r = lerpf(r0, b.radius, t);
            Ring ring{uint32_t(m.positions.size()), spec.sides};
            for (float w = spec.widest; ring.sides > 8 && r < w * .5f; w *= .5f)
                ring.sides /= 2;
            for (int i = 0; i < ring.sides; ++i) {
                float angle = kTwoPi * i / ring.sides;
                Vec3 dir = tangent * std::cos(angle) + bitangent * std::sin(angle);
                Skin x = skin(Site{c + dir * r, dir, angle, s, r, lateral});
                Vec3 p = c + dir * std::max(.0006f, r + x.lift);
                m.positions.push_back(p);
                m.vertex_albedo.push_back(x.pigment);
                SurfaceAttrs attr;
                attr.ao = x.ao;
                attr.curvature = 1.1f * (x.ao - .72f);
                attr.height_above_ground = p.z;
                attr.sky_exposure = saturate(.56f + .44f * dir.z);
                attr.drip_factor = .5f * (1 - x.ao);
                attr.color_jitter = clampf(x.jitter, -1, 1);
                m.attrs.push_back(attr);
            }
            if (last.sides) {
                int i = 0, q = 0;
                while (i < last.sides || q < ring.sides) {
                    uint32_t u = last.start + i % last.sides, v = ring.start + q % ring.sides;
                    if ((i + 1) * ring.sides <= (q + 1) * last.sides)
                        m.indices.insert(m.indices.end(), {u, last.start + ++i % last.sides, v});
                    else
                        m.indices.insert(m.indices.end(), {u, ring.start + ++q % ring.sides, v});
                }
            }
            last = ring;
        }
        m.face_parts.resize(m.triangle_count(), b.part);
    }
    uint32_t apex = m.positions.size();
    m.positions.push_back(path.back().pos);
    m.vertex_albedo.push_back(m.vertex_albedo.back());
    m.attrs.push_back(m.attrs.back());
    for (int i = 0; i < last.sides; ++i)
        m.indices.insert(m.indices.end(), {last.start + i, last.start + (i + 1) % last.sides, apex});
    m.face_parts.resize(m.triangle_count(), path.back().part);
}

struct Plot {
    Vec4 core, edge; // soil pigment beside the bole and where it meets terrain
    float radius, mound, relief;
};

// Shared ground works: soil drape, stones and dry grass on the terrain plane.
struct Grounds {
    AssetGeometry &out;
    Seed seed;
    Vec3 normal;

    Grounds(AssetGeometry &out, Seed seed, float slope) : out(out), seed(seed) {
        // The renderer seeds terrain relief separately. A pure plane lets every
        // root, stone and leaf seat exactly.
        out.terrain_hint.slope_deg = slope;
        out.terrain_hint.relief_amplitude = 0;
        normal = normalize(cross(at({1, 0, 0}), at({0, 1, 0})));
    }

    Vec3 at(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
        return p;
    }

    uint32_t prototype(Prototype p) const {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void add(uint32_t id, Vec3 p, Vec3 axis, float roll, float scale, Vec3 tint) const {
        InstanceState st;
        st.tint_scale = tint;
        st.instance_id = uint32_t(out.instances[id].count() + 1);
        out.instances[id].add(orient(p, axis, roll, scale), st);
    }

    // Density falls to nothing at a wandering limit, so no disc edge shows.
    Vec3 strew(Rng &r, float inner, float outer) const {
        Vec3 d = heading(r);
        float u = r.uniform();
        float rim = outer * (.92f + .6f * fbm(d * 1.9f, 3));
        return at(d * (inner + std::max(0.f, rim - inner) * (1 - std::sqrt(1 - u))));
    }

    // The rim converges on the terrain's own soil colour and dives under it.
    void drape(const Plot &plot, MaterialId soil, PartId part) const {
        Mesh m = surface("Soil drape", soil, part);
        constexpr int rings = 84, sides = 168;
        Vec3 offset = Rng(seed.child("drape")).unit_sphere() * 23;
        for (int j = 0; j <= rings; ++j) {
            float t = float(j) / rings;
            for (int i = 0; i < sides; ++i) {
                Vec3 d = radial(kTwoPi * i / sides);
                float rim = plot.radius *
                            (.79f + .42f * fbm(d * 1.7f + offset, 3) + .07f * gradient_noise(d * 9 + offset));
                Vec3 p = at(d * (rim * std::pow(t, 1.25f)));
                float patch = fbm(p * 1.3f + offset, 4), clod = fbm(p * 7.3f + offset, 3);
                float fade = 1 - smoothstep(.22f, .96f, t + .3f * patch);
                p.z += plot.mound * std::exp(-9 * t * t) + fade * plot.relief * (.6f + patch + .55f * clod) +
                       .004f - .05f * smoothstep(.86f, 1, t);
                m.positions.push_back(p);
                m.vertex_albedo.push_back(plot.edge +
                                          (plot.core + plot.edge * -1) * saturate(fade * (1 + .6f * clod)));
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.color_jitter = clampf(patch + .8f * clod, -1, 1);
                m.attrs.push_back(a);
            }
            for (uint32_t i = 0; j && i < sides; ++i) {
                uint32_t a = (j - 1) * sides + i, b = (j - 1) * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a, a + sides, b + sides, a, b + sides, b});
            }
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Angular fragments bounded by joints. Lichen and dust settle on the
    // upward faces while the buried base keeps the colour of the soil.
    std::array<uint32_t, 5> stones(MaterialId mat, PartId part, Vec4 pale, Vec4 dark, Vec4 soil) const {
        std::array<uint32_t, 5> ids;
        for (int k = 0; k < 5; ++k) {
            Seed key = seed.child("stone shape", k);
            Rng r(key);
            RockOptions opt;
            opt.material = mat;
            opt.part = part;
            opt.subdivisions = 4;
            opt.fracture_planes = 15;
            opt.fracture_strength = .5f;
            opt.ridge_strength = .12f;
            opt.micro_roughness = .03f;
            float wide = r.range(.62f, .94f), tall = r.range(.42f, .72f);
            Mesh m = geom_ops::make_displaced_rock(key, {1, wide, tall}, opt);
            Vec3 offset = r.unit_sphere() * 31;
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                float bed = fbm(p * Vec3{2.1f, 2.1f, 5.7f} + offset, 4);
                float stain = smoothstep(.02f, .42f, fbm(p * 4.3f + offset, 4));
                float buried = 1 - smoothstep(-.3f, .16f, p.z + .2f * bed);
                Vec4 c = pale + (dark + pale * -1) * saturate(.34f + bed + .55f * stain);
                m.vertex_albedo.push_back(c + (soil + c * -1) * (.8f * buried));
                m.attrs[i].color_jitter = clampf(1.5f * bed, -1, 1);
                m.attrs[i].sky_exposure = saturate(.5f + .5f * m.normals[i].z);
                m.attrs[i].height_above_ground = 1;
            }
            Prototype p;
            p.name = "Stone";
            p.meshes.push_back(std::move(m));
            ids[k] = prototype(std::move(p));
        }
        return ids;
    }

    std::array<uint32_t, 4> tussocks(MaterialId straw, PartId part, float len, int blades) const {
        std::array<uint32_t, 4> ids;
        for (int k = 0; k < 4; ++k) {
            Seed key = seed.child("tussock", k);
            auto c = strands("Bunchgrass", straw, part);
            for (int i = 0; i < blades; ++i) {
                Rng r(key.child("culm", i));
                Vec3 d = heading(r);
                float t = std::sqrt(r.uniform()), h = len * r.range(.45f, 1.1f);
                float splay = r.range(.12f, .82f), tint = r.range(-.9f, .6f);
                Vec3 p = d * (t * .3f * len) - up * .015f;
                Vec3 lean = d * (h * splay * (.35f + t));
                float sag = 1 - .5f * t * splay;
                c.add_strand({p, p + up * (h * .5f) + lean * .22f, p + up * (h * .86f * sag) + lean * .62f,
                              p + up * (h * sag) + lean},
                             {.0015f, .0012f, .0009f, .0001f}, tint);
            }
            Prototype p;
            p.name = "Bunchgrass";
            p.curves.push_back(std::move(c));
            ids[k] = prototype(std::move(p));
        }
        return ids;
    }
};

void trim(AssetGeometry &out) {
    auto mesh = [](Mesh &m) {
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.tangents = {};
        m.uvs = {};
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
    };
    auto curve = [](CurveSet &c) {
        c.vertices.shrink_to_fit();
        c.indices.shrink_to_fit();
        c.vertex_tints.shrink_to_fit();
        c.vertex_v.shrink_to_fit();
    };
    for (auto &m : out.meshes)
        mesh(m);
    for (auto &c : out.curves)
        curve(c);
    for (auto &p : out.prototypes) {
        for (auto &m : p.meshes)
            mesh(m);
        for (auto &c : p.curves)
            curve(c);
    }
    for (auto &g : out.instances) {
        g.transforms.shrink_to_fit();
        g.states.shrink_to_fit();
    }
}

struct Joshua {
    static constexpr int rosettes = 6, shags = 5;
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    PartId bole = out.register_part("Corky bole", "tree.trunk");
    PartId root = out.register_part("Fibrous root collar", "tree.root");
    PartId limb = out.register_part("Dichotomous arms", "tree.branch");
    PartId foliage = out.register_part("Dagger rosettes", "tree.foliage");
    PartId skirt = out.register_part("Reflexed dead leaves", "tree.deadwood");
    PartId fibre_part = out.register_part("Bark fibre", "tree.bark");
    PartId fruit = out.register_part("Panicles", "tree.fruit");
    PartId litter = out.register_part("Shed daggers", "ground.litter");
    PartId soil = out.register_part("Alluvial sand", "ground.soil");
    PartId stone = out.register_part("Desert pavement", "ground.rock");
    PartId grass = out.register_part("Galleta grass", "ground.grass");
    PartId shrub = out.register_part("Blackbrush", "vegetation.shrub");
    MaterialId bark, fibre, leaf, dead, bract, capsule_mat, sand, varnish, straw, brush_wood, brush_leaf;
    Grounds site;
    TubeGraph tree;
    float height, girth, phase;
    Vec3 lean;
    struct Tip {
        int node;
        Vec3 dir;
        float vigor;
    };
    std::vector<Tip> tips;

    Joshua(AssetGeometry &asset, Seed key, const AssetParams &params, const EnvState &state)
        : out(asset), seed(key), env(state), site(asset, key.child("ground"), 1.8f) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(6.f, 7.f) * (.55f + .7f * env.age)), 2, 12);
        girth = .5f * clampf(params.get_float("dbh", height * r.range(.078f, .088f)), .16f, 1.2f);
        phase = r.uniform() * kTwoPi;
        lean = heading(r) * (.09f + .35f * env.wind_damage);
        tree.name = "Yucca brevifolia";
        materials();
    }

    void materials() {
        auto &lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Joshua tree cork";
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .112f, .085f}, .26f);
        m.density_kg_m3 = 480;
        m.roughness = .94f;
        m.bump_scale = 49;
        m.bump_strength = .7f;
        m.weathering_tint = {.135f, .118f, .095f};
        bark = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Yucca bark fibre";
        m.reflectance = Spectrum12::from_rgb_and_nir({.222f, .175f, .127f}, .36f);
        fibre = lib.register_material(m);
        m.name = "Reflexed dead dagger";
        m.reflectance = Spectrum12::from_rgb_and_nir({.272f, .215f, .148f}, .42f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.02f, .014f, .008f}, .06f);
        m.roughness = .74f;
        m.weathering_tint = {.2f, .182f, .152f};
        dead = lib.register_material(m);

        // Thick sclerophyll blades pass almost no light.
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Joshua tree dagger";
        m.reflectance = {{.045f, .05f, .056f, .098f, .124f, .1f, .08f, .056f, .27f, .455f, .475f, .44f}};
        m.transmittance = {{0, 0, .001f, .008f, .013f, .007f, .004f, .001f, .045f, .08f, .085f, .08f}};
        m.roughness = .44f;
        m.coat_weight = .24f;
        m.coat_roughness = .36f;
        m.bump_scale = 260;
        m.bump_strength = .05f;
        m.moisture_darkening = .08f;
        m.weathering_tint = {.15f, .135f, .09f};
        leaf = lib.register_material(m);
        m.name = "Blackbrush leaves";
        m.reflectance = {{.055f, .06f, .066f, .096f, .118f, .104f, .092f, .075f, .22f, .34f, .36f, .35f}};
        m.coat_weight = .05f;
        m.roughness = .7f;
        brush_leaf = lib.register_material(m);

        bool bloom = flowering();
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Panicle bracts";
        m.reflectance =
            Spectrum12::from_rgb_and_nir(bloom ? Vec3{.32f, .33f, .19f} : Vec3{.24f, .16f, .09f}, .45f);
        bract = lib.register_material(m);
        m = lib.get(mat_id(B::DefaultNeutral));
        m.name = bloom ? "Waxy tepals" : "Indehiscent capsule";
        m.reflectance = Spectrum12::from_rgb_and_nir(bloom ? Vec3{.56f, .57f, .42f} : Vec3{.27f, .18f, .1f},
                                                     bloom ? .7f : .4f);
        m.roughness = .52f;
        capsule_mat = lib.register_material(m);

        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Mojave alluvium";
        sand = lib.register_material(m);
        m.name = "Varnished pavement stone";
        m.density_kg_m3 = 2650;
        m.roughness = .72f;
        varnish = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Big galleta";
        m.reflectance = Spectrum12::from_rgb_and_nir({.37f, .3f, .17f}, .46f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Blackbrush stems";
        m.reflectance = Spectrum12::from_rgb_and_nir({.13f, .112f, .095f}, .25f);
        brush_wood = lib.register_material(m);
    }

    bool flowering() const { return env.season > .12f && env.season < .36f; }

    int node(int parent, Vec3 p, float r, PartId part, uint8_t order) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    // An arm forks only after its tip flowers or is killed. Every fork ends
    // straight growth, which gives the crooked, candelabra-like outline.
    void arm(Seed key, int at, Vec3 dir, float len, float width, int depth) {
        Rng r(key);
        Vec3 p = tree.nodes[at].pos;
        constexpr int steps = 5;
        float curl = r.range(.1f, .24f);
        for (int j = 1; j <= steps; ++j) {
            Vec3 kink = r.unit_sphere();
            dir = normalize(dir + kink * .19f + up * (curl - .22f * env.snow_load));
            p += dir * (len / steps);
            at = node(at, p, width * (1 - .045f * j), limb, depth);
        }
        float next = height * r.range(.105f, .175f) * (1 - .06f * depth);
        float stop = r.uniform(), room = (height * .965f - p.z) / next;
        bool lost = depth > 1 && stop < .35f * env.wind_damage;
        if (lost) return;
        if (depth >= 5 || room < .5f || (depth >= 3 && stop < .22f)) {
            tips.push_back({at, dir, r.range(.86f, 1.12f)});
            return;
        }
        int forks = r.chance(depth < 3 ? .34f : .14f) ? 3 : 2;
        Basis b = Basis::from_normal(dir);
        float roll = r.uniform() * kTwoPi;
        for (int i = 0; i < forks; ++i) {
            Seed child = key.child("fork", i);
            Rng f(child);
            float open = f.range(.68f, 1.35f), turn = roll + kTwoPi * i / forks + f.range(-.35f, .35f);
            Vec3 d = dir * std::cos(open) + b.to_world(radial(turn)) * std::sin(open);
            d.z = std::max(d.z, -.12f);
            Vec3 outward = Vec3{p.x, p.y, 0} * (.05f / std::max(.3f, girth));
            float reach = next * f.range(.8f, 1.2f), girth_ = width * f.range(.8f, .92f);
            arm(child, at, normalize(d + outward * .4f), reach, girth_, depth + 1);
        }
    }

    void trunk() {
        float fork = height * Rng(seed.child("fork")).range(.27f, .34f);
        int at = -1;
        for (int i = 0; i <= 14; ++i) {
            float z = lerpf(-.4f, fork, i / 14.f), t = std::max(0.f, z) / fork;
            Vec3 p = up * z + lean * (fork * t * t * 1.6f) + radial(phase) * (.05f * fork * std::sin(4 * t));
            float r = girth * (1 - .3f * t + .42f * std::exp(-z / (.55f * girth)));
            at = node(at, p, std::min(r, 1.55f * girth), bole, 0);
        }
        Vec3 dir = normalize(tree.nodes[at].pos - tree.nodes[at - 1].pos);
        constexpr int count = 4;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("arm", i);
            Rng r(key);
            float rise = r.range(.55f, 1.1f), veer = r.range(-.4f, .4f), len = height * r.range(.14f, .2f),
                  width = girth * r.range(.47f, .55f);
            Vec3 d = normalize(dir * rise + radial(phase + kTwoPi * i / 3 + veer) * (i == 3 ? .25f : 1.f));
            // A lone arm on the bole marks an early injury.
            int base = i == 2 ? at - 4 : at;
            arm(key, base, d, len, width, 1);
        }
    }

    // Stiff, channelled, sharp-pointed blade with a broad clasping base.
    static void dagger(Mesh &m, Vec3 foot, Vec3 axis, Vec3 normal, float len, float width, float bend,
                       float tint) {
        Vec3 side = normalize(cross(normal, axis));
        normal = cross(axis, side);
        constexpr std::array<Vec2, 5> outline{{{0, 1.35f}, {.12f, .92f}, {.45f, 1}, {.8f, .58f}, {1, .04f}}};
        for (int j = 0; j < int(outline.size()); ++j) {
            float t = outline[j].x, w = .5f * width * outline[j].y;
            Vec3 c = foot + axis * (len * t) + normal * (bend * len * t * t), lift = normal * (.42f * w);
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {c - side * w + lift, c, c + side * w + lift});
            SurfaceAttrs a;
            a.color_jitter = clampf(tint + .35f * t, -1, 1);
            a.sky_exposure = .8f;
            a.ao = .55f + .45f * smoothstep(0, .3f, t);
            // Pale horny margins and a russet terminal spine.
            SurfaceAttrs rim = a;
            rim.color_jitter = clampf(a.color_jitter + .6f, -1, 1);
            m.attrs.insert(m.attrs.end(), {rim, a, rim});
            if (!j) continue;
            for (uint32_t i = k - 3; i < k - 1; ++i)
                m.indices.insert(m.indices.end(), {i, i + 3, i + 1, i + 1, i + 3, i + 4});
        }
    }

    // Phyllotactic rosette. The origin is the living tip, blades clothe the
    // last few decimetres below it and swing from erect to reflexed with age.
    void rosette(int k) {
        Seed key = seed.child("rosette", k);
        Rng r(key);
        Prototype p;
        p.name = "Dagger rosette " + std::to_string(k);
        Mesh live = surface("Live daggers", leaf, foliage), old = surface("Withering daggers", dead, skirt);
        int count = 165 + 12 * k;
        float stalk = r.range(.21f, .28f), reach = r.range(.28f, .335f), core = .045f;
        for (int i = 0; i < count; ++i) {
            Rng g(key.child("blade", i));
            float t = float(i) / count; // 0 at the bud, 1 at the oldest blade
            Vec3 d = radial(i * golden + g.range(-.12f, .12f));
            float tilt = lerpf(.06f, 2.05f, std::pow(t, .8f)) + g.range(-.13f, .13f);
            Vec3 axis = up * std::cos(tilt) + d * std::sin(tilt);
            Vec3 foot = up * (.02f - stalk * std::pow(t, 1.15f)) + d * (core * std::min(1.f, .25f + 2.2f * t));
            float len =
                reach * (.62f + .42f * std::sin(kPi * std::min(1.f, .16f + .75f * t))) * g.range(.88f, 1.1f);
            float width = g.range(.0125f, .0165f), bend = g.range(-.06f, .05f),
                  tint = g.range(-.7f, .5f) - .3f * t;
            bool dry = g.chance(smoothstep(.84f, 1, t));
            dagger(dry ? old : live, foot, axis, up - axis * axis.z + d * -.01f, len, width, bend, tint);
        }
        for (Mesh *m : {&live, &old})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                p.meshes.push_back(std::move(*m));
            }
        site.prototype(std::move(p));
    }

    // A 15 cm collar of dead blades folded back against the arm.
    void shag(int k) {
        Seed key = seed.child("shag", k);
        Prototype p;
        p.name = "Dead leaf skirt " + std::to_string(k);
        Mesh m = surface("Dead daggers", dead, skirt);
        for (int i = 0; i < 74; ++i) {
            Rng g(key.child("blade", i));
            Vec3 d = radial(i * golden + g.range(-.2f, .2f));
            float flare = g.range(.05f, .42f), slide = g.range(-.08f, .08f);
            if (g.chance(.12f)) flare += g.range(.2f, .6f);
            Vec3 side = cross(up, d) * g.range(-.22f, .22f);
            Vec3 axis = normalize(d * std::sin(flare) - up * std::cos(flare) + side);
            Vec3 foot = d * .97f * .1f + up * slide;
            float len = g.range(.15f, .27f), width = g.range(.009f, .0145f), bend = g.range(-.12f, .16f),
                  tint = g.range(-1, .8f);
            dagger(m, foot, axis, normalize(d + up * .3f), len, width, bend, tint);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        site.prototype(std::move(p));
    }

    // Waxy bells in spring, spongy hanging capsules for the rest of the year.
    uint32_t panicle() {
        Prototype p;
        p.name = "Panicle";
        auto stem = strands("Panicle axis", bract, fruit, Type::RoundBSpline);
        Mesh pods = surface("Panicle units", capsule_mat, fruit);
        float len = .33f;
        twig(stem, {{}, up * (.3f * len), up * (.65f * len), up * len}, {.013f, .011f, .008f, .004f});
        for (int i = 0; i < 38; ++i) {
            Rng g(seed.child("floret", i));
            float t = .22f + .78f * i / 38.f, crown_ = std::sin(kPi * std::min(1.f, .25f + .7f * t));
            Vec3 d = normalize(radial(i * golden) + up * g.range(.1f, .7f));
            Vec3 foot = up * (len * t), end = foot + d * (.075f * crown_ * g.range(.8f, 1.2f));
            stem.add_strand({foot, end}, {.0036f, .0028f});
            float roll = g.uniform() * kTwoPi, size = g.range(.85f, 1.15f);
            Mat4 xf = orient(end, d + up * (flowering() ? .3f : -.25f), roll, size);
            constexpr int sides = 9, rings = 7;
            uint32_t base = pods.positions.size();
            float tint = g.range(-.8f, .8f);
            for (int j = 0; j <= rings; ++j)
                for (int q = 0; q < sides; ++q) {
                    float a = kPi * j / rings, angle = kTwoPi * q / sides;
                    float rib = 1 + .09f * std::cos(3 * angle);
                    pods.positions.push_back(xf.transform_point(radial(angle) * (.0165f * rib * std::sin(a)) +
                                                                up * (.027f * (1 - std::cos(a)))));
                    SurfaceAttrs at;
                    at.color_jitter = tint;
                    at.ao = .8f;
                    pods.attrs.push_back(at);
                    if (!j) continue;
                    uint32_t u = base + (j - 1) * sides + q, v = base + (j - 1) * sides + (q + 1) % sides;
                    pods.indices.insert(pods.indices.end(), {u, v, v + sides, u, v + sides, u + sides});
                }
        }
        geom_ops::compute_normals(pods);
        p.meshes.push_back(std::move(pods));
        p.curves.push_back(std::move(stem));
        return site.prototype(std::move(p));
    }

    float scorch(Vec3 p) const { return saturate(1.8f * env.burn_severity - p.z / height); }

    void clothe() {
        uint32_t bloom = panicle();
        // Distance along the wood from each node to its nearest living tip.
        std::vector<float> below(tree.nodes.size(), 1e9f);
        for (auto &t : tips)
            below[t.node] = 0;
        for (int i = int(tree.nodes.size()) - 1; i > 0; --i) {
            int p = tree.nodes[i].parent;
            if (p >= 0) below[p] = std::min(below[p], below[i] + length(tree.nodes[i].pos - tree.nodes[p].pos));
        }
        for (size_t i = 0; i < tips.size(); ++i) {
            Rng r(seed.child("tip", i));
            const Tip &t = tips[i];
            Vec3 p = tree.nodes[t.node].pos;
            float fire = scorch(p), hue = r.uniform(), light = r.range(.84f, 1.14f),
                  roll = r.uniform() * kTwoPi;
            float fertile = r.uniform();
            Vec3 tint = lerp({.93f, 1, .98f}, {1.13f, 1.02f, .84f}, hue) * light;
            tint = lerp(tint, {1.7f, .95f, .55f}, fire);
            site.add(r.range_int(0, rosettes - 1), p + t.dir * .1f, t.dir, roll, t.vigor, tint);
            if (fertile < .16f * env.age * (flowering() ? 2.4f : 1.f) * (1 - fire))
                site.add(bloom, p + t.dir * .1f, normalize(t.dir + up * .3f), roll, r.range(.8f, 1.15f),
                         Vec3(light));
        }
        for (int i = 1; i < int(tree.nodes.size()); ++i) {
            const Node &n = tree.nodes[i];
            if (n.part != limb) continue;
            const Node &a = tree.nodes[n.parent];
            // Skirts persist for decades until wind, fire or climbing animals
            // strip them, so each arm keeps a different length.
            float keep =
                height * (.13f + .13f * value_noise(n.pos * 1.1f + Vec3(3))) * (1 - .55f * env.wind_damage);
            float span = length(n.pos - a.pos);
            int rows = std::max(1, int(std::round(span / .075f)));
            for (int j = 0; j < rows; ++j) {
                Rng r(seed.child("skirt", i).child(j));
                float t = (j + r.uniform()) / rows, from_tip = below[i] + span * (1 - t), drop = r.uniform();
                float roll = r.uniform() * kTwoPi, shade = r.range(.6f, 1.12f), squash = r.range(.92f, 1.12f);
                if (drop < smoothstep(.62f * keep, 1.25f * keep, from_tip) || scorch(n.pos) > .25f + .5f * drop)
                    continue;
                Vec3 p = lerp(a.pos, n.pos, t), dir = normalize(n.pos - a.pos);
                float size = lerpf(a.radius, n.radius, t) / .1f;
                float grey = smoothstep(.1f * height, .3f * height, from_tip);
                Vec3 tint = lerp({1.05f, .97f, .86f}, {.72f, .74f, .78f}, grey) * shade;
                site.add(rosettes + r.range_int(0, shags - 1), p, dir, roll, clampf(size * squash, .7f, 1.7f),
                         tint);
            }
        }
    }

    // Corky blocks between deep crossing furrows, roughened by leaf-base scars.
    Skin cork(const Site &x, Vec3 offset) const {
        float r = std::max(.05f, x.radius);
        Vec3 q = radial(x.angle + .25f * x.s) * (r * 15) + up * (x.s * 7.2f) + offset;
        float warp = gradient_noise(q * .5f), fray = gradient_noise(q * Vec3{4.1f, 4.1f, 1.3f});
        Vec2 cell = worley_noise(q + Vec3(.8f * warp));
        float cleft = 1 - smoothstep(.05f, .4f, cell.y - cell.x);
        float scale = std::sin(x.s * 118 + 3 * warp + 2.2f * std::sin(x.angle * 7 + offset.x));
        Skin k;
        k.lift = std::min(.034f, .17f * r) * (.34f * fray - cleft + .3f + .07f * scale) +
                 r * .13f * fbm(x.p * 3 + offset, 3);
        k.ao = 1 - .68f * cleft;
        float bleach = smoothstep(-.3f, .5f, fbm(x.p * 4 + offset, 3) + .35f * fray + .2f * x.dir.z);
        Vec4 c = Vec4{.098f, .073f, .053f, .2f} + Vec4{.095f, .083f, .07f, .1f} * bleach;
        c = c + (Vec4{.034f, .023f, .016f, .085f} + c * -1) * (.85f * cleft);
        if (env.burn_severity > 0) {
            float line = height * env.burn_severity * (.4f + .7f * value_noise(x.p * Vec3{2, 2, .7f}));
            float f = 1 - smoothstep(line * .82f, line, x.p.z);
            c = c + (Vec4{.014f, .012f, .011f, .022f} + c * -1) * (f * .96f);
        }
        float dust = .55f * (1 - smoothstep(.02f, .4f, x.p.z));
        k.pigment = c + (Vec4{.2f, .152f, .108f, .27f} + c * -1) * dust;
        k.jitter = .8f * fray + .6f * warp;
        return k;
    }

    void timber() {
        Mesh m = surface("Joshua tree wood", bark, bole);
        auto fuzz = strands("Frayed bark fibre", fibre, fibre_part);
        auto axes = growth_axes(tree);
        for (size_t a = 0; a < axes.size(); ++a) {
            std::vector<Node> path;
            for (int id : axes[a])
                path.push_back(tree.nodes[id]);
            Vec3 offset = Rng(seed.child("grain", a)).unit_sphere() * 40;
            size_t first = m.positions.size();
            SweepSpec spec{160, .19f, .023f, girth};
            bool foot = path[0].parent < 0;
            sweep(m, path, !foot, spec, [&](const Site &x) {
                Skin s = cork(x, offset);
                if (foot)
                    s.lift += .2f * girth * std::exp(-2.8f * std::max(0.f, x.p.z) / girth) *
                              std::cos(7 * x.angle + phase);
                return s;
            });
            size_t count = (m.positions.size() - first) / 9;
            for (size_t i = 0; i < count; ++i) {
                Rng r(seed.child("fuzz", a).child(i));
                size_t v = first + r.range_int(0, int(m.positions.size() - first) - 1);
                float burnt = scorch(m.positions[v]);
                if (m.attrs[v].ao < .75f || r.chance(burnt)) continue;
                Vec3 p = m.positions[v], stray = r.unit_sphere();
                float len = r.range(.025f, .11f), tint = r.range(-.95f, .5f), w = r.range(.0009f, .0028f);
                Vec3 d = normalize(stray * .55f - up);
                fuzz.add_strand(
                    {p - d * (.25f * len), p + d * (.35f * len) + stray * .004f, p + d * (.75f * len)},
                    {w, w, .1f * w}, tint);
            }
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(fuzz));
    }

    void roots() {
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("root", i));
            Vec3 d = radial(phase + kTwoPi * i / 9 + r.range(-.2f, .2f));
            float reach = girth * r.range(.7f, 1.6f), width = girth * r.range(.1f, .19f);
            int at = 1;
            for (int j = 1; j <= 5; ++j) {
                float t = j / 5.f;
                Vec3 p = site.at(d * (girth * 1.05f + reach * t));
                p.z += .2f * girth * std::exp(-4 * t) - .13f * smoothstep(.3f, 1, t);
                at = node(at, p, width * (1 - .7f * t), root, 9);
            }
        }
    }

    void shrubs(float reach) {
        Prototype p;
        p.name = "Blackbrush";
        auto wood = strands("Intricate stems", brush_wood, shrub, Type::RoundBSpline);
        auto leaves = strands("Fascicled leaves", brush_leaf, shrub);
        for (int i = 0; i < 64; ++i) {
            Rng r(seed.child("cane", i));
            Vec3 d = normalize(radial(i * golden) * std::sqrt((i + .5f) / 64) * 1.7f + up * .8f),
                 kink = r.unit_sphere();
            float len = r.range(.2f, .34f);
            Vec3 mid = d * (.5f * len) + kink * .03f, tip = d * len;
            twig(wood, {up * -.02f, mid, tip}, {.0042f, .003f, .0014f});
            for (int j = 0; j < 9; ++j) {
                Vec3 stray = r.unit_sphere();
                Vec3 foot = lerp(mid, tip, r.uniform()), side = normalize(d + stray * 1.4f),
                     end = foot + side * r.range(.03f, .085f);
                wood.add_strand({foot, end}, {.0014f, .0006f});
                for (int q = 0; q < 9; ++q) {
                    Vec3 s = r.unit_sphere(), b = lerp(foot, end, (q + 1) / 9.f);
                    leaves.add_strand({b, b + s * .004f, b + s * .0095f}, {.0004f, .0014f, .0003f},
                                      r.range(-.8f, .7f));
                }
            }
        }
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(leaves));
        auto id = site.prototype(std::move(p));
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("brush", i));
            float angle = phase + i * golden, dist = reach * r.range(.45f, .92f), roll = r.uniform() * kTwoPi;
            float size = r.range(.75f, 1.5f) * (1 - .6f * env.burn_severity), shade = r.range(.75f, 1.1f);
            site.add(id, site.at(radial(angle) * dist), up, roll, size, Vec3(shade));
        }
    }

    void floor() {
        float reach = .42f * height;
        auto &h = out.terrain_hint;
        h.preferred_target_z = .47f * height;
        h.preferred_camera_dist = 1.7f * height;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.grass_density = .12f;
        Plot plot{{.246f, .192f, .137f, .31f}, {.185f, .162f, .134f, .219f}, 1.05f * reach, .05f, .028f};
        site.drape(plot, sand, soil);
        shrubs(reach);
        Prototype cast;
        cast.name = "Shed daggers";
        Mesh blades = surface("Shed daggers", dead, litter);
        for (int i = 0; i < 15; ++i) {
            Rng r(seed.child("shed", i));
            Vec2 xy = r.disk() * .2f;
            Vec3 d = heading(r), stray = r.unit_sphere();
            float len = r.range(.14f, .26f), width = r.range(.009f, .014f), bend = r.range(-.05f, .16f),
                  tint = r.range(-.9f, .7f);
            dagger(blades, {xy.x, xy.y, .008f}, d, up + stray * .3f, len, width, bend, tint);
        }
        geom_ops::compute_normals(blades);
        cast.meshes.push_back(std::move(blades));
        auto cast_id = site.prototype(std::move(cast));
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = site.strew(r, .9f * girth, .8f * reach);
            float roll = r.uniform() * kTwoPi, size = r.range(.8f, 1.15f), shade = r.range(.5f, .95f);
            site.add(cast_id, p + up * .012f, site.normal, roll, size, Vec3(shade));
        }
        auto rocks = site.stones(varnish, stone, {.265f, .205f, .152f, .33f}, {.092f, .066f, .05f, .14f},
                                 {.225f, .175f, .125f, .29f});
        for (int i = 0; i < 1300; ++i) {
            Rng r(seed.child("pavement", i));
            Vec3 p = site.strew(r, 1.3f * girth, 1.05f * reach), tip = r.unit_sphere();
            float roll = r.uniform() * kTwoPi, size = .009f + .15f * std::pow(r.uniform(), 8.f),
                  shade = r.range(.6f, 1.15f);
            site.add(rocks[r.range_int(0, 4)], p + up * .008f, up + tip * .28f, roll, size, Vec3(shade));
        }
        auto tufts = site.tussocks(straw, grass, .27f, 80);
        for (int i = 0; i < 95; ++i) {
            Rng r(seed.child("grass", i));
            Vec3 p = site.strew(r, 2.4f * girth, 1.1f * reach);
            float roll = r.uniform() * kTwoPi, size = r.range(.4f, 1.15f) * (1 - .85f * env.burn_severity),
                  shade = r.range(.55f, 1);
            site.add(tufts[r.range_int(0, 3)], p + up * .01f, up, roll, size, Vec3(shade));
        }
    }

    void grow() {
        for (int k = 0; k < rosettes; ++k)
            rosette(k);
        for (int k = 0; k < shags; ++k)
            shag(k);
        trunk();
        clothe();
        roots();
        timber();
        floor();
        out.estimated_mass_kg = 480 * kPi * girth * girth * height * .7f + 1.6f * tips.size();
        out.skeletons.push_back(std::move(tree));
        trim(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "joshua_tree";
    out.category = "vegetation.tree";
    Joshua(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "joshua_tree", "vegetation.tree",
    "Joshua tree (Yucca brevifolia) with dagger rosettes and dead-leaf skirts on Mojave alluvium",
    generate_asset)
