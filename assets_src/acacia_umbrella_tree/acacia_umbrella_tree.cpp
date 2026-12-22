#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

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

struct Habit {
    float step, reach, kill; // metres
    float inertia, crook;
    Vec3 pull;
};

// Space colonisation: each bud draws the nearest shoot toward it and is spent
// on contact. Competition for buds leaves the gaps and crooked forks of a
// light-limited crown without scripting individual twigs.
void colonize(TubeGraph &tree, const std::vector<int> &founders, std::vector<Vec3> buds, const Habit &h,
              Seed key, Node shoot) {
    struct Claim {
        Vec3 bud;
        int node = -1, stalled = 0;
        float dist = 1e9f;
    };
    std::vector<Claim> claims;
    for (Vec3 b : buds)
        claims.push_back({b});
    auto visit = [&](int id) {
        for (auto &c : claims) {
            float d = length(c.bud - tree.nodes[id].pos);
            if (d < c.dist) {
                c.dist = d;
                c.node = id;
                c.stalled = -1;
            }
        }
    };
    for (int id : founders)
        visit(id);
    for (int round = 0; round < 600; ++round) {
        std::map<int, Vec3> demand;
        for (auto &c : claims)
            if (c.dist < h.reach) demand[c.node] += normalize(c.bud - tree.nodes[c.node].pos);
        if (demand.empty()) return;
        int first = tree.nodes.size();
        for (auto &[id, sum] : demand) {
            const Node &from = tree.nodes[id];
            Vec3 along = from.parent < 0 ? up : normalize(from.pos - tree.nodes[from.parent].pos);
            Rng r(key.child("round", round).child(id));
            Vec3 dir = normalize(normalize(sum) + along * h.inertia + h.pull + r.unit_sphere() * h.crook);
            shoot.pos = from.pos + dir * h.step;
            shoot.parent = id;
            tree.add_node(shoot);
        }
        for (int id = first; id < int(tree.nodes.size()); ++id)
            visit(id);
        std::erase_if(claims, [&](Claim &c) { return c.dist < h.kill || ++c.stalled > 4; });
    }
}

// Pipe model: conducting area is conserved from the twigs down. Radii already
// scripted for boles and scaffold limbs act as a lower bound.
void thicken(TubeGraph &tree, float tip, float exponent) {
    std::vector<float> load(tree.nodes.size());
    float unit = std::pow(tip, exponent);
    for (int i = int(tree.nodes.size()) - 1; i >= 0; --i) {
        Node &n = tree.nodes[i];
        load[i] = load[i] > 0 ? load[i] + .12f * unit : unit;
        n.radius = std::max(n.radius, std::pow(load[i], 1 / exponent));
        if (n.parent >= 0) load[n.parent] += load[i];
    }
}

// Leaders that lost every bud die back to a point. Order 9 marks breaks,
// which stay blunt.
void die_back(TubeGraph &tree, float tip) {
    std::vector<int> children(tree.nodes.size());
    for (auto &n : tree.nodes)
        if (n.parent >= 0) ++children[n.parent];
    for (int i = 0; i < int(tree.nodes.size()); ++i) {
        if (children[i] || tree.nodes[i].order == 9 || tree.nodes[i].radius < 2 * tip) continue;
        int id = i;
        for (int k = 0; k < 4 && tree.nodes[id].parent >= 0 && children[id] < 2; ++k) {
            tree.nodes[id].radius = std::min(tree.nodes[id].radius, tip + tree.nodes[id].radius * .24f * k);
            id = tree.nodes[id].parent;
        }
    }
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

// One planar leaflet or pinna: a kite with its widest point below the middle.
void leaflet(Mesh &m, Vec3 foot, Vec3 axis, Vec3 across, float len, float width, float tint) {
    uint32_t k = m.positions.size();
    Vec3 belly = foot + axis * (.42f * len), w = across * (.5f * width);
    m.positions.insert(m.positions.end(), {foot, belly - w, belly + w, foot + axis * len});
    SurfaceAttrs a;
    a.color_jitter = clampf(tint, -1, 1);
    a.sky_exposure = .85f;
    m.attrs.insert(m.attrs.end(), {a, a, a, a});
    m.indices.insert(m.indices.end(), {k, k + 2, k + 1, k + 1, k + 2, k + 3});
}

struct Umbrella {
    static constexpr int sprays = 6;
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    PartId bole = out.register_part("Fissured bole", "tree.trunk");
    PartId root = out.register_part("Surface roots", "tree.root");
    PartId limb = out.register_part("Radiating limbs", "tree.branch");
    PartId shoots = out.register_part("Armed twigs", "tree.twig");
    PartId foliage = out.register_part("Bipinnate leaves", "tree.foliage");
    PartId spine_part = out.register_part("Stipular spines", "tree.thorn");
    PartId fruit = out.register_part("Coiled pods", "tree.fruit");
    PartId litter = out.register_part("Pod and leaf litter", "ground.litter");
    PartId soil = out.register_part("Savanna soil", "ground.soil");
    PartId stone = out.register_part("Ferricrete gravel", "ground.rock");
    PartId grass = out.register_part("Cured red oat grass", "ground.grass");
    MaterialId bark, bough, leaf, thorn, pod, earth, ironstone, straw;
    Grounds site;
    TubeGraph tree;
    float height, spread, girth, fork, phase, dry;
    Vec3 lean;
    std::vector<int> crowns;

    Umbrella(AssetGeometry &asset, Seed key, const AssetParams &params, const EnvState &state)
        : out(asset), seed(key), env(state), site(asset, key.child("ground"), 1.6f) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(8.3f, 9.6f) * (.62f + .6f * env.age)), 4, 18);
        spread = clampf(params.get_float("spread", height * r.range(1.42f, 1.58f)), 4, 26);
        girth = .5f * clampf(params.get_float("dbh", height * r.range(.05f, .058f) * (.6f + .62f * env.age)),
                             .12f, 1.4f);
        fork = height * r.range(.2f, .25f);
        phase = r.uniform() * kTwoPi;
        lean = heading(r) * (.17f + .5f * env.wind_damage);
        // Leaves thin out toward the end of the dry season.
        dry = saturate(1.2f * (1 - env.moisture) - .45f) * smoothstep(.62f, 1, std::abs(env.season - .4f) * 2);
        tree.name = "Vachellia tortilis";
        materials();
    }

    void materials() {
        auto &lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Umbrella thorn bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.098f, .078f, .06f}, .2f);
        m.density_kg_m3 = 930;
        m.roughness = .92f;
        m.bump_scale = 58;
        m.bump_strength = .55f;
        m.weathering_tint = {.092f, .084f, .07f};
        bark = lib.register_material(m);
        m.name = "Umbrella thorn twigs";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .085f, .058f}, .28f);
        m.bump_scale = 210;
        m.bump_strength = .2f;
        bough = lib.register_material(m);
        m.name = "Bleached stipular spine";
        m.reflectance = Spectrum12::from_rgb_and_nir({.56f, .52f, .43f}, .6f);
        m.roughness = .5f;
        thorn = lib.register_material(m);
        m.name = "Coiled pod";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .215f, .1f}, .46f);
        pod = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Umbrella thorn pinnae";
        m.reflectance = {{.032f, .035f, .038f, .076f, .104f, .072f, .052f, .035f, .27f, .465f, .487f, .46f}};
        m.transmittance = {{.003f, .005f, .009f, .056f, .087f, .046f, .026f, .008f, .22f, .345f, .355f, .34f}};
        m.roughness = .5f;
        m.coat_weight = .2f;
        m.coat_roughness = .42f;
        m.bump_strength = .04f;
        m.moisture_darkening = .1f;
        m.weathering_tint = {.12f, .098f, .055f};
        leaf = lib.register_material(m);

        m = lib.get(mat_id(B::SierraSoil));
        m.name = "Savanna loam";
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Ferricrete";
        m.density_kg_m3 = 2700;
        m.bump_scale = 53;
        ironstone = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Red oat grass";
        m.reflectance = Spectrum12::from_rgb_and_nir({.335f, .218f, .092f}, .45f);
        straw = lib.register_material(m);
    }

    int node(int parent, Vec3 p, float r, PartId part, uint8_t order) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    Vec3 spine(float z) const {
        float t = z / fork, u = std::max(0.f, t);
        return up * z + lean * (fork * u * u) + radial(phase) * (.13f * fork * std::sin(3.4f * u)) +
               radial(phase + 1.5f) * (.05f * fork * std::sin(6 * u));
    }

    // Each limb forks twice on its way up. Browsing keeps the interior bare,
    // so limbs climb steeply, then flatten as they reach the canopy sheet.
    void ascend(Seed key, int at, Vec3 along, float angle, float reach, float width, int order) {
        Rng r(key);
        Vec3 p = tree.nodes[at].pos, d = radial(angle), side = cross(up, d);
        float top = height * (order == 1 ? r.range(.6f, .68f) : r.range(.82f, .885f)), z0 = p.z;
        int steps = order == 1 ? 9 : 8;
        float bow = r.range(-.32f, .32f), turn = r.range(0, 3);
        Vec3 start = p;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 kink = r.unit_sphere();
            float bend = order == 1 ? 1.12f : .72f;
            Vec3 goal =
                start + d * (reach * std::pow(t, bend)) + side * (reach * bow * t * std::sin(4 * t + turn));
            goal.z =
                lerpf(z0, top, std::pow(t, order == 1 ? .82f : .66f)) - .1f * height * env.snow_load * t * t;
            Vec3 next = lerp(p + along * (length(goal - p)), goal, .72f) + kink * (.021f * height);
            along = normalize(next - p);
            p = next;
            at = node(at, p, width * lerpf(1, .42f, t), limb, order);
            if (order > 1 && j >= 3) crowns.push_back(at);
            if (order == 1 && (j == 5 || j == 7)) {
                Rng s(key.child("spur", j));
                float veer = (j == 5 ? 1 : -1) * s.range(.7f, 1.1f);
                ascend(key.child("lateral", j), at, along, angle + veer, spread * s.range(.13f, .2f),
                       width * .44f, 2);
            }
        }
        if (order == 1) {
            float split = r.range(.34f, .6f);
            float far = r.range(.17f, .23f), near = r.range(.12f, .18f);
            ascend(key.child("left"), at, along, angle + split, spread * far, width * .42f, 2);
            ascend(key.child("right"), at, along, angle - split * .8f, spread * near, width * .36f, 2);
        }
    }

    void trunk() {
        int at = -1;
        for (int i = 0; i <= 13; ++i) {
            float z = lerpf(-.45f, fork, i / 13.f);
            float flare = .4f * std::exp(-std::max(0.f, z) / (.9f * girth));
            at = node(at, spine(z), girth * (1.02f - .16f * std::max(0.f, z) / fork + flare), bole, 0);
        }
        Vec3 along = normalize(spine(fork) - spine(fork * .9f));
        int count = Rng(seed.child("limbs")).range_int(5, 6);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("limb", i);
            Rng r(key);
            float angle = phase + kTwoPi * i / count + r.range(-.26f, .26f);
            float reach = spread * (i % 3 == 1 ? r.range(.1f, .15f) : r.range(.19f, .27f));
            float width = girth * r.range(.46f, .6f), loss = r.uniform();
            if (loss < .5f * env.wind_damage) reach *= .4f;
            ascend(key, at - (i % 3), along, angle, reach, width, 1);
        }
    }

    // Browsed flat below and light-limited above: a sheet of overlapping
    // plates with torn edges and windows between neighbouring limbs.
    std::vector<Vec3> buds() const {
        std::vector<Vec3> points;
        constexpr int plates = 34;
        Vec3 c0 = lean * fork;
        for (int i = 0; i < plates; ++i) {
            Rng r(seed.child("plate", i));
            float ring = std::sqrt((i + .5f) / plates) * r.range(.86f, 1.09f), a = phase + i * golden;
            float rise = r.range(-.034f, .036f), size = spread * r.range(.07f, .125f), loss = r.uniform();
            if (loss < .45f * env.wind_damage) continue;
            Vec3 c = c0 + radial(a) * (ring * .42f * spread);
            c.z = height * (.915f - .098f * ring * ring + rise);
            for (int j = 0; j < 95; ++j) {
                Vec2 d = r.disk();
                float lift = std::pow(r.uniform(), .7f);
                float dome = 1 - .8f * dot(d, d);
                points.push_back(c + Vec3{d.x * size, d.y * size, height * .062f * lift * dome});
            }
        }
        return points;
    }

    void crown() {
        Habit h{.026f * height, .4f * height, .041f * height, .38f, .3f, up * .02f};
        colonize(tree, crowns, buds(), h, seed.child("crown"), {{}, 0, -1, bough, limb, 3, env.age});
        thicken(tree, .0042f, 2.1f);
        die_back(tree, .005f);
    }

    // Leaves sit in tufts on short spurs, all in one near-horizontal spray.
    void spray(int k) {
        Seed key = seed.child("spray", k);
        Prototype p;
        p.name = "Umbrella thorn spray " + std::to_string(k);
        auto wood = strands("Zigzag twigs", bough, shoots, Type::RoundBSpline);
        auto spines = strands("Paired spines", thorn, spine_part);
        auto pods = strands("Coiled pods", pod, fruit, Type::RoundBSpline);
        Mesh live = surface("Pinnae", leaf, foliage);
        bool ripe = env.season > .45f && env.season < .95f;
        int arms = 5 + k % 3;
        for (int a = 0; a < arms; ++a) {
            Rng g(key.child("arm", a));
            float len = g.range(.13f, .38f), rise = g.range(-.12f, .5f);
            Vec3 d = normalize(radial(golden * a + g.range(-.7f, .7f)) + up * rise),
                 side = normalize(cross(up, d));
            float zig = g.range(.007f, .014f);
            auto along = [&](float t) {
                return d * (len * t) + side * (zig * std::sin(19 * t)) + up * (.05f * len * std::sin(kPi * t));
            };
            twig(wood, {along(0), along(.17f), along(.33f), along(.5f), along(.66f), along(.83f), along(1)},
                 {.0034f, .003f, .0026f, .0022f, .0018f, .0014f, .001f});
            int nodes = 3 + int(len / .037f);
            for (int j = 0; j < nodes; ++j) {
                float t = (j + .9f) / nodes;
                Vec3 foot = along(t);
                Vec3 out_ = side * (j % 2 ? 1.f : -1.f);
                for (float s : {-1.f, 1.f}) {
                    Vec3 stray = g.unit_sphere();
                    Vec3 v = normalize(out_ * .5f + d * (.8f * s) + up * .55f + stray * .3f);
                    float reach = g.chance(.4f) ? g.range(.03f, .055f) : g.range(.006f, .012f);
                    spines.add_strand({foot, foot + v * reach}, {.0011f, .0001f}, .2f);
                }
                int leaves = 5;
                for (int q = 0; q < leaves; ++q) {
                    if (g.chance(.8f * dry)) continue;
                    Vec3 stray = g.unit_sphere();
                    Vec3 rachis = normalize(radial(golden * q + j) + up * .75f + stray * .35f);
                    Vec3 flat = normalize(cross(rachis, up + stray * .4f));
                    Vec3 face = cross(flat, rachis);
                    float size = g.range(.03f, .05f), tint = g.range(-.8f, .6f);
                    wood.add_strand({foot, foot + rachis * size}, {.0004f, .0002f});
                    for (int n = 0; n < 7; ++n) {
                        float u = .24f + .12f * n;
                        float reach = size * .46f * std::sin(kPi * (.2f + .66f * u));
                        for (float s : {-1.f, 1.f}) {
                            Vec3 pinna = normalize(flat * s + rachis * .5f + face * .12f);
                            leaflet(live, foot + rachis * (size * u), pinna,
                                    normalize(rachis - pinna * dot(rachis, pinna)), reach, .0042f,
                                    tint + .2f * u);
                        }
                    }
                }
                if (ripe && j % 4 == 2 && g.chance(.35f * env.age)) {
                    Vec3 stray = g.unit_sphere();
                    Vec3 hang = normalize(stray * .5f - up);
                    float wide = g.range(.0075f, .011f), drop = g.range(.034f, .055f),
                          turns = g.range(2.f, 3.4f);
                    coil(pods, foot, hang, wide, drop, turns);
                }
            }
        }
        geom_ops::compute_normals(live);
        if (!live.empty()) p.meshes.push_back(std::move(live));
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(spines));
        if (!pods.empty()) p.curves.push_back(std::move(pods));
        site.prototype(std::move(p));
    }

    static void coil(CurveSet &c, Vec3 foot, Vec3 axis, float r, float len, float turns) {
        Basis b = Basis::from_normal(axis);
        std::vector<Vec3> line{foot};
        std::vector<float> radii{.0006f};
        int n = int(turns * 7);
        for (int i = 0; i <= n; ++i) {
            float t = float(i) / n;
            line.push_back(foot + axis * (.008f + len * t) + b.to_world(radial(kTwoPi * turns * t)) * r);
            radii.push_back(.0031f * std::sin(kPi * (.1f + .83f * t)));
        }
        c.add_strand(line, radii);
    }

    void leaf_out() {
        std::vector<int> children(tree.nodes.size());
        for (auto &n : tree.nodes)
            if (n.parent >= 0) ++children[n.parent];
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            const Node &n = tree.nodes[i];
            if (n.order != 3 || n.radius > .017f || n.pos.z < .78f * height) continue;
            Rng r(seed.child("flush", i));
            Vec3 along = normalize(n.pos - tree.nodes[n.parent].pos);
            int count = children[i] ? 2 : 3;
            for (int j = 0; j < count; ++j) {
                float scorch = saturate(1.9f * env.burn_severity - n.pos.z / height);
                float kept = r.uniform(), roll = r.uniform() * kTwoPi, size = r.range(.7f, 1.15f);
                float light = r.range(.7f, 1.12f), hue = r.uniform();
                Vec3 stray = r.unit_sphere();
                if (kept < .85f * scorch + .2f * env.wind_damage) continue;
                Vec3 tint = lerp({.94f, 1, .96f}, {1.14f, 1.03f, .74f}, hue) * light;
                tint = lerp(tint, {1.5f, .92f, .5f}, std::max(scorch, .5f * dry));
                site.add(r.range_int(0, sprays - 1), n.pos + (stray * .11f + up * .05f) * float(j),
                         up + along * .22f + stray * .24f, roll, size, tint);
            }
        }
    }

    // Long interlacing ridges with near-black clefts, spiralling with the grain.
    Skin fissures(const Site &x, Vec3 offset) const {
        float r = std::max(.03f, x.radius);
        Vec3 q = radial(x.angle + .8f * x.s) * (r * 17) + up * (x.s * 3.6f) + offset;
        float warp = gradient_noise(q * .45f), fibre = gradient_noise(q * Vec3{2.7f, 2.7f, .8f});
        Vec2 cell = worley_noise(q + Vec3(.9f * warp));
        float old = smoothstep(.012f, .09f, x.radius);
        float cleft = (1 - smoothstep(.03f, .33f, cell.y - cell.x)) * old;
        float flute = std::sin(3 * (x.angle + .8f * x.s) + offset.x + 1.4f * warp);
        Skin k;
        k.lift = std::min(.03f, .12f * r) * (.3f * fibre - .85f * cleft + .22f) +
                 r * old * (.08f * flute + .16f * fbm(x.p * 2.2f + offset, 3));
        k.ao = 1 - .66f * cleft - .12f * old * saturate(-flute);
        float bleach = smoothstep(-.25f, .5f, fbm(x.p * 3.1f + offset, 3) + .4f * x.dir.z);
        Vec4 c = Vec4{.092f, .07f, .052f, .19f} + Vec4{.075f, .068f, .058f, .08f} * bleach;
        c = c + (Vec4{.03f, .021f, .016f, .075f} + c * -1) * (.88f * cleft);
        k.pigment = c;
        k.jitter = .9f * fibre + .6f * warp;
        if (env.burn_severity > 0) {
            float line = height * env.burn_severity * (.3f + .6f * value_noise(x.p * Vec3{2, 2, .7f}));
            float f = 1 - smoothstep(line * .82f, line, x.p.z);
            k.pigment = c + (Vec4{.014f, .012f, .011f, .022f} + c * -1) * (f * .96f);
        }
        return k;
    }

    void timber() {
        Mesh m = surface("Thorn wood", bark, bole);
        auto fine = strands("Canopy twigs", bough, shoots, Type::RoundBSpline);
        auto axes = growth_axes(tree);
        constexpr float thin = .013f;
        for (size_t a = 0; a < axes.size(); ++a) {
            const auto &axis = axes[a];
            Vec3 offset = Rng(seed.child("grain", a)).unit_sphere() * 40;
            std::vector<Node> thick;
            size_t k = 0;
            for (; k < axis.size(); ++k) {
                thick.push_back(tree.nodes[axis[k]]);
                if (k && thick.back().radius < thin) break;
            }
            if (thick.size() > 1 && thick[1].radius >= thin) {
                bool foot = thick[1].part == bole;
                SweepSpec spec{160, .25f, .025f, girth};
                sweep(m, thick, thick[0].parent >= 0, spec, [&](const Site &x) {
                    Skin s = fissures(x, offset);
                    if (foot) {
                        float flare = std::exp(-2.4f * std::max(0.f, x.p.z) / girth);
                        s.lift += girth * .42f * flare * (std::cos(6 * x.angle + phase) - .1f);
                        float dust = .5f * (1 - smoothstep(.02f, .5f, x.p.z));
                        s.pigment = s.pigment + (Vec4{.14f, .078f, .042f, .2f} + s.pigment * -1) * dust;
                    }
                    return s;
                });
            }
            if (k >= axis.size()) continue;
            std::vector<Vec3> line;
            std::vector<float> radii;
            for (size_t j = k ? k - 1 : 0; j < axis.size(); ++j) {
                const Node &n = tree.nodes[axis[j]];
                line.push_back(n.pos);
                radii.push_back(std::min(n.radius, thin));
            }
            if (line.size() > 1) twig(fine, line, radii, .5f * offset.x / 40);
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(fine));
    }

    void roots() {
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("root", i));
            float angle = (kTwoPi * i - phase) / 6 + r.range(-.12f, .12f);
            Vec3 d = radial(angle), side = cross(up, d);
            float reach = girth * r.range(2.4f, 5), width = girth * r.range(.24f, .36f),
                  bow = r.range(-.4f, .4f);
            int at = 2;
            for (int j = 1; j <= 9; ++j) {
                float t = j / 9.f;
                Vec3 p = site.at(d * (girth * .8f + reach * t) + side * (reach * bow * t * t));
                p.z += .4f * girth * std::exp(-4 * t) - .13f * smoothstep(.35f, 1, t) - .01f;
                at = node(at, p, width * (1 - .82f * t) + .012f, root, 9);
            }
        }
    }

    void floor() {
        auto &h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.7f * height;
        h.accent_material = mat_id(B::SierraSoil);
        h.grass_density = 1.1f;
        Plot plot{{.168f, .085f, .043f, .23f}, {.094f, .064f, .038f, .149f}, .5f * spread, .06f, .035f};
        site.drape(plot, earth, soil);
        Prototype cast;
        cast.name = "Pod litter";
        auto pods = strands("Fallen pods", pod, litter, Type::RoundBSpline);
        auto sticks = strands("Fallen thorn twigs", bough, litter, Type::RoundBSpline);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 a = r.disk() * .3f, b = r.disk() * .3f;
            float wide = r.range(.007f, .01f), drop = r.range(.03f, .05f), turns = r.range(2.f, 3.f),
                  len = r.range(.05f, .16f);
            coil(pods, {a.x, a.y, .012f}, heading(r), wide, drop, turns);
            Vec3 p{b.x, b.y, .008f}, d = heading(r) * len, bend = heading(r) * .02f;
            twig(sticks, {p, p + d * .5f + bend + up * .008f, p + d}, {.0028f, .0022f, .0012f});
        }
        cast.curves.push_back(std::move(pods));
        cast.curves.push_back(std::move(sticks));
        auto cast_id = site.prototype(std::move(cast));
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = site.strew(r, 1.2f * girth, .56f * spread);
            float roll = r.uniform() * kTwoPi, size = r.range(.8f, 1.2f), shade = r.range(.55f, 1.05f);
            site.add(cast_id, p + up * .008f, site.normal, roll, size, Vec3(shade));
        }
        auto rocks = site.stones(ironstone, stone, {.2f, .122f, .078f, .26f}, {.078f, .046f, .032f, .12f},
                                 {.16f, .085f, .046f, .22f});
        for (int i = 0; i < 520; ++i) {
            Rng r(seed.child("gravel", i));
            Vec3 p = site.strew(r, 1.5f * girth, .68f * spread), tip = r.unit_sphere();
            float roll = r.uniform() * kTwoPi, size = .012f + .17f * std::pow(r.uniform(), 7.f),
                  shade = r.range(.65f, 1.15f);
            site.add(rocks[r.range_int(0, 4)], p, up + tip * .3f, roll, size, Vec3(shade));
        }
        auto tufts = site.tussocks(straw, grass, .46f, 95);
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("grass", i));
            Vec2 xy = r.disk() * (.62f * spread);
            Vec3 p = site.at({xy.x, xy.y, 0});
            float dist = length(xy) / (.62f * spread), roll = r.uniform() * kTwoPi, drop = r.uniform();
            float size = r.range(.35f, 1.1f) * (1 - .85f * env.burn_severity), shade = r.range(.5f, 1.02f);
            // Shade and trampling thin the sward round the stem.
            float keep = smoothstep(.12f, .5f, dist) * (1 - smoothstep(.55f, 1, dist)) *
                         smoothstep(-.32f, .22f, fbm(p * .55f, 3));
            if (drop > keep) continue;
            site.add(tufts[r.range_int(0, 3)], p, up, roll, size, Vec3{1, .95f, .9f} * shade);
        }
    }

    void grow() {
        for (int k = 0; k < sprays; ++k)
            spray(k);
        trunk();
        crown();
        roots();
        leaf_out();
        timber();
        floor();
        out.estimated_mass_kg = 930 * kPi * girth * girth * (fork + .55f * height);
        out.skeletons.push_back(std::move(tree));
        trim(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "acacia_umbrella_tree";
    out.category = "vegetation.tree";
    Umbrella(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("acacia_umbrella_tree", "vegetation.tree",
                    "Flat-topped umbrella thorn (Vachellia tortilis) over cured savanna grass", generate_asset)
