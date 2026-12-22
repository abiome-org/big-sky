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

struct Mesquite {
    static constexpr int sprays = 7;
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    PartId bole = out.register_part("Basal stems", "tree.trunk");
    PartId root = out.register_part("Exposed crown roots", "tree.root");
    PartId limb = out.register_part("Crooked limbs", "tree.branch");
    PartId shoots = out.register_part("Zigzag twigs", "tree.twig");
    PartId foliage = out.register_part("Bipinnate leaves", "tree.foliage");
    PartId thorn_part = out.register_part("Axillary thorns", "tree.thorn");
    PartId fruit = out.register_part("Mesquite beans", "tree.fruit");
    PartId litter = out.register_part("Leaflet and bean litter", "ground.litter");
    PartId soil = out.register_part("Coppice dune sand", "ground.soil");
    PartId stone = out.register_part("Caliche fragments", "ground.rock");
    PartId grass = out.register_part("Dropseed grass", "ground.grass");
    MaterialId bark, bough, leaf, thorn, bean, sand, caliche, straw;
    Grounds site;
    TubeGraph tree;
    float height, spread, girth, phase, bare;
    std::vector<int> crowns, stems;

    Mesquite(AssetGeometry &asset, Seed key, const AssetParams &params, const EnvState &state)
        : out(asset), seed(key), env(state), site(asset, key.child("ground"), 1.4f) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(6.f, 7.f) * (.62f + .6f * env.age)), 2.5f, 13);
        spread = clampf(params.get_float("spread", height * r.range(1.5f, 1.66f)), 3, 18);
        girth = .5f * clampf(params.get_float("stem_diameter",
                                              height * r.range(.047f, .055f) * (.55f + .7f * env.age)),
                             .06f, .8f);
        phase = r.uniform() * kTwoPi;
        // Winter-deciduous: leaves drop at first frost and return late.
        bare = smoothstep(.86f, .97f, env.season) + 1 - smoothstep(.1f, .23f, env.season);
        tree.name = "Prosopis glandulosa";
        materials();
    }

    void materials() {
        auto &lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Honey mesquite bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.081f, .06f, .046f}, .17f);
        m.density_kg_m3 = 820;
        m.roughness = .93f;
        m.bump_scale = 72;
        m.bump_strength = .6f;
        m.weathering_tint = {.082f, .07f, .057f};
        bark = lib.register_material(m);
        m.name = "Mesquite twigs";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = Spectrum12::from_rgb_and_nir({.142f, .083f, .049f}, .29f);
        m.bump_scale = 230;
        m.bump_strength = .2f;
        bough = lib.register_material(m);
        m.name = "Mesquite thorn";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .262f, .142f}, .46f);
        m.roughness = .5f;
        thorn = lib.register_material(m);
        m.name = "Mesquite bean";
        float ripe = smoothstep(.42f, .64f, env.season);
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.13f, .165f, .045f}, {.42f, .3f, .145f}, ripe), .5f);
        bean = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Honey mesquite leaflets";
        m.reflectance = {{.036f, .04f, .046f, .086f, .118f, .088f, .066f, .044f, .28f, .455f, .475f, .455f}};
        m.transmittance = {{.003f, .005f, .01f, .075f, .115f, .062f, .035f, .01f, .25f, .37f, .38f, .36f}};
        m.roughness = .58f;
        m.coat_weight = .05f;
        m.coat_roughness = .38f;
        m.bump_strength = .04f;
        m.moisture_darkening = .1f;
        m.weathering_tint = {.14f, .115f, .068f};
        leaf = lib.register_material(m);

        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Wind-sorted sand";
        m.bump_strength = .2f;
        sand = lib.register_material(m);
        m.name = "Caliche";
        m.density_kg_m3 = 2200;
        m.bump_scale = 60;
        caliche = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Mesa dropseed";
        m.reflectance = Spectrum12::from_rgb_and_nir({.36f, .278f, .142f}, .46f);
        straw = lib.register_material(m);
    }

    int node(int parent, Vec3 p, float r, PartId part, uint8_t order) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    // Stems resprout from a buried crown after fire and browsing. Each sweeps
    // outward, sags, and turns up again, forking wherever a leader died.
    void sweep_up(Seed key, int at, Vec3 along, float angle, float reach, float top, float width, int depth) {
        Rng r(key);
        Vec3 start = tree.nodes[at].pos, p = start, d = radial(angle), side = cross(up, d);
        int steps = depth ? 7 : 13;
        float coil = r.range(.1f, .17f) * height * (depth ? .6f : 1.f), beat = r.range(5.5f, 8.5f),
              turn = r.range(0, 6);
        float arch = r.range(.75f, 1.25f);
        PartId part = depth ? limb : bole;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 kink = r.unit_sphere();
            float rise = lerpf(std::pow(t, arch), smoothstep(0, 1, t), .35f);
            Vec3 goal = start + d * (reach * t) + up * ((top - start.z) * rise) +
                        (side * std::sin(beat * t + turn) - side * std::sin(turn) +
                         up * (.55f * std::sin(beat * 1.3f * t))) *
                            (coil * t) +
                        kink * (.017f * height);
            goal.z -= .12f * height * env.snow_load * t * t;
            Vec3 next = lerp(p + along * length(goal - p), goal, .74f);
            along = normalize(next - p);
            p = next;
            at = node(at, p, width * lerpf(1, .36f, std::pow(t, .9f)), part, depth);
            if (depth && j >= 2) crowns.push_back(at);
            if (depth >= 2) continue;
            bool forks = depth ? j == 3 : (j == 5 || j == 8 || j == 10);
            if (forks) {
                Seed lateral = key.child("fork", j);
                Rng f(lateral);
                float veer = (j % 2 ? 1 : -1) * f.range(.55f, 1.25f), loss = f.uniform();
                float len = spread * f.range(.13f, .21f), up_to = height * f.range(.66f, .86f);
                float w = width * lerpf(1, .36f, t) * f.range(.52f, .72f);
                if (loss < .12f + .4f * env.wind_damage)
                    snapped(lateral, at, normalize(radial(angle + veer) + up * .5f), .6f * w, .1f * height);
                else
                    sweep_up(lateral, at, along, angle + veer, len, std::max(up_to, p.z + .08f * height), w,
                             depth + 1);
            }
        }
    }

    void snapped(Seed key, int at, Vec3 dir, float width, float len) {
        Rng r(key);
        Vec3 p = tree.nodes[at].pos;
        for (int j = 1; j <= 5; ++j) {
            Vec3 kink = r.unit_sphere();
            dir = normalize(dir + kink * .36f);
            p += dir * (len * .2f);
            at = node(at, p, std::max(.006f, width * (1 - .14f * j)), limb, 9);
        }
    }

    void trunk() {
        int crown_ = node(-1, up * -.55f, 1.5f * girth, bole, 0);
        crown_ = node(crown_, up * -.2f, 1.5f * girth, bole, 0);
        int count = Rng(seed.child("stems")).range_int(5, 6);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("stem", i);
            Rng r(key);
            float angle = phase + kTwoPi * i / count + r.range(-.3f, .3f);
            float reach = spread * (i % 3 == 2 ? r.range(.09f, .15f) : r.range(.24f, .34f));
            float width = girth * r.range(.72f, 1.1f), top = height * r.range(.74f, .85f);
            Vec3 d = radial(angle);
            int at = node(crown_, d * (.9f * girth) - up * .12f, width * 1.25f, bole, 0);
            at = node(at, d * (1.7f * girth) + up * (.9f * girth), width * 1.08f, bole, 0);
            stems.push_back(at);
            float lay = r.range(.55f, 1.1f);
            sweep_up(key.child("leader"), at, normalize(d * lay + up), angle, reach, top, width, 0);
        }
    }

    // A wide shallow canopy, level on top where desiccating wind prunes new
    // growth and ragged below, broken into loose drifts of foliage.
    std::vector<Vec3> buds() const {
        std::vector<Vec3> points;
        constexpr int drifts = 36;
        for (int i = 0; i < drifts; ++i) {
            Rng r(seed.child("drift", i));
            float ring = std::sqrt((i + .5f) / drifts) * r.range(.86f, 1.1f),
                  a = phase + i * golden + r.range(-.2f, .2f);
            float size = spread * r.range(.06f, .11f), deep = height * r.range(.045f, .095f),
                  loss = r.uniform();
            float crest = height * (.95f - .12f * ring * ring * ring + r.range(-.05f, .04f));
            if (loss < .14f + .45f * env.wind_damage) continue;
            if (i % 5 == 2) crest -= height * .2f;
            Vec3 c = radial(a) * (ring * .435f * spread);
            for (int j = 0; j < 60; ++j) {
                Vec3 d = r.unit_sphere();
                float shell = std::pow(r.uniform(), .45f);
                points.push_back(
                    c + Vec3{d.x * size * shell, d.y * size * shell, crest - deep + d.z * shell * deep});
            }
        }
        return points;
    }

    void crown() {
        Habit h{.026f * height, .4f * height, .045f * height, .36f, .42f, up * -.02f};
        colonize(tree, crowns, buds(), h, seed.child("crown"), {{}, 0, -1, bough, limb, 3, env.age});
        thicken(tree, .0038f, 2.15f);
        die_back(tree, .005f);
    }

    // One pair of long pinnae per leaf, each a comb of narrow leaflets that
    // hangs from the node. Fine enough that sky shows through every spray.
    void spray(int k) {
        Seed key = seed.child("spray", k);
        Prototype p;
        p.name = "Mesquite spray " + std::to_string(k);
        auto wood = strands("Zigzag shoots", bough, shoots, Type::RoundBSpline);
        auto spines = strands("Thorns", thorn, thorn_part);
        auto pods = strands("Beans", bean, fruit, Type::RoundBSpline);
        Mesh live = surface("Leaflets", leaf, foliage);
        bool fruiting = env.season > .38f && env.season < .84f;
        int arms = 3 + k % 3;
        for (int a = 0; a < arms; ++a) {
            Rng g(key.child("arm", a));
            float len = a ? g.range(.2f, .38f) : g.range(.34f, .48f), open = g.range(.6f, 1.3f);
            Vec3 d = a ? normalize(up + radial(golden * a + g.range(-.5f, .5f)) * open) : up;
            Vec3 side = Basis::from_normal(d).to_world(heading(g));
            float zig = g.range(.007f, .013f), droop = g.range(.05f, .2f);
            auto along = [&](float t) {
                return d * (len * t) + side * (zig * std::sin(17 * t)) + side * (.12f * len * t * t) -
                       up * (droop * len * t * t);
            };
            twig(wood, {along(0), along(.17f), along(.33f), along(.5f), along(.66f), along(.83f), along(1)},
                 {.0036f, .0032f, .0027f, .0023f, .0019f, .0015f, .0011f});
            int nodes = 3 + int(len / .052f);
            for (int j = 0; j < nodes; ++j) {
                float t = (j + 1.f) / nodes;
                Vec3 foot = along(t), out_ = Basis::from_normal(d).to_world(radial(golden * j + a));
                if (g.chance(.75f)) {
                    float reach = g.range(.014f, .042f);
                    spines.add_strand({foot, foot + normalize(out_ + d * .35f) * reach}, {.0011f, .0001f}, .1f);
                }
                for (int q = 0; q < 2; ++q) {
                    Vec3 stray = g.unit_sphere();
                    Vec3 petiole = normalize(out_ * (q ? -.35f : 1.f) + d * .35f + stray * .5f + up * .15f);
                    Vec3 joint = foot + petiole * g.range(.025f, .055f);
                    float tint = g.range(-.75f, .6f), size = g.range(.075f, .125f);
                    wood.add_strand({foot, joint}, {.0007f, .0006f});
                    Vec3 hinge = normalize(cross(petiole, up + stray * .3f));
                    for (float s : {-1.f, 1.f}) {
                        float spread_ = g.range(.35f, .7f), sag = g.range(.25f, .8f);
                        Vec3 rachis = normalize(petiole + hinge * (s * spread_) - up * (.4f * sag));
                        auto comb = [&](float u) {
                            return joint + rachis * (size * u) - up * (.32f * sag * size * u * u);
                        };
                        wood.add_strand({joint, comb(.5f), comb(1)}, {.0005f, .0004f, .0002f});
                        Vec3 flat = normalize(cross(rachis, up + stray * .5f));
                        constexpr int pairs = 12;
                        for (int n = 0; n < pairs; ++n) {
                            float u = .1f + .9f * (n + .5f) / pairs;
                            float reach = size * .3f * (.72f + .5f * std::sin(kPi * u)),
                                  flex = g.range(-.1f, .22f);
                            for (float e : {-1.f, 1.f}) {
                                Vec3 blade = normalize(flat * e + rachis * .55f - up * flex);
                                leaflet(live, comb(u), blade, normalize(rachis - blade * dot(rachis, blade)),
                                        reach, .003f, tint + .3f * u);
                            }
                        }
                    }
                }
                if (fruiting && a < 2 && j == 2 && env.age > .25f) {
                    int cluster = g.range_int(1, 4);
                    for (int q = 0; q < cluster; ++q) {
                        float reach = g.range(.1f, .18f), wide = g.range(.012f, .05f);
                        Vec3 swing = heading(g) * wide, curve = heading(g) * .02f;
                        std::vector<Vec3> line{foot, foot + swing * .5f - up * .02f};
                        std::vector<float> radii{.0007f, .0009f};
                        for (int n = 0; n <= 8; ++n) {
                            float u = n / 8.f;
                            line.push_back(foot + swing * (1 + u) + curve * (4 * u * (1 - u)) -
                                           up * (.03f + reach * u));
                            radii.push_back((n % 2 ? .0044f : .0034f) *
                                            std::sqrt(std::sin(kPi * (.06f + .88f * u))));
                        }
                        pods.add_strand(line, radii, g.range(-.7f, .7f));
                    }
                }
            }
        }
        geom_ops::compute_normals(live);
        live.name = "Leaflets";
        if (bare < .98f) p.meshes.push_back(std::move(live));
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(spines));
        if (!pods.empty()) p.curves.push_back(std::move(pods));
        site.prototype(std::move(p));
    }

    void leaf_out() {
        std::vector<int> children(tree.nodes.size());
        for (auto &n : tree.nodes)
            if (n.parent >= 0) ++children[n.parent];
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            const Node &n = tree.nodes[i];
            if (n.order != 3 || n.radius > .015f) continue;
            Rng r(seed.child("flush", i));
            Vec3 along = normalize(n.pos - tree.nodes[n.parent].pos);
            int count = children[i] ? 1 : 3;
            for (int j = 0; j < count; ++j) {
                float scorch = saturate(1.8f * env.burn_severity - n.pos.z / height);
                float kept = r.uniform(), roll = r.uniform() * kTwoPi, size = r.range(.8f, 1.2f);
                float light = r.range(.78f, 1.18f), hue = r.uniform();
                Vec3 stray = r.unit_sphere();
                if (kept < std::max(.3f + .6f * scorch + .2f * env.wind_damage, .72f * bare)) continue;
                Vec3 dir = normalize(along * .6f + stray * .8f + up * (.35f - .8f * env.snow_load));
                Vec3 tint = lerp({.98f, 1, 1.02f}, {1.17f, 1.03f, .8f}, hue) * light;
                float turning = smoothstep(.74f, .88f, env.season);
                tint = lerp(tint, {1.9f, 1.25f, .5f}, .8f * turning * hue);
                tint = lerp(tint, {1.6f, .8f, .42f}, scorch);
                site.add(r.range_int(0, sprays - 1), n.pos, dir, roll, size, tint);
            }
        }
    }

    // Narrow braided ridges that lift at the ends into short shaggy strips.
    Skin furrows(const Site &x, Vec3 offset) const {
        float r = std::max(.025f, x.radius), twist = .9f * x.s;
        Vec3 q = radial(x.angle + twist) * (r * 27) + up * (x.s * 4.4f) + offset;
        float warp = gradient_noise(q * .4f), fibre = gradient_noise(q * Vec3{3, 3, .7f});
        Vec2 cell = worley_noise(q + Vec3(1.1f * warp));
        float old = smoothstep(.008f, .06f, x.radius);
        float cleft = (1 - smoothstep(.04f, .36f, cell.y - cell.x)) * old;
        float flute = std::sin(2 * (x.angle + twist) + offset.x + warp) +
                      .5f * std::sin(5 * (x.angle + twist) + offset.y);
        Skin k;
        k.lift = std::min(.022f, .16f * r) * (.45f * fibre - .95f * cleft + .28f) +
                 r * old * (.1f * flute + .2f * fbm(x.p * 3.1f + offset, 3));
        k.ao = 1 - .7f * cleft - .1f * old * saturate(-flute);
        float bleach = smoothstep(-.2f, .55f, fbm(x.p * 3.7f + offset, 3) + .35f * x.dir.z + .3f * fibre);
        Vec4 c = Vec4{.066f, .047f, .035f, .14f} + Vec4{.068f, .058f, .047f, .08f} * bleach;
        c = c + (Vec4{.021f, .014f, .011f, .055f} + c * -1) * (.88f * cleft);
        // Black exudate weeps from borer galleries.
        float gum =
            smoothstep(.36f, .52f, gradient_noise(radial(x.angle) * (r * 11) + up * (x.s * .7f) + offset));
        k.pigment = c * (1 - .45f * gum * old);
        k.jitter = .9f * fibre + .5f * warp;
        if (env.burn_severity > 0) {
            float line = height * env.burn_severity * (.3f + .6f * value_noise(x.p * Vec3{2, 2, .7f}));
            float f = 1 - smoothstep(line * .82f, line, x.p.z);
            k.pigment = c + (Vec4{.014f, .012f, .011f, .022f} + c * -1) * (f * .96f);
        }
        float dust = .6f * (1 - smoothstep(.02f, .38f, x.p.z));
        k.pigment = k.pigment + (Vec4{.21f, .15f, .098f, .27f} + k.pigment * -1) * dust;
        return k;
    }

    void timber() {
        Mesh m = surface("Mesquite wood", bark, bole);
        auto fine = strands("Canopy twigs", bough, shoots, Type::RoundBSpline);
        auto shag = strands("Lifted bark strips", bough, bole);
        auto axes = growth_axes(tree);
        constexpr float thin = .011f;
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
                size_t first = m.positions.size();
                SweepSpec spec{128, .27f, .022f, girth};
                sweep(m, thick, thick[0].parent >= 0, spec, [&](const Site &x) { return furrows(x, offset); });
                fray(shag, m, first, seed.child("shag", a));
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
        out.curves.push_back(std::move(shag));
    }

    void fray(CurveSet &c, const Mesh &m, size_t first, Seed key) const {
        size_t count = (m.positions.size() - first) / 26;
        for (size_t i = 0; i < count; ++i) {
            Rng r(key.child(i));
            size_t v = first + r.range_int(0, int(m.positions.size() - first) - 1);
            if (m.attrs[v].ao < .8f || m.positions[v].z > .5f * height) continue;
            Vec3 p = m.positions[v], stray = r.unit_sphere();
            float len = r.range(.02f, .07f), tint = r.range(-.9f, .2f);
            Vec3 d = normalize(stray * .5f - up);
            c.add_strand({p - d * (.3f * len), p + d * (.3f * len), p + d * (.7f * len) + stray * .008f},
                         {.0011f, .0014f, .0002f}, tint);
        }
    }

    void roots() {
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("root", i));
            Vec3 d = radial(phase + .5f + i * golden), side = cross(up, d);
            float reach = girth * r.range(4, 8.5f), width = girth * r.range(.28f, .46f),
                  bow = r.range(-.45f, .45f);
            int at = 1;
            for (int j = 1; j <= 9; ++j) {
                float t = j / 9.f;
                Vec3 p = site.at(d * (girth + reach * t) +
                                 side * (reach * bow * t * t + .04f * std::sin(9 * t + i)));
                p.z += .75f * girth * std::exp(-3.4f * t) - .12f * smoothstep(.45f, 1, t);
                at = node(at, p, width * (1 - .8f * t) + .01f, root, 9);
            }
        }
    }

    void floor() {
        auto &h = out.terrain_hint;
        h.preferred_target_z = .36f * height;
        h.preferred_camera_dist = 1.7f * height;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.grass_density = .25f;
        // Stems trap saltating sand, so the drape rises to a low coppice mound.
        Plot plot{{.272f, .19f, .118f, .33f}, {.185f, .162f, .134f, .219f}, .6f * spread, .13f, .03f};
        site.drape(plot, sand, soil);
        Prototype cast;
        cast.name = "Mesquite litter";
        auto beans = strands("Fallen beans", bean, litter, Type::RoundBSpline);
        auto sticks = strands("Fallen twigs", bough, litter, Type::RoundBSpline);
        auto crumbs = strands("Shed leaflets", straw, litter);
        for (int i = 0; i < 110; ++i) {
            Rng r(seed.child("crumb", i));
            Vec2 xy = r.disk() * .3f;
            float len = r.range(.009f, .024f);
            Vec3 p{xy.x, xy.y, .004f}, d = heading(r) * len;
            crumbs.add_strand({p, p + d * .5f + up * .003f, p + d}, {.0004f, .0013f, .0002f},
                              r.range(-.9f, .5f));
            if (i % 14 == 0) twig(sticks, {p, p + d * 3 + up * .006f, p + d * 7}, {.0029f, .0022f, .0011f});
            if (i % 27 != 5) continue;
            Vec3 bend = heading(r) * .018f;
            twig(beans, {p, p + d * 2 + bend, p + d * 4 + bend, p + d * 6}, {.0016f, .0043f, .0042f, .0013f});
        }
        cast.curves.push_back(std::move(beans));
        cast.curves.push_back(std::move(sticks));
        cast.curves.push_back(std::move(crumbs));
        auto cast_id = site.prototype(std::move(cast));
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = site.strew(r, 1.5f * girth, .42f * spread);
            float roll = r.uniform() * kTwoPi, size = r.range(.8f, 1.2f), shade = r.range(.5f, 1);
            float mound = .13f * std::exp(-9 * std::pow(length(p) / (.6f * spread), 1.6f));
            site.add(cast_id, p + up * (mound + .015f), site.normal, roll, size, Vec3{1, .9f, .78f} * shade);
        }
        auto rocks = site.stones(caliche, stone, {.36f, .315f, .25f, .43f}, {.16f, .128f, .096f, .22f},
                                 {.25f, .18f, .115f, .3f});
        for (int i = 0; i < 380; ++i) {
            Rng r(seed.child("chip", i));
            Vec3 p = site.strew(r, 3 * girth, .5f * spread), tip = r.unit_sphere();
            float roll = r.uniform() * kTwoPi, size = .01f + .13f * std::pow(r.uniform(), 7.f),
                  shade = r.range(.65f, 1.1f);
            site.add(rocks[r.range_int(0, 4)], p + up * .02f, up + tip * .3f, roll, size, Vec3(shade));
        }
        auto tufts = site.tussocks(straw, grass, .3f, 85);
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("grass", i));
            Vec3 p = site.strew(r, 4 * girth, .52f * spread);
            float roll = r.uniform() * kTwoPi, size = r.range(.35f, 1.1f) * (1 - .85f * env.burn_severity),
                  shade = r.range(.55f, 1.05f);
            if (fbm(p * .8f, 3) < -.02f) continue;
            site.add(tufts[r.range_int(0, 3)], p + up * .015f, up, roll, size, Vec3(shade));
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
        out.estimated_mass_kg = 820 * kPi * girth * girth * height * .55f * stems.size();
        out.skeletons.push_back(std::move(tree));
        trim(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "mesquite_tree";
    out.category = "vegetation.tree";
    Mesquite(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mesquite_tree", "vegetation.tree",
                    "Multi-stemmed honey mesquite (Prosopis glandulosa) on a sandy coppice mound",
                    generate_asset)
