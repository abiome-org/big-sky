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

struct Leaf {
    float len, width, bend, sickle, fold, tint;
    int rows;
};

// Folded lanceolate blade. An optional second skin carries the underside,
// whose pigment differs from the adaxial cuticle.
void blade(Mesh &face, Mesh *back, Vec3 foot, Vec3 axis, Vec3 normal, const Leaf &f) {
    Vec3 side = normalize(cross(normal, axis));
    normal = cross(axis, side);
    auto skin = [&](Mesh &m, bool under) {
        for (int j = 0; j < f.rows; ++j) {
            float t = float(j) / (f.rows - 1);
            float w = .5f * f.width * std::max(.05f, std::pow(std::sin(kPi * std::pow(t, .82f)), .85f));
            Vec3 c = foot + axis * (f.len * t) + normal * (f.bend * f.len * t * t) +
                     side * (f.sickle * f.len * 4 * t * (1 - t));
            Vec3 n = normalize(normal - axis * (2 * f.bend * t));
            if (under) c -= n * .00035f;
            uint32_t k = m.positions.size();
            Vec3 lift = n * (w * f.fold);
            m.positions.insert(m.positions.end(), {c - side * w + lift, c, c + side * w + lift});
            SurfaceAttrs a;
            a.color_jitter = clampf(f.tint + .3f * t, -1, 1);
            a.sky_exposure = .85f;
            m.attrs.insert(m.attrs.end(), {a, a, a});
            m.attrs[k + 1].color_jitter = clampf(f.tint + .4f, -1, 1);
            if (!j) continue;
            for (uint32_t i = k - 3; i < k - 1; ++i) {
                if (under)
                    m.indices.insert(m.indices.end(), {i, i + 1, i + 3, i + 1, i + 4, i + 3});
                else
                    m.indices.insert(m.indices.end(), {i, i + 3, i + 1, i + 1, i + 3, i + 4});
            }
        }
    };
    skin(face, false);
    if (back) skin(*back, true);
}

struct RedGum {
    static constexpr int sprays = 8;
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    PartId bole = out.register_part("Smooth bole", "tree.trunk");
    PartId root = out.register_part("Root flare", "tree.root");
    PartId limb = out.register_part("Ascending limbs", "tree.branch");
    PartId shoots = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Pendulous leaves", "tree.foliage");
    PartId fruit = out.register_part("Gumnuts", "tree.fruit");
    PartId ribbon = out.register_part("Decorticating ribbons", "tree.bark");
    PartId litter = out.register_part("Shed bark and leaves", "ground.litter");
    PartId soil = out.register_part("Alluvial soil", "ground.soil");
    PartId stone = out.register_part("River cobbles", "ground.rock");
    PartId grass = out.register_part("Dry tussock", "ground.grass");
    MaterialId bark, bough, leaf, spent, strip, gumnut, earth, cobble, straw;
    Grounds site;
    TubeGraph tree;
    float height, spread, girth, fork, phase, shed;
    Vec3 lean, across;
    std::vector<int> crowns, hosts;

    RedGum(AssetGeometry &asset, Seed key, const AssetParams &params, const EnvState &state)
        : out(asset), seed(key), env(state), site(asset, key.child("ground"), 2) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(24.5f, 28.5f) * (.6f + .6f * env.age)), 8, 42);
        spread = clampf(params.get_float("spread", height * r.range(.62f, .72f)), 5, 30);
        girth = .5f *
                clampf(params.get_float("dbh", height * r.range(.041f, .049f) * (.7f + .5f * env.age)), .2f, 3);
        fork = height * r.range(.3f, .35f);
        phase = r.uniform() * kTwoPi;
        lean = heading(r);
        across = cross(up, lean);
        // Bark sheds through the warm season, exposing cream new periderm.
        shed = .5f + .5f * std::cos((env.season - .55f) * kTwoPi);
        tree.name = "Eucalyptus camaldulensis";
        materials();
    }

    void materials() {
        auto &lib = out.custom_materials;
        auto m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "River red gum periderm";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .29f, .225f}, .47f);
        m.density_kg_m3 = 900;
        m.roughness = .71f;
        m.bump_scale = 34;
        m.bump_strength = .07f;
        m.weathering_tint = {.19f, .168f, .135f};
        bark = lib.register_material(m);
        m.name = "Red gum branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.235f, .122f, .067f}, .39f);
        bough = lib.register_material(m);
        m.name = "Shed gum bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.205f, .137f, .088f}, .36f);
        m.roughness = .84f;
        m.bump_scale = 90;
        m.bump_strength = .2f;
        strip = lib.register_material(m);
        m.name = "Gumnut capsule";
        m.reflectance = Spectrum12::from_rgb_and_nir({.13f, .083f, .043f}, .29f);
        gumnut = lib.register_material(m);

        // Isobilateral blades: both faces carry the same blue-green bloom.
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Red gum leaf";
        m.reflectance = {{.055f, .06f, .066f, .097f, .118f, .092f, .073f, .06f, .29f, .5f, .52f, .5f}};
        m.transmittance = {{.002f, .004f, .009f, .045f, .066f, .033f, .019f, .007f, .185f, .3f, .31f, .3f}};
        m.roughness = .42f;
        m.coat_weight = .3f;
        m.coat_roughness = .32f;
        m.bump_scale = 210;
        m.bump_strength = .05f;
        m.moisture_darkening = .1f;
        m.weathering_tint = {.11f, .1f, .065f};
        leaf = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Cast gum leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.215f, .117f, .058f}, .43f);
        spent = lib.register_material(m);

        m = lib.get(mat_id(B::SierraSoil));
        m.name = "Floodplain silt";
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::GravelRoad));
        m.name = "River cobble";
        m.density_kg_m3 = 2650;
        m.bump_scale = 47;
        cobble = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Cured tussock";
        m.reflectance = Spectrum12::from_rgb_and_nir({.302f, .225f, .107f}, .44f);
        straw = lib.register_material(m);
    }

    int node(int parent, Vec3 p, float r, PartId part, uint8_t order) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    // Phototropic corrections after each loss of dominance leave slow S-bends.
    Vec3 spine(float z) const {
        float t = z / fork, u = std::max(t, 0.f);
        float sway = .072f * fork * std::sin(4.1f * u) * std::min(1.f, 2 * u);
        return up * z + lean * (fork * (.15f + .16f * env.wind_damage) * u * u + sway) +
               across * (.036f * fork * std::sin(3.2f * u + .5f) * std::min(1.f, 2 * u));
    }

    int stem(Seed key, int at, Vec3 p, Vec3 along, Vec3 goal, float len, float r0, float r1, int steps,
             uint8_t order) {
        Rng r(key);
        Vec3 side = normalize(cross(up, goal) + Vec3{.01f, 0, 0});
        float bow = r.range(.35f, .75f), turn = r.range(0, 2);
        if (r.chance(.5f)) bow = -bow;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 kink = r.unit_sphere();
            Vec3 aim = goal + side * (bow * std::sin(6.5f * t + turn)) + up * (.55f * t);
            along = normalize(along + aim * .42f + kink * .17f - up * (.2f * env.snow_load * t));
            p += along * (len / steps);
            at = node(at, p, lerpf(r0, r1, std::pow(t, .85f)), limb, order);
            if (j * 2 >= steps) crowns.push_back(at);
            if (j * 3 == steps * 2 || (j * 3 == steps && order == 1)) hosts.push_back(at);
        }
        return at;
    }

    void trunk() {
        int at = -1;
        for (int i = 0; i <= 18; ++i) {
            float z = lerpf(-.7f, fork, i / 18.f), t = std::max(0.f, z) / fork;
            float r = girth * (lerpf(1, .7f, t) + .34f * std::exp(-z / (1.3f * girth)));
            at = node(at, spine(z), std::min(r, 1.62f * girth), bole, 0);
        }
        Vec3 along = normalize(spine(fork) - spine(fork * .95f));
        // Uneven co-leaders. The dominant one bends back over the lean while
        // the weaker ones carry lower, detached foliage masses.
        struct Leader {
            float angle, rise, len, width;
            int base;
        };
        const Leader leaders[] = {{2.7f, 2.6f, .47f, .58f, 0}, {-.5f, 1.15f, .46f, .52f, 0},
                                  {1.2f, .95f, .38f, .36f, 2}, {4.1f, 1.f, .39f, .38f, 1},
                                  {-1.5f, 1.9f, .43f, .4f, 0}, {2.5f, .75f, .29f, .26f, 4}};
        for (int i = 0; i < int(std::size(leaders)); ++i) {
            Seed key = seed.child("leader", i);
            Rng r(key);
            const Leader &l = leaders[i];
            float loss = r.uniform(), turn = r.range(-.25f, .25f);
            Vec3 goal =
                normalize(lean * std::cos(l.angle + turn) + across * std::sin(l.angle + turn) + up * l.rise);
            int base = at - l.base;
            float width = girth * l.width;
            if (i > 1 && loss < .6f * env.wind_damage) {
                snapped(key.child("stub"), base, goal, width, .07f * height);
                continue;
            }
            Vec3 start = tree.nodes[base].pos;
            int tip =
                stem(key.child("axis"), base, start, along, goal, l.len * height, width, .27f * width, 12, 1);
            for (int k = 0; k < 5; ++k) {
                Rng f(key.child("fork", k));
                int from = tip - 9 + 2 * std::min(k, 3) + k / 4;
                float a = i + 2.2f * k + f.range(-.4f, .4f), lift = f.range(.35f, 1.15f);
                Vec3 dir = normalize(goal * .55f + radial(a) + up * lift);
                float len = height * f.range(.13f, .21f) * (1 - .1f * k),
                      w = tree.nodes[from].radius * f.range(.42f, .6f);
                Vec3 at_dir = normalize(tree.nodes[from].pos - tree.nodes[from - 1].pos);
                stem(key.child("bough", k), from, tree.nodes[from].pos, at_dir, dir, len, w, .3f * w, 7, 2);
            }
        }
    }

    void snapped(Seed key, int base, Vec3 dir, float width, float len) {
        Rng r(key);
        Vec3 p = tree.nodes[base].pos;
        int at = base;
        for (int j = 1; j <= 5; ++j) {
            Vec3 kink = r.unit_sphere();
            dir = normalize(dir + kink * .22f);
            p += dir * (len * .2f);
            at = node(at, p, width * (j < 5 ? 1 - .1f * j : .22f), limb, 9);
        }
    }

    // Leaves mass in umbrella tufts at the limb ends. Seed buds around each
    // terminal instead of filling one common envelope.
    std::vector<Vec3> buds() const {
        std::vector<Vec3> points;
        for (size_t i = 0; i < crowns.size(); ++i) {
            const Node &n = tree.nodes[crowns[i]];
            Rng r(seed.child("tuft", i));
            float t = saturate(n.radius / (.12f * girth)), pick = r.uniform();
            float size = height * r.range(.056f, .094f);
            if (pick <
                .26f + .5f * smoothstep(.8f, 2.4f, t) + .7f * (1 - smoothstep(.46f, .62f, n.pos.z / height)))
                continue;
            Vec3 along = normalize(n.pos - tree.nodes[n.parent].pos);
            Vec3 stray = r.unit_sphere();
            Vec3 c = n.pos + (along * .75f + up * .45f + stray * .45f) * size;
            for (int j = 0; j < 58; ++j) {
                Vec3 d = r.unit_sphere();
                float shell = std::pow(r.uniform(), .45f);
                d.z = d.z < 0 ? d.z * .45f : d.z * .8f;
                points.push_back(c + d * (size * shell));
            }
        }
        return points;
    }

    void crown() {
        Habit h{.015f * height, .16f * height, .022f * height, .5f, .27f, up * .12f};
        std::vector<int> founders;
        for (int id : crowns)
            if (tree.nodes[id].order != 9) founders.push_back(id);
        colonize(tree, founders, buds(), h, seed.child("crown"), {{}, 0, -1, bough, limb, 3, env.age});
        thicken(tree, .0058f, 2.15f);
        die_back(tree, .008f);
    }

    // The prototype hangs from its origin along -Z, so instances stay near
    // upright whatever the bearing of the branch.
    void spray(int k) {
        Seed key = seed.child("spray", k);
        Prototype p;
        p.name = "Red gum branchlet " + std::to_string(k);
        auto wood = strands("Weeping branchlets", bough, shoots, Type::RoundBSpline);
        Mesh live = surface("Falcate leaves", leaf, foliage), dry = surface("Senescent leaves", spent, foliage);
        Mesh nuts = surface("Capsules", gumnut, fruit);
        int arms = 5 + k % 3;
        for (int a = 0; a < arms; ++a) {
            Seed arm = key.child("arm", a);
            Rng g(arm);
            Vec3 side = radial(a * golden + g.range(-.4f, .4f));
            float reach = g.range(.16f, .42f), rise = g.range(-.02f, .2f), fall = g.range(.3f, .72f);
            Vec3 wander = g.unit_sphere() * .05f;
            auto along = [&](float t) {
                return side * (reach * (1 - (1 - t) * (1 - t))) +
                       up * (rise * std::sin(kPi * std::min(1.f, 1.3f * t)) - fall * t * t * t) +
                       wander * std::sin(5 * t);
            };
            twig(wood, {along(0), along(.2f), along(.4f), along(.6f), along(.8f), along(1)},
                 {.0046f, .0038f, .003f, .0024f, .0017f, .0011f}, g.range(-.5f, .5f));
            int count = g.range_int(13, 19);
            for (int j = 0; j < count; ++j) {
                float t = .26f + .74f * (j + g.uniform()) / count;
                Vec3 foot = along(t), axis = normalize(along(t + .03f) - along(t));
                Vec3 out_ = Basis::from_normal(axis).to_world(radial(golden * j + g.range(-.4f, .4f)));
                Vec3 stem_end = foot + normalize(out_ + axis * .6f - up * .5f) * g.range(.014f, .026f);
                wood.add_strand({foot, stem_end}, {.0009f, .0007f});
                Vec3 stray = g.unit_sphere();
                Vec3 dir = normalize(out_ * .34f + axis * .3f - up * 1.15f + stray * .3f);
                Vec3 n = heading(g);
                Leaf f{g.range(.115f, .205f),
                       g.range(.014f, .023f),
                       g.range(-.12f, .12f),
                       g.range(.05f, .13f),
                       g.range(-.15f, .15f),
                       g.range(-.85f, .6f),
                       8};
                bool old = g.chance(.02f + .035f * (1 - env.moisture));
                blade(old ? dry : live, nullptr, stem_end, dir, normalize(n - dir * dot(n, dir)), f);
            }
            if (a % 3 == 1 && env.age > .3f) {
                Vec3 hub = along(.5f);
                for (int j = 0; j < 7; ++j) {
                    Vec3 d = normalize(radial(j * golden) + up * g.range(-.9f, .4f));
                    Vec3 end = hub + d * .017f;
                    wood.add_strand({hub, end}, {.0008f, .0007f});
                    capsule(nuts, end, d);
                }
            }
        }
        for (Mesh *m : {&live, &dry, &nuts})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                p.meshes.push_back(std::move(*m));
            }
        p.curves.push_back(std::move(wood));
        site.prototype(std::move(p));
    }

    // Hemispherical cup, raised disc rim and exserted valves.
    static void capsule(Mesh &m, Vec3 c, Vec3 axis) {
        Mat4 xf = orient(c, axis, 0, .001f);
        constexpr int sides = 8;
        uint32_t base = m.positions.size();
        constexpr std::array<Vec2, 6> cup{
            {{.4f, 0}, {2.4f, 1}, {3.2f, 3}, {3.5f, 4.4f}, {2.1f, 5}, {.2f, 6.6f}}};
        for (int j = 0; j < int(cup.size()); ++j)
            for (int i = 0; i < sides; ++i) {
                m.positions.push_back(
                    xf.transform_point(radial(kTwoPi * i / sides) * cup[j].x + up * cup[j].y));
                m.attrs.push_back({});
                if (!j) continue;
                uint32_t u = base + (j - 1) * sides + i, v = base + (j - 1) * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {u, v, v + sides, u, v + sides, u + sides});
            }
    }

    void leaf_out() {
        std::vector<int> children(tree.nodes.size());
        for (auto &n : tree.nodes)
            if (n.parent >= 0) ++children[n.parent];
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            const Node &n = tree.nodes[i];
            if (n.order != 3 || n.radius > .021f) continue;
            Rng r(seed.child("flush", i));
            Vec3 along = normalize(n.pos - tree.nodes[n.parent].pos);
            int count = children[i] ? 1 : 4;
            for (int j = 0; j < count; ++j) {
                float scorch = saturate(1.7f * env.burn_severity - n.pos.z / height);
                float kept = r.uniform(), roll = r.uniform() * kTwoPi, size = r.range(.82f, 1.3f);
                float light = r.range(.76f, 1.18f), hue = r.uniform();
                Vec3 stray = r.unit_sphere();
                if (kept < .85f * scorch + .3f * env.wind_damage + (children[i] ? .1f : 0)) continue;
                Vec3 tilt = up + (along * Vec3{1, 1, 0}) * .3f + stray * .2f + lean * (.3f * env.wind_damage);
                Vec3 tint = lerp({.88f, 1, 1.04f}, {1.16f, 1.02f, .74f}, hue * hue) * light;
                tint = lerp(tint, {1.6f, .74f, .4f}, scorch);
                Vec3 p = n.pos + along * (.09f * j);
                site.add(r.range_int(0, sprays - 1), p, tilt, roll, size, tint);
            }
        }
    }

    // Successive sheets of dead bark peel away at different dates, leaving a
    // patchwork whose ages read as cream, grey, salmon and ochre.
    Skin periderm(const Site &x, Vec3 offset) const {
        Vec3 round = radial(x.angle) * std::max(.08f, x.radius);
        Vec3 q = (round * 1.7f + up * (x.s * .4f)) + offset;
        float warp = fbm(q * 2.3f, 3);
        float sheet = fbm(q + Vec3(.55f * warp), 4) + .12f * gradient_noise(q * 7);
        float later = fbm(q * 1.31f + Vec3{9, 4, 2} + Vec3(.4f * warp), 4) + .1f * gradient_noise(q * 9);
        float grain = gradient_noise((round * 46 + up * (x.s * 5)) + offset);
        Vec4 c{.415f, .365f, .278f, .53f}; // fresh cream
        auto over = [&](Vec4 next, float f) { c = c + (next + c * -1) * f; };
        over({.205f, .189f, .168f, .37f}, smoothstep(-.06f, -.02f, sheet));
        over({.3f, .168f, .083f, .44f}, .9f * smoothstep(.09f, .12f, sheet));
        over({.152f, .14f, .128f, .3f}, smoothstep(.16f, .19f, later));
        over({.36f, .225f, .135f, .5f}, .75f * shed * smoothstep(.03f, .06f, -later - .1f));
        // Edges of the older sheets stand proud and cast a thin shadow line.
        float edge = 1 - smoothstep(0, .02f, std::abs(sheet + .04f));
        float edge2 = 1 - smoothstep(0, .016f, std::abs(later - .175f));
        Skin k;
        float step = std::min(.006f, .05f * x.radius);
        k.lift = step * (smoothstep(-.06f, -.02f, sheet) + smoothstep(.2f, .23f, later) + .25f * grain);
        k.lift += x.radius * .06f * fbm(x.p * (.7f / std::max(.16f, x.radius)), 3);
        k.ao = 1 - .42f * std::max(edge, edge2);
        k.jitter = .5f * grain + .5f * warp;
        // Persistent box bark clothes the butt.
        float rough =
            1 - smoothstep(.055f, .105f, x.p.z / height + .022f * warp + .5f * (x.radius < .4f * girth));
        if (rough > 0) {
            Vec3 b = round * 15 + up * (x.s * 3.1f) + offset;
            Vec2 cell = worley_noise(b + Vec3(.7f * gradient_noise(b * .6f)));
            float cleft = 1 - smoothstep(.04f, .3f, cell.y - cell.x);
            float fibre = gradient_noise(b * Vec3{3, 3, .8f});
            Vec4 old = Vec4{.142f, .122f, .103f, .26f} * (1 + .5f * fibre);
            old = old + (Vec4{.045f, .031f, .023f, .1f} + old * -1) * (.85f * cleft);
            over(old, rough);
            k.lift += rough * (.031f - .034f * cleft + .012f * fibre);
            k.ao = lerpf(k.ao, 1 - .6f * cleft, rough);
        }
        // Tannin runs below the forks and wounds.
        float run = smoothstep(.22f, .5f, gradient_noise(round * 9 + up * (x.s * .24f) + offset));
        over({.11f, .075f, .052f, .22f}, .3f * run * (.4f + env.weathering));
        k.pigment = c;
        return k;
    }

    Vec4 charring(Vec4 c, Vec3 p) const {
        if (env.burn_severity <= 0) return c;
        float line = height * env.burn_severity * (.25f + .5f * value_noise(p * Vec3{1.4f, 1.4f, .4f}));
        float f = 1 - smoothstep(line * .86f, line, p.z);
        return c + (Vec4{.014f, .012f, .011f, .022f} + c * -1) * (f * .96f);
    }

    void timber() {
        Mesh m = surface("Gum wood", bark, bole);
        auto fine = strands("Fine branches", bough, shoots, Type::RoundBSpline);
        auto axes = growth_axes(tree);
        constexpr float thin = .021f;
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
                SweepSpec spec{thick.back().part == root ? 64 : 192, .16f, .042f, girth};
                sweep(m, thick, thick[0].parent >= 0, spec, [&](const Site &x) {
                    Skin s = periderm(x, offset);
                    if (foot) {
                        float flare = std::exp(-2.1f * std::max(0.f, x.p.z) / girth);
                        float lobe = std::pow(
                            .5f + .5f * std::cos(5 * x.angle + phase + .7f * std::sin(2 * x.angle)), 2.f);
                        s.lift += girth * flare * (.62f * lobe - .2f);
                    }
                    s.pigment = charring(s.pigment, x.p);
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
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("root", i));
            // Follow the crests of the flare so each lateral extends a buttress.
            float angle = (kTwoPi * i - phase) / 5 + r.range(-.1f, .1f);
            Vec3 d = radial(angle), side = cross(up, d);
            float reach = girth * r.range(1.6f, 2.7f), width = girth * r.range(.2f, .33f),
                  bow = r.range(-.4f, .4f);
            int at = 1;
            for (int j = 1; j <= 8; ++j) {
                float t = j / 8.f;
                Vec3 p = site.at(d * (girth * .9f + reach * t) + side * (reach * bow * t * t));
                p.z += .42f * girth * std::exp(-4.5f * t) - .2f * smoothstep(.35f, 1, t);
                at = node(at, p, width * (1 - .8f * t) + .015f, root, 9);
            }
        }
    }

    // Curling strip of outer bark: pale inner face, dark weathered outer face.
    void peel(Mesh &m, Seed key, const std::vector<Vec3> &line, Vec3 normal, float width, float curl) const {
        Rng r(key);
        constexpr int cols = 5;
        int rows = line.size();
        float shade = r.range(.7f, 1.25f), roll = r.range(-1.6f, 1.6f), phase_ = r.uniform() * kTwoPi;
        uint32_t base = m.positions.size();
        for (int j = 0; j < rows; ++j) {
            float t = float(j) / (rows - 1);
            Vec3 axis = normalize(line[std::min(j + 1, rows - 1)] - line[std::max(j - 1, 0)]);
            Vec3 n = normalize(normal - axis * dot(normal, axis)), side = cross(axis, n);
            float a = roll * t * t;
            Vec3 x = side * std::cos(a) + n * std::sin(a), y = n * std::cos(a) - side * std::sin(a);
            float w = .5f * width * (.35f + .65f * std::sin(kPi * std::min(1.f, .12f + .8f * t))) *
                      (1 + .2f * std::sin(9 * t + phase_));
            float bend = curl * (.35f + .65f * t);
            for (int i = 0; i < cols; ++i) {
                float u = 2.f * i / (cols - 1) - 1, b = bend * u;
                float arc = bend > .05f ? std::sin(b) / bend : u,
                      sag = bend > .05f ? (1 - std::cos(b)) / bend : 0;
                m.positions.push_back(line[j] + x * (w * arc) + y * (w * sag));
                float grain = gradient_noise(Vec3{u * 3 + phase_, t * 7, phase_});
                Vec4 c = Vec4{.235f, .155f, .098f, .38f} * (shade * (1 + .45f * grain));
                m.vertex_albedo.push_back(charring(c, line[j]));
                SurfaceAttrs at;
                at.color_jitter = clampf(grain, -1, 1);
                at.height_above_ground = line[j].z;
                at.ao = .8f;
                m.attrs.push_back(at);
                if (j && i) {
                    uint32_t q = base + j * cols + i;
                    m.indices.insert(m.indices.end(), {q - cols - 1, q - cols, q, q - cols - 1, q, q - 1});
                }
            }
        }
    }

    void ribbons() {
        Mesh hung = surface("Hanging bark ribbons", strip, ribbon),
             cast = surface("Shed bark strips", strip, litter);
        hung.double_sided = cast.double_sided = true;
        // Strips stay hinged at their upper end and gather in the forks.
        std::vector<int> anchors = hosts;
        for (int i = 5; i <= 18; ++i)
            anchors.push_back(i);
        int count = int((60 + 70 * shed) * (.6f + .6f * env.weathering) * (1 - .9f * env.burn_severity));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("ribbon", i);
            Rng r(key);
            const Node &n = tree.nodes[anchors[r.range_int(0, int(anchors.size()) - 1)]];
            const Node &below = tree.nodes[std::max(0, n.parent)];
            Vec3 axis = normalize(n.pos - below.pos), out_ = heading(r);
            out_ = normalize(out_ - axis * dot(out_, axis));
            float len = height * (.018f + .075f * std::pow(r.uniform(), 2.f)), width = r.range(.03f, .1f);
            float drift = r.range(.05f, .3f), slide = r.uniform(), curl = r.range(.4f, 2.6f),
                  sway = r.range(-.12f, .12f);
            Vec3 p = lerp(below.pos, n.pos, slide) + out_ * (lerpf(below.radius, n.radius, slide) * 1.04f);
            Vec3 side = cross(up, out_);
            std::vector<Vec3> line;
            for (int j = 0; j <= 14; ++j) {
                float t = j / 14.f;
                line.push_back(p - axis * (len * std::min(t, .15f)) - up * (len * std::max(0.f, t - .15f)) +
                               out_ * (len * drift * std::sin(1.9f * t) * t) +
                               side * (len * sway * std::sin(5 * t) * t));
            }
            peel(hung, key, line, out_, width, curl);
        }
        for (int i = 0; i < 230; ++i) {
            Seed key = seed.child("fallen", i);
            Rng r(key);
            float len = r.range(.25f, 1.7f);
            Vec3 c = site.strew(r, 1.3f * girth, .42f * spread), d = heading(r), side = cross(up, d);
            float curl = r.range(.9f, 3), bow = r.range(-.25f, .25f), width = r.range(.03f, .12f),
                  rise = r.range(.01f, .09f);
            std::vector<Vec3> line;
            for (int j = 0; j <= 12; ++j) {
                float t = j / 12.f;
                Vec3 p = site.at(c + d * (len * (t - .5f)) + side * (len * bow * 4 * t * (1 - t)));
                line.push_back(p + up * (.012f + rise * std::sin(kPi * t)));
            }
            peel(cast, key, line, up, width, curl);
        }
        for (Mesh *m : {&hung, &cast})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                out.meshes.push_back(std::move(*m));
            }
    }

    void floor() {
        auto &h = out.terrain_hint;
        h.preferred_target_z = .36f * height;
        h.preferred_camera_dist = 1.7f * height;
        h.accent_material = mat_id(B::SierraSoil);
        h.grass_density = .5f;
        Plot plot{{.128f, .092f, .062f, .2f}, {.094f, .064f, .038f, .149f}, .5f * spread, .09f, .04f};
        site.drape(plot, earth, soil);
        Prototype cast;
        cast.name = "Gum leaf litter";
        Mesh dry = surface("Cast leaves", spent, litter);
        auto sticks = strands("Fallen branchlets", bough, litter, Type::RoundBSpline);
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("cast leaf", i));
            Vec2 xy = r.disk() * .42f;
            Vec3 d = heading(r), n = r.unit_sphere();
            float lift = r.range(.005f, .02f);
            Leaf f{r.range(.1f, .18f),
                   r.range(.013f, .022f),
                   r.range(-.1f, .25f),
                   r.range(.04f, .12f),
                   r.range(-.4f, .6f),
                   r.range(-.9f, .9f),
                   6};
            blade(dry, nullptr, {xy.x, xy.y, lift}, d, up + n * .35f, f);
            if (i % 6) continue;
            Vec3 p{xy.y, xy.x, .008f}, bend = heading(r) * .06f;
            twig(sticks, {p, p + d * .13f + bend, p + d * .3f + up * .012f, p + d * .44f},
                 {.004f, .0035f, .0026f, .0014f});
        }
        geom_ops::compute_normals(dry);
        cast.meshes.push_back(std::move(dry));
        cast.curves.push_back(std::move(sticks));
        auto cast_id = site.prototype(std::move(cast));
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = site.strew(r, girth, .5f * spread);
            float roll = r.uniform() * kTwoPi;
            Vec3 tint = lerp({1.05f, .92f, .82f}, {.6f, .55f, .52f}, r.uniform());
            site.add(cast_id, p + up * .012f, site.normal, roll, r.range(.75f, 1.2f), tint);
        }
        auto rocks = site.stones(cobble, stone, {.24f, .2f, .16f, .3f}, {.1f, .085f, .072f, .15f},
                                 {.13f, .094f, .064f, .2f});
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("cobble", i));
            Vec3 p = site.strew(r, 1.5f * girth, .55f * spread), tip = r.unit_sphere();
            float roll = r.uniform() * kTwoPi;
            float size = .02f + .21f * std::pow(r.uniform(), 6.f), shade = r.range(.6f, 1.1f);
            site.add(rocks[r.range_int(0, 4)], p, up + tip * .3f, roll, size, Vec3(shade));
        }
        auto tufts = site.tussocks(straw, grass, .42f, 110);
        for (int i = 0; i < 520; ++i) {
            Rng r(seed.child("grass", i));
            Vec3 p = site.strew(r, 1.6f * girth, .58f * spread);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.4f, 1.15f) * (1 - .8f * env.burn_severity), shade = r.range(.55f, 1);
            if (fbm(p * .45f, 3) < .02f) continue;
            site.add(tufts[r.range_int(0, 3)], p, up, roll, size, Vec3(shade));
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
        ribbons();
        floor();
        out.estimated_mass_kg = 900 * kPi * girth * girth * (fork * .8f + height * .34f);
        out.skeletons.push_back(std::move(tree));
        trim(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "eucalyptus_gum";
    out.category = "vegetation.tree";
    RedGum(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("eucalyptus_gum", "vegetation.tree",
                    "River red gum (Eucalyptus camaldulensis) shedding ribbon bark over a high open crown",
                    generate_asset)
