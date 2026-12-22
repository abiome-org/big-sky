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

struct Olive {
    static constexpr int cords = 6, sprays = 8;
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    PartId bole = out.register_part("Fluted hollow bole", "tree.trunk");
    PartId root = out.register_part("Surface roots", "tree.root");
    PartId limb = out.register_part("Scaffold limbs", "tree.branch");
    PartId shoots = out.register_part("Fruiting shoots", "tree.twig");
    PartId foliage = out.register_part("Olive leaves", "tree.foliage");
    PartId fruit = out.register_part("Drupes", "tree.fruit");
    PartId litter = out.register_part("Leaf cast", "ground.litter");
    PartId soil = out.register_part("Terra rossa", "ground.soil");
    PartId stone = out.register_part("Limestone fieldstones", "ground.rock");
    PartId grass = out.register_part("Dry annual grass", "ground.grass");
    MaterialId bark, bough, upper, lower, spent, drupe, earth, limestone, straw;
    Grounds site;
    TubeGraph tree;
    float height, spread, girth, fork, phase, twist;
    Vec3 lean;
    std::vector<int> crowns;

    Olive(AssetGeometry &asset, Seed key, const AssetParams &params, const EnvState &state)
        : out(asset), seed(key), env(state), site(asset, key.child("ground"), 2.2f) {
        Rng r(seed.child("habit"));
        float vigor = .62f + .56f * env.age;
        height = clampf(params.get_float("height", r.range(6.2f, 7.1f) * vigor), 3, 11);
        spread = clampf(params.get_float("spread", height * r.range(1.12f, 1.24f)), 2.5f, 14);
        girth = .5f * clampf(params.get_float("dbh", height * r.range(.155f, .185f) * (.5f + .77f * env.age)),
                             .15f, 2.6f);
        fork = height * r.range(.255f, .295f);
        twist = r.range(.62f, .95f);
        if (r.chance(.5f)) twist = -twist;
        // The windward cord has died back and opened the cavity.
        float windward = kHalfPi + r.range(-.5f, .5f);
        phase = windward - kTwoPi / cords - twist * .42f * fork;
        lean = heading(r) * (.11f + .3f * env.wind_damage);
        tree.name = "Olea europaea";
        materials();
    }

    void materials() {
        auto &lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Olive rhytidome";
        m.reflectance = Spectrum12::from_rgb_and_nir({.168f, .152f, .128f}, .275f);
        m.density_kg_m3 = 990;
        m.roughness = .9f;
        m.bump_scale = 66;
        m.bump_strength = .5f;
        m.weathering_tint = {.115f, .108f, .088f};
        bark = lib.register_material(m);
        m.name = "Olive shoot bark";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = Spectrum12::from_rgb_and_nir({.215f, .2f, .158f}, .34f);
        m.bump_scale = 190;
        m.bump_strength = .2f;
        bough = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Olive adaxial cuticle";
        m.reflectance = {{.061f, .066f, .072f, .098f, .121f, .101f, .083f, .071f, .295f, .478f, .497f, .48f}};
        // The transmitted path crosses both skins, so each carries half of the
        // optical depth of this thick, felted leaf.
        m.transmittance = {{.04f, .05f, .07f, .15f, .2f, .15f, .12f, .07f, .36f, .48f, .5f, .49f}};
        m.roughness = .4f;
        m.coat_weight = .32f;
        m.coat_roughness = .33f;
        m.bump_scale = 420;
        m.bump_strength = .06f;
        m.moisture_darkening = .1f;
        m.weathering_tint = {.13f, .122f, .09f};
        upper = lib.register_material(m);
        m.name = "Olive peltate felt";
        m.reflectance = {{.212f, .234f, .252f, .288f, .309f, .296f, .28f, .266f, .4f, .482f, .492f, .478f}};
        m.roughness = .72f;
        m.coat_weight = .05f;
        lower = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Cast olive leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.232f, .163f, .087f}, .42f);
        spent = lib.register_material(m);

        m = lib.get(mat_id(B::DefaultNeutral));
        m.name = "Olive drupe";
        float ripe = smoothstep(.62f, .86f, env.season);
        m.reflectance =
            Spectrum12::from_rgb_and_nir(lerp({.082f, .116f, .026f}, {.021f, .012f, .019f}, ripe), .36f);
        m.roughness = .34f;
        m.coat_weight = .3f;
        drupe = lib.register_material(m);

        m = lib.get(mat_id(B::SierraSoil));
        m.name = "Terra rossa";
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Limestone fieldstone";
        m.density_kg_m3 = 2550;
        m.bump_scale = 41;
        m.bump_strength = .3f;
        limestone = lib.register_material(m);
        m = lib.get(mat_id(B::DryGrass));
        m.name = "Bleached annual grass";
        m.reflectance = Spectrum12::from_rgb_and_nir({.318f, .243f, .118f}, .44f);
        straw = lib.register_material(m);
    }

    int node(int parent, Vec3 p, float r, PartId part, uint8_t order) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    Vec3 spine(float z) const {
        float t = z / fork;
        return up * z + lean * (z * t) + radial(phase) * (.14f * girth * std::sin(2.7f * t));
    }

    float cord_angle(int k, float z) const { return phase + kTwoPi * k / cords + twist * z; }

    // Centuries of sectorial growth leave the bole as a rope of separate
    // cords around rotted heartwood. Intersect a ray from the axis with the
    // union of the cords and let one die back to expose the cavity.
    Skin rope(const Site &x) const {
        float z = x.p.z, t = saturate(z / fork);
        Vec3 d = x.p - spine(z);
        float theta = std::atan2(d.y, d.x);
        float splay = 1 + .62f * std::exp(-3.4f * std::max(z, 0.f) / fork);
        float cavity = saturate(1.4f * env.age) * smoothstep(.0f, .2f, t) * (1 - smoothstep(.5f, .74f, t));
        float sum = 0;
        for (int k = 0; k < cords; ++k) {
            float wander = .19f * std::sin(3.1f * t + 2.3f * k) + .11f * std::sin(7.3f * t + 5.1f * k);
            float phi = theta - cord_angle(k, z) - wander;
            if (k == 0 || k == 2) phi += (k ? -.36f : .36f) * cavity;
            float rho = girth * (.44f + .1f * std::sin(k * 2.17f + phase) + .06f * std::sin(5 * t + 1.7f * k));
            float dist = girth * (.56f + .06f * std::sin(4.1f * k)) * splay;
            if (k == 1) rho *= 1 - .86f * cavity;
            if (k == 4) rho *= 1 - .46f * env.age * smoothstep(.34f, .52f, t) * (1 - smoothstep(.72f, .95f, t));
            float c = std::cos(phi), y = dist * std::sin(phi);
            float disc = rho * rho - y * y;
            if (c <= 0 || disc <= 0) continue;
            float reach = dist * c + std::sqrt(disc);
            sum += std::pow(reach / girth, 14.f);
        }
        float taper = 1 - .8f * smoothstep(.62f, .93f, z / fork);
        float shell = taper * girth * std::pow(sum + std::pow(lerpf(.36f, .16f, cavity), 14.f), 1 / 14.f);
        float hollow = 1 - smoothstep(.4f, .78f, shell / (taper * girth));
        float crease = 1 - smoothstep(.62f, .92f, shell / (taper * girth * splay));
        Skin out_skin = plates(x.p + d * .2f, theta - twist * z, z, shell, 1);
        out_skin.lift += shell - x.radius;
        out_skin.ao *= 1 - .5f * crease - .3f * hollow;
        Vec4 rot{.052f, .034f, .02f, .11f};
        out_skin.pigment = out_skin.pigment + (rot + out_skin.pigment * -1) * (.9f * hollow);
        return out_skin;
    }

    // Small silver-grey plates split along the grain, over burls and pruning
    // scars. Orange-brown inner bark shows only in fresh fissures.
    Skin plates(Vec3 p, float angle, float s, float r, float old) const {
        Vec3 q = Vec3{std::cos(angle), std::sin(angle), 0} * (r * 21) + up * (s * 6.1f);
        float warp = gradient_noise(q * .43f);
        float burl = fbm(p * 2.9f, 3);
        Vec2 cell = worley_noise(q + Vec3(.8f * warp));
        float gap = cell.y - cell.x;
        float cleft = 1 - smoothstep(.03f, .27f, gap);
        float fibre = gradient_noise(q * Vec3{2.6f, 2.6f, .72f});
        float lift = std::min(.034f, .1f * r);
        Skin k;
        k.lift = lift * old * (.31f * fibre - .72f * cleft + .2f) + r * (.17f * burl) * old;
        k.ao = 1 - old * (.62f * cleft + .2f * saturate(-fibre));
        float weather = smoothstep(-.3f, .5f, fbm(p * 3.7f, 3) + .3f * fibre);
        Vec4 c = Vec4{.13f, .112f, .088f, .23f} + Vec4{.118f, .117f, .108f, .115f} * weather;
        c = c + (Vec4{.07f, .046f, .028f, .13f} + c * -1) * (.78f * cleft * old);
        // Crustose lichen favours the older plates on the shaded flank.
        float crust =
            smoothstep(.23f, .46f, fbm(p * 11, 3) + .16f * p.y / (r + .1f) - .1f + .22f * env.moisture);
        k.pigment = c + (Vec4{.262f, .272f, .206f, .36f} + c * -1) * (.55f * crust * old);
        k.jitter = 1.1f * fibre + .5f * burl;
        return k;
    }

    Vec4 charring(Vec4 c, Vec3 p) const {
        if (env.burn_severity <= 0) return c;
        float line = height * env.burn_severity * (.3f + .6f * value_noise(p * Vec3{2, 2, .7f}));
        float f = 1 - smoothstep(line * .82f, line, p.z);
        return c + (Vec4{.014f, .012f, .011f, .022f} + c * -1) * (f * .96f);
    }

    void trunk() {
        int parent = -1;
        for (int i = 0; i <= 14; ++i) {
            float z = lerpf(-.5f, .93f * fork, i / 14.f);
            parent = node(parent, spine(z), girth * (i > 12 ? .3f : 1), bole, 0);
        }
        // Each living cord feeds its own scaffold limb.
        for (int k = 0; k < cords; ++k) {
            Seed key = seed.child("scaffold", k);
            Rng r(key);
            if (k == 1 && env.age > .4f) continue;
            float base = fork * r.range(.6f, .74f);
            Vec3 dir = radial(cord_angle(k, base)), across = cross(up, dir) * (twist > 0 ? 1.f : -1.f);
            Vec3 p = spine(base) + dir * (.52f * girth);
            float width = girth * r.range(.4f, .5f), open = k == 3 ? .4f : r.range(.85f, 1.35f);
            float reach = height * r.range(.4f, .5f);
            Vec3 along = normalize(up + across * .45f + dir * .18f);
            int at = node(6, p, width * .9f, limb, 1);
            constexpr int steps = 11;
            for (int j = 1; j <= steps; ++j) {
                float t = float(j) / steps;
                Vec3 kink = r.unit_sphere();
                Vec3 goal = normalize(dir * open + up * (1.1f - .7f * t - .3f * env.snow_load) + across * .2f);
                along = normalize(along + goal * .4f + kink * .36f);
                p += along * (reach / steps);
                at = node(at, p, width * lerpf(1, .3f, std::pow(t, .85f)), limb, 1);
                if (j >= 4) crowns.push_back(at);
            }
        }
    }

    // Overlapping foliage domes with sky between them, as in a crown opened
    // by pruning. Buds favour the outer shell where light reaches.
    std::vector<Vec3> buds() const {
        std::vector<Vec3> points;
        float half = .5f * spread;
        struct Dome {
            Vec3 c;
            float r;
        };
        std::vector<Dome> domes;
        for (int i = 0; i < 21; ++i) {
            Rng r(seed.child("dome", i));
            float t = (i + .5f) / 21, a = i * golden + phase;
            float wide = r.range(.125f, .2f), out_ = r.range(.88f, 1.06f), jig = r.range(-.05f, .05f);
            float ring = std::sqrt(t) * .84f * out_;
            float z = .43f + .4f * std::sqrt(std::max(0.f, 1 - ring * ring * 1.42f)) + jig;
            // Pickers keep the crown lifted over the open side of the bole.
            z += .13f * smoothstep(.25f, .85f, std::sin(a)) * smoothstep(.35f, .6f, ring);
            Vec3 c = radial(a) * (ring * half) + up * (z * height) + lean * height * .5f;
            float bite = r.uniform();
            if (bite < env.wind_damage * (.5f + .5f * dot(radial(a), normalize(lean)))) continue;
            domes.push_back({c, wide * height});
        }
        for (size_t i = 0; i < domes.size(); ++i) {
            Rng r(seed.child("buds", i));
            for (int j = 0; j < 150; ++j) {
                Vec3 d = r.unit_sphere();
                float shell = std::pow(r.uniform(), .42f);
                if (d.z < -.4f) d.z *= .5f;
                points.push_back(domes[i].c + d * Vec3{1, 1, .8f} * (domes[i].r * shell));
            }
        }
        return points;
    }

    void spray(int k) {
        Seed key = seed.child("spray", k);
        Rng r(key);
        Prototype p;
        p.name = "Olive spray " + std::to_string(k);
        auto wood = strands("Shoots", bough, shoots, Type::RoundBSpline);
        Mesh top = surface("Adaxial", upper, foliage), under = surface("Abaxial", lower, foliage);
        Mesh dry = surface("Yellowed leaves", spent, foliage), nuts = surface("Drupes", drupe, fruit);
        int axes = 3 + k % 3;
        for (int a = 0; a < axes; ++a) {
            Seed bud = key.child("axis", a);
            Rng g(bud);
            float len = (a ? g.range(.16f, .3f) : g.range(.3f, .42f));
            Vec3 side = radial(a * golden + g.range(-.4f, .4f));
            Vec3 dir = a ? normalize(up + side * g.range(.5f, 1.1f)) : up;
            Vec3 start = a ? up * (.05f * a) : Vec3{};
            Vec3 droop = side * (len * g.range(.06f, .2f));
            auto along = [&](float t) { return start + dir * (len * t) + droop * (t * t); };
            twig(wood, {along(0), along(.33f), along(.67f), along(1)}, {.0029f, .0023f, .0016f, .0008f});
            int pairs = int(len / .0165f);
            float roll = g.uniform() * kTwoPi;
            for (int j = 1; j <= pairs; ++j) {
                float t = float(j) / pairs;
                Vec3 axis = normalize(dir + droop * (2 * t / len));
                for (int q = 0; q < 2; ++q) {
                    if (t < .22f && g.chance(.4f)) continue;
                    float turn = roll + j * kHalfPi + q * kPi + g.range(-.32f, .32f);
                    float open = lerpf(1.25f, .42f, t * t) * g.range(.75f, 1.25f);
                    Vec3 out_ = Basis::from_normal(axis).to_world(radial(turn));
                    Vec3 d = normalize(axis + out_ * open);
                    Vec3 roll_ = g.unit_sphere();
                    Vec3 n = axis - d * dot(axis, d) + roll_ * .33f;
                    Leaf f{g.range(.05f, .079f) * (1.06f - .38f * t),
                           g.range(.0095f, .0142f),
                           g.range(-.16f, .1f),
                           g.range(-.03f, .03f),
                           g.range(-.3f, .22f),
                           g.range(-.8f, .55f),
                           6};
                    bool old = t < .5f && g.chance(.03f + .05f * (1 - env.moisture));
                    blade(old ? dry : top, old ? nullptr : &under, along(t) + out_ * .002f, d, n, f);
                }
                if (env.season > .5f && env.season < .97f && t > .2f && t < .75f && g.chance(.17f * env.age)) {
                    Vec3 hang = normalize(Basis::from_normal(axis).to_world(radial(roll + j)) - up * .8f);
                    Vec3 c = along(t) + hang * .024f;
                    wood.add_strand({along(t), c}, {.0006f, .0005f});
                    olive(nuts, c, hang, g.range(.0065f, .0088f));
                }
            }
        }
        for (Mesh *m : {&top, &under, &dry, &nuts})
            if (!m->empty()) {
                geom_ops::compute_normals(*m);
                p.meshes.push_back(std::move(*m));
            }
        p.curves.push_back(std::move(wood));
        site.prototype(std::move(p));
    }

    static void olive(Mesh &m, Vec3 c, Vec3 axis, float r) {
        Mat4 xf = orient(c, axis, 0, r);
        constexpr int sides = 8, rings = 6;
        uint32_t base = m.positions.size();
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i < sides; ++i) {
                float a = kPi * j / rings;
                m.positions.push_back(
                    xf.transform_point(radial(kTwoPi * i / sides) * std::sin(a) - up * (1.32f * std::cos(a))));
                m.attrs.push_back({});
                if (!j) continue;
                uint32_t u = base + (j - 1) * sides + i, v = base + (j - 1) * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {u, v, v + sides, u, v + sides, u + sides});
            }
    }

    void crown() {
        Habit h{.024f * height, .3f * height, .044f * height, .55f, .3f, up * (.1f - .2f * env.snow_load)};
        colonize(tree, crowns, buds(), h, seed.child("crown"), {{}, 0, -1, bough, limb, 2, env.age});
        thicken(tree, .0037f, 2.05f);
        die_back(tree, .005f);
    }

    void leaf_out() {
        std::vector<int> children(tree.nodes.size());
        for (auto &n : tree.nodes)
            if (n.parent >= 0) ++children[n.parent];
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            const Node &n = tree.nodes[i];
            if (n.order < 2 || n.radius > .02f) continue;
            Seed key = seed.child("flush", i);
            Rng r(key);
            Vec3 along = normalize(n.pos - tree.nodes[n.parent].pos);
            int count = children[i] ? (n.radius < .0085f ? 2 : 1) : 3;
            for (int j = 0; j < count; ++j) {
                float scorch = saturate(1.7f * env.burn_severity - n.pos.z / height);
                float kept = r.uniform(), roll = r.uniform() * kTwoPi, size = r.range(.8f, 1.24f);
                float light = r.range(.8f, 1.18f), hue = r.uniform();
                Vec3 stray = r.unit_sphere();
                if (kept < .85f * scorch + .25f * env.wind_damage) continue;
                Vec3 dir = normalize(along * .7f + stray * .85f + up * (.42f - .9f * env.snow_load));
                Vec3 tint = Vec3{.94f + .14f * hue, 1, .92f + .1f * (1 - hue)} * light;
                float fresh = 1 - smoothstep(.05f, .2f, std::abs(env.season - .25f));
                tint = lerp(tint, tint * Vec3{1.02f, 1.13f, .78f}, .6f * fresh);
                tint = lerp(tint, {1.35f, .82f, .44f}, scorch);
                site.add(r.range_int(0, sprays - 1), n.pos, dir, roll, size, tint);
            }
        }
    }

    void timber() {
        Mesh m = surface("Olive wood", bark, bole);
        auto fine = strands("Fine branches", bough, shoots, Type::RoundBSpline);
        auto axes = growth_axes(tree);
        for (size_t a = 0; a < axes.size(); ++a) {
            const auto &axis = axes[a];
            Vec3 offset = Rng(seed.child("grain", a)).unit_sphere() * 40;
            std::vector<Node> thick;
            size_t k = 0;
            for (; k < axis.size(); ++k) {
                thick.push_back(tree.nodes[axis[k]]);
                if (k && thick.back().radius < .014f) break;
            }
            if (thick.size() > 1 && thick[1].radius >= .014f) {
                SweepSpec spec{thick.back().part == root ? 128 : 224, .19f, .019f, .5f * girth};
                if (thick[1].part != bole) spec.widest = .42f * girth;
                sweep(m, thick, thick[0].parent >= 0, spec, [&](const Site &x) {
                    float body = thick[1].part == bole ? 1 - smoothstep(fork * .93f, fork * 1.04f, x.p.z) : 0;
                    Skin k = plates(x.p, x.angle + x.s * twist * .8f, x.s + offset.x, x.radius,
                                    smoothstep(.006f, .075f, x.radius));
                    if (body > 0) {
                        Skin c = rope(x);
                        k.lift = lerpf(k.lift, c.lift, body);
                        k.ao = lerpf(k.ao, c.ao, body);
                        k.jitter = lerpf(k.jitter, c.jitter, body);
                        k.pigment = k.pigment + (c.pigment + k.pigment * -1) * body;
                    }
                    k.pigment = charring(k.pigment, x.p);
                    // Rain splash and tillage dust redden the foot.
                    float dust = .55f * (1 - smoothstep(.02f, .42f, x.p.z + .1f * gradient_noise(x.p * 9)));
                    k.pigment = k.pigment + (Vec4{.13f, .078f, .046f, .19f} + k.pigment * -1) * dust;
                    return k;
                });
            }
            if (k >= axis.size()) continue;
            std::vector<Vec3> line;
            std::vector<float> radii;
            for (size_t j = k ? k - 1 : 0; j < axis.size(); ++j) {
                const Node &n = tree.nodes[axis[j]];
                line.push_back(n.pos);
                radii.push_back(std::min(n.radius, .014f));
            }
            if (line.size() > 1) twig(fine, line, radii, .4f * offset.x / 40);
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(fine));
    }

    void roots() {
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("root", i));
            float angle = cord_angle(i % cords, 0) + (i >= cords ? .5f : 0) + r.range(-.16f, .16f);
            Vec3 d = radial(angle), side = cross(up, d);
            float reach = girth * r.range(1.9f, 3.3f), width = girth * r.range(.22f, .36f),
                  bow = r.range(-.35f, .35f);
            int at = 3;
            for (int j = 1; j <= 9; ++j) {
                float t = j / 9.f;
                Vec3 p = site.at(d * (girth * .62f + reach * t) +
                                 side * (reach * bow * t * t + .05f * std::sin(9 * t + i)));
                p.z += .52f * girth * std::exp(-4 * t) - .13f * smoothstep(.3f, 1, t) - .02f;
                at = node(at, p, width * (1 - .86f * t) + .012f, root, 2);
            }
        }
    }

    void floor() {
        auto &h = out.terrain_hint;
        h.preferred_target_z = .35f * height;
        h.preferred_camera_dist = 2 * height;
        h.accent_material = mat_id(B::SierraSoil);
        h.grass_density = .5f;
        Plot plot{{.142f, .073f, .04f, .205f}, {.094f, .064f, .038f, .149f}, .56f * spread, .045f, .034f};
        site.drape(plot, earth, soil);
        auto rocks = site.stones(limestone, stone, {.33f, .305f, .255f, .4f}, {.135f, .125f, .102f, .2f},
                                 {.15f, .086f, .052f, .21f});
        // Fieldstones cleared from the terrace ring the bole.
        auto lay = [&](Seed key, float dist, float angle, float size) {
            Rng r(key);
            Vec3 p = site.at(radial(angle) * dist) + up * (size * r.range(.04f, .2f));
            Vec3 tip = r.unit_sphere();
            float shade = r.range(.68f, 1.12f), roll = r.uniform() * kTwoPi;
            site.add(rocks[r.range_int(0, 4)], p, up + tip * .34f, roll, size, Vec3{1, .97f, .93f} * shade);
        };
        for (int i = 0; i < 58; ++i) {
            Seed key = seed.child("ring stone", i);
            Rng r(key);
            float gap = r.uniform(), dist = girth * 2.7f + r.range(-.24f, .3f);
            float size = r.range(.085f, .235f);
            if (gap < .15f) continue;
            lay(key.child("set"), dist, kTwoPi * i / 58 + r.range(-.07f, .07f), size);
        }
        for (int i = 0; i < 560; ++i) {
            Seed key = seed.child("float stone", i);
            Rng r(key);
            float dist = std::sqrt(r.uniform()) * .52f * spread, angle = r.uniform() * kTwoPi;
            float size = .012f + .12f * std::pow(r.uniform(), 5.f);
            if (dist > girth * 1.5f) lay(key.child("set"), dist, angle, size);
        }
        Prototype cast;
        cast.name = "Cast olive leaves";
        Mesh dry = surface("Cast leaves", spent, litter);
        for (int i = 0; i < 16; ++i) {
            Rng r(seed.child("cast leaf", i));
            Vec2 xy = r.disk() * .19f;
            Vec3 d = heading(r), n = r.unit_sphere();
            float lift = r.range(.004f, .011f);
            Leaf f{r.range(.045f, .075f),
                   r.range(.009f, .014f),
                   r.range(-.1f, .22f),
                   0,
                   r.range(-.4f, .5f),
                   r.range(-.9f, .8f),
                   5};
            blade(dry, nullptr, {xy.x, xy.y, lift}, d, up + n * .3f, f);
        }
        geom_ops::compute_normals(dry);
        cast.meshes.push_back(std::move(dry));
        auto cast_id = site.prototype(std::move(cast));
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("cast", i));
            Vec3 p = site.strew(r, .8f * girth, .46f * spread);
            float roll = r.uniform() * kTwoPi;
            Vec3 tint = lerp({1, .92f, .8f}, {.62f, .56f, .5f}, r.uniform());
            site.add(cast_id, p + up * .006f, site.normal, roll, r.range(.8f, 1.2f), tint);
        }
        auto tufts = site.tussocks(straw, grass, .25f, 80);
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("grass", i));
            Vec3 p = site.strew(r, 1.6f * girth, .57f * spread);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.4f, 1.15f) * (1 - .8f * env.burn_severity), shade = r.range(.6f, 1.05f);
            if (fbm(p * .9f, 3) < -.02f) continue;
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
        floor();
        float volume = kPi * girth * girth * fork * .8f + .011f * height * spread;
        out.estimated_mass_kg = volume * 990;
        out.skeletons.push_back(std::move(tree));
        trim(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "olive_tree";
    out.category = "vegetation.tree";
    Olive(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("olive_tree", "vegetation.tree",
                    "Ancient hollow-boled olive (Olea europaea) in a fieldstone ring on terra rossa",
                    generate_asset)
