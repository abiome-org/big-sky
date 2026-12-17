#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;
constexpr int shoot_types = 7;
constexpr MaterialId bark = mat_id(B::PonderosaBarkOuter);
constexpr MaterialId fissure = mat_id(B::PonderosaBarkFissure);

Vec3 radial(float angle) { return {std::cos(angle), std::sin(angle), 0}; }

Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(frame.normal, x) * scale, frame.normal * scale, base);
}

CurveSet strands(const char* name, B material, PartId part, Type type = Type::FlatLinear) {
    CurveSet set;
    set.name = name;
    set.type = type;
    set.material = mat_id(material);
    set.part = part;
    return set;
}

// The three blades share a sheath and diverge only after leaving it. Older
// fascicles relax away from the shoot, then bend under their own weight.
void fascicles(Prototype& p, Seed seed, Vec3 base, Vec3 axis, float extent, int count, float senescence) {
    Basis frame = Basis::from_normal(axis);
    float phase = Rng(seed).uniform() * kTwoPi;
    for (int i = 0; i < count; ++i) {
        Rng r(seed.child("fascicle", i));
        float t = (i + r.uniform()) / count;
        float angle = phase + i * golden_angle + r.range(-.24f, .24f);
        Vec3 side = frame.to_world(radial(angle));
        float spread = 1.46f - .96f * t + r.range(-.32f, .32f);
        Vec3 dir = frame.normal * std::cos(spread) + side * std::sin(spread);
        Vec3 foot = base + axis * (extent * (.06f + .92f * t)) + side * .0025f;
        Vec3 sheath = foot + dir * r.range(.007f, .017f);
        p.curves[3].add_strand({foot, sheath}, {.00175f, .00125f}, r.range(-.6f, .5f));
        bool dry = r.chance(senescence * (1 - smoothstep(.04f, .52f, t)));
        float blade = r.range(.142f, .225f) * (1 - .22f * smoothstep(.8f, 1, t));
        float tint = r.range(-.74f, .47f) + .38f * t;
        Basis bundle = Basis::from_normal(dir);
        float roll = r.uniform() * kTwoPi;
        for (int j = 0; j < 3; ++j) {
            Vec3 splay = bundle.to_world(radial(roll + j * kTwoPi / 3));
            Vec3 bend = splay * r.range(.09f, .29f) + side * r.range(.02f, .22f)
                      - up * (r.range(.07f, .29f) + (dry ? .36f : 0));
            float len = blade * r.range(.91f, 1.05f);
            float width = r.range(.00066f, .00096f);
            auto point = [&](float u) {
                return sheath + (dir + bend * u) * (u * len) + splay * (.0006f + .007f * u);
            };
            p.curves[dry ? 2 : 1].add_strand({point(0), point(.36f), point(.73f), point(1)},
                {width, width, width * .84f, .00009f}, tint + r.range(-.10f, .10f));
        }
    }
}

Prototype shoot(Seed seed, int variant, PartId twig, PartId foliage, const EnvState& env) {
    Prototype p;
    p.name = "Terminal spray " + std::to_string(variant);
    p.curves.push_back(strands("Annual growth", B::PonderosaBarkOuter, twig, Type::RoundBSpline));
    p.curves.push_back(strands("Live fascicles", B::PonderosaNeedleLive, foliage));
    p.curves.push_back(strands("Retained dry fascicles", B::PonderosaNeedleDry, foliage));
    p.curves.push_back(strands("Fascicle sheaths", B::PineCone, twig));
    Rng r(seed);
    Vec3 joint = up * r.range(.125f, .205f);
    p.curves[0].add_strand({-up * .012f, joint * .5f, joint}, {.012f, .009f, .007f});
    int laterals = 1 + variant % 4;
    float phase = r.uniform() * kTwoPi;
    float dry = .065f + .132f * (1 - env.moisture) + .16f * smoothstep(.6f, .81f, env.season);
    for (int i = 0; i <= laterals; ++i) {
        Seed bud = seed.child("bud", i);
        Rng b(bud);
        float angle = phase + i * kTwoPi / laterals + b.range(-.28f, .28f);
        float inclination = i ? b.range(.52f, 1.21f) : b.range(.03f, .21f);
        Vec3 axis = up * std::cos(inclination) + radial(angle) * std::sin(inclination);
        Vec3 base = joint * (i ? b.range(.62f, .99f) : 1);
        float len = i ? b.range(.17f, .29f) : b.range(.26f, .36f);
        Vec3 tip = base + axis * len;
        p.curves[0].add_strand({base - axis * .006f, base + axis * (.54f * len), tip, tip + axis * .011f},
                               {.006f, .0048f, .0038f, .0008f}, b.range(-.55f, .7f));
        fascicles(p, bud, base, axis, len, int(len * b.range(310, 430)), dry);
    }
    return p;
}

// Imbricated scales spiral around a central spindle. Each has a raised
// outer shield and a short prickle angled back towards the stalk.
Prototype cone(Seed seed, PartId part) {
    Prototype p;
    p.name = "Open seed cone";
    Mesh m = geom_ops::make_cylinder(.011f, .005f, .108f, 8, 1, mat_id(B::PineCone), part);
    constexpr int scales = 119;
    for (int i = 0; i < scales; ++i) {
        Rng r(seed.child("scale", i));
        float t = (i + .5f) / scales;
        Vec3 x = radial(i * golden_angle + r.range(-.045f, .045f)), y = cross(up, x);
        float bulge = std::sqrt(4 * t * (1 - t)) * (1.26f - .53f * t);
        Vec3 foot = up * (.095f * t) + x * (.009f - .005f * t);
        Vec3 end = foot + x * (bulge * r.range(.026f, .034f)) + up * (.005f + .018f * t);
        Vec3 half = y * (.004f + .0055f * bulge);
        Vec3 ridge = x * .0035f - up * .002f;
        uint32_t k = m.positions.size();
        m.positions.insert(m.positions.end(), {foot, end - half, end + half, end + up * .006f,
            end - up * .0038f, end + ridge, end + ridge * 2 - up * .002f});
        for (uint32_t j : {0,1,3, 0,3,2, 0,2,4, 0,4,1, 1,5,3, 3,5,2, 2,5,4, 4,5,1, 5,6,2, 1,6,5})
            m.indices.push_back(k + j);
        SurfaceAttrs a;
        a.color_jitter = r.range(-.59f, .89f);
        m.attrs.resize(m.positions.size(), a);
        m.attrs[k].ao = .2f;
    }
    m.uvs.clear();
    m.tangents.clear();
    geom_ops::compute_normals(m);
    p.meshes.push_back(std::move(m));
    return p;
}

struct Pine {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Plate bark", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Boughs", "tree.branch");
    PartId dead = out.register_part("Breaks and snags", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Needles", "tree.foliage");
    PartId cones = out.register_part("Seed cones", "tree.cone");
    PartId duff = out.register_part("Needle cast", "ground.litter");
    PartId stones = out.register_part("Granite", "ground.rock");
    float height, radius, crown, phase;
    Vec3 lean;
    int leader;
    uint32_t cone_id, scorched_id = 0;
    MaterialId scales, inner, charred = fissure;

    Pine(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(18.5f, 22.5f) * (.74f + .4f * env.age)), 6, 50);
        radius = .5f * clampf(params.get_float("dbh", r.range(.68f, .84f) * (.545f + .7f * env.age)), .12f, 2);
        float ratio = params.get_float("crown_ratio", r.range(.69f, .76f) - .15f * env.age);
        crown = height * (1 - clampf(ratio, .24f, .87f));
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.014f, .041f) + .095f * env.wind_damage));
        tree.name = "Pinus ponderosa";
        // The coarse plates are resolved by the mesh. Reserve the material's
        // fissure profile for the fine scaly laminae on each plate.
        auto outer = out.custom_materials.get(bark);
        outer.name = "Ponderosa bark scales";
        outer.bump_scale = 175;
        outer.bump_strength = .68f;
        outer.roughness = .94f;
        outer.coat_roughness = .69f;
        outer.weathering_tint = {.021f, .011f, .007f};
        outer.reflectance = Spectrum12::from_rgb_and_nir({.197f, .073f, .033f}, .256f);
        scales = out.custom_materials.register_material(outer);
        auto mat = out.custom_materials.get(fissure);
        mat.name = "Exposed inner grooves";
        mat.bump_scale = 193;
        mat.bump_strength = .8f;
        mat.coat_roughness = .67f;
        mat.weathering_tint = {.027f, .013f, .007f};
        inner = out.custom_materials.register_material(mat);
        if (env.burn_severity > 0) {
            mat.name = "Carbonized plate bark";
            mat.reflectance = Spectrum12::from_rgb_and_nir({.017f, .012f, .008f}, .027f);
            mat.weathering_tint = {.021f, .017f, .014f};
            charred = out.custom_materials.register_material(mat);
        }
    }

    uint32_t prototype(Prototype p) {
        for (auto& c : p.curves) {
            c.indices.shrink_to_fit();
            c.vertices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void grow_stem() {
        float top = height - .58f;
        Vec3 bend = cross(up, normalize(lean));
        for (float z = -.42f; ; ) {
            float t = std::max(z, 0.f) / top;
            Vec3 center = up * z + lean * (t * (.6f + .4f * t))
                        + bend * ((.115f * std::sin(t * 8) + .039f * std::sin(t * 21 + phase)) * t);
            float taper = (1 - t) / (1 - 1.37f / top);
            float r = radius * std::pow(std::max(0.f, taper), .72f);
            r *= 1 + .22f * std::exp(-3.7f * std::max(0.f, z));
            float age = env.age * (1 - t);
            float flare = .53f * (1 - smoothstep(-.15f, 1.14f, z)) + .16f * (1 - smoothstep(0, .26f, z));
            leader = tree.add_node({center, std::max(.011f, r), int(tree.nodes.size()) - 1,
                                    bark, stem, 0, age, flare});
            if (z == top) break;
            float step = z < 2.2f ? .026f : (z < 5 ? .10f : .19f);
            z = z + 1.35f * step >= top ? top : z + step;
        }
    }

    int at_height(float z) const {
        auto it = std::lower_bound(tree.nodes.begin(), tree.nodes.begin() + leader,
                                   z, [](const auto& n, float h) { return n.pos.z < h; });
        return int(it - tree.nodes.begin());
    }

    void root_fan() {
        for (int i = 0; i < 6; ++i) {
            Seed root = seed.child("buttress", i);
            Rng r(root);
            Vec3 dir = radial(phase + i * kTwoPi / 6 + r.range(-.12f, .12f));
            Vec3 side = cross(up, dir);
            float reach = radius * r.range(2.99f, 4.8f);
            float thick = radius * r.range(.32f, .535f);
            int node = at_height(.39f);
            float sweep = r.range(-.21f, .21f);
            for (int j = 1; j <= 7; ++j) {
                float t = j / 7.f;
                Vec3 pos = dir * (reach * t) + side * (reach * t * (sweep * t + r.range(-.055f, .055f)));
                pos.z = .29f * std::exp(-3.31f * t) - .29f * t * t * t + r.range(-.046f, .042f);
                node = tree.add_node({pos, thick * (1 - .9f * t), node, scales, roots, 1, env.age});
                if (j == 4) {
                    int fork = node;
                    Vec3 lateral = normalize(dir + side * (i % 2 ? 1.25f : -1.25f));
                    for (int k = 1; k <= 3; ++k) {
                        pos += lateral * (reach * .16f) + up * r.range(-.1f, -.031f);
                        fork = tree.add_node({pos, thick * (.47f - .13f * k), fork, fissure, roots, 2, env.age});
                    }
                }
            }
        }
    }

    void snag(Seed key, int base, float angle, float reach, float width) {
        Rng r(key);
        Vec3 axis = radial(angle);
        float collar = tree.nodes[base].radius;
        Vec3 start = tree.nodes[base].pos;
        Vec3 dir = normalize(axis + up * r.range(-.39f, .35f));
        Vec3 p = start + axis * (.89f * collar) + up * (dir.z * collar);
        int node = tree.add_node({p, width * 1.39f, base, bark, dead, 1, 1});
        p += dir * (width * 1.35f);
        node = tree.add_node({p, width, node, fissure, dead, 1, 1});
        int steps = 2 + int(reach * 3);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            dir = normalize(dir + r.unit_sphere() * .24f - up * .034f);
            p += dir * (reach / steps);
            float size = width * (1 - .58f * t);
            MaterialId mat = j == steps || r.chance(env.weathering) ? mat_id(B::WeatheredTimber) : fissure;
            node = tree.add_node({p, size, node, mat, dead, 1, 1});
            if (j < steps && reach > .55f && r.chance(.7f)) {
                Vec3 fork = normalize(dir + r.unit_sphere() * 1.5f);
                int stub = tree.add_node({p + fork * .12f, size * .44f, node, mat, dead, 2, 1});
                tree.add_node({p + fork * r.range(.17f, .5f) + up * .06f, .004f, stub, mat, dead, 2, 1});
            }
        }
        if (reach > .4f || env.wind_damage > 0)
            tree.add_node({p + dir * (.35f * width), width * .33f, node, mat_id(B::PonderosaSapwood), dead, 1, 1});
    }

    void deadwood() {
        int count = int(crown * (1.15f + .57f * env.age));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("snag", i);
            Rng r(key);
            float t = (i + r.uniform()) / count;
            int base = at_height(crown * (.28f + .76f * t));
            float len = .036f + std::pow(t, 2.83f) * r.range(.21f, 1.76f);
            snag(key, base, phase + i * golden_angle + r.range(-.37f, .37f), len, radius * r.range(.095f, .19f));
        }
    }

    void spray(Seed key, Vec3 p, Vec3 dir, float vigor) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.04f, .52f, env.burn_severity * r.range(.82f, 1.21f) - level * .79f);
        if (r.chance(scorch * env.burn_severity * .83f)) return;
        InstanceState state;
        state.instance_id = uint32_t(key.value);
        float sun = r.range(.86f, 1.18f) + level * .13f;
        state.tint_scale = lerp(Vec3{r.range(.82f, 1.11f), 1.07f, r.range(.71f, 1.04f)} * sun,
                                {2.24f, .84f, .43f}, scorch);
        state.scorch = .27f * scorch;
        state.moisture = .11f * env.moisture * (1 - level);
        int variant = r.range_int(0, shoot_types - 1);
        if (Rng(key.child("scorch")).chance(scorch)) {
            variant = scorched_id;
            state.tint_scale = Vec3(sun);
        }
        auto& group = out.instances[variant];
        group.add(orient(p, dir, r.uniform() * kTwoPi, vigor * r.range(.83f, 1.13f)), state);
    }

    void cone_cluster(Seed key, Vec3 p, Vec3 outward) {
        Rng r(key);
        int count = r.range_int(1, 3);
        for (int i = 0; i < count; ++i) {
            Vec3 axis = -up + outward * .36f + radial(i * golden_angle + phase) * .59f;
            out.instances[cone_id].add(orient(p, axis, r.uniform() * kTwoPi, r.range(.73f, 1.15f)));
        }
    }

    void lateral(Seed key, int parent, Vec3 axis, float reach, float vigor) {
        Rng r(key);
        Vec3 pos = tree.nodes[parent].pos;
        float width = std::min(tree.nodes[parent].radius * .72f, .009f + reach * .013f);
        float lift = r.range(.18f, .72f) - .31f * env.snow_load;
        int steps = 2 + int(reach * 1.8f);
        int node = parent;
        Vec3 dir = axis;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            dir = normalize(dir + r.unit_sphere() * .29f + up * (lift * t - .093f));
            pos += dir * (reach / steps);
            node = tree.add_node({pos, lerpf(width, .008f, t), node, bark, limbs, 2, 1 - t * .86f});
            Seed bud = key.child("shoot", j);
            Rng b(bud);
            if (j == steps) {
                spray(bud, pos, dir + up * .39f, vigor);
                if (b.chance(.068f * env.age)) cone_cluster(bud.child("cones"), pos, axis);
            }
            if (t < .42f && b.chance(.67f)) continue;
            int forks = b.chance(.46f) ? 2 : 1;
            for (int k = 0; k < forks; ++k) {
                float sign = (k + j) % 2 ? 1 : -1;
                Vec3 tip = normalize(dir * b.range(.27f, 1.12f) + cross(up, axis) * sign
                                   + up * b.range(-.31f, .94f));
                spray(bud.child("fork", k), pos, tip, vigor * b.range(.69f, .98f));
            }
        }
    }

    void bough(Seed key, int base, float angle, float level, float reach) {
        Rng r(key);
        Vec3 start = tree.nodes[base].pos;
        Vec3 axis = radial(angle), across = cross(up, axis);
        float width = std::min(tree.nodes[base].radius * .54f, radius * (.044f + .036f * reach));
        if (r.chance(.064f + env.wind_damage * (.41f + .29f * std::cos(angle - phase)))) {
            snag(key.child("break"), base, angle, reach * r.range(.16f, .64f), width);
            return;
        }
        float sweep = r.range(-.36f, .36f);
        float droop = .35f - .58f * level + r.range(-.21f, .26f) + env.snow_load * .28f;
        float curl = r.range(.55f, 1.28f);
        float vigor = r.range(.82f, 1.09f);
        int steps = std::clamp(int(3 + reach * 2.25f), 4, 14);
        int node = base;
        Vec3 pos = start, dir = axis;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("growth", j);
            Rng g(joint);
            float t = float(j) / steps;
            float lift = curl * t * t - droop;
            dir = normalize(axis + across * (sweep * t * 2 + g.range(-.23f, .23f))
                          + up * (lift + g.range(-.28f, .28f)));
            pos += dir * (reach / steps);
            float size = lerpf(.009f, width, std::pow(1 - t, .77f)) * (j == 1 ? 1.31f : 1);
            node = tree.add_node({pos, size, node, j <= 2 ? fissure : bark, limbs, 1, 1 - .85f * t});
            if (j == steps) spray(joint, pos, dir + up * .36f, vigor);
            if (t < .25f || (t < .52f && g.chance(.48f))) continue;
            if (t > .64f && g.chance(.73f)) spray(joint.child("apical"), pos, dir + g.unit_sphere() + up * .6f, vigor);
            int forks = g.chance(.56f) ? 2 : 1;
            for (int k = 0; k < forks; ++k) {
                Seed side = joint.child("side", k);
                Rng s(side);
                float sign = (k + j) % 2 ? 1 : -1;
                Vec3 branch = normalize(axis * s.range(.19f, 1.11f) + across * sign +
                                        up * (s.range(-.49f, .47f) + level * .35f + .26f * lift));
                float len = std::min(1.93f, reach * s.range(.28f, .61f)) * (1.29f - .96f * t);
                lateral(side, node, branch, len, vigor * s.range(.84f, 1.07f));
            }
        }
    }

    void canopy() {
        const float span = height - crown;
        float width = std::min(height * .222f, radius * 12.4f);
        int tiers = std::clamp(int(span * 1.22f), 6, 29);
        for (int i = 0; i < tiers; ++i) {
            Seed whorl = seed.child("whorl", i);
            Rng r(whorl);
            float level = (i + r.range(-.29f, .29f)) / tiers;
            float z = crown + (span - .69f) * level;
            float start = phase + golden_angle * i + r.range(-.65f, .65f);
            int count = r.range_int(i < 2 ? 2 : 3, 5);
            float power = r.range(.77f, 1.14f);
            for (int j = 0; j < count; ++j) {
                Seed limb = whorl.child("limb", j);
                Rng b(limb);
                float angle = start + j * kTwoPi / count + b.range(-.37f, .37f);
                float exposure = 1 + .143f * std::cos(angle - phase) - .07f * std::sin(2 * angle + level * 8);
                float envelope = (1 - .86f * level * level) * (.78f + .22f * smoothstep(0, .22f, level));
                float reach = width * envelope * exposure * power * b.range(.73f, 1.16f);
                reach = std::min(reach, (height - z - .27f) * 1.13f);
                int base = std::min(leader - 1, at_height(z + b.range(-.19f, .19f)));
                bough(limb, base, angle, level, reach);
            }
        }
        spray(seed.child("leader"), tree.nodes[leader].pos, up, 1);
        for (int j = 0; j < 5; ++j)
            spray(seed.child("spire", j), tree.nodes[leader - 1].pos, up + radial(j * golden_angle), .89f);
    }

    // Cut triangles along the plate boundary. Assigning an entire face to
    // either side would leave saw-toothed material changes in close views.
    void fissures(Mesh& m) const {
        std::vector<float> relief;
        relief.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            float upper = height * (.73f + .13f * gradient_noise(p * 3)) - p.z;
            float groove = m.attrs[i].ao - .37f + .39f * smoothstep(2.2f, 4.1f, p.z);
            relief.push_back(std::min(upper, groove));
        }
        auto dark = [&](uint32_t v) { return relief[v] < 0; };
        std::unordered_map<uint64_t, uint32_t> edges;
        auto split = [&](uint32_t a, uint32_t b) {
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
            auto [it, added] = edges.try_emplace(key, m.positions.size());
            if (added) {
                float t = relief[a] / (relief[a] - relief[b]);
                m.positions.push_back(lerp(m.positions[a], m.positions[b], t));
                auto attr = [&](float SurfaceAttrs::*v) { return lerpf(m.attrs[a].*v, m.attrs[b].*v, t); };
                m.attrs.push_back({attr(&SurfaceAttrs::curvature), attr(&SurfaceAttrs::ao), m.positions.back().z,
                    attr(&SurfaceAttrs::sky_exposure), attr(&SurfaceAttrs::drip_factor),
                    attr(&SurfaceAttrs::moisture), attr(&SurfaceAttrs::color_jitter), attr(&SurfaceAttrs::wear)});
            }
            return it->second;
        };
        auto faces = std::move(m.indices);
        m.indices.clear();
        m.face_materials.clear();
        auto face = [&](uint32_t a, uint32_t b, uint32_t c, MaterialId mat) {
            if (env.burn_severity > 0) {
                Vec3 p = (m.positions[a] + m.positions[b] + m.positions[c]) / 3;
                float burn = env.burn_severity * (.34f + .74f * value_noise(p * Vec3{4, 4, .5f}));
                if (p.z < burn * height * .57f) mat = charred;
            }
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(mat);
        };
        for (size_t i = 0; i < faces.size(); i += 3) {
            uint32_t a = faces[i], b = faces[i + 1], c = faces[i + 2];
            if (dark(a) == dark(b) && dark(b) == dark(c)) {
                face(a, b, c, dark(a) ? inner : scales);
            } else {
                // Rotate the isolated vertex into a, retaining winding.
                if (dark(a) == dark(b)) { std::swap(a, c); std::swap(b, c); }
                else if (dark(a) == dark(c)) { std::swap(a, b); std::swap(b, c); }
                auto ab = split(a, b), ac = split(a, c);
                face(a, ab, ac, dark(a) ? inner : scales);
                face(ab, b, c, dark(b) ? inner : scales);
                face(ab, c, ac, dark(b) ? inner : scales);
            }
        }
        geom_ops::compute_normals(m);
        m.default_part = stem;
        m.face_parts.clear();
    }

    void plate_bark(Mesh& m) const {
        Vec3 offset = Rng(seed.child("plates")).unit_sphere() * 12;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            int k = std::max(1, at_height(p.z));
            auto& a = tree.nodes[k - 1];
            auto& b = tree.nodes[k];
            float t = saturate((p.z - a.pos.z) / (b.pos.z - a.pos.z));
            Vec3 d = p - lerp(a.pos, b.pos, t);
            d.z = 0;
            float angle = std::atan2(d.y, d.x) - phase;
            float flare = lerpf(a.flare, b.flare, t);
            float lobe = .5f + .5f * std::cos(6 * angle + .47f * std::sin(3 * angle));
            d *= flare * (.15f + 1.18f * lobe * lobe);
            p += d;

            // Broad, vertically stretched plates break up into smaller scales
            // on the younger, thinner bark. Warp in 3D to avoid an axial seam.
            float old = (1 - smoothstep(.12f, .82f, p.z / height)) * (.56f + .63f * env.age);
            Vec3 q = offset + p * Vec3{5.5f, 5.5f, 1.8f} * (1.7f - .7f * old);
            float grain = fbm(q * 2.4f, 3);
            Vec2 cell = worley_noise(q + Vec3(.31f * grain));
            float plate = smoothstep(.016f, .214f, cell.y - cell.x);
            float grain_cut = gradient_noise(q * Vec3{4, 4, 1.45f});
            float groove = smoothstep(.17f, .46f, grain_cut);
            float exposed = plate * (1 - .62f * groove);
            float depth = std::min(radius * .074f, b.radius * .108f) * (.26f + .74f * old);
            p += m.normals[i] * (depth * (plate - .69f + .31f * grain - .30f * groove));
            SurfaceAttrs& s = m.attrs[i];
            s.height_above_ground = p.z;
            s.ao = exposed;
            s.curvature = .22f - 1.08f * (1 - exposed);
            s.sky_exposure = .42f + .39f * (1 - old);
            s.color_jitter = clampf(1.25f * old + 2.4f * exposed - 2.96f + 2.43f * grain, -1, 1);
            s.drip_factor = .79f * (1 - exposed) * old;
            s.wear = env.weathering * (.09f + .91f * (1 - exposed));
            s.moisture = env.moisture * (1 - smoothstep(.06f, .72f, p.z));
        }
        fissures(m);
    }

    // Bark uses spatial relief, so UV and tangent buffers can be released
    // once the tube tessellator has finished computing the surface.
    void store_wood(Mesh m) {
        m.tangents.clear();
        m.uvs.clear();
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void wood() {
        // Keep a single connected skeleton. Mesh the bole separately so that
        // its centimetre-scale fissures don't set the tessellation of twigs.
        TubeGraph trunk;
        trunk.nodes.assign(tree.nodes.begin(), tree.nodes.begin() + leader + 1);
        for (auto& n : trunk.nodes) n.flare = 0;
        TubeMeshOptions opts;
        opts.radial_segments_base = 163;
        opts.subdivisions_per_segment = 1;
        opts.bark_ridge_freq = 16;
        opts.bark_ridge_depth = .036f;
        opts.bark_vertical_scale = .73f;
        Mesh bole = geom_ops::mesh_tube_graph(trunk, opts, seed.child("bole"));
        bole.name = "Buttressed bole";
        plate_bark(bole);
        store_wood(std::move(bole));

        TubeGraph branches;
        std::vector<int> indices(tree.nodes.size());
        for (int i = leader + 1; i < int(tree.nodes.size()); ++i) {
            auto n = tree.nodes[i];
            if (n.parent <= leader) {
                auto base = n;
                base.pos = tree.nodes[n.parent].pos;
                base.parent = -1;
                n.parent = branches.add_node(base);
            } else {
                n.parent = indices[n.parent];
            }
            indices[i] = branches.add_node(n);
        }
        opts.radial_segments_base = 17;
        opts.radial_segments_min = 4;
        opts.bark_ridge_freq = 7;
        opts.bark_ridge_depth = .112f;
        Mesh limbs_mesh = geom_ops::mesh_tube_graph(branches, opts, seed.child("limbs"));
        limbs_mesh.name = "Roots, snags and live branches";
        for (size_t i = 0; i < limbs_mesh.positions.size(); ++i) {
            auto& s = limbs_mesh.attrs[i];
            Vec3 pos = limbs_mesh.positions[i];
            if (pos.z < .72f) {
                float groove = fbm(pos * 18, 3);
                limbs_mesh.positions[i] += limbs_mesh.normals[i] * (.035f * groove);
                s.ao = saturate(.57f + groove);
                s.wear = env.weathering * (1 - s.ao);
            }
            s.height_above_ground = pos.z;
            s.sky_exposure = saturate(.43f + limbs_mesh.normals[i].z * .53f);
            s.color_jitter = gradient_noise(pos * 4) - .42f * smoothstep(crown, height, pos.z);
            s.moisture = env.moisture * (1 - smoothstep(0, .52f, pos.z));
        }
        geom_ops::compute_normals(limbs_mesh);
        store_wood(std::move(limbs_mesh));
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .54f * height;
        h.preferred_camera_dist = height * 1.54f;
        h.slope_deg = 4.5f;
        // The landscape has an independent relief seed. Use the shared
        // slope plane under millimetre-scale litter so both sides agree.
        h.relief_amplitude = 0;
        h.accent_radius = std::min(5.3f, radius * 11);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.grass_density = 1.17f;
        auto ground = [&](Vec3 p) {
            p.z = geom_ops::sample_terrain_height(p.x, p.y, h, out.cutouts, seed.child("ground"));
            return p;
        };
        for (int i = 0; i < 9; ++i) {
            Seed stone = seed.child("granite", i);
            Rng r(stone);
            float size = r.range(.09f, .32f);
            Vec3 pos = ground(radial(r.uniform() * kTwoPi) * r.range(1.54f * radius, 2.35f));
            RockOptions opts;
            opts.subdivisions = 2;
            opts.fracture_strength = .39f;
            opts.part = stones;
            Mesh rock = geom_ops::make_displaced_rock(stone, {size, size * r.range(.59f, .92f),
                                                              size * r.range(.46f, .81f)}, opts);
            for (size_t j = 0; j < rock.positions.size(); ++j) {
                rock.positions[j] += pos - up * (.08f * size);
                rock.attrs[j].height_above_ground = rock.positions[j].z - pos.z;
                rock.attrs[j].color_jitter = r.range(-.65f, .36f);
            }
            out.meshes.push_back(std::move(rock));
        }
        auto litter = strands("Windfall", B::WeatheredTimber, duff, Type::RoundBSpline);
        for (int i = 0; i < 67; ++i) {
            Rng r(seed.child("windfall", i));
            Vec3 foot = ground(radial(r.uniform() * kTwoPi) * r.range(1.47f * radius, 3.15f));
            Vec3 dir = radial(r.uniform() * kTwoPi);
            Vec3 end = ground(foot + dir * r.range(.13f, .61f));
            Vec3 mid = ground(lerp(foot, end, .48f) + r.unit_sphere() * .032f) + up * .017f;
            float w = r.range(.004f, .015f);
            litter.add_strand({foot, mid, end}, {w, w * .69f, .002f}, r.range(-.91f, .26f));
            if (r.chance(.44f)) {
                Vec3 fork = ground(mid + dir * .095f + cross(up, dir) * r.range(-.15f, .15f));
                litter.add_strand({mid, fork}, {w * .47f, .0015f});
            }
        }
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("spent cone", i));
            float scale = r.range(.73f, 1.19f);
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * r.range(1.9f * radius, 3.25f));
            Vec3 axis = normalize(ground(radial(r.uniform() * kTwoPi))) - up * .09f;
            InstanceState state;
            state.tint_scale = Vec3(r.range(.53f, 1.14f));
            out.instances[cone_id].add(orient(p + up * (.033f * scale), axis, r.uniform() * kTwoPi, scale), state);
        }
        out.curves.push_back(std::move(litter));
        Prototype cast;
        cast.name = "Windblown duff";
        auto fallen = strands("Shed needles", B::PonderosaNeedleDry, duff);
        for (int i = 0; i < 58; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .147f;
            Vec3 p{xy.x, xy.y, r.range(-.006f, .008f)};
            Vec3 dir = radial(r.uniform() * kTwoPi) * r.range(.064f, .106f);
            Vec3 bow = up * r.range(.003f, .015f) + cross(up, dir) * r.range(-.21f, .21f);
            fallen.add_strand({p - dir, p + bow, p + dir}, {.00094f, .00089f, .00021f}, r.range(-.98f, .48f));
        }
        cast.curves.push_back(std::move(fallen));
        uint32_t id = prototype(std::move(cast));
        Vec3 normal = normalize(cross(ground({1, 0, 0}), ground({0, 1, 0})));
        for (int i = 0; i < 525; ++i) {
            Rng r(seed.child("drift", i));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * (radius + 2.79f * std::pow(r.uniform(), 1.75f)));
            InstanceState st;
            st.tint_scale = Vec3(r.range(.42f, 1.17f));
            out.instances[id].add(orient(p, normal, r.uniform() * kTwoPi, r.range(.71f, 1.14f)), st);
        }
    }

    void grow() {
        for (int i = 0; i < shoot_types; ++i)
            prototype(shoot(seed.child("spray", i), i, twig, foliage, env));
        if (env.burn_severity > 0) {
            auto browned = shoot(seed.child("scorched"), 1, twig, foliage, env);
            browned.name = "Scorched spray";
            browned.curves[1].material = mat_id(B::PonderosaNeedleDry);
            scorched_id = prototype(std::move(browned));
        }
        cone_id = prototype(cone(seed.child("cone"), cones));
        grow_stem();
        root_fan();
        deadwood();
        canopy();
        wood();
        floor();
        for (auto& group : out.instances) {
            group.transforms.shrink_to_fit();
            group.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "ponderosa_pine";
    out.category = "vegetation.tree";
    Pine(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("ponderosa_pine", "vegetation.tree", "Mature Sierra Nevada ponderosa pine (Pinus ponderosa)", generate)
